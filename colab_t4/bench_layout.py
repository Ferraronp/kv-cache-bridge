"""Packed source arena and the direct-placement control format."""
from dataclasses import dataclass
import struct
from .kv_layout import ALIGNMENT, GLOBAL, SWA, KINDS, export_layout, position_start, row_bytes

FORMATS = {"fp16": ("f16", "f16"), "q8_0": ("q8_0", "q8_0"),
           "q4_0": ("q4_0", "q4_0"), "q8k_q4v": ("q8_0", "q4_0")}
TYPE = {"f16": (1, 1, 2), "q4_0": (2, 32, 18), "q8_0": (8, 32, 34), "f8_e4m3": (43, 1, 1)}
EXPORT_MODES = ("metrics", "sample", "full")


def cases_for(lengths, repeats):
    cases = []
    offset = 0
    for length in lengths:
        _, size = export_layout(length)
        for repeat in range(1, repeats + 1):
            cases.append(dict(id=f"n{length}-r{repeat}", length=length, repeat=repeat, offset=offset, bytes=size))
            offset += size
    return cases, ((offset + ALIGNMENT - 1) // ALIGNMENT) * ALIGNMENT


def archive_cases(records, mode):
    if mode == "full":
        return records
    if mode == "sample":
        return [record for record in records if record["repeat"] == 1]
    if mode == "metrics":
        return []
    raise ValueError(f"Unknown export mode: {mode}")


@dataclass(frozen=True)
class Placement:
    source_offset: int
    source_bytes: int
    target_bytes: int
    dtype: int


def sections(n, pair, streams=1):
    offsets, _ = export_layout(n)
    for layers in (GLOBAL, SWA):
        start = position_start(layers[0], n)
        count = n - start
        cells = b"".join(struct.pack("<iIi", pos, 1, 0) for pos in range(start, n))
        # Hadamard rotation is disabled for all target types.
        yield struct.pack("<II", streams, count) + cells + struct.pack("<IIII", 0, len(layers), 0, 0), None
        for kind, precision in zip(KINDS, pair, strict=True):
            dtype, block, block_bytes = TYPE[precision]
            for layer in layers:
                fp16_row = row_bytes(layer)
                row_values = fp16_row // 2
                assert row_values % block == 0
                row = row_values // block * block_bytes
                yield struct.pack("<iQ", dtype, row), Placement(
                    offsets[layer, kind], count * fp16_row, count * row, dtype)
        # Restore uses the nonempty stream as the selected destination sequence.
        # The remaining stream headers must still be present for each KV pool.
        yield bytes(4 * (streams - 1)), None


def plan(n, pair, *, streams=1):
    if not 1 <= streams <= 64:
        raise ValueError("Expected 1–64 KV streams")
    parts = list(sections(n, pair, streams))
    placements = [op for _, op in parts if op is not None]
    return b"".join(header for header, _ in parts), placements, sum(op.target_bytes for op in placements)


def make_control(record, pair, forced=(), *, streams=1):
    prompt = record["prompt_ids"]
    n = len(prompt)
    _, expected = export_layout(n)
    if n != record["length"] or expected != record["bytes"]:
        raise ValueError("TRT snapshot differs from its arena slot")
    metadata, placements, size = plan(n, pair, streams=streams)
    header = struct.pack("<4s8IQ", b"KVC3", n, record["first_token"], len(metadata), size, len(forced),
                         expected, len(placements), position_start(SWA[0], n), record["offset"])
    ops = b"".join(struct.pack("<4I", o.source_offset, o.source_bytes, o.target_bytes, o.dtype)
                   for o in placements)
    return (header + struct.pack(f"<{n}i", *prompt) + metadata + ops
            + struct.pack(f"<{len(forced)}i", *forced))


def token_file(ids):
    return struct.pack(f"<I{len(ids)}i", len(ids), *ids)
