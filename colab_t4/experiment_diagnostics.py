"""Read the pinned b13030 Gemma4 KV state for out-of-band diagnostics."""
from hashlib import sha256
import math
import struct

from .bench_layout import TYPE, sections
from .kv_layout import GLOBAL, SWA, position_start

MAGIC = 0x67677371  # GGSQ sequence state magic from pinned llama.h


def snapshot_rows(path, length, pair):
    """Yield exact logical rows, dropping native SWA history outside the active window."""
    import numpy as np

    ops = iter(op for _, op in sections(length, pair) if op is not None)
    with path.open("rb") as file:
        def unpack(fmt):
            size = struct.calcsize(fmt)
            data = file.read(size)
            if len(data) != size:
                raise ValueError("Incomplete b13030 KV snapshot")
            return struct.unpack(fmt, data)

        magic, version, prompt = unpack("<III")
        if magic != MAGIC or version != 4 or prompt != 0:
            raise ValueError(f"Unexpected b13030 KV snapshot header: {magic:#x}, {version}, {prompt}")
        for layers in (GLOBAL, SWA):
            streams, count = unpack("<II")
            if streams != 1 or not 0 < count <= length:
                raise ValueError("Invalid state stream or position count")
            pos = [unpack("<iII") for _ in range(count)]
            if any(entry[1:] != (1, 0) for entry in pos) or len({r[0] for r in pos}) != count:
                raise ValueError("Ambiguous KV positions or sequence IDs")
            if unpack("<IIII") != (0, len(layers), 0, 0):
                raise ValueError("Unexpected cache layout, rotation or layer count")
            order = {row[0]: index for index, row in enumerate(pos)}
            start = position_start(layers[0], length)
            indexes = [order[i] for i in range(start, length)]
            for kind in ("k", "v"):
                for layer in layers:
                    dtype, width = unpack("<iQ")
                    expected = next(ops)
                    if (dtype, width) != (expected.dtype, expected.target_bytes // len(indexes)):
                        raise ValueError("Snapshot tensor format does not match the requested layout")
                    data = file.read(count * width)
                    if len(data) != count * width:
                        raise ValueError("Incomplete snapshot tensor")
                    rows = np.frombuffer(data, dtype="u1").reshape(count, width)[indexes]
                    yield (layer, kind, dtype), rows
        if file.read(1):
            raise ValueError("Unconsumed KV snapshot data")


def snapshot_hash(path, length, pair):
    h = sha256()
    for _, rows in snapshot_rows(path, length, pair):
        h.update(rows)
    return h.hexdigest()


def _floats(rows, dtype):
    import numpy as np

    if dtype == TYPE["f16"][0]:
        return rows.view("<f2").astype("f4")
    if dtype == TYPE["f8_e4m3"][0]:
        exp, mant = (rows >> 3) & 15, rows & 7
        magnitude = np.where(exp, np.ldexp(8.0 + mant, exp.astype("i4") - 10), mant / 512.0)
        return np.where((rows & 127) == 127, np.nan, np.where(rows & 128, -magnitude, magnitude)).astype("f4")
    block = 34 if dtype == TYPE["q8_0"][0] else 18
    rows = rows.reshape(-1, block)
    scale = rows[:, :2].copy().view("<f2").astype("f4")
    values = rows[:, 2:]
    if block == 34:
        return values.view("i1") * scale
    return (np.concatenate((values & 15, values >> 4), axis=1).astype("i2") - 8) * scale


def compare_snapshots(native, imported, length, pair):
    import numpy as np

    results = []
    for (key, a), (other, b) in zip(snapshot_rows(native, length, pair), snapshot_rows(imported, length, pair), strict=True):
        if key != other:
            raise ValueError("Different tensor order in native and imported snapshots")
        x, y = (_floats(rows, key[2]).astype("f8").ravel() for rows in (a, b))
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise RuntimeError(f"Nonfinite KV values at {key}")
        error = float(np.mean((x - y) ** 2))
        den = float(x @ x) ** .5 * float(y @ y) ** .5
        power = float(np.mean(x * x))
        results.append({"layer": key[0], "kind": key[1], "dtype": key[2], "byte_equal": bool(np.array_equal(a, b)),
                        "rmse": math.sqrt(error), "normalized_rmse": math.sqrt(error / power) if power else None,
                        "cosine": float(x @ y) / den if den else None})
    return results
