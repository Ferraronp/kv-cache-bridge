"""Map llama.cpp receive slots to the TRT pages that are live during prefill."""
from contextlib import ExitStack, contextmanager
import struct

from .bench_layout import FORMATS, TYPE, plan
from .gemma_ipc_prompt import SAVED_PROMPT_IDS
from .kv_layout import GLOBAL, KINDS, SWA, export_layout, position_start, row_bytes

FP8 = "f8_e4m3"
SOURCE_TYPES = {"fp16": TYPE["f16"][0], "fp8": TYPE[FP8][0]}
TARGET_FORMATS = {**FORMATS, "fp8": (FP8, FP8)}
RANGE = struct.Struct("<4Q64s")


def buffered_fp16_slots(base, lengths, offsets, capacity):
    """Address FP16 sections within an exported staging allocation."""
    slots = []
    end = 0
    for n, offset in zip(lengths, offsets, strict=True):
        sections, size = export_layout(n)
        if type(offset) is not int or offset < end or offset + size > capacity:
            raise ValueError("Batch staging ranges overlap or exceed the arena")
        end = offset + size
        slots.append({(layer, kind): [(first, n - first, base + offset + sections[layer, name],
                                      row_bytes(layer), SOURCE_TYPES["fp16"])]
                      for layer in (*GLOBAL, *SWA) for kind, name in enumerate(KINDS)
                      for first in (position_start(layer, n),)})
    return slots


def prompt_ids(n, variant=0):
    seed = SAVED_PROMPT_IDS
    if n < len(seed):
        raise ValueError("Use at least 82 input tokens")
    body = seed[4:-5]
    if variant:
        shift = variant % len(body)
        body = body[shift:] + body[:shift]
        return seed[:4] + (body * ((n - 9) // len(body) + 1))[:n - 9] + seed[-5:]
    extra = n - len(seed)
    return seed[:-5] + (body * (extra // len(body) + 1))[:extra] + seed[-5:]


@contextmanager
def open_receive_plan(dev, path, n, pair):
    with open_receive_plans(dev, [(path, n)], pair) as plans:
        yield plans[0]


@contextmanager
def open_receive_plans(dev, requests, pair):
    mapped, capacities, spans = {}, {}, {}
    with ExitStack() as opened:
        plans = [_read_receive_plan(dev, path, n, pair, opened, mapped, capacities, spans)
                 for path, n in requests]
        for ranges in spans.values():
            ranges.sort()
            if any(previous[1] > current[0] for previous, current in zip(ranges, ranges[1:])):
                raise ValueError("llama.cpp exported overlapping destination KV rows")
        yield plans


def _read_receive_plan(dev, path, n, pair, opened, mapped, capacities, spans):
    payload = path.read_bytes()
    if payload[:4] != b"KVD1" or (len(payload) - 4) % RANGE.size:
        raise ValueError("Invalid llama.cpp receive descriptors")
    _, placements, total = plan(n, pair)
    layouts = [(layer, kind) for group in (GLOBAL, SWA) for kind in range(2) for layer in group]
    ranges = list(RANGE.iter_unpack(payload[4:]))
    index = used = logical = 0
    by_layer = {}
    for offset, size, device_offset, capacity, handle in ranges:
        if (offset != logical or not 0 < size <= total - logical or index >= len(placements)
                or not 0 < capacity or device_offset + size > capacity):
            raise ValueError("Receive descriptor exceeds its CUDA allocation or is out of order")
        if handle not in mapped:
            mapped[handle] = opened.enter_context(dev.open_handle(handle, dev.uuid))
            capacities[handle] = capacity
        if capacities[handle] != capacity:
            raise ValueError("Conflicting sizes for one CUDA allocation")
        spans.setdefault(handle, []).append((device_offset, device_offset + size))
        layer, kind = layouts[index]
        placement = placements[index]
        first = position_start(layer, n)
        width = placement.target_bytes // (n - first)
        if size % width or used + size > placement.target_bytes:
            raise ValueError("Receive descriptor must cover complete KV rows in one section")
        by_layer.setdefault((layer, kind), []).append((
            first + used // width, size // width, mapped[handle] + device_offset, width, placement.dtype,
        ))
        used += size
        logical += size
        if used == placement.target_bytes:
            index += 1
            used = 0
    if logical != total or index != len(placements):
        raise ValueError("Incomplete llama.cpp receive slots")
    return by_layer


def plan_page_writes(destinations, live_pages, n):
    """Return copies or fused conversions, including discontinuous SWA pages."""
    commands = []
    for section, targets in destinations.items():
        layer, _ = section
        width = row_bytes(layer) // 2
        spans = live_pages[section]
        index = 0
        covered = position_start(layer, n)
        for position, rows, dst, dest_width, dest_type in targets:
            if position != covered:
                raise ValueError("Destination slots skip a KV position")
            stop = position + rows
            while position < stop:
                if index >= len(spans):
                    raise ValueError("Missing live TRT source page")
                first, count, src, elem_size = spans[index]
                if not first <= position < first + count:
                    raise ValueError("Live TRT pages do not cover the requested KV position")
                chunk = min(stop, first + count) - position
                offset = position - first
                commands.append((dst, src + offset * width * elem_size, chunk * width, chunk * dest_width, dest_type))
                dst += chunk * dest_width
                position += chunk
                if position == first + count:
                    index += 1
            covered = stop
        if covered != n or index != len(spans):
            raise ValueError("The last live KV page was not consumed")
    return commands
