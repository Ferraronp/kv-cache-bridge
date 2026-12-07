"""GPU-only handoff routes over one live TRT request and one llama.cpp slot."""
from contextlib import ExitStack
from hashlib import sha256
from time import perf_counter

from .bench_layout import plan
from .kv_layout import GLOBAL, SWA, position_start, row_bytes
from .resident_layout import plan_page_writes

ROUTES = ("direct", "a", "ab")


def destination_hash(dev, destinations):
    """Diagnostic host read after CUDA events, ordered by logical layer and row."""
    h = sha256()
    for group in (GLOBAL, SWA):
        for kind in range(2):
            for layer in group:
                for _, rows, ptr, width, _ in destinations[layer, kind]:
                    size = rows * width
                    for offset in range(0, size, 4 << 20):
                        h.update(dev.download(ptr + offset, min(4 << 20, size - offset)))
    return h.hexdigest()


def _linear_slots(destinations, n, base, source_type, elem_size):
    """Use the same layer/K/V order for both staging buffers and the receiver."""
    slots, offset = {}, 0
    for section, runs in destinations.items():
        layer = section[0]
        _, _, _, target_width, target_type = runs[0]
        width = row_bytes(layer) // 2 * elem_size if source_type is not None else target_width
        start = position_start(layer, n)
        rows = n - start
        slots[section] = [(start, rows, base + offset, width, source_type if source_type is not None else target_type)]
        offset += rows * width
    return slots, offset


def _as_pages(slots):
    return {section: [(first, rows, ptr, width // (row_bytes(section[0]) // 2))]
            for section, [(first, rows, ptr, width, _)] in slots.items()}


def transfer(dev, directory, destinations, pages, n, pair, source_type, elem_size, route):
    if route not in ROUTES:
        raise ValueError(f"Unknown transfer route {route}")
    layout = [(layer, kind) for layers in (GLOBAL, SWA) for kind in range(2) for layer in layers]
    dest = {section: destinations[section] for section in layout}
    source_size = sum(row_bytes(layer) // 2 * elem_size * (n - position_start(layer, n)) for layer, _ in layout)
    target_size = plan(n, pair)[2]
    start = perf_counter()
    phases = []
    a_size = source_size if route != "direct" else 0
    b_size = target_size if route == "ab" else 0
    with ExitStack() as buffers:
        if a_size:
            a = buffers.enter_context(dev.allocate(a_size, directory / "stage-a.handle"))
            a_slots, size = _linear_slots(dest, n, a, source_type, elem_size)
            if size != a_size:
                raise RuntimeError("Incorrect source staging size")
            phases.append(("source_to_a", source_type, plan_page_writes(a_slots, pages, n)))
            pages = _as_pages(a_slots)
        if b_size:
            b = buffers.enter_context(dev.allocate(b_size, directory / "stage-b.handle"))
            b_slots, size = _linear_slots(dest, n, b, None, elem_size)
            if size != b_size:
                raise RuntimeError("Incorrect destination staging size")
            phases.append(("convert", source_type, plan_page_writes(b_slots, pages, n)))
            copies = []
            for section, [(first, _, src, width, dtype)] in b_slots.items():
                for pos, rows, dst, dst_width, dst_type in dest[section]:
                    if (width, dtype) != (dst_width, dst_type):
                        raise RuntimeError("B and receiver have different layouts")
                    copies.append((dst, src + (pos - first) * width, 0, rows * width, dtype))
            phases.append(("b_to_destination", None, copies))
        else:
            phases.append(("convert", source_type, plan_page_writes(dest, pages, n)))
        timings = {}
        for name, src_type, commands in phases:
            stats = {"d2d_copies": 0, "d2d_bytes": 0, "conversion_kernels": 0}
            with dev.live_phase("kv_experiment_stage/" + name, stats) as place:
                for dst, src, values, size, dtype in commands:
                    if src_type is None or src_type == dtype:
                        stats["d2d_copies"] += 1
                        stats["d2d_bytes"] += size
                    else:
                        stats["conversion_kernels"] += 1
                    place(dst, src, values, size, dtype if src_type is None else src_type, dtype)
            timings[name] = stats
    convert = timings["convert"]
    cuda = convert["cuda_event_ms"]
    return {"source_payload_bytes": source_size, "destination_payload_bytes": target_size, "route": route,
            "intermediate_requested_bytes": a_size + b_size, "stage_a_bytes": a_size, "stage_b_bytes": b_size,
            "wall_ms": (perf_counter() - start) * 1000,
            "cuda_event_ms": sum(stage["cuda_event_ms"] for stage in timings.values()),
            "conversion_wall_ms": convert["wall_ms"], "conversion_cuda_ms": cuda,
            "effective_conversion_gb_s": (source_size + target_size) / (cuda * 1e6) if cuda > 0 else None,
            "source_payload_gb_s": source_size / (cuda * 1e6) if cuda > 0 else None,
            **{key: sum(stage[key] for stage in timings.values()) for key in ("d2d_copies", "d2d_bytes", "conversion_kernels")},
            "stages": timings}
