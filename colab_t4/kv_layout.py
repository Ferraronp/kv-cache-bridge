"""Gemma 4 E4B source KV geometry, with absolute positions per attention pool."""
import json
from pathlib import Path

GLOBAL = (5, 11, 17, 23)
SWA = tuple(layer for layer in range(24) if layer not in GLOBAL)
KINDS = ("k", "v")
SWA_WINDOW = 512
MAX_PROMPT_TOKENS = 4096
MAX_EXPERIMENT_PROMPT = 32768
ALIGNMENT = 2 * 1024**2


def row_bytes(layer):
    return 2048 if layer in GLOBAL else 1024


def position_start(layer, n):
    return 0 if layer in GLOBAL else max(0, n - SWA_WINDOW)


def export_layout(n):
    if not 2 <= n <= MAX_EXPERIMENT_PROMPT:
        raise ValueError(f"Unsupported prompt length {n}")
    offsets = {}
    cursor = 0
    for layer in range(24):
        size = (n - position_start(layer, n)) * row_bytes(layer)
        for kind in KINDS:
            offsets[layer, kind] = cursor
            cursor += size
    return offsets, cursor


def page_spans(page_ids, start, stop, page_size, physical_pages, layer):
    """Yield the resident page slices for absolute positions [start, stop)."""
    if not 0 <= start < stop or page_size < 1:
        raise ValueError("Invalid logical KV positions")
    spans = []
    used = set()
    for block in range(start // page_size, (stop - 1) // page_size + 1):
        if block >= len(page_ids):
            raise RuntimeError(f"Layer {layer}: missing page for logical block {block}")
        pid = int(page_ids[block])
        if not 0 <= pid < physical_pages or pid in used:
            raise RuntimeError(f"Layer {layer}: invalid or aliased page {pid} for logical block {block}")
        used.add(pid)
        first = max(start, block * page_size)
        end = min(stop, (block + 1) * page_size)
        spans.append((pid, first - block * page_size, first, end - first))
    return spans


def save_json(path, value):
    path = Path(path)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    pending.replace(path)
