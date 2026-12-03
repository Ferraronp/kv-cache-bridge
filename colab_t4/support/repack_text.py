"""Create a text-only Gemma4 W8A16 HF checkpoint with bounded RAM and no re-quantization.

Source: multimodal Gemma4 W8A16 safetensors folder from our streamed exporter.
Destination: separate flat Gemma4ForCausalLM checkpoint. No original file modification.

Tensor bytes are copied exactly (including int8 weights and FP16 weight scales).
"""
from __future__ import annotations

import json
import os
import shutil
import struct
import sys
from pathlib import Path

CHUNK = 8 * 1024 * 1024
PREFIXES = ("model.language_model.", "language_model.")


def mapped_name(k: str) -> str | None:
    for p in PREFIXES:
        if k.startswith(p):
            return "model." + k[len(p):]
    if k.startswith("model.lm_head."):
        return k[len("model."):]
    if k.startswith("lm_head."):
        return k
    if k.startswith("model.layers.") or k.startswith("model.embed_tokens."):
        # Already flattened text-only checkpoint input.
        return k
    return None


def read_header(path: Path):
    with path.open("rb") as f:
        b = f.read(8)
        if len(b) != 8:
            raise RuntimeError(f"Incomplete safetensors header: {path}")
        n = struct.unpack("<Q", b)[0]
        if not (2 <= n < 128 * 1024 * 1024):
            raise RuntimeError(f"Invalid header size {n} in {path}")
        header = json.loads(f.read(n))
    return header, 8 + n


def describe(src: Path):
    header, base = read_header(src)
    selected = []
    seen = set()
    src_bytes = src.stat().st_size
    for name, meta in sorted(header.items()):
        if name == "__metadata__":
            continue
        new = mapped_name(name)
        if new is None:
            continue
        if new in seen:
            raise RuntimeError(f"Duplicate mapped name: {new}")
        seen.add(new)
        lo, hi = meta["data_offsets"]
        if not 0 <= lo <= hi <= src_bytes - base:
            raise RuntimeError(f"Bad tensor range: {name} {lo}:{hi}")
        selected.append((new, name, meta, lo, hi))
    return selected, base


def stream_copy(fsrc, fdst, size: int):
    remaining = size
    while remaining:
        block = fsrc.read(min(remaining, CHUNK))
        if not block:
            raise EOFError("Unexpected EOF during tensor byte copy")
        fdst.write(block)
        remaining -= len(block)


def trim_shard(src: Path, dest: Path, items, data_base: int):
    header = {"__metadata__": {"format": "pt"}}
    offset = 0
    for new, _old, meta, lo, hi in items:
        header[new] = {"dtype": meta["dtype"], "shape": meta["shape"],
                       "data_offsets": [offset, offset + hi - lo]}
        offset += hi - lo
    raw_header = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    raw_header += b" " * ((-len(raw_header)) % 8)
    tmp = dest.with_suffix(dest.suffix + ".partial")
    print(f"Copy {src.name}: {len(items)} text tensors, {offset/1024**3:.3f} GiB", flush=True)
    with src.open("rb") as reader, tmp.open("wb") as writer:
        writer.write(struct.pack("<Q", len(raw_header)))
        writer.write(raw_header)
        copied = 0
        for i, (_new, _old, _meta, lo, hi) in enumerate(items):
            reader.seek(data_base + lo)
            stream_copy(reader, writer, hi - lo)
            copied += hi - lo
            if i and i % 50 == 0:
                print(f"  {i}/{len(items)} tensors, {copied/1024**3:.2f} GiB copied", flush=True)
        writer.flush()
        os.fsync(writer.fileno())
    expected = 8 + len(raw_header) + offset
    assert tmp.stat().st_size == expected, (tmp.stat().st_size, expected)
    # Validate the header and all offsets without materializing tensors.
    from safetensors import safe_open
    with safe_open(tmp, framework="pt", device="cpu") as f:
        assert set(f.keys()) == {v[0] for v in items}
    tmp.replace(dest)
    return offset


def run(source: Path, destination: Path):
    if not source.is_dir() or not (source / "hf_quant_config.json").is_file():
        raise RuntimeError("Source must be completed HF W8A16 checkpoint")
    complete = source / "complete.json"
    if not complete.is_file() or json.loads(complete.read_text()).get("status") != "experimental_w8a16_export":
        raise RuntimeError("Source W8A16 export is not marked complete")
    original = json.loads((source / "config.json").read_text())
    if original.get("model_type") != "gemma4" or not isinstance(original.get("text_config"), dict):
        raise RuntimeError("Expected multimodal Gemma4 config with text_config")
    textcfg = dict(original["text_config"])
    if textcfg.get("model_type") != "gemma4_text":
        raise RuntimeError("Wrong inner model_type: " + str(textcfg.get("model_type")))
    if textcfg.get("num_kv_shared_layers") != 18 or textcfg.get("num_hidden_layers") != 42:
        raise RuntimeError("Unexpected Gemma4 E4B architecture")
    textcfg.update(architectures=["Gemma4ForCausalLM"], dtype="float16", torch_dtype="float16")
    if original.get("transformers_version"):
        textcfg["transformers_version"] = original["transformers_version"]
    sources = sorted(source.glob("*.safetensors"))
    if not sources:
        raise RuntimeError("No W8A16 safetensors files found")
    plans = []
    all_names = set()
    total = 0
    for f in sources:
        items, base = describe(f)
        if items:
            for new, _old, _meta, lo, hi in items:
                if new in all_names:
                    raise RuntimeError("Duplicate weight name: " + new)
                all_names.add(new)
                total += hi - lo
            plans.append((f, items, base))
    # Catch accidental empty/partial sources before creating destination.
    needed = ["model.embed_tokens.weight", "model.layers.0.mlp.down_proj.weight",
              "model.layers.23.mlp.down_proj.weight", "model.layers.41.mlp.down_proj.weight"]
    missing = [k for k in needed if k not in all_names]
    if missing:
        raise RuntimeError(f"Missing expected language tensors: {missing}")
    if total <= 0 or not plans:
        raise RuntimeError("No text model tensors found")
    if source.resolve() == destination.resolve():
        raise RuntimeError("Destination must be separate from source")
    destination.mkdir(parents=True, exist_ok=True)
    marker = destination / "text_only_complete.json"
    if marker.is_file():
        state = json.loads(marker.read_text())
        if state.get("source_dir") == str(source.resolve()) and all(
            (destination / f.name).exists() for f, _, _ in plans
        ):
            print("✓ Text-only checkpoint already prepared:", destination, flush=True)
            return state
        raise RuntimeError("Destination has a different complete checkpoint; use another directory")
    usage = shutil.disk_usage(destination)
    available = usage.free
    need = total + 400 * 1024 * 1024
    if available < need:
        raise OSError(f"Insufficient disk for text-only copy: need {need/1024**3:.2f} GiB, free {available/1024**3:.2f} GiB")
    for extra in source.iterdir():
        if extra.is_file() and extra.suffix in (".json", ".jinja", ".txt", ".model") and extra.name not in (
            "config.json", "model.safetensors.index.json", "complete.json", "text_only_complete.json"
        ):
            shutil.copy2(extra, destination / extra.name)
    (destination / "config.json").write_text(json.dumps(textcfg, ensure_ascii=False, indent=2) + "\n")
    weight_map = {}
    output_bytes = {}
    for f, items, base in plans:
        destfile = destination / f.name
        if not destfile.exists():
            trim_shard(f, destfile, items, base)
        else:
            # If resuming, check tensor names and raw payload size before trusting this shard.
            h, body = read_header(destfile)
            actual = {k for k in h if k != "__metadata__"}
            expected = {x[0] for x in items}
            payload = sum(x[4] - x[3] for x in items)
            if actual != expected or destfile.stat().st_size - body != payload:
                raise RuntimeError(f"Existing destination shard mismatch: {destfile}")
            print("✓ Reuse verified text shard:", f.name, flush=True)
        for new, _old, meta, lo, hi in items:
            weight_map[new] = f.name
        output_bytes[f.name] = destfile.stat().st_size
    (destination / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": total}, "weight_map": weight_map}, indent=2) + "\n"
    )
    state = {
        "status": "text_only_w8a16_ready", "source_dir": str(source.resolve()),
        "destination": str(destination.resolve()), "source_multimodal": True,
        "architecture": textcfg["architectures"][0], "model_type": textcfg["model_type"],
        "tensors": len(weight_map), "tensor_bytes": total, "tensor_gib": round(total/1024**3, 3),
        "shard_files": output_bytes, "quant": "W8A16_weights_FP16_KV_no_requantization",
    }
    marker.write_text(json.dumps(state, indent=2) + "\n")
    print("SUCCESS", json.dumps(state, ensure_ascii=False), flush=True)
    return state


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
