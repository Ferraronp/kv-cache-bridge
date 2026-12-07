"""Reuse the T512 checkpoint or restore its CT-to-ModelOpt W8A16 weights."""
from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .config import SUPPORT, sha256
from .kv_layout import save_json

T512_MODEL_REPO = "Bekten/gemma-4-E4B-it-W8A16"
T512_MODEL_NAME = "gemma4-e4b-w8a16-modelopt-from-ct"
T512_MODEL_FORMAT = "CT_PACK8_TO_TRTLLM_W8A16_TEXTONLY_V1"
GGUF_REPO = "ggml-org/gemma-4-E4B-it-GGUF"
GGUF_FILENAME = "gemma-4-E4B-it-Q8_0.gguf"


@dataclass(frozen=True)
class Models:
    trt: Path
    gguf: Path


def t512_checkpoint(model):
    """Recognize the attachment's completed checkpoint without contacting HF."""
    try:
        receipt = json.loads((model / "conversion_complete.json").read_text())
        index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
        shards = set(index.values())
        if (receipt.get("source") == T512_MODEL_REPO and receipt.get("format") == T512_MODEL_FORMAT
                and receipt.get("source_revision") and receipt.get("status") == "converted_unverified_runtime"
                and "model.embed_tokens_per_layer.weight" in index and shards
                and all(Path(name).name == name and (model / name).is_file()
                        and (model / name).stat().st_size > 100 for name in shards)
                and (model / "config.json").is_file() and (model / "hf_quant_config.json").is_file()):
            return receipt
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        pass
    return None


def cached_t512_checkpoint(cache):
    candidates = [cache / T512_MODEL_NAME]
    candidates.extend(sorted(receipt.parent for receipt in cache.glob("*/conversion_complete.json")))
    return next((path for path in dict.fromkeys(candidates) if t512_checkpoint(path)), None)


def prepare_trt_checkpoint(run, trt_env, *, hf_token=""):
    cfg = run.config
    py, cache = cfg.trt_python, cfg.model_cache
    env = dict(trt_env)
    if hf_token:
        env["HF_TOKEN"] = hf_token
    if cfg.prepared_w8a16:
        model = Path(cfg.prepared_w8a16).expanduser()
        if not (model / "config.json").is_file() or not (model / "hf_quant_config.json").is_file():
            raise ValueError(f"Expected a W8A16 Hugging Face checkpoint directory: {model}")
    else:
        if not cfg.auto_export_w8a16:
            raise RuntimeError("Set prepared_w8a16 or enable auto_export_w8a16")
        model = cached_t512_checkpoint(cache)
        if model is None:
            # A partial checkpoint from an earlier run can remain in place.
            model = cache / T512_MODEL_NAME
            with TemporaryDirectory(prefix="t512-convert-", dir=cache) as temp:
                staging = Path(temp) / T512_MODEL_NAME
                run.logged("t512-checkpoint-convert", [
                    py, "-u", SUPPORT / "convert_ct_w8a16.py", "--source", T512_MODEL_REPO,
                    "--dest", staging, "--receipt", run.output / "t512_conversion.json",
                ], env=dict(env, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"), timeout=10800)
                receipt = t512_checkpoint(staging)
                if not receipt:
                    raise RuntimeError("T512 checkpoint conversion did not produce a complete checkpoint")
                if model.exists() or model.is_symlink():
                    suffix = Path(temp).name.removeprefix("t512-convert-")
                    model = cache / f"{T512_MODEL_NAME}-{suffix}"
                receipt["target"] = str(model)
                save_json(staging / "conversion_complete.json", receipt)
                staging.rename(model)

    config = json.loads((model / "config.json").read_text())
    if config.get("model_type") != "gemma4_text":
        text_model = cache / "gemma4_w8a16_textonly"
        run.logged("hf-text-only-repack", [py, "-u", SUPPORT / "repack_text.py", model, text_model],
                   env=env, timeout=7200)
        model = text_model
        config = json.loads((model / "config.json").read_text())
    if (config.get("model_type"), config.get("architectures")) != ("gemma4_text", ["Gemma4ForCausalLM"]):
        raise RuntimeError("Expected a text-only Gemma4ForCausalLM checkpoint")
    if not (model / "hf_quant_config.json").is_file():
        raise RuntimeError("W8A16 checkpoint is missing hf_quant_config.json")

    converted = t512_checkpoint(model)
    if converted:
        run.json("t512_conversion.json", converted)
    return model


def prepare_gguf(run, trt_env, *, hf_token=""):
    cfg = run.config
    env = dict(trt_env)
    if hf_token:
        env["HF_TOKEN"] = hf_token
    if cfg.existing_gguf:
        gguf = Path(cfg.existing_gguf).expanduser()
    else:
        receipt = run.output / "gguf_download.json"
        run.logged("download-gguf-base", [cfg.trt_python, "-u", SUPPORT / "download_model.py",
                   "gguf", GGUF_REPO, "main", GGUF_FILENAME,
                   cfg.cache_dir / "gguf", receipt], env=env, timeout=7200)
        gguf = Path(json.loads(receipt.read_text())["file"])
    if not gguf.is_file() or gguf.stat().st_size <= 512 * 1024**2:
        raise ValueError(f"Incomplete GGUF: {gguf}")
    with gguf.open("rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"Expected GGUF weights: {gguf}")
    return gguf


def prepare_models(run, trt_env, *, hf_token=""):
    model = prepare_trt_checkpoint(run, trt_env, hf_token=hf_token)
    gguf = prepare_gguf(run, trt_env, hf_token=hf_token)
    converted = t512_checkpoint(model)
    run.json("models.json", {"trt_model_dir": str(model), "trt_config_sha256": sha256(model / "config.json"),
                             "trt_checkpoint_source": converted["source"] if converted else "prepared_w8a16",
                             "trt_checkpoint_revision": converted["source_revision"] if converted else None,
                             "gguf": str(gguf), "gguf_bytes": gguf.stat().st_size})
    print(f"TRT weights: {model}\nllama.cpp weights: {gguf}", flush=True)
    return Models(model, gguf)
