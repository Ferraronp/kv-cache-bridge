"""Locate existing weights or prepare the text-only W8A16 and Q8_0 models."""
from dataclasses import dataclass
import json
from pathlib import Path

from .config import SUPPORT, sha256

BASE_REPO = "google/gemma-4-E4B-it"
GGUF_REPO = "ggml-org/gemma-4-E4B-it-GGUF"
GGUF_FILENAME = "gemma-4-E4B-it-Q8_0.gguf"


@dataclass(frozen=True)
class Models:
    trt: Path
    gguf: Path


def prepare_models(run, trt_env, *, hf_token=""):
    cfg = run.config
    py, cache = cfg.trt_python, cfg.model_cache
    env = dict(trt_env)
    if hf_token:
        env["HF_TOKEN"] = hf_token
    download = [py, "-u", SUPPORT / "download_model.py"]
    if cfg.prepared_w8a16:
        model = Path(cfg.prepared_w8a16).expanduser()
        if not (model / "config.json").is_file() or not (model / "hf_quant_config.json").is_file():
            raise ValueError(f"Expected a W8A16 Hugging Face checkpoint directory: {model}")
    else:
        if not cfg.auto_export_w8a16:
            raise RuntimeError("Set prepared_w8a16 or enable auto_export_w8a16")
        model = cache / "gemma4_w8a16_streamed"
        raw = cache / "original_gemma4_hf"
        run.logged("hf-tools", [py, "-m", "pip", "install", "huggingface_hub", "safetensors"],
                   env=env, timeout=360)
        if not (raw / "config.json").exists() or not list(raw.glob("*.safetensors")):
            if not env.get("HF_TOKEN"):
                raise RuntimeError("Set the HF_TOKEN secret in Colab and grant it access to the Gemma model")
            run.logged("hf-original-download", [*download, "hf", BASE_REPO, "main", raw], env=env, timeout=7200)
        export_env = dict(env, GEMMA_ORIGINAL_HF_REPO=BASE_REPO, PYTHONUNBUFFERED="1", GEMMA_EXPORT_CHUNK_MIB="16",
                          OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        run.logged("hf-w8a16-export", [py, "-u", SUPPORT / "export_w8a16.py", raw, model],
                   env=export_env, timeout=7200)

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

    if cfg.existing_gguf:
        gguf = Path(cfg.existing_gguf).expanduser()
    else:
        receipt = run.output / "gguf_download.json"
        run.logged("download-gguf-base", [*download, "gguf", GGUF_REPO, "main", GGUF_FILENAME,
                   cfg.cache_dir / "gguf", receipt], env=env, timeout=7200)
        gguf = Path(json.loads(receipt.read_text())["file"])
    if not gguf.is_file() or gguf.stat().st_size <= 512 * 1024**2:
        raise ValueError(f"Incomplete GGUF: {gguf}")
    with gguf.open("rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"Expected GGUF weights: {gguf}")
    run.json("models.json", {"trt_model_dir": str(model), "trt_config_sha256": sha256(model / "config.json"),
                             "gguf": str(gguf), "gguf_bytes": gguf.stat().st_size, "lora": False})
    print(f"TRT weights: {model}\nllama.cpp weights: {gguf}", flush=True)
    return Models(model, gguf)
