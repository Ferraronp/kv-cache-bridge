"""Configuration and paths for a Colab experiment."""
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import subprocess

from .bench_layout import EXPORT_MODES, FORMATS
from .kv_layout import MAX_PROMPT_TOKENS, save_json

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SUPPORT = Path(__file__).resolve().parent / "support"
STATE_DIR = Path(os.environ.get("KV_BRIDGE_STATE", "/content/kv-cache-bridge-state"))
SUPPORTED_SMS = {(8, 6), (8, 9)}
SHORT_LENGTHS = (82, 128, 256, 512)
LONG_LENGTHS = (*SHORT_LENGTHS, 1024, 2048, 4096)
TRT_VERSION = "1.3.0rc20"
T512_CONTEXT = 4352
T512_CHUNK_TOKENS = 512
T512_ATTENTION = "VANILLA / Efficient SDPA (SM86/SM89)"
TRT_PREFILL_MODES = ("chunked", "single-pass", "direct-kv")
LLAMA_COMMIT = "9125a2ebe8e5a38f0f4232170c134a29ed730b66"


def prefill_controls(mode, context):
    if mode not in TRT_PREFILL_MODES:
        raise ValueError(f"Choose a TRT prefill mode from {TRT_PREFILL_MODES}")
    chunked = mode == "chunked"
    return {"prefill_mode": mode, "chunked_prefill": chunked,
            "prefill_chunk_tokens": T512_CHUNK_TOKENS if chunked else context}


@dataclass(frozen=True)
class Config:
    prepared_w8a16: Path | None = None
    existing_gguf: Path | None = None
    auto_export_w8a16: bool = True
    lengths: tuple[int, ...] = SHORT_LENGTHS
    formats: tuple[str, ...] = tuple(FORMATS)
    repeats: int = 5
    decode_tokens: int = 128
    warm_tokens: int = 16
    warm_seed: int = 2026
    prefill_chunk_tokens: int = T512_CHUNK_TOKENS
    export_mode: str = "metrics"
    compare_logits: bool = True
    profile_cuda: bool = False
    kv_pool_fraction: float = 0.12
    trt_timeout: int = 3600
    llama_timeout: int = 1800
    pipeline_timeout: int = 14400
    cache_dir: Path = STATE_DIR / "cache"
    model_cache: Path = STATE_DIR / "models"
    output_root: Path = STATE_DIR / "runs"
    trt_env_dir: Path = STATE_DIR / "trt-env"

    def __post_init__(self):
        if not self.lengths or len(set(self.lengths)) != len(self.lengths) or not all(
            82 <= n <= MAX_PROMPT_TOKENS for n in self.lengths
        ):
            raise ValueError(f"Select distinct prompt lengths between 82 and {MAX_PROMPT_TOKENS}")
        if (not self.formats or len(set(self.formats)) != len(self.formats)
                or any(name not in FORMATS for name in self.formats)):
            raise ValueError(f"Select distinct cache formats from {tuple(FORMATS)}")
        if self.compare_logits and self.formats[0] != "fp16":
            raise ValueError("Logit comparisons require fp16 as the first format")
        if self.export_mode not in EXPORT_MODES:
            raise ValueError(f"Select an export mode from {EXPORT_MODES}")
        if self.prefill_chunk_tokens != T512_CHUNK_TOKENS:
            raise ValueError("T512 requires a 512-token prefill budget")
        if not 1 <= self.decode_tokens <= 128 or self.repeats < 1 or self.warm_tokens < 1:
            raise ValueError("Set positive repeat and warmup counts and 1–128 decode steps")

    @classmethod
    def smoke(cls, **kwargs):
        return cls(lengths=(82, 512), repeats=1, decode_tokens=16, **kwargs)

    @property
    def context(self):
        return ((max(self.lengths) + self.decode_tokens + 255) // 256) * 256

    @property
    def trt_python(self):
        return self.trt_env_dir / "bin/python"


@dataclass(frozen=True)
class Run:
    config: Config
    output: Path
    sm: tuple[int, int]

    @classmethod
    def start(cls, config: Config):
        gpu = subprocess.check_output(
            ["nvidia-smi", "--id=0", "--query-gpu=name,compute_cap,memory.total,driver_version",
             "--format=csv,noheader"], text=True
        ).strip()
        name, capability, memory, driver = (part.strip() for part in gpu.split(","))
        sm = tuple(map(int, capability.split(".")))
        if sm not in SUPPORTED_SMS:
            raise RuntimeError(f"Select RTX 3060 (SM86) or L4 (SM89). Found {gpu}")
        if int(driver.split(".")[0]) < 580:
            raise RuntimeError(f"The CUDA 13 runtime requires NVIDIA driver R580 or newer. Found {driver}")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output = config.output_root / stamp
        output.mkdir(parents=True)
        config.cache_dir.mkdir(parents=True, exist_ok=True)
        config.model_cache.mkdir(parents=True, exist_ok=True)
        print(gpu, "\nOutput:", output)
        run = cls(config, output, sm)
        run.json("gpu.json", {"name": name, "compute_capability": capability, "memory": memory, "driver": driver})
        return run

    def json(self, name, value):
        path = self.output / name
        save_json(path, value)
        return path

    def logged(self, name, args, *, env=None, timeout=3600, check=True):
        log = self.output / f"{name}.log"
        print(f"▶ {name} → {log.name}", flush=True)
        with log.open("w", encoding="utf-8") as output:
            try:
                code = subprocess.run(list(map(str, args)), env=env, stdout=output, stderr=subprocess.STDOUT,
                                      timeout=timeout).returncode
            except subprocess.TimeoutExpired:
                code = 124
                output.write(f"\nTIMEOUT after {timeout}s\n")
        with log.open("rb") as f:
            f.seek(max(0, log.stat().st_size - 2400))
            print(f"{name}: exit {code}\n{f.read().decode(errors='replace')}", flush=True)
        if check and code:
            raise RuntimeError(f"{name} exited with code {code}. See {log}")
        return code


def environment():
    env = os.environ.copy()
    # Workers run in a separate Python environment. Import the same checkout.
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(PROJECT_ROOT), env.get("PYTHONPATH"))))
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env.pop("GGML_CUDA_ENABLE_UNIFIED_MEMORY", None)
    env.setdefault("HF_HOME", str(STATE_DIR / "hf"))
    env.setdefault("UV_PYTHON_INSTALL_DIR", str(STATE_DIR / "python"))
    env.setdefault("UV_CACHE_DIR", str(STATE_DIR / "uv-cache"))
    env.setdefault("PIP_CACHE_DIR", str(STATE_DIR / "pip-cache"))
    env.setdefault("TRITON_CACHE_DIR", str(STATE_DIR / "triton-cache"))
    env.setdefault("FLASHINFER_WORKSPACE_BASE", str(STATE_DIR / "flashinfer"))
    return env


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()
