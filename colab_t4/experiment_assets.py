"""Attach the benchmark to an already prepared Colab state directory."""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import zipfile

from .config import PROJECT_ROOT, TRT_VERSION, sha256 as file_sha256
from .cuda_assets import CudaRuntime, missing_libraries
from .ipc_util import read_json
from .models import GGUF_FILENAME, Models, cached_t512_checkpoint
from .resident_assets import COMMIT, TAG
from .resident_layout import TARGET_FORMATS
from .support.patch_ple import CPU_METHODS, MODEL_FILE, STOCK_FORWARD
from .trt_runtime import INSTALLED_TRT_IDENTITY, WHEEL, cuda_13_home, runtime_environment

BASE_ADAPTER = "adapter-df9c692f5463c6b9"


def reuse_trt(run):
    if run.sm == (7, 5):
        from .trt_sm75_runtime import reuse_trt as reuse_sm75
        return reuse_sm75(run)
    cfg = run.config
    wheel = cfg.cache_dir / "trt-wheels" / WHEEL
    receipt = cfg.trt_env_dir / "kv-bridge-runtime.json"
    if not (cfg.trt_python.is_file() and receipt.is_file() and wheel.is_file()):
        raise FileNotFoundError("Existing SM89 TRT runtime receipt, Python, or official wheel is missing")
    identity = read_json(receipt)
    env, toolkit, sites = runtime_environment(cfg, cuda_13_home())
    installed = subprocess.check_output([cfg.trt_python, "-c", INSTALLED_TRT_IDENTITY],
                                        env=env, text=True, timeout=30)
    if identity.get("wheel") != WHEEL or json.loads(installed) != [TRT_VERSION, identity.get("sha256")]:
        raise RuntimeError("Installed TRT package differs from its existing runtime receipt")
    with zipfile.ZipFile(wheel) as archive:
        stock = archive.read(MODEL_FILE).decode("utf-8")
    expected = sha256(stock.replace(STOCK_FORWARD, CPU_METHODS, 1).encode()).hexdigest()
    if stock.count(STOCK_FORWARD) != 1 or file_sha256(sites / MODEL_FILE) != expected:
        raise RuntimeError("Existing TRT runtime does not have the supported CPU PLE patch")
    env["TRTLLM_PLE_LOADER_PATCH_SHA256"] = expected
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    run.json("reused_runtime.json", {**identity, "cuda_home": str(toolkit), "ple_sha256": expected})
    return env


def reuse_trt_checkpoint(run, trt=None):
    if trt is None:
        trt = cached_t512_checkpoint(run.config.model_cache)
        if trt is None:
            raise FileNotFoundError(f"No prepared W8A16 checkpoint in {run.config.model_cache}. "
                                    "Pass --trt-model with its directory.")
    if not (trt / "config.json").is_file() or not (trt / "hf_quant_config.json").is_file():
        raise FileNotFoundError("Cached TRT checkpoint is incomplete")
    return trt.resolve()


def reuse_gguf(run, gguf=None):
    if gguf is None:
        candidates = [p for p in (run.config.cache_dir / "gguf").glob(f"*/{GGUF_FILENAME}") if p.is_file()]
        gguf = max(candidates, key=lambda p: p.stat().st_mtime, default=None)
    if gguf is None or not gguf.is_file():
        raise FileNotFoundError("Cached GGUF missing. Pass --gguf with an existing file.")
    with gguf.open("rb") as file:
        if file.read(4) != b"GGUF" or gguf.stat().st_size < 512 * 1024**2:
            raise ValueError("Existing GGUF is incomplete")
    return gguf.resolve()


def reuse_models(run, trt=None, gguf=None):
    trt = reuse_trt_checkpoint(run, trt)
    gguf = reuse_gguf(run, gguf)
    text = read_json(trt / "config.json")
    text = text.get("text_config") or text
    run.json("models.json", {"trt": str(trt), "gguf": str(gguf.resolve()),
                            "gguf_bytes": gguf.stat().st_size,
                            "trt_max_position_embeddings": text.get("max_position_embeddings")})
    return Models(trt, gguf)


def reuse_cuda(run, trt_env):
    sm = "".join(map(str, run.sm))
    cache = run.config.cache_dir / ("buffered-sm75" if sm == "75" else "resident")
    # Prefer the adapter installed by the original resident notebook. Other complete
    # resident builds with the same source commit also ship the same bridge ABI.
    adapters = [cache / BASE_ADAPTER, *sorted(cache.glob("adapter-*"))]
    for adapter in dict.fromkeys(adapters):
        source = adapter / "source"
        if not all((adapter / p).is_file() for p in ("built", "libllama.so", "libkv_cuda.so", f"kv_live_sm{sm}.cubin")):
            continue
        rev = subprocess.run(["git", "-C", source, "rev-parse", "HEAD"], text=True, capture_output=True)
        if rev.returncode == 0 and rev.stdout.strip() == COMMIT:
            break
    else:
        raise FileNotFoundError(f"Existing b13030 CUDA adapter for SM{sm} missing. Enable asset preparation.")
    backends = list((cache / TAG).rglob("libggml-cuda.so"))
    if not backends:
        raise FileNotFoundError(f"Existing CUDA backend missing under {cache / TAG}")
    backend, = backends
    stock = backend.parent
    cudart = sorted({str(p.parent) for p in (cache / "cuda-12.8").rglob("libcu*.so.12")})
    dirs = [str(adapter), str(stock), *cudart]
    env = dict(trt_env, LLAMA_KV_BACKEND_DIR=str(stock), GGML_CUDA_DISABLE_GRAPHS="1", LLAMA_ATTN_ROT_DISABLE="1")
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [*dirs, trt_env.get("LD_LIBRARY_PATH")]))
    missing = missing_libraries(backend, env)
    if missing:
        raise RuntimeError(f"Existing llama.cpp CUDA backend dependencies missing: {missing}")

    native = PROJECT_ROOT / "native"
    names = ("llama_bench.cpp", "llama_experiments.inc", "llama_batch.inc", "kv_live.h", "kv_cuda.h")
    key = sha256(adapter.name.encode() + b"".join((native / name).read_bytes() for name in names)).hexdigest()[:16]
    build = cache / f"experiments-{key}"
    build.mkdir(parents=True, exist_ok=True)
    runner = build / "kv_llama_experiment"
    bridge = adapter / "libkv_cuda.so"
    cubin = adapter / f"kv_live_sm{sm}.cubin"
    if not runner.is_file():
        with TemporaryDirectory(dir=build) as tmp:
            pending = Path(tmp) / runner.name
            linker = [f"-Wl,-rpath-link,{p}" for p in env["LD_LIBRARY_PATH"].split(":")]
            run.logged("experiment-build-runner", ["g++", "-std=c++17", "-O2", "-Wno-deprecated-declarations",
                       "-DKV_RESIDENT", "-DKV_EXPERIMENTS", "-I", source / "include",
                       "-I", source / "ggml/include", native / "llama_bench.cpp", "-L", adapter,
                       "-L", stock, *linker, "-lllama", "-lkv_cuda", "-lggml", "-lggml-base", "-o", pending],
                       env=env, timeout=300)
            pending.replace(runner)
    unresolved = subprocess.check_output(["ldd", "-r", runner], env=env, text=True, stderr=subprocess.STDOUT)
    if "not found" in unresolved or "undefined symbol" in unresolved:
        raise RuntimeError(f"Unresolved experiment runner libraries:\n{unresolved}")
    run.json("experiment_build.json", {"adapter": str(adapter), "runner": str(runner), "llama_commit": COMMIT})
    return CudaRuntime(bridge, runner, cubin, env, dirs)


def probe(run, cuda, targets):
    supported = {}
    for target in targets:
        name = f"experiment-flash-{target}"
        code = run.logged(name, [cuda.runner, "--check-flash", *TARGET_FORMATS[target]], env=cuda.env,
                          timeout=180, check=False)
        supported[target] = {"status": "passed" if code == 0 else "unsupported_or_failed", "log": name + ".log"}
    supports_fp8 = run.sm != (7, 5) and run.logged(
        "experiment-ipc", [sys.executable, "-u", "-m", "colab_t4.resident_assets",
                           cuda.bridge, cuda.cubin, run.output / "fp8_roundtrip.json"],
        env=cuda.env, timeout=150, check=False) == 0
    if supports_fp8:
        uuid = read_json(run.output / "fp8_roundtrip.json")["cuda"]["uuid"]
    else:
        # Test plain CUDA IPC independently so a failed FP8 conversion does not
        # prevent a supported FP16 experiment from running.
        run.logged("experiment-ipc-fp16", [sys.executable, "-u", "-m", "colab_t4.ipc_util",
                   "probe", cuda.bridge, run.output],
                   env=cuda.env, timeout=150)
        uuid = read_json(run.output / "ipc_probe.json")["uuid"]
        if "fp8" in supported:
            supported["fp8"] = {"status": "unsupported_or_failed", "log": "experiment-ipc.log"}
    run.json("target_support.json", supported)
    fp8 = "ipc_preflight_passed; TRT page dtype verified per request" if supports_fp8 else (
        "unsupported_on_sm75" if run.sm == (7, 5) else "probe_failed")
    run.json("source_support.json", {"fp16": "ipc_preflight_passed", "fp8": fp8})
    return uuid, supported, supports_fp8
