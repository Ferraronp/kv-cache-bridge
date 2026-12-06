"""Prepare the pinned llama.cpp runner and the GPU-specific quantization cubin."""
from dataclasses import dataclass
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
import urllib.request

from .bench_layout import FORMATS
from .config import LLAMA_COMMIT, PROJECT_ROOT, environment, sha256

RELEASE = "https://github.com/ggml-org/llama.cpp/releases/download/b11896"
STOCK_NAME = "llama-b11896-bin-ubuntu-cuda-12.8-x64.tar.gz"
STOCK_SHA = "3e56cb1c4a31326695841d416933e4b404e05e3c00fd0efc81ec5cf07dc2c9b6"
CUDA_NAME = "cudart-llama-b11896-bin-ubuntu-cuda-12.8-x64.tar.gz"
CUDA_SHA = "d35d194f121a3905529877a1c8903db16d103245979f2d59ce14219611262a14"
ASSET = PROJECT_ROOT / "assets/llama-ipc-linux-x86_64-sm75.tar.gz"


@dataclass(frozen=True)
class CudaRuntime:
    bridge: Path
    runner: Path
    cubin: Path
    env: dict[str, str]
    library_dirs: list[str]


def fetch_release_archive(cache, name, digest, *, release=RELEASE):
    archive = cache / "archives" / name
    archive.parent.mkdir(parents=True, exist_ok=True)
    if archive.is_file() and sha256(archive) == digest:
        print("Cached archive:", archive.name, flush=True)
        return archive
    pending = archive.with_suffix(".partial")
    try:
        request = urllib.request.Request(f"{release}/{name}", headers={"User-Agent": "KV-Cache-Bridge-Colab"})
        print("Downloading:", archive.name, flush=True)
        with urllib.request.urlopen(request, timeout=180) as response, pending.open("wb") as target:
            shutil.copyfileobj(response, target, length=8 * 1024**2)
        if sha256(pending) != digest:
            raise RuntimeError(f"SHA-256 mismatch for {name}")
        pending.replace(archive)
    finally:
        pending.unlink(missing_ok=True)
    return archive


def extract_once(archive, destination, digest):
    marker = destination / ".archive_sha256"
    if marker.is_file() and marker.read_text().strip() == digest:
        return
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, mode="r:gz") as tar:
        tar.extractall(destination, filter="data")
    marker.write_text(digest)


def missing_libraries(binary, env):
    output = subprocess.check_output(["ldd", str(binary)], env=env, text=True)
    return [line.strip().split()[0] for line in output.splitlines() if "=> not found" in line]


def prepare_cuda(run):
    if platform.machine().lower() not in {"x86_64", "amd64"}:
        raise RuntimeError("The prebuilt bridge requires Linux x86_64")
    libc = tuple(int(part) for part in platform.libc_ver()[1].split(".")[:2] if part)
    if libc < (2, 39):
        raise RuntimeError("The llama.cpp b11896 CUDA release requires glibc >= 2.39")

    cache = run.config.cache_dir
    stock_root = cache / "llama-b11896"
    extract_once(fetch_release_archive(cache, STOCK_NAME, STOCK_SHA), stock_root, STOCK_SHA)
    backends = list(stock_root.rglob("libggml-cuda.so"))
    if len(backends) != 1:
        raise RuntimeError("Expected one CUDA backend in the llama.cpp release")
    stock_backend, = backends
    stock_dir = stock_backend.parent

    digests = {Path(name).name: digest for digest, name in (
        line.split() for line in ASSET.with_name("SHA256SUMS").read_text().splitlines() if line.strip()
    )}
    digest = digests[ASSET.name]
    if sha256(ASSET) != digest:
        raise RuntimeError(f"SHA-256 mismatch for {ASSET.name}")
    ipc_dir = cache / f"llama-ipc-{digest[:12]}"
    extract_once(ASSET, ipc_dir, digest)
    bridge = ipc_dir / "libkv_cuda.so"
    runner = ipc_dir / "kv_llama"
    sm = "".join(map(str, run.sm))
    cubin = ASSET.with_name(f"kv_quant_sm{sm}.cubin")
    if sha256(cubin) != digests[cubin.name]:
        raise RuntimeError(f"SHA-256 mismatch for {cubin.name}")
    if not all(path.is_file() for path in (bridge, runner)):
        raise FileNotFoundError(f"Incomplete IPC asset in {ipc_dir}")

    env = environment()
    nvcc = shutil.which("nvcc")
    toolkit_dirs = []
    if nvcc:
        root = Path(nvcc).resolve().parent.parent
        env["CUDA_HOME"] = str(root)
        toolkit_dirs = [str(p) for p in (root / "lib64", root / "targets/x86_64-linux/lib") if p.exists()]
    prior = env.get("LD_LIBRARY_PATH")
    env.update(LLAMA_KV_BACKEND_DIR=str(stock_dir), GGML_CUDA_DISABLE_GRAPHS="1", LLAMA_ATTN_ROT_DISABLE="1")
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [str(ipc_dir), str(stock_dir), *toolkit_dirs, prior]))
    cuda_deps = {"libcudart.so.12", "libcublas.so.12", "libcublasLt.so.12"}
    if cuda_deps.intersection(missing_libraries(stock_backend, env) + missing_libraries(bridge, env)):
        cudart_root = cache / "cudart-b11896"
        extract_once(fetch_release_archive(cache, CUDA_NAME, CUDA_SHA), cudart_root, CUDA_SHA)
        cuda_dirs = sorted({str(p.parent) for name in cuda_deps for p in cudart_root.rglob(name)}) + toolkit_dirs
        env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [str(ipc_dir), str(stock_dir), *cuda_dirs, prior]))
    else:
        cuda_dirs = toolkit_dirs
    for executable in (stock_backend, bridge, runner):
        unresolved = missing_libraries(executable, env)
        if unresolved:
            raise RuntimeError(f"{executable.name}: missing libraries {unresolved}")

    run.logged("llama-runtime-libraries", ["ldd", runner], env=env, timeout=40)
    run.logged("llama-backend-check", [runner, "--check-libraries"], env=env, timeout=40)
    if "CUDA0" not in (run.output / "llama-backend-check.log").read_text().split():
        raise RuntimeError("CUDA0 was not registered. See llama-backend-check.log")
    run.json("llama_build.json", {"commit": LLAMA_COMMIT, "release": "b11896", "cuda_release": "12.8",
             "release_sha256": STOCK_SHA, "ipc_bundle_sha256": digest,
             "quant_cubin": cubin.name, "quant_cubin_sha256": digests[cubin.name]})
    probe_dir = run.output / "preflight"
    probe_dir.mkdir(exist_ok=True)
    py = [sys.executable, "-u", "-m"]
    run.logged("cuda-ipc-preflight", [*py, "colab_t4.ipc_util", "probe", bridge, probe_dir], env=env, timeout=160)
    for name in run.config.formats:
        run.logged(f"flash-check-{name}", [runner, "--check-flash", *FORMATS[name]], env=env, timeout=160)
    run.logged(f"quant-sm{sm}-preflight", [*py, "colab_t4.run_bench", "quant-probe", bridge, cubin, probe_dir],
               env=env, timeout=180)
    return CudaRuntime(bridge, runner, cubin, env, cuda_dirs)
