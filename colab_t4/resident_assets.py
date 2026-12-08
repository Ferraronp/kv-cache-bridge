"""Build the small resident-KV adapter against a pinned FP8-capable llama.cpp."""
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from .config import PROJECT_ROOT, environment
from .cuda_assets import CudaRuntime, extract_once, fetch_release_archive, missing_libraries
from .kv_device import C, Device
from .ipc_util import read_json
from .kv_layout import ALIGNMENT, save_json
from .resident_layout import TARGET_FORMATS

LLAMA_REPO = "https://github.com/ggml-org/llama.cpp.git"
TAG = "b13030"
COMMIT = "a0292428f74eb01d5b2c8a79ef032afdbd43a4e0"
STOCK_SHA = "f165ea262874f04445107bc6b5f4f2676cf825164faca924fe34863520ae31bb"
CUDART_SHA = "fb1685d3949de1b767a4563029dd6079bf879851ebbd5aa30cd9b3a15a9aff45"


def prepare_resident_cuda(run, trt_env, targets):
    if run.sm not in ((7, 5), (8, 9)) or (run.sm == (7, 5) and "fp8" in targets):
        raise RuntimeError("The b13030 CUDA adapter supports buffered FP16 on SM75 and resident experiments on SM89")
    sm = "".join(map(str, run.sm))
    env = environment()
    cache = run.config.cache_dir / ("buffered-sm75" if sm == "75" else "resident")
    cache.mkdir(parents=True, exist_ok=True)
    release = f"https://github.com/ggml-org/llama.cpp/releases/download/{TAG}"
    base = f"llama-{TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"
    stock = cache / TAG
    extract_once(fetch_release_archive(cache, base, STOCK_SHA, release=release), stock, STOCK_SHA)
    backend, = stock.rglob("libggml-cuda.so")
    stock_lib = backend.parent
    prior = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (str(stock_lib), prior)))
    cudart_dirs = []
    if missing_libraries(backend, env):
        cudart = cache / "cuda-12.8"
        extract_once(fetch_release_archive(cache, "cudart-" + base, CUDART_SHA, release=release), cudart, CUDART_SHA)
        cudart_dirs = sorted({str(p.parent) for p in cudart.rglob("libcu*.so.12")})

    native = PROJECT_ROOT / "native"
    inputs = ("patch_llama.py", "llama_reader.inc", "llama_bench.cpp", "kv_live.h",
              "kv_cuda.cpp", "kv_cuda.h", "kv_quant.cu")
    # The SM75 arena lives in the notebook subprocess, which has its own loader
    # environment. Static cudart avoids inheriting the TRT worker's library path.
    cudart = "static" if sm == "75" else "shared"
    build_id = COMMIT if sm == "89" else f"{COMMIT}-{sm}-{cudart}"
    digest = sha256(build_id.encode() + b"".join((native / name).read_bytes() for name in inputs)).hexdigest()[:16]
    output = cache / f"adapter-{digest}"
    output.mkdir(parents=True, exist_ok=True)
    bridge, runner, cubin = (output / name for name in ("libkv_cuda.so", "kv_llama", f"kv_live_sm{sm}.cubin"))
    nvcc = Path(trt_env["CUDA_HOME"]) / "bin/nvcc"
    compiler_env = dict(trt_env)
    library_dirs = [str(output), str(stock_lib), *cudart_dirs]
    env.update(LLAMA_KV_BACKEND_DIR=str(stock_lib), GGML_CUDA_DISABLE_GRAPHS="1", LLAMA_ATTN_ROT_DISABLE="1")
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [
        *library_dirs, trt_env.get("LD_LIBRARY_PATH"), prior,
    ]))
    if not (output / "built").is_file():
        source = output / "source"
        if not source.exists():
            run.logged("resident-llama-source", ["git", "clone", "--depth", "1", "--branch", TAG, LLAMA_REPO, source],
                       env=env, timeout=600)
        if subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip() != COMMIT:
            raise RuntimeError("Pinned llama.cpp source commit does not match")
        run.logged("resident-llama-patch", [sys.executable, native / "patch_llama.py", source], env=env)
        cmake = shutil.which("cmake", path=trt_env["PATH"])
        if not cmake:
            from .trt_runtime import require_uv

            uv = require_uv(run, trt_env)
            run.logged("resident-install-cmake", [uv, "pip", "install", "--python", run.config.trt_python, "cmake"],
                       env=trt_env, timeout=360)
            cmake = str(run.config.trt_python.parent / "cmake")
        build = output / "build"
        run.logged("resident-cmake", [cmake, "-S", source, "-B", build, "-DCMAKE_BUILD_TYPE=Release",
                   "-DBUILD_SHARED_LIBS=ON", "-DGGML_BACKEND_DL=ON", "-DGGML_CPU=OFF", "-DGGML_NATIVE=OFF",
                   "-DGGML_OPENMP=OFF", "-DLLAMA_BUILD_COMMON=OFF", "-DLLAMA_BUILD_TESTS=OFF",
                   "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_BUILD_TOOLS=OFF", "-DLLAMA_BUILD_SERVER=OFF",
                   "-DLLAMA_BUILD_APP=OFF"], env=compiler_env, timeout=300)
        run.logged("resident-build-libllama", [cmake, "--build", build, "--target", "llama", "--parallel", "2"],
                   env=compiler_env, timeout=3600)
        for name in (build / "bin").glob("libllama.so*"):
            target = output / name.name
            target.unlink(missing_ok=True)
            if name.is_symlink():
                target.symlink_to(os.readlink(name))
            else:
                shutil.copy2(name, target)
        run.logged("resident-build-ipc", [nvcc, "-std=c++17", "-x", "cu", "-Xcompiler=-fPIC", "--shared",
                   f"--cudart={cudart}", f"-arch=sm_{sm}", native / "kv_cuda.cpp", "-ldl", "-o", bridge],
                   env=compiler_env, timeout=300)
        run.logged("resident-build-quant", [nvcc, "-std=c++17", "--cubin", f"-arch=sm_{sm}", "--fmad=false",
                   native / "kv_quant.cu", "-o", cubin], env=compiler_env, timeout=300)
        linker = [f"-Wl,-rpath-link,{path}" for path in env["LD_LIBRARY_PATH"].split(":") if path]
        run.logged("resident-build-runner", ["g++", "-std=c++17", "-O2", "-DKV_RESIDENT",
                   "-I", source / "include", "-I", source / "ggml/include", native / "llama_bench.cpp",
                   "-L", output, "-L", stock_lib, *linker, "-lllama", "-lkv_cuda", "-lggml", "-lggml-base", "-o", runner],
                   env=env, timeout=300)
        (output / "built").touch()
    run.logged("resident-llama-libraries", ["ldd", "-r", runner], env=env, timeout=60)
    unresolved = (run.output / "resident-llama-libraries.log").read_text()
    if "not found" in unresolved or "undefined symbol" in unresolved:
        raise RuntimeError("Unresolved resident adapter libraries. See resident-llama-libraries.log")
    run.logged("resident-llama-backend", [runner, "--check-libraries"], env=env, timeout=80)
    if "CUDA0" not in (run.output / "resident-llama-backend.log").read_text().split():
        raise RuntimeError("CUDA backend did not register")
    for name in targets:
        run.logged(f"resident-flash-{name}", [runner, "--check-flash", *TARGET_FORMATS[name]], env=env, timeout=180)
    if run.sm == (8, 9):
        run.logged("resident-fp8-roundtrip", [sys.executable, "-u", "-m", "colab_t4.resident_assets",
                   bridge, cubin, run.output / "fp8_roundtrip.json"], env=env, timeout=150)
    run.json("llama_build.json", {"commit": COMMIT, "release": TAG, "stock_sha256": STOCK_SHA, "adapter": digest})
    return CudaRuntime(bridge, runner, cubin, env, library_dirs)


PROBE_CODES = bytes(b for b in range(256) if b not in {0x7f, 0xff}) + b"\0\0"
PROBE_OFFSET = 1024
PROBE_SIZE = 4 * len(PROBE_CODES)
PROBE_SENTINEL = b"\xa5"


def write_probe(library, cubin, directory, uuid, offset):
    """Write fused conversions and a copy to another process's CUDA allocation."""
    from .bench_layout import TYPE

    dev = Device(library)
    dev.call("load_quant", os.fsencode(cubin))
    fp8, fp16 = TYPE["f8_e4m3"][0], TYPE["f16"][0]
    count = len(PROBE_CODES)
    metrics = {}
    with dev.allocate(ALIGNMENT, directory / "source.handle") as source:
        dev.call("upload_probe", source, C.create_string_buffer(PROBE_CODES), count)
        with dev.opened(directory / "receive.handle", uuid) as destination:
            destination += offset
            with dev.live_phase("probe_fp8_ipc", metrics) as place:
                place(destination, source, count, 2 * count, fp8, fp16)
                place(destination + 2 * count, destination, count, count, fp16, fp8)
                place(destination + 3 * count, source, count, count, fp8, fp8)
    save_json(directory / "writer.json", metrics)


def fp8_roundtrip(library, cubin, output):
    """Check cross-process placement and all finite E4M3 bit patterns."""
    import struct

    dev = Device(library)
    values = []
    for b in PROBE_CODES:
        e, m = (b >> 3) & 15, b & 7
        magnitude = (8 + m) * 2.0**(e - 10) if e else m / 512.0
        values.append(-magnitude if b & 0x80 else magnitude)
    expected = PROBE_SENTINEL + struct.pack(f"<{len(values)}e", *values) + PROBE_CODES * 2 + PROBE_SENTINEL
    with TemporaryDirectory(prefix="kv-live-fp8-probe-") as tmp:
        directory = Path(tmp)
        with dev.allocate(ALIGNMENT, directory / "allocation.handle") as device:
            dev.call("fill", device + PROBE_OFFSET - 1, PROBE_SENTINEL[0], len(expected))
            handle, offset, capacity = dev.export_range(device + PROBE_OFFSET, PROBE_SIZE)
            if offset != PROBE_OFFSET or capacity < offset + PROBE_SIZE:
                raise RuntimeError("CUDA IPC probe exported the wrong allocation or offset")
            (directory / "receive.handle").write_bytes(handle)
            subprocess.run([sys.executable, "-u", "-m", "colab_t4.resident_assets", "--write-probe",
                            library, cubin, directory, dev.uuid, str(offset)], check=True, timeout=90)
            if dev.download(device + PROBE_OFFSET - 1, len(expected)) != expected:
                raise RuntimeError("E4M3 CUDA IPC probe disagrees with the format reference or overwrote a guard byte")
        stats = read_json(directory / "writer.json")
    save_json(output, {"status": "passed", "transport": "cross_process_cuda_ipc", "codes_checked": 254,
                       "receive_offset": offset, "cuda": dev.versions, **stats})


if __name__ == "__main__":
    if sys.argv[1] == "--write-probe":
        bridge, cubin, directory, uuid, offset = sys.argv[2:]
        write_probe(Path(bridge), Path(cubin), Path(directory), uuid, int(offset))
    else:
        bridge, cubin, report = map(Path, sys.argv[1:])
        fp8_roundtrip(bridge, cubin, report)
