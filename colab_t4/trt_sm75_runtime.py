"""Restore a SHA-verified SM75 wheel and set up its isolated Python runtime."""
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import subprocess
import zipfile

from .config import COLAB_MY_DRIVE, DEFAULT_BUILDS_ROOT, SUPPORT, TRT_COMMIT, TRT_VERSION, environment, sha256
from .trt_runtime import INSTALLED_TRT_IDENTITY, cuda_13_home, install_system_libs, require_uv

WHEEL_FILENAME = f"tensorrt_llm-{TRT_VERSION}-cp312-cp312-linux_x86_64.whl"
WHEEL_SHA256 = "27c889522be39cd57f5378015baa0de030cb282b0524750d0a8ce0d7179d5f08"
BRIDGE_SHA256 = "d8a3b26d9d2bfcabdef54e57725e920c25dedeccaac35028227581bf67752a95"
ATTENTION_BRIDGE = "tensorrt_llm/_torch/attention_backend/gemma4_sm75_attention.py"


@dataclass(frozen=True)
class TrtBuild:
    wheel: Path
    lock: Path
    wheel_sha256: str
    lock_sha256: str


def _build_manifests(root):
    yield root / "manifest.json"
    yield from sorted(root.glob("*/manifest.json"), key=lambda path: path.stat().st_mtime, reverse=True)
    if root == DEFAULT_BUILDS_ROOT:
        # The T512 restore notebook saved its bundle separately from older wheels.
        yield COLAB_MY_DRIVE / "trt-sm75/rc20/manifest.json"
        yield from sorted(COLAB_MY_DRIVE.glob("*/trt-sm75/rc20/manifest.json"))


def find_build(root):
    root = Path(root).expanduser()
    checked = []
    for path in _build_manifests(root):
        if not path.is_file():
            continue
        try:
            manifest = json.loads(path.read_text())
            for field, expected in (("python", "3.12"), ("architecture", "75-real"), ("source_commit", TRT_COMMIT)):
                actual = manifest.get(field)
                if actual != expected:
                    raise ValueError(f"{field} is {actual!r}, expected {expected!r}")
            receipt = manifest["wheel"]
            if receipt["file"] != WHEEL_FILENAME:
                raise ValueError(f"wheel filename is {receipt['file']!r}, expected {WHEEL_FILENAME!r}")
            if receipt["sha256"] != WHEEL_SHA256:
                raise ValueError(f"wheel SHA-256 is {receipt['sha256']}, expected T512 SHA-256 {WHEEL_SHA256}")
            if manifest.get("gemma4_sm75_attention", {}).get("bridge_sha256") != BRIDGE_SHA256:
                raise ValueError("manifest is missing the pinned Gemma4 SM75 attention bridge SHA-256")
            lock = path.parent / "runtime-lock.txt"
            if not lock.is_file():
                raise FileNotFoundError("Missing runtime-lock.txt")
            if sha256(lock) != manifest["dependencies_sha256"]:
                raise ValueError("runtime-lock.txt SHA-256 mismatch")
            wheel_paths = [file for file in (
                path.parent / WHEEL_FILENAME, path.parent / "artifacts" / WHEEL_FILENAME,
            ) if file.is_file()]
            if not wheel_paths:
                raise FileNotFoundError(f"Missing wheel {WHEEL_FILENAME}")
            wheel = next((file for file in wheel_paths if sha256(file) == WHEEL_SHA256), None)
            if wheel is None:
                raise ValueError("wheel file SHA-256 mismatch")
            with zipfile.ZipFile(wheel) as archive:
                if ATTENTION_BRIDGE not in archive.namelist():
                    raise ValueError("Missing SM75 attention bridge in the wheel")
            return TrtBuild(wheel, lock, WHEEL_SHA256, manifest["dependencies_sha256"])
        except (OSError, KeyError, ValueError, TypeError, AttributeError, zipfile.BadZipFile) as exc:
            checked.append(f"{path}: {exc}")
    details = "\n".join(checked[:6]) or "No manifest.json found."
    raise FileNotFoundError(
        f"No compatible T512 build found starting at {root}. Point builds_root to a directory containing "
        f"manifest.json, runtime-lock.txt and the pinned T512 wheel (directly or in artifacts/).\n{details}"
    )


def worker_environment(run, wheel):
    cfg = run.config
    env = environment()
    libdirs = json.loads(subprocess.check_output([cfg.trt_python, SUPPORT / "runtime_libs.py"], env=env, text=True))
    nvcc = shutil.which("nvcc")
    toolkit = cuda_13_home() or (Path(nvcc).resolve().parent.parent if nvcc else None)
    compiler_bin = str(toolkit / "bin") if toolkit else ""
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [*libdirs, env.get("LD_LIBRARY_PATH")]))
    env["PATH"] = os.pathsep.join(filter(None, [str(cfg.trt_python.parent), compiler_bin, env.get("PATH")]))
    if toolkit:
        env.update(CUDA_HOME=str(toolkit), CUDA_PATH=str(toolkit))
    env.update(MAX_JOBS="2", FLASHINFER_JIT_VERBOSE="1", TLLM_WORKER_USE_SINGLE_PROCESS="1",
               TRT_LLM_DISABLE_LOAD_WEIGHTS_IN_PARALLEL="1", TRTLLM_SKIP_KV_CACHE_ESTIMATION="1",
               HF_HUB_DISABLE_TELEMETRY="1", PYTORCH_ALLOC_CONF="expandable_segments:True")
    patch_receipt = run.output / "ple_cpu_offload.json"
    run.logged("t512-ple-patch", [cfg.trt_python, SUPPORT / "patch_ple.py", wheel, patch_receipt], env=env, timeout=120)
    env["TRTLLM_PLE_LOADER_PATCH_SHA256"] = json.loads(patch_receipt.read_text())["sha256"]
    return env


def reuse_trt(run):
    cfg = run.config
    wheel = cfg.trt_env_dir.parent / "wheels" / WHEEL_FILENAME
    lock = cfg.trt_env_dir.parent / "runtime-lock.txt"
    if not (cfg.trt_python.is_file() and wheel.is_file() and lock.is_file()):
        raise FileNotFoundError("The cached SM75 Python, T512 wheel or runtime lock is missing")
    installed = subprocess.run([cfg.trt_python, "-c", INSTALLED_TRT_IDENTITY], capture_output=True, text=True, timeout=30)
    if installed.returncode or json.loads(installed.stdout) != [TRT_VERSION, WHEEL_SHA256]:
        raise FileNotFoundError("The SM75 environment needs the pinned T512 wheel")
    return worker_environment(run, wheel)


def prepare_trt(run):
    cfg = run.config
    build = find_build(cfg.builds_root)
    py = cfg.trt_python
    print("SM75 build:", build.wheel, flush=True)
    setup_env = environment()
    uv = require_uv(run, setup_env)
    if not py.exists():
        run.logged("create-python312", [uv, "venv", "--python", "3.12",
                                       "--managed-python", cfg.trt_env_dir], env=setup_env, timeout=600)
    probe = (
        "import sys, json, importlib.metadata as m; assert sys.version_info[:2] == (3, 12); "
        "d = m.distribution('tensorrt-llm'); "
        f"assert d.version == {TRT_VERSION!r}; "
        "direct = json.loads(d.read_text('direct_url.json') or '{}'); "
        "archive = direct.get('archive_info', {}); "
        "digest = archive.get('hashes', {}).get('sha256') or archive.get('hash', '').removeprefix('sha256='); "
        f"assert digest == {build.wheel_sha256!r}; "
        "print(d.version)"
    )
    installed = run.logged("existing-trt-version", [py, "-c", probe], timeout=120, check=False) == 0
    install_system_libs(run)
    wheel_dir = cfg.trt_env_dir.parent / "wheels"
    wheel_dir.mkdir(parents=True, exist_ok=True)
    wheel = wheel_dir / WHEEL_FILENAME
    if not wheel.is_file() or sha256(wheel) != WHEEL_SHA256:
        pending = wheel.with_suffix(".part")
        shutil.copyfile(build.wheel, pending)
        if sha256(pending) != WHEEL_SHA256:
            raise RuntimeError("Local T512 wheel copy failed SHA-256 verification")
        pending.replace(wheel)
    lock = cfg.trt_env_dir.parent / "runtime-lock.txt"
    known_lock = lock.is_file() and sha256(lock) == build.lock_sha256
    if not installed or not known_lock:
        wheel_spec = f"tensorrt-llm @ {wheel.absolute().as_uri()}#sha256={WHEEL_SHA256}"
        common = ["--index-strategy", "unsafe-best-match",
                  "--only-binary=torch,torchvision,torchaudio,triton,tensorrt-cu13-bindings",
                  "--extra-index-url", "https://download.pytorch.org/whl/cu130",
                  "--extra-index-url", "https://pypi.nvidia.com"]
        pip = [uv, "pip", "install", "--python", py]
        run.logged("restore-locked-runtime", [*pip, *common, "-r", build.lock], env=setup_env, timeout=5400)
        if not installed:
            run.logged("install-sm75-wheel", [*pip, "--no-deps", "--reinstall-package", "tensorrt-llm", wheel_spec],
                       env=setup_env, timeout=900)
        run.logged("resolve-wheel-requires-dist", [*pip, *common, "-c", build.lock, wheel_spec], env=setup_env, timeout=3600)
        run.logged("trt-pip-check", [uv, "pip", "check", "--python", py], env=setup_env, timeout=180)
        pending = lock.with_suffix(".part")
        shutil.copyfile(build.lock, pending)
        if sha256(pending) != build.lock_sha256:
            raise RuntimeError("Local runtime lock copy failed SHA-256 verification")
        pending.replace(lock)
    if not (py.parent / "ninja").is_file():
        run.logged("install-ninja", [uv, "pip", "install", "--python", py, "--only-binary=:all:", "ninja"],
                   env=setup_env, timeout=600)
    identity = json.loads(subprocess.check_output([py, "-c", INSTALLED_TRT_IDENTITY], text=True, timeout=30))
    if identity != [TRT_VERSION, WHEEL_SHA256]:
        raise RuntimeError("SM75 setup did not install the verified T512 wheel")

    env = worker_environment(run, wheel)
    run.logged("trt-import", [py, "-c", (
        "import torch,tensorrt_llm,triton; "
        "from tensorrt_llm._utils import mpi_allgather; "
        "from tensorrt_llm.bindings.BuildInfo import ENABLE_MULTI_DEVICE; "
        "from tensorrt_llm._torch.attention_backend.gemma4_sm75_attention import run_gemma4_sm75_attention; "
        "assert torch.cuda.get_device_capability() == (7,5) and not ENABLE_MULTI_DEVICE; "
        "assert mpi_allgather([1,2]) == [[1,2]]; print(tensorrt_llm.__version__, torch.__version__, triton.__version__)"
    )], env=env, timeout=180)
    for probe_name, timeout in (("toolchain", 180), ("rope", 600)):
        run.logged(f"flashinfer-{probe_name}", [py, "-u", SUPPORT / "flashinfer_check.py", probe_name],
                   env=env, timeout=timeout)
    run.json("build_manifest_summary.json", {"wheel": build.wheel.name, "wheel_sha256": build.wheel_sha256,
             "trt_commit": TRT_COMMIT, "architecture": "sm75", "runtime_lock_sha256": build.lock_sha256,
             "reused_trt_environment": installed and known_lock})
    return env
