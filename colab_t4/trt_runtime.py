"""Install the official rc20 TensorRT-LLM wheel for Ampere and Ada."""
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import sleep
import zipfile

from .config import SUPPORT, TRT_VERSION, environment, sha256
from .kv_layout import save_json
from .support.patch_ple import MODEL_FILE
from .workflow import stream_logged

NVIDIA_INDEX = "https://pypi.nvidia.com"
TORCH_INDEX = "https://download.pytorch.org/whl/cu130"
WHEEL = f"tensorrt_llm-{TRT_VERSION}-cp312-cp312-manylinux_2_28_x86_64.whl"
REQUIREMENTS = (
    "torch==2.10.0+cu130", "torchvision==0.25.0+cu130",
    "transformers==5.5.4", "flashinfer-python==0.6.12", "triton==3.6.0",
    "ninja", "cuda-python==13.0.3",
)
TOOLCHAIN = tuple(f"{name}>=13.0,<13.1" for name in (
    "nvidia-cuda-nvcc", "nvidia-cuda-crt", "nvidia-cuda-cccl", "nvidia-nvvm",
))
TRANSIENT_INSTALL_ERROR = re.compile(
    r"IncompleteRead|incomplete-download|connection (?:broken|reset|aborted)|"
    r"(?:read|request) timed out|ReadTimeoutError|request failed after \d+ retries|"
    r"(?:500|502|503|504) (?:Server Error|error responses)",
    re.IGNORECASE,
)
INSTALLED_TRT_IDENTITY = """
import importlib.metadata as metadata
import json
from urllib.parse import parse_qs, urlsplit

distribution = metadata.distribution('tensorrt-llm')
origin = json.loads(distribution.read_text('direct_url.json') or '{}')
archive = origin.get('archive_info', {})
digest = archive.get('hashes', {}).get('sha256') or archive.get('hash', '').removeprefix('sha256=')
url = urlsplit(origin.get('url', ''))
if not digest and url.scheme == 'file':
    digest = parse_qs(url.fragment).get('sha256', [None])[0]
identity = [distribution.version, digest]
print(json.dumps(identity))
"""


def install_system_libs(run):
    packages = ("libnuma1", "libopenmpi-dev", "openmpi-bin")
    missing = []
    for package in packages:
        query = subprocess.run(["dpkg-query", "-W", "-f=${db:Status-Status}", package],
                               capture_output=True, text=True, check=False)
        if query.returncode != 0 or query.stdout.strip() != "installed":
            missing.append(package)
    if not missing:
        print("TensorRT-LLM system dependencies are installed")
        return
    release = platform.freedesktop_os_release()
    suite = release.get("VERSION_CODENAME")
    keyring = Path("/usr/share/keyrings/ubuntu-archive-keyring.gpg")
    if release.get("ID") != "ubuntu" or not suite or not keyring.is_file():
        raise RuntimeError("System dependencies require an Ubuntu runtime with the Ubuntu archive key")
    apt_dir = run.config.cache_dir / "ubuntu-apt"
    lists = apt_dir / "lists"
    lists.mkdir(parents=True, exist_ok=True)
    sources = apt_dir / "ubuntu-only.list"
    repos = (("https://archive.ubuntu.com/ubuntu", suite),
             ("https://archive.ubuntu.com/ubuntu", f"{suite}-updates"),
             ("https://security.ubuntu.com/ubuntu", f"{suite}-security"))
    sources.write_text("".join(f"deb [signed-by={keyring}] {uri} {distribution} main universe\n"
                               for uri, distribution in repos), encoding="utf-8")
    apt = ["apt-get", "-o", f"Dir::Etc::sourcelist={sources}", "-o", "Dir::Etc::sourceparts=-",
           "-o", f"Dir::State::lists={lists}", "-o", "Acquire::Retries=3"]
    run.logged("system-libs", [*apt, "-o", "APT::Update::Error-Mode=any", "update"], timeout=900)
    run.logged("system-libs-install", [*apt, "install", "-y", "--no-install-recommends", *missing], timeout=900)


def cuda_13_home():
    """Find a system CUDA 13.0 toolkit suitable for Torch cu130 JIT."""
    nvcc = shutil.which("nvcc")
    candidates = [os.environ.get("CUDA_HOME"), "/usr/local/cuda-13.0"]
    if nvcc:
        candidates.append(Path(nvcc).resolve().parent.parent)
    for candidate in filter(None, candidates):
        home = Path(candidate)
        compiler = home / "bin/nvcc"
        if compiler.is_file():
            version = subprocess.run([compiler, "--version"], capture_output=True, text=True, timeout=15)
            if version.returncode == 0 and "release 13.0," in version.stdout:
                return home
    return None


def runtime_environment(cfg, toolkit, *, bootstrap=False):
    py = cfg.trt_python
    env = environment()
    sites = subprocess.check_output([py, "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
                                    env=env, text=True).strip()
    if toolkit is None:
        toolkit = Path(sites) / "nvidia/cu13"
        cudart = toolkit / "lib/libcudart.so"
        if bootstrap and not cudart.exists() and (toolkit / "lib/libcudart.so.13").is_file():
            cudart.symlink_to("libcudart.so.13")
    if not (toolkit / "bin/nvcc").is_file():
        raise RuntimeError(f"CUDA 13 compiler missing under {toolkit}. See install-trt-runtime.log")
    libdirs = json.loads(subprocess.check_output([py, SUPPORT / "runtime_libs.py"], env=env, text=True))
    env.update(
        CUDA_HOME=str(toolkit), CUDA_PATH=str(toolkit),
        PATH=os.pathsep.join([str(py.parent), str(toolkit / "bin"), env.get("PATH", "")]),
        LD_LIBRARY_PATH=os.pathsep.join(filter(None, [*libdirs, env.get("LD_LIBRARY_PATH")])),
        LIBRARY_PATH=os.pathsep.join(filter(None, [str(toolkit / "lib"), str(toolkit / "lib64"), env.get("LIBRARY_PATH")])),
        MAX_JOBS="2", FLASHINFER_JIT_VERBOSE="1", TLLM_WORKER_USE_SINGLE_PROCESS="1",
        TRT_LLM_DISABLE_LOAD_WEIGHTS_IN_PARALLEL="1", TRTLLM_SKIP_KV_CACHE_ESTIMATION="1",
        HF_HUB_DISABLE_TELEMETRY="1", PYTORCH_ALLOC_CONF="expandable_segments:True",
    )
    return env, toolkit, Path(sites)


def require_uv(run, env):
    if not (uv := shutil.which("uv")):
        run.logged("install-uv", [sys.executable, "-m", "pip", "install", "uv==0.12.23"], env=env, timeout=360)
        uv = shutil.which("uv")
    if uv is None:
        raise RuntimeError("uv installation completed but the executable is missing from PATH")
    return uv


def install_runtime_dependencies(run, uv, wheel, digest, requirements, env):
    wheel_spec = f"tensorrt-llm @ {wheel.absolute().as_uri()}#sha256={digest}"
    cmd = [
        uv, "pip", "install", "--python", run.config.trt_python,
        "--only-binary=torch,torchvision,triton,tensorrt-cu13-bindings",
        # Match pip's package selection across the configured registries.
        "--index-strategy", "unsafe-best-match",
        "--extra-index-url", TORCH_INDEX, "--extra-index-url", NVIDIA_INDEX,
        wheel_spec, *requirements,
    ]
    for attempt in range(1, 4):
        name = "install-trt-runtime" if attempt == 1 else f"install-trt-runtime-attempt-{attempt}"
        log = run.output / f"{name}.log"
        print(f"▶ {name} (uv) → {log.name}", flush=True)
        try:
            code = stream_logged(cmd, log, env, 5400)
        except TimeoutError as exc:
            raise RuntimeError(f"{name} timed out. See {log}") from exc
        if code == 0:
            return
        transcript = log.read_text(errors="replace")
        error = re.search(r"^\s*error:", transcript, re.IGNORECASE | re.MULTILINE)
        if attempt == 3 or error is None or not TRANSIENT_INSTALL_ERROR.search(transcript[error.start():]):
            raise RuntimeError(f"{name} exited with code {code}. See {log}")
        print(f"Download interrupted. Retrying uv installation with the cached wheel ({attempt + 1}/3).",
              flush=True)
        sleep(2 * attempt)


def prepare_trt(run):
    if run.sm == (7, 5):
        from .trt_sm75_runtime import prepare_trt as prepare_sm75
        return prepare_sm75(run)
    cfg = run.config
    env = environment()
    env.setdefault("PIP_TIMEOUT", "60")
    env.setdefault("PIP_RETRIES", "8")
    env.setdefault("PIP_RESUME_RETRIES", "8")
    env.setdefault("UV_CACHE_DIR", str(cfg.cache_dir / "uv"))
    env.setdefault("UV_HTTP_TIMEOUT", "60")
    env.setdefault("UV_HTTP_RETRIES", "5")
    py = cfg.trt_python
    uv = None
    if not py.exists():
        uv = require_uv(run, env)
        run.logged("create-python312", [uv, "venv", "--python", "3.12", "--managed-python", "--seed",
                                       cfg.trt_env_dir], env=env, timeout=900)
    install_system_libs(run)

    pip = [py, "-m", "pip"]
    wheel_dir = cfg.cache_dir / "trt-wheels"
    wheel_dir.mkdir(parents=True, exist_ok=True)
    wheel = wheel_dir / WHEEL
    if wheel.is_file():
        print(f"Using cached TensorRT-LLM wheel: {wheel}", flush=True)
    else:
        with TemporaryDirectory(prefix="download-", dir=wheel_dir) as temp:
            run.logged("download-official-trt", [*pip, "download", "--no-deps", "--only-binary=:all:",
                       "--index-url", NVIDIA_INDEX, "--dest", temp, f"tensorrt-llm=={TRT_VERSION}"],
                       env=env, timeout=1800)
            (Path(temp) / WHEEL).replace(wheel)
    with zipfile.ZipFile(wheel) as archive:
        if MODEL_FILE not in archive.namelist():
            raise RuntimeError("The official wheel is missing the Gemma4 model")
    digest = sha256(wheel)
    toolkit = cuda_13_home()
    requirements = REQUIREMENTS if toolkit else (*REQUIREMENTS, *TOOLCHAIN)
    identity = {"wheel": WHEEL, "sha256": digest, "requirements": list(requirements)}
    receipt = cfg.trt_env_dir / "kv-bridge-runtime.json"
    try:
        reused = json.loads(receipt.read_text()) == identity
    except (OSError, ValueError):
        reused = False
    if not reused:
        receipt.unlink(missing_ok=True)
        install_runtime_dependencies(run, uv or require_uv(run, env), wheel, digest, requirements, env)
    wheel_probe = INSTALLED_TRT_IDENTITY + f"\nassert identity == {[TRT_VERSION, digest]!r}, identity"
    if run.logged("installed-wheel-sha", [py, "-c", wheel_probe], env=env, timeout=45, check=False):
        run.logged("install-official-wheel", [*pip, "install", "--no-deps", "--force-reinstall", wheel],
                   env=env, timeout=900)
        run.logged("verify-official-wheel-sha", [py, "-c", wheel_probe], env=env, timeout=45)
        reused = False
    run.logged("trt-pip-check", [*pip, "check"], env=env, timeout=180)

    env, toolkit, _ = runtime_environment(cfg, toolkit, bootstrap=True)
    patch = run.output / "ple_cpu_offload.json"
    run.logged("cpu-ple-patch", [py, SUPPORT / "patch_ple.py", wheel, patch], env=env, timeout=120)
    env["TRTLLM_PLE_LOADER_PATCH_SHA256"] = json.loads(patch.read_text())["sha256"]
    run.logged("trt-import", [py, "-c", (
        "import torch,tensorrt_llm,triton; "
        "from tensorrt_llm._utils import mpi_allgather; "
        "from tensorrt_llm._torch.models import modeling_gemma4; "
        f"assert tensorrt_llm.__version__ == {TRT_VERSION!r}; "
        f"assert torch.cuda.get_device_capability() == {run.sm!r}; "
        "assert mpi_allgather([1,2]) == [[1,2]]; "
        "print(tensorrt_llm.__version__, torch.__version__, triton.__version__, torch.cuda.get_arch_list())"
    )], env=env, timeout=180)
    for probe_name, timeout in (("toolchain", 180), ("rope", 600)):
        run.logged(f"flashinfer-{probe_name}", [py, "-u", SUPPORT / "flashinfer_check.py", probe_name],
                   env=env, timeout=timeout)
    save_json(receipt, identity)
    run.json("trt_build.json", {**identity, "index": NVIDIA_INDEX, "sm": run.sm,
                              "cuda_home": str(toolkit), "reused_trt_environment": reused})
    return env
