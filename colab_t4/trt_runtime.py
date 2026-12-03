"""Restore a SHA-verified SM75 wheel and set up its isolated Python runtime."""
from dataclasses import dataclass
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

from .config import SUPPORT, TRT_COMMIT, TRT_VERSION, environment, sha256


@dataclass(frozen=True)
class TrtBuild:
    wheel: Path
    lock: Path
    wheel_sha256: str
    lock_sha256: str


def find_build(root):
    root = Path(root).expanduser()
    receipts = [root / "manifest.json", *sorted(
        root.glob("*/manifest.json"), key=lambda path: path.stat().st_mtime, reverse=True)]
    checked = []
    for path in receipts:
        if not path.is_file():
            continue
        try:
            manifest = json.loads(path.read_text())
            if (manifest.get("python"), manifest.get("architecture"), manifest.get("source_commit")) != (
                "3.12", "75-real", TRT_COMMIT
            ):
                checked.append(f"{path.parent.name}: incompatible Python, architecture, or TRT revision")
                continue
            receipt = manifest["wheel"]
            name = receipt["file"]
            if Path(name).name != name or not name.endswith(".whl"):
                raise ValueError("Invalid wheel filename in manifest")
            wheel = path.parent / "artifacts" / name
            lock = path.parent / "runtime-lock.txt"
            if not wheel.is_file() or not lock.is_file():
                raise FileNotFoundError("Missing wheel or runtime-lock.txt")
            if sha256(lock) != manifest["dependencies_sha256"] or sha256(wheel) != receipt["sha256"]:
                raise ValueError("Wheel or dependency lock SHA-256 mismatch")
            return TrtBuild(wheel, lock, receipt["sha256"], manifest["dependencies_sha256"])
        except (OSError, KeyError, ValueError, TypeError) as exc:
            checked.append(f"{path.parent.name}: {exc}")
    details = "\n".join(checked[:6])
    raise FileNotFoundError(
        f"No compatible SM75 build under {root}. Point builds_root to a directory containing "
        f"manifest.json, runtime-lock.txt and artifacts/*.whl, or to their parent.\n{details}"
    )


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


def prepare_trt(run):
    cfg = run.config
    build = find_build(cfg.builds_root)
    py = cfg.trt_python
    print("SM75 build:", build.wheel, flush=True)
    if not py.exists():
        run.logged("install-uv", [sys.executable, "-m", "pip", "install", "uv==0.12.23"], timeout=360)
        run.logged("create-python312", [sys.executable, "-m", "uv", "venv", "--python", "3.12",
                                       "--managed-python", "--seed", cfg.trt_env_dir], timeout=600)
    probe = (
        "import sys, importlib.metadata as m; assert sys.version_info[:2] == (3, 12); "
        f"assert m.version('tensorrt-llm') == {TRT_VERSION!r}; print(m.version('tensorrt-llm'))"
    )
    installed = run.logged("existing-trt-version", [py, "-c", probe], timeout=120, check=False) == 0
    if not installed:
        install_system_libs(run)
        common = ["--prefer-binary", "--only-binary=torch,torchvision,torchaudio,triton,tensorrt-cu13-bindings",
                  "--extra-index-url", "https://download.pytorch.org/whl/cu130",
                  "--extra-index-url", "https://pypi.nvidia.com"]
        pip = [py, "-m", "pip", "install"]
        run.logged("restore-locked-runtime", [*pip, *common, "-r", build.lock], timeout=3600)
        run.logged("install-sm75-wheel", [*pip, "--no-deps", "--force-reinstall", build.wheel], timeout=900)
        run.logged("resolve-wheel-requires-dist", [*pip, *common, "-c", build.lock, build.wheel], timeout=3600)
    run.logged("trt-version", [py, "-c", probe], timeout=120)

    env = environment()
    libdirs = json.loads(subprocess.check_output([py, SUPPORT / "runtime_libs.py"], text=True))
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [*libdirs, env.get("LD_LIBRARY_PATH")]))
    env["PATH"] = os.pathsep.join([str(cfg.trt_env_dir / "bin"), env.get("PATH", "")])
    env.update(MAX_JOBS="2", FLASHINFER_JIT_VERBOSE="1", TLLM_WORKER_USE_SINGLE_PROCESS="1",
               TRT_LLM_DISABLE_LOAD_WEIGHTS_IN_PARALLEL="1", HF_HUB_DISABLE_TELEMETRY="1",
               PYTORCH_ALLOC_CONF="expandable_segments:True")
    run.logged("verified-sm75-patches", [py, SUPPORT / "patch_trt.py"], env=env, timeout=120)
    run.logged("trt-import", [py, "-c", "import torch,tensorrt_llm; "
               "assert torch.cuda.get_device_capability()==(7,5); print(tensorrt_llm.__version__)"], env=env, timeout=180)
    for probe_name, timeout in (("toolchain", 180), ("rope", 600)):
        run.logged(f"flashinfer-{probe_name}", [py, "-u", SUPPORT / "flashinfer_check.py", probe_name],
                   env=env, timeout=timeout)
    run.json("build_manifest_summary.json", {"wheel": build.wheel.name, "wheel_sha256": build.wheel_sha256,
             "trt_commit": TRT_COMMIT, "architecture": "sm75", "runtime_lock_sha256": build.lock_sha256,
             "reused_trt_environment": installed})
    return env
