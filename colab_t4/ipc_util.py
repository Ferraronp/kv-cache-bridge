"""Subprocess and CUDA IPC helpers shared by the benchmark and its preflight."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
from .kv_device import Device
from .kv_layout import ALIGNMENT, save_json

def run_worker(args, output, timeout, env=None):
    with output.open("w", encoding="utf-8") as log:
        with subprocess.Popen([str(x) for x in args], stdout=log, stderr=subprocess.STDOUT,
                              env=env, start_new_session=True) as proc:
            try:
                code = proc.wait(timeout=timeout)
            except BaseException:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                raise
            if code:
                tail = output.read_text(errors="replace")[-4200:]
                raise RuntimeError(f"{output.name}: process exit {code}\n{tail}")

def snapshot_vram(out, label, report):
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=uuid,memory.used,memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=15,
    )
    procs = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_gpu_memory", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=15,
    )
    report["vram"].append({"stage": label, "gpu_uuid_used_free_mib": gpu.stdout.strip(),
                           "processes_uuid_pid_mib": procs.stdout.strip(),
                           "query_errors": [x.stderr.strip() for x in (gpu, procs) if x.returncode]})
    save_json(out / "vram.json", report["vram"])

def ipc_probe(bridge, out):
    """Sender, owner and reader are distinct processes on the same GPU."""
    device = Device(bridge)
    with TemporaryDirectory(prefix="gemma-ipc-test-") as temp:
        a_handle = Path(temp) / "a"
        b_handle = Path(temp) / "b"
        with device.allocate(ALIGNMENT, a_handle) as a, device.allocate(ALIGNMENT, b_handle) as b:
            base = [sys.executable, "-u", "-m", "colab_t4.ipc_util", "probe-child", bridge, device.uuid]
            run_worker([*base, a_handle], out / "ipc-probe-writer.log", 60)
            run_worker([*base, a_handle, b_handle], out / "ipc-probe-reader.log", 60)
            if device.download(b, 8192) != bytes([0xA5]) * 4096 + bytes([0x32]) * 4096:
                raise RuntimeError("IPC probe returned incorrect bytes")
    save_json(out / "ipc_probe.json", {"status": "passed", **device.versions, "bytes_verified": 8192})

def ipc_probe_child(bridge, uuid, a_handle, b_handle=None):
    device = Device(bridge)
    with device.opened(a_handle, uuid) as a:
        if b_handle is None:
            device.call("fill", a, 0x32, 4096)
            device.call("fill", a + 4096, 0xA5, 4096)
            return
        metrics = {}
        with device.opened(b_handle, uuid) as b, device.phase("ipc_probe_device_copy", metrics) as copy:
            copy(b, a + 4096, 4096)
            copy(b + 4096, a, 4096)
        print(metrics, flush=True)

def read_json(path):
    return json.loads(path.read_text())

if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    if mode == "probe":
        ipc_probe(args[0], Path(args[1]))
    elif mode == "probe-child":
        ipc_probe_child(*args)
    else:
        raise SystemExit("Expected probe or probe-child")
