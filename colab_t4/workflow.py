"""Run the benchmark in a worker process and package the selected outputs."""
from datetime import datetime, timezone
import json
import os
from queue import Empty, Queue
import shutil
import signal
import subprocess
import sys
from threading import Thread
from time import monotonic, perf_counter
import zipfile

from .bench_trace import audit
from .config import T512_CONTEXT
from .ipc_util import read_json


def stream_logged(command, destination, env, timeout):
    with destination.open("w", encoding="utf-8") as log, subprocess.Popen(
        list(map(str, command)), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, start_new_session=True,
    ) as proc:
        lines = Queue()

        def read_output():
            for line in proc.stdout:
                lines.put(line)
            lines.put(None)

        thread = Thread(target=read_output, daemon=True)
        thread.start()
        deadline = monotonic() + timeout
        try:
            while monotonic() < deadline:
                try:
                    line = lines.get(timeout=1)
                except Empty:
                    continue
                if line is None:
                    return proc.wait(timeout=45)
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
            raise TimeoutError(f"Benchmark exceeded {timeout} seconds")
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()


def run_experiment(run, cuda, trt_env, models):
    cfg = run.config
    label = "run-" + datetime.now(timezone.utc).strftime("%H%M%S%f")
    output = run.output / label
    output.mkdir()
    trt_overrides = {key: trt_env[key] for key in (
        "LD_LIBRARY_PATH", "PATH", "PYTHONPATH", "MAX_JOBS", "FLASHINFER_JIT_VERBOSE",
        "TLLM_WORKER_USE_SINGLE_PROCESS", "TRT_LLM_DISABLE_LOAD_WEIGHTS_IN_PARALLEL",
        "TRTLLM_SKIP_KV_CACHE_ESTIMATION", "TRTLLM_PLE_LOADER_PATCH_SHA256",
        "HF_HUB_DISABLE_TELEMETRY", "CUDA_VISIBLE_DEVICES", "PYTORCH_ALLOC_CONF",
        "CUDA_HOME", "CUDA_PATH", "LIBRARY_PATH",
    )}
    trt_overrides["LD_LIBRARY_PATH"] = os.pathsep.join([trt_overrides["LD_LIBRARY_PATH"], *cuda.library_dirs])
    config = {
        "run_dir": str(output), "lengths": cfg.lengths, "repeats": cfg.repeats,
        "context": cfg.context, "trt_context": T512_CONTEXT,
        "decode_tokens": cfg.decode_tokens, "warm_tokens": cfg.warm_tokens,
        "warm_seed": cfg.warm_seed, "formats": cfg.formats, "export_mode": cfg.export_mode,
        "compare_logits": cfg.compare_logits, "prefill_chunk_tokens": cfg.prefill_chunk_tokens,
        "kv_pool_fraction": cfg.kv_pool_fraction, "bridge": str(cuda.bridge), "cubin": str(cuda.cubin),
        "trt_python": str(cfg.trt_python), "trt_env": trt_overrides, "trt_timeout": cfg.trt_timeout,
        "llama_timeout": cfg.llama_timeout, "llama_runner": str(cuda.runner), "model_dir": str(models.trt),
        "gguf": str(models.gguf),
    }
    config_path = run.json(f"{label}/config.json", config)
    command = [sys.executable, "-u", "-m", "colab_t4.run_bench", "pipeline", config_path]
    nsys = shutil.which("nsys") if cfg.profile_cuda else None
    trace = run.output / "handoff.nsys-rep"
    if nsys:
        command = [nsys, "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
                   "--wait=all", "-o", trace.with_suffix(""), *command]
    code = stream_logged(command, run.output / f"{label}.log", cuda.env, cfg.pipeline_timeout)
    report_path = output / "run_report.json"
    report = read_json(report_path) if report_path.is_file() else {}
    trace_result = {"status": "unverified", "reason": "GPU pointer guard active. Nsight trace unavailable or not requested.",
                    "profile_requested": cfg.profile_cuda, "nsys_found": bool(nsys)}
    captures = output / "trt/captures.json"
    if nsys and trace.is_file() and report.get("formats") and captures.is_file():
        sqlite = run.output / "handoff.sqlite"
        exported = run.logged("nsys-export", [nsys, "export", "--type", "sqlite", "--force-overwrite=true",
                              "--output", sqlite, trace], env=cuda.env, timeout=600, check=False)
        if exported == 0 and sqlite.is_file():
            try:
                trace_result = audit(sqlite, report, read_json(captures))
            except Exception as exc:
                trace_result = {"status": "unverified", "reason": str(exc)}
    run.json("trace_audit.json", trace_result)
    measured = sum(len(item["runs"]) for item in report.get("formats", {}).values())
    result = {"pipeline_status": report.get("status", "missing"), "measured_cases": measured, "exit_code": code,
              "trace_status": trace_result["status"], "run_directory": label}
    run.json("notebook_result.json", result)
    print(f"Measured {measured}/{len(cfg.lengths) * cfg.repeats * len(cfg.formats)}. "
          f"Pipeline: {result['pipeline_status']}. Nsight: {result['trace_status']}.")
    return result


def pack_results(run, *, include_logs=False):
    output = run.output
    export_mode = run.config.export_mode
    archive = output.parent / f"gemma4_kv_quant_bench_{export_mode}_{output.name}.zip"
    pending = archive.with_suffix(".zip.part")
    start = perf_counter()
    extensions = {".json", ".csv", ".log"} if include_logs else {".json", ".csv"}
    try:
        with zipfile.ZipFile(pending, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3, allowZip64=True) as files:
            for path in sorted(output.rglob("*")):
                relative = path.relative_to(output)
                if not path.is_file() or "logits" in relative.parts or path.name == "handoff.sqlite":
                    continue
                if export_mode == "metrics" and "kv_snapshots" in relative.parts:
                    continue
                if export_mode != "full" and "kv_snapshots" not in relative.parts and path.suffix not in extensions:
                    continue
                files.write(path, relative)
            files.writestr("archive_metrics.json", json.dumps(
                {"zip_write_wall_ms": (perf_counter() - start) * 1000}, indent=2
            ))
        pending.replace(archive)
    finally:
        pending.unlink(missing_ok=True)
    print(archive.name, f"{archive.stat().st_size / 2**20:.2f} MiB")
    return archive


def pack_logits(run):
    output = run.output
    if run.config.export_mode == "metrics":
        return None
    paths = sorted(p for p in output.rglob("*") if p.is_file() and "logits" in p.relative_to(output).parts)
    if not paths:
        return None
    archive = output.parent / f"gemma4_full_logits_{run.config.export_mode}_{output.name}.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as files:
        for path in [*paths, *sorted(output.rglob("full_logit_comparison.json"))]:
            files.write(path, path.relative_to(output))
    print(archive.name, f"{archive.stat().st_size / 2**20:.2f} MiB")
    return archive
