"""One TRT capture batch, persistent warmed llama.cpp process per cache format."""
from contextlib import contextmanager
import csv
import os
from pathlib import Path
from queue import Queue, Empty
import shutil
import signal
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from time import perf_counter
import traceback

from .config import T512_ATTENTION
from .ipc_util import run_worker, snapshot_vram, read_json
from .kv_device import Device, C
from .kv_layout import ALIGNMENT, SWA, export_layout, position_start, row_bytes, save_json
from .bench_layout import EXPORT_MODES, FORMATS, archive_cases, cases_for, make_control, token_file


def quant_preflight(library, cubin, out):
    import numpy as np

    dev = Device(library)
    dev.call("load_quant", os.fsencode(cubin))
    x = np.concatenate([np.linspace(-2, 1, 32, dtype=np.float16),
                        np.linspace(3, -1, 32, dtype=np.float16)]).astype("<f2")
    reference = x.astype(np.float32).reshape(-1, 32)
    result = {}
    with TemporaryDirectory(prefix="kv-quant-probe-") as tmp:
        with dev.allocate(ALIGNMENT, Path(tmp) / "probe.handle") as p:
            host = C.create_string_buffer(x.tobytes())
            dev.call("upload_probe", p, host, x.nbytes)
            for dtype, expected_len in ((8, 68), (2, 36)):
                gold = bytearray()
                for row in reference:
                    d = (np.max(np.abs(row)) / np.float32(127) if dtype == 8
                         else row[np.argmax(np.abs(row))] / np.float32(-8))
                    scaled = row * (np.float32(1) / d if d else np.float32(0))
                    gold.extend(np.asarray(d, dtype="<f2").tobytes())
                    if dtype == 8:
                        rnd = np.copysign(np.floor(np.abs(scaled) + np.float32(0.5)), scaled)
                        gold.extend(rnd.astype("i1").tobytes())
                    else:
                        q = np.clip(np.trunc(scaled + np.float32(8.5)), 0, 15).astype("u1")
                        gold.extend((q[:16] | (q[16:] << 4)).tobytes())
                stats = {}
                with dev.phase("kv_quant_probe", stats, quant=True) as quant:
                    quant(p + 1024, p, x.size, dtype)
                actual = dev.download(p + 1024, expected_len)
                if actual != bytes(gold):
                    raise RuntimeError(f"GPU quant smoke mismatch, ggml_type={dtype}")
                result[str(dtype)] = {**stats, "reference_match": True}
    save_json(out / "quant_probe.json", result)


@contextmanager
def llama_worker(args, log, timeout, *, on_error=None, env=None, request_timeout=None):
    with log.open("w", encoding="utf-8") as stderr:
        proc = subprocess.Popen([str(x) for x in args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=stderr, text=True, bufsize=1, start_new_session=True, env=env)
        replies = Queue()

        def read_stdout():
            for line in proc.stdout:
                replies.put(line.strip())
            replies.put(None)

        thread = Thread(target=read_stdout, daemon=True)
        thread.start()

        def send(command):
            proc.stdin.write(command + "\n")
            proc.stdin.flush()

        def poll(expected, wait=0):
            try:
                reply = replies.get(timeout=wait)
            except Empty:
                return None
            if not reply or reply.split(maxsplit=1)[0] != expected:
                tail = log.read_text(errors="replace")[-3500:]
                raise RuntimeError(f"{log.name}: expected {expected}, got {reply!r}\n{tail}")
            return reply.split(maxsplit=1)[1:]

        def receive(expected, command=None):
            if command is not None:
                send(command)
            limit = timeout if expected == "READY" or request_timeout is None else request_timeout
            reply = poll(expected, limit)
            if reply is None:
                tail = log.read_text(errors="replace")[-3500:]
                raise TimeoutError(f"{log.name}: timed out after {limit}s awaiting {expected}\n{tail}")
            return reply

        stopped = False

        def stop():
            nonlocal stopped
            stopped = True
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()

        receive.stop = stop
        receive.send = send
        receive.poll = poll
        try:
            yield receive
            if not stopped:
                if proc.poll() is None:
                    proc.stdin.write("QUIT\n")
                    proc.stdin.flush()
                if proc.wait(timeout=45):
                    raise RuntimeError(f"{log.name}: worker exited {proc.returncode}")
        except BaseException:
            if on_error:
                on_error()
            raise
        finally:
            stop()
            proc.stdin.close()
            thread.join(timeout=3)
            proc.stdout.close()


def one_request(record, name, pair, worker, tmp, steps, diagnostic=False, forced=()):
    clear, = worker("CLEAR", "CLEAR")
    (tmp / "request.bin").write_bytes(make_control(record, pair, forced))
    worker("DONE", "DIAG" if diagnostic else "RUN")
    result = read_json(tmp / "report.json")
    if len(result["llama_output_tokens"]) != steps or result["prompt_tokens_reused"] != record["length"]:
        raise RuntimeError("Unexpected generation length or imported KV position count")
    return {"case": record["id"], "length": record["length"], "repeat": record["repeat"], "format": name,
            "clear_wall_ms": float(clear), **result}


def dump_llama(record, pair, worker, tmp, path):
    worker("CLEAR", "CLEAR")
    (tmp / "request.bin").write_bytes(make_control(record, pair))
    worker("DUMPED", "DUMP")
    shutil.move(tmp / "snapshot.bin", path)
    save_json(path.with_suffix(".json"), {"k": pair[0], "v": pair[1], "snapshot": "live_llama_kv_before_decode",
                                          "global_positions": [0, record["length"] - 1],
                                          "swa_positions": [position_start(SWA[0], record["length"]),
                                                            record["length"] - 1]})


def archive_source(dev, a, records, out):
    import numpy as np

    for record in records:
        n = record["length"]
        source = out / "kv_snapshots" / "trt" / record["id"]
        source.mkdir(parents=True)
        raw_a = dev.download(a + record["offset"], record["bytes"])
        offsets, _ = export_layout(n)
        manifest = record["snapshot"]
        for layer in manifest["layers"]:
            i = layer["layer"]
            pos = position_start(i, n)
            tokens = n - pos
            dim = row_bytes(i) // 4
            shape = (tokens, 2, dim)
            arrays = {kind: np.frombuffer(raw_a, dtype="<f2", count=tokens * 2 * dim,
                                           offset=offsets[i, kind]).reshape(shape) for kind in ("k", "v")}
            filename = f"layer_{i:02}.npz"
            np.savez_compressed(source / filename, positions=np.arange(pos, n, dtype="<i4"), **arrays)
            layer.update(file=filename, shape_k=shape, shape_v=shape)
        save_json(source / "capture_manifest.json", manifest)
        save_json(source / "prompt_info.json", {"token_ids": record["prompt_ids"], "n_tokens_tokenizer": n})


def summarize(out, report):
    rows = []
    fields = ("case", "length", "repeat", "clear_wall_ms", "placement_wall_ms", "placement_cuda_event_ms",
              "quant_gpu_ms", "source_kv_bytes", "placement_payload_bytes", "first_llama_token_ms",
              "decode_wall_ms", "decode_tokens_per_s")
    for fmt, data in report["formats"].items():
        for result in data["runs"]:
            row = {key: result[key] for key in fields}
            row.update(format=fmt, prefill_wall_ms=result["trt_prefill_ms"],
                       prefill_cuda_ms=result["trt_prefill_cuda_ms"],
                       trt_export_wall_ms=result["trt_export_wall_ms"],
                       trt_export_cuda_ms=result["trt_export_cuda_ms"],
                       prefill_chunks=result["trt_prefill_chunks"],
                       handoff_wall_ms=result["trt_export_wall_ms"] + result["placement_wall_ms"])
            if "plan_wall_ms" in result:
                row.update(plan_wall_ms=result["plan_wall_ms"], ipc_map_wall_ms=result["ipc_map_wall_ms"])
                row["handoff_wall_ms"] += row["plan_wall_ms"] + row["ipc_map_wall_ms"]
            rows.append(row)
    if rows:
        with (out / "timings.csv").open("w", newline="") as file:
            table = csv.DictWriter(file, fieldnames=list(rows[0]))
            table.writeheader()
            table.writerows(rows)
    summary = []
    for fmt, length in sorted({(x["format"], x["length"]) for x in rows}):
        batch = [r for r in rows if r["format"] == fmt and r["length"] == length]
        summary.append({"format": fmt, "length": length, "samples": len(batch),
                        **{k: statistics.median(x[k] for x in batch) for k in (
                            "prefill_wall_ms", "prefill_cuda_ms", "trt_export_wall_ms", "placement_wall_ms",
                            "placement_cuda_event_ms", "quant_gpu_ms", "handoff_wall_ms", "first_llama_token_ms",
                            "decode_tokens_per_s", "source_kv_bytes", "placement_payload_bytes")}})
    save_json(out / "summary_medians.json", summary)


def compare_pair(reference, observed, shape):
    import numpy as np

    a = np.memmap(reference, dtype="<f4", mode="r", shape=shape)
    b = np.memmap(observed, dtype="<f4", mode="r", shape=shape)
    metrics = []
    for step in range(shape[0]):
        x, y = a[step].astype("f8"), b[step].astype("f8")
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise RuntimeError(f"Nonfinite full-vocabulary logits at {observed.name}/{step}")
        x0, y0 = x - x.max(), y - y.max()
        px = x0 - np.log(np.exp(x0).sum())
        py = y0 - np.log(np.exp(y0).sum())
        metrics.append({"step": step, "kl_fp16_to_quant": float(np.sum(np.exp(px) * (px - py))),
                        "logit_rmse": float(np.sqrt(np.mean((x - y) ** 2))),
                        "top1_match": int(x.argmax()) == int(y.argmax())})
    return metrics


def run_diagnostics(out, tmp, records, fmt, name, pair, runner, cfg, baseline, comparisons):
    export = cfg["export_mode"] != "metrics"
    steps = cfg["decode_tokens"]
    root = out / "logits" / name if export else tmp / "logits" / name
    root.mkdir(parents=True)
    for record in records:
        if record["repeat"] != 1:
            continue
        length = str(record["length"])
        if name != "fp16" and length not in baseline:
            raise RuntimeError("FP16 teacher-forcing baseline is missing")
        reference = baseline.get(length)
        forced = reference[0] if reference else ()
        row = one_request(record, name, pair, runner, tmp, steps, diagnostic=True, forced=forced)
        raw_file = root / f"n{length}.f32"
        shutil.move(tmp / "logits.f32", raw_file)
        row["teacher_forced_tokens"] = list(forced or row["llama_output_tokens"])
        row["input_seed_token"] = record["first_token"]
        shape = (steps, row["vocab_size"])
        row["logits_shape"] = shape
        row["logits_dtype"] = "<f4"
        if raw_file.stat().st_size != 4 * shape[0] * shape[1]:
            raise RuntimeError("Wrong size of full-vocabulary logits")
        if export:
            row["logits_path"] = str(raw_file.relative_to(out))
            save_json(raw_file.with_suffix(".json"), row)
        if name == "fp16":
            baseline[length] = (row["llama_output_tokens"], raw_file, shape)
        else:
            if reference[2] != shape:
                raise RuntimeError("Incompatible reference and diagnostic vocabulary shapes")
            comparisons[f"{name}/{length}"] = compare_pair(reference[1], raw_file, shape)
            save_json(out / "full_logit_comparison.json", comparisons)
            if not export:
                raw_file.unlink()
        fmt["diagnostics"][length] = row


def capture_trt(cfg, out, tmp, cases, dev, handle_a, capacity, report):
    trt_out = out / "trt"
    trt_out.mkdir()
    trt_cfg = tmp / "trt.json"
    save_json(trt_cfg, dict(cases=cases, uuid=dev.uuid, capacity=capacity,
                            ipc_a=str(handle_a), bridge=cfg["bridge"], warm_seed=cfg["warm_seed"],
                            kv_pool_fraction=cfg["kv_pool_fraction"], prefill_chunk_tokens=cfg["prefill_chunk_tokens"]))
    start = perf_counter()
    report["trt_model_loads"] += 1
    try:
        run_worker([cfg["trt_python"], "-u", "-m", "colab_t4.trt_batch", trt_out, cfg["model_dir"], trt_cfg],
                   out / "trt.log", cfg["trt_timeout"], env={**os.environ, **cfg["trt_env"]})
    except Exception:
        report["trt_failure"] = traceback.format_exc()
        print(report["trt_failure"], flush=True)
        if not (trt_out / "captures.json").is_file():
            raise
    report["trt_process_wall_ms"] = (perf_counter() - start) * 1000
    status_path = trt_out / "failure.json"
    if not status_path.is_file():
        status_path = trt_out / "run_status.json"
    report["trt"] = read_json(status_path)
    captures = read_json(trt_out / "captures.json")
    if (report["trt"]["cuda"] != dev.versions
            or [{k: entry[k] for k in cases[0]} for entry in captures] != cases[:len(captures)]
            or any(entry["snapshot"]["export"]["bytes"] != entry["bytes"] for entry in captures)):
        raise RuntimeError("TRT batch or CUDA identity differs from the arena plan")
    if len(captures) != len(cases) and "trt_failure" not in report:
        raise RuntimeError("TRT exited without reporting a failure or completing the plan")
    report["completed_trt_cases"] = len(captures)
    if len(captures) < len(cases):
        print(f"TRT captured {len(captures)}/{len(cases)}; decoding the completed prefix.", flush=True)
    (tmp / "warm.ids").write_bytes(token_file(read_json(trt_out / "warm_prompt.json")["token_ids"]))
    snapshot_vram(out, "after_trt_exit", report)
    return captures


def pipeline(cfg):
    out = Path(cfg["run_dir"])
    if cfg["export_mode"] not in EXPORT_MODES:
        raise ValueError(f"Unknown export mode: {cfg['export_mode']}")
    cases, cap_a = cases_for(cfg["lengths"], cfg["repeats"])
    report = {"status": "started", "stage": "allocate", "formats": {}, "vram": [],
              "trt_model_loads": 0, "llama_model_loads": 0, "direct_placement": True,
              "llama_measured_runs_expected": len(cases) * len(cfg["formats"]),
              "arena_bytes": cap_a, "kv_rotation": "disabled", "export_mode": cfg["export_mode"],
              "trt_attention_backend": T512_ATTENTION}
    report_path = out / "run_report.json"
    started = perf_counter()
    try:
        dev = Device(cfg["bridge"])
        report["cuda"] = dev.versions
        snapshot_vram(out, "before_ipc", report)
        with TemporaryDirectory(prefix="gemma-kv-direct-") as work:
            tmp = Path(work)
            handle_a = tmp / "a.handle"
            with dev.allocate(cap_a, handle_a) as a:
                report["stage"] = "trt"
                captures = capture_trt(cfg, out, tmp, cases, dev, handle_a, cap_a, report)
                baseline = {}
                comparisons = {}
                selected = archive_cases(captures, cfg["export_mode"])
                generations = 0
                archive_count = 0
                source_archive_ms = 0.0
                for name in cfg["formats"]:
                    report["stage"] = f"llama/{name}"
                    pair = FORMATS[name]
                    fmt = {"k": pair[0], "v": pair[1], "mode": "warmed", "status": "started",
                           "runs": [], "diagnostics": {}}
                    report["formats"][name] = fmt
                    args = [cfg["llama_runner"], cfg["gguf"], tmp, handle_a, dev.uuid, cfg["context"],
                            *pair, cfg["decode_tokens"], cfg["warm_tokens"], cfg["warm_seed"], cap_a, cfg["cubin"]]
                    report["llama_model_loads"] += 1
                    try:
                        with llama_worker(args, out / f"llama_{name}.log", cfg["llama_timeout"]) as runner:
                            load, = runner("READY")
                            fmt["load_wall_ms"] = float(load)
                            snapshot_vram(out, f"{name}/loaded", report)
                            warm, = runner("WARM", "WARM")
                            fmt["warmup_wall_ms"] = float(warm)
                            fmt["warmup_generated_tokens"] = read_json(tmp / "warm_generated.json")
                            if len(fmt["warmup_generated_tokens"]) != cfg["warm_tokens"]:
                                raise RuntimeError("Warmup generated the wrong number of tokens")
                            snapshot_vram(out, f"{name}/warmed", report)
                            for record in captures:
                                result = one_request(record, name, pair, runner, tmp, cfg["decode_tokens"])
                                result.update(trt_prefill_ms=record["prefill_model_wall_ms"],
                                              trt_prefill_cuda_ms=record["prefill_cuda_event_ms"],
                                              trt_prefill_chunks=len(record["prefill_chunks"]),
                                              trt_export_wall_ms=record["snapshot"]["export"]["wall_ms"],
                                              trt_export_cuda_ms=record["snapshot"]["export"]["cuda_event_ms"])
                                fmt["runs"].append(result)
                                generations += 1
                                print(f"{name} {record['id']}: {result['decode_tokens_per_s']:.2f} tok/s", flush=True)
                                save_json(report_path, report)
                            if cfg["compare_logits"] and (len(cfg["formats"]) > 1 or cfg["export_mode"] != "metrics"):
                                run_diagnostics(out, tmp, captures, fmt, name, pair, runner, cfg, baseline, comparisons)
                            if selected:
                                start_dump = perf_counter()
                                dest = out / "kv_snapshots" / name
                                dest.mkdir(parents=True)
                                for record in selected:
                                    dump_llama(record, pair, runner, tmp, dest / f"{record['id']}.bin")
                                    archive_count += 1
                                fmt["archive_wall_ms"] = (perf_counter() - start_dump) * 1000
                        fmt["status"] = "passed"
                    except Exception:
                        fmt.update(status="failed", traceback=traceback.format_exc())
                        print(fmt["traceback"], flush=True)
                    snapshot_vram(out, f"{name}/exit", report)
                    save_json(report_path, report)
                if selected:
                    report["stage"] = "archive_source"
                    start_dump = perf_counter()
                    archive_source(dev, a, selected, out)
                    source_archive_ms = (perf_counter() - start_dump) * 1000
            report["archive"] = {"mode": cfg["export_mode"], "source_snapshots": len(selected),
                                 "llama_snapshots": archive_count, "source_archive_wall_ms": source_archive_ms}
            report["measured_runs"] = generations
        passed = ("trt_failure" not in report and generations == report["llama_measured_runs_expected"]
                  and all(result["status"] == "passed" for result in report["formats"].values()))
        report.update(status="passed" if passed else "partial" if generations else "failed", stage="finished")
        return 0 if passed else 1
    except Exception:
        report.update(status="failed", traceback=traceback.format_exc())
        print(report["traceback"], flush=True)
        return 1
    finally:
        report["wall_ms"] = (perf_counter() - started) * 1000
        save_json(report_path, report)
        summarize(out, report)


def terminate(signum, frame):
    raise InterruptedError(f"Benchmark interrupted by signal {signum}")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, terminate)
    mode, *args = sys.argv[1:]
    if mode == "quant-probe":
        quant_preflight(args[0], args[1], Path(args[2]))
    else:
        if mode != "pipeline":
            raise SystemExit("Expected quant-probe or pipeline")
        sys.exit(pipeline(read_json(Path(args[0]))))
