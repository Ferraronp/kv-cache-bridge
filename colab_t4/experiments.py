"""Independent resident SM89 experiments using an existing Colab runtime."""
import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from random import Random
import os
import re
import shutil
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter
import traceback
import zipfile

from .bench_layout import make_control, token_file
from .config import Config, Run, T512_CONTEXT, prefill_controls
from .experiment_assets import probe, reuse_cuda, reuse_models, reuse_trt
from .experiment_diagnostics import compare_snapshots
from .experiment_transfer import ROUTES
from .ipc_util import read_json
from .kv_layout import export_layout, save_json
from .resident_layout import SOURCE_TYPES, TARGET_FORMATS, prompt_ids
from .run_bench import compare_pair, llama_worker

LENGTHS = (82, 128, 256, 511, 512, 513, 1024, 2048, 4096)
EXTENDED = (8192, 16384, 32768)
GROUPS = ("pipelines", "architectures", "matrix", "numerics", "stress")
WARM_IDS = prompt_ids(82, 13)


@dataclass(frozen=True)
class Settings:
    groups: tuple
    lengths: tuple
    sources: tuple
    targets: tuple
    routes: tuple
    repeats: int
    tokens: int
    stress_transfers: int
    extended: bool
    retain_diagnostics: bool
    architecture_all_formats: bool
    numerics_lengths: tuple
    stress_min_vram_delta_mib: int = 32
    trt_request_timeout: int = 180
    trt_progress: bool = False
    kv_pool_tokens: int | None = None

    def __post_init__(self):
        for selected, allowed in ((self.groups, GROUPS), (self.lengths, LENGTHS + EXTENDED),
                                  (self.sources, SOURCE_TYPES), (self.targets, TARGET_FORMATS),
                                  (self.routes, ROUTES), (self.numerics_lengths, LENGTHS + EXTENDED)):
            if not selected or len(set(selected)) != len(selected) or set(selected) - set(allowed):
                raise ValueError(f"Choose unique values from {tuple(allowed)}. Got {selected}")
        if not self.extended and set(self.lengths) & set(EXTENDED):
            raise ValueError("Lengths above 4096 require --extended")
        if not 2 <= self.tokens <= 128 or self.repeats < 1 or self.stress_transfers < 1:
            raise ValueError("Use 2–128 generated tokens and positive repeat counts")
        if self.trt_request_timeout < 1:
            raise ValueError("Choose a positive TRT request timeout in seconds")
        if self.kv_pool_tokens is not None and self.kv_pool_tokens < 1:
            raise ValueError("Choose a positive KV pool token cap")
        if set(self.groups) & {"pipelines", "numerics", "stress", "architectures"}:
            if self.sources[0] != "fp16" or self.targets[0] != "fp16":
                raise ValueError("Pipelines, architectures, numerics and stress require FP16 first for the baseline")


def gpu_memory():
    result = subprocess.run(["nvidia-smi", "--id=0", "--query-gpu=memory.used,memory.free",
                             "--format=csv,noheader,nounits"], text=True, capture_output=True, timeout=5, check=True)
    used, free = (int(x.strip()) for x in result.stdout.strip().split(","))
    return used, free


class Vram:
    """Sample device-wide memory. Samples can miss peaks shorter than the polling interval."""
    def __enter__(self):
        self.samples = []
        self.error = None
        self.stop = Event()
        self.thread = Thread(target=self.poll, daemon=True)
        self.thread.start()
        return self

    def poll(self):
        while not self.stop.is_set():
            try:
                self.samples.append((perf_counter(), *gpu_memory()))
            except (subprocess.SubprocessError, OSError, ValueError) as exc:
                self.error = str(exc)
                return
            self.stop.wait(.05)

    def peak(self, start, finish):
        samples = [used for clock, used, _ in self.samples if start <= clock <= finish]
        end_used = None
        try:
            end_used, _ = gpu_memory()
            samples.append(end_used)
        except (subprocess.SubprocessError, OSError, ValueError) as exc:
            self.error = str(exc)
        return {"vram_peak_sampled_mib": max(samples, default=None), "vram_samples": len(samples),
                "vram_after_request_mib": end_used}

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join(timeout=6)


def stats(values):
    if not values:
        return None
    ordered = sorted(values)

    def percentile(q):
        point = q * (len(ordered) - 1)
        left = int(point)
        right = min(left + 1, len(ordered) - 1)
        return ordered[left] + (point - left) * (ordered[right] - ordered[left])

    return {"median": statistics.median(values), "mean": statistics.mean(values),
            "min": ordered[0], "max": ordered[-1], "p95": percentile(.95), "p99": percentile(.99)}


def rate(count, wall_ms):
    return 1000 * count / wall_ms if wall_ms > 0 else None


def milliseconds(start, stop=None):
    return 1000 * ((perf_counter() if stop is None else stop) - start)


def logit_metrics(reference, observed, shape):
    rows = [{"step": row["step"], "kl_reference_to_candidate": row["kl_fp16_to_quant"],
             "logit_rmse": row["logit_rmse"], "top1_match": row["top1_match"]}
            for row in compare_pair(reference, observed, shape)]
    return {"mean_kl": statistics.mean(x["kl_reference_to_candidate"] for x in rows),
            "rmse": math.sqrt(statistics.mean(x["logit_rmse"] ** 2 for x in rows)),
            "top1_agreement": statistics.mean(x["top1_match"] for x in rows), "steps": rows}


def rotate_routes(routes, n, repeat, seed):
    initial = list(routes)
    Random(seed + n).shuffle(initial)
    off = (repeat - 1) % len(initial)
    return initial[off:] + initial[:off]


class Suite:
    def __init__(self, run, settings, models, cuda, trt_env, uuid, support, vram, fp8_supported=True):
        self.run, self.s, self.models, self.cuda = run, settings, models, cuda
        self.env = dict(trt_env, LD_LIBRARY_PATH=os.pathsep.join([trt_env["LD_LIBRARY_PATH"], *cuda.library_dirs]))
        self.uuid, self.support, self.vram = uuid, support, vram
        self.fp8_supported = fp8_supported
        self.next_id = 0
        self.success = self.failed = self.skipped = 0
        self.resident_peak = None

    def append(self, row):
        with (self.run.output / "measurements.jsonl").open("a", encoding="utf-8") as out:
            out.write(json.dumps(row, allow_nan=False) + "\n")
            out.flush()
            os.fsync(out.fileno())
        if row.get("status") == "passed":
            self.success += 1
        elif row.get("status") == "failed":
            self.failed += 1
        elif row.get("status") == "skipped":
            self.skipped += 1

    def error(self, **where):
        reason = traceback.format_exc()
        self.append({**where, "status": "failed",
                     "oom_suspected": bool(re.search(r"out.of.memory|cudaMalloc.*fail|failed to allocate", reason, re.I)),
                     "traceback": reason})
        error = sys.exception()
        message = str(error).partition("\n")[0]
        print(f"failed {where}: {type(error).__name__}: {message}", flush=True)

    @contextmanager
    def trt(self, tmp, source, context, lengths, label, *, prefill_mode="chunked", probe_planned_lengths=False):
        cfg = self.run.config
        path = tmp / "trt.json"
        out = self.run.output / f"trt-{label}"
        save_json(path, {"resident": True, "experiment": True, "source_format": source,
                         "context": context, "control": str(tmp), "cases": [{"length": n} for n in lengths],
                         "uuid": self.uuid, "bridge": str(self.cuda.bridge), "cubin": str(self.cuda.cubin),
                         "warm_seed": cfg.warm_seed, "warm_ids": WARM_IDS, "warm_steps": cfg.warm_tokens,
                         "probe_planned_lengths": probe_planned_lengths,
                         "trace_progress": self.s.trt_progress,
                         "kv_pool_tokens": self.s.kv_pool_tokens,
                         "kv_pool_fraction": cfg.kv_pool_fraction, **prefill_controls(prefill_mode, context)})
        args = [cfg.trt_python, "-u", "-m", "colab_t4.trt_batch", out, self.models.trt, path]
        with llama_worker(args, out.with_suffix(".log"), cfg.trt_timeout, env=self.env,
                          request_timeout=self.s.trt_request_timeout) as worker:
            worker("READY")
            yield worker

    @contextmanager
    def llama(self, tmp, target, context, label, trt=None):
        cfg = self.run.config
        (tmp / "warm.ids").write_bytes(token_file(WARM_IDS))
        args = [self.cuda.runner, self.models.gguf, tmp, "-", self.uuid, context, *TARGET_FORMATS[target],
                self.s.tokens, cfg.warm_tokens, cfg.warm_seed, 0, self.cuda.cubin]
        with llama_worker(args, self.run.output / f"llama-{label}.log", cfg.llama_timeout,
                          on_error=trt.stop if trt else None, env=self.cuda.env) as worker:
            worker("READY")
            worker("WARM", "WARM")
            yield worker

    def request(self, tmp, group, n, repeat, source, target, *, variant=0, routes=("direct",), checks=False,
                verify_bytes=False, reference=None):
        self.next_id += 1
        case = {"id": f"{group}-{self.next_id:06}", "group": group, "length": n, "repeat": repeat,
                "variant": variant, "routes": list(routes), "verify_pages": checks, "verify_bytes": verify_bytes,
                "steps": self.s.tokens, "source": source, "target": target, "pair": TARGET_FORMATS[target]}
        ids = prompt_ids(n, variant)
        control = {**case, "offset": 0, "bytes": export_layout(n)[1], "prompt_ids": ids,
                   "first_token": reference["seed"] if reference else 0}
        self.write_control(tmp, control, reference)
        save_json(tmp / "live_case.json", case)
        return case, control

    @staticmethod
    def write_control(tmp, control, reference=None):
        (tmp / "request.bin").write_bytes(
            make_control(control, control["pair"], reference["tokens"] if reference else ()))

    def place(self, trt, llama, tmp, case, control):
        planned, = llama("PLANNED", "PLAN")
        seed, = trt("FIRST", "PREFILL")
        at_first = perf_counter()
        trt("PLACED")
        placed = perf_counter()
        row = read_json(tmp / "trt_result.json")
        if row["prompt_ids"] != control["prompt_ids"] or row["first_token"] != int(seed):
            raise RuntimeError("TRT token IDs differ from the planned request")
        return row, float(planned), at_first, placed

    def hybrid(self, trt, llama, tmp, group, n, repeat, source, target, *, variant=0, checks=False,
               verify_bytes=False, diagnostic=False, reference=None):
        clear, = llama("CLEAR", "CLEAR")
        case, ctrl = self.request(tmp, group, n, repeat, source, target, variant=variant, checks=checks,
                                  verify_bytes=verify_bytes, reference=reference)
        start = perf_counter()
        rec, plan_ms, first, placed = self.place(trt, llama, tmp, case, ctrl)
        ctrl["first_token"] = reference["seed"] if reference else rec["first_token"]
        self.write_control(tmp, ctrl, reference)
        if diagnostic:
            llama("DONE", "HYBRID_DIAG")
            post = None
            end = perf_counter()
        else:
            first_llama_token, = llama("FIRST_LLAMA", "HYBRID")
            post = perf_counter()
            llama("GENERATED")
            end = perf_counter()
            llama("DONE")
        decode = read_json(tmp / "report.json")
        transfer = rec["snapshot"]["routes"]["direct"]
        tokens = [ctrl["first_token"], *decode["llama_output_tokens"]]
        if (len(tokens) != self.s.tokens or decode["prompt_tokens_reused"] != n
                or decode["prompt_tokens_recomputed"] != 0
                or decode["placement_payload_bytes"] != transfer["destination_payload_bytes"]
                or (post is not None and tokens[1] != int(first_llama_token))):
            raise RuntimeError("Hybrid decode did not use the planned KV or generated the wrong number of tokens")
        prefill = rec["prefill_model_wall_ms"]
        row = {**case, **self.vram.peak(start, end), "status": "passed", "context": self.context,
               "pipeline": "hybrid", "residency": "both", "prompt_ids": ctrl["prompt_ids"], "output_tokens": tokens,
               "prefill_ms": prefill, "prefill_cuda_ms": rec["prefill_cuda_event_ms"],
               "prefill_tokens_s": rate(n, prefill), "prefill_chunks": rec["prefill_chunks"],
               "prefill_mode": rec["prefill_mode"], "prompt_tokens_reused": decode["prompt_tokens_reused"],
               "prompt_tokens_recomputed": decode["prompt_tokens_recomputed"],
               "ttft_ms": milliseconds(start, first), "trt_engine_ttft_ms": rec["request_first_token_wall_ms"],
               "first_llama_after_handoff_ms": milliseconds(placed, post) if post is not None else None,
               "first_llama_after_submit_ms": milliseconds(start, post) if post is not None else None,
               "first_llama_engine_decode_ms": decode["first_llama_token_ms"],
               "generation_total_ms": milliseconds(start, end),
               "decode_engine_ms": decode["decode_wall_ms"],
               "decode_engine_tokens_s": rate(len(tokens) - 1, decode["decode_wall_ms"]),
               "decode_ms": milliseconds(first, end), "decode_tokens_s": rate(len(tokens) - 1, milliseconds(first, end)),
               "clear_ms": float(clear), "plan_ms": plan_ms, "ipc_map_ms": rec["ipc_map_wall_ms"],
               "handoff_wall_ms": transfer["wall_ms"] + plan_ms + rec["ipc_map_wall_ms"],
               "source_pages_revalidated": rec["snapshot"]["source_pages_revalidated"],
               "source_pages": [entry["page_ids"] for entry in rec["snapshot"]["layers"]] if checks else None,
               "vocab_size": decode["vocab_size"], "transfer": transfer,
               "timed": not diagnostic and not verify_bytes}
        return row

    def native(self, worker, tmp, engine, residency, n, repeat):
        if engine == "llama":
            worker("CLEAR", "CLEAR")
        case, ctrl = self.request(tmp, "pipelines", n, repeat, "fp16", "fp16")
        start = perf_counter()
        token, = worker("FIRST", "NATIVE")
        first = perf_counter()
        worker("GENERATED")
        end = perf_counter()
        worker("DONE")
        trt = engine == "trt"
        metrics = read_json(tmp / ("trt_result.json" if trt else "native_result.json"))
        if (len(metrics["output_tokens"]) != self.s.tokens or int(token) != metrics["output_tokens"][0]
                or (trt and metrics["prompt_ids"] != ctrl["prompt_ids"])):
            raise RuntimeError("Native pipeline produced an unexpected prompt or output")
        prefill = metrics["prefill_model_wall_ms"] if trt else metrics["prefill_ms"]
        dec = metrics["request_decode_wall_ms"] if trt else metrics["decode_ms"]
        self.append({**case, **self.vram.peak(start, end), "status": "passed", "context": self.context,
                     "pipeline": engine, "residency": residency, "prompt_ids": ctrl["prompt_ids"],
                     "prefill_ms": prefill, "prefill_tokens_s": rate(n, prefill),
                     "prefill_cuda_ms": metrics.get("prefill_cuda_event_ms"),
                     "prefill_chunks": metrics.get("prefill_chunks"), "prefill_mode": metrics.get("prefill_mode"),
                     "ttft_ms": milliseconds(start, first),
                     "engine_ttft_ms": metrics["request_first_token_wall_ms"] if trt else metrics["engine_ttft_ms"],
                     "decode_ms": milliseconds(first, end), "decode_tokens_s": rate(self.s.tokens - 1, milliseconds(first, end)),
                     "decode_engine_ms": dec, "decode_engine_tokens_s": rate(self.s.tokens - 1, dec),
                     "generation_total_ms": milliseconds(start, end), "output_tokens": metrics["output_tokens"]})

    def architecture(self, trt, llama, tmp, n, repeat, source, target, verify=False):
        llama("CLEAR", "CLEAR")
        routes = rotate_routes(self.s.routes, n, repeat, self.run.config.warm_seed)
        case, ctrl = self.request(tmp, "architecture_verify" if verify else "architectures",
                                  n, repeat, source, target, routes=routes, verify_bytes=verify)
        start = perf_counter()
        record, plan_ms, _, placed = self.place(trt, llama, tmp, case, ctrl)
        result = record["snapshot"]["routes"]
        match = None if not verify else len({r["destination_sha256"] for r in result.values()}) == 1
        memory = self.vram.peak(start, placed)
        for route, transfer in result.items():
            self.append({**case, **memory, "pipeline": "hybrid_handoff", "residency": "both",
                         "status": "failed" if match is False else "passed", "context": self.context,
                         "same_source_request": True, "route": route, "route_order": routes.index(route),
                         "prompt_ids": ctrl["prompt_ids"], "destination_byte_equivalent": match,
                         "plan_ms_shared": plan_ms, "ipc_map_ms_shared": record["ipc_map_wall_ms"],
                         "transfer": transfer, "timed": not verify})

    def numerics(self, trt, llama, tmp, n, source, target, references):
        group = "numerics"
        fp16_ref = references.get(("fp16", n))
        row = self.hybrid(trt, llama, tmp, group, n, 1, source, target, diagnostic=True, reference=fp16_ref)
        shape = (self.s.tokens - 1, row["vocab_size"])
        logits = tmp / "logits.f32"
        measured = tmp / f"{row['id']}-imported.f32"
        logits.replace(measured)
        if measured.stat().st_size != 4 * shape[0] * shape[1]:
            raise RuntimeError("Unexpected full-logits size")
        forced = fp16_ref or {"seed": row["output_tokens"][0], "tokens": row["output_tokens"][1:]}
        if target == "fp16":
            references[source, n] = {**forced, "path": measured, "shape": shape}
        comparisons = {}
        for label, ref in (("against_fp16_to_fp16", fp16_ref),
                           ("against_same_trt_source_to_fp16", references.get((source, n)))):
            if ref and ref["path"] != measured:
                if ref["shape"] != shape:
                    raise RuntimeError("Mismatched teacher-forcing vocabulary")
                comparisons[label] = logit_metrics(ref["path"], measured, shape)

        llama("CLEAR", "CLEAR")
        case, ctrl = self.request(tmp, "numerics_imported_kv", n, 1, source, target)
        self.place(trt, llama, tmp, case, ctrl)
        llama("SNAPSHOT", "SNAPSHOT")
        imported_kv = tmp / f"{row['id']}-imported.bin"
        snapshot = tmp / "snapshot.bin"
        snapshot.replace(imported_kv)
        llama("CLEAR", "CLEAR")
        self.request(tmp, "numerics_native_kv", n, 1, source, target, reference=forced)
        llama("DONE", "NATIVE_DIAG")
        if logits.stat().st_size != measured.stat().st_size:
            raise RuntimeError("Native and imported diagnostics have different logit shapes")
        comparisons["against_same_format_native_llama"] = logit_metrics(logits, measured, shape)
        kv = compare_snapshots(snapshot, imported_kv, n, TARGET_FORMATS[target])
        self.append({**row, "shape": shape, "teacher_forcing": forced["tokens"], "seed_token": forced["seed"],
                     "logit_comparisons": comparisons, "same_format_native_kv": kv,
                     "comparison_sources": {"against_fp16_to_fp16": "TRT source storage and llama target precision",
                                            "against_same_trt_source_to_fp16": "llama target precision at fixed TRT source",
                                            "against_same_format_native_llama": "backends, weights and cache origins"}})
        if self.s.retain_diagnostics:
            raw = self.run.output / "diagnostics"
            raw.mkdir(exist_ok=True)
            for path, label in ((logits, "native.f32"), (measured, "imported.f32"),
                                (snapshot, "native.bin"), (imported_kv, "imported.bin")):
                shutil.copyfile(path, raw / f"{row['id']}-{label}")
        logits.unlink()
        snapshot.unlink()
        imported_kv.unlink()
        if target != "fp16":
            measured.unlink()

    def stress(self, trt, llama, tmp):
        rows, signatures, tokens_by_prompt, memory = [], {}, {}, []
        hashes = {}
        issues = []
        try:
            for repeat in range(1, self.s.stress_transfers + 1):
                variant = (repeat - 1) % 3
                fingerprint = repeat <= 3 or repeat > self.s.stress_transfers - 3
                row = self.hybrid(trt, llama, tmp, "stress", 4096, repeat, "fp16", "fp16", variant=variant,
                                  checks=True, verify_bytes=fingerprint)
                used = row["vram_after_request_mib"]
                if used is not None:
                    memory.append(used)
                token_ids = row["output_tokens"]
                expected = tokens_by_prompt.setdefault(variant, token_ids)
                if expected != token_ids:
                    issues.append(f"Output drift for variant {variant} at repeat {repeat}")
                pages = tuple(tuple(p) for p in row["source_pages"])
                reused = pages in signatures
                signatures[pages] = repeat
                if not row["source_pages_revalidated"]:
                    issues.append(f"Missing post-transfer page check for repeat {repeat}")
                if fingerprint:
                    digest = row["transfer"]["destination_sha256"]
                    expected_hash = hashes.setdefault(variant, digest)
                    if digest != expected_hash:
                        issues.append(f"KV digest drift for variant {variant} at repeat {repeat}")
                self.append({**row, "vram_idle_mib": used, "source_page_pattern_previously_seen": reused,
                             "output_matches_prior_variant": expected == token_ids})
                rows.append(row)
        finally:
            # Ignore early growth from allocator/cache warmup. This is a sampled signal.
            steady = memory[min(10, len(memory) // 3):]
            window = min(10, len(steady) // 2)
            delta = statistics.median(steady[-window:]) - statistics.median(steady[:window]) if window else None
            if len(hashes) > 1 and len(set(hashes.values())) != len(hashes):
                issues.append("Different prompt variants produced duplicate KV fingerprints")
            report = {"expected_transfers": self.s.stress_transfers, "completed_transfers": len(rows),
                      "status": "incomplete" if len(rows) != self.s.stress_transfers else "failed" if issues else "passed",
                      "input_variants": len(tokens_by_prompt), "distinct_page_patterns": len(signatures),
                      "idle_vram_mib": memory, "steady_median_delta_mib": delta,
                      "leak_signal": delta > self.s.stress_min_vram_delta_mib if delta is not None else None,
                      "leak_signal_threshold_mib": self.s.stress_min_vram_delta_mib,
                      "page_checks": sum(row["source_pages_revalidated"] for row in rows),
                      "issues": issues, "hashes_by_variant": hashes,
                      "handoff_wall_ms": stats([r["handoff_wall_ms"] for r in rows]),
                      "transfer_wall_ms": stats([r["transfer"]["wall_ms"] for r in rows]),
                      "transfer_cuda_ms": stats([r["transfer"]["cuda_event_ms"] for r in rows])}
            self.run.json("stress_summary.json", report)
            if issues and len(rows) == self.s.stress_transfers:
                self.append({"group": "stress", "status": "failed", "issues": issues})

    def isolated(self, tmp, lengths):
        for engine in ("trt", "llama"):
            if engine == "llama" and not self.target_ok("fp16"):
                continue
            try:
                context = (self.trt(tmp, "fp16", self.context, lengths, f"iso-{self.context}") if engine == "trt"
                           else self.llama(tmp, "fp16", self.context, f"iso-{self.context}"))
                with context as worker:
                    for n in lengths:
                        for repeat in range(1, self.s.repeats + 1):
                            self.native(worker, tmp, engine, "isolated", n, repeat)
            except Exception:
                self.error(group="pipelines", pipeline=engine, residency="isolated", context=self.context)

    def target_ok(self, target):
        return self.support[target]["status"] == "passed"

    def pair(self, trt, llama, tmp, lengths, source, target, refs, stress):
        s = self.s
        baseline = (source, target) == ("fp16", "fp16")
        for n in lengths:
            if "pipelines" in s.groups and baseline:
                for repeat in range(1, s.repeats + 1):
                    # Rotate service order across repetitions. The two warm engines and
                    # exact input IDs are shared with the format-matrix benchmark.
                    for engine in ("trt", "llama") if repeat % 2 else ("llama", "trt"):
                        self.native(trt if engine == "trt" else llama, tmp, engine, "both", n, repeat)
            if "matrix" in s.groups or ("pipelines" in s.groups and baseline):
                group = "pipelines" if "pipelines" in s.groups and baseline else "matrix"
                for repeat in range(1, s.repeats + 1):
                    self.append(self.hybrid(trt, llama, tmp, group, n, repeat, source, target))
            if "architectures" in s.groups and (baseline or s.architecture_all_formats):
                for repeat in range(1, s.repeats + 1):
                    self.architecture(trt, llama, tmp, n, repeat, source, target)
                self.architecture(trt, llama, tmp, n, 1, source, target, verify=True)
            print(f"complete {source} → {target}, n={n}, ctx={self.context}", flush=True)
        if stress and baseline:
            self.stress(trt, llama, tmp)
        if "numerics" in s.groups:
            for n in lengths:
                if n in s.numerics_lengths:
                    self.numerics(trt, llama, tmp, n, source, target, refs)

    def plans(self):
        normal = tuple(n for n in self.s.lengths if n <= 4096)
        if normal or "stress" in self.s.groups:
            yield T512_CONTEXT, normal, "stress" in self.s.groups
        for n in self.s.lengths:
            if n > 4096:
                yield ((n + self.s.tokens + 255) // 256) * 256, (n,), False

    def eligible(self, context, lengths):
        if context == T512_CONTEXT:
            return True
        n = lengths[0]
        model = read_json(self.run.output / "models.json")
        positions = model["trt_max_position_embeddings"]
        if not positions or context > positions:
            self.append({"status": "skipped", "context": context, "length": n, "reason": "TRT model position limit"})
            return False
        used, free = gpu_memory()
        added_mb = (context - T512_CONTEXT) * (16384 + 57344) / 2**20
        # Known both-resident footprint when available. Otherwise use a conservative
        # admission threshold. This is a heuristic and OOM can still be reported.
        required = ((max(0, self.resident_peak - used) if self.resident_peak is not None else 19 * 1024)
                    + added_mb + 768)
        if free < required:
            self.append({"status": "skipped", "context": context, "length": n, "reason": "VRAM admission estimate",
                         "free_mib": free, "estimated_required_mib": required})
            return False
        return True

    def execute(self):
        for context, lengths, stress in self.plans():
            if not self.eligible(context, lengths):
                continue
            self.context = context
            with TemporaryDirectory(prefix=f"kv-experiment-{context}-") as work:
                tmp = Path(work)
                if "pipelines" in self.s.groups:
                    self.isolated(tmp, lengths)
                references = {}
                for source in self.s.sources:
                    if source == "fp8" and not self.fp8_supported:
                        if set(self.s.groups) & {"matrix", "numerics"} or self.s.architecture_all_formats:
                            self.append({"status": "skipped", "source": source, "context": context,
                                         "reason": "FP8 IPC conversion preflight failed", "log": "experiment-ipc.log"})
                        continue
                    source_stack = ExitStack()
                    trt = None
                    try:
                        for target in self.s.targets:
                            baseline = (source, target) == ("fp16", "fp16")
                            need = (set(self.s.groups) & {"matrix", "numerics"}
                                    or ("architectures" in self.s.groups and self.s.architecture_all_formats)
                                    or (baseline and set(self.s.groups) & {"pipelines", "architectures", "stress"}))
                            if not need:
                                continue
                            if not self.target_ok(target):
                                self.append({"source": source, "target": target, "context": context,
                                             "reason": "CUDA Flash Attention preflight failed",
                                             "support": self.support[target], "status": "skipped"})
                                continue
                            label = f"{source}-{target}-{context}"
                            if trt is None:
                                try:
                                    trt = source_stack.enter_context(self.trt(
                                        tmp, source, context, (*lengths, *((4096,) if stress else ())), label))
                                except Exception:
                                    self.error(group="startup", engine="trt", source=source, context=context)
                                    break
                            try:
                                with self.llama(tmp, target, context, label, trt) as llama:
                                    used, free = gpu_memory()
                                    if context == T512_CONTEXT:
                                        self.resident_peak = max(self.resident_peak or 0, used)
                                    self.append({"status": "info", "group": "residency", "source": source, "target": target,
                                                 "context": context, "used_mib": used, "free_mib": free})
                                    self.pair(trt, llama, tmp, lengths, source, target, references, stress)
                            except Exception:
                                self.error(group="pair", source=source, target=target, context=context)
                                # If the receiver failed while TRT still mapped its allocation, the
                                # worker context killed TRT before destroying the receiver.
                                try:
                                    source_stack.close()
                                except Exception:
                                    self.error(group="shutdown", engine="trt", source=source, context=context)
                                finally:
                                    source_stack = ExitStack()
                                    trt = None
                    finally:
                        try:
                            source_stack.close()
                        except Exception:
                            self.error(group="shutdown", engine="trt", source=source, context=context)


def archive_run(output):
    output = Path(output)
    archive = output.with_name(f"kv_experiments_{output.name}.zip")
    pending = archive.with_suffix(".part")
    try:
        with zipfile.ZipFile(pending, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as files:
            for file in sorted(output.rglob("*")):
                if file.is_file() and file.suffix not in {".sqlite", ".nsys-rep"}:
                    files.write(file, file.relative_to(output))
        pending.replace(archive)
    finally:
        pending.unlink(missing_ok=True)
    return archive


def summarize_run(output):
    import csv
    from collections import defaultdict

    from .experiment_audit import read_measurements

    groups = defaultdict(list)
    table = []
    fields = ("id", "group", "context", "pipeline", "residency", "source", "target", "route", "length", "repeat")
    metrics = ("prefill_ms", "prefill_cuda_ms", "prefill_tokens_s", "ttft_ms", "first_llama_after_handoff_ms",
               "first_llama_after_submit_ms", "decode_tokens_s", "decode_engine_tokens_s", "generation_total_ms",
               "vram_peak_sampled_mib", "handoff_wall_ms", "source_payload_bytes", "destination_payload_bytes",
               "conversion_wall_ms", "conversion_cuda_ms", "effective_conversion_gb_s",
               "source_payload_gb_s", "d2d_copies", "d2d_bytes", "conversion_kernels", "intermediate_requested_bytes")
    for row in read_measurements(output / "measurements.jsonl"):
        if row.get("status") != "passed" or row.get("timed") is False:
            continue
        measured = {**row, **row.get("transfer", {})}
        table.append({key: measured.get(key) for key in (*fields, *metrics)})
        groups[tuple(measured.get(key) for key in fields[1:-1])].append(measured)
    with (output / "timings.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=[*fields, *metrics])
        writer.writeheader()
        writer.writerows(table)
    save_json(output / "summary.json", [
        {**dict(zip(fields[1:-1], key, strict=True)), "samples": len(rows),
         **{m: stats([row[m] for row in rows if row.get(m) is not None]) for m in metrics}}
        for key, rows in groups.items()])


def values(arg, cast=str):
    return tuple(cast(x.strip()) for x in arg.split(",") if x.strip())


def settings_from_args(args):
    lengths = values(args.lengths, int) if args.lengths else LENGTHS + (EXTENDED if args.extended else ())
    groups = GROUPS if args.full else values(args.groups)
    return Settings(groups=groups, lengths=lengths, sources=values(args.sources), targets=values(args.targets),
                    routes=values(args.routes), repeats=args.repeats, tokens=args.tokens,
                    stress_transfers=args.stress_transfers, extended=args.extended,
                    retain_diagnostics=args.retain_diagnostics, architecture_all_formats=args.architecture_all_formats,
                    numerics_lengths=values(args.numerics_lengths, int), trt_request_timeout=args.trt_request_timeout,
                    trt_progress=args.trt_progress, kv_pool_tokens=args.kv_pool_tokens)


def configure(args):
    cfg = Config(lengths=(82,), repeats=1, decode_tokens=args.tokens, warm_tokens=args.warm_tokens,
                 kv_pool_fraction=args.kv_pool_fraction, **({"output_root": args.output_root} if args.output_root else {}))
    if not 0 < args.kv_pool_fraction < 1:
        raise ValueError("KV pool fraction must be between 0 and 1")
    if args.profile_output:
        run = Run(cfg, args.profile_output, (8, 9))
    else:
        run = Run.start(cfg)
    if run.sm != (8, 9):
        raise RuntimeError("These experiments require SM89")
    return run


def execute(run, args, settings):
    status = {"status": "started", "started_utc": datetime.now(timezone.utc).isoformat()}
    run.json("status.json", status)
    suite = None
    try:
        env = reuse_trt(run)
        cuda = reuse_cuda(run, env)
        if args.prepare_only:
            print(f"Experiment runner: {cuda.runner}", flush=True)
            status["status"] = "prepared"
            return
        models = reuse_models(run, args.trt_model, args.gguf)
        run.json("settings.json", {**asdict(settings), "warm_tokens": run.config.warm_tokens,
                                 "warm_prompt_ids": WARM_IDS, "kv_pool_fraction": args.kv_pool_fraction,
                                 "trt_fp8": "E4M3FN unit scale (1.0), FP16 SDPA",
                                 "llama_fp8": "GGML F8_E4M3 E4M3FN unit scale (1.0)",
                                 "trt_tokens_per_chunk": 512, "llama_tokens_per_batch": 512, "llama_ubatch": 128,
                                 "effective_bandwidth": "payload accounting, no physical VRAM traffic counters",
                                 "vram": "nvidia-smi GPU-wide sampling, 50 ms polling gap plus a post-request reading"})
        probe_all = (bool(set(settings.groups) & {"matrix", "numerics"})
                     or ("architectures" in settings.groups and settings.architecture_all_formats))
        uuid, support, fp8_supported = probe(run, cuda, settings.targets if probe_all else ("fp16",))
        with Vram() as vram:
            suite = Suite(run, settings, models, cuda, env, uuid, support, vram, fp8_supported)
            suite.execute()
            status.update(status="partial" if suite.failed or suite.skipped or not suite.success else "passed",
                          passed_rows=suite.success, failed_rows=suite.failed, skipped_rows=suite.skipped,
                          vram_sampling_error=vram.error)
    except BaseException:
        status.update(status="interrupted" if sys.exc_info()[0] is KeyboardInterrupt else "failed",
                      traceback=traceback.format_exc())
        raise
    finally:
        status["finished_utc"] = datetime.now(timezone.utc).isoformat()
        run.json("status.json", status)
        if suite is not None:
            print(f"Experiment {status['status']}: {suite.success} passed, {suite.failed} failed, "
                  f"{suite.skipped} skipped", flush=True)
        if not args.prepare_only:
            summarize_run(run.output)
            if not args.no_zip and not args.profile_output:
                print(f"Results ZIP: {archive_run(run.output)}", flush=True)
    return 2 if suite.failed or not suite.success else 0


def profiled(nsys, run, args):
    from .experiment_audit import audit, read_measurements

    trace = run.output / "conversion.nsys-rep"
    # The child keeps the same run directory. ZIP creation waits for the audit.
    code = subprocess.call([nsys, "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
                            "--wait=all", "-o", str(trace.with_suffix("")), sys.executable, "-u", "-m",
                            "colab_t4.experiments", *sys.argv[1:], "--profile-output", str(run.output)])
    sqlite = run.output / "conversion.sqlite"
    status = {"status": "unverified", "reason": "Nsight did not produce a trace"}
    if trace.is_file():
        try:
            if not run.logged("experiment-nsys-export", [nsys, "export", "--type", "sqlite",
                              "--output", sqlite, trace], check=False, timeout=600) and sqlite.is_file():
                status = audit(sqlite, read_measurements(run.output / "measurements.jsonl"))
            else:
                status = {"status": "unverified", "reason": "Could not export Nsight SQLite"}
        except Exception as exc:
            status = {"status": "unverified", "reason": str(exc)}
    run.json("trace_audit.json", status)
    if not args.no_zip:
        print(f"Results ZIP: {archive_run(run.output)}", flush=True)
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Enable all five groups")
    parser.add_argument("--groups", default="pipelines,architectures,matrix,numerics")
    parser.add_argument("--lengths", help="Comma-separated exact prompt lengths")
    parser.add_argument("--extended", action="store_true", help="Allow 8192, 16384 and 32768 subject to admission")
    parser.add_argument("--sources", default=",".join(SOURCE_TYPES))
    parser.add_argument("--targets", default=",".join(TARGET_FORMATS))
    parser.add_argument("--routes", default=",".join(ROUTES))
    parser.add_argument("--repeats", default=5, type=int)
    parser.add_argument("--tokens", default=128, type=int)
    parser.add_argument("--warm-tokens", default=16, type=int)
    parser.add_argument("--kv-pool-fraction", default=.12, type=float)
    parser.add_argument("--kv-pool-tokens", type=int, help="Optional TRT V2 KV token cap for comparison")
    parser.add_argument("--stress-transfers", default=100, type=int)
    parser.add_argument("--trt-request-timeout", type=int, default=180, help="Seconds to wait for each TRT request reply")
    parser.add_argument("--trt-progress", action="store_true", help="Log TRT IPC and prefill stages for diagnosis")
    parser.add_argument("--numerics-lengths", default="82,512,513,4096")
    parser.add_argument("--architecture-all-formats", action="store_true")
    parser.add_argument("--retain-diagnostics", action="store_true")
    parser.add_argument("--prepare-only", action="store_true", help="Build just the experimental C++ executable")
    parser.add_argument("--profile", action="store_true", help="Use Nsight Systems only if already installed")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--trt-model", type=Path)
    parser.add_argument("--gguf", type=Path)
    parser.add_argument("--no-zip", action="store_true")
    parser.add_argument("--profile-output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    settings = settings_from_args(args)
    run = configure(args)
    if args.profile and not args.profile_output and not args.prepare_only:
        nsys = shutil.which("nsys")
        if nsys:
            return profiled(nsys, run, args)
        run.json("trace_audit.json", {"status": "unverified", "reason": "Nsight Systems is not installed"})
    return execute(run, args, settings) or 0


if __name__ == "__main__":
    raise SystemExit(main())
