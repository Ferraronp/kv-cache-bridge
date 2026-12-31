"""Measure batched TRT, llama.cpp and hybrid FP16 KV handoff."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
from statistics import median
import struct
from tempfile import TemporaryDirectory
from time import perf_counter

from .batch_layout import BATCH_SIZES, FIXED_LENGTHS, MIXED_LENGTHS, batch_prompts
from .bench_layout import make_control, token_file
from .config import DEFAULT_BUILDS_ROOT, STATE_DIR, T512_CHUNK_TOKENS, Config, Run, environment
from .experiment_assets import probe, reuse_cuda, reuse_gguf
from .experiments import Vram, WARM_IDS
from .ipc_util import read_json
from .kv_layout import export_layout, save_json
from .models import prepare_gguf
from .prefill_smoke import hybrid_assets, trt_assets
from .resident_assets import prepare_resident_cuda
from .resident_layout import TARGET_FORMATS
from .run_bench import llama_worker
from .trt_runtime import prepare_trt

FP16 = TARGET_FORMATS["fp16"]
PIPELINES = ("trt", "llama", "hybrid")
TAIL_PIPELINES = ("hybrid-full-prefix", "hybrid-kv-only")
TRT_NATIVE = {"trt": "BATCH_NATIVE", "trt-pruned": "BATCH_NATIVE_PRUNED"}
ALL_PIPELINES = (*TAIL_PIPELINES, "trt-pruned", *PIPELINES)
DIAGNOSTIC_LENGTH = 514  # The imported prefix starts just beyond the 512-token SWA window.


def parse_pipelines(value):
    if value == "all":
        return ALL_PIPELINES
    names = tuple(item.strip() for item in value.split(","))
    if len(set(names)) != len(names) or set(names) - set(ALL_PIPELINES):
        raise ValueError("Choose distinct pipelines from: " + ", ".join(ALL_PIPELINES))
    return names


def prepare_llama_only_assets(run, gguf, *, prepare_missing):
    env = environment()
    if nvcc := shutil.which("nvcc"):
        env.setdefault("CUDA_HOME", str(Path(nvcc).resolve().parent.parent))
    try:
        model = reuse_gguf(run, gguf)
    except FileNotFoundError:
        if not prepare_missing or gguf is not None:
            raise
        env = prepare_trt(run)
        model = prepare_gguf(run, dict(env, HF_HUB_OFFLINE="0", TRANSFORMERS_OFFLINE="0"))
    try:
        cuda = reuse_cuda(run, env)
    except FileNotFoundError:
        if not prepare_missing:
            raise
        if "CUDA_HOME" not in env:
            env = prepare_trt(run)
        prepare_resident_cuda(run, env, ("fp16",))
        cuda = reuse_cuda(run, env)
    return model, cuda


def workloads(size, fixed_lengths):
    for length in fixed_lengths:
        yield str(length), (length,) * size
    mix = tuple(n for n in MIXED_LENGTHS if n <= max(fixed_lengths))
    if len(mix) < 2:
        mix = fixed_lengths
    if size > 1 and len(mix) > 1:
        yield "mixed", tuple(mix[i % len(mix)] for i in range(size))


def configure_case(directory, lengths, variant, steps, *, llama_slots=True, prefix=False, verify_io=False,
                   buffer_offsets=()):
    save_json(directory / "batch_case.json",
              {"lengths": lengths, "variant": variant, "steps": steps, "verify_kv": verify_io,
               "buffer_offsets": buffer_offsets})
    if llama_slots:
        prompts = batch_prompts(lengths, variant)
        (directory / "batch.size").write_text(f"{len(prompts)}\n")
        for slot in range(len(prompts)):
            (directory / f"slot-{slot}").mkdir(exist_ok=True)
        if prefix:
            (directory / "last-prompt.ids").write_bytes(token_file([ids[-1] for ids in prompts]))
            prompts = [ids[:-1] for ids in prompts]
        write_slots(directory, prompts, [0] * len(prompts))


def write_slots(directory, prompts, seeds):
    for slot, (prompt, seed) in enumerate(zip(prompts, seeds, strict=True)):
        control = {"prompt_ids": prompt, "length": len(prompt), "first_token": seed,
                   "offset": 0, "bytes": export_layout(len(prompt))[1]}
        folder = directory / f"slot-{slot}"
        (folder / "request.bin").write_bytes(make_control(control, FP16, streams=len(prompts)))


def check_output(row, lengths, steps):
    tokens = row["output_tokens"]
    if len(tokens) != len(lengths) or any(len(output) != steps for output in tokens):
        raise RuntimeError("Engine output did not cover every sequence and decode step")


def check_trt_batch(row):
    size = row["batch_size"]
    if row["pipeline"] == "llama" or size == 1:
        return
    if (row["queue_arrivals"] != size or row["first_context_batch"] != size
            or (row["pipeline"] in TRT_NATIVE and row["workload"] != "mixed" and row["max_decode_batch"] != size)):
        raise RuntimeError(
            f"TRT batch {size} was split ({row['workload']}, {row['pipeline']}): "
            f"queue={row['queue_arrivals']}, first prefill={row['first_context_batch']}, "
            f"peak decode={row['max_decode_batch']}, KV pool={row['kv_pool']}"
        )


HYBRID_COMMANDS = {
    "hybrid": "BATCH_PREFILL",
    "hybrid-full-prefix": "BATCH_PREFILL_PREFIX",
    "hybrid-kv-only": "BATCH_PREFILL_KV",
}


def finish_hybrid(pipeline, source, llama, directory, lengths, plan_ms, clock_ms, *, verify_io=False):
    prefix = pipeline in TAIL_PIPELINES
    if prefix:
        expected_layers = 24 if pipeline == "hybrid-kv-only" else 42
        if (source["output_tokens"] or source["max_decode_batch"]
                or source["trt_layers_per_forward"] != expected_layers):
            raise RuntimeError("TRT prefix worker returned a seed, ran decode, or used the wrong layer count")
        command = "BATCH_CHECK_PREFIX" if verify_io else "BATCH_DECODE_PREFIX"
    else:
        check_output(source, lengths, 1)
        seeds = [output[0] for output in source["output_tokens"]]
        for slot, seed in enumerate(seeds):
            with (directory / f"slot-{slot}" / "request.bin").open("r+b") as control:
                control.seek(8)  # KVC3 magic followed by prompt length.
                control.write(struct.pack("<I", seed))
        command = "BATCH_DECODE"
    if prefix:
        llama("BATCH_FIRST", command)
        first_timing = {"batch_ttft_ms": clock_ms()}
        llama("BATCH_DONE")
    else:
        decode_submit_ms = clock_ms()
        llama("BATCH_DONE", command)
    target = read_json(directory / "llama_batch.json")
    if not prefix:
        first_timing = {
            "first_llama_tokens_after_submit_ms": [decode_submit_ms + value for value in target["first_tokens_ms"]]
        }
    transferred = sum(frame["payload_bytes"] for frame in source["transfers"])
    imported = tuple(n - int(prefix) for n in lengths)
    expected = sum(export_layout(n)[1] for n in imported)
    if (target["prompt_tokens_reused"] != sum(imported) or target["prompt_tokens_recomputed"] != 0
            or transferred != expected or target["transfer_payload_bytes"] != expected):
        raise RuntimeError("Hybrid batch did not restore all the expected KV slots")
    if prefix:
        if (target["last_prompt_tokens_evaluated"] != len(lengths)
                or source["trt_prompt_tokens"] != sum(imported)):
            raise RuntimeError("The two workers did not cover the prefix and final prompt tokens exactly once")
    elif [output[0] for output in target["output_tokens"]] != seeds:
        raise RuntimeError("Hybrid batch did not preserve TRT seeds")
    return {**target, "prefill_ms": source["prefill_ms"], "prefill_cuda_ms": source["prefill_cuda_ms"],
           "max_context_batch": source["max_context_batch"], "prefill_forwards": source["prefill_forwards"],
           **{key: source[key] for key in ("first_context_batch", "queue_arrivals", "kv_pool",
                                          "trt_prompt_tokens", "trt_layers_per_forward",
                                          "trt_internal_tokens_per_request") if key in source},
           **first_timing,
           "trt_first_tokens_ms": source["first_tokens_ms"], "context_ready_ms": source["context_ready_ms"],
           "plan_ms": float(plan_ms), "ipc_map_ms": source["ipc_map_ms"], "transfers": source["transfers"],
           "handoff_ms": float(plan_ms) + source["ipc_map_ms"] + sum(x["handoff_ms"] for x in source["transfers"]),
           "handoff_cuda_ms": sum(x["cuda_event_ms"] for x in source["transfers"])}


def timed_pipeline(pipeline, trt, llama, directory, lengths, steps, vram, *, verify_io=False):
    if pipeline not in TRT_NATIVE:
        llama("CLEAR", "CLEAR")
    start = perf_counter()
    if pipeline in TRT_NATIVE:
        trt("BATCH_DONE", TRT_NATIVE[pipeline])
        row = read_json(directory / "trt_batch.json")
    elif pipeline == "llama":
        llama("BATCH_DONE", "BATCH_NATIVE")
        row = read_json(directory / "llama_batch.json")
    else:
        plan_ms, = llama("BATCH_PLANNED", "BATCH_PLAN")
        trt("BATCH_DONE", HYBRID_COMMANDS[pipeline])
        row = finish_hybrid(pipeline, read_json(directory / "trt_batch.json"), llama, directory, lengths,
                            plan_ms, lambda: (perf_counter() - start) * 1000, verify_io=verify_io)
    finish = perf_counter()
    check_output(row, lengths, steps)
    elapsed = (finish - start) * 1000
    return {**row, **vram.peak(start, finish), "pipeline": pipeline, "total_ms": elapsed,
            "prefill_tokens_s": row.get("trt_prompt_tokens", sum(lengths)) * 1000 / row["prefill_ms"],
            "requests_s": len(lengths) * 1000 / elapsed}


def verify_tail_boundary(run, trt, llama, directory, size, steps, vram):
    length = min(DIAGNOSTIC_LENGTH, max(run.config.lengths))
    lengths = (length,) * size
    reports = {}
    print(f"Batch {size}: checking KV bytes and first logits at {length} prompt tokens", flush=True)
    for pipeline in TAIL_PIPELINES:
        configure_case(directory, lengths, 0, steps, prefix=True, verify_io=True)
        row = timed_pipeline(pipeline, trt, llama, directory, lengths, steps, vram, verify_io=True)
        check_trt_batch({**row, "batch_size": size, "workload": str(length)})
        reports[pipeline] = tail_diagnostic(row, directory, size)
    check_tail_diagnostics(run, size, lengths, reports)


def tail_diagnostic(row, directory, size):
    kv = {}
    for transfer in row["transfers"]:
        kv.update(zip(transfer["slots"], transfer["kv_sha256"], strict=True))
    logits = (directory / "first-logits.f32").read_bytes()
    if sorted(kv) != list(range(size)) or len(logits) != size * row["vocab_size"] * 4:
        raise RuntimeError("Incomplete A/B diagnostics for the Gemma4 E4B batch")
    return {"kv_sha256": [kv[slot] for slot in range(size)],
            "first_logits_sha256": sha256(logits).hexdigest(),
            "output_tokens": row["output_tokens"]}


def check_tail_diagnostics(run, size, lengths, reports):
    passed = reports[TAIL_PIPELINES[0]] == reports[TAIL_PIPELINES[1]]
    run.json(f"batch-{size}-tail-io.json", {"lengths": lengths, "match": passed, "pipelines": reports})
    if not passed:
        raise RuntimeError(f"KV bytes, first logits or output tokens differ in batch {size} A/B")


def run_size(run, model, env, size, steps, vram, append, *, pipelines, llama_runtime=None, uniform_only=False):
    cfg = run.config
    uses_bridge = any(name not in TRT_NATIVE and name != "llama" for name in pipelines)
    check_tail = all(name in pipelines for name in TAIL_PIPELINES)
    cases = ([(str(n), (n,) * size) for n in cfg.lengths] if uniform_only else list(workloads(size, cfg.lengths)))
    with TemporaryDirectory(prefix=f"kv-batch-{size}-") as work, ExitStack() as workers:
        directory = Path(work)
        trt = llama = None
        if model is not None:
            probe_lengths = {n for _, lengths in cases for n in lengths}
            if check_tail:
                probe_lengths.add(min(DIAGNOSTIC_LENGTH, max(cfg.lengths)))
            if any(name in TAIL_PIPELINES for name in pipelines):
                probe_lengths.update([n - 1 for n in probe_lengths])
            config = {
                "resident": True, "experiment": True, "source_format": "fp16", "native_batch_only": not uses_bridge,
                "batch_size": size, "context": max(cfg.context, T512_CHUNK_TOKENS), "control": directory.as_posix(),
                "prefill_chunk_tokens": T512_CHUNK_TOKENS * size,
                "cases": [{"length": n} for n in sorted(probe_lengths)],
                "warm_seed": cfg.warm_seed, "warm_ids": WARM_IDS, "warm_steps": 0, "kv_pool_fraction": cfg.kv_pool_fraction,
            }
            trt_env = env
            if uses_bridge:
                _, cuda, uuid = llama_runtime
                config.update(bridge=str(cuda.bridge), uuid=uuid, cubin=str(cuda.cubin))
                trt_env = dict(env, LD_LIBRARY_PATH=os.pathsep.join([*cuda.library_dirs, env["LD_LIBRARY_PATH"]]))
            trt_config = run.json(f"batch-{size}-trt.json", config)
            trt_cmd = [cfg.trt_python, "-u", "-m", "colab_t4.trt_batch",
                       run.output / f"batch-{size}-trt", model, trt_config]
            print(f"Batch {size}: loading TRT", flush=True)
            trt = workers.enter_context(llama_worker(trt_cmd, run.output / f"batch-{size}-trt.log", cfg.trt_timeout,
                                                     env=trt_env, request_timeout=300))
            trt("READY")
        if llama_runtime is not None:
            gguf, cuda, uuid = llama_runtime
            llama_cmd = [cuda.runner, gguf, directory, "-", uuid, cfg.context, *FP16,
                         steps, 1, cfg.warm_seed, 0, cuda.cubin, size]
            print(f"Batch {size}: loading llama.cpp", flush=True)
            llama = workers.enter_context(llama_worker(llama_cmd, run.output / f"batch-{size}-llama.log",
                                                       cfg.llama_timeout, env=cuda.env,
                                                       on_error=trt.stop if trt is not None else None, request_timeout=300))
            llama("READY")
        configure_case(directory, (82,) * size, 0, 2, llama_slots=llama is not None)
        if trt is not None:
            warm_command = TRT_NATIVE["trt-pruned"] if "trt-pruned" in pipelines else TRT_NATIVE["trt"]
            trt("BATCH_DONE", warm_command)
        if llama is not None:
            llama("BATCH_DONE", "BATCH_NATIVE")
        if check_tail:
            verify_tail_boundary(run, trt, llama, directory, size, steps, vram)
        for case_index, (label, lengths) in enumerate(cases):
            for repeat in range(cfg.repeats):
                order = pipelines if (case_index + repeat) % 2 == 0 else tuple(reversed(pipelines))
                for pipeline in order:
                    configure_case(directory, lengths, repeat * size, steps, llama_slots=llama is not None,
                                   prefix=pipeline in TAIL_PIPELINES)
                    print(f"Batch {size}, {label}, {pipeline}, repeat {repeat + 1}", flush=True)
                    row = timed_pipeline(pipeline, trt, llama, directory, lengths, steps, vram)
                    row.update(batch_size=size, lengths=lengths, workload=label,
                               repeat=repeat + 1, generation_steps=steps)
                    try:
                        check_trt_batch(row)
                    except RuntimeError as exc:
                        row["batch_verified"] = False
                        row["batch_verification_error"] = str(exc)
                        print(f"  {exc}", flush=True)
                    else:
                        row["batch_verified"] = True
                    append(row)
                    if pipeline != "llama":
                        print(f"  TRT queued={row['queue_arrivals']}, first prefill={row['first_context_batch']}, "
                              f"peak prefill={row['max_context_batch']}, {pipeline} peak decode={row['max_decode_batch']}",
                              flush=True)


def summarize(rows):
    groups = {}
    for row in rows:
        key = row["batch_size"], row["workload"], row["pipeline"]
        groups.setdefault(key, []).append(row)
    report = []
    for (size, label, pipeline), samples in groups.items():
        result = {"batch_size": size, "workload": label, "pipeline": pipeline,
                  "lengths": samples[0]["lengths"], "samples": len(samples)}
        for metric in ("total_ms", "prefill_ms", "prefill_cuda_ms", "prefill_tokens_s", "decode_ms",
                       "handoff_ms", "handoff_cuda_ms", "batch_ttft_ms", "first_llama_tokens_after_submit_ms",
                       "decode_only_cuda_ms", "decode_only_tokens", "requests_s", "stage_gap_ms",
                       "elapsed_with_queue_and_model_swap_ms", "trt_active_wall_ms", "llama_active_wall_ms"):
            if metric in samples[0]:
                values = [max(row[metric]) if isinstance(row[metric], list) else row[metric] for row in samples]
                result[metric] = median(values)
        for metric in ("max_context_batch", "max_decode_batch", "first_context_batch", "queue_arrivals",
                       "kv_pool", "batch_verified", "trt_layers_per_forward", "trt_prompt_tokens",
                       "last_prompt_tokens_evaluated", "trt_writer_layers", "shared_tail_rows", "shared_tail_full_rows"):
            if metric in samples[0]:
                result[metric] = [row[metric] for row in samples]
        report.append(result)
    return report


def comparisons(summary):
    by_case = {}
    for row in summary:
        if not all(row.get("batch_verified", ())):
            continue
        by_case.setdefault((row["batch_size"], row["workload"]), {})[row["pipeline"]] = row
    results = []
    for (size, workload), pipelines in by_case.items():
        if not all(pipeline in pipelines for pipeline in PIPELINES):
            continue
        trt, llama, hybrid = (pipelines[name] for name in PIPELINES)
        results.append({
            "batch_size": size, "workload": workload,
            "trt_vs_llama_prefill_speedup": llama["prefill_ms"] / trt["prefill_ms"],
            "trt_vs_llama_total_speedup": llama["total_ms"] / trt["total_ms"],
            "hybrid_vs_llama_total_speedup": llama["total_ms"] / hybrid["total_ms"],
            "trt_peak_context_batch": trt["max_context_batch"],
            "hybrid_peak_context_batch": hybrid["max_context_batch"],
        })
    return results


def hybrid_comparisons(rows):
    """Compare each hybrid with both native paths on the same measured repeats."""
    by_case = {}
    staged = {}
    for row in rows:
        if row["batch_verified"]:
            key = row["batch_size"], row["workload"], tuple(row["lengths"]), row["generation_steps"]
            by_case.setdefault(key, {}).setdefault(row["repeat"], {})[row["pipeline"]] = row["total_ms"]
            if "elapsed_with_queue_and_model_swap_ms" in row:
                staged[key, row["repeat"], row["pipeline"]] = row["elapsed_with_queue_and_model_swap_ms"]

    report = []
    for key, repeats in by_case.items():
        size, workload, lengths, steps = key
        for hybrid in ("hybrid", *TAIL_PIPELINES):
            modes = ("trt", "llama", hybrid)
            matched = [times for times in repeats.values() if all(mode in times for mode in modes)]
            pruned_matches = [times for times in repeats.values() if "trt-pruned" in times and hybrid in times]
            llama_matches = [times for times in repeats.values() if "llama" in times and hybrid in times]
            if not (matched or pruned_matches or llama_matches):
                continue
            result = {"batch_size": size, "workload": workload, "lengths": lengths, "generation_steps": steps,
                      "hybrid": hybrid, "repeats": len(matched)}
            if llama_matches:
                result.update(
                    repeats_with_llama=len(llama_matches),
                    vs_llama_speedup=median(times["llama"] / times[hybrid] for times in llama_matches),
                )
            if matched:
                best_native_ratios = [min(times["trt"], times["llama"]) / times[hybrid] for times in matched]
                result.update(
                    total_ms={mode: median(times[mode] for times in matched) for mode in modes},
                    vs_trt_speedup=median(times["trt"] / times[hybrid] for times in matched),
                    vs_fastest_native_speedup=median(best_native_ratios),
                    repeats_faster_than_both=sum(ratio > 1 for ratio in best_native_ratios),
                )
            if pruned_matches:
                result.update(
                    repeats_with_trt_pruned=len(pruned_matches),
                    vs_trt_pruned_speedup=median(times["trt-pruned"] / times[hybrid] for times in pruned_matches),
                )
            all_matched = [times for times in matched if "trt-pruned" in times]
            if all_matched:
                result["vs_fastest_including_trt_pruned_speedup"] = median(
                    min(times[mode] for mode in ("trt", "trt-pruned", "llama")) / times[hybrid]
                    for times in all_matched)
            # Buffered SM75 total_ms measures only active stages. Also expose
            # observed latency through queueing and the switch to llama.cpp.
            elapsed = [(times, staged[key, repeat, hybrid]) for repeat, times in repeats.items()
                       if (key, repeat, hybrid) in staged]
            if elapsed:
                result["total_ms_basis"] = "active_stages"
                for baseline in ("llama", "trt", "trt-pruned"):
                    ratios = [times[baseline] / wall for times, wall in elapsed if baseline in times]
                    if ratios:
                        name = baseline.replace("-", "_")
                        result[f"vs_{name}_including_queue_and_swap_speedup"] = median(ratios)
            report.append(result)
    return report


def tail_comparisons(rows, pair_names=TAIL_PIPELINES):
    def prefill_schedule(row):
        return [frame["request_spans"] for frame in row["prefill_forwards"]]

    pairs = {}
    native = {}
    for row in rows:
        if not row["batch_verified"]:
            continue
        key = row["batch_size"], row["workload"]
        if row["pipeline"] in pair_names:
            pairs.setdefault(key, {}).setdefault(row["repeat"], {})[row["pipeline"]] = row
        elif row["pipeline"] == "llama":
            native[key, row["repeat"]] = row
    result = []
    for (size, workload), repeats in pairs.items():
        completed = [tuple(pair[name] for name in pair_names) for pair in repeats.values()
                     if all(name in pair for name in pair_names)]
        if not completed:
            continue
        tokens_match = [a["output_tokens"] == b["output_tokens"] for a, b in completed]
        schedules_match = [prefill_schedule(a) == prefill_schedule(b) for a, b in completed]
        valid = [(a, b) for (a, b), tokens, schedule in zip(completed, tokens_match, schedules_match, strict=True)
                 if tokens and schedule]
        comparison = {
            "batch_size": size, "workload": workload, "pairs": len(completed),
            "valid_pairs": len(valid), "output_tokens_match": all(tokens_match),
            "prefill_schedule_match": all(schedules_match),
        }
        if valid:
            metrics = {"prefill_speedup": "prefill_ms", "prefill_cuda_speedup": "prefill_cuda_ms",
                       "total_speedup": "total_ms"}
            if pair_names == TAIL_PIPELINES:
                metrics["ttft_speedup"] = "batch_ttft_ms"
            for key, metric in metrics.items():
                comparison[key] = median(a[metric] / b[metric] for a, b in valid)
            key = size, workload
            llama_ratios = [native[key, b["repeat"]]["total_ms"] / b["total_ms"] for _, b in valid
                            if (key, b["repeat"]) in native]
            if llama_ratios and pair_names == TAIL_PIPELINES:
                comparison["kv_only_vs_llama_total_speedup"] = median(llama_ratios)
        result.append(comparison)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-sizes", default="1,2,4,8")
    parser.add_argument("--lengths", help="Comma-separated prompt lengths in tokens (82–4096)")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--prepare-missing", action="store_true")
    parser.add_argument("--trt-model", type=Path)
    parser.add_argument("--builds-root", type=Path, default=DEFAULT_BUILDS_ROOT)
    parser.add_argument("--gguf", type=Path)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--pipelines", help="Comma-separated pipelines, or all: " + ", ".join(ALL_PIPELINES))
    selection.add_argument("--trt-only", action="store_true", help="Check homogeneous 1024-token batches on TRT alone")
    selection.add_argument("--tail-only", action="store_true", help="Run the two prefix pipelines without the baselines")
    parser.add_argument("--no-mixed", action="store_true", help="Skip the mixed-length workload")
    parser.add_argument("--buffer-mib", type=int, default=768, help="SM75 GPU staging budget per group (MiB)")
    parser.add_argument("--kv-pool-fraction", type=float, default=0.25)
    parser.add_argument("--kv-pool-ceiling", type=float, default=0.45,
                        help="SM75 maximum fraction for one resize on KV shortage (0 disables resizing)")
    args = parser.parse_args()
    try:
        sizes = tuple(map(int, args.batch_sizes.split(",")))
        lengths = (tuple(map(int, args.lengths.split(","))) if args.lengths else
                   (1024,) if args.trt_only else FIXED_LENGTHS)
    except ValueError:
        parser.error("Use comma-separated lists of batch sizes and prompt lengths")
    if (not sizes or len(sizes) != len(set(sizes)) or set(sizes) - set(BATCH_SIZES)
            or not 2 <= args.tokens <= 128 or args.repeats < 1):
        parser.error("Choose distinct sizes from 1,2,4,8, 2–128 output tokens, and at least one repeat")
    if args.buffer_mib < 2:
        parser.error("Use at least 2 MiB for the staging buffer")
    if not 0 <= args.kv_pool_ceiling < 1:
        parser.error("KV pool ceiling must be in [0, 1)")
    if not 0 < args.kv_pool_fraction < 1:
        parser.error("KV pool fraction must be between 0 and 1")
    if len(lengths) != len(set(lengths)) or any(not 82 <= n <= 4096 for n in lengths):
        parser.error("Choose distinct prompt lengths between 82 and 4096")
    if args.trt_only:
        pipelines = ("trt",)
    elif args.tail_only:
        pipelines = TAIL_PIPELINES
    else:
        try:
            pipelines = parse_pipelines("all" if args.pipelines is None else args.pipelines)
        except ValueError as exc:
            parser.error(str(exc))
    config = Config(lengths=lengths, repeats=args.repeats, builds_root=args.builds_root,
                    decode_tokens=args.tokens, warm_tokens=1, kv_pool_fraction=args.kv_pool_fraction,
                    output_root=STATE_DIR / "batch-bench", trt_timeout=600, llama_timeout=300)
    run = Run.start(config)
    if run.sm == (7, 5):
        from .batch_buffered import run_size as run_buffered_size
        run_batch_size = run_buffered_size
        batch_options = {"buffer_mib": args.buffer_mib, "kv_pool_ceiling": args.kv_pool_ceiling}
    elif run.sm == (8, 9):
        run_batch_size, batch_options = run_size, {}
    else:
        raise RuntimeError("The batch benchmark supports buffered SM75 or resident SM89")
    model = env = llama_runtime = None
    if any(name != "llama" for name in pipelines):
        model, env = trt_assets(run, args.trt_model, prepare_missing=args.prepare_missing)
    if any(name not in TRT_NATIVE for name in pipelines):
        if model is None:
            gguf, cuda = prepare_llama_only_assets(run, args.gguf, prepare_missing=args.prepare_missing)
        else:
            models, cuda = hybrid_assets(run, env, model, args.gguf, prepare_missing=args.prepare_missing)
            gguf = models.gguf
        uuid, support, _ = probe(run, cuda, ("fp16",))
        if support["fp16"]["status"] != "passed":
            raise RuntimeError("The llama.cpp FP16 CUDA preflight failed")
        llama_runtime = gguf, cuda, uuid
    rows, errors = [], {}
    tail, trt_prune = [], []
    batch_errors = []
    log = run.output / "measurements.jsonl"

    def append(row):
        with log.open("a", encoding="utf-8") as output:
            output.write(json.dumps(row, allow_nan=False) + "\n")
        rows.append(row)

    with Vram() as vram:
        for size in sizes:
            try:
                run_batch_size(run, model, env, size, args.tokens, vram, append, pipelines=pipelines,
                               llama_runtime=llama_runtime, uniform_only=args.no_mixed or args.trt_only,
                               **batch_options)
            except Exception as exc:
                errors[str(size)] = str(exc)
                print(f"Batch {size} failed: {exc}", flush=True)
            summary = summarize(rows)
            tail = tail_comparisons(rows)
            trt_prune = tail_comparisons(rows, tuple(TRT_NATIVE))
            batch_errors = [
                {key: row[key] for key in ("batch_size", "workload", "pipeline", "repeat", "batch_verification_error")}
                for row in rows if "batch_verification_error" in row
            ]
            run.json("summary.json", {"batch_sizes": sizes, "trt_only": args.trt_only,
                                      "tail_only": args.tail_only, "pipelines": pipelines, "lengths": lengths,
                                      "include_mixed": not (args.trt_only or args.no_mixed),
                                      "sm": run.sm,
                                      "hybrid_residency": "sequential_gpu_buffer" if run.sm == (7, 5) else "resident_direct",
                                      **batch_options,
                                      "kv_pool_fraction": args.kv_pool_fraction,
                                      "rows": summary,
                                      "comparison": comparisons(summary), "tail_comparison": tail,
                                      "trt_prune_comparison": trt_prune,
                                      "hybrid_vs_native": hybrid_comparisons(rows),
                                      "batch_errors": batch_errors, "errors": errors})
    print(f"Summary: {run.output / 'summary.json'}", flush=True)
    mismatches = [(row["batch_size"], row["workload"]) for row in (*tail, *trt_prune)
                  if not (row["output_tokens_match"] and row["prefill_schedule_match"])]
    if mismatches:
        print(f"Pruning A/B greedy outputs or prefill schedules differ for: {mismatches}", flush=True)
    return 2 if errors or batch_errors or mismatches else 0


if __name__ == "__main__":
    raise SystemExit(main())
