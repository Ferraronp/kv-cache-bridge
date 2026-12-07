"""Measure batched TRT/llama.cpp and direct resident FP16 KV handoff on L4."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
from statistics import median
import struct
from tempfile import TemporaryDirectory
from time import perf_counter

from .batch_layout import BATCH_SIZES, FIXED_LENGTHS, MIXED_LENGTHS, batch_prompts
from .bench_layout import make_control
from .config import STATE_DIR, T512_CHUNK_TOKENS, Config, Run
from .experiment_assets import probe
from .experiments import Vram, WARM_IDS
from .ipc_util import read_json
from .kv_layout import export_layout, save_json
from .prefill_smoke import hybrid_assets, trt_assets
from .resident_layout import TARGET_FORMATS
from .run_bench import llama_worker

FP16 = TARGET_FORMATS["fp16"]
PIPELINES = ("trt", "llama", "hybrid")


def workloads(size):
    for length in FIXED_LENGTHS:
        yield str(length), (length,) * size
    if size > 1:
        yield "mixed", tuple(MIXED_LENGTHS[i % len(MIXED_LENGTHS)] for i in range(size))


def configure_case(directory, lengths, variant, steps, *, llama_slots=True):
    save_json(directory / "batch_case.json", {"lengths": lengths, "variant": variant, "steps": steps})
    if llama_slots:
        prompts = batch_prompts(lengths, variant)
        (directory / "batch.size").write_text(f"{len(prompts)}\n")
        for slot in range(len(prompts)):
            (directory / f"slot-{slot}").mkdir(exist_ok=True)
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
            or (row["pipeline"] == "trt" and row["workload"] != "mixed" and row["max_decode_batch"] != size)):
        raise RuntimeError(
            f"TRT batch {size} was split ({row['workload']}, {row['pipeline']}): "
            f"queue={row['queue_arrivals']}, first prefill={row['first_context_batch']}, "
            f"peak decode={row['max_decode_batch']}, KV pool={row['kv_pool']}"
        )


def timed_pipeline(pipeline, trt, llama, directory, lengths, steps, vram):
    if pipeline != "trt":
        llama("CLEAR", "CLEAR")
    start = perf_counter()
    if pipeline == "trt":
        trt("BATCH_DONE", "BATCH_NATIVE")
        row = read_json(directory / "trt_batch.json")
    elif pipeline == "llama":
        llama("BATCH_DONE", "BATCH_NATIVE")
        row = read_json(directory / "llama_batch.json")
    else:
        plan_ms, = llama("BATCH_PLANNED", "BATCH_PLAN")
        trt("BATCH_DONE", "BATCH_PREFILL")
        source = read_json(directory / "trt_batch.json")
        check_output(source, lengths, 1)
        seeds = [output[0] for output in source["output_tokens"]]
        for slot, seed in enumerate(seeds):
            with (directory / f"slot-{slot}" / "request.bin").open("r+b") as control:
                control.seek(8)  # KVC3 magic followed by prompt length.
                control.write(struct.pack("<I", seed))
        decode_submit_ms = (perf_counter() - start) * 1000
        llama("BATCH_DONE", "BATCH_DECODE")
        target = read_json(directory / "llama_batch.json")
        transferred = sum(frame["payload_bytes"] for frame in source["transfers"])
        expected = sum(export_layout(n)[1] for n in lengths)
        if (target["prompt_tokens_reused"] != sum(lengths) or target["prompt_tokens_recomputed"] != 0
                or transferred != expected or target["transfer_payload_bytes"] != expected
                or [output[0] for output in target["output_tokens"]] != seeds):
            raise RuntimeError("Hybrid batch did not restore all the expected KV slots or seeds")
        row = {**target, "prefill_ms": source["prefill_ms"], "prefill_cuda_ms": source["prefill_cuda_ms"],
               "max_context_batch": source["max_context_batch"], "prefill_forwards": source["prefill_forwards"],
               **{key: source[key] for key in ("first_context_batch", "queue_arrivals", "kv_pool") if key in source},
               "trt_first_tokens_ms": source["first_tokens_ms"], "context_ready_ms": source["context_ready_ms"],
               "first_llama_tokens_after_submit_ms": [decode_submit_ms + value for value in target["first_tokens_ms"]],
               "plan_ms": float(plan_ms), "ipc_map_ms": source["ipc_map_ms"], "transfers": source["transfers"],
               "handoff_ms": float(plan_ms) + source["ipc_map_ms"] + sum(x["handoff_ms"] for x in source["transfers"]),
               "handoff_cuda_ms": sum(x["cuda_event_ms"] for x in source["transfers"])}
    finish = perf_counter()
    check_output(row, lengths, steps)
    elapsed = (finish - start) * 1000
    return {**row, **vram.peak(start, finish), "pipeline": pipeline, "total_ms": elapsed,
            "prefill_tokens_s": sum(lengths) * 1000 / row["prefill_ms"],
            "requests_s": len(lengths) * 1000 / elapsed}


def run_size(run, model, env, size, steps, vram, append, *, hybrid=None):
    cfg = run.config
    native_only = hybrid is None
    with TemporaryDirectory(prefix=f"kv-batch-{size}-") as work:
        directory = Path(work)
        config = {
            "resident": True, "experiment": True, "source_format": "fp16",
            "native_batch_only": native_only,
            "batch_size": size, "context": cfg.context, "control": directory.as_posix(),
            "prefill_chunk_tokens": T512_CHUNK_TOKENS * size,
            "cases": [{"length": n} for n in (cfg.lengths if native_only else (*FIXED_LENGTHS, *MIXED_LENGTHS))],
            "warm_seed": cfg.warm_seed, "warm_ids": WARM_IDS, "warm_steps": 0, "kv_pool_fraction": cfg.kv_pool_fraction,
        }
        if native_only:
            trt_env = env
            print(f"Batch {size}: loading TRT", flush=True)
        else:
            models, cuda, uuid = hybrid
            config.update(bridge=str(cuda.bridge), uuid=uuid, cubin=str(cuda.cubin))
            trt_env = dict(env, LD_LIBRARY_PATH=os.pathsep.join([*cuda.library_dirs, env["LD_LIBRARY_PATH"]]))
            print(f"Batch {size}: loading TRT and llama.cpp", flush=True)
        trt_config = run.json(f"batch-{size}-trt.json", config)
        trt_cmd = [cfg.trt_python, "-u", "-m", "colab_t4.trt_batch",
                   run.output / f"batch-{size}-trt", model, trt_config]
        with llama_worker(trt_cmd, run.output / f"batch-{size}-trt.log", cfg.trt_timeout,
                          env=trt_env, request_timeout=300) as trt:
            trt("READY")
            target = nullcontext()
            if not native_only:
                llama_cmd = [cuda.runner, models.gguf, directory, "-", uuid, cfg.context, *FP16,
                             steps, 1, cfg.warm_seed, 0, cuda.cubin, size]
                target = llama_worker(llama_cmd, run.output / f"batch-{size}-llama.log", cfg.llama_timeout,
                                      env=cuda.env, on_error=trt.stop, request_timeout=300)
            with target as llama:
                configure_case(directory, (82,) * size, 0, 2, llama_slots=not native_only)
                trt("BATCH_DONE", "BATCH_NATIVE")
                if llama is not None:
                    llama("READY")
                    llama("BATCH_DONE", "BATCH_NATIVE")
                cases = [(str(n), (n,) * size) for n in cfg.lengths] if native_only else workloads(size)
                pipelines = ("trt",) if native_only else PIPELINES
                for label, lengths in cases:
                    for repeat in range(cfg.repeats):
                        configure_case(directory, lengths, repeat * size, steps, llama_slots=not native_only)
                        order = pipelines if repeat % 2 == 0 else tuple(reversed(pipelines))
                        for pipeline in order:
                            print(f"Batch {size}, {label}, {pipeline}, repeat {repeat + 1}", flush=True)
                            row = timed_pipeline(pipeline, trt, llama, directory, lengths, steps, vram)
                            row.update(batch_size=size, lengths=lengths, workload=label,
                                       repeat=repeat + 1, generation_steps=steps)
                            row["batch_verified"] = False
                            try:
                                check_trt_batch(row)
                                row["batch_verified"] = True
                            finally:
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
        for metric in ("total_ms", "prefill_ms", "prefill_tokens_s", "decode_ms", "handoff_ms", "handoff_cuda_ms",
                       "first_llama_tokens_after_submit_ms", "decode_only_cuda_ms", "decode_only_tokens", "requests_s"):
            if metric in samples[0]:
                values = [max(row[metric]) if isinstance(row[metric], list) else row[metric] for row in samples]
                result[metric] = median(values)
        for metric in ("max_context_batch", "max_decode_batch", "first_context_batch", "queue_arrivals",
                       "kv_pool", "batch_verified"):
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-sizes", default="1,2,4,8")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--prepare-missing", action="store_true")
    parser.add_argument("--trt-model", type=Path)
    parser.add_argument("--gguf", type=Path)
    parser.add_argument("--trt-only", action="store_true", help="Check homogeneous 1024-token batches on TRT alone")
    parser.add_argument("--kv-pool-fraction", type=float, default=0.25)
    args = parser.parse_args()
    try:
        sizes = tuple(map(int, args.batch_sizes.split(",")))
    except ValueError:
        parser.error("Use a comma-separated list of batch sizes")
    if (not sizes or len(sizes) != len(set(sizes)) or set(sizes) - set(BATCH_SIZES)
            or not 2 <= args.tokens <= 128 or args.repeats < 1):
        parser.error("Choose distinct sizes from 1,2,4,8, 2–128 output tokens, and at least one repeat")
    if not 0 < args.kv_pool_fraction < 1:
        parser.error("KV pool fraction must be between 0 and 1")
    config = Config(lengths=(1024,) if args.trt_only else FIXED_LENGTHS, repeats=args.repeats,
                    decode_tokens=args.tokens, warm_tokens=1, kv_pool_fraction=args.kv_pool_fraction,
                    output_root=STATE_DIR / "batch-bench", trt_timeout=600, llama_timeout=300)
    run = Run.start(config)
    if run.sm != (8, 9):
        raise RuntimeError("The resident batch benchmark requires SM89")
    model, env = trt_assets(run, args.trt_model, prepare_missing=args.prepare_missing)
    hybrid = None
    if not args.trt_only:
        models, cuda = hybrid_assets(run, env, model, args.gguf, prepare_missing=args.prepare_missing)
        uuid, support, _ = probe(run, cuda, ("fp16",))
        if support["fp16"]["status"] != "passed":
            raise RuntimeError("The llama.cpp FP16 CUDA preflight failed")
        hybrid = models, cuda, uuid
    rows, errors = [], {}
    log = run.output / "measurements.jsonl"

    def append(row):
        with log.open("a", encoding="utf-8") as output:
            output.write(json.dumps(row, allow_nan=False) + "\n")
        rows.append(row)

    with Vram() as vram:
        for size in sizes:
            try:
                run_size(run, model, env, size, args.tokens, vram, append, hybrid=hybrid)
            except Exception as exc:
                errors[str(size)] = str(exc)
                print(f"Batch {size} failed: {exc}", flush=True)
            summary = summarize(rows)
            run.json("summary.json", {"batch_sizes": sizes, "trt_only": args.trt_only,
                                      "kv_pool_fraction": args.kv_pool_fraction, "rows": summary,
                                      "comparison": comparisons(summary), "errors": errors})
    print(f"Summary: {run.output / 'summary.json'}", flush=True)
    return 2 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
