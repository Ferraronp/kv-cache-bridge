"""Run batched prefill and decode in separate processes over one GPU arena."""
from contextlib import ExitStack, contextmanager
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import os

from . import batch_bench as bench
from .config import prefill_controls
from .experiment_transfer import destination_hash
from .ipc_util import read_json
from .kv_device import Device
from .kv_layout import ALIGNMENT, export_layout
from .resident_layout import buffered_fp16_slots, open_receive_plans, plan_page_writes


@dataclass(frozen=True)
class Workload:
    label: str
    lengths: tuple[int, ...]
    pipeline: str
    repeat: int
    verify_io: bool = False

    @property
    def stored_lengths(self):
        prefix = self.pipeline in bench.TAIL_PIPELINES
        return tuple(n - int(prefix) for n in self.lengths)


def arena_groups(jobs, limit):
    """Fit complete hybrid batches in the arena and keep the requested order."""
    group, used = [], 0
    for job in jobs:
        offsets = []
        if job.pipeline in bench.HYBRID_COMMANDS:
            sizes = [export_layout(n)[1] for n in job.stored_lengths]
            size = sum(sizes)
            if size > limit:
                raise ValueError(f"One {job.pipeline} batch needs {size / 2**20:.1f} MiB of staging. "
                                 "Increase --buffer-mib or reduce batch size or prompt length.")
            if used + size > limit:
                yield group, used
                group, used = [], 0
            for length_bytes in sizes:
                offsets.append(used)
                used += length_bytes
        group.append((job, offsets))
    if group:
        yield group, used


def restore_batch(dev, base, capacity, offsets, lengths, directory, expected_hashes):
    start = perf_counter()
    sources = buffered_fp16_slots(base, lengths, offsets, capacity)
    paths = [(directory / f"slot-{slot}" / "receive.bin", n) for slot, n in enumerate(lengths)]
    with open_receive_plans(dev, paths, bench.FP16) as targets:
        copies = []
        for n, source, target in zip(lengths, sources, targets, strict=True):
            pages = {key: [(first, rows, addr, 2)]
                     for key, [(first, rows, addr, _, _)] in source.items()}
            copies.extend(plan_page_writes(target, pages, n))
        timing = {}
        with dev.phase("kv_batch_buffer_to_llama", timing) as copy:
            for dst, src, _, byte_count, _ in copies:
                copy(dst, src, byte_count)
        if expected_hashes:
            for slot, target in enumerate(targets):
                if destination_hash(dev, target) != expected_hashes[slot]:
                    raise RuntimeError(f"Buffered FP16 import changed KV bytes for slot {slot}")
    return {**timing, "import_wall_ms": (perf_counter() - start) * 1000,
            "payload_bytes": sum(nbytes for _, _, _, nbytes, _ in copies), "d2d_copies": len(copies)}


def configure(directory, job, offsets, steps, *, llama_slots):
    bench.configure_case(directory, job.lengths, job.repeat * len(job.lengths), steps,
                         llama_slots=llama_slots, prefix=job.pipeline in bench.TAIL_PIPELINES,
                         verify_io=job.verify_io, buffer_offsets=offsets)


def decorate(job, row, steps, residency):
    out = {**row, "batch_size": len(job.lengths), "lengths": job.lengths, "workload": job.label,
           "pipeline": job.pipeline, "repeat": job.repeat + 1, "generation_steps": steps, "residency": residency}
    try:
        bench.check_trt_batch(out)
    except RuntimeError as exc:
        out.update(batch_verified=False, batch_verification_error=str(exc))
        print(f"  {exc}", flush=True)
    else:
        out["batch_verified"] = True
    return out


def required_pages(jobs, steps, pool):
    """Peak per-pool reservation across sequential jobs, including batch warmup."""
    block = pool["page_tokens"]
    if block != 512:
        raise RuntimeError(f"Unexpected V2 KV page size: {block}")
    peak_global = peak_swa = len(jobs[0][0].lengths)
    for job, _ in jobs:
        native = job.pipeline in bench.TRT_NATIVE
        total = sliding = 0
        for length in job.stored_lengths:
            # Prefix jobs leave decode to llama.cpp. Native generation may
            # cross a page boundary before stale SWA history gets reclaimed.
            tokens = length + (steps if native else 0)
            if tokens > pool["max_context"]:
                raise RuntimeError(f"TRT effective context {pool['max_context']} cannot fit {tokens} tokens")
            pages = (tokens + pool["extra_tokens"] + block - 1) // block
            total += pages
            sliding += min(pages, 3 if native else 2)
        peak_global = max(peak_global, total)
        peak_swa = max(peak_swa, sliding)
    return {"global_pages": peak_global, "swa_pages": peak_swa}


@contextmanager
def sized_worker(run, model, env, config, label, jobs, steps, ceiling, info):
    """Retry once before any measured request. Never split a comparison batch."""
    cfg = run.config
    check = config["chunked_prefill"] and config["context"] > 512
    fraction = config["kv_pool_fraction"]
    for attempt in range(2):
        tag = f"{label}-trt" + ("-resized" if attempt else "")
        controls = dict(config, check_batch_pool=check, kv_pool_fraction=fraction)
        command = [cfg.trt_python, "-u", "-m", "colab_t4.trt_batch", run.output / tag, model,
                   run.json(f"{tag}.json", controls)]
        with bench.llama_worker(command, run.output / f"{tag}.log", cfg.trt_timeout,
                                env=env, request_timeout=300) as trt:
            ready = trt("READY")
            if check:
                pool = json.loads(ready[0])
                needed = required_pages(jobs, steps, pool)
                detail = {"fraction": fraction, "available": pool, "required": needed}
                info.setdefault("kv_pool_attempts", []).append(detail)
                run.json(f"{label}-capacity.json", info["kv_pool_attempts"])
                print(f"{label}: KV page preflight {detail}", flush=True)
                if any(pool[key] < count for key, count in needed.items()):
                    if attempt or fraction >= ceiling:
                        raise RuntimeError(f"Insufficient TRT KV pages before submission: {detail}. "
                                           "Increase --kv-pool-ceiling or reduce batch size.")
                    ratio = max(count / max(1, pool[key]) for key, count in needed.items())
                    # Allow for integral window partitioning and allocation jitter.
                    fraction = min(ceiling, fraction * ratio * 1.10)
                    continue
            info["effective_kv_pool_fraction"] = fraction
            yield trt
            return


def run_group(run, model, env, size, steps, vram, append, llama_runtime, mode, group, capacity, index, diagnostics,
              kv_pool_ceiling=0.45):
    cfg = run.config
    label = f"batch-{size}-group-{index}"
    group_start = perf_counter()
    if capacity:
        capacity = ((capacity + ALIGNMENT - 1) // ALIGNMENT) * ALIGNMENT
    info = {"arena_bytes": capacity, "trt_load_ms": 0, "llama_load_ms": 0}
    with TemporaryDirectory(prefix=label) as work, ExitStack() as arena:
        directory = Path(work)
        dev = None
        base = None
        buffer_handle = directory / "batch-buffer.handle"
        if capacity:
            _, cuda, uuid = llama_runtime
            dev = Device(cuda.bridge)
            if dev.uuid != uuid:
                raise RuntimeError("Buffered batch selected the wrong CUDA device")
            base = arena.enter_context(dev.allocate(capacity, buffer_handle))
        trt_jobs = [(job, offsets) for job, offsets in group if job.pipeline != "llama"]
        pending = {}
        if trt_jobs:
            context = max(cfg.context, 512)
            controls = prefill_controls(mode, context)
            controls.update(prefill_chunk_tokens=controls["prefill_chunk_tokens"] * size)
            lengths = {n for job, _ in trt_jobs for n in job.stored_lengths}
            config = {"resident": True, "experiment": True, "source_format": "fp16",
                      "native_batch_only": not capacity, "batch_size": size, "context": context,
                      "cases": [{"length": n} for n in sorted(lengths)], "control": str(directory),
                      "warm_seed": cfg.warm_seed, "warm_ids": bench.WARM_IDS, "warm_steps": 0,
                      "kv_pool_fraction": cfg.kv_pool_fraction, **controls}
            trt_env = env
            if capacity:
                config.update(buffer_handle=str(buffer_handle), buffer_capacity=capacity, uuid=uuid,
                              bridge=str(cuda.bridge))
                trt_env = dict(env, LD_LIBRARY_PATH=os.pathsep.join([env["LD_LIBRARY_PATH"], *cuda.library_dirs]))
            start_load = perf_counter()
            print(f"{label}: loading TRT with {capacity / 2**20:.0f} MiB of KV staging", flush=True)
            with sized_worker(run, model, trt_env, config, label, trt_jobs, steps, kv_pool_ceiling, info) as trt:
                info["trt_load_ms"] = (perf_counter() - start_load) * 1000
                bench.configure_case(directory, (82,) * size, 0, 2, llama_slots=False)
                warm = "BATCH_NATIVE_PRUNED" if all(job.pipeline == "trt-pruned" for job, _ in trt_jobs) else "BATCH_NATIVE"
                trt("BATCH_DONE", warm)
                for job, offsets in trt_jobs:
                    print(f"Batch {size}, {job.label}, {job.pipeline}, repeat {job.repeat + 1}: TRT", flush=True)
                    configure(directory, job, offsets, steps, llama_slots=False)
                    if job.pipeline in bench.TRT_NATIVE:
                        row = bench.timed_pipeline(job.pipeline, trt, None, directory, job.lengths, steps, vram)
                        append(decorate(job, row, steps, "standalone"))
                    else:
                        start = perf_counter()
                        trt("BATCH_DONE", bench.HYBRID_COMMANDS[job.pipeline])
                        stop = perf_counter()
                        pending[job] = (read_json(directory / "trt_batch.json"), start, stop)
                stop_trt = perf_counter()
            info["trt_unload_ms"] = (perf_counter() - stop_trt) * 1000

        llama_jobs = [(job, offsets) for job, offsets in group if job.pipeline not in bench.TRT_NATIVE]
        if llama_jobs:
            gguf, cuda, uuid = llama_runtime
            command = [cuda.runner, gguf, directory, "-", uuid, cfg.context, *bench.FP16,
                       steps, 1, cfg.warm_seed, 0, cuda.cubin, size]
            start_load = perf_counter()
            print(f"{label}: loading llama.cpp", flush=True)
            with bench.llama_worker(command, run.output / f"{label}-llama.log", cfg.llama_timeout,
                                    env=cuda.env, request_timeout=300) as llama:
                llama("READY")
                info["llama_load_ms"] = (perf_counter() - start_load) * 1000
                # The C++ runner uses the configured output length for the warmup too.
                bench.configure_case(directory, (82,) * size, 0, steps)
                llama("BATCH_DONE", "BATCH_NATIVE")
                for job, offsets in llama_jobs:
                    print(f"Batch {size}, {job.label}, {job.pipeline}, repeat {job.repeat + 1}: llama.cpp", flush=True)
                    configure(directory, job, offsets, steps, llama_slots=True)
                    if job.pipeline == "llama":
                        row = bench.timed_pipeline(job.pipeline, None, llama, directory, job.lengths, steps, vram)
                        append(decorate(job, row, steps, "standalone"))
                        continue
                    source, trt_start, trt_done = pending[job]
                    llama("CLEAR", "CLEAR")
                    start = perf_counter()
                    plan_ms, = llama("BATCH_PLANNED", "BATCH_PLAN")
                    hashes = ({slot: digest for frame in source["transfers"] for slot, digest in
                               zip(frame["slots"], frame["kv_sha256"], strict=True)} if job.verify_io else {})
                    restored = restore_batch(dev, base, capacity, offsets, job.stored_lengths, directory, hashes)
                    if restored["payload_bytes"] != sum(frame["payload_bytes"] for frame in source["transfers"]):
                        raise RuntimeError("The buffer readback did not consume all staged KV bytes")
                    trt_ms = (trt_done - trt_start) * 1000

                    def measured_ms():
                        return trt_ms + (perf_counter() - start) * 1000

                    row = bench.finish_hybrid(job.pipeline, source, llama, directory, job.lengths, plan_ms,
                                             measured_ms, verify_io=job.verify_io)
                    stop = perf_counter()
                    active_ms = trt_ms + (stop - start) * 1000
                    row["handoff_ms"] += restored["import_wall_ms"]
                    row["handoff_cuda_ms"] += restored["cuda_event_ms"]
                    row.update(buffer_import=restored, total_ms=active_ms, trt_active_wall_ms=trt_ms,
                               llama_active_wall_ms=(stop - start) * 1000,
                               stage_gap_ms=(start - trt_done) * 1000,
                               elapsed_with_queue_and_model_swap_ms=(stop - trt_start) * 1000,
                               requests_s=len(job.lengths) * 1000 / active_ms,
                               prefill_tokens_s=row["trt_prompt_tokens"] * 1000 / row["prefill_ms"],
                               **vram.peak(trt_start, stop))
                    bench.check_output(row, job.lengths, steps)
                    if job.verify_io:
                        bench.check_trt_batch({**row, "batch_size": size, "workload": job.label})
                        diagnostics[job.pipeline] = bench.tail_diagnostic(row, directory, size)
                    else:
                        append(decorate(job, row, steps, "sequential_gpu_buffer"))
    info["wall_ms"] = (perf_counter() - group_start) * 1000
    run.json(f"{label}-timing.json", info)


def run_size(run, model, env, size, steps, vram, append, *, pipelines, llama_runtime=None, uniform_only=False,
             buffer_mib=768, mode="chunked", kv_pool_ceiling=0.45):
    cfg = run.config
    cases = [(str(n), (n,) * size) for n in cfg.lengths] if uniform_only else list(bench.workloads(size, cfg.lengths))
    jobs = []
    verify = all(name in pipelines for name in bench.TAIL_PIPELINES)
    if verify:
        n = min(bench.DIAGNOSTIC_LENGTH, max(cfg.lengths))
        jobs.extend(Workload("tail-check", (n,) * size, name, 0, True) for name in bench.TAIL_PIPELINES)
    for case_index, (label, lengths) in enumerate(cases):
        for repeat in range(cfg.repeats):
            order = pipelines if (case_index + repeat) % 2 == 0 else tuple(reversed(pipelines))
            jobs.extend(Workload(label, lengths, pipeline, repeat) for pipeline in order)
    diagnostics = {}
    for index, (group, capacity) in enumerate(arena_groups(jobs, buffer_mib << 20), 1):
        run_group(run, model, env, size, steps, vram, append, llama_runtime, mode, group, capacity, index, diagnostics,
                  kv_pool_ceiling=kv_pool_ceiling)
    if verify:
        bench.check_tail_diagnostics(run, size, (n,) * size, diagnostics)
