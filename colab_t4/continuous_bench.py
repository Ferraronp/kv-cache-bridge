"""Saturate L4 pipelines with rolling admissions for a fixed time window."""
import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass, field
from itertools import product
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from .batch_bench import prepare_llama_only_assets
from .bench_layout import token_file
from .config import Config, Run, STATE_DIR
from .experiment_assets import probe
from .experiments import Vram, WARM_IDS, stats
from .prefill_smoke import hybrid_assets, trt_assets
from .run_bench import llama_worker
from .stream_layout import FP16, cache_guard, stream_prompt, write_prompt

PIPELINES = ("trt-pruned", "llama", "hybrid-kv-only")
ISOLATED = "hybrid-kv-isolated"
HYBRIDS = ("hybrid-kv-only", ISOLATED)
CHUNK = 512


@dataclass
class Request:
    id: int
    slot: int
    length: int
    output: int
    state: str
    admitted: float = 0.0
    times: list[float] = field(default_factory=list)
    tokens: list[int] = field(default_factory=list)
    finished: float | None = None
    placement: dict | None = None
    activated: float | None = None


def costs(job, trt, hybrid):
    if trt is None or job.state == "llama":
        return 0, 0
    tokens = job.length - 1 if hybrid else job.length + job.output
    tokens += trt["extra_tokens"]
    pages = (tokens + trt["page_tokens"] - 1) // trt["page_tokens"]
    # One history page and one new context page. Generation can allocate
    # another page at a boundary before the first post-prefill history update.
    return pages, min(pages, 2 if hybrid else 3)


def fits(job, active, trt, llama_tokens, token_limit, hybrid):
    next_tokens = job.length + job.output
    reserved = sum(r.length + r.output for r in active) + next_tokens
    if (llama_tokens and reserved > llama_tokens) or (token_limit and reserved > token_limit):
        return False
    if trt is not None:
        uses = [costs(r, trt, hybrid) for r in (*active, job)]
        if (sum(g for g, _ in uses) > trt["global_pages"]
                or sum(s for _, s in uses) > trt["swa_pages"]
                or (job.length - 1 if hybrid else next_tokens) > trt["max_context"]):
            return False
    return True


def workload(index, lengths, outputs):
    # A deterministic Cartesian cycle. Offset the output lengths across
    # prompts so the first set of live requests does not all finish together.
    return lengths[index % len(lengths)], outputs[(index // len(lengths) + index % len(lengths)) % len(outputs)]


class AdmissionQueue:
    def __init__(self, lengths, outputs, slots):
        self.lengths, self.outputs, self.slots = lengths, outputs, slots
        self.pending = list(range(slots))
        self.next_id = slots
        self.bypassed = 0

    def take(self, slot, state, available):
        # Bounded first-fit keeps short requests flowing when the next long
        # one does not fit. Force the queue head after at most one window.
        limit = 1 if self.bypassed >= self.slots else len(self.pending)
        for i, req_id in enumerate(self.pending[:limit]):
            length, output = workload(req_id, self.lengths, self.outputs)
            job = Request(req_id, slot, length, output, state)
            if available(job):
                self.pending.pop(i)
                self.pending.append(self.next_id)
                self.next_id += 1
                self.bypassed = self.bypassed + 1 if i else 0
                return job
        return None


class Window:
    def __init__(self, pipeline, trt, llama, directory, slots, trt_capacity, llama_tokens, token_limit, rows,
                 max_pending_prefills=0):
        self.pipeline, self.trt, self.llama = pipeline, trt, llama
        self.directory, self.slots, self.trt_capacity = directory, slots, trt_capacity
        self.llama_tokens, self.token_limit = llama_tokens, token_limit
        self.hybrid = pipeline in HYBRIDS
        self.isolated = pipeline == ISOLATED
        self.max_pending_prefills = max_pending_prefills if self.hybrid else 0
        self.active, self.jobs = {}, []
        self.rows = rows

    def guard(self):
        return cache_guard(self.directory, self.isolated)

    def admit(self, job):
        job.admitted = perf_counter()
        if job.admitted >= self.deadline:
            return False
        self.active[job.slot] = job
        self.jobs.append(job)
        if self.llama is not None:
            ids = stream_prompt(job.length, job.id)
            write_prompt(self.directory, job.slot, ids[:-1] if self.hybrid else ids,
                         streams=self.slots if self.hybrid else 1)
            suffix = ids[-1] if self.hybrid else -1
            with self.guard():
                self.llama("CONT_ADDED", f"CONT_ADD {job.slot} {job.output} {suffix}")
        if self.trt is not None:
            self.trt.send(f"CONT_SUBMIT {job.id} {job.slot} {job.length} {job.output}")
        return True

    def finish(self, job, at):
        if len(job.times) != job.output:
            raise RuntimeError(f"Request {job.id} streamed {len(job.times)}/{job.output} tokens")
        job.finished = at
        del self.active[job.slot]
        self.write_row(job)

    def write_row(self, job):
        row = {"pipeline": self.pipeline, "id": job.id, "prompt_tokens": job.length,
               "requested_output_tokens": job.output, "submitted_s": job.admitted - self.start,
               "output_tokens_in_window": sum(t <= self.deadline for t in job.times),
               "output_tokens_observed": len(job.times),
               "output_token_ids": job.tokens,
               "ttft_ms": (job.times[0] - job.admitted) * 1000 if job.times else None,
               "end_to_end_ms": (job.finished - job.admitted) * 1000 if job.finished is not None else None,
               "completed_in_window": job.finished is not None and job.finished <= self.deadline,
               "finished_s": job.finished - self.start if job.finished is not None else None}
        if job.placement is not None:
            row.update({key: job.placement[key] for key in ("kv_bytes", "handoff_ms", "handoff_cuda_ms", "lock_wait_ms")},
                       plan_ms=job.placement["plan_ms"],
                       activation_delay_ms=(job.activated - job.placement["t"]) * 1000 if job.activated else None,
                       prefix_ready_ms=(job.placement["t"] - job.admitted) * 1000)
        if self.rows is not None:
            self.rows.write(json.dumps(row, allow_nan=False) + "\n")
            self.rows.flush()

    def trt_event(self, event):
        kind = event["event"]
        at = event["t"]
        if kind == "step":
            if at <= self.deadline:
                self.count_step("trt", event["contexts"], event["decode"])
            return
        if kind == "error":
            raise RuntimeError(f"TRT continuous request {event['id']}: {event['message']}")
        job = self.active[event["slot"]]
        if job.id != event["id"] or job.state != "trt":
            raise RuntimeError("TRT event referred to a reused continuous slot")
        if kind == "tokens":
            job.tokens.extend(event["tokens"])
            job.times.extend([at] * len(event["tokens"]))
        elif kind == "done":
            self.finish(job, at)
        elif kind == "placed" and self.hybrid:
            if event["prefix_tokens"] != job.length - 1:
                raise RuntimeError("TRT exported the wrong continuous prefix length")
            job.placement = event
            if perf_counter() < self.stop:
                with self.guard():
                    self.llama("CONT_ACTIVE", f"CONT_ACTIVATE {job.slot}")
                job.activated = perf_counter()
                job.state = "llama"
        else:
            raise RuntimeError(f"Unexpected continuous TRT event {kind}")

    def poll_trt(self, wait):
        for _ in range(256):
            event = self.trt.poll("CONT_EVENT", wait)
            if event is None:
                return
            self.last_progress = perf_counter()
            self.trt_event(json.loads(event[0]))
            wait = 0

    def count_step(self, engine, contexts, decode):
        data = self.steps[engine]
        data["forwards"] += 1
        data["mixed_prefill_decode_forwards"] += int(bool(contexts and decode))
        data["peak_context_sequences"] = max(data["peak_context_sequences"], contexts)
        data["peak_decode_sequences"] = max(data["peak_decode_sequences"], decode)

    def step_llama(self):
        with self.guard():
            payload, = self.llama("CONT_STEP", "CONT_STEP")
        at = perf_counter()
        self.last_progress = at
        event = json.loads(payload)
        if at <= self.deadline:
            self.count_step("llama", event["contexts"], event["decode"])
            # Snapshot before processing completions. "pending" includes
            # producer replies that arrived during this synchronous llama step.
            pending = sum(job.state == "trt" for job in self.active.values())
            self.llama_steps_while_trt_pending += int(pending > 0)
            self.slot_totals.update(free=self.slots - len(self.active), pending_kv=pending,
                                    context=len(self.active) - pending - event["decode"],
                                    decoding=event["decode"])
        for slot, _, token, done in event["work"]:
            job = self.active[slot]
            if job.state != "llama":
                raise RuntimeError("llama.cpp processed an inactive KV slot")
            if token >= 0:
                job.tokens.append(token)
                job.times.append(at)
            if done:
                self.finish(job, at)

    def run(self, lengths, outputs, seconds, drain, *, warm=False):
        self.start = perf_counter()
        self.last_progress = self.start
        self.deadline = float("inf") if warm else self.start + seconds
        self.stop = self.start + seconds + drain
        self.steps = {name: dict(forwards=0, mixed_prefill_decode_forwards=0, peak_context_sequences=0,
                                 peak_decode_sequences=0) for name in ("trt", "llama")}
        self.llama_steps_while_trt_pending = 0
        self.slot_totals = Counter()
        peak_live = peak_tokens = refills = peak_pending = 0
        next_progress = self.start + 10
        queue = AdmissionQueue(lengths, outputs, 1 if warm else self.slots)
        while perf_counter() < self.stop and (self.active or perf_counter() < self.deadline):
            if self.trt is not None:
                self.poll_trt(0)
            for slot in range(self.slots):
                if perf_counter() >= self.deadline or (warm and self.jobs):
                    break
                if slot in self.active:
                    continue
                pending = sum(r.state == "trt" for r in self.active.values())
                if self.max_pending_prefills and pending >= self.max_pending_prefills:
                    break
                job = queue.take(slot, "trt" if self.trt is not None else "llama", lambda candidate: fits(
                    candidate, list(self.active.values()), self.trt_capacity, self.llama_tokens,
                    self.token_limit, self.hybrid))
                if job is None:
                    if not self.active:
                        raise RuntimeError("The configured KV budget or effective TRT context cannot fit the workload")
                    break
                decoding = any(r.times for r in self.active.values())
                if not self.admit(job):
                    break
                if self.hybrid:
                    peak_pending = max(peak_pending, pending + 1)
                refills += int(decoding)
                peak_live = max(peak_live, len(self.active))
                peak_tokens = max(peak_tokens, sum(r.length + r.output for r in self.active.values()))
            if warm and self.jobs and not self.active:
                break
            if self.llama is not None and any(r.state == "llama" for r in self.active.values()):
                self.step_llama()
            elif self.trt is not None and self.active:
                self.poll_trt(0.05)
            now = perf_counter()
            if self.active and now - self.last_progress > 45:
                raise TimeoutError(f"{self.pipeline} stopped making progress with {len(self.active)} live requests")
            if not warm and now >= next_progress:
                done = sum(r.finished is not None and r.finished <= self.deadline for r in self.jobs)
                tokens = sum(sum(t <= self.deadline for t in r.times) for r in self.jobs)
                print(f"{self.pipeline} {min(seconds, now-self.start):.0f}/{seconds:g}s: "
                      f"{done} completed, {tokens} generated tokens, {len(self.active)} live", flush=True)
                next_progress += 10
        if warm:
            if self.active:
                raise TimeoutError(f"{self.pipeline} continuous warmup did not finish")
            return {}

        # Collect replies that were already in the pipe at the time budget's
        # boundary. Their original timestamps determine the window counters.
        if self.trt is not None and self.active:
            self.poll_trt(0)

        done = [r for r in self.jobs if r.finished is not None and r.finished <= self.deadline]
        started_output = [r for r in self.jobs if r.times and r.times[0] <= self.deadline]
        out_count = sum(sum(t <= self.deadline for t in r.times) for r in started_output)
        input_count = sum(r.length for r in started_output)
        placements = [r.placement for r in self.jobs if r.placement and r.placement["t"] <= self.deadline]
        for job in self.active.values():
            self.write_row(job)
        forwards = self.steps["llama"]["forwards"]
        return {"pipeline": self.pipeline, "seconds": seconds, "admitted": len(self.jobs),
                "output_tokens_per_llama_forward": out_count / forwards if forwards else None,
                "mean_slots_per_llama_forward": ({k: v / forwards for k, v in self.slot_totals.items()}
                                                 if forwards else None),
                "completed": len(done), "unfinished_at_cutoff": len(self.jobs) - len(done),
                "completed_during_drain": sum(r.finished is not None for r in self.jobs) - len(done),
                "still_live_after_drain": len(self.active),
                "prompt_tokens_with_first_output": input_count, "output_tokens": out_count,
                "total_tokens": input_count + out_count, "prompt_tokens_s": input_count / seconds,
                "output_tokens_s": out_count / seconds, "total_tokens_s": (input_count + out_count) / seconds,
                "decode_tokens_s": (out_count - len(started_output)) / seconds,
                "requests_s": len(done) / seconds, "peak_live_requests": peak_live,
                "peak_reserved_tokens": peak_tokens, "admissions_while_decoding": refills,
                "admitted_by_prompt_length": dict(Counter(r.length for r in self.jobs)),
                "completed_by_prompt_length": dict(Counter(r.length for r in done)),
                "steps": self.steps, "llama_steps_while_trt_pending": self.llama_steps_while_trt_pending,
                "ttft_ms": stats([(r.times[0] - r.admitted) * 1000 for r in started_output]),
                "end_to_end_ms": stats([(r.finished - r.admitted) * 1000 for r in done]),
                "inter_token_ms": stats([(b - a) * 1000 for r in started_output
                                         for a, b in zip(r.times, r.times[1:]) if b <= self.deadline]),
                "kv_bytes": sum(item["kv_bytes"] for item in placements),
                "peak_pending_prefills": peak_pending,
                "prefix_ready_ms": stats([(r.placement["t"] - r.admitted) * 1000 for r in self.jobs
                                          if r.placement and r.placement["t"] <= self.deadline]),
                "activation_delay_ms": stats([(r.activated - r.placement["t"]) * 1000 for r in self.jobs
                                               if r.activated and r.activated <= self.deadline]),
                "handoff_plan_ms": stats([item["plan_ms"] for item in placements]),
                "handoff_ms": stats([item["handoff_ms"] for item in placements]),
                "handoff_lock_wait_ms": stats([item["lock_wait_ms"] for item in placements]),
                "handoff_cuda_total_ms": sum(item["handoff_cuda_ms"] for item in placements)}


def compare_handoffs(directory):
    """Pair completed greedy outputs by request ID, independent of completion order."""
    def completed(pipeline):
        with (directory / f"{pipeline}-requests.jsonl").open() as rows:
            return {r["id"]: r for r in map(json.loads, rows) if r["finished_s"] is not None}

    locked, isolated = map(completed, HYBRIDS)
    common = sorted(locked.keys() & isolated.keys())
    mismatches = []
    for key in common:
        a, b = locked[key], isolated[key]
        if any(a[field] != b[field] for field in ("prompt_tokens", "requested_output_tokens")):
            raise RuntimeError(f"Different workloads for request {key}")
        if a["output_token_ids"] != b["output_token_ids"]:
            mismatches.append(key)
    return {"paired_completed_including_drain": len(common), "different_outputs": len(mismatches),
            "first_different_request_ids": mismatches[:10],
            "all_equal": not mismatches if common else None}


def measure(run, args, pipeline, models, env, cuda_info, vram):
    cfg = run.config
    hybrid = pipeline in HYBRIDS
    isolated = pipeline == ISOLATED
    trt_budget = (args.hybrid_prefill_tokens or args.step_tokens) if hybrid else args.step_tokens
    trt = llama = trt_capacity = llama_tokens = llama_step_tokens = None
    slots = args.slots
    opts = {"max_pending_prefills": args.max_pending_prefills if hybrid else 0,
            "handoff_mode": ("isolated" if isolated else "locked") if hybrid else None,
            "trt_kv_fraction": args.hybrid_kv_fraction if hybrid else args.trt_kv_fraction,
            "max_slots": args.slots, "step_tokens": args.step_tokens,
            "live_tokens_limit": args.live_tokens, "llama_headroom_mib": args.headroom_mib}
    if pipeline != "trt-pruned":
        gguf, cuda, uuid = cuda_info
    with TemporaryDirectory(prefix="kv-continuous-") as tmp, ExitStack() as workers:
        directory = Path(tmp)
        try:
            if pipeline != "llama":
                # V2 needs distinct global and 512-token SWA pools even in short smoke runs.
                config = {"resident": True, "experiment": True, "source_format": "fp16",
                          "continuous": True, "isolated": isolated, "native_batch_only": not hybrid, "batch_size": args.slots,
                          "context": max(cfg.context, CHUNK * 2), "control": str(directory),
                          "prefill_chunk_tokens": min(CHUNK * args.slots, trt_budget),
                          "cases": [{"length": n - int(hybrid)} for n in cfg.lengths],
                          "warm_seed": cfg.warm_seed, "warm_ids": WARM_IDS, "warm_steps": 0,
                          "kv_pool_fraction": opts["trt_kv_fraction"]}
                trt_env = env
                if hybrid:
                    config.update(bridge=str(cuda.bridge), uuid=uuid)
                    trt_env = dict(env, LD_LIBRARY_PATH=os.pathsep.join([*cuda.library_dirs, env["LD_LIBRARY_PATH"]]))
                control = run.json(f"{pipeline}-config.json", config)
                command = [cfg.trt_python, "-u", "-m", "colab_t4.trt_batch", run.output / f"{pipeline}-trt",
                           models, control]
                print(f"{pipeline}: loading TRT", flush=True)
                trt = workers.enter_context(llama_worker(command, run.output / f"{pipeline}-trt.log",
                                                          cfg.trt_timeout, env=trt_env, request_timeout=30))
                trt_capacity = json.loads(trt("READY")[0])
            if pipeline != "trt-pruned":
                command = [cuda.runner, gguf, directory, "-", uuid, cfg.context, *FP16,
                           cfg.decode_tokens, 1, cfg.warm_seed, 0, cuda.cubin, args.slots,
                           args.live_tokens, args.step_tokens, args.headroom_mib, int(hybrid)]
                print(f"{pipeline}: loading llama.cpp", flush=True)
                llama = workers.enter_context(llama_worker(command, run.output / f"{pipeline}-llama.log",
                                                            cfg.llama_timeout, env=cuda.env, request_timeout=30,
                                                            on_error=trt.stop if trt is not None else None))
                _, cells, step_tokens, effective_slots, *features = llama("READY")[0].split()
                if isolated and "private-streams" not in features:
                    raise RuntimeError("Isolated handoff requires private llama.cpp KV streams")
                llama_tokens, llama_step_tokens = int(cells), int(step_tokens)
                slots = int(effective_slots)
                (directory / "warm.ids").write_bytes(token_file(WARM_IDS))
                llama("WARM", "WARM")
                llama("CLEAR", "CLEAR")
            print(f"{pipeline}: TRT KV={trt_capacity}, llama KV cells={llama_tokens}; warming the pipeline", flush=True)
            for length, output in product(cfg.lengths, args.outputs):
                job = Request(0, 0, length, output, "trt" if trt is not None else "llama")
                if not fits(job, [], trt_capacity, llama_tokens, args.live_tokens, hybrid):
                    raise RuntimeError(f"Measured KV/context capacity cannot fit one {length}+{output} request")
            Window(pipeline, trt, llama, directory, slots, trt_capacity, llama_tokens, args.live_tokens,
                   None).run((82,), (4,), 60, 0, warm=True)
            with (run.output / f"{pipeline}-requests.jsonl").open("w") as rows:
                window = Window(pipeline, trt, llama, directory, slots, trt_capacity, llama_tokens,
                                args.live_tokens, rows, args.max_pending_prefills)
                result = window.run(cfg.lengths, args.outputs, args.seconds, args.drain_seconds)
            return {**result, **vram.peak(window.start, window.deadline), "trt_kv": trt_capacity,
                    "llama_kv_tokens": llama_tokens, "llama_step_tokens": llama_step_tokens,
                    "trt_step_tokens": config["prefill_chunk_tokens"] if trt_capacity else None,
                    "effective_slots": slots, **opts}
        finally:
            # TRT imports llama's CUDA allocations. Tear its process down before
            # llama releases them, including after a deadline with live requests.
            if trt is not None:
                trt.stop()


def parse_ints(value):
    try:
        items = tuple(int(n) for n in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected comma-separated integers") from exc
    if len(items) != len(set(items)):
        raise argparse.ArgumentTypeError("Choose distinct integers")
    return items


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=300)
    parser.add_argument("--drain-seconds", type=float, default=10)
    parser.add_argument("--pipelines", default=",".join(PIPELINES),
                        help=f"Comma-separated pipelines: {', '.join((*PIPELINES, ISOLATED))}")
    parser.add_argument("--hybrid-prefill-tokens", type=int, default=0,
                        help="Hybrid TRT budget per forward in multiples of 512 (0 inherits --step-tokens)")
    parser.add_argument("--max-pending-prefills", type=int, default=0,
                        help="Cap hybrid requests awaiting KV, leaving decode slots independent (0 disables)")
    parser.add_argument("--lengths", type=parse_ints, default=(512, 1024, 2048, 4096))
    parser.add_argument("--outputs", type=parse_ints, default=(16, 32, 64, 128))
    parser.add_argument("--slots", type=int, default=32)
    parser.add_argument("--step-tokens", type=int, default=4096)
    parser.add_argument("--live-tokens", type=int, default=0, help="Optional common token cap (0 uses the backend's capacity)")
    parser.add_argument("--headroom-mib", type=int, default=2048, help="Free VRAM reserved for llama scratch and runtime")
    parser.add_argument("--trt-kv-fraction", type=float, default=.45)
    parser.add_argument("--hybrid-kv-fraction", type=float, default=.25)
    parser.add_argument("--trt-model", type=Path)
    parser.add_argument("--gguf", type=Path)
    parser.add_argument("--prepare-missing", action="store_true")
    args = parser.parse_args()
    pipelines = tuple(p.strip() for p in args.pipelines.split(","))
    supported = (*PIPELINES, ISOLATED)
    if len(set(pipelines)) != len(pipelines) or set(pipelines) - set(supported):
        parser.error(f"Choose distinct pipelines from {supported}")
    if not (0 < args.seconds <= 3600 and 0 <= args.drain_seconds <= 300
            and 1 <= args.slots <= 64 and 512 <= args.step_tokens <= 16384 and args.step_tokens % 512 == 0
            and 0 <= args.hybrid_prefill_tokens <= 16384 and args.hybrid_prefill_tokens % CHUNK == 0
            and 0 <= args.max_pending_prefills <= args.slots
            and 0 <= args.live_tokens <= 2**24 and 256 <= args.headroom_mib <= 16384
            and 0 < args.trt_kv_fraction < 1 and 0 < args.hybrid_kv_fraction < 1
            and all(82 <= n <= 4096 for n in args.lengths) and all(2 <= n <= 128 for n in args.outputs)):
        parser.error("Invalid duration, context, output, memory or token budget")
    if args.live_tokens and args.live_tokens < max(args.lengths) + max(args.outputs):
        parser.error("Live token cap must accommodate the largest request")
    run = Run.start(Config(lengths=args.lengths, repeats=1, warm_tokens=1, decode_tokens=max(args.outputs),
                           output_root=STATE_DIR / "continuous-bench", trt_timeout=600, llama_timeout=300))
    if run.sm != (8, 9):
        raise RuntimeError("The continuous benchmark currently requires L4/SM89")
    trt_model = env = cuda_info = None
    if any(p != "llama" for p in pipelines):
        trt_model, env = trt_assets(run, args.trt_model, prepare_missing=args.prepare_missing)
    if any(p != "trt-pruned" for p in pipelines):
        if trt_model is None:
            gguf, cuda = prepare_llama_only_assets(run, args.gguf, prepare_missing=args.prepare_missing)
        else:
            models, cuda = hybrid_assets(run, env, trt_model, args.gguf, prepare_missing=args.prepare_missing)
            gguf = models.gguf
        uuid, supported, _ = probe(run, cuda, ("fp16",))
        if supported["fp16"]["status"] != "passed":
            raise RuntimeError("FP16 CUDA preflight failed. See the experiment logs.")
        cuda_info = gguf, cuda, uuid
    report = {"lengths": args.lengths, "output_lengths": args.outputs, "seconds_per_pipeline": args.seconds,
              "drain_seconds": args.drain_seconds, "rows": [], "errors": {}}
    with Vram() as vram:
        for pipeline in pipelines:
            try:
                row = measure(run, args, pipeline, trt_model, env, cuda_info, vram)
                report["rows"].append(row)
                print(f"{pipeline}: {row['completed']} requests, {row['output_tokens_s']:.1f} output tok/s, "
                      f"{row['total_tokens_s']:.1f} total tok/s", flush=True)
            except Exception as exc:
                report["errors"][pipeline] = str(exc)
                print(f"{pipeline} failed: {exc}", flush=True)
            if set(HYBRIDS) <= {r["pipeline"] for r in report["rows"]} and "handoff_check" not in report:
                report["handoff_check"] = compare_handoffs(run.output)
                print("Paired greedy output check:", report["handoff_check"], flush=True)
            run.json("summary.json", report)
    print(f"Summary: {run.output / 'summary.json'}", flush=True)
    if "handoff_check" in report and report["handoff_check"]["all_equal"] is not True:
        print("Review the paired outputs before using these timings. Different batch shapes can change greedy tokens.",
              flush=True)
        return 2
    return 2 if report["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
