"""Stream rc20 generation results and place completed Gemma4 prefixes."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from threading import Lock
from time import perf_counter
import json

from .resident_layout import _read_receive_plan
from .stream_layout import FP16, cache_guard, prompt_tag, stream_prompt


def cache_capacity(manager):
    kv = manager.get_kv_cache_stats()
    windows = {int(window): int(pages) for window, pages in kv.num_free_blocks_per_window_size.items()}
    if len(windows) != 2 or 512 not in windows or max(windows) <= 512:
        raise RuntimeError(f"Expected distinct Gemma4 global and SWA pools, got {windows}")
    return {"global_pages": windows[max(windows)], "swa_pages": windows[512], "max_context": manager.max_seq_len,
            "page_tokens": int(manager.tokens_per_block), "extra_tokens": int(manager.num_extra_kv_tokens),
            "allocated_bytes": int(kv.allocated_bytes)}


def reserve_ranges(reservations, slot, spans):
    # Retain each slot's last plan until that slot is recycled. The consumer
    # can still be decoding after the producer has sent its placed event.
    if not spans:
        raise ValueError("Missing private KV spans")
    for handle, ranges in spans.items():
        ordered = sorted(ranges)
        if any(a[1] > b[0] for a, b in zip(ordered, ordered[1:])):
            raise ValueError("Overlapping KV rows within a receive plan")
        for other, plan in reservations.items():
            if other == slot or handle not in plan:
                continue
            previous = plan[handle]
            j = 0
            for start, end in ordered:
                while j < len(previous) and previous[j][1] <= start:
                    j += 1
                if j < len(previous) and previous[j][0] < end:
                    raise ValueError(f"Private KV streams overlap in slots {slot} and {other}")
        spans[handle] = ordered
    reservations[slot] = spans


class StreamTRT:
    def __init__(self, llm, sampling, protocol, directory, slots, *, dev=None, isolated=False):
        self.llm, self.sampling, self.protocol, self.directory = llm, sampling, protocol, directory
        self.dev = dev
        self.isolated = isolated
        self.reservations = {}
        self.limit = slots
        self.writer_lock = Lock()
        self.requests = {}
        self.by_tag = {}
        self.mapped, self.capacities = {}, {}
        self.finished = {}

    def __enter__(self):
        self.stack = ExitStack()
        self.mappings = self.stack.enter_context(ExitStack())
        self.threads = self.stack.enter_context(ThreadPoolExecutor(max_workers=self.limit))
        return self

    def __exit__(self, *exc):
        return self.stack.__exit__(*exc)

    def emit(self, event, **fields):
        with self.writer_lock:
            print("CONT_EVENT " + json.dumps({"event": event, "t": perf_counter(), **fields},
                                             separators=(",", ":")), flush=True, file=self.protocol)

    def submit(self, req_id, slot, length, steps):
        ids = stream_prompt(length, req_id)
        with self.writer_lock:
            if slot in self.requests or not 0 <= slot < self.limit:
                raise RuntimeError(f"Continuous TRT slot {slot} is occupied or invalid")
        if self.dev is not None:
            ids = ids[:-1]
            path = self.directory / f"slot-{slot}" / "receive.bin"
            spans = {}
            destination = _read_receive_plan(self.dev, path, len(ids), FP16, self.mappings,
                                             self.mapped, self.capacities, spans)
            if self.isolated:
                reserve_ranges(self.reservations, slot, spans)
            self.by_tag[prompt_tag(ids)] = (req_id, slot, len(ids), destination)
        with self.writer_lock:
            self.requests[slot] = req_id
        produces = 1 if self.dev is not None else steps
        future = self.llm.generate_async(ids, self.sampling(max_tokens=produces, temperature=0,
                                         ignore_eos=True, detokenize=False), streaming=self.dev is None)
        self.threads.submit(self.consume, future, req_id, slot, ids, produces)

    def consume(self, future, req_id, slot, ids, steps):
        previous = 0
        try:
            for update in future:
                tokens = update.outputs[0].token_ids if update.outputs else []
                if self.dev is None and len(tokens) > previous:
                    self.emit("tokens", id=req_id, slot=slot, tokens=tokens[previous:])
                previous = len(tokens)
            if previous != steps or list(future.prompt_token_ids) != ids:
                raise RuntimeError("Incomplete continuous TRT result")
            if self.dev is not None:
                transfer = self.finished.pop(req_id)
                self.by_tag.pop(prompt_tag(ids))
            else:
                transfer = {}
            with self.writer_lock:
                del self.requests[slot]
            self.emit("placed" if self.dev is not None else "done", id=req_id, slot=slot, **transfer)
        except Exception as exc:
            self.emit("error", id=req_id, slot=slot, message=str(exc))

    def place(self, requests, collect_copies, synchronize):
        # Read a stable request tag from the CPU-side request tokens. Copy
        # before PyExecutor retires the context and releases its source pages.
        completed = [self.by_tag[prompt_tag(req.get_tokens(0))] + (req.py_request_id,)
                     for req in requests if req.is_last_context_chunk]
        if not completed:
            return
        synchronize()
        started = perf_counter()
        copies = []
        for req_id, slot, length, dst, trt_id in completed:
            first = len(copies)
            collect_copies(trt_id, length, dst, copies)
            self.finished[req_id] = {"prefix_tokens": length,
                                     "kv_bytes": sum(size for _, _, size in copies[first:])}
        metrics = {}
        prepared = perf_counter()
        with cache_guard(self.directory, self.isolated):
            acquired = perf_counter()
            # Device.phase synchronizes its CUDA completion event on exit,
            # before the future can publish "placed" and activate the slot.
            with self.dev.phase("kv_continuous_handoff", metrics) as copy:
                for target, source, size in copies:
                    copy(target, source, size)
        done = perf_counter()
        # One forward can finish several requests. Record the shared copy only
        # once and annotate each request with its wait to observe the handoff.
        for index, (req_id, *_rest) in enumerate(completed):
            self.finished[req_id].update(handoff_ms=(done - started) * 1000,
                                         lock_wait_ms=0.0 if self.isolated else (acquired - prepared) * 1000,
                                         plan_ms=(prepared - started) * 1000,
                                         handoff_cuda_ms=metrics["cuda_event_ms"] if index == 0 else 0)
