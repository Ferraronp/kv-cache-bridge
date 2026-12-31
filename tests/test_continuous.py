"""Exercise continuous admission, accounting and the stream protocols on CPU."""
from contextlib import contextmanager
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from colab_t4 import continuous_bench as bench
from colab_t4 import stream_trt
from colab_t4.stream_layout import prompt_tag, stream_prompt


class ContinuousTest(unittest.TestCase):
    def test_token_budgets_separate_source_pages_from_resident_decoder_slots(self):
        limits = {"global_pages": 9, "swa_pages": 3, "extra_tokens": 0,
                  "page_tokens": 512, "max_context": 4352}
        old = bench.Request(1, 0, 4096, 32, "llama")
        new = bench.Request(2, 1, 4096, 64, "trt")
        self.assertTrue(bench.fits(new, [old], limits, 8500, 0, True))
        self.assertFalse(bench.fits(new, [old], limits, 8200, 0, True))
        old.state = "trt"
        self.assertFalse(bench.fits(new, [old], limits, 8500, 0, True))
        self.assertEqual(bench.costs(new, limits, False), (9, 3))
        self.assertEqual(bench.costs(new, limits, True), (8, 2))

    def test_bounded_admission_bypasses_then_gives_long_request_priority(self):
        queue = bench.AdmissionQueue((4096, 512), (16,), 2)
        small = lambda candidate: candidate.length == 512
        self.assertEqual(queue.take(0, "trt", small).id, 1)
        self.assertIsNone(queue.take(0, "trt", small))
        self.assertEqual(queue.take(0, "trt", lambda _: True).id, 0)
        tags = {prompt_tag(stream_prompt(82, n)) for n in range(2048)}
        self.assertEqual(len(tags), 2048)

    def test_rolling_refill_and_cutoff_with_a_mixed_decode_round(self):
        class Clock:
            now = 100.0

            def __call__(self):
                return self.now

        clock = Clock()
        live = {}
        rows = StringIO()

        def llama(expected, command):
            op, *fields = command.split()
            if op == "CONT_ADD":
                slot, count, suffix = map(int, fields)
                self.assertEqual((expected, suffix), ("CONT_ADDED", -1))
                self.assertNotIn(slot, live)
                live[slot] = [count, 0]
                return []
            self.assertEqual(op, "CONT_STEP")
            clock.now += .25
            work, contexts, decode = [], 0, 0
            for slot, state in list(live.items()):
                remaining, produced = state
                contexts += int(produced == 0)
                decode += int(produced > 0)
                work.append([slot, 82 if not produced else 0, produced + 1, int(remaining == 1)])
                if remaining == 1:
                    del live[slot]
                else:
                    state[:] = [remaining - 1, produced + 1]
            return [json.dumps({"contexts": contexts, "decode": decode, "work": work})]

        with TemporaryDirectory() as tmp, patch.object(bench, "perf_counter", clock):
            window = bench.Window("llama", None, llama, Path(tmp), 2, None, 256, 0, rows)
            summary = window.run((82,), (2, 4), .75, .5)
        self.assertEqual(summary["admitted"], 3)
        self.assertEqual(summary["completed"], 1)
        self.assertEqual(summary["output_tokens"], 6)
        self.assertEqual(summary["output_tokens_per_llama_forward"], 2)
        self.assertEqual(summary["mean_slots_per_llama_forward"],
                         dict(free=0, pending_kv=0, context=1, decoding=1))
        self.assertEqual(summary["completed_during_drain"], 2)
        self.assertEqual(summary["steps"]["llama"]["mixed_prefill_decode_forwards"], 1)
        self.assertEqual(summary["admissions_while_decoding"], 1)
        requests = [json.loads(line) for line in rows.getvalue().splitlines()]
        self.assertEqual(sorted(r["id"] for r in requests), [0, 1, 2])
        self.assertEqual(sum(r["output_tokens_in_window"] for r in requests), 6)

    def test_trt_hybrid_places_live_kv_before_exposing_completion(self):
        calls = []
        output = StringIO()

        @contextmanager
        def phase(_label, timing):
            calls.append("copy")
            yield lambda dst, src, size: calls.append((dst, src, size))
            timing["cuda_event_ms"] = 0.05

        fake_dev = SimpleNamespace(phase=phase)
        ids = stream_prompt(514, 7)[:-1]

        class Future:
            prompt_token_ids = ids

            def __iter__(self):
                yield SimpleNamespace(outputs=[SimpleNamespace(token_ids=[0])])

        def generate(prompt, _params, streaming):
            self.assertEqual(prompt, ids)
            self.assertFalse(streaming)
            requests = [SimpleNamespace(is_last_context_chunk=True, py_request_id=31, get_tokens=lambda _: ids)]
            worker.place(requests, collect, lambda: calls.append("synchronize"))
            return Future()

        def collect(req, length, target, copies):
            self.assertEqual((req, length, target), (31, 513, "receiver"))
            calls.append("read_live_pages")
            copies.append((11, 23, 32))

        with TemporaryDirectory() as tmp, patch.object(stream_trt, "_read_receive_plan", return_value="receiver"):
            with stream_trt.StreamTRT(SimpleNamespace(generate_async=generate), dict, output,
                                      Path(tmp), 2, dev=fake_dev) as worker:
                worker.submit(7, 1, 514, 16)
        self.assertEqual(calls, ["synchronize", "read_live_pages", "copy", (11, 23, 32)])
        event = json.loads(output.getvalue().removeprefix("CONT_EVENT "))
        self.assertEqual((event["event"], event["id"], event["slot"]), ("placed", 7, 1))
        self.assertEqual((event["kv_bytes"], event["prefix_tokens"]), (32, 513))

    def test_private_spans_do_not_alias_decoding_slots(self):
        reserve = stream_trt.reserve_ranges
        slots = {}
        reserve(slots, 0, {b"a": [(80, 100), (0, 20)]})
        reserve(slots, 1, {b"a": [(20, 80)], b"b": [(0, 100)]})
        with self.assertRaisesRegex(ValueError, "overlap"):
            reserve(slots, 2, {b"a": [(65, 75)]})
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            reserve(slots, 0, {b"a": [(0, 15), (10, 20)]})
        self.assertEqual(slots[0][b"a"], [(0, 20), (80, 100)])
        reserve(slots, 0, {b"a": [(0, 19)]})
        self.assertEqual(len(slots), 2)

    def test_isolated_writer_does_not_acquire_global_lock_and_charges_cuda_once(self):
        calls = []

        @contextmanager
        def phase(_, metrics):
            yield lambda dst, src, size: calls.append((dst, src, size))
            metrics["cuda_event_ms"] = 1.25
            calls.append("complete")

        worker = stream_trt.StreamTRT(None, None, None, None, 2,
                                      dev=SimpleNamespace(phase=phase), isolated=True)
        requests = []
        for i in range(2):
            ids = stream_prompt(512, i)
            worker.by_tag[prompt_tag(ids)] = (i, i, 512, 100 + i)
            requests.append(SimpleNamespace(is_last_context_chunk=True, py_request_id=i,
                                            get_tokens=lambda _, ids=ids: ids))
        with patch("colab_t4.stream_layout.flock", side_effect=AssertionError):
            worker.place(requests, lambda req, n, dst, copies: copies.append((dst, req, 1)),
                         lambda: calls.append("sync"))
        self.assertEqual(calls, ["sync", (100, 0, 1), (101, 1, 1), "complete"])
        self.assertEqual(sum(x["handoff_cuda_ms"] for x in worker.finished.values()), 1.25)
        self.assertEqual([x["lock_wait_ms"] for x in worker.finished.values()], [0, 0])

    def test_isolated_window_bounds_prefill_and_reuses_only_finished_slots(self):
        clock = SimpleNamespace(now=100.0)
        events, live = [], {}
        states = []

        def send(command):
            _, request, slot, length, _ = command.split()
            slot = int(slot)
            self.assertEqual(live[slot], "waiting")
            self.assertFalse(events)
            events.append(json.dumps(dict(event="placed", t=clock.now, slot=slot, id=int(request),
                                          prefix_tokens=int(length)-1, kv_bytes=128, plan_ms=1,
                                          handoff_ms=2, handoff_cuda_ms=0.1, lock_wait_ms=0)))

        def poll(_, wait):
            if wait:
                clock.now += wait
            return [events.pop()] if events else None

        def llama(_, command):
            op, *fields = command.split()
            if op == "CONT_ADD":
                slot = int(fields[0])
                self.assertNotIn(slot, live)
                live[slot] = "waiting"
            elif op == "CONT_ACTIVATE":
                slot = int(fields[0])
                self.assertEqual(live[slot], "waiting")
                live[slot] = 2
            else:
                clock.now += .1
                work = []
                for slot, remaining in list(live.items()):
                    if remaining == "waiting":
                        continue
                    work.append([slot, int(remaining == 2), slot, int(remaining == 1)])
                    if remaining == 1:
                        del live[slot]
                    else:
                        live[slot] -= 1
                states.append(len(work))
                contexts = sum(item[1] for item in work)
                return [json.dumps(dict(contexts=contexts, decode=len(work)-contexts, work=work))]

        pool = dict(global_pages=32, swa_pages=32, extra_tokens=0, page_tokens=512, max_context=4352)
        with TemporaryDirectory() as tmp, patch.object(bench, "perf_counter", lambda: clock.now):
            window = bench.Window(bench.ISOLATED, SimpleNamespace(send=send, poll=poll), llama, Path(tmp),
                                  3, pool, 4096, 0, StringIO(), max_pending_prefills=1)
            summary = window.run((82,), (2,), 1, 1)
            self.assertFalse((Path(tmp) / "llama-cache.lock").exists())
        self.assertEqual(summary["peak_pending_prefills"], 1)
        occupancy = summary["mean_slots_per_llama_forward"]
        self.assertAlmostEqual(sum(occupancy.values()), 3)
        self.assertGreater(occupancy["pending_kv"], 0)
        self.assertAlmostEqual(occupancy["context"] + occupancy["decoding"],
                               summary["output_tokens_per_llama_forward"])
        self.assertGreater(max(states), 1)
        self.assertGreater(summary["completed"], 3)
        self.assertEqual(summary["still_live_after_drain"], 0)
        self.assertEqual(summary["handoff_plan_ms"]["mean"], 1)

    def test_handoff_check_pairs_only_finished_ids(self):
        def row(i, token, done=True):
            return json.dumps(dict(id=i, prompt_tokens=82, requested_output_tokens=2,
                                   output_token_ids=[token, 0], finished_s=1 if done else None)) + "\n"

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            locked, isolated = [root / f"{p}-requests.jsonl" for p in bench.HYBRIDS]
            locked.write_text(row(0, 1) + row(1, 2) + row(2, 3, False))
            isolated.write_text(row(2, 1))
            self.assertIsNone(bench.compare_handoffs(root)["all_equal"])
            isolated.write_text(row(1, 2) + row(0, 3))
            check = bench.compare_handoffs(root)
            self.assertEqual(check["paired_completed_including_drain"], 2)
            self.assertEqual(check["first_different_request_ids"], [0])
            self.assertFalse(check["all_equal"])

    def test_isolated_worker_requires_private_streams_before_first_submission(self):
        args = SimpleNamespace(slots=4, hybrid_prefill_tokens=1024, step_tokens=4096,
                               hybrid_kv_fraction=.25, max_pending_prefills=2, live_tokens=0, headroom_mib=2048)
        cuda = SimpleNamespace(bridge="bridge", library_dirs=[], runner="runner", cubin="cubin", env={})
        calls = []

        @contextmanager
        def worker(command, *unused, **kwargs):
            producer = "colab_t4.trt_batch" in command
            if producer:
                config = json.loads(command[-1].read_text())
                self.assertTrue(config["isolated"])
                self.assertEqual(config["prefill_chunk_tokens"], 1024)
            else:
                self.assertEqual(command[-3], 4096)

            def receive(expected):
                calls.append(expected)
                return ["{}" if producer else "10 17408 4096 4"]
            receive.stop = lambda: calls.append("stopped")
            yield receive

        with TemporaryDirectory() as tmp, patch.object(bench, "llama_worker", worker):
            run = bench.Run(bench.Config(lengths=(4096,)), Path(tmp), (8, 9))
            with self.assertRaisesRegex(RuntimeError, "private llama.cpp KV streams"):
                bench.measure(run, args, bench.ISOLATED, "model", {"LD_LIBRARY_PATH": ""},
                              ("gguf", cuda, "uuid"), None)
        self.assertEqual(calls, ["READY", "READY", "stopped"])
