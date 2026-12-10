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
