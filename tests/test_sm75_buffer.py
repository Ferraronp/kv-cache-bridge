from contextlib import contextmanager
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from colab_t4 import batch_bench, batch_buffered
from colab_t4.batch_buffered import Workload, arena_groups
from colab_t4.config import Config, Run
from colab_t4.ipc_util import read_json
from colab_t4.kv_layout import export_layout, save_json
from colab_t4.resident_layout import buffered_fp16_slots


class BufferedBatchTest(unittest.TestCase):
    def test_two_long_batches_split_without_splitting_slots(self):
        first = Workload("4096", (4096,) * 8, "hybrid-kv-only", 0)
        second = Workload("4096", (4096,) * 8, "hybrid", 0)
        groups = list(arena_groups([first, second], 768 << 20))
        self.assertEqual(len(groups), 2)
        for job, (group, total) in zip((first, second), groups, strict=True):
            (staged, offsets), = group
            self.assertEqual(job, staged)
            per_request = export_layout(job.stored_lengths[0])[1]
            self.assertEqual(offsets, [per_request * i for i in range(8)])
            self.assertEqual(total, per_request * 8)
            slots = buffered_fp16_slots(0x400000, job.stored_lengths, offsets, total)
            self.assertEqual(len(slots), 8)
            self.assertEqual(len(slots[0]), 48)
            with self.assertRaisesRegex(ValueError, "overlap"):
                buffered_fp16_slots(0x400000, job.stored_lengths, [0] * 8, total)
        with self.assertRaisesRegex(ValueError, "staging"):
            list(arena_groups([first], 256 << 20))

    def test_buffer_survives_worker_swap_and_prefix_decode_checks_payload(self):
        active = []
        events = []
        length = 514
        payload = export_layout(length - 1)[1]
        case = Workload("514", (length, length), "hybrid-kv-only", 0)
        capacity = payload * 2

        class Device:
            uuid = "mock-device"

            def __init__(self, _):
                pass

            @contextmanager
            def allocate(self, nbytes, path):
                self.capacity = nbytes
                path.write_bytes(b"handle")
                events.append("allocate")
                yield 0x400000
                events.append("free")

        @contextmanager
        def worker(args, _log, _timeout, **_):
            role = "trt" if "colab_t4.trt_batch" in args else "llama"
            self.assertEqual(active, [])
            active.append(role)
            events.append("open-" + role)
            if role == "trt":
                controls = read_json(args[-1])
                directory = Path(controls["control"])
                self.assertTrue(Path(controls["buffer_handle"]).exists())
            else:
                directory = Path(args[2])

            def receive(expected, command=None):
                if expected == "READY" and role == "trt":
                    return [json.dumps(dict(global_pages=8, swa_pages=4, page_tokens=512,
                                            extra_tokens=0, max_context=768))]
                if command == "BATCH_PREFILL_KV":
                    self.assertEqual(read_json(directory / "batch_case.json")["buffer_offsets"], [0, payload])
                    save_json(directory / "trt_batch.json", {
                        "output_tokens": [], "max_decode_batch": 0, "trt_layers_per_forward": 24,
                        "trt_prompt_tokens": 1026, "first_context_batch": 2, "queue_arrivals": 2,
                        "max_context_batch": 2, "prefill_ms": 10, "prefill_cuda_ms": 9,
                        "prefill_forwards": [], "first_tokens_ms": [], "context_ready_ms": [11, 11],
                        "ipc_map_ms": 0.2, "transfers": [{"slots": [0, 1], "payload_bytes": capacity,
                                                           "handoff_ms": 0.5, "cuda_event_ms": 0.4}],
                    })
                elif command == "BATCH_PLAN":
                    return ["0.3"]
                elif command == "BATCH_DECODE_PREFIX":
                    self.assertEqual(expected, "BATCH_FIRST")
                    save_json(directory / "llama_batch.json", {
                        "output_tokens": [[1, 2], [3, 4]], "max_decode_batch": 2, "first_tokens_ms": [1, 1],
                        "last_prompt_tokens_evaluated": 2, "prompt_tokens_reused": 1026,
                        "prompt_tokens_recomputed": 0, "transfer_payload_bytes": capacity,
                    })
            try:
                yield receive
            finally:
                active.pop()
                events.append("close-" + role)

        def restore(dev, base, actual_capacity, offsets, lengths, _directory, hashes):
            self.assertEqual(active, ["llama"])
            self.assertEqual((base, offsets, lengths, hashes), (0x400000, [0, payload], (513, 513), {}))
            self.assertEqual(actual_capacity, dev.capacity)
            self.assertGreaterEqual(actual_capacity, capacity)
            return {"import_wall_ms": 0.8, "cuda_event_ms": 0.6, "payload_bytes": capacity}

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = Run(Config(lengths=(514,), repeats=1), root, (7, 5))
            cuda = SimpleNamespace(bridge=root / "bridge", runner=root / "runner", cubin=root / "cubin",
                                   env={}, library_dirs=[])
            rows = []
            with (patch.object(batch_buffered, "Device", Device),
                  patch.object(batch_buffered, "restore_batch", side_effect=restore),
                  patch.object(batch_bench, "llama_worker", side_effect=worker)):
                batch_buffered.run_group(run, root / "model", {"LD_LIBRARY_PATH": ""}, 2, 2,
                                         SimpleNamespace(peak=lambda *_: {}), rows.append,
                                         (root / "gguf", cuda, Device.uuid), "chunked",
                                         [(case, [0, payload])], capacity, 1, {})
            timing = read_json(root / "batch-2-group-1-timing.json")

        self.assertEqual(events, ["allocate", "open-trt", "close-trt", "open-llama", "close-llama", "free"])
        row, = rows
        self.assertTrue(row["batch_verified"])
        self.assertEqual(row["residency"], "sequential_gpu_buffer")
        self.assertEqual(row["prompt_tokens_reused"], 1026)
        self.assertAlmostEqual(row["handoff_ms"], 1.8)
        self.assertGreater(row["elapsed_with_queue_and_model_swap_ms"], row["total_ms"])
        self.assertGreaterEqual(timing["arena_bytes"], capacity)

    def test_restore_consumes_every_slot_and_uses_each_destination_span(self):
        lengths = (82, 513)
        offsets = (0, export_layout(lengths[0])[1])
        capacity = offsets[1] + export_layout(lengths[1])[1]
        source_base = 1 << 30
        target_base = 2 << 30
        targets = buffered_fp16_slots(target_base, lengths, offsets, capacity)
        key = (5, 0)
        first, rows, ptr, width, dtype = targets[1][key][0]
        targets[1][key] = [(first, 1, ptr, width, dtype),
                           (first + 1, rows - 1, ptr + width + 4096, width, dtype)]
        copies = {}

        @contextmanager
        def receive(_dev, paths, _pair):
            self.assertEqual([n for _, n in paths], list(lengths))
            yield targets

        @contextmanager
        def phase(_name, timing):
            def copy(dst, src, count):
                self.assertNotIn(dst, copies)
                copies[dst] = (src, count)
            yield copy
            timing["cuda_event_ms"] = 0.2

        with patch.object(batch_buffered, "open_receive_plans", side_effect=receive):
            result = batch_buffered.restore_batch(SimpleNamespace(phase=phase), source_base, capacity, offsets,
                                                  lengths, Path("/control"), {})
        self.assertEqual(result["payload_bytes"], capacity)
        self.assertEqual(len(copies), 97)
        first_src = source_base + offsets[1] + export_layout(lengths[1])[0][5, "k"]
        self.assertEqual(copies[ptr], (first_src, width))
        self.assertEqual(copies[ptr + width + 4096], (first_src + width, (rows - 1) * width))

    def test_page_budget_reserves_decode_and_reuses_pages_between_jobs(self):
        native = Workload("4096", (4096,) * 8, "trt-pruned", 0)
        prefix = Workload("4096", (4096,) * 8, "hybrid-kv-only", 0)
        pool = dict(page_tokens=512, extra_tokens=0, max_context=4352)
        self.assertEqual(batch_buffered.required_pages([(prefix, [])], 128, pool),
                         dict(global_pages=64, swa_pages=16))
        self.assertEqual(batch_buffered.required_pages([(native, []), (prefix, [])], 128, pool),
                         dict(global_pages=72, swa_pages=24))
        with self.assertRaisesRegex(RuntimeError, "effective context"):
            batch_buffered.required_pages([(native, [])], 128, dict(pool, max_context=4096))

    def test_resize_before_generation_without_splitting_or_replaying(self):
        config = dict(chunked_prefill=True, context=4352, kv_pool_fraction=.25)
        jobs = [(Workload("4096", (4096,) * 8, "trt-pruned", 0), [])]
        calls = []

        @contextmanager
        def worker(args, *unused, **kwargs):
            fraction = read_json(args[-1])["kv_pool_fraction"]
            calls.append(("open", fraction))

            def receive(expected, command=None):
                calls.append((expected, command))
                if expected == "READY":
                    return [json.dumps(dict(global_pages=60 if fraction == .25 else 80,
                                            swa_pages=23 if fraction == .25 else 30, page_tokens=512,
                                            extra_tokens=0, max_context=4352))]
            try:
                yield receive
            finally:
                calls.append(("close", fraction))

        with TemporaryDirectory() as tmp, patch.object(batch_bench, "llama_worker", side_effect=worker):
            run = Run(Config(lengths=(4096,)), Path(tmp), (7, 5))
            info = {}
            with batch_buffered.sized_worker(run, "model", {}, config, "b8", jobs, 128, .45, info) as trt:
                trt("BATCH_DONE", "BATCH_NATIVE_PRUNED")
            self.assertAlmostEqual(info["effective_kv_pool_fraction"], .33)
            self.assertEqual([op for op, _ in calls], ["open", "READY", "close", "open", "READY",
                                                    "BATCH_DONE", "close"])
            self.assertEqual(len(read_json(Path(tmp) / "b8-capacity.json")), 2)
            calls.clear()
            with self.assertRaisesRegex(RuntimeError, "Insufficient TRT KV pages"):
                with batch_buffered.sized_worker(run, "model", {}, config, "fixed", jobs, 128, 0, {}):
                    self.fail("Underprovisioned batch reached generation")
            self.assertEqual([op for op, _ in calls], ["open", "READY", "close"])
