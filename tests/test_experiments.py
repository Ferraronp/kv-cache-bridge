"""CPU-only checks for the resident experiment routes and benchmark controls."""
from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
import struct
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from colab_t4 import batch_bench, experiments, prefill_smoke, trt_runtime
from colab_t4.batch_layout import BatchTracker, batch_prompts
from colab_t4.batch_scheduler import install_batch_cache_history, install_batch_geometry
from colab_t4.kv_writer_forward import tail_rows, write_prompt_kv
from colab_t4.bench_layout import TYPE, plan
from colab_t4.config import Config, Run
from colab_t4.experiment_assets import reuse_trt_checkpoint
from colab_t4.experiment_audit import audit
from colab_t4.experiment_transfer import ROUTES, destination_hash, transfer
from colab_t4.experiments import LENGTHS, EXTENDED, rotate_routes
from colab_t4.kv_layout import GLOBAL, SWA, SWA_WINDOW, position_start, row_bytes, save_json
from colab_t4.models import T512_MODEL_FORMAT, T512_MODEL_NAME, T512_MODEL_REPO
from colab_t4.support.patch_ple import use_gpu_ple
from colab_t4.resident_layout import RANGE, SOURCE_TYPES, TARGET_FORMATS, open_receive_plans, prompt_ids
from colab_t4.run_bench import llama_worker
from colab_t4.workflow import stream_logged


class Memory:
    """Test buffer addressing and operation order with byte-addressable fake memory."""

    def __init__(self):
        self.regions = {}
        self.offset = 0x1000

    def new(self, n):
        p = self.offset
        self.regions[p] = bytearray(n)
        self.offset += n + 64
        return p

    @contextmanager
    def allocate(self, n, _):
        start = self.new(n)
        try:
            yield start
        finally:
            del self.regions[start]

    def view(self, p, n):
        for start, data in self.regions.items():
            if start <= p and p + n <= start + len(data):
                return memoryview(data)[p - start:p - start + n]
        raise AssertionError(f"Invalid address or span: {p:#x}/{n}")

    def download(self, p, n):
        return self.view(p, n)

    @contextmanager
    def live_phase(self, _, metrics):
        def write(dst, src, values, size, src_type, dst_type):
            if src_type == dst_type:
                self.view(dst, size)[:] = self.view(src, size)
            else:
                # Deterministic mock conversion. This tests routing, not CUDA arithmetic.
                _, _, src_width = next(spec for spec in TYPE.values() if spec[0] == src_type)
                source = self.view(src, values * src_width)
                units = values // 32
                out = b"".join(bytes([b]) * (size // units) for b in source[::32 * src_width])
                self.view(dst, size)[:] = out

        yield write
        metrics.update(cuda_event_ms=2, wall_ms=3)


class ExperimentsTest(unittest.TestCase):
    def test_batch_pipeline_selection_and_pruned_only_worker(self):
        self.assertEqual(batch_bench.parse_pipelines("trt-pruned, hybrid-kv-only"),
                         ("trt-pruned", "hybrid-kv-only"))
        self.assertEqual(set(batch_bench.parse_pipelines("all")),
                         {"trt", "trt-pruned", "llama", "hybrid", "hybrid-full-prefix", "hybrid-kv-only"})
        for invalid in ("", "trt,trt", "unknown"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                batch_bench.parse_pipelines(invalid)

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = Run(Config(lengths=(1024,), repeats=1), root, (8, 9))
            calls, rows = [], []

            @contextmanager
            def worker(args, *_args, **_kwargs):
                self.assertIn("colab_t4.trt_batch", args)
                controls = json.loads(args[-1].read_text())
                self.assertTrue(controls["native_batch_only"])
                directory = Path(controls["control"])
                def receive(expected, command=None):
                    calls.append(command or expected)
                    if command:
                        case = json.loads((directory / "batch_case.json").read_text())
                        save_json(directory / "trt_batch.json", {
                            "output_tokens": [[5] * case["steps"] for _ in case["lengths"]], "prefill_ms": 10,
                            "queue_arrivals": 2, "first_context_batch": 2, "max_context_batch": 2, "max_decode_batch": 2,
                        })
                yield receive

            with patch.object(batch_bench, "llama_worker", side_effect=worker):
                batch_bench.run_size(run, root / "model", {}, 2, 4, SimpleNamespace(peak=lambda *_: {}),
                                     rows.append, pipelines=("trt-pruned",), uniform_only=True)
            self.assertEqual(calls, ["READY", "BATCH_NATIVE_PRUNED", "BATCH_NATIVE_PRUNED"])
            self.assertEqual([row["pipeline"] for row in rows], ["trt-pruned"])
            self.assertTrue(rows[0]["batch_verified"])

    def test_pruned_trt_keeps_only_final_prompt_and_active_decode_rows(self):
        self.assertEqual(tail_rows([512, 511, 1, 1], [False, True], 2), ([1, 2, 3], [1022, 1023, 1024]))
        self.assertEqual(tail_rows([512, 512], [False, False], 2), ([], []))
        with self.assertRaisesRegex(RuntimeError, "chunk metadata"):
            tail_rows([512, 512], [False], 2)

    def test_hybrid_compares_only_matching_verified_native_repeats(self):
        defaults = {"batch_size": 4, "workload": "1024", "lengths": [1024] * 4, "generation_steps": 4,
                    "batch_verified": True}
        rows = []
        for repeat, times in enumerate(((200, 100, 80), (100, 300, 125), (400, 500, 60)), start=1):
            for pipeline, total_ms in zip(("trt", "llama", "hybrid-kv-only"), times, strict=True):
                rows.append({**defaults, "repeat": repeat, "pipeline": pipeline, "total_ms": total_ms,
                             "batch_verified": not (repeat == 3 and pipeline == "llama")})
        comparison, = batch_bench.hybrid_comparisons(rows)
        self.assertEqual(comparison["repeats"], 2)
        self.assertEqual(comparison["total_ms"], {"trt": 150, "llama": 200, "hybrid-kv-only": 102.5})
        self.assertEqual(comparison["vs_fastest_native_speedup"], (1.25 + .8) / 2)
        self.assertEqual(comparison["repeats_faster_than_both"], 1)

        only_pruned_and_hybrid = [
            {**defaults, "repeat": 1, "pipeline": pipeline, "total_ms": total_ms}
            for pipeline, total_ms in (("trt-pruned", 100), ("hybrid-kv-only", 80))
        ]
        partial, = batch_bench.hybrid_comparisons(only_pruned_and_hybrid)
        self.assertEqual(partial["vs_trt_pruned_speedup"], 1.25)
        self.assertNotIn("vs_fastest_native_speedup", partial)

        # The Colab presets run pruned TRT, llama and KV-only without full TRT.
        triple = only_pruned_and_hybrid + [
            {**defaults, "repeat": 1, "pipeline": "llama", "total_ms": 96},
            {**defaults, "repeat": 2, "pipeline": "llama", "total_ms": 999},
        ]
        paired, = batch_bench.hybrid_comparisons(triple)
        self.assertEqual(paired["repeats_with_llama"], 1)
        self.assertEqual(paired["vs_llama_speedup"], 1.2)
        pair, = batch_bench.hybrid_comparisons(triple[1:])
        self.assertEqual(pair["vs_llama_speedup"], 1.2)
        triple[1]["elapsed_with_queue_and_model_swap_ms"] = 160
        buffered, = batch_bench.hybrid_comparisons(triple)
        self.assertEqual(buffered["total_ms_basis"], "active_stages")
        self.assertEqual(buffered["vs_llama_including_queue_and_swap_speedup"], 0.6)
        self.assertEqual(buffered["vs_trt_pruned_including_queue_and_swap_speedup"], 0.625)

    def test_batch_scheduler_decouples_vanilla_page_size_and_forward_budget(self):
        class Creator:
            def __init__(self, *, tokens_per_block, max_num_tokens):
                self.pool = SimpleNamespace(tokens_per_block=tokens_per_block)
                self.max_num_tokens = max_num_tokens

        class Scheduler:
            def __init__(self, *, ctx_chunk_config, kv_cache_manager, max_num_tokens, max_batch_size):
                self.chunk_unit_size = ctx_chunk_config[1]
                self.max_context_length = max_num_tokens
                self.page_tokens = kv_cache_manager.tokens_per_block

        geometry = install_batch_geometry(Creator, Scheduler, 512)
        for size in (1, 2, 4, 8):
            with self.subTest(size=size):
                budget = size * 512
                # This is the geometry the rc20 VANILLA creator supplies.
                creator = Creator(tokens_per_block=budget, max_num_tokens=budget)
                scheduler = Scheduler(ctx_chunk_config=("FCFS", budget), kv_cache_manager=creator.pool,
                                      max_num_tokens=budget, max_batch_size=size)
                self.assertEqual((scheduler.page_tokens, scheduler.chunk_unit_size, scheduler.max_context_length),
                                 (512, 512, 512))
                self.assertEqual(creator.max_num_tokens, budget)
                self.assertEqual(geometry["max_num_tokens"], budget)
                self.assertEqual(geometry["original_chunk_unit_tokens"], budget)
                self.assertEqual(geometry["original_kv_page_tokens"], budget)

        with self.assertRaisesRegex(RuntimeError, "page=1024"):
            Scheduler(ctx_chunk_config=("FCFS", 1024), kv_cache_manager=SimpleNamespace(tokens_per_block=1024),
                      max_num_tokens=1024, max_batch_size=2)

    def test_long_batch_reuses_only_stale_sliding_window_pages(self):
        from colab_t4.kv_layout import page_spans

        page = 512

        class Cache:
            def __init__(self):
                self.global_counts = [0] * 8
                self.local_tables = [[] for _ in range(8)]
                self.free = set(range(48))

            def trim_to_history(self, req, history):
                table = self.local_tables[req.py_request_id]
                for block in range(max(0, history + 1 - page) // page):
                    if table[block] >= 0:
                        self.free.add(table[block])
                        table[block] = -1
                return True

            def resize_context(self, req, tokens, history_length=None):
                slot = req.py_request_id
                table = self.local_tables[slot]
                blocks = (req.context_current_position + tokens + page - 1) // page
                needed = blocks - len(table)
                if needed > len(self.free):
                    return False
                table.extend(self.free.pop() for _ in range(needed))
                self.global_counts[slot] = blocks
                return True

            def get_kv_cache_stats(self):
                return SimpleNamespace(free_num_blocks=72 - sum(self.global_counts) + len(self.free),
                                       max_num_blocks=120, num_free_blocks_per_window_size={512: len(self.free)})

        class Scheduler:
            def __init__(self):
                self.kv_cache_manager = Cache()

            def schedule_request(self, active_requests, inflight_request_ids):
                scheduled = []
                for req in active_requests:
                    chunk = min(req.context_remaining_length, page)
                    if self.kv_cache_manager.resize_context(req, chunk):
                        scheduled.append((req, chunk))
                return SimpleNamespace(num_fitting_requests=len(scheduled), paused_requests=[], scheduled=scheduled)

        def run_prompt(scheduler, prompt_length):
            requests = [SimpleNamespace(py_request_id=i, context_current_position=0, prompt_len=prompt_length,
                                        context_remaining_length=prompt_length, is_context_init_state=True)
                        for i in range(8)]
            for _ in range(8):
                result = scheduler.schedule_request(requests, set())
                if not result.scheduled:
                    break
                for req, chunk in result.scheduled:
                    req.context_current_position += chunk
                    req.context_remaining_length -= chunk
            return requests

        old = Scheduler()
        self.assertEqual({r.context_current_position for r in run_prompt(old, 4096)}, {3072})
        install_batch_cache_history(Cache, Scheduler, lambda: True)
        for prompt_length in (4096, 4095):
            with self.subTest(prompt_length=prompt_length):
                scheduler = Scheduler()
                self.assertEqual({r.context_current_position for r in run_prompt(scheduler, prompt_length)},
                                 {prompt_length})
                cache = scheduler.kv_cache_manager
                self.assertEqual(cache.global_counts, [8] * 8)
                self.assertEqual(len(cache.free), 32)
                for table in cache.local_tables:
                    # Both the final attention window and the hybrid export span are resident.
                    self.assertEqual(table[:6], [-1] * 6)
                    spans = page_spans(table, position_start(SWA[0], prompt_length), prompt_length, page, 48, SWA[0])
                    self.assertEqual(sum(span[3] for span in spans), 512)

        constrained = Scheduler()
        constrained.kv_cache_manager.free.clear()
        with self.assertRaisesRegex(RuntimeError, r"could not schedule.*\(0, 4096\).*512: 0"):
            run_prompt(constrained, 4096)

    def test_batch_tracker_matches_interleaving_with_reordered_request_ids(self):
        prompts = batch_prompts((82, 112))
        tracker = BatchTracker(prompts)
        done = tracker.observe_context([19, 3], [64, 64], prompts[1][:64] + prompts[0][:64],
                                       list(range(64)) * 2, 4.0, 5.0)
        self.assertEqual(done, [])
        done = tracker.observe_context([3, 19], [18, 48], prompts[0][64:] + prompts[1][64:],
                                       list(range(64, 82)) + list(range(64, 112)), 3.0, 9.0)
        self.assertEqual(done, [(0, 3), (1, 19)])
        self.assertEqual(tracker.report()["max_context_batch"], 2)
        self.assertEqual(tracker.report()["prefill_cuda_ms"], 7.0)
        self.assertEqual([frame["request_spans"] for frame in tracker.report()["prefill_forwards"]],
                         [[[1, 0, 64], [0, 0, 64]], [[0, 64, 82], [1, 64, 112]]])
        self.assertEqual(len({tuple(ids[:64]) for ids in batch_prompts((82,) * 8, 8)}), 8)

    def test_batch_check_rejects_serial_context_and_decode(self):
        result = {"batch_size": 4, "pipeline": "trt", "workload": "1024",
                  "queue_arrivals": 4, "first_context_batch": 4, "max_decode_batch": 4, "kv_pool": {}}
        batch_bench.check_trt_batch(result)
        for field in ("queue_arrivals", "first_context_batch", "max_decode_batch"):
            with self.subTest(field=field), self.assertRaisesRegex(RuntimeError, "TRT batch 4 was split"):
                batch_bench.check_trt_batch({**result, field: 1})

    def test_batch_control_carries_all_llama_stream_headers(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            lengths = (82, 519, 1024, 4096)
            batch_bench.configure_case(directory, lengths, 0, 8)
            for slot, n in enumerate(lengths):
                data = (directory / f"slot-{slot}" / "request.bin").read_bytes()
                header = struct.Struct("<4s8IQ")
                n_meta = header.unpack_from(data)[3]
                offset = header.size + 4 * n
                metadata = data[offset:offset + n_meta]
                single, _, _ = plan(n, TARGET_FORMATS["fp16"])
                global_section = 24 + n * 12 + len(GLOBAL) * 2 * 12
                first = struct.pack("<I", 4) + single[4:global_section] + bytes(12)
                second = struct.pack("<I", 4) + single[global_section + 4:] + bytes(12)
                self.assertEqual(metadata, first + second)

    def test_prefix_control_keeps_last_token_outside_the_kv_snapshot(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            lengths = (512, 513, 514, 4096)
            prompts = batch_prompts(lengths, 5)
            batch_bench.configure_case(root, lengths, 5, 4, prefix=True)
            suffix = struct.unpack("<5I", (root / "last-prompt.ids").read_bytes())
            self.assertEqual(suffix, (4, *(ids[-1] for ids in prompts)))
            header = struct.Struct("<4s8IQ")
            for slot, prompt in enumerate(prompts):
                raw = (root / f"slot-{slot}" / "request.bin").read_bytes()
                _, n, seed, n_meta, payload, _, _, _, swa_first, _ = header.unpack_from(raw)
                self.assertEqual((n, seed, swa_first), (len(prompt) - 1, 0, max(0, len(prompt) - 1 - 512)))
                self.assertEqual(struct.unpack_from(f"<{n}I", raw, header.size), tuple(prompt[:-1]))
                want_meta, _, want_payload = plan(n, TARGET_FORMATS["fp16"], streams=4)
                start = header.size + n * 4
                self.assertEqual((raw[start:start + n_meta], payload), (want_meta, want_payload))

    def test_writer_only_forward_runs_24_layers_with_original_positions_and_ple(self):
        calls = []

        class Hidden:
            def to(self, dtype):
                self.dtype = dtype
                return self

            def new_zeros(self, shape, *, dtype):
                return shape, dtype

        class PerLayer:
            def __getitem__(self, args):
                return args[1]

        hidden = Hidden()
        meta = SimpleNamespace(num_contexts=4, num_generations=0)
        positions = [12, 13]
        ids = [70, 71]
        def embedding(tokens):
            self.assertEqual(tokens, ids)
            return hidden

        def layer(index):
            def forward(**kwargs):
                self.assertEqual(kwargs, {"position_ids": positions, "hidden_states": hidden,
                                          "attn_metadata": meta, "attention_mask_data": None,
                                          "per_layer_input": index})
                calls.append(index)
                return hidden
            return forward

        def ple(tokens, states):
            self.assertEqual((tokens, states, hidden.dtype), (ids, hidden, "fp16"))
            return PerLayer()

        model = SimpleNamespace(model=SimpleNamespace(embed_tokens=embedding, dtype="fp16",
                                                      _compute_per_layer_inputs=ple, layers=[layer(i) for i in range(42)]),
                                vocab_size_padded=262144)
        self.assertEqual(write_prompt_kv(model, 24, "fp32", meta, ids, positions), ((4, 262144), "fp32"))
        self.assertEqual(calls, list(range(24)))
        meta.num_generations = 1
        with self.assertRaisesRegex(RuntimeError, "text prefill"):
            write_prompt_kv(model, 24, "fp32", meta, ids, positions)

    def test_batch_ipc_maps_shared_handle_once_and_rejects_overlapping_slots(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = [root / name for name in ("a", "b")]
            pair = TARGET_FORMATS["fp16"]
            _, _, payload = plan(82, pair)
            handle = bytes(64)
            # Real descriptors are confined to individual layer/K/V sections.
            def write_slot(path, base):
                _, placements, _ = plan(82, pair)
                spans = []
                logical = 0
                for placement in placements:
                    size = placement.target_bytes
                    spans.append(RANGE.pack(logical, size, base + logical, 2 * payload, handle))
                    logical += size
                path.write_bytes(b"KVD1" + b"".join(spans))

            opened = []
            closed = []

            @contextmanager
            def map_handle(raw, uuid):
                opened.append(raw)
                try:
                    yield 1 << 30
                finally:
                    closed.append(raw)

            device = SimpleNamespace(uuid="gpu", open_handle=map_handle)
            requests = [(path, 82) for path in paths]
            write_slot(paths[0], 0)
            write_slot(paths[1], payload)
            with open_receive_plans(device, requests, pair) as plans:
                self.assertEqual([len(item) for item in plans], [48, 48])
                self.assertEqual(opened, [handle])
            self.assertEqual(closed, [handle])
            write_slot(paths[1], 0)
            with self.assertRaisesRegex(ValueError, "overlapping destination KV"):
                with open_receive_plans(device, requests, pair):
                    pass
            self.assertEqual(closed, [handle, handle])

    def test_batch_hybrid_writes_distinct_seeds_and_checks_reuse(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            lengths = (82, 513)
            payload = sum(plan(n, TARGET_FORMATS["fp16"])[2] for n in lengths)
            batch_bench.configure_case(root, lengths, 0, 2)
            identical_prompts = [path.read_bytes()[12:] for path in sorted(root.glob("slot-*/request.bin"))]

            def trt(expected, cmd):
                self.assertEqual((expected, cmd), ("BATCH_DONE", "BATCH_PREFILL"))
                save_json(root / "trt_batch.json", {
                    "output_tokens": [[15], [25]], "prefill_ms": 5, "prefill_cuda_ms": 4,
                    "max_context_batch": 2, "prefill_forwards": [], "first_tokens_ms": [4, 5],
                    "context_ready_ms": [3, 4], "ipc_map_ms": 1,
                    "transfers": [{"payload_bytes": payload, "handoff_ms": 1, "cuda_event_ms": .5}],
                })

            def llama(expected, cmd):
                if cmd == "CLEAR":
                    return []
                if cmd == "BATCH_PLAN":
                    return ["1"]
                self.assertEqual((expected, cmd), ("BATCH_DONE", "BATCH_DECODE"))
                data = [path.read_bytes() for path in sorted(root.glob("slot-*/request.bin"))]
                self.assertEqual([struct.unpack_from("<I", item, 8)[0] for item in data], [15, 25])
                self.assertEqual([item[12:] for item in data], identical_prompts)
                save_json(root / "llama_batch.json", {
                    "output_tokens": [[15, 16], [25, 26]], "prompt_tokens_reused": sum(lengths),
                    "prompt_tokens_recomputed": 0, "transfer_payload_bytes": payload, "first_tokens_ms": [1, 1],
                })

            row = batch_bench.timed_pipeline("hybrid", trt, llama, root, lengths, 2,
                                             SimpleNamespace(peak=lambda *_: {}))
            self.assertEqual(row["handoff_ms"], 3)
            self.assertEqual(row["prompt_tokens_reused"], sum(lengths))

    def test_tail_ab_uses_same_prefix_on_both_paths_and_pairs_by_repeat(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            lengths = (513, 1024)
            imported = tuple(n - 1 for n in lengths)
            payload = sum(plan(n, TARGET_FORMATS["fp16"])[2] for n in imported)
            calls = []
            rows = []
            vram = SimpleNamespace(peak=lambda *_: {})

            def trt(expected, cmd):
                calls.append(cmd)
                self.assertEqual(expected, "BATCH_DONE")
                this_pipeline = "hybrid-kv-only" if cmd == "BATCH_PREFILL_KV" else "hybrid-full-prefix"
                layers = 24 if this_pipeline == "hybrid-kv-only" else 42
                save_json(root / "trt_batch.json", {
                    "output_tokens": [], "prefill_ms": layers, "prefill_cuda_ms": layers,
                    "max_context_batch": 2, "first_context_batch": 2, "queue_arrivals": 2, "max_decode_batch": 0,
                    "prefill_forwards": [{"request_spans": [[0, 0, 512], [1, 0, 512]]}],
                    "first_tokens_ms": [], "context_ready_ms": [3, 4], "ipc_map_ms": 1,
                    "trt_prompt_tokens": sum(imported), "trt_layers_per_forward": layers,
                    "transfers": [{"payload_bytes": payload, "handoff_ms": 1, "cuda_event_ms": .5}],
                })

            def llama(expected, cmd=None):
                calls.append(cmd or expected)
                if cmd == "CLEAR":
                    return []
                if cmd == "BATCH_PLAN":
                    return ["1"]
                if expected == "BATCH_FIRST":
                    self.assertEqual(cmd, "BATCH_DECODE_PREFIX")
                    return []
                self.assertEqual((expected, cmd), ("BATCH_DONE", None))
                save_json(root / "llama_batch.json", {
                    "output_tokens": [[15, 16], [25, 26]], "prompt_tokens_reused": sum(imported),
                    "prompt_tokens_recomputed": 0, "last_prompt_tokens_evaluated": 2, "transfer_payload_bytes": payload,
                    "first_tokens_ms": [1, 1], "max_decode_batch": 2,
                })

            for pipeline in batch_bench.TAIL_PIPELINES:
                batch_bench.configure_case(root, lengths, 0, 2, prefix=True)
                with patch.object(batch_bench, "perf_counter", side_effect=[0.0, 0.015, 0.020, 0.025]):
                    row = batch_bench.timed_pipeline(pipeline, trt, llama, root, lengths, 2, vram)
                self.assertEqual(row["batch_ttft_ms"], 15.0)
                rows.append({**row, "batch_size": 2, "workload": "mixed", "repeat": 1, "batch_verified": True,
                             "lengths": lengths})
            self.assertEqual(calls, ["CLEAR", "BATCH_PLAN", "BATCH_PREFILL_PREFIX", "BATCH_DECODE_PREFIX", "BATCH_DONE",
                                     "CLEAR", "BATCH_PLAN", "BATCH_PREFILL_KV", "BATCH_DECODE_PREFIX", "BATCH_DONE"])
            rows.append({**rows[1], "repeat": 2, "output_tokens": [[40], [41]]})
            comparison, = batch_bench.tail_comparisons(rows)
            self.assertEqual(comparison["prefill_speedup"], 42 / 24)
            self.assertEqual(comparison["pairs"], 1)
            self.assertTrue(comparison["output_tokens_match"])
            self.assertTrue(comparison["prefill_schedule_match"])
            self.assertEqual(comparison["ttft_speedup"], 1)

    def test_tail_comparison_excludes_equal_shape_with_different_positions(self):
        a = {"pipeline": "hybrid-full-prefix", "batch_size": 2, "workload": "mixed", "repeat": 1,
             "batch_verified": True, "output_tokens": [[15], [25]],
             "prefill_forwards": [{"request_spans": [[1, 512, 1024]]}]}
        b = {**a, "pipeline": "hybrid-kv-only", "prefill_forwards": [{"request_spans": [[1, 0, 512]]}]}
        comparison, = batch_bench.tail_comparisons([a, b])
        self.assertEqual(comparison["valid_pairs"], 0)
        self.assertFalse(comparison["prefill_schedule_match"])
        self.assertNotIn("ttft_speedup", comparison)

    def test_untimed_tail_check_records_kv_and_logits_mismatches(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = Run(Config(lengths=(1024,)), root, (8, 9))

            def simulated(pipeline, trt, llama, directory, lengths, steps, vram, *, verify_io):
                self.assertTrue(verify_io)
                self.assertEqual(lengths, (514, 514))
                second = pipeline == "hybrid-kv-only"
                (directory / "first-logits.f32").write_bytes(struct.pack("<2f", 1.0, float(second)))
                return {"pipeline": pipeline, "queue_arrivals": 2, "first_context_batch": 2,
                        "vocab_size": 1, "output_tokens": [[7, 8], [7, 8]],
                        "transfers": [{"slots": [1, 0], "kv_sha256": ["kv_for_slot1", "kv_for_slot0"]}]}

            with patch.object(batch_bench, "timed_pipeline", side_effect=simulated):
                with self.assertRaisesRegex(RuntimeError, "first logits"):
                    batch_bench.verify_tail_boundary(run, None, None, root, 2, 2, None)
            check = json.loads((root / "batch-2-tail-io.json").read_text())
            self.assertFalse(check["match"])
            self.assertEqual(check["pipelines"]["hybrid-kv-only"]["kv_sha256"], ["kv_for_slot0", "kv_for_slot1"])

    def test_swa_ab_warms_matching_single_pass_workers_and_keeps_the_baseline(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            lengths = (82, 1024, 4096)
            self.assertEqual(prefill_smoke.SWA_LENGTHS, lengths)
            run = Run(Config(lengths=lengths, repeats=3), root, (8, 9))
            calls = []

            def worker(run, env, model, mode, *, use_flashinfer_swa, warm_planned_lengths):
                calls.append((mode, use_flashinfer_swa, warm_planned_lengths))
                if use_flashinfer_swa:
                    raise RuntimeError("FA2 probe failed")
                return []

            with (
                patch.object(sys, "argv", ["prefill_smoke", "--variants", "swa-ab"]),
                patch.object(Run, "start", return_value=run) as start,
                patch.object(prefill_smoke, "trt_assets", return_value=(root / "model", {})),
                patch.object(prefill_smoke, "run_worker", side_effect=worker),
                patch.object(prefill_smoke, "summarize", return_value=[{"length": 4096}]),
            ):
                self.assertEqual(prefill_smoke.main(), 2)
            self.assertEqual(start.call_args.args[0].lengths, lengths)
            self.assertEqual(start.call_args.args[0].repeats, 3)
            self.assertEqual(calls, [("single-pass", False, True), ("single-pass", True, True)])
            summary = prefill_smoke.read_json(root / "summary.json")
            self.assertEqual(summary["single_pass"], [{"length": 4096}])
            self.assertEqual(summary["errors"]["swa-fa2"], "FA2 probe failed")

    def test_gpu_ple_uses_parent_placement_and_copies_slices_to_final_weight(self):
        copies = []

        class Destination:
            device = SimpleNamespace(type="cuda")
            dtype = "float16"
            shape = (3, 1 << 23)

            def element_size(self):
                return 2

            def __getitem__(self, index):
                def copy(source, non_blocking):
                    copies.append((index, source, non_blocking))
                return SimpleNamespace(copy_=copy)

        class Source:
            shape = Destination.shape

            def __getitem__(self, index):
                return index

        class BaseEmbedding:
            def _apply(self, transform, recurse=True):
                return transform

            def forward(self, input_ids):
                return input_ids + 1

        class Embedding(BaseEmbedding):
            tp_size = 1
            padding_size = 0
            embed_scale = 2
            weight = SimpleNamespace(numel=lambda: 1 << 30, data=Destination())

            def _apply(self, transform, recurse=True):
                raise AssertionError("CPU placement should be bypassed")

        use_gpu_ple(Embedding, lambda: lambda method: method)
        embedding = Embedding()
        self.assertEqual(embedding._apply("parent allocation"), "parent allocation")
        self.assertEqual(embedding.forward(4), 10)
        embedding.load_weights([{"weight": Source()}])
        self.assertEqual(copies, [(slice(i, i + 1), slice(i, i + 1), False) for i in range(3)])

    def test_ple_ab_keeps_cpu_results_after_a_gpu_failure(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = Run(Config(lengths=(82, 4096), repeats=1), root, (8, 9))
            cpu = root / "ple-cpu"
            cpu.mkdir()
            save_json(cpu / "run_status.json", {
                "ple": {"runtime_weight_device": "cpu"}, "memory_after_warmup_mib": {"free": 64},
            })

            def worker(run, env, model, mode, *, ple_device):
                self.assertEqual(mode, "chunked")
                if ple_device == "cuda":
                    raise RuntimeError("CUDA out of memory")
                return []

            with (
                patch.object(prefill_smoke, "run_worker", side_effect=worker),
                patch.object(prefill_smoke, "summarize", return_value=[{"length": 82}]),
            ):
                self.assertEqual(prefill_smoke.run_ple_ab(run, {}, root / "checkpoint"), 2)
            summary = prefill_smoke.read_json(root / "summary.json")
            self.assertEqual(summary["cpu"]["placement"]["runtime_weight_device"], "cpu")
            self.assertEqual(summary["errors"]["cuda"], "CUDA out of memory")

    def test_trt_install_retries_an_incomplete_read_with_the_cached_wheel(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = Run(Config(), root, (8, 9))
            wheel = root / trt_runtime.WHEEL
            wheel.touch()
            digest = "a" * 64

            def mock_uv(command, log, env, timeout):
                self.assertEqual(command[:5], ["uv", "pip", "install", "--python", run.config.trt_python])
                self.assertIn(f"tensorrt-llm @ {wheel.as_uri()}#sha256={digest}", command)
                self.assertIn(trt_runtime.TORCH_INDEX, command)
                self.assertIn(trt_runtime.NVIDIA_INDEX, command)
                if log.name == "install-trt-runtime.log":
                    log.write_text("error: Failed to download a dependency\n"
                                   "  Caused by: IncompleteRead(0 bytes read, 1 more expected)\n")
                    return 1
                log.write_text("Installed from the cached wheel\n")
                return 0

            with patch.object(trt_runtime, "sleep"), patch.object(trt_runtime, "stream_logged", side_effect=mock_uv):
                trt_runtime.install_runtime_dependencies(run, "uv", wheel, digest, (), {})
            self.assertIn("IncompleteRead", (root / "install-trt-runtime.log").read_text())
            self.assertIn("Installed from the cached wheel",
                          (root / "install-trt-runtime-attempt-2.log").read_text())
            self.assertFalse((root / "install-trt-runtime-attempt-3.log").exists())

    def test_trt_install_does_not_retry_a_dependency_conflict(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = Run(Config(), root, (8, 9))
            def mock_uv(command, log, env, timeout):
                log.write_text("WARNING: Retrying after an IncompleteRead\nerror: ResolutionImpossible\n")
                return 1

            with patch.object(trt_runtime, "stream_logged", side_effect=mock_uv) as streamed:
                with self.assertRaisesRegex(RuntimeError, "install-trt-runtime exited with code 1"):
                    trt_runtime.install_runtime_dependencies(run, "uv", root / trt_runtime.WHEEL, "a" * 64, (), {})
            streamed.assert_called_once()

    def test_checkpoint_lookup_uses_another_complete_conversion(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / "models"
            incomplete = cache / T512_MODEL_NAME
            incomplete.mkdir(parents=True)
            complete = cache / "another-conversion"
            complete.mkdir()
            save_json(complete / "conversion_complete.json", {
                "source": T512_MODEL_REPO, "format": T512_MODEL_FORMAT, "source_revision": "test-revision",
                "status": "converted_unverified_runtime",
            })
            save_json(complete / "config.json", {})
            save_json(complete / "hf_quant_config.json", {})
            save_json(complete / "model.safetensors.index.json", {
                "weight_map": {"model.embed_tokens_per_layer.weight": "test.safetensors"},
            })
            (complete / "test.safetensors").write_bytes(bytes(101))
            run = Run(Config(model_cache=cache), root, (8, 9))
            self.assertEqual(reuse_trt_checkpoint(run), complete)

    def test_smoke_bootstraps_only_missing_trt_assets(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = Run(Config(model_cache=root / "models"), root, (8, 9))
            model = root / "models" / T512_MODEL_NAME
            cached_env = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
            with (
                patch.object(prefill_smoke, "reuse_trt_checkpoint", return_value=model) as locate,
                patch.object(prefill_smoke, "reuse_trt", return_value=cached_env) as runtime,
                patch.object(prefill_smoke, "prepare_trt", return_value={}) as install,
                patch.object(prefill_smoke, "prepare_trt_checkpoint", return_value=model) as convert,
            ):
                self.assertEqual(prefill_smoke.trt_assets(run, None, prepare_missing=True), (model, cached_env))
                install.assert_not_called()
                convert.assert_not_called()
                locate.side_effect = FileNotFoundError
                self.assertEqual(prefill_smoke.trt_assets(run, None, prepare_missing=True), (model, cached_env))
                install.assert_not_called()
                convert.assert_called_once_with(run, {"HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "0"})
                runtime.side_effect = FileNotFoundError
                self.assertEqual(prefill_smoke.trt_assets(run, None, prepare_missing=True), (model, cached_env))
                install.assert_called_once_with(run)
                with self.assertRaises(FileNotFoundError):
                    prefill_smoke.trt_assets(run, model, prepare_missing=True)

    def test_prefill_worker_and_summary_use_all_selected_lengths(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp)
            lengths = (82, 512, 513, 1024, 2048, 4096)
            self.assertEqual(prefill_smoke.LENGTH_SETS["both"], lengths)
            run = Run(Config(lengths=lengths, repeats=2, decode_tokens=1), output, (8, 9))
            model = output / "model"
            for mode in ("single-pass", "direct-kv", "chunked"):
                chunked = mode == "chunked"
                with self.subTest(mode=mode), patch.object(prefill_smoke, "stream_logged") as streamed:
                    def fake_worker(args, log, env, timeout):
                        control = prefill_smoke.read_json(args[-1])
                        self.assertEqual(log, output / f"{mode}.log")
                        self.assertTrue(control["prefill_only"])
                        self.assertEqual(control["prefill_mode"], mode)
                        self.assertEqual(control["chunked_prefill"], chunked)
                        self.assertEqual(control["context"], 4352)
                        self.assertEqual(control["prefill_chunk_tokens"], 512 if chunked else run.config.context)
                        self.assertEqual([case["length"] for case in control["cases"]], list(lengths) * 2)
                        self.assertEqual(control["warm_steps"], 0)
                        folder = args[-3]
                        folder.mkdir()
                        captures = [{
                            **case, "prefill_chunks": [{"start": 0, "stop": case["length"]}],
                            "prefill_model_wall_ms": float(case["repeat"]),
                            "prefill_cuda_event_ms": float(case["repeat"]),
                            "request_first_token_wall_ms": 4.0, "first_token": 42,
                            "torch_peak_allocated_mib": 10.0, "torch_peak_reserved_mib": 12.0,
                        } for case in control["cases"]]
                        save_json(folder / "prefill_captures.json", captures)
                        return 0

                    streamed.side_effect = fake_worker
                    records = prefill_smoke.run_worker(run, {}, model, mode)
                    streamed.assert_called_once()
                    summary = prefill_smoke.summarize(records, lengths)
                    self.assertEqual([row["length"] for row in summary], list(lengths))
                    self.assertEqual(summary[-1]["first_tokens"], [42, 42])
                    self.assertEqual(summary[-1]["prefill_wall_ms"], 1.5)

    def test_worker_output_reaches_notebook_before_exit(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp)
            marker = output / "seen"
            log = output / "worker.log"
            worker = """
import sys
import time
from pathlib import Path
marker = Path(sys.argv[1])
print("loading", flush=True)
deadline = time.monotonic() + 5
while not marker.exists():
    if time.monotonic() > deadline:
        raise SystemExit(3)
    time.sleep(0.01)
print("finished", flush=True)
"""
            def show(line, **kwargs):
                if line == "loading\n":
                    marker.touch()

            with patch("builtins.print", side_effect=show):
                code = stream_logged([sys.executable, "-u", "-c", worker, marker], log, None, 10)
            self.assertEqual(code, 0)
            self.assertEqual(log.read_text(), "loading\nfinished\n")

    def test_hybrid_compares_three_pipelines_at_the_selected_long_lengths(self):
        with TemporaryDirectory() as tmp:
            lengths = (1024, 2048, 4096)
            self.assertEqual(prefill_smoke.LENGTH_SETS["1k-4k"], lengths)
            run = Run(Config(lengths=lengths, decode_tokens=4), Path(tmp), (8, 9))
            with (
                patch.object(prefill_smoke, "reuse_models"),
                patch.object(prefill_smoke, "reuse_cuda"),
                patch.object(prefill_smoke, "probe", return_value=("gpu", {"fp16": {"status": "passed"}}, True)),
                patch.object(prefill_smoke, "Vram"),
                patch.object(prefill_smoke, "Suite") as suite_class,
            ):
                suite = suite_class.return_value

                def fake_pair(*args):
                    row = {"length": 4096, "pipeline": "hybrid", "prompt_tokens_reused": 4096,
                           "prompt_tokens_recomputed": 0, "prefill_chunks": [{"start": 0, "stop": 4096}]}
                    path = run.output / "hybrid/measurements.jsonl"
                    path.write_text(json.dumps(row) + "\n")

                suite.pair.side_effect = fake_pair
                report = prefill_smoke.run_hybrid(run, {}, run.output / "model", None, "direct-kv")
                self.assertEqual(suite_class.call_args.args[1].tokens, 4)
                self.assertEqual(suite.trt.call_args.args[3], lengths)
                self.assertTrue(suite.trt.call_args.kwargs["probe_planned_lengths"])
                self.assertEqual(suite.trt.call_args.kwargs["prefill_mode"], "direct-kv")
                self.assertEqual(suite.pair.call_args.args[3], lengths)
                self.assertEqual(suite.context, 4352)
                self.assertEqual(report["rows"][0]["forward_chunks"], [4096])
                self.assertEqual(report["rows"][0]["prompt_tokens_recomputed"], 0)

    def test_routes_share_bytes_with_split_source_and_destination(self):
        n = 82
        for src_type in SOURCE_TYPES.values():
            elem = 2 if src_type == TYPE["f16"][0] else 1
            for pair in TARGET_FORMATS.values():
                with self.subTest(src_type=src_type, pair=pair):
                    dev, locations, pages = Memory(), {}, {}
                    for layers in (GLOBAL, SWA):
                        for kind, name in enumerate(pair):
                            dtype, block, packed = TYPE[name]
                            for layer in layers:
                                section = layer, kind
                                values = row_bytes(layer) // 2
                                width = values * elem
                                first = dev.new(41 * width)
                                second = dev.new(41 * width)
                                for base, position in ((first, 0), (second, 41)):
                                    data = b"".join(bytes([layer + kind + i]) * width for i in range(position, position + 41))
                                    dev.view(base, len(data))[:] = data
                                pages[section] = [(0, 41, first, elem), (41, 41, second, elem)]
                                dst_width = values // block * packed
                                locations[section] = [(0, 53, dev.new(53 * dst_width), dst_width, dtype),
                                                      (53, 29, dev.new(29 * dst_width), dst_width, dtype)]
                    hashes = []
                    for route in ROUTES:
                        result = transfer(dev, Path("."), locations, pages, n, pair, src_type, elem, route)
                        hashes.append(destination_hash(dev, locations))
                        self.assertEqual(result["destination_payload_bytes"], plan(n, pair)[2])
                        self.assertEqual(result["intermediate_requested_bytes"], {
                            "direct": 0, "a": result["source_payload_bytes"],
                            "ab": result["source_payload_bytes"] + result["destination_payload_bytes"],
                        }[route])
                        self.assertEqual(result["effective_conversion_gb_s"],
                                         (result["source_payload_bytes"] + result["destination_payload_bytes"]) / 2e6)
                    self.assertEqual(len(set(hashes)), 1)

    def test_window_edges_and_long_controls(self):
        for n in LENGTHS + EXTENDED:
            for pair in TARGET_FORMATS.values():
                metadata, placements, count = plan(n, pair)
                self.assertEqual(len(placements), 48)
                self.assertEqual(sum(p.target_bytes for p in placements), count)
                self.assertEqual(len(metadata), 2 * 24 + 48 * 12 + 12 * (n + min(n, SWA_WINDOW)))
                self.assertEqual(position_start(SWA[0], n), max(0, n - SWA_WINDOW))
            self.assertEqual(len(prompt_ids(n, 1)), n)
            self.assertNotEqual(prompt_ids(n, 1), prompt_ids(n, 2))
        rotations = [rotate_routes(ROUTES, 513, rep, 1) for rep in range(1, 4)]
        self.assertEqual({order[0] for order in rotations}, set(ROUTES))

    def test_audit_excludes_metadata_and_fails_on_host_copy_in_conversion(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.sqlite"
            with sqlite3.connect(path) as db:
                db.executescript("""
                    CREATE TABLE NVTX_EVENTS(start,end,text);
                    CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start,end,copyKind,bytes);
                    INSERT INTO NVTX_EVENTS VALUES (0,10,'kv_experiment_convert/case/direct'),
                                                  (10,20,'kv_experiment_metadata');
                    INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (3,4,8,42),(13,14,2,5);
                """)
            rows = [{"id": "case", "transfer": {"route": "direct", "d2d_bytes": 42}}]
            report = audit(path, rows)
            self.assertEqual(report["status"], "passed")
            self.assertEqual(report["metadata_bytes_by_cupti_kind"], {2: 5})
            with sqlite3.connect(path) as db:
                db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (5,6,2,17)")
            self.assertEqual(audit(path, rows)["status"], "failed")

    def test_stalled_worker_reports_stage_and_runs_cleanup(self):
        stalled = """import sys, threading
print("READY", flush=True)
input()
print("prefill_chunk_forward", file=sys.stderr, flush=True)
threading.Event().wait()
"""
        with TemporaryDirectory() as tmp:
            cleanup = []
            with self.assertRaisesRegex(TimeoutError, "prefill_chunk_forward"):
                with llama_worker([sys.executable, "-u", "-c", stalled], Path(tmp) / "trt.log", 10,
                                  on_error=lambda: cleanup.append(True), request_timeout=.3) as worker:
                    self.assertEqual(worker("READY"), [])
                    worker("FIRST", "PREFILL")
            self.assertEqual(cleanup, [True])

    def test_failed_experiment_returns_nonzero_and_preserves_report(self):
        settings = experiments.Settings(("matrix",), (4096,), ("fp16",), ("fp16",), ("direct",),
                                        1, 16, 100, False, False, False, (4096,))
        args = SimpleNamespace(prepare_only=False, profile_output=None, no_zip=True,
                               trt_model=None, gguf=None, kv_pool_fraction=.12)
        with TemporaryDirectory() as tmp, patch.object(experiments, "reuse_trt"), \
                patch.object(experiments, "reuse_cuda"), patch.object(experiments, "reuse_models"), \
                patch.object(experiments, "probe", return_value=("uuid", {}, True)), \
                patch.object(experiments, "Vram") as vram, patch.object(experiments, "Suite") as suite:
            vram.return_value.__enter__.return_value = SimpleNamespace(error=None)
            suite.return_value = SimpleNamespace(execute=lambda: None, failed=1, success=0, skipped=0)
            out = Path(tmp)
            rc = experiments.execute(Run(Config(), out, (8, 9)), args, settings)
            self.assertEqual(rc, 2)
            self.assertEqual(experiments.read_json(out / "status.json")["failed_rows"], 1)


if __name__ == "__main__":
    unittest.main()
