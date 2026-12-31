"""Measure TensorRT-LLM prefill and optionally export live KV pages."""
from datetime import timedelta
import faulthandler
import hashlib
import inspect
import json
import os
from pathlib import Path
from random import Random
import sys
import time
import traceback

from .batch_layout import BATCH_SIZES, BatchTracker, batch_prompts
from .config import SUPPORTED_SMS, T512_ATTENTION, T512_CHUNK_TOKENS, T512_CONTEXT, prefill_controls
from .kv_layout import GLOBAL, KINDS, SWA_WINDOW, export_layout, page_spans, position_start, row_bytes, save_json
from .kv_writer_forward import prune_shared_forward, tail_rows, write_prompt_kv
from .prefill_profile import profile_forward, summarize_profile
from .support.patch_ple import TAG as PLE_TAG, use_gpu_ple

outdir = Path(sys.argv[1])
outdir.mkdir(parents=True, exist_ok=True)
model_dir = sys.argv[2]
cfg = json.loads(Path(sys.argv[3]).read_text())
resident = cfg.get("resident", False)
experiment = cfg.get("experiment", False)
batch_mode = "batch_size" in cfg
batch_size = cfg.get("batch_size", 1)
continuous = cfg.get("continuous", False)
stream = None
native_batch_only = cfg.get("native_batch_only", False)
active_batch = None
prefill_only = cfg.get("prefill_only", False)
ple_device = cfg.get("ple_device", "cpu")
profile_prefill = cfg.get("profile_prefill", False)
use_flashinfer_swa = cfg.get("use_flashinfer_swa", False)
context = cfg.get("context", T512_CONTEXT) if experiment or prefill_only else T512_CONTEXT
mode = cfg.get("prefill_mode", "chunked" if cfg.get("chunked_prefill", True) else "single-pass")
controls = prefill_controls(mode, context)
chunked_prefill = controls["chunked_prefill"]
prefill_budget = cfg["prefill_chunk_tokens"]
source_format = cfg.get("source_format", "fp16")
if source_format not in {"fp16", "fp8"} or (source_format == "fp8" and not resident):
    raise ValueError("FP8 KV requires resident mode")
if resident:
    # Leave stdout exclusively for control replies, including when native code logs.
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
os.environ.update(TLLM_WORKER_USE_SINGLE_PROCESS="1", TRTLLM_SKIP_KV_CACHE_ESTIMATION="1",
                  TRT_LLM_DISABLE_LOAD_WEIGHTS_IN_PARALLEL="1", PYTORCH_ALLOC_CONF="expandable_segments:True")
status = {
    "stage": "begin", "backend": "VANILLA", "profile": "sm86-sm89", "model_dir": model_dir,
    "kv_cache_dtype": source_format, "fp8_scale": 1.0 if source_format == "fp8" else None, "attention_implementation": T512_ATTENTION,
    "max_num_tokens": prefill_budget, "context": context, "chunked_prefill": chunked_prefill, "prefill_mode": mode,
    "cache_prefill_masks": True, "skip_multitoken_finite_check": True,
    "single_token_attention": "Math SDPA", "rmsnorm": "fused Triton FP16", "gelu": "PyTorch tanh",
}
if batch_mode:
    status["max_batch_size"] = batch_size
if use_flashinfer_swa:
    status["attention_implementation"] += " with FlashInfer FA2 for local prefill"


def write(name, value):
    save_json(outdir / name, value)


def progress(case, stage, **detail):
    if not cfg.get("trace_progress"):
        return
    state = {"id": case["id"], "length": case["length"], "stage": stage, "unix_time": time.time(), **detail}
    write("request_progress.json", state)
    print(f"[TRT progress] {json.dumps(state)}", flush=True, file=sys.stderr)


def watch_kv_admission(manager_type, get_active):
    """Report the first V2 allocation refusal for each phase and chunk."""
    originals = {}
    seen = set()

    def wrap(original, name):
        def traced(manager, request, *args, **kwargs):
            accepted = original(manager, request, *args, **kwargs)
            active = get_active()
            if not accepted and active is not None:
                case, _, _, record = active
                position = int(request.context_current_position)
                key = case["id"], name, position
                if key not in seen:
                    seen.add(key)
                    requested = args[0] if args else kwargs.get("num_tokens")
                    cache = manager.kv_cache_map.get(request.py_request_id)
                    progress(case, "kv_admission_refused", operation=name, processed=record["processed"],
                             next_position=position, next_chunk_tokens=requested,
                             request_capacity=cache.capacity if cache is not None else None,
                             effective_context=manager.max_seq_len)
            return accepted
        return traced

    for name in ("prepare_context", "resize_context"):
        original = getattr(manager_type, name, None)
        if original is not None:
            originals[name] = original
            setattr(manager_type, name, wrap(original, name))
    return originals


write("run_status.json", status)
try:
    import torch
    from transformers import AutoTokenizer
    from tensorrt_llm import LLM, SamplingParams
    from tensorrt_llm.llmapi import KvCacheConfig, SchedulerConfig
    from tensorrt_llm._torch.pyexecutor.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.models import modeling_gemma4 as gm
    from tensorrt_llm.quantization import QuantAlgo

    from . import v2_sdpa_bridge as bridge
    from .t512_rmsnorm import FusedRMSNorm
    from .resident_layout import SOURCE_TYPES, TARGET_FORMATS, open_receive_plan, open_receive_plans, plan_page_writes, prompt_ids
    from .experiment_transfer import destination_hash, transfer

    if batch_mode and not (resident and experiment and chunked_prefill and source_format == "fp16"
                           and (1 <= batch_size <= 64 if continuous else batch_size in BATCH_SIZES)):
        raise ValueError("Batch mode requires the resident chunked FP16 experiment")
    if native_batch_only and not batch_mode:
        raise ValueError("Native batch only requires batch mode")
    if ((continuous and not T512_CHUNK_TOKENS <= prefill_budget <= T512_CHUNK_TOKENS * batch_size)
            or (not continuous and prefill_budget != controls["prefill_chunk_tokens"] * batch_size)) or any(
        case["length"] + 1 > context for case in cfg["cases"]
    ):
        raise RuntimeError("The TRT request plan does not fit the T512 context or chunk budget")
    if prefill_only and (resident or experiment):
        raise ValueError("Standalone prefill cannot share a worker with the resident experiments")
    if ple_device not in ("cpu", "cuda") or ((ple_device == "cuda" or profile_prefill) and not prefill_only):
        raise ValueError("GPU PLE and prefill profiling require the standalone TRT worker")
    if use_flashinfer_swa and not (prefill_only and source_format == "fp16"):
        raise ValueError("The FlashInfer SWA experiment requires standalone FP16 prefill")
    device = torch.cuda.get_device_properties(0)
    status.update(gpu=device.name, sm=list(torch.cuda.get_device_capability()), torch=str(torch.__version__))
    if torch.cuda.get_device_capability() not in SUPPORTED_SMS:
        raise RuntimeError("Expected SM86 or SM89")

    config = ModelConfig.from_pretrained(model_dir, trust_remote_code=False)
    txt = config.pretrained_config
    if experiment and context > txt.max_position_embeddings:
        raise RuntimeError("TRT context exceeds the checkpoint's position budget")
    quant_algo = config.quant_config.quant_algo
    kv_quant_algo = config.quant_config.kv_cache_quant_algo
    status.update(model_quant_algo=str(quant_algo), checkpoint_kv_quant_algo=str(kv_quant_algo))
    if quant_algo != QuantAlgo.W8A16 or kv_quant_algo is not None:
        raise RuntimeError("T512 requires Gemma4 ModelOpt W8A16 weights with unquantized FP16 KV")
    count = int(txt.num_hidden_layers)
    writer_count = count - int(txt.num_kv_shared_layers)
    layers = list(txt.layer_types)
    if (txt.model_type, count, writer_count, int(txt.sliding_window)) != ("gemma4_text", 42, 24, SWA_WINDOW):
        raise RuntimeError("The checkpoint does not match Gemma4 E4B's 24-writer, 512-token SWA geometry")
    if use_flashinfer_swa and txt.head_dim != 256:
        raise RuntimeError("The FlashInfer SWA experiment expects local head_dim=256")
    if tuple(i for i, name in enumerate(layers[:writer_count]) if name == "full_attention") != GLOBAL:
        raise RuntimeError(f"Unexpected Gemma4 attention layer order: {layers}")
    status.update(model_type=txt.model_type, num_layers=count, num_kv_writers=writer_count,
                  layer_types=layers, sliding_window=SWA_WINDOW)

    ple_cls = gm.Gemma4TextScaledWordEmbedding
    ple_hash = hashlib.sha256(Path(inspect.getfile(ple_cls)).read_bytes()).hexdigest()
    if (PLE_TAG not in inspect.getsource(ple_cls)
            or ple_hash != os.environ.get("TRTLLM_PLE_LOADER_PATCH_SHA256")):
        raise RuntimeError("The verified T512 CPU PLE patch is missing. Run the environment preparation.")
    status["ple"] = {"device": ple_device, "base_patch_tag": PLE_TAG, "base_patch_sha256": ple_hash}
    if ple_device == "cuda":
        use_gpu_ple(ple_cls, torch.inference_mode)
    else:
        status["ple_cpu_offload"] = {"tag": PLE_TAG, "sha256": ple_hash}

    gm.IS_FLASHINFER_AVAILABLE = False  # PyTorch GELU, as in T512.
    # Use the same Torch RMSNorm reference as T512 for the probe and
    # ineligible calls. The eligible path below runs the fused Triton kernel.
    sys.modules[gm.RMSNorm.__module__].IS_FLASHINFER_AVAILABLE = False
    bridge.install(use_fresh_kv=mode == "direct-kv", use_flashinfer_swa=use_flashinfer_swa)
    raw = json.loads((Path(model_dir) / "config.json").read_text())
    text_config = raw.get("text_config") or raw
    norm = FusedRMSNorm(gm, text_config)
    status["stage"] = "kernel_probes"
    write("run_status.json", status)
    prompt_lengths = None
    if batch_mode or prefill_only or cfg.get("probe_planned_lengths") or context < T512_CONTEXT:
        prompt_lengths = {case["length"] for case in cfg["cases"]}
        if cfg.get("warm_ids"):
            prompt_lengths.add(len(cfg["warm_ids"]))
        prompt_lengths = sorted(prompt_lengths)
    probe_budget = T512_CHUNK_TOKENS if batch_mode else prefill_budget
    bridge.probe_efficient(text_config, probe_budget, lambda result: write("efficient_probe.json", result),
                           prompt_lengths=prompt_lengths, use_flashinfer_swa=use_flashinfer_swa)
    norm.probe(lambda result: write("rmsnorm_probe.json", result))
    norm.install()
    print("Prefill attention and fused Triton RMSNorm probes passed", flush=True)

    status["stage"] = "model_loading"
    pool_tokens = cfg.get("kv_pool_tokens") if resident else None
    status.update(kv_pool_tokens_requested=pool_tokens, kv_pool_free_fraction=cfg["kv_pool_fraction"])
    write("run_status.json", status)
    print(f"Loading TRT with a {prefill_budget}-token budget, chunked prefill={chunked_prefill} and PLE={ple_device}",
          model_dir, flush=True)
    t0 = time.perf_counter()
    source_dtype = torch.float8_e4m3fn if source_format == "fp8" else torch.float16
    scheduler = {}
    capacity = {}
    if batch_mode:
        from tensorrt_llm._torch.pyexecutor._util import KvCacheCreator
        from tensorrt_llm._torch.pyexecutor.executor_request_queue import ExecutorRequestQueue
        from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler

        from .batch_scheduler import install_batch_cache_history, install_batch_geometry

        on_cache = None
        if continuous:
            from .stream_trt import StreamTRT, cache_capacity
            on_cache = lambda manager: capacity.update(cache_capacity(manager))
        status["batch_scheduler"] = install_batch_geometry(KvCacheCreator, KVCacheV2Scheduler, T512_CHUNK_TOKENS,
                                                          cache_ready=on_cache)
        install_batch_cache_history(KVCacheManagerV2, KVCacheV2Scheduler,
                                    lambda: active_batch is not None or stream is not None)
        status["batch_scheduler"]["trim_sliding_window_between_chunks"] = True
        fetch_requests = ExecutorRequestQueue.get_from_request_queue

        def fetch_batch(self, timeout=None):
            requests = fetch_requests(self, timeout)
            current = active_batch
            if requests and current is not None:
                tracker = current[0]
                if tracker.queue_arrivals is None:
                    # Only wait while assembling the initial benchmark cohort.
                    # The global timeout also waits on empty decode iterations.
                    deadline = time.monotonic() + 5
                    while len(requests) < len(tracker.prompts):
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            break
                        requests.extend(fetch_requests(self, timedelta(seconds=remaining)))
                    tracker.queue_arrivals = len(requests)
            return requests

        if not continuous:
            ExecutorRequestQueue.get_from_request_queue = fetch_batch
        scheduler = {
            "scheduler_config": SchedulerConfig(capacity_scheduler_policy="MAX_UTILIZATION"),
            "batch_wait_timeout_ms": 0,
        }
        status["max_context_tokens_per_request"] = T512_CHUNK_TOKENS
    llm = LLM(
        model=model_dir, backend="pytorch", dtype="float16", tensor_parallel_size=1,
        max_batch_size=batch_size, max_seq_len=context, max_num_tokens=prefill_budget,
        enable_chunked_prefill=chunked_prefill,
        kv_cache_config=KvCacheConfig(
            use_kv_cache_manager_v2=True, enable_block_reuse=False, host_cache_size=0,
            free_gpu_memory_fraction=cfg["kv_pool_fraction"],
            # V2 computes a byte quota from free_gpu_memory_fraction. A token
            # cap is a separate constraint and is useful for explicit A/B runs.
            max_tokens=pool_tokens,
            dtype="fp8" if source_format == "fp8" else "auto",
        ),
        attn_backend="VANILLA", cuda_graph_config=None, torch_compile_config=None,
        disable_overlap_scheduler=True, sampler_type="TorchSampler", trust_remote_code=False,
        return_perf_metrics=True,
        **scheduler,
    )
    if batch_mode:
        print(f"TRT batch scheduler: {status['batch_scheduler']}", flush=True)
    status.update(load_s=round(time.perf_counter() - t0, 3), stage="loaded")
    write("run_status.json", status)
    print("Model loaded in", status["load_s"], "s", flush=True)

    from .kv_device import Device
    if not prefill_only and not native_batch_only:
        dev = Device(cfg["bridge"])
        if dev.uuid != cfg["uuid"]:
            raise RuntimeError("TRT-LLM selected the wrong CUDA device")
        status["cuda"] = dev.versions
    status.update(kv_host_cache_size=0, capture_count=len(cfg["cases"]))
    write("run_status.json", status)
    token = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    warm_topics = ["Синий поезд на рассвете", "Керамика и свет", "Зимний сад и ворон"]
    topic = Random(cfg["warm_seed"]).choice(warm_topics)
    warm = token.apply_chat_template(
        [{"role": "user", "content": f"Придумай абзац рассказа на тему {topic}."}],
        tokenize=False, add_generation_prompt=True,
    )
    warm_ids = cfg.get("warm_ids") or token.encode(warm, add_special_tokens=False)
    write("warm_prompt.json", {"token_ids": warm_ids, "text": topic})
    before_warmup = norm.calls
    fa2_before_warmup = bridge.FLASHINFER_SWA_CALLS
    llm.generate(warm_ids, SamplingParams(max_tokens=cfg.get("warm_steps", 1) + 1, temperature=0, ignore_eos=True), use_tqdm=False)
    status["rmsnorm_warmup_calls"] = norm.calls - before_warmup
    if status["rmsnorm_warmup_calls"] == 0:
        raise RuntimeError("The T512 model did not use fused RMSNorm during the warmup")
    if use_flashinfer_swa:
        calls = bridge.FLASHINFER_SWA_CALLS - fa2_before_warmup
        if not calls:
            raise RuntimeError("The model did not use FlashInfer FA2 during the warmup")
        status["flashinfer_swa_warmup_calls"] = calls
    status["stage"] = "capture"
    write("run_status.json", status)
    original_forward = gm.Gemma4ForCausalLM.forward
    if batch_mode:
        from tensorrt_llm._torch.pyexecutor.model_engine import PyTorchModelEngine

        original_prepare_inputs = PyTorchModelEngine._prepare_inputs

        def prepare_batch_inputs(self, scheduled_requests, *args, **kwargs):
            inputs, gather_ids = original_prepare_inputs(self, scheduled_requests, *args, **kwargs)
            if stream is not None or (active_batch is not None and active_batch[0].prune_tail):
                requests = scheduled_requests.context_requests
                metadata = inputs["attn_metadata"]
                if list(metadata.request_ids[:metadata.num_contexts]) != [r.py_request_id for r in requests]:
                    raise RuntimeError("TRT context request order differs from the prepared token order")
                metadata.kv_bridge_final_context = tuple(r.is_last_context_chunk for r in requests)
                if stream is not None and not native_batch_only:
                    metadata.kv_bridge_stream_context = tuple(requests)
            return inputs, gather_ids

        PyTorchModelEngine._prepare_inputs = prepare_batch_inputs
    shared_sources = {}

    def check_model_layout(model):
        ple_weight = model.embed_tokens_per_layer.weight
        if ple_weight.device.type != ple_device:
            raise RuntimeError(f"Expected PLE weights on {ple_device}, found {ple_weight.device}")
        status["ple"]["runtime_weight_device"] = str(ple_weight.device)
        status["ple"]["weight_mib"] = ple_weight.numel() * ple_weight.element_size() / 1024**2
        if len(model.layers) != count:
            raise RuntimeError("Unexpected Gemma4 runtime layer count")
        sources = {}
        for idx, layer in enumerate(model.layers):
            source_idx = int(layer.self_attn.attn.layer_idx)
            if idx < writer_count:
                if layer.is_kv_shared_layer or source_idx != idx:
                    raise RuntimeError(f"Unexpected KV writer mapping: {idx} -> {source_idx}")
            else:
                if (not layer.is_kv_shared_layer or not 0 <= source_idx < writer_count
                        or layers[idx] != layers[source_idx]):
                    raise RuntimeError(f"Unexpected shared KV mapping: {idx} -> {source_idx}")
                sources[str(idx)] = source_idx
        if ple_device == "cpu":
            status["ple_cpu_offload"]["runtime_weight_device"] = "cpu"
        status["layer_to_source"] = sources
        return sources

    def capture_pages(meta, destination, n, range_name, case, *, request_id=None, batch_copies=None):
        offsets, fp16_bytes = export_layout(n)
        elem_size = 1 if source_format == "fp8" else 2
        payload_bytes = fp16_bytes // 2 * elem_size
        manager = getattr(meta, "kv_cache_manager", None)
        reqs = getattr(meta, "request_ids", None)
        if not isinstance(manager, KVCacheManagerV2) or reqs is None:
            raise RuntimeError("Expected active KVCacheManagerV2 requests")
        if request_id is None:
            if len(reqs) != 1:
                raise RuntimeError("Expected one active KVCacheManagerV2 request")
            request_id = reqs[0]
        elif request_id not in reqs:
            raise RuntimeError("The requested KV pages are no longer live")
        page_size = int(manager.tokens_per_block)
        sections = []
        pages = {}
        entries = []
        for layer in range(writer_count):
            buf = manager.get_buffers(layer, kv_layout="NHD")
            expected = (2, page_size, 2, row_bytes(layer) // 4)
            if (buf is None or buf.device != torch.device("cuda:0") or buf.dtype != source_dtype
                    or tuple(buf.shape[1:]) != expected):
                raise RuntimeError(f"Layer {layer}: expected CUDA {source_dtype} NHD pages with shape [*, {expected}]")
            start = position_start(layer, n)
            page_ids = manager.get_batch_cache_indices([request_id], layer_idx=layer)[0]
            spans = page_spans(page_ids, start, n, page_size, buf.shape[0], layer)
            for page, page_start, first_pos, count in spans:
                for kind_index, kind in enumerate(KINDS):
                    view = buf[page, kind_index, page_start:page_start + count]
                    if not view.is_contiguous():
                        raise RuntimeError(f"Layer {layer}: NHD page rows are not contiguous")
                    width = row_bytes(layer)
                    if resident:
                        pages.setdefault((layer, kind_index), []).append((first_pos, count, view.data_ptr(), elem_size))
                    else:
                        sections.append((destination + offsets[layer, kind] + (first_pos - start) * width,
                                         view.data_ptr(), count * width))
            entries.append({"layer": layer, "attention_type": layers[layer],
                            "positions_start": start, "positions_count": n - start,
                            "page_ids": [pid for pid, _, _, _ in spans], "physical_view_shape": list(buf.shape)})
        if batch_copies is not None:
            commands = plan_page_writes(destination, pages, n)
            if any(dtype != SOURCE_TYPES["fp16"] or count * 2 != size for _, _, count, size, dtype in commands):
                raise RuntimeError("Expected direct FP16 copies for batch transfer")
            batch_copies.extend((dst, src, size) for dst, src, _, size, _ in commands)
            return
        if experiment:
            timings = {}
            for route in case["routes"]:
                torch.cuda.nvtx.range_push(f"kv_experiment_convert/{case['id']}/{route}")
                try:
                    timing = transfer(dev, Path(cfg["control"]), destination, pages, n, case["pair"],
                                      SOURCE_TYPES[source_format], elem_size, route)
                finally:
                    torch.cuda.nvtx.range_pop()
                if case.get("verify_bytes"):
                    torch.cuda.nvtx.range_push("kv_experiment_diagnostic")
                    try:
                        timing["destination_sha256"] = destination_hash(dev, destination)
                    finally:
                        torch.cuda.nvtx.range_pop()
                timings[route] = timing
            if case.get("verify_pages"):
                for layer, entry in enumerate(entries):
                    ids = manager.get_batch_cache_indices([request_id], layer_idx=layer)[0]
                    spans = page_spans(ids, position_start(layer, n), n, page_size,
                                       entry["physical_view_shape"][0], layer)
                    if [pid for pid, *_ in spans] != entry["page_ids"]:
                        raise RuntimeError("Source TRT page table changed during synchronized transfer")
            return {"runtime_kv_dtype": str(source_dtype), "layout_used": "NHD", "layers": entries,
                    "tokens_per_block": page_size, "source_pages_revalidated": bool(case.get("verify_pages")),
                    "routes": timings}
        export_time = {}
        copies = kernels = 0
        target_bytes = payload_bytes
        if resident:
            commands = plan_page_writes(destination, pages, n)
            src_type = SOURCE_TYPES[source_format]
            target_bytes = 0
            with dev.live_phase(range_name, export_time) as place:
                for dst, src, values, size, dst_type in commands:
                    place(dst, src, values, size, src_type, dst_type)
                    copies += src_type == dst_type
                    kernels += src_type != dst_type
                    target_bytes += size
        else:
            with dev.phase(range_name, export_time) as copy:
                for dst, src, size in sections:
                    copy(dst, src, size)
            copies = len(sections)
        return {"manager_type": type(manager).__name__, "layout_used": "NHD", "runtime_kv_dtype": str(source_dtype),
                "n_valid_tokens": n, "layers": entries, "tokens_per_block": page_size,
                "layer_to_source": shared_sources,
                "export": {**export_time, "bytes": payload_bytes, "target_bytes": target_bytes,
                           "d2d_copies": copies, "conversion_kernels": kernels}}


    active = None
    def stream_forward(self, *args, **kwargs):
        if stream is None:
            return original_forward(self, *args, **kwargs)
        meta = kwargs.get("attn_metadata", args[0] if args else None)
        contexts = int(meta.num_contexts)
        lengths = [int(n) for n in meta.seq_lens]
        if not shared_sources:
            shared_sources.update(check_model_layout(self.model))
        if not native_batch_only:
            logits = write_prompt_kv(self, writer_count, torch.float32, *args, **kwargs)

            def collect(req_id, length, destination, copies):
                capture_pages(meta, destination, length, "", None, request_id=req_id, batch_copies=copies)

            stream.place(meta.kv_bridge_stream_context, collect, torch.cuda.current_stream().synchronize)
        elif contexts:
            if any(n != 1 for n in lengths[contexts:]):
                raise RuntimeError("Continuous pruned TRT requires one token per decode sequence")
            slots, rows = tail_rows(lengths, meta.kv_bridge_final_context, contexts)
            logits = (prune_shared_forward(self, writer_count, torch, slots, rows, *args, **kwargs)
                      if len(rows) < sum(lengths) else original_forward(self, *args, **kwargs))
        else:
            logits = original_forward(self, *args, **kwargs)
        stream.emit("step", contexts=contexts, decode=int(meta.num_generations))
        return logits

    def timed_batch_forward(self, *args, **kwargs):
        if active_batch is None:
            return original_forward(self, *args, **kwargs)
        tracker, destinations, transfers, decode_events, before, writer_only, verify_kv = active_batch
        meta = kwargs.get("attn_metadata", args[0] if args else None)
        tracker.max_decode_batch = max(tracker.max_decode_batch, meta.num_generations)
        contexts = int(meta.num_contexts)
        if writer_only and (not contexts or meta.num_generations):
            raise RuntimeError("KV-only TRT unexpectedly scheduled decode")
        if not contexts:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            logits = original_forward(self, *args, **kwargs)
            end.record()
            decode_events.append((start, end, int(meta.num_generations)))
            return logits
        if not shared_sources:
            shared_sources.update(check_model_layout(self.model))
        ids = kwargs.get("input_ids", args[1] if len(args) > 1 else None)
        positions = kwargs.get("position_ids", args[2] if len(args) > 2 else None)
        lengths = [int(n) for n in meta.seq_lens[:contexts]]
        if max(lengths) > T512_CHUNK_TOKENS:
            raise RuntimeError(f"TRT V2 exceeded the per-request chunk limit: {lengths}")
        if not tracker.forwards:
            manager = meta.kv_cache_manager
            pool = manager.get_kv_cache_stats()
            tracker.kv_pool = {"max_blocks": int(pool.max_num_blocks),
                               "free_blocks": int(pool.free_num_blocks),
                               "free_blocks_by_window": dict(pool.num_free_blocks_per_window_size),
                               "tokens_per_block": int(pool.tokens_per_block),
                               "allocated_bytes": int(pool.allocated_bytes)}
        token_count = sum(lengths)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        if not tracker.forwards:
            tracker.first_context_ms = (time.perf_counter() - before) * 1000
        start.record()
        kept = None
        if writer_only:
            logits = write_prompt_kv(self, writer_count, torch.float32, *args, **kwargs)
        elif tracker.prune_tail:
            input_lengths = [int(n) for n in meta.seq_lens]
            if any(n != 1 for n in input_lengths[contexts:]):
                raise RuntimeError("Pruned Gemma4 does not support multi-token decode steps")
            slots, rows = tail_rows(input_lengths, meta.kv_bridge_final_context, contexts)
            kept = len(rows)
            if kept < sum(input_lengths):
                logits = prune_shared_forward(self, writer_count, torch, slots, rows, *args, **kwargs)
            else:
                logits = original_forward(self, *args, **kwargs)
        else:
            logits = original_forward(self, *args, **kwargs)
        end.record()
        end.synchronize()
        ready_ms = (time.perf_counter() - before) * 1000
        completed = tracker.observe_context(
            list(meta.request_ids[:contexts]), lengths, ids.flatten()[:token_count].tolist(),
            positions.flatten()[:token_count].tolist(), start.elapsed_time(end), ready_ms)
        if kept is not None:
            tracker.forwards[-1].update(shared_tail_rows=kept, shared_tail_full_rows=sum(input_lengths))
        if destinations is not None and completed:
            begin_transfer = time.perf_counter()
            copies = []
            for slot, request_id in completed:
                capture_pages(meta, destinations[slot], len(tracker.prompts[slot]), "", None,
                              request_id=request_id, batch_copies=copies)
            stats = {"slots": [slot for slot, _ in completed],
                     "payload_bytes": sum(size for _, _, size in copies), "d2d_copies": len(copies)}
            with dev.phase("kv_batch_handoff", stats) as copy:
                for dst, src, size in copies:
                    copy(dst, src, size)
            stats["handoff_ms"] = (time.perf_counter() - begin_transfer) * 1000
            if verify_kv:
                stats["kv_sha256"] = [destination_hash(dev, destinations[slot]) for slot, _ in completed]
            transfers.append(stats)
        return logits

    def run_batch(case, destinations=None, *, prefix=False, writer_only=False, prune_tail=False):
        global active_batch
        prompts = batch_prompts(case["lengths"], case["variant"])
        if prefix:
            prompts = [prompt[:-1] for prompt in prompts]
        steps = 1 if destinations is not None else case["steps"]
        if not 1 <= len(prompts) <= batch_size or max(map(len, prompts)) + steps > context:
            raise ValueError("TRT batch exceeds the configured limits")
        tracker, transfers = BatchTracker(prompts), []
        tracker.prune_tail = prune_tail
        decode_events = []
        before = time.perf_counter()
        active_batch = (tracker, destinations, transfers, decode_events, before, writer_only, case.get("verify_kv", False))
        faulthandler.dump_traceback_later(30)
        try:
            output = llm.generate(prompts, SamplingParams(max_tokens=steps, temperature=0, ignore_eos=True,
                                                          detokenize=False), use_tqdm=False)
        finally:
            faulthandler.cancel_dump_traceback_later()
            active_batch = None
        elapsed_ms = (time.perf_counter() - before) * 1000
        tokens, first_times = [], []
        for expected, item in zip(prompts, output, strict=True):
            sample = item.outputs[0]
            if list(item.prompt_token_ids) != expected or len(sample.token_ids) != steps:
                raise RuntimeError("TRT batch returned unexpected prompt IDs or output length")
            # Prefix modes generate their first user-visible token in llama.cpp.
            if prefix:
                continue
            tokens.append(list(sample.token_ids))
            metrics = getattr(sample, "request_perf_metrics", None)
            timings = getattr(metrics, "timing_metrics", None)
            ttft = (timings.first_token_time - timings.arrival_time).total_seconds() * 1000 if timings else None
            first_times.append(ttft if ttft and ttft > 0 else None)
        report = tracker.report()
        for _, end, _ in decode_events:
            end.synchronize()
        if destinations is not None and sorted(slot for item in transfers for slot in item["slots"]) != list(range(len(prompts))):
            raise RuntimeError("Not all TRT batch slots were transferred once")
        layer_stats = {"trt_layers_per_forward": writer_count if writer_only else count}
        if prune_tail:
            layer_stats = {"trt_writer_layers": writer_count}
            layer_stats.update({name: sum(frame[name] for frame in tracker.forwards)
                                for name in ("shared_tail_rows", "shared_tail_full_rows")})
        return {**report, **layer_stats, "engine_total_ms": elapsed_ms, "output_tokens": tokens, "first_tokens_ms": first_times,
                "trt_prompt_tokens": sum(map(len, prompts)),
                "trt_internal_tokens_per_request": steps if prefix else 0,
                "decode_only_cuda_ms": sum(start.elapsed_time(end) for start, end, _ in decode_events),
                "decode_only_tokens": sum(count for _, _, count in decode_events),
                "transfers": transfers}

    def timed_forward(self, *args, **kwargs):
        case, ids, destination, record = active
        if record.get("prefill_done"):
            return original_forward(self, *args, **kwargs)
        meta = kwargs.get("attn_metadata", args[0] if args else None)
        actual_ids = kwargs.get("input_ids", args[1] if len(args) > 1 else None)
        positions = kwargs.get("position_ids", args[2] if len(args) > 2 else None)
        begin = record["processed"]
        end_pos = begin + (actual_ids.numel() if actual_ids is not None else 0)
        if not shared_sources:
            shared_sources.update(check_model_layout(self.model))
            manager = meta.kv_cache_manager
            effective = getattr(manager, "max_seq_len", None)
            if effective is not None:
                status["effective_kv_context"] = int(effective)
                write("run_status.json", status)
        effective = status.get("effective_kv_context")
        steps = case["steps"] if experiment and destination is None else 1
        if effective is not None and len(ids) + steps > effective:
            raise RuntimeError(f"{case['id']}: requested {len(ids) + steps} tokens, "
                               f"but the TRT V2 pool reports a context limit of {effective}")
        if not begin < end_pos <= min(len(ids), begin + prefill_budget):
            raise RuntimeError(f"{case['id']}: unexpected prefill chunk {begin}:{end_pos}")
        if not chunked_prefill and (begin != 0 or end_pos != len(ids)):
            raise RuntimeError(f"{case['id']}: expected one forward for all {len(ids)} tokens")
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        progress(case, "prefill_chunk_forward", processed=begin, chunk_end=end_pos)
        prefill_start = time.perf_counter()
        torch.cuda.nvtx.range_push(f"trt_prefill/{case['id']}")
        try:
            start.record()
            if case.get("profile"):
                logits, profile = profile_forward(torch, self.model, original_forward, self, *args, **kwargs)
                record.setdefault("profile_chunks", []).append(profile)
            else:
                logits = original_forward(self, *args, **kwargs)
            end.record()
            progress(case, "prefill_chunk_cuda_sync", processed=begin, chunk_end=end_pos)
            torch.cuda.synchronize()
        finally:
            torch.cuda.nvtx.range_pop()
        wall_ms = (time.perf_counter() - prefill_start) * 1000
        gpu_ms = start.elapsed_time(end)
        if experiment:
            torch.cuda.nvtx.range_push("kv_experiment_metadata")
        try:
            if actual_ids.detach().reshape(-1).tolist() != ids[begin:end_pos]:
                raise RuntimeError("Token IDs seen by TRT differ from the expected chunk")
            if positions is None or positions.detach().reshape(-1).tolist() != list(range(begin, end_pos)):
                raise RuntimeError("TRT positions differ from the expected absolute chunk positions")
        finally:
            if experiment:
                torch.cuda.nvtx.range_pop()
        record["prefill_chunks"].append({"start": begin, "stop": end_pos, "wall_ms": wall_ms, "cuda_event_ms": gpu_ms})
        record["processed"] = end_pos
        progress(case, "prefill_chunk_finished", processed=end_pos)
        if end_pos == len(ids):
            record["prefill_done"] = True
            if destination is not None:
                progress(case, "placement_started", processed=end_pos)
                record["snapshot"] = capture_pages(
                    meta, destination, len(ids), f"{'kv_live_place' if resident else 'kv_trt_export'}/{case['id']}", case)
                progress(case, "placement_finished", processed=end_pos)
        return logits

    def prefill(case, destination):
        global active
        ids = prompt_ids(case["length"], case.get("variant", 0))
        record = {**case, "prompt_ids": ids, "processed": 0, "prefill_chunks": [], "prefill_mode": mode}
        active = (case, ids, destination, record)
        progress(case, "generate_submitted", processed=0)
        before = time.perf_counter()
        if experiment:
            steps = case["steps"] if destination is None else 1
            if len(ids) + steps > context:
                raise ValueError("Request plus generated tokens exceeds TRT context")
            result = llm.generate_async(ids, SamplingParams(max_tokens=steps, temperature=0, ignore_eos=True,
                                                           detokenize=False),
                                        streaming=True)
            first = None
            last = None
            for update in result:
                if update.outputs and update.outputs[0].token_ids:
                    tokens = update.outputs[0].token_ids
                    if first is None:
                        first = time.perf_counter()
                        print(f"FIRST {int(tokens[0])}", flush=True, file=protocol)
                    if last is None and len(tokens) == steps:
                        last = time.perf_counter()
                        if destination is None:
                            print("GENERATED", flush=True, file=protocol)
            if first is None or last is None:
                raise RuntimeError("TRT did not stream the expected number of tokens")
            finished = last
        else:
            steps = 1
            result = llm.generate(ids, SamplingParams(max_tokens=1, temperature=0, detokenize=not prefill_only),
                                  use_tqdm=False)
            first = finished = time.perf_counter()
        record["request_first_token_wall_ms"] = (first - before) * 1000
        record["request_total_wall_ms"] = (finished - before) * 1000
        record["request_decode_wall_ms"] = (finished - first) * 1000
        output = result.outputs[0]
        if (not record.get("prefill_done") or (destination is not None and "snapshot" not in record)
                or len(output.token_ids) != steps or list(result.prompt_token_ids) != ids):
            raise RuntimeError(f"{case['id']}: incomplete or inconsistent TRT request")
        record.update(first_token=int(output.token_ids[0]), first_token_text=output.text,
                      output_tokens=list(map(int, output.token_ids)),
                      prefill_model_wall_ms=sum(x["wall_ms"] for x in record["prefill_chunks"]),
                      prefill_cuda_event_ms=sum(x["cuda_event_ms"] for x in record["prefill_chunks"]))
        progress(case, "generation_finished", processed=record["processed"])
        active = None
        return record

    admission_hooks = watch_kv_admission(KVCacheManagerV2, lambda: active) if cfg.get("trace_progress") else {}
    gm.Gemma4ForCausalLM.forward = stream_forward if continuous else (timed_batch_forward if batch_mode else timed_forward)
    try:
        if prefill_only:
            lengths = sorted({case["length"] for case in cfg["cases"]})
            if profile_prefill or cfg.get("warm_planned_lengths"):
                for length in lengths:
                    print(f"Warming {length} tokens", flush=True)
                    prefill({"id": f"warm-{length}", "length": length}, None)
                free, total = torch.cuda.mem_get_info()
                status["memory_after_warmup_mib"] = {"free": free / 1024**2, "total": total / 1024**2}
                write("run_status.json", status)
            records = []
            for case in cfg["cases"]:
                torch.cuda.reset_peak_memory_stats()
                result = prefill(case, None)
                result["torch_peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 1024**2
                result["torch_peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 1024**2
                records.append(result)
                write("prefill_captures.json", records)
                chunks = [chunk["stop"] - chunk["start"] for chunk in result["prefill_chunks"]]
                print(f"{case['id']}: {chunks}, forward {result['prefill_cuda_event_ms']:.2f} ms, "
                      f"first token {result['request_first_token_wall_ms']:.2f} ms", flush=True)
            if profile_prefill:
                profiles = []
                for length in lengths:
                    print(f"PLE {ple_device}: profiling {length} tokens", flush=True)
                    try:
                        record = prefill({"id": f"profile-{length}", "length": length, "profile": True}, None)
                        profiles.append(summarize_profile(length, record["profile_chunks"]))
                    except Exception as exc:
                        profiles.append({"length": length, "error": str(exc)})
                        print(f"Profile failed after measurements: {exc}", flush=True)
                        write("prefill_profile.json", profiles)
                        break
                    write("prefill_profile.json", profiles)
        elif continuous:
            controller = StreamTRT(llm, SamplingParams, protocol, Path(cfg["control"]), batch_size,
                                   dev=None if native_batch_only else dev, isolated=cfg.get("isolated", False))
            if not capacity:
                raise RuntimeError("Missing continuous TRT cache geometry")
            with controller as stream:
                print("READY " + json.dumps(capacity, separators=(",", ":")), flush=True, file=protocol)
                for line in sys.stdin:
                    verb, *values = line.split()
                    if verb == "QUIT":
                        break
                    if verb != "CONT_SUBMIT" or len(values) != 4:
                        raise ValueError(f"Invalid continuous TRT command: {line}")
                    stream.submit(*map(int, values))
            stream = None
        elif resident:
            if not batch_mode:
                dev.call("load_quant", os.fsencode(cfg["cubin"]))
            control = Path(cfg["control"])
            print("READY", flush=True, file=protocol)
            for line in sys.stdin:
                command = line.strip()
                if command == "QUIT":
                    break
                if batch_mode:
                    if command not in ("BATCH_NATIVE", "BATCH_NATIVE_PRUNED",
                                       "BATCH_PREFILL", "BATCH_PREFILL_PREFIX", "BATCH_PREFILL_KV"):
                        raise ValueError(f"Unknown resident batch command: {command}")
                    case = json.loads((control / "batch_case.json").read_text())
                    print(f"[TRT batch] {command} lengths={case['lengths']}", flush=True)
                    if command.startswith("BATCH_PREFILL"):
                        if native_batch_only:
                            raise ValueError("KV transfer requires the resident llama.cpp worker")
                        prefix = command != "BATCH_PREFILL"
                        paths = [(control / f"slot-{slot}" / "receive.bin", n - int(prefix))
                                 for slot, n in enumerate(case["lengths"])]
                        start = time.perf_counter()
                        with open_receive_plans(dev, paths, TARGET_FORMATS["fp16"]) as destinations:
                            opened = (time.perf_counter() - start) * 1000
                            report = run_batch(case, destinations, prefix=prefix, writer_only=command == "BATCH_PREFILL_KV")
                            closing = time.perf_counter()
                        report["ipc_map_ms"] = opened + (time.perf_counter() - closing) * 1000
                    else:
                        report = run_batch(case, prune_tail=command == "BATCH_NATIVE_PRUNED")
                    write_path = control / "trt_batch.json"
                    save_json(write_path, report)
                    print("BATCH_DONE", flush=True, file=protocol)
                    continue
                if command not in (("PREFILL", "NATIVE") if experiment else ("PREFILL",)):
                    raise ValueError(f"Unknown resident TRT command: {command}")
                case = json.loads((control / "live_case.json").read_text())
                map_start = time.perf_counter()
                if command == "NATIVE":
                    result = prefill(case, None)
                else:
                    progress(case, "ipc_map_started", processed=0)
                    with open_receive_plan(dev, control / "receive.bin", case["length"], case["pair"]) as destinations:
                        map_ms = (time.perf_counter() - map_start) * 1000
                        result = prefill(case, destinations)
                        progress(case, "ipc_close_started", processed=result["processed"])
                        close_start = time.perf_counter()
                    result["ipc_map_wall_ms"] = map_ms + (time.perf_counter() - close_start) * 1000
                save_json(control / "trt_result.json", result)
                progress(case, "response_ready", processed=result["processed"])
                print("PLACED" if command == "PREFILL" else "DONE", flush=True, file=protocol)
        else:
            records = []
            with dev.opened(cfg["ipc_a"], cfg["uuid"]) as a:
                for case in cfg["cases"]:
                    if case["offset"] < 0 or case["offset"] + case["bytes"] > cfg["capacity"]:
                        raise ValueError("TRT arena slot is outside the allocation")
                    records.append(prefill(case, a + case["offset"]))
                    write("captures.json", records)
                    print(f"{case['id']}: full prefill, KV exported", flush=True)
    finally:
        gm.Gemma4ForCausalLM.forward = original_forward
        if batch_mode:
            PyTorchModelEngine._prepare_inputs = original_prepare_inputs
        for method, original in admission_hooks.items():
            setattr(KVCacheManagerV2, method, original)
    status.update(stage="finished", status="prefill_ok" if prefill_only else "cache_snapshot_ok",
                  mask_cache=bridge.mask_cache_stats(),
                  rmsnorm_fused_calls=norm.calls)
    write("run_status.json", status)
except BaseException as exc:
    status.update(status="failed", exception=type(exc).__name__, error=str(exc), traceback=traceback.format_exc())
    write("failure.json", status)
    print(status["traceback"], flush=True)
    raise
