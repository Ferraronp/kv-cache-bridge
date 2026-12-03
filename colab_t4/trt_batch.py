"""Capture live TensorRT-LLM T512 pages into the converter's CUDA IPC arena."""
import hashlib
import inspect
import json
import os
from pathlib import Path
from random import Random
import sys
import time
import traceback

from .config import SUPPORTED_SMS, T512_ATTENTION, T512_CHUNK_TOKENS, T512_CONTEXT
from .kv_layout import GLOBAL, KINDS, SWA_WINDOW, export_layout, page_spans, position_start, row_bytes, save_json
from .support.patch_ple import TAG as PLE_TAG

outdir = Path(sys.argv[1])
outdir.mkdir(parents=True, exist_ok=True)
model_dir = sys.argv[2]
cfg = json.loads(Path(sys.argv[3]).read_text())
os.environ.update(TLLM_WORKER_USE_SINGLE_PROCESS="1", TRTLLM_SKIP_KV_CACHE_ESTIMATION="1",
                  TRT_LLM_DISABLE_LOAD_WEIGHTS_IN_PARALLEL="1", PYTORCH_ALLOC_CONF="expandable_segments:True")
status = {
    "stage": "begin", "backend": "VANILLA", "profile": "sm86-sm89", "model_dir": model_dir,
    "kv_cache_dtype": "float16", "attention_implementation": T512_ATTENTION,
    "max_num_tokens": T512_CHUNK_TOKENS, "context": T512_CONTEXT, "chunked_prefill": True,
    "cache_prefill_masks": True, "skip_multitoken_finite_check": True,
    "single_token_attention": "Math SDPA", "rmsnorm": "fused Triton FP16", "gelu": "PyTorch tanh",
}


def write(name, value):
    save_json(outdir / name, value)


write("run_status.json", status)
try:
    import torch
    from transformers import AutoTokenizer
    from tensorrt_llm import LLM, SamplingParams
    from tensorrt_llm.llmapi import KvCacheConfig
    from tensorrt_llm._torch.pyexecutor.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.models import modeling_gemma4 as gm
    from tensorrt_llm.quantization import QuantAlgo

    from . import v2_sdpa_bridge as bridge
    from .t512_rmsnorm import FusedRMSNorm

    if cfg["prefill_chunk_tokens"] != T512_CHUNK_TOKENS or any(
        case["length"] + 1 > T512_CONTEXT for case in cfg["cases"]
    ):
        raise RuntimeError("The TRT request plan does not fit the T512 context or chunk budget")
    device = torch.cuda.get_device_properties(0)
    status.update(gpu=device.name, sm=list(torch.cuda.get_device_capability()), torch=str(torch.__version__))
    if torch.cuda.get_device_capability() not in SUPPORTED_SMS:
        raise RuntimeError("Expected SM86 or SM89")

    config = ModelConfig.from_pretrained(model_dir, trust_remote_code=False)
    txt = config.pretrained_config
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
    if tuple(i for i, name in enumerate(layers[:writer_count]) if name == "full_attention") != GLOBAL:
        raise RuntimeError(f"Unexpected Gemma4 attention layer order: {layers}")
    status.update(model_type=txt.model_type, num_layers=count, num_kv_writers=writer_count,
                  layer_types=layers, sliding_window=SWA_WINDOW)

    ple_cls = gm.Gemma4TextScaledWordEmbedding
    ple_hash = hashlib.sha256(Path(inspect.getfile(ple_cls)).read_bytes()).hexdigest()
    if (PLE_TAG not in inspect.getsource(ple_cls)
            or ple_hash != os.environ.get("TRTLLM_PLE_LOADER_PATCH_SHA256")):
        raise RuntimeError("The verified T512 CPU PLE patch is missing. Run the environment preparation.")
    status["ple_cpu_offload"] = {"tag": PLE_TAG, "sha256": ple_hash}

    gm.IS_FLASHINFER_AVAILABLE = False  # PyTorch GELU, as in T512.
    # Use the same Torch RMSNorm reference as T512 for the probe and
    # ineligible calls. The eligible path below runs the fused Triton kernel.
    sys.modules[gm.RMSNorm.__module__].IS_FLASHINFER_AVAILABLE = False
    bridge.install()
    raw = json.loads((Path(model_dir) / "config.json").read_text())
    text_config = raw.get("text_config") or raw
    norm = FusedRMSNorm(gm, text_config)
    status["stage"] = "kernel_probes"
    write("run_status.json", status)
    bridge.probe_efficient(text_config, T512_CHUNK_TOKENS, lambda result: write("efficient_probe.json", result))
    norm.probe(lambda result: write("rmsnorm_probe.json", result))
    norm.install()
    print("T512 Efficient SDPA and fused Triton RMSNorm probes passed", flush=True)

    status["stage"] = "model_loading"
    write("run_status.json", status)
    print("Loading T512", model_dir, flush=True)
    t0 = time.perf_counter()
    llm = LLM(
        model=model_dir, backend="pytorch", dtype="float16", tensor_parallel_size=1,
        max_batch_size=1, max_seq_len=T512_CONTEXT, max_num_tokens=T512_CHUNK_TOKENS,
        enable_chunked_prefill=True,
        kv_cache_config=KvCacheConfig(
            use_kv_cache_manager_v2=True, enable_block_reuse=False, host_cache_size=0,
            free_gpu_memory_fraction=cfg["kv_pool_fraction"], dtype="auto",
        ),
        attn_backend="VANILLA", cuda_graph_config=None, torch_compile_config=None,
        disable_overlap_scheduler=True, sampler_type="TorchSampler", trust_remote_code=False,
        return_perf_metrics=True,
    )
    status.update(load_s=round(time.perf_counter() - t0, 3), stage="loaded")
    write("run_status.json", status)
    print("Model loaded in", status["load_s"], "s", flush=True)

    from .gemma_ipc_prompt import SAVED_PROMPT_IDS
    from .kv_device import Device
    dev = Device(cfg["bridge"])
    if dev.uuid != cfg["uuid"]:
        raise RuntimeError("TRT-LLM selected the wrong CUDA device")
    status.update(cuda=dev.versions, kv_host_cache_size=0, capture_count=len(cfg["cases"]))
    write("run_status.json", status)
    token = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    warm_topics = ["Синий поезд на рассвете", "Керамика и свет", "Зимний сад и ворон"]
    topic = Random(cfg["warm_seed"]).choice(warm_topics)
    warm = token.apply_chat_template(
        [{"role": "user", "content": f"Придумай абзац рассказа на тему {topic}."}],
        tokenize=False, add_generation_prompt=True,
    )
    warm_ids = token.encode(warm, add_special_tokens=False)
    write("warm_prompt.json", {"token_ids": warm_ids, "text": topic})
    before_warmup = norm.calls
    llm.generate(warm_ids, SamplingParams(max_tokens=2, temperature=0, ignore_eos=True), use_tqdm=False)
    status["rmsnorm_warmup_calls"] = norm.calls - before_warmup
    if status["rmsnorm_warmup_calls"] == 0:
        raise RuntimeError("The T512 model did not use fused RMSNorm during the warmup")
    status["stage"] = "capture"
    write("run_status.json", status)
    original_forward = gm.Gemma4ForCausalLM.forward
    shared_sources = {}

    def prompt_ids(n):
        seed = SAVED_PROMPT_IDS
        body = seed[4:-5]
        extra = n - len(seed)
        if extra < 0:
            raise ValueError("Use a length of at least 82 tokens for this benchmark")
        return seed[:-5] + (body * (extra // len(body) + 1))[:extra] + seed[-5:]

    def check_model_layout(model):
        if model.embed_tokens_per_layer.weight.device.type != "cpu":
            raise RuntimeError("T512 PLE weights lost CPU residency")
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
        status["ple_cpu_offload"]["runtime_weight_device"] = "cpu"
        status["layer_to_source"] = sources
        return sources

    def capture_pages(meta, destination, n, range_name):
        offsets, payload_bytes = export_layout(n)
        manager = getattr(meta, "kv_cache_manager", None)
        reqs = getattr(meta, "request_ids", None)
        if not isinstance(manager, KVCacheManagerV2) or reqs is None or len(reqs) != 1:
            raise RuntimeError("Expected one active KVCacheManagerV2 request")
        page_size = int(manager.tokens_per_block)
        sections = []
        entries = []
        for layer in range(writer_count):
            buf = manager.get_buffers(layer, kv_layout="NHD")
            expected = (2, page_size, 2, row_bytes(layer) // 4)
            if (buf is None or buf.device != torch.device("cuda:0") or buf.dtype != torch.float16
                    or tuple(buf.shape[1:]) != expected):
                raise RuntimeError(f"Layer {layer}: expected CUDA FP16 NHD pages with shape [*, {expected}]")
            start = position_start(layer, n)
            page_ids = manager.get_batch_cache_indices([reqs[0]], layer_idx=layer)[0]
            spans = page_spans(page_ids, start, n, page_size, buf.shape[0], layer)
            for page, page_start, first_pos, count in spans:
                for kind_index, kind in enumerate(KINDS):
                    view = buf[page, kind_index, page_start:page_start + count]
                    if not view.is_contiguous():
                        raise RuntimeError(f"Layer {layer}: NHD page rows are not contiguous")
                    width = row_bytes(layer)
                    sections.append((destination + offsets[layer, kind] + (first_pos - start) * width,
                                     view.data_ptr(), count * width))
            entries.append({"layer": layer, "attention_type": layers[layer],
                            "positions_start": start, "positions_count": n - start,
                            "page_ids": [pid for pid, _, _, _ in spans], "physical_view_shape": list(buf.shape)})
        export_time = {}
        with dev.phase(range_name, export_time) as copy:
            for dst, src, size in sections:
                copy(dst, src, size)
        return {"manager_type": type(manager).__name__, "layout_used": "NHD", "runtime_kv_dtype": "torch.float16",
                "n_valid_tokens": n, "layers": entries, "tokens_per_block": page_size,
                "layer_to_source": shared_sources,
                "export": {**export_time, "bytes": payload_bytes, "d2d_copies": len(sections)}}


    active = None

    def timed_forward(self, *args, **kwargs):
        case, ids, destination, record = active
        if "snapshot" in record:
            return original_forward(self, *args, **kwargs)
        meta = kwargs.get("attn_metadata", args[0] if args else None)
        actual_ids = kwargs.get("input_ids", args[1] if len(args) > 1 else None)
        positions = kwargs.get("position_ids", args[2] if len(args) > 2 else None)
        begin = record["processed"]
        end_pos = begin + (actual_ids.numel() if actual_ids is not None else 0)
        if not shared_sources:
            shared_sources.update(check_model_layout(self.model))
        if not begin < end_pos <= min(len(ids), begin + T512_CHUNK_TOKENS):
            raise RuntimeError(f"{case['id']}: unexpected prefill chunk {begin}:{end_pos}")
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        prefill_start = time.perf_counter()
        torch.cuda.nvtx.range_push(f"trt_prefill/{case['id']}")
        try:
            start.record()
            logits = original_forward(self, *args, **kwargs)
            end.record()
            torch.cuda.synchronize()
        finally:
            torch.cuda.nvtx.range_pop()
        wall_ms = (time.perf_counter() - prefill_start) * 1000
        gpu_ms = start.elapsed_time(end)
        if actual_ids.detach().reshape(-1).tolist() != ids[begin:end_pos]:
            raise RuntimeError("Token IDs seen by TRT differ from the expected chunk")
        if positions is None or positions.detach().reshape(-1).tolist() != list(range(begin, end_pos)):
            raise RuntimeError("TRT positions differ from the expected absolute chunk positions")
        record["prefill_chunks"].append({"start": begin, "stop": end_pos, "wall_ms": wall_ms, "cuda_event_ms": gpu_ms})
        record["processed"] = end_pos
        if end_pos == len(ids):
            record["snapshot"] = capture_pages(meta, destination, len(ids), f"kv_trt_export/{case['id']}")
        return logits

    records = []
    with dev.opened(cfg["ipc_a"], cfg["uuid"]) as a:
        gm.Gemma4ForCausalLM.forward = timed_forward
        try:
            for case in cfg["cases"]:
                if case["offset"] < 0 or case["offset"] + case["bytes"] > cfg["capacity"]:
                    raise ValueError("TRT arena slot is outside the allocation")
                ids = prompt_ids(case["length"])
                record = {**case, "prompt_ids": ids, "processed": 0, "prefill_chunks": []}
                active = (case, ids, a + case["offset"], record)
                before = time.perf_counter()
                result = llm.generate(ids, SamplingParams(max_tokens=1, temperature=0), use_tqdm=False)
                record["request_first_token_wall_ms"] = (time.perf_counter() - before) * 1000
                output = result.outputs[0]
                if "snapshot" not in record or len(output.token_ids) != 1 or list(result.prompt_token_ids) != ids:
                    raise RuntimeError(f"{case['id']}: expected one snapshot and one generated token")
                record.update(first_token=int(output.token_ids[0]), first_token_text=output.text,
                              prefill_model_wall_ms=sum(x["wall_ms"] for x in record["prefill_chunks"]),
                              prefill_cuda_event_ms=sum(x["cuda_event_ms"] for x in record["prefill_chunks"]))
                records.append(record)
                write("captures.json", records)
                print(f"{case['id']}: full prefill, KV exported", flush=True)
        finally:
            gm.Gemma4ForCausalLM.forward = original_forward
    status.update(stage="finished", status="cache_snapshot_ok", mask_cache=bridge.mask_cache_stats(),
                  rmsnorm_fused_calls=norm.calls)
    write("run_status.json", status)
except BaseException as exc:
    status.update(status="failed", exception=type(exc).__name__, error=str(exc), traceback=traceback.format_exc())
    write("failure.json", status)
    print(status["traceback"], flush=True)
    raise
