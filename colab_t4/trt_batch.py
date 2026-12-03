
import os,sys,json,time,traceback,hashlib
from pathlib import Path

outdir=Path(sys.argv[1]); outdir.mkdir(parents=True,exist_ok=True)
model_dir = sys.argv[2]
cfg = json.loads(Path(sys.argv[3]).read_text())
backend = "VANILLA"
ctx = cfg["context"]
frac = cfg["kv_pool_fraction"]
os.environ['TLLM_WORKER_USE_SINGLE_PROCESS']='1'
os.environ['TRT_LLM_DISABLE_LOAD_WEIGHTS_IN_PARALLEL']='1'
os.environ['PYTORCH_ALLOC_CONF']='expandable_segments:True'
status={'stage':'begin','backend':backend,'model_dir':model_dir,
        'kv_cache_dtype':'float16','weight_mode':'HF_W8A16_experimental','lora':'not_loaded'}
def write(name,value):
    (outdir/name).write_text(json.dumps(value,indent=2,ensure_ascii=False,default=str)+'\n')
write('run_status.json',status)
try:
    import torch
    from transformers import AutoConfig,AutoTokenizer
    from tensorrt_llm import LLM, SamplingParams
    from tensorrt_llm.llmapi import KvCacheConfig
    from tensorrt_llm._torch.pyexecutor.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.quantization import QuantAlgo
    from tensorrt_llm._torch.models.checkpoints.hf.weight_loader import HfWeightLoader

    # Avoid eager full-file host prefetch when streaming from CPU.
    def no_prefetch(self,file_names):
        print('Host prefetch disabled: using mmap',flush=True)
    HfWeightLoader.prefetch_files = no_prefetch

    device=torch.cuda.get_device_properties(0)
    status.update(gpu=device.name,sm=list(torch.cuda.get_device_capability()),torch=torch.__version__)
    assert torch.cuda.get_device_capability()==(7,5),'This wheel experiment expects T4 SM75'
    mc=ModelConfig.from_pretrained(model_dir)
    quant_algo=getattr(getattr(mc,'quant_config',None),'quant_algo',None)
    status['model_quant_algo']=str(quant_algo)
    if quant_algo!=QuantAlgo.W8A16:
        raise RuntimeError('HF checkpoint not recognized as W8A16; refusing FP16 E4B OOM on T4')
    kv_quant_algo=getattr(mc.quant_config,'kv_cache_quant_algo',None)
    status['checkpoint_kv_quant_algo']=str(kv_quant_algo)
    status['kv_cache_config_dtype']='auto'
    if kv_quant_algo is not None:
        raise RuntimeError(f'Expected unquantized FP16 KV-cache but checkpoint specifies: {kv_quant_algo}')
    config=AutoConfig.from_pretrained(model_dir,trust_remote_code=False)
    txt=getattr(config,'text_config',config)
    count=int(txt.num_hidden_layers)
    shared=int(getattr(txt,'num_kv_shared_layers',0))
    writer_count=count-shared
    assert count==42 and writer_count==24,(count,writer_count)
    layers=list(txt.layer_types)
    status.update(model_type=str(config.model_type),num_layers=count,num_kv_writers=writer_count,
                  layer_types=layers,sliding_window=getattr(txt,'sliding_window',None))
    write('run_status.json',status)

    # Experimental TensorRT-LLM rc20 Gemma4 E4B PLE CPU-residency bridge.
    # This code is injected into the *runner subprocess*, before LLM() creation.
    # Uses unmodified checkpoint bytes; converts selected rows to GPU for each call.
    import math
    from safetensors import safe_open
    from torch import nn
    import tensorrt_llm._torch.models.modeling_gemma4 as _gemma4_module

    _PLE_KEY = 'model.embed_tokens_per_layer.weight'
    _PLE_FILE = Path(model_dir) / 'model.safetensors'
    if not _PLE_FILE.is_file():
        raise RuntimeError(f'PLE CPU offload expects single text-only safetensors file: {_PLE_FILE}')
    with safe_open(str(_PLE_FILE), framework='pt', device='cpu') as _sf:
        if _PLE_KEY not in _sf.keys():
            raise RuntimeError(f'Missing PLE tensor {_PLE_KEY} in {_PLE_FILE}')
        _ple_slice = _sf.get_slice(_PLE_KEY)
        _PLE_SHAPE = tuple(map(int, _ple_slice.get_shape()))
        _PLE_DTYPE = str(_ple_slice.get_dtype())
    _EXPECTED_PLE_SHAPE = (int(txt.vocab_size_per_layer_input), int(txt.num_hidden_layers) * int(txt.hidden_size_per_layer_input))
    if _PLE_SHAPE != _EXPECTED_PLE_SHAPE or _PLE_DTYPE not in ('F16',):
        raise RuntimeError(f'Unexpected PLE tensor: {_PLE_SHAPE} {_PLE_DTYPE}; expected {_EXPECTED_PLE_SHAPE} F16')

    class _CPUResidentPLE(nn.Module):
        # Exact FP16 lookup on CPU; move only selected rows to accelerator.
        def __init__(self, file_path, shape, ple_dim):
            super().__init__()
            self.file_path = str(file_path)
            self.shape = tuple(shape)
            self.embedding_dim = self.shape[1]
            self.num_embeddings = self.shape[0]
            self.scale = math.sqrt(int(ple_dim))
            self.dtype = torch.float16
            self._seen = False
            # Deliberately NO registered weight Parameter or persistent buffer.
            # ModelLoader's model.to('cuda') therefore cannot materialize 5.25 GiB.

        @torch.inference_mode()
        def forward(self, input_ids):
            if input_ids is None:
                raise ValueError('PLE lookup requires token IDs')
            ids = input_ids.detach().reshape(-1).to(device='cpu', dtype=torch.long)
            if ids.numel() and (int(ids.min()) < 0 or int(ids.max()) >= self.num_embeddings):
                raise IndexError(f'PLE id outside [0,{self.num_embeddings})')
            with safe_open(self.file_path, framework='pt', device='cpu') as sf:
                # sf.get_tensor is a CPU mapped view; only selected rows are materialized.
                table = sf.get_tensor(_PLE_KEY)
                selected = torch.index_select(table, 0, ids)
            # Preserve Gemma4TextScaledWordEmbedding's embedding scale and dtype.
            rows = selected.to(device=input_ids.device, dtype=self.dtype)
            result = rows.reshape(*input_ids.shape, self.embedding_dim) * self.scale
            if not self._seen:
                self._seen = True
                print('PLE CPU lookup:',tuple(input_ids.shape),'->',tuple(result.shape),
                      'source=CPU safetensors, output=',str(result.device),flush=True)
            return result

    _orig_gemma4_text_init = _gemma4_module.Gemma4TextModel.__init__
    def _patched_gemma4_text_init(self, model_config):
        _orig_gemma4_text_init(self, model_config)
        ple = getattr(self, 'embed_tokens_per_layer', None)
        if ple is None:
            raise RuntimeError('Gemma4TextModel has no PLE module; refusing incompatible patch')
        cfg = model_config.pretrained_config
        real_shape = (int(cfg.vocab_size_per_layer_input),
                      int(cfg.num_hidden_layers)*int(cfg.hidden_size_per_layer_input))
        if real_shape != _PLE_SHAPE:
            raise RuntimeError(f'PLE config mismatch: {real_shape} vs {_PLE_SHAPE}')
        # Only an unmaterialized meta Parameter exists at this stage.
        # Substitute before ModelLoader's meta -> CUDA materialization.
        self.embed_tokens_per_layer = _CPUResidentPLE(_PLE_FILE, _PLE_SHAPE,
                                                   int(cfg.hidden_size_per_layer_input))
    _gemma4_module.Gemma4TextModel.__init__ = _patched_gemma4_text_init

    _orig_load_st = HfWeightLoader._load_safetensors_file
    @staticmethod
    def _load_without_gpu_ple(file):
        # The PLE tensor is accessed lazily by _CPUResidentPLE from the same
        # checkpoint, so don't materialize a second 5.25-GiB CPU copy here.
        with safe_open(str(file), framework='pt', device='cpu') as sf:
            return {name: sf.get_tensor(name) for name in sf.keys() if name != _PLE_KEY}
    HfWeightLoader._load_safetensors_file = _load_without_gpu_ple

    status['ple_cpu_offload'] = {'status':'patch_installed_pre_model_init',
         'tensor_key':_PLE_KEY,'shape':list(_PLE_SHAPE),'dtype':_PLE_DTYPE,
         'resident_bytes':math.prod(_PLE_SHAPE)*2,
         'loading':'CPU mmap + per-forward row lookup',
         'original_checkpoint_untouched':True}
    print('✓ PLE CPU offload injected:',_PLE_SHAPE,
          f'({math.prod(_PLE_SHAPE)*2/2**30:.3f} GiB not allocated on GPU)',flush=True)
    write('run_status.json',status)

    if backend == 'VANILLA':
        # Gemma4 rc20 chooses FlashInfer GELU whenever FlashInfer is installed.
        # Its gelu_tanh_and_mul JIT kernel requires excessive resources on SM75.
        # The same gemma4.py already provides an exact-formula PyTorch fallback.
        import importlib.metadata
        import tensorrt_llm._torch.models.modeling_gemma4 as _gemma4_module
        assert importlib.metadata.version('tensorrt-llm') == '1.3.0rc20'
        _gemma4_module.IS_FLASHINFER_AVAILABLE = False
        status['mlp_activation'] = 'PYTORCH_GELU_TANH_FALLBACK'
        print('✓ Gemma4 GELU: upstream PyTorch fallback enabled for T4', flush=True)

        # This debug backend supports d=256/512 on T4 with PyTorch SDPA.
        # It still reads/writes the actual TRT-LLM KVCacheManagerV2 pages.
        from .sm75_v2_vanilla_bridge import install as install_v2_sdpa_bridge
        install_v2_sdpa_bridge()
        status['attention_implementation']='VANILLA_PYTORCH_MATH_SDPA_V2_DIAGNOSTIC'
        status['perf_warning']='NOT TensorRT-LLM accelerated prefill; used only to verify V2 KV export'
        write('run_status.json',status)

    status['stage']='model_loading';write('run_status.json',status)
    print('Loading',model_dir,'backend',backend,flush=True)
    t0=time.perf_counter()
    from .kv_layout import SWA_WINDOW
    max_length = max(case["length"] for case in cfg["cases"])
    chunked = max_length > SWA_WINDOW
    budget = min(max_length, cfg["prefill_chunk_tokens"]) if chunked else max_length
    status.update(chunked_prefill=chunked, max_num_tokens=budget, context=ctx)
    llm=LLM(model=model_dir,backend='pytorch',dtype='float16',tensor_parallel_size=1,
            max_batch_size=1,max_seq_len=ctx,max_num_tokens=budget,enable_chunked_prefill=chunked,
            kv_cache_config=KvCacheConfig(use_kv_cache_manager_v2=True,
                enable_block_reuse=False,host_cache_size=0,free_gpu_memory_fraction=frac,
                dtype='auto'),  # rc20: auto -> FP16 from unquantized KV metadata
            attn_backend=backend,cuda_graph_config=None,torch_compile_config=None,
            disable_overlap_scheduler=True,sampler_type='TorchSampler',
            trust_remote_code=False)
    status['load_s']=round(time.perf_counter()-t0,3)
    status['stage']='loaded';write('run_status.json',status)
    print('Model loaded in',status['load_s'],'s',flush=True)


    from .gemma_ipc_prompt import SAVED_PROMPT_IDS
    from .kv_device import Device
    from .kv_layout import GLOBAL, KINDS, export_layout, row_bytes, page_spans, position_start
    from tensorrt_llm._torch.models.modeling_gemma4 import Gemma4ForCausalLM
    from random import Random

    dev = Device(cfg["bridge"])
    if dev.uuid != cfg["uuid"]:
        raise RuntimeError("TRT-LLM selected the wrong CUDA device")
    if [i for i, name in enumerate(layers[:writer_count]) if name == "full_attention"] != list(GLOBAL):
        raise RuntimeError(f"Unexpected Gemma4 attention layer order: {layers}")
    if int(txt.sliding_window) != SWA_WINDOW:
        raise RuntimeError(f"Expected a 512-token SWA window, got {txt.sliding_window}")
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
    original_forward = Gemma4ForCausalLM.forward
    count_layers = count

    def prompt_ids(n):
        seed = SAVED_PROMPT_IDS
        body = seed[4:-5]
        extra = n - len(seed)
        if extra < 0:
            raise ValueError("Use a length of at least 82 tokens for this benchmark")
        return seed[:-5] + (body * (extra // len(body) + 1))[:extra] + seed[-5:]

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
                "layer_to_source": {str(i): max(j for j in range(writer_count) if layers[j] == layers[i])
                                    for i in range(writer_count, count_layers)},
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
        if not begin < end_pos <= len(ids):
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
        Gemma4ForCausalLM.forward = timed_forward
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
            Gemma4ForCausalLM.forward = original_forward
    status.update(stage="finished", status="cache_snapshot_ok")
    write("run_status.json", status)
except BaseException as exc:
    status.update(status="failed", exception=type(exc).__name__, error=str(exc), traceback=traceback.format_exc())
    write("failure.json", status)
    print(status["traceback"], flush=True)
    raise
