"""Efficient SDPA over TensorRT-LLM V2 KV pages on Turing, Ampere and Ada."""

from collections import OrderedDict
import math

import torch
import torch.nn.functional as F

from .config import SUPPORTED_SMS
from .kv_layout import MAX_PROMPT_TOKENS, SWA_WINDOW, page_spans

MASK_CACHE_LIMIT = 32 * 1024 * 1024
_MASK_CACHE = OrderedDict()
_MASK_CACHE_BYTES = 0
MASK_STATS = {'hits': 0, 'misses': 0, 'evictions': 0}
FLASHINFER_SWA_CALLS = 0


def attention_mask(device, nq, past, first_key, window, cache=False):
    # Positions can be expressed relative to first_key. No request or KV data
    # is cached. Equal geometry gives exactly equal masks across layers.
    global _MASK_CACHE_BYTES
    offset = past - first_key
    nk = offset + nq
    key = (str(device), nq, offset, window)
    if cache and key in _MASK_CACHE:
        MASK_STATS['hits'] += 1
        _MASK_CACHE.move_to_end(key)
        return _MASK_CACHE[key]
    query_pos = torch.arange(offset, nk, device=device)
    key_pos = torch.arange(nk, device=device)
    allowed = key_pos[None, :] <= query_pos[:, None]
    if window is not None:
        allowed &= key_pos[None, :] > query_pos[:, None] - window
    mask = allowed[None, None]
    if cache:
        MASK_STATS['misses'] += 1
        size = mask.numel() * mask.element_size()
        if size <= MASK_CACHE_LIMIT:
            while _MASK_CACHE and _MASK_CACHE_BYTES + size > MASK_CACHE_LIMIT:
                _, evicted = _MASK_CACHE.popitem(last=False)
                _MASK_CACHE_BYTES -= evicted.numel() * evicted.element_size()
                MASK_STATS['evictions'] += 1
            _MASK_CACHE[key] = mask
            _MASK_CACHE_BYTES += size
    return mask


def mask_cache_stats():
    return dict(MASK_STATS, bytes=_MASK_CACHE_BYTES, entries=len(_MASK_CACHE))


def _page_ids(manager, req_id, layer_idx):
    indices = manager.get_batch_cache_indices([req_id], layer_idx=layer_idx)
    if len(indices) != 1:
        raise RuntimeError(f"Expected exactly one per-request table, got {len(indices)}")
    return [int(x) for x in indices[0]]


def _read_pages(cache, ids, total, block_size, layer, *, start=0):
    spans = page_spans(ids, start, total, block_size, cache.shape[0], layer)
    return tuple(
        torch.cat([cache[pid, slot, first:first+size] for pid, first, _, size in spans], dim=0)
        for slot in (0, 1)
    )


def _write_pages(cache, ids, old_len, k, v, block_size, layer):
    if k.shape != v.shape or k.ndim != 3:
        raise ValueError(f"Layer {layer}: bad KV shape for page write")
    for pid, first, absolute, size in page_spans(
        ids, old_len, old_len + k.shape[0], block_size, cache.shape[0], layer
    ):
        src = absolute - old_len
        cache[pid, 0, first:first+size].copy_(k[src:src+size])
        cache[pid, 1, first:first+size].copy_(v[src:src+size])


def _sdpa_backend(nq):
    from torch.nn.attention import SDPBackend

    return SDPBackend.EFFICIENT_ATTENTION if nq > 1 else SDPBackend.MATH


def flashinfer_swa(q, k, v, window, scale):
    from flashinfer import single_prefill_with_kv_cache

    global FLASHINFER_SWA_CALLS
    # Gemma's window counts the query position. FlashInfer's left bound
    # counts keys strictly to the left of that position.
    result = single_prefill_with_kv_cache(q.contiguous(), k.contiguous(), v.contiguous(),
                                          causal=True, window_left=window - 1,
                                          backend="fa2", sm_scale=scale)
    FLASHINFER_SWA_CALLS += 1
    return result


def v2_sdpa_forward(self, q, k, v, metadata, forward_args, *, use_fresh_kv=False, use_flashinfer_swa=False):
    """One-request at a time, page-correct functional replacement for VANILLA.

    - Uses actual V2 per-layer page tables, never assumes page IDs are uniform.
    - Respects KV-sharing: q-only layers read prior source's KV, never append.
    - Uses Efficient SDPA for multi-token chunks and Math SDPA for single tokens.
    - Validate required positions and skip earlier blocks outside the active SWA window.
    """
    from torch.nn.attention import sdpa_kernel

    manager = metadata.kv_cache_manager
    if manager is None:
        raise RuntimeError("V2 SDPA bridge requires a live KV cache manager")
    # Import here so the same file can be unit-tested without TensorRT-LLM.
    try:
        from tensorrt_llm._torch.pyexecutor.kv_cache_manager_v2 import KVCacheManagerV2
    except ImportError:
        KVCacheManagerV2 = None
    if KVCacheManagerV2 is not None and not isinstance(manager, KVCacheManagerV2):
        raise TypeError(f"Expected KVCacheManagerV2; got {type(manager).__name__}")
    if (k is None) != (v is None):
        raise ValueError("Only both K/V or Q-only KV-shared layers are supported")

    from tensorrt_llm._torch.attention_backend.interface import PredefinedAttentionMask
    if forward_args.attention_mask != PredefinedAttentionMask.CAUSAL:
        raise ValueError("Bridge only supports causal text-only attention")

    index = int(self.layer_idx)
    buffer = manager.get_buffers(index, kv_layout="NHD")
    blk = int(manager.tokens_per_block)
    if buffer is None or buffer.ndim != 5 or buffer.shape[1] != 2 or buffer.shape[2] != blk:
        raise RuntimeError(f"Layer {index}: unexpected V2 NHD buffer shape {getattr(buffer, 'shape', None)}")
    fp8 = buffer.dtype == torch.float8_e4m3fn
    if buffer.dtype != torch.float16 and not fp8:
        raise RuntimeError(f"Layer {index}: expected FP16 or E4M3FN pages, got {buffer.dtype}")
    if buffer.shape[-2:] != (self.num_kv_heads, self.head_dim):
        raise RuntimeError(
            f"Layer {index}: KV shape mismatch {tuple(buffer.shape[-2:])} "
            f"vs ({self.num_kv_heads}, {self.head_dim})"
        )

    req_ids = metadata.request_ids
    if req_ids is None:
        raise RuntimeError("Missing request_ids")
    req_ids = list(req_ids)
    lengths_q = [int(x) for x in metadata.seq_lens]
    past_lens = [int(x) for x in metadata.kv_cache_params.num_cached_tokens_per_seq]
    if not (len(req_ids) == len(lengths_q) == len(past_lens)):
        raise RuntimeError("Request length metadata mismatch")
    # Decoder-only Gemma: K and Q have the same newly processed token count
    # on KV-writer layers. Q-only layers reuse a previously populated pool.
    q_offset = 0
    kv_offset = 0
    outs = []
    window = forward_args.attention_window_size
    if window is not None:
        window = int(window)
        if window < 1:
            raise ValueError(f"Invalid sliding window {window}")

    tail_slots = getattr(metadata, "kv_bridge_tail_slots", None)
    if tail_slots is not None and k is not None:
        raise RuntimeError("Pruned queries are only valid in read-only KV-shared layers")
    requests = zip(req_ids, lengths_q, past_lens, strict=True)
    if tail_slots is not None:
        requests = ((req_ids[slot], lengths_q[slot], past_lens[slot]) for slot in tail_slots)

    for rid, nq, past in requests:
        if nq < 1 or past < 0:
            raise RuntimeError(f"Unsupported warmup/empty request nq={nq}, past={past}")
        full_nq = nq
        if tail_slots is not None:
            # Keep the final absolute query position and all its usable K/V.
            past += nq - 1
            nq = 1
        part_q = q[q_offset:q_offset+nq].reshape(nq, self.num_heads, self.head_dim)
        ids = _page_ids(manager, rid, index)
        if k is not None:
            # The bridge targets self-attention, not cross-attention.
            part_k = k[kv_offset:kv_offset+nq].reshape(nq, self.num_kv_heads, self.head_dim)
            part_v = v[kv_offset:kv_offset+nq].reshape(nq, self.num_kv_heads, self.head_dim)
            if len(part_k) != nq or len(part_v) != nq:
                raise RuntimeError("K/V length differs from Q length")
            if fp8:
                # Experimental unit-scale E4M3FN storage. Attention remains FP16.
                part_k, part_v = (x.clamp(-448, 448).to(buffer.dtype).view(torch.uint8) for x in (part_k, part_v))
            _write_pages(buffer.view(torch.uint8) if fp8 else buffer, ids, past, part_k, part_v, blk, index)
        # Shared KV layers have no K/V input. The target source layer was
        # executed earlier and its current-token KV is already in this pool.
        total = past + nq
        first_key = max(0, past + 1 - window) if window is not None else 0
        if use_fresh_kv and k is not None and not fp8 and past == 0 and nq > 1:
            # The page writes above are still required for shared layers, decode
            # and export. The current layer can attend to its own projected KV.
            key, value = part_k, part_v
        else:
            key, value = _read_pages(buffer.view(torch.uint8) if fp8 else buffer, ids, total, blk, index,
                                     start=first_key)
            if fp8:
                key, value = (x.view(buffer.dtype).to(part_q.dtype) for x in (key, value))
        if full_nq == 1 and not (torch.isfinite(key).all() and torch.isfinite(value).all()):
            raise RuntimeError(f"Layer {index}: nonfinite KV after page read")
        if key.dtype != part_q.dtype or value.dtype != part_q.dtype:
            raise RuntimeError(f"Layer {index}: dtype mismatch Q={part_q.dtype}, KV={key.dtype}")

        if self.num_heads % self.num_kv_heads:
            raise RuntimeError("Invalid GQA grouping")
        # Gemma4's q_scaling is chosen so final softmax scale equals 1.0.
        scale = None if self.q_scaling is None else 1.0 / (math.sqrt(self.head_dim) * self.q_scaling)
        if use_flashinfer_swa and window is not None and self.head_dim == 256 and nq > 1 and not fp8:
            result = flashinfer_swa(part_q, key, value, window, scale)
        else:
            # SDPA inputs [1, H, Q, D]. Expand GQA for the existing SDPA kernels.
            q4 = part_q.transpose(0, 1).unsqueeze(0)
            repeat = self.num_heads // self.num_kv_heads
            k4 = key.transpose(0, 1).unsqueeze(0).repeat_interleave(repeat, dim=1)
            v4 = value.transpose(0, 1).unsqueeze(0).repeat_interleave(repeat, dim=1)
            # With one query at the end of a cropped causal window every
            # loaded key is visible. Avoid an unnecessary attention mask.
            mask = None
            if tail_slots is None:
                mask = attention_mask(q.device, nq, past, first_key, window, cache=nq > 1)
            with sdpa_kernel(backends=[_sdpa_backend(nq)]):
                result = F.scaled_dot_product_attention(q4, k4, v4, attn_mask=mask, scale=scale)
            result = result.squeeze(0).transpose(0, 1)
        outs.append(result.reshape(nq, -1))
        q_offset += nq
        kv_offset += nq

    if q_offset != len(q):
        raise RuntimeError(f"Q metadata consumed {q_offset} of {len(q)} tokens")
    return torch.cat(outs, dim=0).contiguous()


@torch.inference_mode()
def probe_efficient(config, budget, record, *, prompt_lengths=None, use_flashinfer_swa=False):
    """Check the selected FP16 kernels against Math SDPA for the prompt shapes."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    heads = int(config["num_attention_heads"])
    kv_heads = int(config["num_key_value_heads"])
    shapes = (
        (int(config.get("head_dim", 256)), kv_heads, SWA_WINDOW),
        (int(config.get("global_head_dim", 512)),
         int(config.get("num_global_key_value_heads") or kv_heads), None),
    )
    if prompt_lengths is None:
        slices = ((82, 0), (128, 0), (budget, 0), (budget, MAX_PROMPT_TOKENS - budget))
    else:
        slices = sorted({(min(budget, length - past), past)
                         for length in prompt_lengths for past in range(0, length, budget)})
    cases = []
    for dim, kh, window in shapes:
        if heads % kh:
            raise RuntimeError(f"Unexpected GQA geometry: {heads} query heads and {kh} KV heads")
        for nq, past in slices:
            first = max(0, past + 1 - window) if window is not None else 0
            nk = past + nq - first
            use_fa2 = use_flashinfer_swa and window is not None and dim == 256 and nq > 1
            case = {"head_dim": dim, "q": nq, "kv": nk, "past": past, "window": window,
                    "backend": "flashinfer-fa2" if use_fa2 else _sdpa_backend(nq).name}
            try:
                q_nhd = torch.randn(nq, heads, dim, device="cuda", dtype=torch.float16) * .15
                k_nhd, v_nhd = (torch.randn(nk, kh, dim, device="cuda", dtype=torch.float16) * .15 for _ in range(2))
                q = q_nhd.transpose(0, 1)[None]
                k, v = (tensor.transpose(0, 1)[None].repeat_interleave(heads // kh, dim=1)
                        for tensor in (k_nhd, v_nhd))
                mask = attention_mask(q.device, nq, past, first, window)
                if use_fa2:
                    y = flashinfer_swa(q_nhd, k_nhd, v_nhd, window, 1.0).transpose(0, 1)[None]
                else:
                    with sdpa_kernel(backends=[_sdpa_backend(nq)]):
                        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=1.0)
                with sdpa_kernel(backends=[SDPBackend.MATH]):
                    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=1.0)
                nrmse = float((y.float() - ref.float()).square().mean().sqrt()
                              / ref.float().square().mean().sqrt().clamp_min(1e-12))
                case.update(passed=bool(torch.isfinite(y).all()) and nrmse <= .01, nrmse=nrmse)
            except Exception as exc:
                case.update(passed=False, error=repr(exc))
            cases.append(case)
            record({"passed": False, "cases": cases})
            if not case["passed"]:
                raise RuntimeError(f"Prefill attention probe failed: {case}")
    record({"passed": True, "cases": cases})


def install(*, use_fresh_kv=False, use_flashinfer_swa=False):
    """Monkeypatch only rc20 VANILLA metadata/forward before LLM is created."""
    import importlib.metadata
    from tensorrt_llm._torch.attention_backend.interface import AttentionMetadata, merge_attention_forward_args
    from tensorrt_llm._torch.attention_backend.vanilla import VanillaAttention, VanillaAttentionMetadata
    import tensorrt_llm._torch.attention_backend.vanilla as vanilla

    version = importlib.metadata.version("tensorrt-llm")
    if version != "1.3.0rc20":
        raise RuntimeError(f"Refusing untested TRT-LLM version {version}")
    if torch.cuda.get_device_capability() not in SUPPORTED_SMS:
        raise RuntimeError("This bridge expects SM75, SM86 or SM89")
    if getattr(vanilla, "_kv_bridge_sdpa_installed", False):
        return
    def patched_prepare(self):
        AttentionMetadata.prepare(self)
        # Older Vanilla.prepare fetches V2 indices with no layer, wrong for
        # Gemma's separate global/sliding KV pools. Fetch per layer in forward.
        self.block_ids_per_seq = None
    previous_forward = VanillaAttention.forward
    def patched_forward(self, q, k, v, metadata, forward_args=None, **kwargs):
        if metadata.kv_cache_manager is None:
            return previous_forward(self, q, k, v, metadata, forward_args=forward_args, **kwargs)
        args = merge_attention_forward_args(forward_args, kwargs)
        return v2_sdpa_forward(self, q, k, v, metadata, args, use_fresh_kv=use_fresh_kv,
                               use_flashinfer_swa=use_flashinfer_swa)
    VanillaAttentionMetadata.prepare = patched_prepare
    VanillaAttention.forward = patched_forward
    vanilla._kv_bridge_sdpa_installed = True
    print("T512 V2 bridge installed: Efficient SDPA prefill, Math SDPA decode", flush=True)


if __name__ == '__main__':
    # CPU smoke for page-table geometry and causal/sliding math independent
    # of TensorRT-LLM; no CUDA requirement.
    import sys
    from unittest.mock import patch
    from torch.nn.attention import SDPBackend
    _sdpa_backend = lambda nq: SDPBackend.MATH
    from types import SimpleNamespace
    class FakeManager:
        def __init__(self):
            self.tokens_per_block = 4
            self.buffers = {
                0: torch.zeros(12, 2, 4, 2, 8, dtype=torch.float16),
                1: torch.zeros(12, 2, 4, 2, 8, dtype=torch.float16),
            }
            self.ids = {0: [7, 3, 10], 1: [9, 2, 8]}
        def get_buffers(self, layer_idx, kv_layout="NHD"):
            assert kv_layout == "NHD"
            return self.buffers[layer_idx]
        def get_batch_cache_indices(self, request_ids, layer_idx=None):
            return [self.ids[layer_idx] for _ in request_ids]
    m = FakeManager()
    # Verify writes across 3 physically disordered pages and full read back.
    a = torch.arange(10 * 2 * 8, dtype=torch.float32).reshape(10, 2, 8).to(torch.float16) / 100
    b = a + 1
    _write_pages(m.get_buffers(0), m.ids[0], 0, a, b, 4, 0)
    k, v = _read_pages(m.get_buffers(0), m.ids[0], 10, 4, 0)
    torch.testing.assert_close(k, a, rtol=0, atol=0)
    torch.testing.assert_close(v, b, rtol=0, atol=0)
    # Another pool has a different physical mapping.
    _write_pages(m.get_buffers(1), m.ids[1], 0, b, a, 4, 1)
    x, y = _read_pages(m.get_buffers(1), m.ids[1], 10, 4, 1)
    torch.testing.assert_close(x, b, rtol=0, atol=0)
    torch.testing.assert_close(y, a, rtol=0, atol=0)
    # Test partial incremental append without corrupting previous tokens.
    ext = torch.ones(2, 2, 8, dtype=torch.float16) * 6
    _write_pages(m.get_buffers(0), m.ids[0], 10, ext, ext, 4, 0)
    k, v = _read_pages(m.get_buffers(0), m.ids[0], 12, 4, 0)
    torch.testing.assert_close(k[:10], a, rtol=0, atol=0)
    torch.testing.assert_close(k[10:], ext, rtol=0, atol=0)
    print("✓ CPU page geometry smoke: pool IDs, logical ordering, paged append, FP16", flush=True)

    # Full PyTorch SDPA forward smoke: masked prefill, shared Q-only read,
    # and incremental decode. Fake only the metadata enumeration, not math.
    import types
    from types import SimpleNamespace
    for name in ("tensorrt_llm", "tensorrt_llm._torch", "tensorrt_llm._torch.attention_backend"):
        if name not in sys.modules:
            sys.modules[name] = types.ModuleType(name)
    iface = types.ModuleType("tensorrt_llm._torch.attention_backend.interface")
    iface.PredefinedAttentionMask = SimpleNamespace(CAUSAL="CAUSAL")
    sys.modules[iface.__name__] = iface

    m2 = FakeManager()
    mod = SimpleNamespace(layer_idx=0, num_heads=4, num_kv_heads=2, head_dim=8, q_scaling=1/math.sqrt(8))
    cfg = SimpleNamespace(attention_mask="CAUSAL", attention_window_size=4)
    meta = SimpleNamespace(kv_cache_manager=m2, request_ids=["test"], seq_lens=[10],
                           kv_cache_params=SimpleNamespace(num_cached_tokens_per_seq=[0]))
    torch.manual_seed(27)
    q0 = torch.randn(10, 4*8, dtype=torch.float16)
    k0 = torch.randn(10, 2*8, dtype=torch.float16)
    v0 = torch.randn(10, 2*8, dtype=torch.float16)
    actual = v2_sdpa_forward(mod, q0, k0, v0, meta, cfg)
    qp = q0.reshape(10,4,8).transpose(0,1)[None]
    kp = k0.reshape(10,2,8).transpose(0,1)[None].repeat_interleave(2,dim=1)
    vp = v0.reshape(10,2,8).transpose(0,1)[None].repeat_interleave(2,dim=1)
    positions = torch.arange(10)
    allow = (positions[:,None]>=positions[None,:]) & ((positions[:,None]-positions[None,:])<4)
    expected = F.scaled_dot_product_attention(qp,kp,vp,attn_mask=allow[None,None],scale=1.0)
    expected = expected.squeeze(0).transpose(0,1).reshape(10,-1)
    torch.testing.assert_close(actual, expected, rtol=0.002, atol=0.002)
    paged = m2.buffers[0].clone()
    m2.buffers[0].zero_()
    with patch.object(sys.modules[__name__], "_read_pages", side_effect=AssertionError("fresh KV re-read pages")):
        direct = v2_sdpa_forward(mod, q0, k0, v0, meta, cfg, use_fresh_kv=True)
    torch.testing.assert_close(direct, actual, rtol=0, atol=0)
    torch.testing.assert_close(m2.buffers[0], paged, rtol=0, atol=0)
    # Shared layers must use the cached K/V without overwriting it.
    qb = q0 * 0.3
    with torch.no_grad():
        before=m2.buffers[0].clone()
        shared=v2_sdpa_forward(mod,qb,None,None,meta,cfg,use_fresh_kv=True)
        torch.testing.assert_close(before,m2.buffers[0],rtol=0,atol=0)
    assert shared.shape==actual.shape
    # A mixed forward retains the last prompt query of slot 1 and the decode
    # query of slot 2. Slot 0 is intermediate and contributes no tail query.
    for window in (None, 4):
        mixed = SimpleNamespace(kv_cache_manager=m2, request_ids=["pending", "prefill", "decode"],
                                seq_lens=[3, 6, 1],
                                kv_cache_params=SimpleNamespace(num_cached_tokens_per_seq=[0, 3, 9]))
        attn = SimpleNamespace(attention_mask="CAUSAL", attention_window_size=window)
        dense = v2_sdpa_forward(mod, qb, None, None, mixed, attn)
        mixed.kv_bridge_tail_slots = [1, 2]
        pruned = v2_sdpa_forward(mod, qb[[8, 9]], None, None, mixed, attn)
        torch.testing.assert_close(pruned, dense[[8, 9]], rtol=0.002, atol=0.002)
    torch.testing.assert_close(before, m2.buffers[0], rtol=0, atol=0)
    print("✓ CPU pruned shared attention: retained final prefill/decode queries, global and SWA KV", flush=True)
    # One-token decode into the same logical/physical pool.
    meta.seq_lens=[1]
    meta.kv_cache_params.num_cached_tokens_per_seq=[10]
    q1=torch.randn(1,4*8,dtype=torch.float16)
    k1=torch.randn(1,2*8,dtype=torch.float16)
    v1=torch.randn(1,2*8,dtype=torch.float16)
    result=v2_sdpa_forward(mod,q1,k1,v1,meta,cfg,use_fresh_kv=True)
    assert result.shape==(1,4*8)
    tk,tv=_read_pages(m2.buffers[0],m2.ids[0],11,4,0)
    torch.testing.assert_close(tk[-1],k1.reshape(2,8),rtol=0,atol=0)
    torch.testing.assert_close(tv[-1],v1.reshape(2,8),rtol=0,atol=0)
    print("✓ CPU SDPA smoke: causal/SWA, KV-sharing, global page ids, decode",flush=True)

    # Emulate FA2's inclusive window with Math SDPA. Check GQA inputs and
    # lower-right causal alignment when the page read starts inside the prefix.
    from torch.nn.attention import sdpa_kernel
    fa2_shapes = []

    def emulate_fa2(q, k, v, *, causal, window_left, backend, sm_scale):
        assert causal and window_left == 3 and backend == "fa2" and sm_scale == 1.0
        assert q.shape[1] == 4 and k.shape[1] == v.shape[1] == 2
        fa2_shapes.append((len(q), len(k)))
        query = torch.arange(len(k) - len(q), len(k))[:, None]
        key = torch.arange(len(k))[None, :]
        mask = (key <= query) & (key >= query - window_left)
        expanded = [t.transpose(0, 1)[None].repeat_interleave(2, dim=1) for t in (k, v)]
        with sdpa_kernel(backends=[SDPBackend.MATH]):
            return F.scaled_dot_product_attention(q.transpose(0, 1)[None], *expanded,
                                                  attn_mask=mask[None, None], scale=sm_scale)[0].transpose(0, 1)

    q = torch.randn(12, 4 * 256, dtype=torch.float16)
    k, v = (torch.randn(12, 2 * 256, dtype=torch.float16) for _ in range(2))
    mod = SimpleNamespace(layer_idx=0, num_heads=4, num_kv_heads=2, head_dim=256, q_scaling=1 / math.sqrt(256))

    def sw_prefill(use_fa2):
        manager = FakeManager()
        manager.buffers[0] = torch.zeros(12, 2, 4, 2, 256, dtype=torch.float16)
        results = []
        for past in (0, 6):
            meta = SimpleNamespace(kv_cache_manager=manager, request_ids=["test"], seq_lens=[6],
                                   kv_cache_params=SimpleNamespace(num_cached_tokens_per_seq=[past]))
            chunk = slice(past, past + 6)
            results.append(v2_sdpa_forward(mod, q[chunk], k[chunk], v[chunk], meta, cfg, use_flashinfer_swa=use_fa2))
        return torch.cat(results), manager.buffers[0]

    with patch.dict(sys.modules, {"flashinfer": SimpleNamespace(single_prefill_with_kv_cache=emulate_fa2)}):
        expected, expected_kv = sw_prefill(False)
        actual, actual_kv = sw_prefill(True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual_kv, expected_kv, rtol=0, atol=0)
    assert fa2_shapes == [(6, 6), (6, 9)]
    print("✓ CPU FlashInfer adapter smoke: native GQA shapes, inclusive local window, cached prefix", flush=True)
