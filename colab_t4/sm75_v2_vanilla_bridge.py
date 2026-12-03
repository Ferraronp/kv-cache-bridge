"""Experimental rc20/T4 bridge: PyTorch SDPA with TensorRT-LLM KVCacheManagerV2.

Purpose: prove the KV V2 page lifecycle and capture a real model snapshot on
Turing when native FMHA / FlashInfer kernels cannot launch. NOT an accelerated
TRT-LLM attention backend and not a production-ready replacement. Test with
FP16 and batch 1. Chunked prefill reads only the required resident SWA history.

This module intentionally imports TensorRT-LLM only in install().
"""

import math
import torch
import torch.nn.functional as F
from .kv_layout import page_spans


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


def v2_sdpa_forward(self, q, k, v, metadata, forward_args):
    """One-request at a time, page-correct functional replacement for VANILLA.

    - Uses actual V2 per-layer page tables, never assumes page IDs are uniform.
    - Respects KV-sharing: q-only layers read prior source's KV, never append.
    - Uses math SDPA for sm75 including D=512, with explicit causal/SWA masks.
    - Validate required positions and skip earlier blocks outside the active SWA window.
    """
    from torch.nn.attention import SDPBackend, sdpa_kernel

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
    if buffer.dtype != torch.float16:
        raise RuntimeError(f"Layer {index}: bridge requires FP16 KV, got {buffer.dtype}")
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

    for rid, nq, past in zip(req_ids, lengths_q, past_lens):
        if nq < 1 or past < 0:
            raise RuntimeError(f"Unsupported warmup/empty request nq={nq}, past={past}")
        part_q = q[q_offset:q_offset+nq].reshape(nq, self.num_heads, self.head_dim)
        ids = _page_ids(manager, rid, index)
        if k is not None:
            # The bridge targets self-attention, not cross-attention.
            part_k = k[kv_offset:kv_offset+nq].reshape(nq, self.num_kv_heads, self.head_dim)
            part_v = v[kv_offset:kv_offset+nq].reshape(nq, self.num_kv_heads, self.head_dim)
            if len(part_k) != nq or len(part_v) != nq:
                raise RuntimeError("K/V length differs from Q length")
            _write_pages(buffer, ids, past, part_k, part_v, blk, index)
        # Shared KV layers have no K/V input. The target source layer was
        # executed earlier and its current-token KV is already in this pool.
        total = past + nq
        first_key = max(0, past + 1 - window) if window is not None else 0
        key, value = _read_pages(buffer, ids, total, blk, index, start=first_key)
        if not (torch.isfinite(key).all() and torch.isfinite(value).all()):
            raise RuntimeError(f"Layer {index}: nonfinite KV after page read")
        if key.dtype != part_q.dtype or value.dtype != part_q.dtype:
            raise RuntimeError(f"Layer {index}: dtype mismatch Q={part_q.dtype}, KV={key.dtype}")

        # SDPA inputs [1, H, Q, D]. Expand GQA explicitly for T4 math SDPA.
        q4 = part_q.transpose(0, 1).unsqueeze(0)
        repeat = self.num_heads // self.num_kv_heads
        k4 = key.transpose(0, 1).unsqueeze(0).repeat_interleave(repeat, dim=1)
        v4 = value.transpose(0, 1).unsqueeze(0).repeat_interleave(repeat, dim=1)
        if self.num_heads % self.num_kv_heads:
            raise RuntimeError("Invalid GQA grouping")
        query_pos = torch.arange(past, total, device=q.device)
        key_pos = torch.arange(first_key, total, device=q.device)
        allowed = key_pos[None, :] <= query_pos[:, None]
        if window is not None:
            allowed &= key_pos[None, :] > (query_pos[:, None] - window)
        mask = allowed.unsqueeze(0).unsqueeze(0)
        # Gemma4's q_scaling is chosen so final softmax scale equals 1.0.
        scale = None if self.q_scaling is None else 1.0 / (math.sqrt(self.head_dim) * self.q_scaling)
        with sdpa_kernel(backends=[SDPBackend.MATH]):
            result = F.scaled_dot_product_attention(q4, k4, v4, attn_mask=mask, scale=scale)
        outs.append(result.squeeze(0).transpose(0, 1).reshape(nq, -1))
        q_offset += nq
        kv_offset += nq

    if q_offset != len(q):
        raise RuntimeError(f"Q metadata consumed {q_offset} of {len(q)} tokens")
    return torch.cat(outs, dim=0).contiguous()


def install():
    """Monkeypatch only rc20 VANILLA metadata/forward before LLM is created."""
    import importlib.metadata
    from tensorrt_llm._torch.attention_backend.interface import AttentionMetadata, merge_attention_forward_args
    from tensorrt_llm._torch.attention_backend.vanilla import VanillaAttention, VanillaAttentionMetadata
    import tensorrt_llm._torch.attention_backend.vanilla as vanilla

    version = importlib.metadata.version("tensorrt-llm")
    if version != "1.3.0rc20":
        raise RuntimeError(f"Refusing untested TRT-LLM version {version}")
    if torch.cuda.get_device_capability() != (7, 5):
        raise RuntimeError("Bridge explicitly targets T4 SM75 only")
    if getattr(vanilla, "_kv_bridge_sm75_v2_sdpa_installed", False):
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
        return v2_sdpa_forward(self, q, k, v, metadata, args)
    VanillaAttentionMetadata.prepare = patched_prepare
    VanillaAttention.forward = patched_forward
    vanilla._kv_bridge_sm75_v2_sdpa_installed = True
    print("✓ Experimental SM75 V2 + Vanilla/Math-SDPA bridge installed", flush=True)


if __name__ == '__main__':
    # CPU smoke for page-table geometry and causal/sliding math independent
    # of TensorRT-LLM; no CUDA requirement.
    import sys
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
    # Shared layers must use the cached K/V without overwriting it.
    qb = q0 * 0.3
    with torch.no_grad():
        before=m2.buffers[0].clone()
        shared=v2_sdpa_forward(mod,qb,None,None,meta,cfg)
        torch.testing.assert_close(before,m2.buffers[0],rtol=0,atol=0)
    assert shared.shape==actual.shape
    # One-token decode into the same logical/physical pool.
    meta.seq_lens=[1]
    meta.kv_cache_params.num_cached_tokens_per_seq=[10]
    q1=torch.randn(1,4*8,dtype=torch.float16)
    k1=torch.randn(1,2*8,dtype=torch.float16)
    v1=torch.randn(1,2*8,dtype=torch.float16)
    result=v2_sdpa_forward(mod,q1,k1,v1,meta,cfg)
    assert result.shape==(1,4*8)
    tk,tv=_read_pages(m2.buffers[0],m2.ids[0],11,4,0)
    torch.testing.assert_close(tk[-1],k1.reshape(2,8),rtol=0,atol=0)
    torch.testing.assert_close(tv[-1],v1.reshape(2,8),rtol=0,atol=0)
    print("✓ CPU SDPA smoke: causal/SWA, KV-sharing, global page ids, decode",flush=True)
