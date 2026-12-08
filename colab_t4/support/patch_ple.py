"""Install the T512 CPU-resident PLE methods into the verified TRT wheel."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import zipfile

MODEL_FILE = "tensorrt_llm/_torch/models/modeling_gemma4.py"
TAG = "GEMMA4_E4B_PLE_CPU_OFFLOAD_V1"

STOCK_FORWARD = """    @torch.inference_mode()
    def forward(self, input_ids):
        return super().forward(input_ids) * self.embed_scale
"""

CPU_METHODS = """    # GEMMA4_E4B_PLE_CPU_OFFLOAD_V1
    # Important: ModelLoader uses MetaInitMode -> model._apply(init_meta_tensor)
    # -> model.to('cuda') BEFORE loading checkpoint weights. Override _apply so
    # the PLE Parameter is constructed on CPU, not on CUDA.
    def _apply(self, fn, recurse=True):
        if self.weight.numel() < (1 << 30):
            return super()._apply(fn, recurse=recurse)
        if self.tp_size != 1 or self.padding_size != 0:
            raise RuntimeError('PLE CPU offload supports only tensor parallel size 1')
        if self.weight.device.type == 'meta':
            original = self.weight
            self.weight = torch.nn.Parameter(
                torch.empty(tuple(original.shape), device='cpu', dtype=original.dtype),
                requires_grad=original.requires_grad,
            )
        elif self.weight.device.type != 'cpu':
            raise RuntimeError('PLE was already allocated on CUDA; aborting CPU offload')
        return self

    def load_weights(self, weights, allow_partial_loading=False):
        if self.weight.numel() < (1 << 30):
            return super().load_weights(
                weights, allow_partial_loading=allow_partial_loading)
        if self.tp_size != 1 or self.padding_size or allow_partial_loading:
            raise RuntimeError('Unsupported CPU PLE loader configuration')
        if len(weights) != 1 or 'weight' not in weights[0]:
            raise RuntimeError('Expected one complete PLE weight tensor')
        src = weights[0]['weight']
        dst = self.weight.data
        shape = tuple(src.shape if hasattr(src, 'shape') else src.get_shape())
        if dst.device.type != 'cpu' or tuple(dst.shape) != shape:
            raise RuntimeError(f'PLE location/shape mismatch: {dst.device}, {dst.shape}, {shape}')
        # If safetensors was already materialized on CPU, adopt storage rather
        # than making a second 5.25-GiB CPU copy. Parameter identity stays intact.
        if (isinstance(src, torch.Tensor) and src.device.type == 'cpu'
                and src.dtype == dst.dtype and src.is_contiguous()):
            self.weight.data = src.detach()
            mode = 'CPU tensor adopted (zero-copy)'
        else:
            # Lazy safetensors slice: transfer only small chunks to allocated
            # CPU weight. Never move the whole table through the GPU.
            chunk_rows = max(1, (16 << 20) // (dst.shape[1] * dst.element_size()))
            with torch.no_grad():
                for first in range(0, dst.shape[0], chunk_rows):
                    tile = src[first:min(first + chunk_rows, dst.shape[0])]
                    if tile.device.type != 'cpu':
                        raise RuntimeError('Expected CPU checkpoint PLE slices')
                    dst[first:first+tile.shape[0]].copy_(tile)
            mode = 'CPU row-chunk copy'
        print(f'[PLE CPU] loaded {tuple(self.weight.shape)} {self.weight.dtype}, '
              f'{self.weight.numel()*self.weight.element_size()/2**30:.2f} GiB; '
              f'{mode}', flush=True)

    @torch.inference_mode()
    def forward(self, input_ids):
        if self.weight.numel() < (1 << 30):
            return super().forward(input_ids) * self.embed_scale
        if self.weight.device.type != 'cpu':
            raise RuntimeError('PLE CPU offload lost CPU weight residency')
        # Exactly the original embedding lookup; scale is applied *after*
        # transferring only selected PLE rows to the requested device.
        original_device = input_ids.device
        cpu_ids = input_ids.to('cpu', non_blocking=False)
        selected = super().forward(cpu_ids)
        return selected.to(original_device, non_blocking=False) * self.embed_scale

"""

LEGACY_GPU_LOADER = """    def load_weights(self, weights, allow_partial_loading=False):
        # GEMMA4_E4B_PLE_CUDA_COPY_CHUNKS_V1: no 5.25-GiB GPU staging tensor.
        # For small embeddings retain the pinned upstream loader unchanged.
        if self.weight.numel() < (1 << 30):
            return super().load_weights(
                weights, allow_partial_loading=allow_partial_loading)
        if allow_partial_loading:
            raise RuntimeError('Chunked PLE loader requires complete weights')
        if len(weights) != 1 or 'weight' not in weights[0]:
            raise RuntimeError('PLE checkpoint must supply exactly one weight')
        src = weights[0]['weight']
        shape = tuple(src.shape if hasattr(src, 'shape') else src.get_shape())
        dst = self.weight.data
        if tuple(dst.shape) != shape:
            raise RuntimeError(f'PLE shape mismatch: dst={tuple(dst.shape)}, src={shape}')
        if dst.device.type != 'cuda' or self.tp_size != 1 or self.padding_size:
            raise RuntimeError('Chunked PLE loader supports CUDA TP=1 without padding only')
        # Safetensors CPU slices -> pre-allocated CUDA parameter directly;
        # no `.to(cuda)` on the complete 5.25-GiB embedding table.
        chunk_rows = max(1, (16 << 20) // (dst.shape[1] * dst.element_size()))
        print(f'[PLE streaming] shape={shape}, rows/chunk={chunk_rows}, '
              f'device={dst.device}', flush=True)
        for first in range(0, dst.shape[0], chunk_rows):
            end = min(first + chunk_rows, dst.shape[0])
            tile = src[first:end]
            dst[first:end].copy_(tile, non_blocking=False)
            del tile
        torch.cuda.synchronize(dst.device)
        print('[PLE streaming] CUDA copy complete; no full-sized temporary', flush=True)

"""


def use_gpu_ple(embedding, inference_mode):
    """Switch the verified CPU-patched class to CUDA in this worker only."""
    del embedding._apply

    def load_weights(self, weights, allow_partial_loading=False):
        if self.weight.numel() < (1 << 30):
            return super(embedding, self).load_weights(weights, allow_partial_loading)
        if self.tp_size != 1 or self.padding_size or allow_partial_loading:
            raise RuntimeError("GPU PLE loading requires a complete, unpadded TP=1 checkpoint")
        if len(weights) != 1 or "weight" not in weights[0]:
            raise RuntimeError("Expected one complete PLE weight tensor")
        source = weights[0]["weight"]
        destination = self.weight.data
        shape = tuple(source.shape if hasattr(source, "shape") else source.get_shape())
        if destination.device.type != "cuda" or tuple(destination.shape) != shape:
            raise RuntimeError(f"GPU PLE destination mismatch: {destination.device}, {destination.shape}, {shape}")
        # Copy straight into the final allocation, 16 MiB of rows at a time.
        rows = max(1, (16 << 20) // (destination.shape[1] * destination.element_size()))
        for first in range(0, destination.shape[0], rows):
            stop = min(first + rows, destination.shape[0])
            destination[first:stop].copy_(source[first:stop], non_blocking=False)
        print(f"[PLE CUDA] loaded {tuple(destination.shape)} {destination.dtype}", flush=True)

    @inference_mode()
    def forward(self, input_ids):
        return super(embedding, self).forward(input_ids) * self.embed_scale

    embedding.load_weights = load_weights
    embedding.forward = forward


def patch_ple(wheel):
    distribution = importlib.metadata.distribution("tensorrt-llm")
    path = Path(distribution.locate_file(MODEL_FILE))
    with zipfile.ZipFile(wheel) as archive:
        stock = archive.read(MODEL_FILE).decode("utf-8")
    if stock.count(STOCK_FORWARD) != 1 or TAG in stock:
        raise RuntimeError("Missing stock PLE method in the verified SM75 wheel")
    expected = stock.replace(STOCK_FORWARD, CPU_METHODS, 1)
    current = path.read_text(encoding="utf-8")
    if current != expected:
        legacy = stock.replace(STOCK_FORWARD, LEGACY_GPU_LOADER + STOCK_FORWARD, 1)
        if current not in (stock, legacy):
            raise RuntimeError(f"Unknown Gemma4 source in {path}")
        compile(expected, str(path), "exec")
        pending = path.with_suffix(".ple_cpu.tmp")
        pending.write_text(expected, encoding="utf-8")
        pending.replace(path)
    return {
        "status": "already_applied" if current == expected else "applied",
        "tag": TAG,
        "sha256": hashlib.sha256(expected.encode("utf-8")).hexdigest(),
        "storage": "CPU FP16 weights, selected PLE rows copied to CUDA",
    }


if __name__ == "__main__":
    info = json.dumps(patch_ple(sys.argv[1]))
    Path(sys.argv[2]).write_text(info + "\n", encoding="utf-8")
    print(info, flush=True)
