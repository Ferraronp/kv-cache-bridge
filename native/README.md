# Native sources

The Colab runner loads the official llama.cpp **b11896 CUDA 12.8** backend and the checked-in Linux x86_64 overlay. The overlay contains the following files.

| File | Source |
| --- | --- |
| `libllama.so.0` | llama.cpp at commit `9125a2ebe8e5a38f0f4232170c134a29ed730b66` with the external KV reader from `patch_llama.py` and `llama_reader.inc` |
| `kv_llama` | `llama_bench.cpp`, linked to the patched library, official GGML libraries, and the IPC library |
| `libkv_cuda.so` | `kv_cuda.cpp`, built with CUDA Runtime and NVTX headers |
| `kv_quant_sm75.cubin` | `kv_quant.cu`, compiled for `sm_75` with FP32 multiply-add fusion disabled |

The patched library delegates slot selection to llama.cpp, then invokes a callback on the destination CUDA tensors. The runner uses that callback to copy FP16 rows or quantize the mapped source into the active KV cache. The overlay includes the llama.cpp and NVTX license notices.

The prefill and batch benchmark builds a separate adapter against b13030. On SM75, it exports a GPU staging allocation from the benchmark process, uses it to retain FP16 KV across the engine switch, and fills llama.cpp's batch receive slots after TRT exits. The checked-in b11896 bundle still serves the original quantization notebook cells.
