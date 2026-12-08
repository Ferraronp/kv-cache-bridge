# KV Cache Bridge

**GPU-native KV-cache conversion between heterogeneous LLM inference engines.**

English | [Русский](README.ru.md)

![Status](https://img.shields.io/badge/status-research%20prototype-orange)
![CUDA](https://img.shields.io/badge/CUDA-GPU%20native-76B900)
![Tested GPU](https://img.shields.io/badge/tested-Tesla%20T4%20%2F%20SM75-555555)

> **Research in progress.** The current prototype transfers KV-cache state from TensorRT-LLM to llama.cpp on a single GPU. This branch contains the single-GPU Colab implementation and benchmark.

## Motivation

Prefill and decode have different computational characteristics. Prefill processes the input sequence in parallel, whereas autoregressive decode repeatedly processes new tokens and accesses model weights and cached attention state.

Different inference engines, hardware architectures and quantization strategies may therefore be better suited to different stages. However, their KV-cache representations are not necessarily compatible: tensor layouts, data types, page organization and sequence metadata can differ.

KV Cache Bridge investigates whether the state produced by one inference engine can be transferred to another **without recomputing the prompt**, and how to minimize the latency and memory overhead of this conversion.

The primary research target is cross-engine KV-cache interoperability, not finding the optimal cache quantization format or building a new inference engine.

## Architecture

The current single-GPU experimental pipeline uses an independently owned GPU memory arena to retain the exported cache while the source engine is unloaded.

```mermaid
flowchart LR
    A["TensorRT-LLM<br/>Prefill"] --> B["GPU-resident arena<br/>Source KV cache"]
    B --> C["CUDA conversion<br/>Direct placement"]
    C --> D["llama.cpp<br/>Working KV cache"]
    D --> E["Decode"]
```

1. TensorRT-LLM computes prefill and exports the necessary KV pages to a persistent VRAM arena.
2. The source engine is unloaded while the arena remains available through CUDA IPC.
3. llama.cpp is initialized and warmed up.
4. The bridge maps cache positions and layouts, then copies or quantizes the data directly into the destination cache.
5. llama.cpp resumes decoding using the transferred attention state and the seed token from TensorRT-LLM.

The latest prototype removes an intermediate conversion buffer. FP16 placement uses device-to-device copies; quantized placement uses CUDA kernels that write directly into destination buffers.

The intended data path keeps the KV payload in GPU memory. CPU-side metadata and orchestration are still required. Independent CUDA tracing of host/device transfers is pending.

### Current capabilities

- TensorRT-LLM → llama.cpp cache conversion.
- GPU-resident cache ownership across engine lifetimes using CUDA IPC.
- Direct placement into destination cache buffers on a single GPU.
- FP16 source cache → FP16, Q8_0, Q4_0, or mixed Q8_0 K / Q4_0 V destination cache.
- Hybrid global and sliding-window attention in Gemma 4 E4B, including contexts beyond the 512-token sliding window.
- Benchmarking of export, placement, prefill, decode and numerical agreement.

### TensorRT-LLM T512 on T4

The Colab runner uses the T512 profile from the T4 optimization notebook. It uses 512-token chunked prefill, a 4352-token TRT context, Efficient SDPA for multi-token chunks, and Math SDPA for single-token steps. The worker caches causal and SWA masks on the GPU and uses fused Triton RMSNorm for eligible FP16 calls. The PLE weight table lives in RAM and only the selected embedding rows cross to CUDA.

The worker captures FP16 NHD pages from `KVCacheManagerV2` inside the last model forward while the request still owns them. It retains all global positions and the last 512 positions for SWA. CUDA IPC keeps those pages' exported data in VRAM across the two engine processes. `metrics` skips KV dumps. `sample` and `full` intentionally download diagnostic KV after decoding.

The Colab worker records kernel checks, prefill chunks and GPU export measurements separately. The results below are from the prior Math SDPA pipeline. The updated handoff still needs validation on T4.

## Preliminary results

**Experiment:** December 2, 2026 · single NVIDIA Tesla T4 (SM75) · Gemma 4 E4B IT.

| Parameter | Configuration |
| --- | --- |
| Source engine | TensorRT-LLM 1.3.0rc20, experimental W8A16 weights |
| Source attention backend | VANILLA / PyTorch math SDPA |
| Source KV format | FP16 |
| Destination engine | llama.cpp b11896, Q8_0 GGUF weights |
| Input lengths | 82, 128, 256, 512, 1024, 2048, 4096 tokens |
| Repetitions | 5 per length and destination format |
| Decode | 128 steps per measured run; warmed destination engine |
| Total | 140 successful measured handoffs |

All 140 measured handoffs reported full prompt-token reuse and zero recomputed prompt tokens.

### Handoff latency

Median wall-clock time in milliseconds, calculated per run as source export + direct placement into the destination cache.

| Prompt tokens | FP16 | Q8_0 | Q8 K / Q4 V | Q4_0 |
| ---: | ---: | ---: | ---: | ---: |
| 82 | 1.057 | 1.227 | 1.200 | 1.059 |
| 128 | 1.107 | 1.299 | 1.196 | 1.136 |
| 256 | 1.171 | 1.977 | 1.551 | 1.278 |
| 512 | 1.371 | 2.769 | 2.294 | 1.969 |
| 1024 | 1.833 | 3.356 | 2.779 | 2.397 |
| 2048 | 2.280 | 4.280 | 3.645 | 2.937 |
| 4096 | 3.935 | 6.644 | 5.388 | 4.835 |

Engine loading/unloading, warmup, cache clearing and inference are excluded from the handoff timer. This is a single-GPU experiment, not a measurement of NVLink or RDMA transport.

At 4096 input tokens, the source FP16 cache payload is 84 MiB. The hybrid sliding-window architecture limits the growth of the local cache beyond 512 tokens.

### Inference after handoff

For the FP16 destination cache at 4096 input tokens:

| Metric | Median |
| --- | ---: |
| TensorRT-LLM prefill | 3799.36 ms |
| KV-cache handoff | 3.935 ms |
| First llama.cpp token after handoff | 27.10 ms |
| llama.cpp decode throughput | 35.46 tokens/s |

These measurements establish the current experimental baseline. The source attention backend is diagnostic rather than fully optimized; they do not establish an end-to-end speedup over either standalone engine.

### Numerical sanity checks

The comparison uses full-vocabulary logits at 128 teacher-forced decode steps for each of the seven input lengths (896 paired steps per destination format).

The reference is the **imported FP16 cache in llama.cpp**, not a natively computed llama.cpp cache.

| Destination KV format | Mean KL divergence | Mean logit RMSE | Top-1 agreement |
| --- | ---: | ---: | ---: |
| FP16 | Reference | Reference | Reference |
| Q8_0 | 0.000400 | 0.1266 | 890/896 (99.33%) |
| Q8 K / Q4 V | 0.003258 | 0.3503 | 882/896 (98.44%) |
| Q4_0 | 0.007723 | 0.4676 | 876/896 (97.77%) |

KL measures changes in the output probability distribution; RMSE measures differences in raw logits. These checks quantify additional differences associated with conversion to quantized cache formats. They are not a complete validation of cross-engine numerical equivalence or generation quality.

### Experimental limitations

- Only one model family, one direction of conversion and one GPU architecture have been tested in the current benchmark.
- The GPU-resident data path has not yet been independently verified with Nsight Systems (trace audit: unverified).
- A controlled, same-runtime comparison of buffered and direct-placement implementations is pending. No causal speedup is claimed from measurements on different Colab runtimes.
- Native llama.cpp cache comparisons and CPU/GPU converter equivalence checks remain to be completed.
- The benchmark uses a fixed set of input sequences; results are preliminary, not a general quality or performance guarantee.

## Roadmap

| Milestone | Status |
| --- | --- |
| CPU-based KV-cache conversion | Implemented in experimental prototype |
| GPU-native conversion on one device | Implemented; tested up to 4096 tokens |
| Multi-GPU handoff without host-memory staging | Planned |
| Direct placement during transfer | Single-GPU implementation available in prototype; controlled A/B benchmark and multi-GPU validation pending |
| Heterogeneous inference across GPU architectures and cache formats | Planned |

Near-term work focuses on validating the converter against reference implementations, profiling data movement, optimizing the SM75 prefill path, and testing FP8 on suitable hardware (e.g. NVIDIA L4 / SM89). PCIe P2P and NVLink are the next transport targets; InfiniBand / GPUDirect RDMA is an optional future extension.

## Reproducing the experiments

[Open the benchmark in Colab](https://colab.research.google.com/github/Ferraronp/kv-cache-bridge/blob/sm75-t4-colab-single-gpu/notebooks/Gemma4_T4_KV_Quant_Benchmark.ipynb) and select a T4 GPU. The notebook mounts Drive, clones this branch, and calls the runtime preparation and benchmark modules.

The T4 notebook also includes [prefill A/B and buffered batch benchmarks](docs/sm75-experiments.ru.md).

- `builds_root` defaults to `/content/drive/MyDrive/Colab Notebooks/data/trtllm`. The default also checks `trt-sm75/rc20` at the My Drive root and inside its top-level folders. An explicit `builds_root` accepts a saved build or its parent. A saved build contains `manifest.json`, `runtime-lock.txt`, and the wheel under `artifacts/`. The wheel can also sit alongside the manifest, as in the T512 notebook. The resolver checks Python 3.12, SM75, the pinned TensorRT-LLM revision, and the wheel and lock SHA-256 digests.
- The runner reuses the T512 environment and converted checkpoint under `/content/trt-sm75`. On a fresh runtime it restores the wheel and lock, and converts `Bekten/gemma-4-E4B-it-W8A16` from compressed tensors to ModelOpt W8A16 for TRT. Use `prepared_w8a16` and `existing_gguf` to point to other local copies.
- Use `lengths=LONG_LENGTHS` to reproduce the seven-length matrix. The notebook defaults to four short lengths and the `metrics` export mode. The `sample` and `full` modes also save KV snapshots and raw diagnostic logits.

| Path | Contents |
| --- | --- |
| [notebooks/](notebooks/) | Colab launcher and experiment settings |
| [colab_t4/](colab_t4/) | Runtime setup, model preparation, benchmark workers, trace audit, and ZIP export |
| [native/](native/) | CUDA IPC, quantization kernel, llama.cpp adapter and runner |
| [assets/](assets/) | SHA-256-pinned Linux x86_64 bridge overlay for the official llama.cpp b11896 CUDA 12.8 build |

The notebook uses the prebuilt overlay. The SM75 TensorRT-LLM wheel, model weights, and measurement outputs belong to the runtime or Drive.

## Related projects

- [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)
- [CUDA](https://developer.nvidia.com/cuda-zone)
- [NIXL](https://github.com/ai-dynamo/nixl) — a potential transport integration

This is an independent research project, not an official integration maintained by the upstream projects.
