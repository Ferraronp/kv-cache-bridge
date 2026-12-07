# KV Cache Bridge

**GPU-native KV-cache conversion between heterogeneous LLM inference engines.**

English | [Русский](README.ru.md)

![Status](https://img.shields.io/badge/status-research%20prototype-orange)
![CUDA](https://img.shields.io/badge/CUDA-GPU%20native-76B900)
![Target GPU](https://img.shields.io/badge/target-SM86%20%2F%20SM89-555555)

> **Experimental branch for RTX 3060 (SM86) and L4 (SM89).** Full GPU runs on these cards are pending. The T4 benchmark is available on the [SM75 branch](https://github.com/Ferraronp/kv-cache-bridge/tree/sm75-t4-colab-single-gpu).

## Resident FP8 experiment on L4

[Open the L4 notebook](https://colab.research.google.com/github/Ferraronp/kv-cache-bridge/blob/l4-resident-kv-fp8/notebooks/Gemma4_L4_Resident_FP8.ipynb) or run `python -m colab_t4.resident` in a Linux CUDA 13 environment. Both models remain loaded during handoff. One TRT KV precision and one llama.cpp KV precision are active at a time.

TRT stores KV in FP16 or unit-scale E4M3FN and computes attention in FP16. llama.cpp b13030 accepts FP16, F8_E4M3, Q8_0, Q4_0 and Q8 K / Q4 V. The default smoke covers 20 runs across lengths 82 and 512. The full preset uses seven lengths, five repeats and 128 decode steps.

The llama.cpp reader reserves real KV slots and exports their device allocations via CUDA IPC. TRT maps the slots before prefill and copies or converts directly from the live pages on the final chunk. The receiver closes only after TRT has synchronized and released its mappings. There is no handoff arena or host KV staging. The report records handoff times, both-resident VRAM snapshots and teacher-forced logit differences against FP16→FP16. Backends still use their own inference workspaces.

The first launch caches the patched llama.cpp adapter and uses the official CUDA 12.8 backend assets. Before loading weights, the preflight checks an FP8 round-trip and a device-to-device copy at a nonzero offset in another process's CUDA allocation. A full GPU run is pending on L4. Available VRAM depends on model allocations, KV context and CUDA workspace.

For additional benchmarks in an existing Colab session, see the [SM89 experiment guide (Russian)](docs/sm89-experiments.ru.md).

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

### Prefill on Ampere and Ada

The runner uses the official TensorRT-LLM 1.3.0rc20 wheel and the T512 prefill configuration. It uses 512-token chunked prefill, a 4352-token TRT context, Efficient SDPA for multi-token chunks, and Math SDPA for single-token steps. The worker caches causal and SWA masks on the GPU and uses fused Triton RMSNorm for eligible FP16 calls. The PLE weight table lives in RAM and only the selected embedding rows cross to CUDA.

The worker captures FP16 NHD pages from `KVCacheManagerV2` inside the last model forward while the request still owns them. It retains all global positions and the last 512 positions for SWA. CUDA IPC keeps those pages' exported data in VRAM across the two engine processes. `metrics` skips KV dumps. `sample` and `full` intentionally download diagnostic KV after decoding.

The Colab worker records kernel checks, prefill chunks and GPU export measurements separately. The historical results below are from the Math SDPA pipeline on T4.

## Historical T4 baseline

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

## Run the benchmark

### L4 on hosted Colab

[Open the notebook](https://colab.research.google.com/github/Ferraronp/kv-cache-bridge/blob/sm86-sm89-single-gpu/notebooks/Gemma4_SM86_SM89_KV_Benchmark.ipynb), select an L4 GPU, and run the cells in order. The notebook downloads the official TensorRT-LLM wheel, the prebuilt llama.cpp runtime, and Gemma 4 weights. Enable the optional Drive mount in the first cell to use weights saved there.

### RTX 3060 on Windows

Use Docker Desktop with the WSL 2 Linux container backend. CUDA 13 requires an NVIDIA R580 or newer driver.

- **One click.** Run [`run-benchmark.bat`](run-benchmark.bat). It attempts to start Docker Desktop if needed, runs the smoke benchmark, and writes a ZIP to the Windows `runs` folder next to the script. Use `run-benchmark.bat --full` for the full benchmark. Failures after the GPU check produce a ZIP with diagnostic logs.
- **Notebook.** Run `run-windows.bat`, then open the [Colab notebook](https://colab.research.google.com/github/Ferraronp/kv-cache-bridge/blob/sm86-sm89-single-gpu/notebooks/Gemma4_SM86_SM89_KV_Benchmark.ipynb). Choose **Connect to local runtime** and paste the token URL printed by Docker. The default port is 9000. Set `KV_BRIDGE_PORT` and use the matching port in the URL as needed.

Both launchers share a Docker volume for the Python environment and caches. The one-click launcher reuses `gemma4-e4b-w8a16-modelopt-from-ct/` and `gemma-4-E4B-it-Q8_0.gguf` from the Windows `models` folder when available and downloads missing weights. A fresh setup needs tens of GiB of disk space.

The smoke profile uses 82 and 512 input tokens, 16 decode steps, and four KV formats. For the full benchmark in the notebook, use `Config(lengths=LONG_LENGTHS, ...)`.

Both cards use the prebuilt llama.cpp b11896 CUDA 12.8 backend and Linux adapter. The notebook selects the conversion cubin by SM and checks CUDA IPC, quantization and Flash Attention. TRT exports FP16 KV across all target cache formats. W8A16 applies to the model weights.

## Related projects

- [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)
- [CUDA](https://developer.nvidia.com/cuda-zone)
- [NIXL](https://github.com/ai-dynamo/nixl) — a potential transport integration

This is an independent research project, not an official integration maintained by the upstream projects.
