"""Run the L4 FP16/FP8 matrix with both models resident and direct destination IPC."""
import argparse
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import traceback

from .bench_layout import make_control, token_file
from .config import Config, LONG_LENGTHS, Run
from .ipc_util import read_json, snapshot_vram
from .kv_layout import export_layout, save_json
from .models import prepare_models
from .resident_assets import prepare_resident_cuda
from .resident_layout import SOURCE_TYPES, TARGET_FORMATS, prompt_ids
from .run_bench import compare_pair, llama_worker, summarize
from .trt_runtime import prepare_trt
from .workflow import pack_results


def live_request(trt, llama, tmp, case, pair, *, reference=None, diagnostic=False):
    n = case["length"]
    clear, = llama("CLEAR", "CLEAR")
    control = {**case, "offset": 0, "bytes": export_layout(n)[1], "prompt_ids": prompt_ids(n), "first_token": 0}
    (tmp / "request.bin").write_bytes(make_control(control, pair))
    planned, = llama("PLANNED", "PLAN")
    save_json(tmp / "live_case.json", {**case, "pair": pair})
    trt("PLACED", "PREFILL")
    record = read_json(tmp / "trt_result.json")
    if record["prompt_ids"] != control["prompt_ids"] or record["processed"] != n:
        raise RuntimeError("TRT placed KV for a different request")
    timing = record["snapshot"]["export"]
    control["first_token"] = record["first_token"] if reference is None else reference["seed"]
    forced = () if reference is None else reference["tokens"]
    (tmp / "request.bin").write_bytes(make_control(control, pair, forced))
    llama("DONE", "DIAG" if diagnostic else "RUN")
    row = read_json(tmp / "report.json")
    if row["prompt_tokens_reused"] != n or row["prompt_tokens_recomputed"] or row["placement_payload_bytes"] != timing["target_bytes"]:
        raise RuntimeError("The destination did not use the planned live cache")
    kernels = timing["conversion_kernels"]
    row.update(case=case["id"], length=n, repeat=case["repeat"], clear_wall_ms=float(clear),
               plan_wall_ms=float(planned), ipc_map_wall_ms=record["ipc_map_wall_ms"], trt_seed_token=record["first_token"], source_kv_bytes=timing["bytes"],
               placement_wall_ms=timing["wall_ms"], placement_cuda_event_ms=timing["cuda_event_ms"],
               placement_copy_count=timing["d2d_copies"], placement_quant_kernels=kernels,
               quant_gpu_ms=timing["cuda_event_ms"] if kernels else 0,
               trt_prefill_ms=record["prefill_model_wall_ms"], trt_prefill_cuda_ms=record["prefill_cuda_event_ms"],
               trt_prefill_chunks=len(record["prefill_chunks"]), trt_export_wall_ms=0, trt_export_cuda_ms=0)
    return row


def run_pair(run, cuda, models, trt, tmp, cases, source, target, report, baseline, comparisons):
    cfg = run.config
    pair = TARGET_FORMATS[target]
    name = f"{source}_to_{target}"
    fmt = {"source": source, "k": pair[0], "v": pair[1], "status": "started", "runs": []}
    report["formats"][name] = fmt
    args = [cuda.runner, models.gguf, tmp, "-", report["uuid"], cfg.context, *pair, cfg.decode_tokens,
            cfg.warm_tokens, cfg.warm_seed, 0, cuda.cubin]
    try:
        with llama_worker(args, run.output / f"llama-{name}.log", cfg.llama_timeout, on_error=trt.stop, env=cuda.env) as runner:
            load, = runner("READY")
            fmt["llama_load_wall_ms"] = float(load)
            warm, = runner("WARM", "WARM")
            fmt["llama_warm_wall_ms"] = float(warm)
            snapshot_vram(run.output, f"{name}/both_resident", report)
            report["both_resident"] = True
            for case in cases:
                row = live_request(trt, runner, tmp, case, pair)
                if len(row["llama_output_tokens"]) != cfg.decode_tokens:
                    raise RuntimeError("Unexpected number of decode tokens")
                fmt["runs"].append(row)
                print(f"{name} {case['id']}: {row['decode_tokens_per_s']:.2f} tok/s", flush=True)
                save_json(run.output / "run_report.json", report)
                if cfg.compare_logits and case["repeat"] == 1:
                    length = case["length"]
                    ref = baseline.get(length)
                    diag = live_request(trt, runner, tmp, case, pair, reference=ref, diagnostic=True)
                    shape = (cfg.decode_tokens, diag["vocab_size"])
                    logits = tmp / "logits.f32"
                    if logits.stat().st_size != 4 * shape[0] * shape[1]:
                        raise RuntimeError("Unexpected diagnostic logits size")
                    if ref is None:
                        saved = tmp / f"baseline-{length}.f32"
                        logits.replace(saved)
                        baseline[length] = {"path": saved, "shape": shape, "seed": diag["seed_trt_token"],
                                            "tokens": diag["llama_output_tokens"]}
                    else:
                        if shape != ref["shape"]:
                            raise RuntimeError("Diagnostic logits shape disagrees with the FP16 reference")
                        comparisons[f"{name}/{length}"] = compare_pair(ref["path"], logits, shape)
                        save_json(run.output / "full_logit_comparison.json", comparisons)
                        logits.unlink()
        fmt["status"] = "passed"
    except BaseException:
        fmt["status"] = "failed"
        raise


def run_resident(run, cuda, trt_env, models, sources, targets):
    cfg = run.config
    if not sources or len(set(sources)) != len(sources) or any(item not in SOURCE_TYPES for item in sources):
        raise ValueError("Select distinct TRT source formats from fp16 and fp8")
    if not targets or len(set(targets)) != len(targets) or any(item not in TARGET_FORMATS for item in targets):
        raise ValueError("Select distinct llama.cpp target formats")
    if cfg.export_mode != "metrics" or (cfg.compare_logits and (sources[0], targets[0]) != ("fp16", "fp16")):
        raise ValueError("Use metrics export, with FP16→FP16 first when comparing logits")
    # The preflight process loads the CUDA runtime with the prepared library path.
    # The notebook kernel needs only this metadata and can leave VRAM to the workers.
    device = read_json(run.output / "fp8_roundtrip.json")["cuda"]
    trt_env = dict(trt_env, LD_LIBRARY_PATH=os.pathsep.join([trt_env["LD_LIBRARY_PATH"], *cuda.library_dirs]))
    cases = [{"id": f"n{n}-r{r}", "length": n, "repeat": r}
             for n in cfg.lengths for r in range(1, cfg.repeats + 1)]
    report = {"status": "started", "uuid": device["uuid"], "transport": "llama_working_kv_cuda_ipc",
              "both_resident": False, "arena_bytes": 0, "fp8_scale": 1.0, "trt_attention_compute": "fp16_sdpa",
              "formats": {}, "vram": [], "cuda": device,
              "expected_runs": len(cases) * len(sources) * len(targets)}
    report_path = run.output / "run_report.json"
    start = perf_counter()
    try:
        with TemporaryDirectory(prefix="kv-resident-") as work:
            tmp = Path(work)
            baseline, comparisons = {}, {}
            for source in sources:
                output = run.output / f"trt-{source}"
                worker_config = tmp / "trt.json"
                save_json(worker_config, {"resident": True, "source_format": source, "control": str(tmp),
                          "cases": cases, "uuid": device["uuid"], "bridge": str(cuda.bridge), "cubin": str(cuda.cubin),
                          "warm_seed": cfg.warm_seed, "kv_pool_fraction": cfg.kv_pool_fraction,
                          "prefill_chunk_tokens": cfg.prefill_chunk_tokens})
                args = [cfg.trt_python, "-u", "-m", "colab_t4.trt_batch", output, models.trt, worker_config]
                with llama_worker(args, run.output / f"trt-{source}.log", cfg.trt_timeout, env=trt_env) as trt:
                    trt("READY")
                    (tmp / "warm.ids").write_bytes(token_file(read_json(output / "warm_prompt.json")["token_ids"]))
                    snapshot_vram(run.output, f"{source}/trt_resident", report)
                    for target in targets:
                        run_pair(run, cuda, models, trt, tmp, cases, source, target, report, baseline, comparisons)
        report["status"] = "passed"
    except Exception:
        report.update(status="failed", traceback=traceback.format_exc())
        raise
    finally:
        report["total_wall_ms"] = (perf_counter() - start) * 1000
        save_json(report_path, report)
        summarize(run.output, report)
    return report


def benchmark(run, sources=("fp16", "fp8"), targets=tuple(TARGET_FORMATS), *, hf_token=""):
    try:
        if run.sm != (8, 9):
            raise RuntimeError("Select L4 for this resident FP8 experiment")
        trt_env = prepare_trt(run)
        cuda = prepare_resident_cuda(run, trt_env, targets)
        models = prepare_models(run, trt_env, hf_token=hf_token)
        return run_resident(run, cuda, trt_env, models, sources, targets)
    except Exception as exc:
        run.json("resident_failure.json", {"error": str(exc), "traceback": traceback.format_exc()})
        print(f"Diagnostic ZIP: {pack_results(run, include_logs=True)}", file=sys.stderr)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Run the full length and repetition matrix")
    args = parser.parse_args()
    run = Run.start(Config(lengths=LONG_LENGTHS) if args.full else Config.smoke())
    benchmark(run, hf_token=os.environ.get("HF_TOKEN", ""))
    print(f"Results ZIP: {pack_results(run, include_logs=True)}")


if __name__ == "__main__":
    main()
