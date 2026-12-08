"""Compare TRT prefill variants and the hybrid on the selected GPU."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from .config import DEFAULT_BUILDS_ROOT, STATE_DIR, TRT_PREFILL_MODES, Config, Run, prefill_controls
from .experiment_assets import probe, reuse_cuda, reuse_models, reuse_trt, reuse_trt_checkpoint
from .experiments import WARM_IDS, Settings, Suite, Vram
from .ipc_util import read_json
from .models import prepare_gguf, prepare_trt_checkpoint
from .resident_assets import prepare_resident_cuda
from .trt_runtime import prepare_trt
from .workflow import stream_logged

SHORT_LENGTHS = (82, 512, 513)
LONG_LENGTHS = (1024, 2048, 4096)
LENGTH_SETS = {"short": SHORT_LENGTHS, "1k-4k": LONG_LENGTHS, "both": SHORT_LENGTHS + LONG_LENGTHS}
REPEATS = 2
VARIANTS = (*TRT_PREFILL_MODES, "hybrid")
PLE_LENGTHS = (82, 4096)
PLE_REPEATS = 5
SWA_LENGTHS = (82, 1024, 4096)
SWA_REPEATS = 3
REPORT_KEYS = {"single-pass": "single_pass", "direct-kv": "direct_kv", "chunked": "chunked_512",
               "hybrid": "hybrid", "swa-fa2": "swa_fa2"}


def trt_assets(run, supplied_model, *, prepare_missing):
    try:
        model = reuse_trt_checkpoint(run, supplied_model)
    except FileNotFoundError:
        if not prepare_missing or supplied_model is not None:
            raise
        model = None
    try:
        env = reuse_trt(run)
    except FileNotFoundError:
        if not prepare_missing:
            raise
        print("Preparing missing TensorRT-LLM runtime dependencies", flush=True)
        env = prepare_trt(run)
    if model is None:
        print(f"Preparing missing W8A16 checkpoint under {run.config.model_cache}", flush=True)
        model = prepare_trt_checkpoint(run, dict(env, HF_HUB_OFFLINE="0", TRANSFORMERS_OFFLINE="0"))
    print(f"TRT checkpoint: {model}", flush=True)
    return model, dict(env, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")


def run_worker(run, env, model, mode, *, ple_device=None, use_flashinfer_swa=False, warm_planned_lengths=False):
    cfg = run.config
    label = mode if ple_device is None else f"ple-{ple_device}"
    if use_flashinfer_swa:
        label = "swa-fa2"
    cases = [{"id": f"{length}-{repeat}", "length": length, "repeat": repeat}
             for repeat in range(1, cfg.repeats + 1) for length in cfg.lengths]
    controls = run.json(f"{label}.json", {
        "prefill_only": True, "context": cfg.context, **prefill_controls(mode, cfg.context),
        "kv_pool_fraction": cfg.kv_pool_fraction, "warm_seed": cfg.warm_seed,
        "warm_ids": WARM_IDS, "warm_steps": 0, "cases": cases,
        "ple_device": ple_device or "cpu", "profile_prefill": ple_device is not None,
        "use_flashinfer_swa": use_flashinfer_swa, "warm_planned_lengths": warm_planned_lengths,
    })
    output = run.output / label
    log = run.output / f"{label}.log"
    print(f"▶ {label} → {log}", flush=True)
    code = stream_logged([cfg.trt_python, "-u", "-m", "colab_t4.trt_batch", output, model, controls],
                         log, env, cfg.trt_timeout)
    if code:
        raise RuntimeError(f"{label} exited with code {code}. See {log}")
    return read_json(output / "prefill_captures.json")


def hybrid_assets(run, env, model, gguf, *, prepare_missing):
    try:
        models = reuse_models(run, model, gguf)
    except FileNotFoundError:
        if not prepare_missing or gguf is not None:
            raise
        print("Downloading the missing llama.cpp GGUF", flush=True)
        gguf = prepare_gguf(run, dict(env, HF_HUB_OFFLINE="0", TRANSFORMERS_OFFLINE="0"))
        models = reuse_models(run, model, gguf)
    try:
        cuda = reuse_cuda(run, env)
    except FileNotFoundError:
        if not prepare_missing:
            raise
        print("Preparing the missing resident llama.cpp CUDA adapter", flush=True)
        prepare_resident_cuda(run, env, ("fp16",))
        cuda = reuse_cuda(run, env)
    return models, cuda


def run_hybrid(run, env, model, gguf, mode, *, prepare_missing=False):
    if run.sm not in ((7, 5), (8, 9)):
        raise RuntimeError("The hybrid benchmark supports buffered SM75 or resident SM89")
    output = run.output / "hybrid"
    output.mkdir()
    print(f"▶ hybrid ({mode}): checking the cached llama.cpp and IPC setup", flush=True)
    config = run.config
    hybrid_run = Run(config, output, run.sm)
    models, cuda = hybrid_assets(hybrid_run, env, model, gguf, prepare_missing=prepare_missing)
    uuid, support, fp8_supported = probe(hybrid_run, cuda, ("fp16",))
    if support["fp16"]["status"] != "passed":
        raise RuntimeError("The llama.cpp FP16 CUDA preflight failed. See the hybrid logs.")
    if run.sm == (7, 5):
        from .batch_buffered import run_size

        rows = []
        hybrid_run = Run(replace(config, repeats=1), output, run.sm)
        with Vram() as vram:
            run_size(hybrid_run, models.trt, env, 1, config.decode_tokens, vram, rows.append,
                     pipelines=("hybrid",), llama_runtime=(models.gguf, cuda, uuid), uniform_only=True, mode=mode)
        measurements = output / "measurements.jsonl"
        measurements.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows))
        return {"trt_prefill_mode": mode, "residency": "sequential_gpu_buffer", "measurements": str(measurements),
                "rows": rows}
    lengths = config.lengths
    settings = Settings(groups=("pipelines",), lengths=lengths, sources=("fp16",), targets=("fp16",),
                        routes=("direct",), repeats=1, tokens=4, stress_transfers=1, extended=False,
                        retain_diagnostics=False, architecture_all_formats=False, numerics_lengths=lengths)
    context = config.context
    with Vram() as vram, TemporaryDirectory(prefix="kv-prefill-hybrid-") as work:
        suite = Suite(hybrid_run, settings, models, cuda, env, uuid, support, vram, fp8_supported)
        suite.context = context
        tmp = Path(work)
        print(f"Hybrid: loading TRT. Log: {output / f'trt-{mode}.log'}", flush=True)
        with suite.trt(tmp, "fp16", context, lengths, mode, prefill_mode=mode, probe_planned_lengths=True) as trt:
            print(f"Hybrid: loading llama.cpp. Log: {output / 'llama-fp16.log'}", flush=True)
            with suite.llama(tmp, "fp16", context, "fp16", trt) as llama:
                print(f"Hybrid: both engines ready, measuring {', '.join(map(str, lengths))} tokens", flush=True)
                suite.pair(trt, llama, tmp, lengths, "fp16", "fp16", {}, False)
    records = (output / "measurements.jsonl").read_text().splitlines()
    return {"trt_prefill_mode": mode, "measurements": str(output / "measurements.jsonl"),
            "rows": [hybrid_summary(json.loads(line)) for line in records]}


def hybrid_summary(row):
    fields = ("length", "pipeline", "ttft_ms", "prefill_ms", "generation_total_ms",
              "first_llama_after_submit_ms", "handoff_wall_ms", "prompt_tokens_reused",
              "prompt_tokens_recomputed")
    summary = {name: row[name] for name in fields if name in row}
    if row.get("prefill_chunks") is not None:
        summary["forward_chunks"] = [c["stop"] - c["start"] for c in row["prefill_chunks"]]
    return summary


def summarize(records, lengths, repeats=REPEATS):
    rows = []
    for length in lengths:
        samples = [row for row in records if row["length"] == length]
        if len(samples) != repeats:
            raise RuntimeError(f"Expected {repeats} measurements for {length} tokens")
        rows.append({
            "length": length,
            "forward_chunks": [[c["stop"] - c["start"] for c in row["prefill_chunks"]] for row in samples],
            "prefill_wall_ms": median(row["prefill_model_wall_ms"] for row in samples),
            "prefill_cuda_event_ms": median(row["prefill_cuda_event_ms"] for row in samples),
            "first_token_wall_ms": median(row["request_first_token_wall_ms"] for row in samples),
            "torch_peak_allocated_mib": max(row["torch_peak_allocated_mib"] for row in samples),
            "torch_peak_reserved_mib": max(row["torch_peak_reserved_mib"] for row in samples),
            "first_tokens": [row["first_token"] for row in samples],
        })
    return rows


def compare_prefill(candidate, baseline):
    return [{
        "length": current["length"],
        "prefill_wall_speedup": old["prefill_wall_ms"] / current["prefill_wall_ms"],
        "first_tokens_match": old["first_tokens"] == current["first_tokens"],
    } for current, old in zip(candidate, baseline, strict=True)]


def run_ple_ab(run, env, model):
    report = {"prefill_mode": "chunked", "chunk_tokens": 512, "repeats": run.config.repeats, "errors": {}}
    for device in ("cpu", "cuda"):
        output = run.output / f"ple-{device}"
        try:
            records = run_worker(run, env, model, "chunked", ple_device=device)
            status = read_json(output / "run_status.json")
            profile = output / "prefill_profile.json"
            report[device] = {
                "rows": summarize(records, run.config.lengths, run.config.repeats),
                "placement": status["ple"], "memory_after_warmup_mib": status["memory_after_warmup_mib"],
                "profile": read_json(profile) if profile.is_file() else [{"error": "No profiler report"}],
            }
        except Exception as exc:
            report["errors"][device] = str(exc)
            print(f"PLE {device} failed: {exc}", flush=True)
        run.json("summary.json", report)
    if "cpu" in report and "cuda" in report:
        report["comparison"] = compare_prefill(report["cuda"]["rows"], report["cpu"]["rows"])
    summary = run.json("summary.json", report)
    print(f"Summary: {summary}", flush=True)
    return 2 if report["errors"] else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", default="single-pass",
                        help=f"Comma-separated subset of {','.join(VARIANTS)}, all, ple-ab, or swa-ab")
    parser.add_argument("--length-set", choices=LENGTH_SETS, default="short",
                        help="short: 82/512/513, 1k-4k: 1024/2048/4096, both: all six lengths")
    parser.add_argument("--compare-chunked", action="store_true", help="Run the 512-token baseline too")
    parser.add_argument("--hybrid-prefill", choices=TRT_PREFILL_MODES, default="direct-kv")
    parser.add_argument("--prepare-missing", action="store_true", help="Download or build missing benchmark assets")
    parser.add_argument("--trt-model", type=Path, help="Path to a cached text-only W8A16 checkpoint")
    parser.add_argument("--builds-root", type=Path, default=DEFAULT_BUILDS_ROOT,
                        help="Directory of the pinned SM75 T512 wheel bundle")
    parser.add_argument("--gguf", type=Path, help="Path to a cached GGUF for the hybrid variant")
    parser.add_argument("--output-root", type=Path, default=STATE_DIR / "prefill-smoke")
    args = parser.parse_args()
    ple_ab = args.variants == "ple-ab"
    swa_ab = args.variants == "swa-ab"
    variants = VARIANTS if args.variants == "all" else tuple(item.strip() for item in args.variants.split(","))
    if swa_ab:
        variants = ("single-pass", "swa-fa2")
        lengths, repeats = SWA_LENGTHS, SWA_REPEATS
    elif ple_ab:
        lengths, repeats = PLE_LENGTHS, PLE_REPEATS
    else:
        if set(variants) - set(VARIANTS) or len(set(variants)) != len(variants):
            parser.error(f"Choose unique variants from {', '.join(VARIANTS)}, all, ple-ab, or swa-ab")
        lengths, repeats = LENGTH_SETS[args.length_set], REPEATS
    if not swa_ab and args.compare_chunked and "chunked" not in variants:
        variants += ("chunked",)
    run = Run.start(Config(lengths=lengths, repeats=repeats, builds_root=args.builds_root,
                           decode_tokens=4, warm_tokens=1, trt_timeout=600 if ple_ab or swa_ab else 300,
                           llama_timeout=180, output_root=args.output_root))
    print(f"Prompt lengths: {', '.join(map(str, lengths))}", flush=True)
    print("Checking the cached TRT runtime and checkpoint", flush=True)
    model, env = trt_assets(run, args.trt_model, prepare_missing=args.prepare_missing)
    if ple_ab:
        return run_ple_ab(run, env, model)

    report = {}
    failures = {}
    for variant in variants:
        try:
            if variant == "hybrid":
                result = run_hybrid(run, env, model, args.gguf, args.hybrid_prefill,
                                    prepare_missing=args.prepare_missing)
            else:
                fa2 = variant == "swa-fa2"
                records = run_worker(run, env, model, "single-pass" if fa2 else variant,
                                     use_flashinfer_swa=fa2, warm_planned_lengths=swa_ab)
                result = summarize(records, lengths, repeats)
            report[REPORT_KEYS[variant]] = result
        except Exception as exc:
            failures[variant] = str(exc)
            report["errors"] = failures
            print(f"{variant} failed: {exc}", flush=True)
        run.json("summary.json", report)
    if "single_pass" in report and "chunked_512" in report:
        report["comparison"] = compare_prefill(report["single_pass"], report["chunked_512"])
    if "direct_kv" in report and "single_pass" in report:
        report["direct_kv_comparison"] = compare_prefill(report["direct_kv"], report["single_pass"])
    if "swa_fa2" in report and "single_pass" in report:
        report["swa_comparison"] = compare_prefill(report["swa_fa2"], report["single_pass"])
    summary = run.json("summary.json", report)
    print(f"Summary: {summary}", flush=True)
    return 2 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
