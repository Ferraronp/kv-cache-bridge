"""Run a short TRT-only prefill benchmark using the prepared Colab runtime."""
import argparse
from pathlib import Path
from statistics import median

from .config import STATE_DIR, T512_CHUNK_TOKENS, Config, Run
from .experiment_assets import reuse_trt, reuse_trt_checkpoint
from .ipc_util import read_json
from .resident_layout import prompt_ids

LENGTHS = (82, 512, 513)
REPEATS = 2


def run_worker(run, env, model, *, chunked):
    cfg = run.config
    name = "chunked" if chunked else "single-pass"
    cases = [{"id": f"{length}-{repeat}", "length": length, "repeat": repeat}
             for repeat in range(1, REPEATS + 1) for length in LENGTHS]
    controls = run.json(f"{name}.json", {
        "prefill_only": True, "chunked_prefill": chunked, "context": cfg.context,
        "prefill_chunk_tokens": T512_CHUNK_TOKENS if chunked else cfg.context,
        "kv_pool_fraction": cfg.kv_pool_fraction, "warm_seed": cfg.warm_seed,
        "warm_ids": prompt_ids(LENGTHS[0], 1), "warm_steps": 0, "cases": cases,
    })
    output = run.output / name
    run.logged(name, [cfg.trt_python, "-u", "-m", "colab_t4.trt_batch", output, model, controls],
               env=env, timeout=300)
    return read_json(output / "prefill_captures.json")


def summarize(records):
    rows = []
    for length in LENGTHS:
        samples = [row for row in records if row["length"] == length]
        if len(samples) != REPEATS:
            raise RuntimeError(f"Expected {REPEATS} measurements for {length} tokens")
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-chunked", action="store_true", help="Run the 512-token baseline too")
    parser.add_argument("--trt-model", type=Path, help="Path to a cached text-only W8A16 checkpoint")
    parser.add_argument("--output-root", type=Path, default=STATE_DIR / "prefill-smoke")
    args = parser.parse_args()
    run = Run.start(Config(lengths=LENGTHS, repeats=REPEATS, decode_tokens=1, output_root=args.output_root))
    model = reuse_trt_checkpoint(run, args.trt_model)
    env = reuse_trt(run)

    fast = summarize(run_worker(run, env, model, chunked=False))
    report = {"single_pass": fast}
    summary = run.json("summary.json", report)
    if args.compare_chunked:
        baseline = summarize(run_worker(run, env, model, chunked=True))
        report["chunked_512"] = baseline
        report["comparison"] = [{
            "length": current["length"],
            "prefill_wall_speedup": old["prefill_wall_ms"] / current["prefill_wall_ms"],
            "first_tokens_match": old["first_tokens"] == current["first_tokens"],
        } for current, old in zip(fast, baseline, strict=True)]
        run.json("summary.json", report)
    print(f"Summary: {summary}", flush=True)


if __name__ == "__main__":
    main()
