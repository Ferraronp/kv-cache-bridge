"""Run the notebook's benchmark and export a ZIP from a non-interactive runtime."""
import argparse
import os
from pathlib import Path
import sys
import traceback

from .config import Config, LONG_LENGTHS, Run
from .cuda_assets import prepare_cuda
from .models import GGUF_FILENAME, T512_MODEL_NAME, prepare_models
from .trt_runtime import prepare_trt
from .workflow import pack_results, run_experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Run the full benchmark instead of the smoke test")
    args = parser.parse_args()
    mounted = Path("/models")
    trt_model = mounted / T512_MODEL_NAME
    gguf = mounted / GGUF_FILENAME
    models_config = {
        "prepared_w8a16": trt_model if trt_model.is_dir() else None,
        "existing_gguf": gguf if gguf.is_file() else None,
    }
    config = Config(lengths=LONG_LENGTHS, **models_config) if args.full else Config.smoke(**models_config)
    run = Run.start(config)
    try:
        cuda = prepare_cuda(run)
        trt_env = prepare_trt(run)
        models = prepare_models(run, trt_env, hf_token=os.environ.get("HF_TOKEN", ""))
        result = run_experiment(run, cuda, trt_env, models)
        expected = len(config.lengths) * config.repeats * len(config.formats)
        if result["exit_code"] or result["pipeline_status"] != "passed" or result["measured_cases"] != expected:
            raise RuntimeError(f"Benchmark {result['pipeline_status']}: {result['measured_cases']}/{expected} cases, "
                               f"worker exit code {result['exit_code']}")
    except Exception as exc:
        run.json("headless_failure.json", {"error": str(exc), "traceback": traceback.format_exc()})
        print(f"Diagnostic ZIP: {pack_results(run, include_logs=True)}", file=sys.stderr, flush=True)
        raise
    print(f"Results ZIP: {pack_results(run)}", flush=True)


if __name__ == "__main__":
    main()
