"""Audit, freeze, generate, replay, and evaluate paired TAL claim sets."""

import argparse

from relive.claim_revalidation.offline import write
from relive.stage2_single_pass_v41.storage import seal
from relive.stage2_target_aware_v42.sources import fresh_output
from relive.storage.artifacts import canonical_json

from .contract import audit
from .review import evaluate
from .workflow import prepare, run


def _placement_diagnostic(error):
    if str(error) != "LOCAL_HF_MODEL_PLACEMENT_FAILURE" or error.__cause__ is None:
        return {}
    cause = error.__cause__
    message = str(cause).casefold()
    signatures = (
        ("CUDA_OUT_OF_MEMORY", ("cuda out of memory", "cuda error: out of memory")),
        ("OUT_OF_MEMORY_DURING_PLACEMENT", ("out of memory",)),
        ("CUDA_INVALID_DEVICE_ORDINAL", ("invalid device ordinal", "device index out of range")),
        ("CUDA_UNAVAILABLE", ("no cuda gpus are available", "no nvidia driver", "not compiled with cuda")),
        ("CUDA_INITIALIZATION_FAILURE", ("cuda driver", "cuda initialization", "cuda error: initialization")),
        ("CUDA_INCOMPATIBLE_BUILD", ("no kernel image", "invalid device function", "not compatible with the current pytorch")),
        ("META_TENSOR_DURING_PLACEMENT", ("copy out of meta tensor",)),
    )
    code = next((label for label, phrases in signatures if any(s in message for s in phrases)), "UNKNOWN_PLACEMENT_FAILURE")
    return {"placement_diagnostic": code, "placement_cause_type": type(cause).__name__}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode, required in {
        "audit": ("config",), "prepare": ("cohort-dir", "index-dir"),
        "run": ("experiment-dir", "config", "cache-dir"),
        "replay": ("experiment-dir", "config", "cache-dir", "run-dir"),
        "evaluate": ("experiment-dir", "run-dir", "replay-dir"),
    }.items():
        command = sub.add_parser(mode)
        for option in (*required, "output-dir"):
            command.add_argument("--" + option, required=True)
    sub.choices["audit"].add_argument("--historical-run", action="append", default=[])
    sub.choices["prepare"].add_argument("--plain-bank")
    sub.choices["run"].add_argument("--progress", action="store_true")
    sub.choices["evaluate"].add_argument("--claim-review-csv")
    sub.choices["evaluate"].add_argument("--target-review-csv")
    args = vars(parser.parse_args(argv))
    mode = args.pop("mode")
    try:
        if mode == "audit":
            out = fresh_output(args["output_dir"], args["config"], *args["historical_run"])
            summary = audit(args["config"], args["historical_run"])
            out.mkdir(parents=True)
            write(out / "root_cause_audit.json", summary)
            seal(out, format=summary["format"])
        elif mode == "prepare":
            summary = prepare(**args)
        elif mode == "evaluate":
            summary = evaluate(**args)
        else:
            args["replay_of"] = args.pop("run_dir", None)
            summary = run(**args)
    except (OSError, ValueError, KeyError, RuntimeError, ImportError) as exc:
        print(canonical_json({"status": "FAIL", "mode": mode, "error": str(exc), **_placement_diagnostic(exc)}), flush=True)
        return 2
    print(canonical_json(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
