"""Prepare, run, replay, and evaluate the frozen TAL Action Identity experiment."""

import argparse

from relive.storage.artifacts import canonical_json

from .inputs import DEFAULT_CONFIG, prepare
from .runner import execute


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    cmd = commands.add_parser("prepare")
    cmd.add_argument("--cohort-dir", required=True)
    cmd.add_argument("--knowledge-index")
    cmd.add_argument("--experiment-config", default=DEFAULT_CONFIG)
    cmd.add_argument("--output-dir", required=True)

    for mode in ("run", "replay"):
        cmd = commands.add_parser(mode)
        cmd.add_argument("--experiment-dir", required=True)
        cmd.add_argument("--config", dest="config_path", required=True)
        cmd.add_argument("--cache-dir", required=True)
        cmd.add_argument("--output-dir", required=True)
        cmd.add_argument("--smoke-evaluation", help="required for real TAL30")
        if mode == "replay":
            cmd.add_argument("--run-dir", dest="replay_of", required=True)

    cmd = commands.add_parser("evaluate")
    for option in ("experiment-dir", "run-dir", "output-dir"):
        cmd.add_argument("--" + option, required=True)
    for option in ("replay-dir", "historical-experiment", "historical-run", "review-csv"):
        cmd.add_argument("--" + option)

    cmd = commands.add_parser("audit-history")
    for option in ("cohort-dir", "output-dir"):
        cmd.add_argument("--" + option, required=True)
    cmd.add_argument("--v423-run")
    cmd.add_argument("--v424-run")
    args = vars(parser.parse_args(argv))
    mode = args.pop("mode")
    try:
        if mode == "prepare":
            metrics = prepare(**args)
        elif mode in {"run", "replay"}:
            metrics = execute(**args, progress=True)
        elif mode == "evaluate":
            from .report import evaluate

            metrics = evaluate(**args)
        else:
            from .history import audit_history

            metrics = audit_history(**args)
    except (ValueError, RuntimeError, OSError, KeyError, TypeError, ImportError) as exc:
        print(canonical_json({"status": "FAIL", "mode": mode, "error": str(exc)}), flush=True)
        return 2
    # Preserve the offline report even when the research decision is FAIL/PENDING.
    print(canonical_json(metrics), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
