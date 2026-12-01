"""STG A/B answer experiment for a frozen ReliVE-Spatial run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .runner import replay, run


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fresh = commands.add_parser("run", help="Run both arms on the same original frames")
    fresh.add_argument("--evidence-root", type=Path, required=True, help="Contains sealed full and prepared directories")
    fresh.add_argument("--public-dir", type=Path, required=True, help="Sealed stg_v41_inputs directory")
    select = fresh.add_mutually_exclusive_group()
    select.add_argument("--questions-per-dataset", type=int, default=1)
    select.add_argument("--source-record-index", type=int, action="append", help="Repeat to freeze a new cohort")
    exact = commands.add_parser("replay", help="Read the paired cache and compare exact output")
    exact.add_argument("--run-dir", type=Path, required=True)
    validate = commands.add_parser("evaluate", help="Score a frozen paired run against GT offline")
    validate.add_argument("--run-dir", type=Path, required=True)
    validate.add_argument("--data-dir", type=Path, required=True, help="Parent of stg_v41_inputs and annotation files")
    for command in (fresh, exact):
        command.add_argument("--config", type=Path, required=True)
        command.add_argument("--cache-dir", type=Path, required=True)
    for command in (fresh, exact, validate):
        command.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            report = run(evidence_root=args.evidence_root, public_dir=args.public_dir,
                         config_path=args.config, cache_dir=args.cache_dir, output_dir=args.output_dir,
                         per_dataset=args.questions_per_dataset, source_record_indices=args.source_record_index)
        elif args.command == "replay":
            report = replay(run_dir=args.run_dir, config_path=args.config,
                            cache_dir=args.cache_dir, output_dir=args.output_dir)
        else:
            from .evaluate import evaluate
            report = evaluate(run_dir=args.run_dir, data_dir=args.data_dir, output_dir=args.output_dir)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
