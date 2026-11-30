"""Command-line entry point for STG object evidence search."""
import argparse
import json
import sys

from relive.storage.cache import BudgetExceeded

from .materialize import prepare
from .runner import run


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    prep = commands.add_parser("prepare", help="Freeze exact query-frame bindings without a model")
    for flag in ("data-dir", "claim-run-dir", "claim-replay-dir", "frame-root", "output-dir"):
        prep.add_argument(f"--{flag}", required=True)
    for mode in ("run", "replay"):
        command = commands.add_parser(mode, help="Localize and adapt" if mode == "run" else "Replay without loading a model")
        for flag in ("prepared-dir", "config", "cache-dir", "output-dir"):
            command.add_argument(f"--{flag}", required=True)
        command.add_argument("--questions-per-dataset", type=int, help="Use the first N complete questions per source")
        command.add_argument("--progress-every", type=int, default=10)
        if mode == "run":
            command.add_argument("--max-new-calls", type=int)
            command.add_argument("--resume", action="store_true")
        else:
            command.add_argument("--run-dir", required=True, help="Sealed fresh result to compare byte-for-byte")
    args = parser.parse_args(argv)
    try:
        if args.mode == "prepare":
            summary = prepare(data_dir=args.data_dir, claim_run_dir=args.claim_run_dir,
                              claim_replay_dir=args.claim_replay_dir, frame_root=args.frame_root,
                              output_dir=args.output_dir)
        else:
            summary = run(prepared_dir=args.prepared_dir, config_path=args.config, cache_dir=args.cache_dir,
                          output_dir=args.output_dir, questions_per_dataset=args.questions_per_dataset,
                          progress_every=args.progress_every,
                          max_new_calls=getattr(args, "max_new_calls", None),
                          resume=getattr(args, "resume", False), replay_from=getattr(args, "run_dir", None))
    except BudgetExceeded as exc:
        print(json.dumps({"status": "PAUSED", "reason": str(exc), "output_dir": args.output_dir}), file=sys.stderr)
        return 3
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        print(json.dumps({"status": "FAIL", "reason": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
