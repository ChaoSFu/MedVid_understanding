"""Freeze, run and review a matched Stage 1 RAG cohort."""

import argparse
import json
from pathlib import Path

from .cohort import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    freeze = commands.add_parser("prepare", help="Select the questions and bind the saved RAG plans")
    freeze.add_argument("--runtime-manifest", required=True, type=Path)
    freeze.add_argument("--rag-plans", required=True, type=Path)
    freeze.add_argument("--rag-traces", required=True, type=Path)
    freeze.add_argument("--per-qa-type", type=int, default=30)
    for mode in ("baseline", "replay"):
        command = commands.add_parser(mode)
        command.add_argument("--cohort-dir", required=True, type=Path)
        command.add_argument("--source-preflight", required=True, type=Path)
        command.add_argument("--source-run", required=True, type=Path)
        command.add_argument("--index-dir", required=True, type=Path)
        command.add_argument("--cache-dir", required=True, type=Path)
        if mode == "baseline":
            command.add_argument("--resume", action="store_true")
        else:
            command.add_argument("--baseline-dir", required=True, type=Path)
    review = commands.add_parser("prepare-review", help="Create an A/B packet without visible arm labels")
    review.add_argument("--cohort-dir", required=True, type=Path)
    review.add_argument("--baseline-dir", required=True, type=Path)
    scoring = commands.add_parser("score-review", help="Decode and aggregate submitted A/B scores")
    scoring.add_argument("--review-dir", required=True, type=Path)
    scoring.add_argument("--decisions", required=True, type=Path)
    for command in commands.choices.values():
        command.add_argument("--output-dir", required=True, type=Path)
    args = vars(parser.parse_args())
    mode = args.pop("mode")
    try:
        if mode == "prepare":
            result = prepare(**args)
        elif mode == "baseline":
            from .runner import baseline
            result = baseline(**args)
        elif mode == "replay":
            from .runner import replay
            result = replay(**args)
        elif mode == "prepare-review":
            from .review import prepare_review
            result = prepare_review(**args)
        else:
            from .review import score
            result = score(**args)
    except (KeyError, OSError, TypeError, ValueError) as error:
        print(json.dumps({"status": "FAIL", "mode": mode, "error": str(error)}, ensure_ascii=False))
        return 2
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
