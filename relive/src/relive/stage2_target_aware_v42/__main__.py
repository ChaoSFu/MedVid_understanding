"""CLI for frozen TAL/Dense Stage 2 V4.2 experiments."""

import argparse
import json

from .sources import DEFAULT_SEED, extract, freeze


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    extraction = modes.add_parser("extract", help="extract targets from the full public question manifest")
    extraction.add_argument("--questions", required=True)
    cohort = modes.add_parser("freeze", help="freeze one shared Stage 1 requirement bank for paired arms")
    cohort.add_argument("--extraction-dir", required=True)
    cohort.add_argument("--plain-bank", required=True)
    cohort.add_argument("--rag-plans", required=True)
    cohort.add_argument("--cohort", choices=("smoke6", "dev90"), required=True)
    cohort.add_argument("--seed", default=DEFAULT_SEED)
    for mode in ("run", "replay"):
        execution = modes.add_parser(mode, help=f"{mode} a frozen A/B/C experiment")
        execution.add_argument("--cohort-dir", required=True)
        execution.add_argument("--config", dest="config_path", required=True)
        execution.add_argument("--cache-dir", required=True)
        if mode == "replay":
            execution.add_argument("--run-dir", dest="replay_run", required=True)
    for command in modes.choices.values():
        command.add_argument("--output-dir", required=True)
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    try:
        if command == "extract":
            result = extract(**args)
        elif command == "freeze":
            result = freeze(**args)
        else:
            from .runner import run
            result = run(**args)
    except (ValueError, RuntimeError, OSError) as error:
        print(json.dumps({"status": "FAIL", "command": command, "error": str(error)}, ensure_ascii=False))
        return 2
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
