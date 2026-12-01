"""Freeze and run the STG Stage 2 RAG 2×2 experiment."""

import argparse
import json
from pathlib import Path

from . import ARMS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    preflight = commands.add_parser("preflight", help="Bind saved Stage 1 outputs and freeze Stage 2 retrieval")
    for name in ("cohort-dir", "stage1-no-rag", "index-dir", "config"):
        preflight.add_argument("--" + name, type=Path, required=True)
    for mode in ("run", "replay"):
        command = commands.add_parser(mode)
        command.add_argument("--preflight-dir", type=Path, required=True)
        command.add_argument("--arm", choices=ARMS, required=True)
        command.add_argument("--cache-dir", type=Path, required=True)
        command.add_argument("--limit", type=int)
        if mode == "run":
            command.add_argument("--resume", action="store_true")
        else:
            command.add_argument("--run-dir", dest="replay_from", type=Path, required=True)
    compare = commands.add_parser("compare", help="Compare all four arms on the same selected questions")
    compare.add_argument("--preflight-dir", type=Path, required=True)
    compare.add_argument("--run-root", type=Path, required=True)
    for command in commands.choices.values():
        command.add_argument("--output-dir", type=Path, required=True)
    args = vars(parser.parse_args())
    mode = args.pop("mode")
    try:
        if mode == "preflight":
            from .inputs import prepare
            result = prepare(config_path=args.pop("config"), **args)
        elif mode in ("run", "replay"):
            from .engine import run
            result = run(**args)
        else:
            from .engine import compare as compare_runs
            result = compare_runs(**args)
    except ModuleNotFoundError as error:
        if error.name == "relive" or (error.name or "").startswith("relive."):
            print(json.dumps({"status": "FAIL", "mode": mode, "error": "STG_V41_CHECKOUT_REQUIRED", "module": error.name}))
            return 2
        raise
    except (OSError, ValueError, KeyError) as error:
        print(json.dumps({"status": "FAIL", "mode": mode, "error": str(error)}, ensure_ascii=False))
        return 2
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
