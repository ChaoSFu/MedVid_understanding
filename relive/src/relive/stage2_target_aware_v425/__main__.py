"""Freeze, run, replay, and evaluate prospective TAL and Dense Captioning plans."""

import argparse

from relive.storage.artifacts import canonical_json

from .contract import ARMS
from .inputs import DEFAULT_CONFIG, prepare
from .runner import execute


def _arm_paths(args, allowed):
    result = {}
    for pair in args:
        arm, sep, path = pair.partition("=")
        if arm not in allowed or not sep or not path or arm in result:
            raise ValueError("V425_EXPECTS_UNIQUE_ARM_EQUALS_PATH:" + arm)
        result[arm] = path
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--cohort-dir", required=True)
    prep.add_argument("--experiment-config", default=DEFAULT_CONFIG)
    prep.add_argument("--knowledge-index")
    prep.add_argument("--output-dir", required=True)
    for mode in ("run", "replay"):
        command = commands.add_parser(mode)
        command.add_argument("--experiment-dir", required=True)
        command.add_argument("--arm", choices=ARMS, required=True)
        command.add_argument("--config", dest="config_path", required=True)
        command.add_argument("--cache-dir", required=True)
        command.add_argument("--parent-run", help="sealed E3 run, required for E4 and E5")
        command.add_argument("--no-retry", action="store_true", help="disable the optional E5 retry")
        command.add_argument("--output-dir", required=True)
        if mode == "replay":
            command.add_argument("--run-dir", dest="replay_of", required=True)
    for mode in ("smoke-check", "evaluate"):
        command = commands.add_parser(mode)
        command.add_argument("--experiment-dir", required=True)
        command.add_argument("--run", dest="arm_dirs", action="append", required=True, metavar="ARM=DIR")
        command.add_argument("--replay", dest="replay_dirs", action="append", default=[], metavar="ARM=DIR")
        if mode == "evaluate":
            command.add_argument("--output-dir", required=True)
            command.add_argument("--target-adjudication")
            command.add_argument("--claim-review")
    args = vars(parser.parse_args(argv))
    mode = args.pop("mode")
    try:
        if mode == "prepare":
            result = prepare(**args)
        elif mode in ("run", "replay"):
            result = execute(**args, progress=True)
        else:
            from .report import evaluate, smoke_check

            args["arm_dirs"] = _arm_paths(args["arm_dirs"], ("E0", "E1", *ARMS))
            args["replay_dirs"] = _arm_paths(args["replay_dirs"], ARMS)
            result = (smoke_check if mode == "smoke-check" else evaluate)(**args)
    except (ValueError, RuntimeError, OSError, KeyError, ImportError) as exc:
        print(canonical_json({"status": "FAIL", "mode": mode, "error": str(exc)}), flush=True)
        return 2
    print(canonical_json(result), flush=True)
    return 2 if result["status"] == "FAIL" else 0


if __name__ == "__main__":
    raise SystemExit(main())
