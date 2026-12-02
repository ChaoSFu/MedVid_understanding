"""Audit saved V4.2.1 results or run and replay V4.2.2."""

import argparse
import json

from .runner import run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for mode in ("audit", "run", "replay"):
        child = commands.add_parser(mode)
        child.add_argument("--cohort-dir", required=True)
        child.add_argument("--baseline-run-dir", required=mode == "audit", help="sealed original V4.2.1 run")
        child.add_argument("--config", dest="config_path", required=True)
        child.add_argument("--output-dir", required=True)
        if mode != "audit":
            child.add_argument("--cache-dir", required=True)
        if mode == "replay":
            child.add_argument("--run-dir", dest="replay_run", required=True)
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    try:
        result = run(**args, audit_only=command == "audit")
    except (ValueError, RuntimeError, OSError, KeyError) as err:
        print(json.dumps({"status": "FAIL", "command": command, "error": str(err)}, ensure_ascii=False))
        return 2
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
