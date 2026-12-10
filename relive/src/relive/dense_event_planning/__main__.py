"""Audit, freeze, run, replay and evaluate bounded Dense Captioning experiments."""

import argparse

from relive.storage.artifacts import canonical_json

from .inputs import audit, prepare
from .runner import run
from .review import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    for mode, options in {
        "audit": ("questions", "plain-bank"),
        "prepare": ("audit-dir", "frozen-dir", "scope"),
        "run": ("experiment-dir", "config", "cache-dir"),
        "replay": ("experiment-dir", "config", "cache-dir", "run-dir"),
        "evaluate": ("experiment-dir", "run-dir", "replay-dir"),
    }.items():
        sub = commands.add_parser(mode)
        for option in (*options, "output-dir"):
            sub.add_argument("--" + option, required=True)
    commands.choices["audit"].add_argument("--history-summary")
    commands.choices["run"].add_argument("--smoke-evaluation")
    commands.choices["run"].add_argument("--progress", action="store_true")
    commands.choices["evaluate"].add_argument("--claim-review")
    commands.choices["evaluate"].add_argument("--event-review")
    values = vars(parser.parse_args())
    mode = values.pop("mode")
    if mode == "replay":
        values["replay_of"] = values.pop("run_dir")
    try:
        info = {"audit": audit, "prepare": prepare, "run": run, "replay": run,
                "evaluate": evaluate}[mode](**values)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        print(canonical_json({"mode": mode, "status": "FAIL", "error": str(exc)}), flush=True)
        return 2
    print(canonical_json(info), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
