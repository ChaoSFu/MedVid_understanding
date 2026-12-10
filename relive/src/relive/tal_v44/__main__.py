"""Run TAL Stage 2 V4.4 against sealed, real MC1 and MC2 controls."""

import argparse

from relive.storage.artifacts import canonical_json
from relive.tal_v43_mc.__main__ import _placement_diagnostic

from .experiment import SCOPES, prepare, run
from .review import evaluate


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="mode", required=True)
    for mode, required in (
        ("prepare", ("historical-root",)),
        ("run", ("experiment-dir", "config", "cache-dir")),
        ("replay", ("experiment-dir", "config", "cache-dir", "run-dir")),
        ("evaluate", ("experiment-dir", "run-dir", "replay-dir")),
    ):
        sub = subs.add_parser(mode)
        for field in (*required, "output-dir"):
            sub.add_argument("--" + field, required=True)
        if mode in {"run", "replay"}:
            sub.add_argument("--scope", choices=SCOPES, required=True)
    subs.choices["run"].add_argument("--progress", action="store_true")
    subs.choices["evaluate"].add_argument("--claim-review-csv")
    subs.choices["evaluate"].add_argument("--target-review-csv")
    args = vars(parser.parse_args(argv))
    mode = args.pop("mode")
    try:
        if mode == "prepare":
            result = prepare(**args)
        elif mode == "evaluate":
            result = evaluate(**args)
        else:
            args["replay_of"] = args.pop("run_dir", None)
            result = run(**args)
    except (OSError, ValueError, RuntimeError, KeyError, ImportError) as exc:
        print(canonical_json({"status": "FAIL", "mode": mode, "error": str(exc), **_placement_diagnostic(exc)}), flush=True)
        return 2
    print(canonical_json(result), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
