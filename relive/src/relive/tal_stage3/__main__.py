"""Freeze and execute bounded, GT-free TAL temporal evidence search."""

import argparse

from relive.storage.artifacts import canonical_json

from .acquisition import run
from .evaluate import evaluate
from .freeze import freeze
from .media import media


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode, fields in {
        "freeze":("v44-root","mc-root","selection"),
        "media":("freeze-dir","runtime","scope"),
        "run":("freeze-dir","media-dir","config","cache-dir"),
        "replay":("freeze-dir","media-dir","config","cache-dir","run-dir"),
        "evaluate":("freeze-dir","media-dir","run-dir","replay-dir"),
    }.items():
        sub = modes.add_parser(mode)
        for field in (*fields,"output-dir"):
            sub.add_argument("--"+field,required=True)
    modes.choices["media"].add_argument("--frame-root")
    modes.choices["media"].add_argument("--source-prefix",default="/root/data")
    modes.choices["media"].add_argument("--timestamp-manifest")
    modes.choices["media"].add_argument("--metadata-only",action="store_true")
    modes.choices["run"].add_argument("--smoke-evaluation")
    modes.choices["run"].add_argument("--progress",action="store_true")
    modes.choices["evaluate"].add_argument("--evidence-review")
    values = vars(parser.parse_args())
    mode = values.pop("mode")
    if mode=="replay":
        values["replay_of"] = values.pop("run_dir")
    try:
        result = {"freeze":freeze,"media":media,"run":run,"replay":run,"evaluate":evaluate}[mode](**values)
    except (OSError,ValueError,RuntimeError,KeyError,TypeError) as exc:
        print(canonical_json({"mode":mode,"status":"FAIL","error":str(exc)}),flush=True)
        return 2
    print(canonical_json(result),flush=True)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
