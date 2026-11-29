"""CLI for RAG-only Stage 1 batch runs."""

import argparse
import json
import re
import sys

from RAG.stage1_rag.common import new_output, separate_output, write_json
from .runner import QA_TYPES, preflight, run, validate


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    prepare = modes.add_parser("preflight", help="Freeze questions, retrieval and model config without inference")
    prepare.add_argument("--source-preflight", required=True, help="Original v1 smoke preflight, e.g. preflight22")
    prepare.add_argument("--runtime-manifest", required=True, help="Original full question_runtime_manifest.jsonl")
    prepare.add_argument("--qa-type", action="append", required=True, choices=QA_TYPES,
                         help="Repeat to combine tasks. dense_captioning includes both GPT and Gemini labels.")
    for name in ("preflight", "run", "replay", "validate"):
        command = prepare if name == "preflight" else modes.add_parser(name)
        command.add_argument("--index-dir", required=True)
        command.add_argument("--output-dir", required=True)
        if name != "preflight":
            command.add_argument("--preflight-dir", required=True)
        if name in ("replay", "validate"):
            command.add_argument("--run-dir", required=True)
        if name in ("run", "replay"):
            command.add_argument("--cache-dir", required=True)
        if name == "run":
            command.add_argument("--resume", action="store_true")
    return parser


def main():
    args = _parser().parse_args()
    try:
        if args.mode == "preflight":
            result = preflight(args.source_preflight, args.runtime_manifest, args.index_dir, args.output_dir, args.qa_type)
        elif args.mode in ("run", "replay"):
            result = run(args.preflight_dir, args.index_dir, args.cache_dir, args.output_dir,
                         resume=getattr(args, "resume", False), replay_source=getattr(args, "run_dir", None))
        else:
            separate_output(args.output_dir, args.run_dir, args.preflight_dir, args.index_dir)
            result = validate(args.run_dir, args.preflight_dir, args.index_dir)
            write_json(new_output(args.output_dir) / "validation_report.json", result)
    except Exception as exc:
        code = str(exc)
        if not re.fullmatch(r"[A-Z][A-Z0-9_]*", code):
            code = type(exc).__name__
        report = {"status": "FAIL", "error": code, "mode": args.mode, "output_dir": args.output_dir}
        if isinstance(exc, FileNotFoundError):
            report["missing_path"] = exc.filename
        print(json.dumps(report, ensure_ascii=False), file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 2 if args.mode == "run" and result["engineering_gate"] == "FAIL" else 0


if __name__ == "__main__":
    raise SystemExit(main())
