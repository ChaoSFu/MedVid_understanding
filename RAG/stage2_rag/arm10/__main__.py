"""Freeze all MedVidU STG records for the existing Stage 2 arm 10 runner."""

import argparse
from collections import Counter
import json
from pathlib import Path

from RAG.stage1_rag.common import file_hash, jsonl, new_output, read_json, seal, separate_output, stable_hash, verify, write_json
from RAG.stage1_rag.protocol import load_questions
from RAG.stage1_rag_v11.batch.runner import RUN as STAGE1_RUN
from RAG.stage2_rag.engine import arm_input, experiment_protocol
from RAG.stage2_rag.inputs import IDENTITY, NO_ACTIVITIES, PREFLIGHT, _frozen_plan, _lookup, config_at
from relive.stg_claim_bank_v41.runner import _no_request_status
from relive.stg_claim_bank_v41.scope import scope_from_question


ARM = "10"
STG_COUNT = 780


def bind_stg_records(questions, plans, expected_count=STG_COUNT):
    stg = sorted((q for q in questions if q["qa_type"] == "stg"), key=lambda q: q["source_record_index"])
    if len(stg) != expected_count:
        raise ValueError(f"EXPECTED_STG_QUESTION_COUNT:{expected_count}:{len(stg)}")
    rag = _lookup(plans)
    if {q["sample_key"] for q in stg} != {key for key, row in rag.items() if row["qa_type"] == "stg"}:
        raise ValueError("STAGE1_STG_COVERAGE_MISMATCH")
    # Arm 10 consumes only the saved RAG requirements. Omit the baseline and
    # retrieval fields so other arms cannot run on this preflight.
    return [
        {**{key: q[key] for key in IDENTITY}, "query_scope": scope_from_question(q["question"]),
         "stage1": {"1": _frozen_plan(q, rag[q["sample_key"]], "rag")}}
        for q in stg
    ]


def prepare(questions_dir, stage1_rag_run, config_path, output_dir, *, expected_count=STG_COUNT):
    questions_root, stage1_root, config_path = map(Path, (questions_dir, stage1_rag_run, config_path))
    separate_output(output_dir, questions_root, stage1_root, config_path)
    sources = {"question_manifest": questions_root / "manifest.json",
               "stage1_run_manifest": stage1_root / "manifest.json", "stage2_config": config_path}
    source_sha = {name: file_hash(path) for name, path in sources.items()}
    questions_manifest = verify(questions_root, "stage1-rag-questions-v1")
    run_manifest = verify(stage1_root, STAGE1_RUN)
    question_path = questions_root / "question_runtime_manifest.jsonl"
    plans_path = stage1_root / "plans.jsonl"
    questions = load_questions(question_path)
    plans = jsonl(plans_path)
    summary = read_json(stage1_root / "generation_summary.json")
    binding = read_json(stage1_root / "binding.json")
    config = config_at(config_path)
    synthetic = config["backend"]["kind"] == "mock"
    if len(questions) != questions_manifest["sample_count"] or any(
        q["dataset_sha256"] != questions_manifest["dataset_sha256"] for q in questions
    ):
        raise ValueError("QUESTION_MANIFEST_BINDING_MISMATCH")
    experiment = run_manifest["experiment_sha256"]
    if (summary["format"] != STAGE1_RUN or summary["status"] != "COMPLETE" or summary["arms"] != ["rag"]
            or len(plans) != summary["plan_count"] or binding["experiment_sha256"] != experiment
            or summary["experiment_sha256"] != experiment):
        raise ValueError("COMPLETE_RAG_STAGE1_BATCH_REQUIRED")
    if any(meta["synthetic_test"] is not synthetic for meta in (run_manifest, binding, summary)):
        raise ValueError("STAGE1_AND_STAGE2_BACKEND_MODE_MISMATCH")
    if (summary["gt_used"] is not False
            or any(summary[k] != 0 for k in ("images_opened", "certificate_writes", "new_verified_count"))):
        raise ValueError("FORBIDDEN_STAGE1_ACTIVITY")

    rows = bind_stg_records(questions, plans, expected_count)
    upstream_counts = Counter(row["stage1"]["1"]["status"] for row in rows)
    stg_summary = summary["by_qa_type"]["stg"]
    if stg_summary["plan_count"] != len(rows) or stg_summary["planning_status_counts"] != upstream_counts:
        raise ValueError("STAGE1_STG_SUMMARY_MISMATCH")
    readiness = Counter(_no_request_status(arm_input(row, ARM)[0], "skip") or "READY" for row in rows)
    input_files = [(question_path, questions_manifest), (plans_path, run_manifest),
                   (stage1_root / "generation_summary.json", run_manifest), (stage1_root / "binding.json", run_manifest)]
    if (any(file_hash(path) != manifest["artifacts"][path.name] for path, manifest in input_files)
            or any(file_hash(path) != source_sha[name] for name, path in sources.items())):
        raise ValueError("PREFLIGHT_INPUT_CHANGED")

    root = new_output(output_dir)
    protocol = experiment_protocol()
    write_json(root / "inputs.jsonl", rows, jsonl=True)
    write_json(root / "config.json", config)
    write_json(root / "protocol.json", protocol)
    return seal(root, PREFLIGHT, status="READY", sample_count=len(rows), arms=[ARM],
        dataset_sha256=questions_manifest["dataset_sha256"], source_sha256=source_sha,
        source_stage1_experiment_sha256=experiment, stage1_comparison="FROZEN_RAG_STAGE1_SINGLE_ARM",
        protocol_sha256=stable_hash(protocol), upstream_status_counts={"1": dict(sorted(upstream_counts.items()))},
        stage2_readiness_counts=dict(sorted(readiness.items())), stage2_eligible_count=readiness["READY"],
        retrieval_status_counts={"DISABLED": len(rows)}, synthetic_test=synthetic, new_model_calls=0,
        cache_writes=0, **NO_ACTIVITIES)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("questions-dir", "stage1-rag-run", "config", "output-dir"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = vars(parser.parse_args())
    try:
        args["config_path"] = args.pop("config")
        result = prepare(**args)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(json.dumps({"status": "FAIL", "error": str(error)}, ensure_ascii=False))
        return 2
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
