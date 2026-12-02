"""Compare independent STG Stage 3 runs and answer with each arm's own evidence."""

import argparse
from collections import Counter
import json
from pathlib import Path

from RAG.stage1_rag.common import file_hash, jsonl, new_output, read_json, seal, separate_output, stable_hash, verify, write_json
from RAG.stage1_rag.runner import _cache_snapshot
from RAG.stage2_rag.arm10.stage3 import FORMAT as BRIDGE_FORMAT, PROVENANCE_FIELDS
from relive.claim_bank.data import load_runtime
from relive.spatial import validate_region
from relive.spatial_reliability.common import runtime_gt_audit
from relive.stage2_single_pass_v41.storage import verify as verify_spatial
from relive.stg_claim_bank_v41.data import DATA_VERSION
from relive.stg_claim_bank_v41.scope import scope_from_question
from relive.stg_qa_ab import runner as qa
from relive.stg_qa_ab.protocol import MAX_IMAGES
from relive.stg_spatial_evidence import materialize as frames, runner as spatial
from relive.storage.artifacts import ArtifactStore
from relive.storage.cache import Budget, CachedInference


ARMS = ("00", "10")
PREPARED = "relive-stg-00-vs-10-stage4-input-v1"
FORMAT = "relive-stg-00-vs-10-stage4-v1"
SAMPLE_FIELDS = ("sample_key", "source_record_index", "dataset_name")
FRAME_FIELDS = ("sample_id", "query_time_seconds", "binding_status", "frame_path", "frame_sha256", "frame_width", "frame_height")
NO_CERTIFICATES = {"certificate_writes": 0, "new_verified_count": 0}


def _load_fresh_stage3(prepared, run):
    queries, source = frames.load_prepared(prepared)
    header = read_json(run / "manifest.json")
    if header.get("format") != spatial.FORMAT or header.get("execution_mode") != "run":
        raise ValueError("INDEPENDENT_SEALED_STAGE3_RUN_REQUIRED")
    result = verify_spatial(run)
    required = {"evidence.jsonl", "protocol.json", "runtime_summary.json"}
    if not required <= result["files"].keys():
        raise ValueError("INDEPENDENT_SEALED_STAGE3_RUN_REQUIRED")
    summary, protocol = (read_json(run / name) for name in ("runtime_summary.json", "protocol.json"))
    if (protocol["prepared_manifest_sha256"] != file_hash(prepared / "manifest.json")
            or result["identity"]["protocol_sha256"] != stable_hash(protocol)
            or result["identity"]["selected_query_ids"] != [row["sample_id"] for row in queries]
            or summary["complete_query_selection"] is not True or summary["gt_used"] is not False
            or summary["query_count"] != len(queries) or summary["synthetic_test"] is not source["synthetic_test"]
            or any(summary[key] != 0 for key in NO_CERTIFICATES)):
        raise ValueError("STAGE3_RUN_NOT_BOUND_TO_FULL_PREPARED_SET")
    evidence = jsonl(run / "evidence.jsonl")
    for query, row in zip(queries, evidence, strict=True):
        if any(row[key] != value for key, value in query.items()):
            raise ValueError("STAGE3_EVIDENCE_FRAME_MISMATCH")
    return {"queries": queries, "source": source, "manifest": result, "protocol": protocol,
            "evidence": {row["sample_id"]: row for row in evidence}}


def _hints(evidence):
    if evidence is None:
        return {"status": "NO_STAGE2_TEMPLATE", "evidence_grade": "NO_ADMITTED_EVIDENCE", "hints_0_1000": [],
                "sufficiency_repair_attempted": False, "residual_search_attempted": False}
    regions = evidence["regions"]
    if len(regions) > 2 or (regions and evidence["binding_status"] != frames.READY):
        raise ValueError("STAGE3_EVIDENCE_REGIONS_INVALID")
    return {**{k: evidence[k] for k in ("status", "evidence_grade", "sufficiency_repair_attempted", "residual_search_attempted")},
            "hints_0_1000": [[round(v * 1000) for v in validate_region(region["xyxy_normalized_0_1"])] for region in regions]}


def _paired_questions(runtime, original, treated, coverage):
    questions = {r["sample_key"]: {**{k: r[k] for k in (*SAMPLE_FIELDS, "question")}, "queries": []} for r in runtime}
    slots = {r["baseline_query_id"]: r for r in coverage}
    new = treated["evidence"]
    if (len(slots) != len(coverage) or slots.keys() != original["evidence"].keys()
            or {r["query_id"] for r in coverage if r["query_id"] is not None} != new.keys()
            or sum(r["query_id"] is not None for r in coverage) != len(new)):
        raise ValueError("STAGE3_PAIRED_QUERY_COVERAGE_MISMATCH")
    same_frame_fields = frames.QUERY_FIELDS - PROVENANCE_FIELDS - {"sample_id", "claim_id"}
    for base in original["queries"]:
        slot = slots[base["sample_id"]]
        q = questions[base["sample_key"]]
        if (any(base[k] != q[k] for k in SAMPLE_FIELDS)
                or any(slot[k] != base[k] for k in (*SAMPLE_FIELDS, "query_time_seconds"))):
            raise ValueError("PAIRED_PUBLIC_QUERY_IDENTITY_MISMATCH")
        arm10 = new.get(slot["query_id"])
        if ((arm10 is not None) != (slot["stage2_status"] == "GENERATED")
                or (arm10 is not None and any(base[k] != arm10[k] for k in same_frame_fields))):
            raise ValueError("STAGE3_ARMS_REQUIRE_SAME_TARGET_TIME_AND_FRAME")
        q["queries"].append({**{k: base[k] for k in FRAME_FIELDS}, "stage2_status_10": slot["stage2_status"],
                             "arms": {"00": _hints(original["evidence"][base["sample_id"]]), "10": _hints(arm10)}})
    for row in questions.values():
        schedule = [frame["query_time_seconds"] for frame in row["queries"]]
        scope = scope_from_question(row["question"])
        if (not 0 < len(schedule) <= MAX_IMAGES or schedule != sorted(set(schedule))
                or schedule != scope["query_times_seconds"] or scope["status"] != "QUESTION_BOUND"):
            raise ValueError(f'PAIRED_STAGE4_SCHEDULE_INVALID:{row["source_record_index"]}')
    return list(questions.values())


def _stage3_summary(queries):
    per_arm = {}
    for arm in ARMS:
        rows = [frame["arms"][arm] for frame in queries]
        with_evidence = sum(bool(row["hints_0_1000"]) for row in rows)
        per_arm[arm] = {"status_counts": dict(Counter(row["status"] for row in rows)),
                        "evidence_grade_counts": dict(Counter(row["evidence_grade"] for row in rows)),
                        "evidence_query_count": with_evidence,
                        "evidence_coverage": with_evidence / len(rows) if rows else None,
                        "r1_attempts": sum(row["sufficiency_repair_attempted"] for row in rows),
                        "r2_attempts": sum(row["residual_search_attempted"] for row in rows)}
    return {"query_count": len(queries), "arms": per_arm}


def prepare(*, stage3_00_root, bridge_dir, stage3_10_run_dir, public_dir, output_dir):
    baseline, bridge, run10, public, out = (Path(p).expanduser().resolve() for p in
        (stage3_00_root, bridge_dir, stage3_10_run_dir, public_dir, output_dir))
    separate_output(out, baseline, bridge, run10, public)
    verify(bridge, BRIDGE_FORMAT)
    old = _load_fresh_stage3(baseline / "prepared", baseline / "full")
    new = _load_fresh_stage3(bridge / "prepared", run10)
    if (new["source"]["identity"]["baseline_prepared_manifest_sha256"] != file_hash(baseline / "prepared" / "manifest.json")
            or {k: v for k, v in old["protocol"].items() if k != "prepared_manifest_sha256"}
                != {k: v for k, v in new["protocol"].items() if k != "prepared_manifest_sha256"}
            or old["manifest"]["backend_fingerprint"] != new["manifest"]["backend_fingerprint"]
            or old["source"]["synthetic_test"] is not new["source"]["synthetic_test"]):
        raise ValueError("MATCHED_STAGE3_CODE_CONFIG_BACKEND_AND_BASELINE_REQUIRED")
    frame_root = old["source"]["identity"]["frame_root"]
    separate_output(out, frame_root)
    source = verify_spatial(public)
    public_sha = file_hash(public / "manifest.json")
    if (source["format"] != DATA_VERSION or set(source["files"]) != frames.DATA_ARTIFACTS
            or any(bank["source"]["identity"]["public_data_manifest_sha256"] != public_sha for bank in (old, new))):
        raise ValueError("MATCHING_SEALED_PUBLIC_STG_DATA_REQUIRED")
    runtime = load_runtime(str(public / "runtime_manifest.jsonl"))
    if len(runtime) != source["sample_count"] or any(q["qa_type"] != "stg" for q in runtime):
        raise ValueError("PUBLIC_STG_QUESTION_COVERAGE_MISMATCH")
    questions = _paired_questions(runtime, old, new, jsonl(bridge / "coverage.jsonl"))
    if runtime_gt_audit(questions)["status"] != "PASS":
        raise ValueError("PAIRED_STAGE4_GT_ISOLATION_FAILED")
    all_frames = [frame for row in questions for frame in row["queries"]]
    report = {"status": "READY", "question_count": len(questions), "all_queries": _stage3_summary(all_frames),
              "common_stage3_inputs": _stage3_summary([q for q in all_frames if q["stage2_status_10"] == "GENERATED"
                                                         and q["binding_status"] == frames.READY]),
              "ready_question_count": sum(any(q["binding_status"] == frames.READY for q in row["queries"]) for row in questions),
              "gt_used": False, "new_model_calls": 0, **NO_CERTIFICATES}
    new_output(out)
    write_json(out / "questions.jsonl", questions, jsonl=True)
    write_json(out / "stage3_comparison.json", report)
    seal(out, PREPARED, public_manifest_sha256=public_sha, synthetic_test=old["source"]["synthetic_test"],
         frame_root=frame_root, protected_paths=list(map(str, (baseline, bridge, run10, public))),
         stage3_manifest_sha256={"00": file_hash(baseline / "full" / "manifest.json"), "10": file_hash(run10 / "manifest.json")})
    return report


def _answers(question, clients, budgets, *, synthetic):
    arms = {}
    for arm in ARMS:
        view = {"question": question["question"], "queries": [
            {**{key: frame[key] for key in FRAME_FIELDS}, "hints_0_1000": frame["arms"][arm]["hints_0_1000"]}
            for frame in question["queries"]
        ]}
        ready = [frame for frame in view["queries"] if frame["binding_status"] == frames.READY]
        arms[arm] = qa._answer_arm(view, ready, "B", clients[arm], budgets[arm], not synthetic)
    return {**{k: question[k] for k in SAMPLE_FIELDS}, "arms": arms}


def run(*, prepared_dir, config_path, cache_dir, output_dir, questions_per_dataset=None, replay_from=None):
    prepared, cache_base, out = (Path(p).expanduser().resolve() for p in (prepared_dir, cache_dir, output_dir))
    source = verify(prepared, PREPARED)
    prior_dir = Path(replay_from).expanduser().resolve() if replay_from else None
    protected = [prepared, source["frame_root"], *source["protected_paths"]]
    if prior_dir:
        protected.append(prior_dir)
    separate_output(out, cache_base, config_path, *protected)
    separate_output(cache_base, config_path, *protected)
    if out.exists():
        raise ValueError("NEW_OUTPUT_DIRECTORY_REQUIRED")
    questions = jsonl(prepared / "questions.jsonl")
    if questions_per_dataset is not None:
        questions = qa._cohort(questions, questions_per_dataset, None)
    if not questions or runtime_gt_audit(questions)["status"] != "PASS":
        raise ValueError("PAIRED_STAGE4_QUESTION_INPUTS_INVALID")
    config = qa._backend_config(config_path)
    synthetic = config["kind"] == "mock"
    if synthetic is not source["synthetic_test"]:
        raise ValueError("SYNTHETIC_MODE_MISMATCH")
    protocol = {"format": FORMAT, "arms": list(ARMS), "backend_config_sha256": stable_hash(config),
                "prepared_sha256": file_hash(prepared / "manifest.json"), "implementation_sha256": file_hash(Path(__file__)),
                "qa_implementation_sha256": qa._implementation_sha256(), "missing_hint_policy": "ANSWER_FROM_ORIGINAL_IMAGES",
                "separate_arm_caches": True}
    cache = cache_base / FORMAT / stable_hash(protocol)
    identity = {"protocol_sha256": stable_hash(protocol), "questions_sha256": stable_hash(questions),
                "cache_directory": str(cache), "public_manifest_sha256": source["public_manifest_sha256"], "synthetic_test": synthetic}
    prior = verify(prior_dir, FORMAT) if prior_dir else None
    if prior and (prior["execution_mode"] != "run" or prior["identity"] != identity):
        raise ValueError("PAIRED_STAGE4_REPLAY_IDENTITY_MISMATCH")
    frame_root = Path(source["frame_root"])
    ready = [[frame for frame in row["queries"] if frame["binding_status"] == frames.READY] for row in questions]
    for group in ready:
        for frame in group:
            spatial._check_frame(frame, frame_root)
    planned = sum(bool(group) for group in ready)
    budgets = {arm: Budget(max(1, planned)) for arm in ARMS}
    clients = dict.fromkeys(ARMS)
    fingerprint, before = None, None
    if planned:
        if prior:
            if not all((cache / arm).is_dir() for arm in ARMS):
                raise ValueError("PAIRED_STAGE4_REPLAY_CACHE_MISSING")
            before = _cache_snapshot(cache)
            backend = spatial._ReplayBackend(prior["backend_fingerprint"], config)
        else:
            backend = qa.make_backend(config)
        if backend.synthetic is not synthetic:
            raise ValueError("BACKEND_SYNTHETIC_MODE_MISMATCH")
        fingerprint = backend.fingerprint()
        inference = spatial._ReadOnlyInference if prior else CachedInference
        clients = {arm: inference(backend, ArtifactStore(cache / arm)) for arm in ARMS}
    new_output(out)
    results = []
    for i, (question, group) in enumerate(zip(questions, ready, strict=True), 1):
        results.append(_answers(question, clients, budgets, synthetic=synthetic))
        for frame in group:
            spatial._check_frame(frame, frame_root)
        if i == 1 or i % 10 == 0 or i == len(questions):
            print(json.dumps({"questions_done": i, "total": len(questions),
                              "new_model_calls_by_arm": {arm: budgets[arm].new_calls for arm in ARMS}}), flush=True)
    write_json(out / "questions.jsonl", questions, jsonl=True)
    write_json(out / "answers.jsonl", results, jsonl=True)
    new_calls = sum(b.new_calls for b in budgets.values())
    if prior and (new_calls or (before is not None and before != _cache_snapshot(cache))
                  or any(file_hash(out / name) != prior["artifacts"][name] for name in ("questions.jsonl", "answers.jsonl"))):
        raise ValueError("PAIRED_STAGE4_EXACT_REPLAY_MISMATCH")
    report = {"status": "COMPLETE", "execution_mode": "replay" if prior else "run", "synthetic_test": synthetic,
              "question_count": len(questions), "query_count": sum(len(q["queries"]) for q in questions),
              "planned_calls_per_arm": planned, "new_model_calls": 0 if synthetic else new_calls,
              "synthetic_backend_calls": new_calls if synthetic else 0,
              "usage_by_arm": {arm: budget.snapshot() for arm, budget in budgets.items()},
              "arm_answer_status_counts": {arm: dict(Counter(r["arms"][arm]["answer_status"] for r in results)) for arm in ARMS},
              "gt_used": False, **NO_CERTIFICATES}
    write_json(out / "protocol.json", protocol)
    write_json(out / "summary.json", report)
    if prior:
        write_json(out / "cache_replay_audit.json", {"status": "PASS", "new_model_calls": 0, "cache_writes": 0,
                   "exact_result_comparison": "PASS", "cache_hits": sum(b.cache_hits for b in budgets.values())})
    seal(out, FORMAT, identity=identity, backend_fingerprint=fingerprint, execution_mode=report["execution_mode"])
    return report


def evaluate(*, run_dir, data_dir, output_dir):
    from relive.stg_qa_ab.evaluate import THRESHOLD, _annotations, _score, _summarize

    fresh, data, out = (Path(p).expanduser().resolve() for p in (run_dir, data_dir, output_dir))
    separate_output(out, fresh, data)
    source = verify(fresh, FORMAT)
    if source["execution_mode"] != "run":
        raise ValueError("SEALED_PAIRED_STAGE4_FRESH_RUN_REQUIRED")
    gt, hashes = _annotations(data, source["identity"]["public_manifest_sha256"])
    labeled = []
    for question, result in zip(jsonl(fresh / "questions.jsonl"), jsonl(fresh / "answers.jsonl"), strict=True):
        key, annotations = gt[question["source_record_index"]]
        if key != question["sample_key"] or any(question[k] != result[k] for k in SAMPLE_FIELDS):
            raise ValueError("PAIRED_STAGE4_EVAL_RECORD_MISMATCH")
        a, b = (result["arms"][arm]["predictions"] for arm in ARMS)
        for frame, pred00, pred10 in zip(question["queries"], a, b, strict=True):
            if any(p[k] != frame[k] for p in (pred00, pred10) for k in ("sample_id", "query_time_seconds")):
                raise ValueError("PAIRED_STAGE4_EVAL_QUERY_MISMATCH")
            row = _score({**frame, **frame["arms"]["10"]}, {"A": pred00, "B": pred10}, question, annotations)
            labeled.append({**row, "stage2_status_10": frame["stage2_status_10"],
                            "stage3_grade_by_arm": {arm: value["evidence_grade"] for arm, value in frame["arms"].items()}})

    def metrics(rows):
        report = _summarize(rows)
        return {"queries": report["queries"], "scored_gt_queries": report["scored_gt_queries"],
                "eval_status_counts": report["eval_status_counts"],
                "arms": {"00": report["arms"]["A"], "10": report["arms"]["B"]},
                "10_minus_00_recall_at_0_5": report["b_minus_a_recall_at_0_5"],
                "10_minus_00_mean_iou": report["b_minus_a_mean_iou"],
                "threshold_transitions_00_to_10": report["threshold_transitions_a_to_b"]}

    overall = metrics(labeled)
    if not overall["scored_gt_queries"]:
        raise ValueError("PAIRED_STAGE4_NO_SCORABLE_GT_QUERIES")
    report = {"status": "PASS", "overall": overall,
              "common_stage3_inputs": metrics([row for row in labeled if row["stage2_status_10"] == "GENERATED"]),
              "no_stage2_template_in_10": metrics([row for row in labeled if row["stage2_status_10"] != "GENERATED"]),
              "threshold": THRESHOLD, "synthetic_test": source["identity"]["synthetic_test"],
              "source_annotation_sha256": hashes, "gt_used": True, "new_model_calls": 0, "cache_writes": 0, **NO_CERTIFICATES}
    for row in labeled:
        row.pop("has_evidence_hint", None)
        row.pop("evidence_grade", None)
        if "arms" in row:
            row["arms"] = {"00": row["arms"]["A"], "10": row["arms"]["B"]}
    new_output(out)
    write_json(out / "summary.json", report)
    write_json(out / "query_scores.jsonl", labeled, jsonl=True)
    seal(out, FORMAT + "-eval", stage4_run_sha256=file_hash(fresh / "manifest.json"))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    paths = {
        "prepare": ("stage3-00-root", "bridge-dir", "stage3-10-run-dir", "public-dir"),
        "run": ("prepared-dir", "config", "cache-dir"),
        "replay": ("prepared-dir", "config", "cache-dir", "run-dir"),
        "evaluate": ("run-dir", "data-dir"),
    }
    for mode, names in paths.items():
        command = commands.add_parser(mode)
        for name in (*names, "output-dir"):
            command.add_argument(f"--{name}", required=True, type=Path)
        if mode in {"run", "replay"}:
            command.add_argument("--questions-per-dataset", type=int)
    args = vars(parser.parse_args())
    mode = args.pop("mode")
    try:
        if mode in {"run", "replay"}:
            args["config_path"] = args.pop("config")
            args["replay_from"] = args.pop("run_dir", None)
            report = run(**args)
        elif mode == "prepare":
            report = prepare(**args)
        else:
            report = evaluate(**args)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        print(json.dumps({"status": "FAIL", "mode": mode, "error": str(error)}, ensure_ascii=False))
        return 2
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
