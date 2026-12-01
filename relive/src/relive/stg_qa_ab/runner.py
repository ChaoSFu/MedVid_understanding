"""Freeze a GT-free STG cohort, run paired answers, and replay immutably."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from relive.backends import make_backend
from relive.claim_bank.data import load_runtime, rows
from relive.config import load_config
from relive.spatial import validate_region
from relive.spatial_reliability.common import (
    SpatialReliabilityError, runtime_gt_audit, sha256_path, strict_json_load, write_once,
)
from relive.stage2_single_pass_v41.storage import verify
from relive.stg_claim_bank_v41.data import DATA_VERSION
from relive.stg_spatial_evidence.materialize import DATA_ARTIFACTS, READY, load_prepared, seal_output
from relive.stg_spatial_evidence.runner import FORMAT as SPATIAL_FORMAT
from relive.stg_spatial_evidence.runner import _ReadOnlyInference, _ReplayBackend, _check_frame
from relive.storage.artifacts import ArtifactStore, stable_hash
from relive.storage.cache import Budget, CachedInference
from relive.v2.token_json_constraint import TokenLevelGroundingConstraint

from .protocol import ARMS, MAX_ANSWER_TOKENS, MAX_IMAGES, VERSION, answer_request, decode_boxes, parse_slot


def _required(condition, reason):
    if not condition:
        raise SpatialReliabilityError(reason)


def _cohort(public: list[dict], per_dataset: int, source_record_indices: list[int] | None) -> list[dict]:
    ordered = sorted(public, key=lambda row: row["source_record_index"])
    if source_record_indices is not None:
        indices = set(source_record_indices)
        selection = [row for row in ordered if row["source_record_index"] in indices]
        _required(len(selection) == len(indices) == len(source_record_indices) and bool(selection),
                  "STG_QA_COHORT_SOURCE_INDEX_INVALID")
        return selection
    _required(type(per_dataset) is int and per_dataset > 0, "QUESTIONS_PER_DATASET_MUST_BE_POSITIVE")
    selection, counts = [], Counter()
    for row in ordered:
        dataset = row["dataset_name"]
        if counts[dataset] < per_dataset:
            selection.append(row)
            counts[dataset] += 1
    _required(all(count == per_dataset for count in counts.values()), "STG_QA_COHORT_TOO_FEW_QUESTIONS")
    return selection


def freeze_questions(evidence_root, public_dir, *, per_dataset=1, source_record_indices=None) -> tuple[list[dict], dict]:
    """Read sealed original frames and admitted regions. No annotation sibling is opened."""
    root, public = (Path(p).expanduser().resolve() for p in (evidence_root, public_dir))
    full, prepared = root / "full", root / "prepared"
    full_manifest = verify(full)
    queries, prepared_manifest = load_prepared(prepared)
    full_summary = strict_json_load(full / "runtime_summary.json")
    _required(full_manifest["format"] == SPATIAL_FORMAT and full_manifest["execution_mode"] == "run"
              and full_summary["complete_query_selection"] is True and full_summary["gt_used"] is False
              and set(("evidence.jsonl", "protocol.json", "runtime_summary.json")) <= full_manifest["files"].keys(),
              "SEALED_FULL_GT_FREE_STG_RUN_REQUIRED")
    _required(full_manifest["identity"]["selected_query_ids"] == [q["sample_id"] for q in queries]
              and strict_json_load(full / "protocol.json")["prepared_manifest_sha256"] == sha256_path(prepared / "manifest.json"),
              "STG_QA_UPSTREAM_QUERY_BINDING_MISMATCH")
    public_manifest = strict_json_load(public / "manifest.json")
    public_digest = sha256_path(public / "manifest.json")
    _required(public_manifest["format"] == DATA_VERSION and set(public_manifest["files"]) == DATA_ARTIFACTS
              and prepared_manifest["identity"]["public_data_manifest_sha256"] == public_digest,
              "STG_QA_PUBLIC_SOURCE_MISMATCH")
    verify(public)
    original = load_runtime(str(public / "runtime_manifest.jsonl"))
    _required(bool(original) and all(row["qa_type"] == "stg" for row in original),
              "STG_QA_PUBLIC_STG_RECORDS_REQUIRED")
    selection = _cohort(original, per_dataset, source_record_indices)
    questions = {r["sample_key"]: {f: r[f] for f in ("sample_key", "source_record_index", "dataset_name", "question")}
                 | {"queries": []} for r in selection}
    evidence = rows(full / "evidence.jsonl")
    _required(len(evidence) == len(queries), "STG_QA_EVIDENCE_COUNT_MISMATCH")
    for query, row in zip(queries, evidence):
        key = query["sample_key"]
        if key not in questions:
            continue
        _required(all(row.get(field) == value for field, value in query.items()),
                  "STG_QA_EVIDENCE_FRAME_MISMATCH")
        frame = {f: query[f] for f in ("sample_id", "query_time_seconds", "binding_status", "frame_path",
                                     "frame_sha256", "frame_width", "frame_height")}
        regions = row["regions"]
        _required(len(regions) <= 2 and (not regions or frame["binding_status"] == READY),
                  "STG_QA_EVIDENCE_REGIONS_INVALID")
        frame["hints_0_1000"] = [
            [round(v * 1000) for v in validate_region(region["xyxy_normalized_0_1"])] for region in regions
        ]
        frame["evidence_grade"] = row["evidence_grade"]
        questions[key]["queries"].append(frame)
    for question in questions.values():
        schedule = [row["query_time_seconds"] for row in question["queries"]]
        _required(0 < len(schedule) <= MAX_IMAGES and schedule == sorted(set(schedule)),
                  f"STG_QA_INVALID_IMAGE_SCHEDULE:{question['source_record_index']}")
    bindings = {"spatial_root": str(root), "public_dir": str(public),
                "source_full_manifest_sha256": sha256_path(full / "manifest.json"),
                "public_manifest_sha256": public_digest,
                "frame_root": prepared_manifest["identity"]["frame_root"],
                "upstream_synthetic_test": full_summary["synthetic_test"]}
    return list(questions.values()), bindings


def _implementation_sha256() -> str:
    base = Path(__file__).parent.parent
    files = (
        "stg_qa_ab/protocol.py", "stg_qa_ab/runner.py", "config.py", "spatial.py",
        "storage/artifacts.py", "storage/cache.py", "stg_spatial_evidence/runner.py",
        "v2/token_json_constraint.py", "spatial_reliability/proposal_constraint.py", "backends/local_hf.py",
    )
    return stable_hash({name: sha256_path(base / name) for name in files})


def _backend_config(config_path) -> dict:
    backend = load_config(config_path)["backend"]
    _required(backend["kind"] in {"local_hf", "mock"} and backend.get("max_retries", 0) == 0,
              "STG_QA_ZERO_RETRY_LOCAL_BACKEND_REQUIRED")
    if backend["kind"] == "local_hf":
        _required(backend["generation"]["do_sample"] is False and backend["frame_encoding"] == "source"
                  and backend["image_order"] == "chronological",
                  "STG_QA_GREEDY_CHRONOLOGICAL_ORIGINAL_FRAMES_REQUIRED")
        backend["generation"]["max_new_tokens"] = MAX_ANSWER_TOKENS
    return backend


def _answer_arm(question, frames, arm, inference, budget, constrained) -> dict:
    if not frames:
        decoded, status, call_audit = None, "NO_READY_IMAGES", None
    else:
        request, grammar = answer_request(question, frames, use_hints=arm == "B")
        if constrained:
            call = inference.call_with_token_constraint(request, budget, lambda: TokenLevelGroundingConstraint(grammar))
        else:
            call = inference.call(request, budget)
        decoded, status = decode_boxes(call, grammar, constrained=constrained)
        tokenizer = (call.get("constraint_metadata") or {}).get("tokenizer_binding", {})
        call_audit = {
            "cache_key": call["cache_key"], "raw_response_ref": call["raw_response_ref"],
            "prompt_sha256": sha256(request["prompt"].encode("utf-8")).hexdigest(),
            "frame_ids": request["frame_ids"], "frame_sha256": [frame["frame_sha256"] for frame in frames],
            "prompt_tokens": tokenizer.get("prompt_token_count"),
            "generated_tokens": (call.get("generation_metadata") or {}).get("generated_token_count"),
        }
    predictions = []
    boxes = iter(decoded or [])
    for query in question["queries"]:
        if query["binding_status"] != READY:
            slot = {"status": query["binding_status"], "xyxy_0_1000": None, "xyxy_pixels": None}
        elif decoded is None:
            slot = {"status": "ANSWER_FAILED", "xyxy_0_1000": None, "xyxy_pixels": None}
        else:
            slot = parse_slot(next(boxes), query)
        copy = None
        if arm == "B" and query["hints_0_1000"] and slot["status"] == "PREDICTED":
            copy = slot["xyxy_0_1000"] in query["hints_0_1000"]
        predictions.append({"sample_id": query["sample_id"], "query_time_seconds": query["query_time_seconds"],
                            **slot, "exact_hint_copy": copy})
    return {"answer_status": status, "call": call_audit, "predictions": predictions}


def _execute(questions, bindings, *, config_path, cache_dir, output_dir, prior_dir=None, prior=None) -> dict:
    out, cache_base = (Path(p).expanduser().resolve() for p in (output_dir, cache_dir))
    original = Path(bindings["spatial_root"])
    frame_root = Path(bindings["frame_root"])
    protected = (original / "full", original / "prepared", original / "cache", frame_root,
                 Path(bindings["public_dir"]))
    if prior_dir:
        protected += (prior_dir,)
    _required(not any(p.is_relative_to(root) for p in (out, cache_base) for root in protected)
              and not (out.is_relative_to(cache_base) or cache_base.is_relative_to(out)),
              "STG_QA_OUTPUT_AND_CACHE_MUST_BE_DISTINCT_FROM_INPUTS")
    _required(not out.exists(), "NEW_OUTPUT_DIRECTORY_REQUIRED")
    _required(bool(questions) and runtime_gt_audit(questions)["status"] == "PASS", "STG_QA_GT_ISOLATION_FAILED")
    config = _backend_config(config_path)
    synthetic = config["kind"] == "mock"
    _required(synthetic or not bindings["upstream_synthetic_test"], "STG_QA_SYNTHETIC_UPSTREAM_FORBIDDEN")
    protocol = {
        "format": VERSION, "backend_config_sha256": stable_hash(config),
        "implementation_sha256": _implementation_sha256(), "questions_sha256": stable_hash(questions),
        "same_original_frames_both_arms": True, "hint_type": "TEXT_SEARCH_REGIONS_0_1000",
        "frames_maximum": MAX_IMAGES, "max_answer_tokens": MAX_ANSWER_TOKENS, "max_retries": 0,
    }
    cache = cache_base / VERSION / stable_hash(protocol)
    identity = {"protocol_sha256": stable_hash(protocol), "cache_directory": str(cache),
                "bindings": bindings, "synthetic_test": synthetic}
    if prior:
        _required(prior["identity"] == identity, "STG_QA_REPLAY_IDENTITY_MISMATCH")

    ready_by_question = [[q for q in question["queries"] if q["binding_status"] == READY]
                         for question in questions]
    for ready in ready_by_question:
        for frame in ready:
            _check_frame(frame, frame_root)
    planned = sum(1 + any(q["hints_0_1000"] for q in ready) for ready in ready_by_question if ready)
    budget = Budget(max(1, planned))
    out.mkdir(parents=True)
    write_once(out / "questions.jsonl", questions, jsonl=True)
    write_once(out / "protocol.json", protocol)
    inference, fingerprint = None, None
    if planned:
        if prior:
            _required(cache.is_dir(), "STG_QA_REPLAY_CACHE_DIRECTORY_MISSING")
            backend = _ReplayBackend(prior["backend_fingerprint"], config)
            inference = _ReadOnlyInference(backend, ArtifactStore(cache))
        else:
            backend = make_backend(config)
            inference = CachedInference(backend, ArtifactStore(cache))
        _required(backend.synthetic == synthetic, "STG_QA_BACKEND_MODE_MISMATCH")
        fingerprint = backend.fingerprint()

    results = []
    for index, (question, ready) in enumerate(zip(questions, ready_by_question), 1):
        arms = {arm: _answer_arm(question, ready, arm, inference, budget, not synthetic) for arm in ARMS}
        for frame in ready:
            _check_frame(frame, frame_root)
        results.append({**{key: question[key] for key in ("sample_key", "source_record_index", "dataset_name")},
                        "arms": arms})
        print(json.dumps({"question": index, "total": len(questions), "source_record_index": question["source_record_index"],
                          "a": arms["A"]["answer_status"], "b": arms["B"]["answer_status"],
                          "new_model_calls": budget.new_calls, "cache_hits": budget.cache_hits}), flush=True)
    write_once(out / "answers.jsonl", results, jsonl=True)
    if prior:
        _required(budget.new_calls == 0 and sha256_path(out / "answers.jsonl") == prior["files"]["answers.jsonl"],
                  "STG_QA_EXACT_REPLAY_MISMATCH")
    summary = {
        "status": "COMPLETE", "synthetic_test": synthetic, "question_count": len(questions),
        "query_count": sum(len(q["queries"]) for q in questions),
        "ready_query_count": sum(len(r) for r in ready_by_question),
        "hint_query_count": sum(bool(frame["hints_0_1000"]) for ready in ready_by_question for frame in ready),
        "planned_calls": planned, "usage_this_invocation": budget.snapshot(),
        "arm_answer_status_counts": {arm: dict(Counter(r["arms"][arm]["answer_status"] for r in results)) for arm in ARMS},
        "gt_used": False, "certificate_writes": 0, "new_verified_count": 0,
    }
    audit = {"status": "PASS", "exact_result_comparison": "PASS",
             "new_model_calls": budget.new_calls, "cache_hits": budget.cache_hits, "cache_writes": 0,
             "model_loaded": False} if prior else {"status": "NOT_RUN"}
    write_once(out / "summary.json", summary)
    write_once(out / "cache_replay_audit.json", audit)
    seal_output(out, ("questions.jsonl", "protocol.json", "answers.jsonl", "summary.json", "cache_replay_audit.json"),
                format=VERSION, execution_mode="replay" if prior else "run", identity=identity,
                backend_fingerprint=fingerprint)
    return summary


def run(*, evidence_root, public_dir, config_path, cache_dir, output_dir,
        per_dataset=1, source_record_indices=None) -> dict:
    questions, bindings = freeze_questions(evidence_root, public_dir, per_dataset=per_dataset,
                                           source_record_indices=source_record_indices)
    return _execute(questions, bindings, config_path=config_path, cache_dir=cache_dir, output_dir=output_dir)


def replay(*, run_dir, config_path, cache_dir, output_dir) -> dict:
    prior_dir = Path(run_dir).expanduser().resolve()
    prior = verify(prior_dir)
    _required(prior["format"] == VERSION and prior["execution_mode"] == "run", "SEALED_STG_QA_FRESH_RUN_REQUIRED")
    return _execute(rows(prior_dir / "questions.jsonl"), prior["identity"]["bindings"],
                    config_path=config_path, cache_dir=cache_dir, output_dir=output_dir,
                    prior_dir=prior_dir, prior=prior)
