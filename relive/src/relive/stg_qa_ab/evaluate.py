"""Offline frame-level A/B scoring. This module alone opens STG annotations."""
from __future__ import annotations

from collections import Counter
from decimal import Decimal
import math
from pathlib import Path

from relive.claim_bank.data import rows
from relive.spatial_reliability.common import sha256_path, strict_json_load, write_once
from relive.stage2_single_pass_v41.storage import verify
from relive.stg_spatial_evidence.materialize import READY, seal_output

from .protocol import ARMS, VERSION
from .runner import _required


FORMAT = "relive-stg-qa-ab-offline-eval-v1"
THRESHOLD = 0.5


def _annotations(data: Path, public_manifest_sha256: str) -> tuple[dict, dict]:
    public = data / "stg_v41_inputs"
    _required(sha256_path(public / "manifest.json") == public_manifest_sha256, "STG_QA_EVAL_DATASET_MISMATCH")
    expected = verify(public)["source_files_sha256"]
    annotations_file, index_file = data / "medvidu_trainval_stg.json", data / "stg_source_record_index.jsonl"
    actual = {path.name: sha256_path(path) for path in (annotations_file, index_file)}
    _required(all(actual[name] == expected[name] for name in actual), "STG_QA_EVAL_GT_DIGEST_MISMATCH")
    raw = strict_json_load(annotations_file)
    result = {}
    for index in rows(index_file):
        rid = index["source_record_index"]
        item = raw[index["subset_record_index"]]
        lookup = item["struc_info"][0]["bbox_dict"]
        times = {Decimal(t): b for t, b in lookup.items()}
        _required(rid not in result and len(times) == len(lookup), "STG_QA_EVAL_DUPLICATE_RECORD_OR_TIME")
        result[rid] = index["source_sample_key"], times
    _required(len(result) == len(raw), "STG_QA_EVAL_INCOMPLETE_ANNOTATION_INDEX")
    return result, actual


def _area(box):
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def _intersection(a, b):
    return [max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])]


def _measure(prediction: list[int] | None, gt: list[float]) -> dict:
    if prediction is None:
        return {"emitted": False, "iou": 0.0, "area_ratio": None}
    intersection = _area(_intersection(prediction, gt))
    gt_area, pred_area = _area(gt), _area(prediction)
    return {"emitted": True, "iou": intersection / (gt_area + pred_area - intersection),
            "area_ratio": pred_area / gt_area}


def _score(frame, slots, question, annotated_times) -> dict:
    t = Decimal(str(frame["query_time_seconds"]))
    result = {key: question[key] for key in ("sample_key", "source_record_index", "dataset_name")}
    result.update({key: frame[key] for key in ("sample_id", "query_time_seconds", "evidence_grade")})
    if frame["binding_status"] != READY:
        return {**result, "eval_status": frame["binding_status"]}
    if t not in annotated_times:
        return {**result, "eval_status": "GT_TIME_MISSING"}
    raw_box = annotated_times[t]
    if (not isinstance(raw_box, list) or len(raw_box) != 4
            or any(type(v) not in (float, int) or not math.isfinite(v) for v in raw_box) or not _area(raw_box)):
        return {**result, "eval_status": "GT_BOX_INVALID"}
    gt = _intersection(raw_box, [0, 0, frame["frame_width"], frame["frame_height"]])
    if not _area(gt):
        return {**result, "eval_status": "GT_BOX_OUTSIDE_FRAME"}
    arms = {
        arm: {**slots[arm], **_measure(slots[arm]["xyxy_pixels"], gt)}
        for arm in ARMS
    }
    return {**result, "eval_status": "SCORED", "gt_xyxy": gt, "gt_clipped": gt != raw_box,
            "has_evidence_hint": bool(frame["hints_0_1000"]), "arms": arms}


def _summarize(records: list[dict]) -> dict:
    scored = [entry for entry in records if entry["eval_status"] == "SCORED"]
    n = len(scored)
    metrics = {}
    for arm in ARMS:
        arm_scores = [entry["arms"][arm] for entry in scored]
        emitted = [entry for entry in arm_scores if entry["emitted"]]
        hits = sum(entry["iou"] >= THRESHOLD for entry in arm_scores)
        metrics[arm] = {"emitted": len(emitted), "coverage": len(emitted) / n if n else None,
                        "hits_at_0_5": hits, "recall_at_0_5": hits / n if n else None,
                        "mean_iou_all_missing_zero": sum(entry["iou"] for entry in arm_scores) / n if n else None,
                        "mean_iou_emitted_only": sum(entry["iou"] for entry in emitted) / len(emitted) if emitted else None,
                        "mean_area_ratio_emitted": sum(entry["area_ratio"] for entry in emitted) / len(emitted) if emitted else None}
    b_copies = [entry["arms"]["B"]["exact_hint_copy"] for entry in scored
                if entry["arms"]["B"]["exact_hint_copy"] is not None]
    transitions = Counter()
    for entry in scored:
        a, b = (entry["arms"][arm]["iou"] >= THRESHOLD for arm in ARMS)
        transitions[f"{int(a)}_to_{int(b)}"] += 1
    return {"queries": len(records), "scored_gt_queries": n,
            "eval_status_counts": dict(Counter(entry["eval_status"] for entry in records)),
            "gt_clipped": sum(entry["gt_clipped"] for entry in scored), "arms": metrics,
            "b_minus_a_recall_at_0_5": (metrics["B"]["hits_at_0_5"] - metrics["A"]["hits_at_0_5"]) / n if n else None,
            "b_minus_a_mean_iou": metrics["B"]["mean_iou_all_missing_zero"] - metrics["A"]["mean_iou_all_missing_zero"] if n else None,
            "threshold_transitions_a_to_b": dict(transitions),
            "b_exact_hint_copies": sum(b_copies), "b_predictions_with_hint": len(b_copies),
            "b_exact_hint_copy_rate": sum(b_copies) / len(b_copies) if b_copies else None}


def evaluate(*, run_dir, data_dir, output_dir) -> dict:
    run, data, out = (Path(p).expanduser().resolve() for p in (run_dir, data_dir, output_dir))
    manifest = verify(run)
    _required(manifest["format"] == VERSION and manifest["execution_mode"] == "run", "SEALED_STG_QA_FRESH_RUN_REQUIRED")
    bindings = manifest["identity"]["bindings"]
    spatial = Path(bindings["spatial_root"])
    protected = (run, data, spatial / "full", spatial / "prepared", spatial / "cache",
                 Path(bindings["frame_root"]), Path(manifest["identity"]["cache_directory"]))
    _required(not out.exists() and not any(out.is_relative_to(p) for p in protected),
              "NEW_OUTPUT_DIRECTORY_REQUIRED_OUTSIDE_INPUTS")
    annotations, hashes = _annotations(data, bindings["public_manifest_sha256"])
    records = []
    for question, answer in zip(rows(run / "questions.jsonl"), rows(run / "answers.jsonl"), strict=True):
        key, times = annotations[question["source_record_index"]]
        _required(key == question["sample_key"] == answer["sample_key"], "STG_QA_EVAL_SOURCE_RECORD_MISMATCH")
        a, b = (answer["arms"][arm]["predictions"] for arm in ARMS)
        for frame, slot_a, slot_b in zip(question["queries"], a, b, strict=True):
            _required(frame["sample_id"] == slot_a["sample_id"] == slot_b["sample_id"], "STG_QA_EVAL_QUERY_MISMATCH")
            records.append(_score(frame, {"A": slot_a, "B": slot_b}, question, times))
    overall = _summarize(records)
    _required(overall["scored_gt_queries"] > 0, "STG_QA_EVAL_NO_GT_QUERIES")
    datasets = sorted({entry["dataset_name"] for entry in records})
    report = {
        "format": FORMAT, "status": "PASS", "synthetic_test": manifest["identity"]["synthetic_test"],
        "run_manifest_sha256": sha256_path(run / "manifest.json"), "source_annotation_sha256": hashes,
        "evaluation_unit": "exact_query_timestamp", "threshold": THRESHOLD,
        "gt_used": True, "new_model_calls": 0, "cache_writes": 0, "certificate_writes": 0, "new_verified_count": 0,
        "overall": overall,
        "per_dataset": {dataset: _summarize([row for row in records if row["dataset_name"] == dataset])
                        for dataset in datasets},
    }
    out.mkdir(parents=True)
    write_once(out / "summary.json", report)
    write_once(out / "query_scores.jsonl", records, jsonl=True)
    seal_output(out, ("summary.json", "query_scores.jsonl"), format=FORMAT, status="PASS")
    return report
