"""Bind STG object templates to exact clip-local query frames, without GT."""
from __future__ import annotations

from bisect import bisect_left
from collections import Counter
from decimal import Decimal
import json
from pathlib import Path

from PIL import Image

from relive.claim_bank.data import load_runtime, resolve_path, rows
from relive.spatial_reliability.common import (
    SpatialReliabilityError, runtime_gt_audit, sha256_path, strict_json_load, write_once,
)
from relive.stage2_single_pass_v41.storage import verify
from relive.stg_claim_bank_v41.contract import BATCH_VERSION, SAME_INSTANCE, VISIBLE
from relive.stg_claim_bank_v41.data import DATA_VERSION
from relive.stg_claim_bank_v41.scope import scope_from_question
from relive.storage.artifacts import stable_hash, stable_id


FORMAT = "relive-stg-spatial-input-v1"
TIMEBASE_VERSION = "medvidu-stg-clip-local-source-index-v1"
# Same source-reference units as the E-VQA/TimeLens temporal mappers. The
# metadata fps describes the sampled clip and cannot be used as a source clock.
REFERENCE_HZ = {"CholecTrack20": 25, "CoPESD": 1, "EgoSurgery": 0.5}
DATA_ARTIFACTS = {
    "runtime_manifest.jsonl", "runtime_manifest.provenance.json", "gt_isolation_audit.json",
}
QUERY_FIELDS = {
    "sample_id", "sample_key", "source_record_index", "dataset_name", "claim_id", "claim_type", "predicate",
    "claim_text", "target_label", "query_time_seconds", "nearest_frame_order", "nearest_frame_reference",
    "nearest_frame_time_seconds", "absolute_time_error_seconds", "source_frame_path", "binding_status",
    "frame_path", "frame_sha256", "frame_width", "frame_height", "source_conditioning",
    "source_template_gate_state",
}
READY = "READY"
UNBOUND_STATES = {"QUERY_TIME_NOT_EXACT", "QUERY_TIME_OUT_OF_RANGE", "MISSING_FRAME", "INVALID_FRAME"}


def seal_output(root: Path, filenames, **metadata) -> None:
    manifest = {**metadata, "files": {name: sha256_path(root / name) for name in filenames}}
    write_once(root / "manifest.json", {**manifest, "manifest_sha256": stable_hash(manifest)})


def _verify_claim_pair(run: Path, replay: Path, data_hash: str, runtime: list[dict]) -> dict:
    first, second = verify(run), verify(replay)
    expected_keys = [row["sample_key"] for row in runtime]
    for manifest in (first, second):
        if (manifest["format"] != BATCH_VERSION or manifest["dry_run"] is not False
                or manifest["complete"] is not True or manifest["repair_calls"] != 0
                or manifest["identity"]["data_manifest_sha256"] != data_hash
                or manifest["selected_keys"] != expected_keys
                or not {"claims.jsonl", "claim_bank.jsonl", "cache_replay_audit.json"} <= manifest["files"].keys()):
            raise SpatialReliabilityError("COMPLETE_STG_V3_BANK_REQUIRED")
    if (run == replay or first["identity"] != second["identity"]
            or first["synthetic_test"] is not second["synthetic_test"]
            or any(first["files"][name] != second["files"][name] for name in ("claims.jsonl", "claim_bank.jsonl"))):
        raise SpatialReliabilityError("STG_CLAIM_REPLAY_MISMATCH")
    audit = strict_json_load(replay / "cache_replay_audit.json")
    if (audit["status"] != "PASS" or audit["exact_result_comparison"] != "PASS"
            or audit["new_model_calls"] != 0 or audit["cache_hits"] != len(runtime)):
        raise SpatialReliabilityError("STG_CLAIM_REPLAY_REQUIRED")
    return first


def _object_templates(claims: list[dict], runtime: list[dict]) -> tuple[dict, int]:
    sources = {row["sample_key"]: row for row in runtime}
    templates, excluded, seen = {}, 0, set()
    for claim in claims:
        key = claim["sample_key"]
        source = sources.get(key)
        identity = key, claim["claim_id"]
        if (source is None or claim["source_record_index"] != source["source_record_index"]
                or identity in seen or claim["status"] != "UNVERIFIED"
                or claim["evidence_status"] != "NOT_SEARCHED"):
            raise SpatialReliabilityError("STG_CLAIM_SOURCE_BINDING_INVALID")
        seen.add(identity)
        if (claim["type"], claim["predicate"]) == ("TEMPORAL_EVENT", SAME_INSTANCE):
            excluded += 1
        elif (claim["type"], claim["predicate"]) == ("OBJECT", VISIBLE) and key not in templates:
            templates[key] = claim
        else:
            raise SpatialReliabilityError("STG_CLAIM_KIND_OR_CARDINALITY_INVALID")
    if templates.keys() != sources.keys():
        raise SpatialReliabilityError("ONE_STG_OBJECT_TEMPLATE_PER_QUESTION_REQUIRED")
    return templates, excluded


def _plan_provenance(plans: list[dict], runtime: list[dict], claims: list[dict], templates: dict) -> dict:
    flat, provenance = [], {}
    if len(plans) != len(runtime):
        raise SpatialReliabilityError("STG_PLAN_COVERAGE_INVALID")
    for plan, source in zip(plans, runtime):
        key = source["sample_key"]
        fields = ("sample_key", "source_record_index", "qa_type", "dataset_name", "question")
        if any(plan[field] != source[field] for field in fields) or plan["generation_status"] != "GENERATED":
            raise SpatialReliabilityError("STG_PLAN_PUBLIC_IDENTITY_MISMATCH")
        gate = plan["gate"]
        flat.extend({"sample_key": key, "source_record_index": source["source_record_index"], **claim}
                    for claim in gate["claims"])
        claim_id = templates[key]["claim_id"]
        states = [node["state"] for node in gate["claim_audit"] if node["claim_id"] == claim_id]
        if (len(states) != 1 or states[0] not in {"ACCEPTED_STRUCTURAL", "REVIEW_REQUIRED"}
                or plan["conditioning"] not in {"FROZEN_REQUIREMENTS", "QUESTION_ONLY_UPSTREAM_UNPLANNED"}):
            raise SpatialReliabilityError("STG_OBJECT_TEMPLATE_GATE_STATE_INVALID")
        provenance[key] = {"source_conditioning": plan["conditioning"], "source_template_gate_state": states[0]}
    if flat != claims:
        raise SpatialReliabilityError("STG_FLAT_CLAIM_BANK_MISMATCH")
    return provenance


def _timeline(row: dict) -> list[Decimal]:
    dataset = row["dataset_name"]
    if dataset not in REFERENCE_HZ:
        raise SpatialReliabilityError("STG_TIMEBASE_UNAVAILABLE")
    indices = row["sampled_video_frames"]
    meta = row["metadata"]
    if (not indices or len(indices) != len(row["video"])
            or any(type(index) is not int or index < 0 for index in indices)
            or any(a >= b for a, b in zip(indices, indices[1:]))
            or str(meta.get("input_video_start_frame")) != str(indices[0])
            or str(meta.get("input_video_end_frame")) != str(indices[-1])):
        raise SpatialReliabilityError("STG_FRAME_TIMEBASE_METADATA_MISMATCH")
    hz = Decimal(str(REFERENCE_HZ[dataset]))
    return [(index - indices[0]) / hz for index in indices]


def _index_at(times: list[Decimal], requested: Decimal) -> int:
    right = bisect_left(times, requested)
    if right == 0:
        return 0
    if right == len(times):
        return right - 1
    return right if times[right] - requested < requested - times[right - 1] else right - 1


def _inspect_image(path: Path) -> dict:
    if not path.is_file():
        return {"binding_status": "MISSING_FRAME"}
    try:
        with Image.open(path) as image:
            width, height = image.size
            if getattr(image, "n_frames", 1) != 1:
                return {"binding_status": "INVALID_FRAME"}
            image.verify()
        digest = sha256_path(path)
    except (OSError, ValueError, Image.DecompressionBombError):
        return {"binding_status": "INVALID_FRAME"}
    return {"binding_status": READY, "frame_path": str(path), "frame_sha256": digest,
            "frame_width": width, "frame_height": height}


def _bind_question(row: dict, claim: dict, frame_root: Path, checked: dict) -> list[dict]:
    scope = scope_from_question(row["question"])
    label = scope["target_label"]
    times = scope["query_times_seconds"]
    expected_binding = {
        "target_label": label, "kind": "PER_QUERY_TIME", "parameters": ["t"],
        "eligible_query_times_seconds": times, "basis": "QUESTION_QUERY_GRID", "frame_binding": "UNBOUND",
    }
    quoted_label = json.dumps(label, ensure_ascii=False)
    if (scope["status"] != "QUESTION_BOUND" or claim["query_binding"] != expected_binding
            or claim["text"] != f"The target {quoted_label} is visible at time t."
            or claim["requires"] or claim["alternative_to"] or claim["role"] != "TARGET"):
        raise SpatialReliabilityError(f'STG_OBJECT_QUERY_BINDING_INVALID:{row["source_record_index"]}')
    timeline = _timeline(row)
    bound = []
    for seconds in times:
        requested = Decimal(str(seconds))
        pos = _index_at(timeline, requested)
        result = {
            "sample_id": stable_id("stg-query", [row["sample_key"], claim["claim_id"], seconds]),
            "sample_key": row["sample_key"], "source_record_index": row["source_record_index"],
            "dataset_name": row["dataset_name"], "claim_id": claim["claim_id"],
            "claim_type": "OBJECT", "predicate": VISIBLE,
            "claim_text": f"The target {quoted_label} is visible in this frame.",
            "target_label": label, "query_time_seconds": seconds,
            "nearest_frame_order": pos, "nearest_frame_reference": row["sampled_video_frames"][pos],
            "nearest_frame_time_seconds": float(timeline[pos]),
            "absolute_time_error_seconds": float(abs(timeline[pos] - requested)),
            "source_frame_path": row["video"][pos], "binding_status": "QUERY_TIME_NOT_EXACT",
            "frame_path": None, "frame_sha256": None, "frame_width": None, "frame_height": None,
        }
        if requested < timeline[0] or requested > timeline[-1]:
            result["binding_status"] = "QUERY_TIME_OUT_OF_RANGE"
        elif timeline[pos] == requested:
            source_path = result["source_frame_path"]
            if not source_path.startswith("/root/data/"):
                raise SpatialReliabilityError("EXPECTED_PUBLIC_FRAME_PATH_PREFIX")
            path = resolve_path(source_path, str(frame_root))
            if path not in checked:
                checked[path] = _inspect_image(path)
            result.update(checked[path])
        bound.append(result)
    return bound


def prepare(*, data_dir, claim_run_dir, claim_replay_dir, frame_root, output_dir) -> dict:
    data, run, replay, media, out = (Path(p).expanduser().resolve() for p in
                                    (data_dir, claim_run_dir, claim_replay_dir, frame_root, output_dir))
    if any(out.is_relative_to(source) for source in (data, run, replay, media)):
        raise SpatialReliabilityError("OUTPUT_MUST_BE_SEPARATE_FROM_INPUTS")
    if out.exists():
        raise SpatialReliabilityError("NEW_OUTPUT_DIRECTORY_REQUIRED")
    if not media.is_dir():
        raise SpatialReliabilityError("FRAME_ROOT_NOT_FOUND")
    # Restrict verification to the public projection. Do not open the raw QA
    # subset or original-record index referenced in source_files_sha256.
    public_manifest = strict_json_load(data / "manifest.json")
    if public_manifest.get("format") != DATA_VERSION or set(public_manifest["files"]) != DATA_ARTIFACTS:
        raise SpatialReliabilityError("PUBLIC_STG_PROJECTION_REQUIRED")
    verify(data)
    runtime = load_runtime(str(data / "runtime_manifest.jsonl"))
    if (len(runtime) != public_manifest["sample_count"] or not runtime
            or any(r["qa_type"] != "stg" or r["dataset_sha256"] != public_manifest["original_dataset_sha256"]
                   for r in runtime)):
        raise SpatialReliabilityError("STG_PROJECTION_COVERAGE_INVALID")
    data_hash = sha256_path(data / "manifest.json")
    claim_manifest = _verify_claim_pair(run, replay, data_hash, runtime)
    claims = rows(run / "claims.jsonl")
    templates, excluded = _object_templates(claims, runtime)
    provenance = _plan_provenance(rows(run / "claim_bank.jsonl"), runtime, claims, templates)
    checked = {}
    queries = [
        {**query, **provenance[row["sample_key"]]}
        for row in runtime
        for query in _bind_question(row, templates[row["sample_key"]], media, checked)
    ]
    audit = runtime_gt_audit(queries)
    if audit["status"] != "PASS":
        raise SpatialReliabilityError("STG_QUERY_GT_ISOLATION_FAILED")
    summary = {
        "format": FORMAT, "status": "COMPLETE", "question_count": len(runtime),
        "object_template_count": len(templates), "excluded_temporal_template_count": excluded,
        "query_count": len(queries), "binding_status_counts": dict(Counter(r["binding_status"] for r in queries)),
        "query_counts_by_dataset": dict(Counter(r["dataset_name"] for r in queries)),
        "question_counts_by_template_gate_state": dict(Counter(
            r["source_template_gate_state"] for r in provenance.values()
        )),
        "timebase_version": TIMEBASE_VERSION, "source_reference_hz": REFERENCE_HZ,
        "nearest_substitution_allowed": False, "synthetic_test": claim_manifest["synthetic_test"],
        "gt_used": False, "new_model_calls": 0, "certificate_writes": 0, "new_verified_count": 0,
    }
    identity = {
        "public_data_manifest_sha256": data_hash,
        "claim_run_manifest_sha256": sha256_path(run / "manifest.json"),
        "claim_replay_manifest_sha256": sha256_path(replay / "manifest.json"),
        "claim_templates_sha256": claim_manifest["files"]["claims.jsonl"],
        "frame_root": str(media),
        "timebase_version": TIMEBASE_VERSION,
    }
    out.mkdir(parents=True)
    write_once(out / "query_manifest.jsonl", queries, jsonl=True)
    write_once(out / "gt_isolation_audit.json", audit)
    write_once(out / "prepare_summary.json", summary)
    seal_output(out, ("query_manifest.jsonl", "gt_isolation_audit.json", "prepare_summary.json"),
                format=FORMAT, identity=identity, synthetic_test=summary["synthetic_test"],
                query_count=len(queries))
    return summary


def load_prepared(root: Path) -> tuple[list[dict], dict]:
    manifest = verify(root)
    if (manifest["format"] != FORMAT or manifest["identity"]["timebase_version"] != TIMEBASE_VERSION
            or "query_manifest.jsonl" not in manifest["files"]):
        raise SpatialReliabilityError("SEALED_STG_SPATIAL_INPUT_REQUIRED")
    queries = rows(root / "query_manifest.jsonl")
    ids = {r["sample_id"] for r in queries}
    if len(queries) != manifest["query_count"] or len(ids) != len(queries) or not queries:
        raise SpatialReliabilityError("STG_QUERY_COVERAGE_INVALID")
    if runtime_gt_audit(queries)["status"] != "PASS":
        raise SpatialReliabilityError("STG_QUERY_GT_ISOLATION_FAILED")
    for row in queries:
        if row.keys() != QUERY_FIELDS:
            raise SpatialReliabilityError("STG_QUERY_FIELDS_INVALID")
        expected_id = stable_id("stg-query", [row["sample_key"], row["claim_id"], row["query_time_seconds"]])
        state = row["binding_status"]
        media = (row["frame_path"], row["frame_sha256"], row["frame_width"], row["frame_height"])
        if (row["sample_id"] != expected_id or (row["claim_type"], row["predicate"]) != ("OBJECT", VISIBLE)
                or (state == READY and (None in media or row["absolute_time_error_seconds"] != 0))
                or (state != READY and (state not in UNBOUND_STATES or media != (None, None, None, None)))
                or row["claim_text"] !=
                f'The target {json.dumps(row["target_label"], ensure_ascii=False)} is visible in this frame.'):
            raise SpatialReliabilityError("STG_QUERY_ROW_BINDING_INVALID")
    return queries, manifest
