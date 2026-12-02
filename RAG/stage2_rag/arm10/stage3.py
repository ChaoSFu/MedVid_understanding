"""Bind arm 10 to the same STG Stage 3 frames used by the sealed 00 baseline."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from RAG.stage1_rag.common import file_hash, jsonl, new_output, read_json, seal, separate_output, stable_hash, verify, write_json
from RAG.stage2_rag.engine import RUN as STAGE2_RUN, arm_input
from RAG.stage2_rag.inputs import IDENTITY, load_preflight
from relive.config import load_config
from relive.spatial_reliability.common import runtime_gt_audit
from relive.stage2_single_pass_v41.storage import verify as verify_spatial
from relive.stg_claim_bank_v41.contract import SAME_INSTANCE, VISIBLE
from relive.stg_spatial_evidence import materialize as frames, runner as spatial
from relive.storage.artifacts import stable_id


FORMAT = "relive-stg-arm10-stage3-bridge-v1"
REUSE_FORMAT = "relive-stg-arm10-stage3-reused-v1"
PROVENANCE_FIELDS = {"source_conditioning", "source_template_gate_state"}
NO_ACTIVITY = {"gt_used": False, "new_model_calls": 0, "cache_writes": 0,
               "certificate_writes": 0, "new_verified_count": 0}


def load_stage2(preflight, run, replay):
    manifest, frozen, _ = load_preflight(preflight)
    if manifest["arms"] != ["10"] or manifest["stage1_comparison"] != "FROZEN_RAG_STAGE1_SINGLE_ARM":
        raise ValueError("SEALED_SINGLE_ARM_10_PREFLIGHT_REQUIRED")
    first, second = verify(run, STAGE2_RUN), verify(replay, STAGE2_RUN)
    job = {"arm": "10", "experiment_sha256": file_hash(preflight / "manifest.json"),
           "selected_keys": [row["sample_key"] for row in frozen]}
    if (first["job"] != job or second["job"] != job or first["execution_mode"] != "run"
            or second["execution_mode"] != "replay" or first["backend_fingerprint"] != second["backend_fingerprint"]
            or first["synthetic_test"] is not manifest["synthetic_test"]
            or second["synthetic_test"] is not manifest["synthetic_test"]
            or any(first["artifacts"][name] != second["artifacts"][name] for name in ("claims.jsonl", "claim_bank.jsonl"))):
        raise ValueError("STAGE2_FRESH_REPLAY_BINDING_MISMATCH")
    plans = jsonl(run / "claim_bank.jsonl")
    for source, plan in zip(frozen, plans, strict=True):
        public, _ = arm_input(source, "10")
        if (any(plan[key] != public[key] for key in (*IDENTITY, "requirements", "requirements_sha256", "query_scope",
                                                       "upstream_status", "conditioning"))
                or plan["stage2_retrieval_status"] != "DISABLED" or plan["stage2_knowledge_ids"] != []
                or plan["stage2_context_sha256"] != stable_hash([])):
            raise ValueError("STAGE2_PLAN_OR_RETRIEVAL_BINDING_MISMATCH")
    flat = [{"sample_key": row["sample_key"], **claim}
            for row in plans for claim in (row["gate"] or {}).get("claims", [])]
    if flat != jsonl(run / "claims.jsonl"):
        raise ValueError("STAGE2_FLAT_CLAIM_EXPORT_MISMATCH")
    audit = read_json(replay / "cache_replay_audit.json")
    if ("cache_replay_audit.json" not in second["artifacts"] or audit["status"] != "PASS" or audit["arm"] != "10"
            or audit["exact_result_comparison"] is not True or audit["cache_bytes_unchanged"] is not True
            or audit["new_model_calls"] != 0 or audit["cache_hits"] != sum(row["call"] is not None for row in plans)):
        raise ValueError("EXACT_ZERO_CALL_STAGE2_REPLAY_REQUIRED")
    return manifest, first, plans


def _target(plan):
    gate = plan["gate"] or {}
    claims = gate.get("claims", [])
    if plan["generation_status"] != "GENERATED":
        if claims:
            raise ValueError("NON_GENERATED_STAGE2_ROW_HAS_CLAIMS")
        return None, None
    targets = [claim for claim in claims if claim["predicate"] == VISIBLE]
    if len(targets) != 1 or any(
        (c["type"], c["predicate"]) not in {("OBJECT", VISIBLE), ("TEMPORAL_EVENT", SAME_INSTANCE)}
        or c["status"] != "UNVERIFIED" or c["evidence_status"] != "NOT_SEARCHED" for c in claims
    ):
        raise ValueError("STG_TARGET_TEMPLATE_REQUIRED")
    target = targets[0]
    scope = plan["query_scope"]
    label = scope["target_label"]
    expected_binding = {"target_label": label, "kind": "PER_QUERY_TIME", "parameters": ["t"],
                        "eligible_query_times_seconds": scope["query_times_seconds"],
                        "basis": "QUESTION_QUERY_GRID", "frame_binding": "UNBOUND"}
    states = [audit["state"] for audit in gate["claim_audit"] if audit["claim_id"] == target["claim_id"]]
    if (target["query_binding"] != expected_binding or target["requires"] or target["alternative_to"]
            or target["role"] != "TARGET" or len(states) != 1 or states[0] not in {"ACCEPTED_STRUCTURAL", "REVIEW_REQUIRED"}
            or target["text"] != f'The target {json.dumps(label, ensure_ascii=False)} is visible at time t.'):
        raise ValueError("STG_TARGET_TEMPLATE_BINDING_INVALID")
    return target, states[0]


def _same_query_inputs(a, b):
    return {k: v for k, v in a.items() if k not in PROVENANCE_FIELDS} == {
        k: v for k, v in b.items() if k not in PROVENANCE_FIELDS
    }


def bind_queries(plans, baseline_queries):
    by_question = defaultdict(list)
    for row in baseline_queries:
        by_question[row["sample_key"]].append(row)
    if {row["sample_key"] for row in plans} != by_question.keys() or len(plans) != len(by_question):
        raise ValueError("BASELINE_AND_ARM10_COHORT_MISMATCH")
    active, coverage = [], []
    for plan in plans:
        key = plan["sample_key"]
        scope = plan["query_scope"]
        original = by_question[key]
        times = [row["query_time_seconds"] for row in original]
        if (scope["status"] != "QUESTION_BOUND" or times != scope["query_times_seconds"] or len(set(times)) != len(times)
                or any(row["target_label"] != scope["target_label"]
                       or row["source_record_index"] != plan["source_record_index"] for row in original)):
            raise ValueError(f'BASELINE_TARGET_OR_QUERY_GRID_MISMATCH:{plan["source_record_index"]}')
        template, template_state = _target(plan)
        for row in original:
            record = {k: row[k] for k in ("sample_key", "source_record_index", "dataset_name", "query_time_seconds")}
            query = None
            if template is not None:
                claim_id = template["claim_id"]
                query = {**row, "sample_id": stable_id("stg-query", [key, claim_id, row["query_time_seconds"]]),
                         "claim_id": claim_id, "source_conditioning": plan["conditioning"],
                         "source_template_gate_state": template_state}
                active.append(query)
            coverage.append({**record, "stage2_status": plan["generation_status"], "baseline_query_id": row["sample_id"],
                             "query_id": query["sample_id"] if query else None,
                             "binding_status": row["binding_status"] if query else "NO_STAGE2_TEMPLATE",
                             "baseline_input_equal": query is not None and _same_query_inputs(row, query)})
    return active, coverage


def prepare(*, stage2_preflight_dir, stage2_run_dir, stage2_replay_dir, baseline_prepared_dir, output_dir):
    preflight, run, replay, baseline, out = (Path(p).expanduser().resolve() for p in
        (stage2_preflight_dir, stage2_run_dir, stage2_replay_dir, baseline_prepared_dir, output_dir))
    separate_output(out, preflight, run, replay, baseline)
    source, run_manifest, plans = load_stage2(preflight, run, replay)
    baseline_queries, baseline_manifest = frames.load_prepared(baseline)
    if source["synthetic_test"] is not baseline_manifest["synthetic_test"]:
        raise ValueError("SYNTHETIC_MODE_MISMATCH")
    separate_output(out, baseline_manifest["identity"]["frame_root"])
    queries, coverage = bind_queries(plans, baseline_queries)
    audit = runtime_gt_audit(queries)
    if not queries or audit["status"] != "PASS":
        raise ValueError("STG_ARM10_QUERY_INPUTS_INVALID")
    counts = Counter(row["binding_status"] for row in queries)
    identity = {**baseline_manifest["identity"],
                "baseline_prepared_manifest_sha256": file_hash(baseline / "manifest.json"),
                "claim_run_manifest_sha256": file_hash(run / "manifest.json"),
                "claim_replay_manifest_sha256": file_hash(replay / "manifest.json"),
                "claim_templates_sha256": run_manifest["artifacts"]["claims.jsonl"],
                "stage2_preflight_manifest_sha256": file_hash(preflight / "manifest.json")}
    summary = {"format": FORMAT, "status": "READY", "arm": "10", "synthetic_test": source["synthetic_test"],
               "full_question_count": len(plans), "full_query_count": len(coverage),
               "stage2_question_status_counts": dict(Counter(row["generation_status"] for row in plans)),
               "stage2_query_status_counts": dict(Counter(row["stage2_status"] for row in coverage)),
               "question_count": len({row["sample_key"] for row in queries}), "query_count": len(queries),
               "binding_status_counts": dict(counts), "ready_query_count": counts[frames.READY],
               "fresh_call_upper_bound": spatial.MAX_CALLS_PER_QUERY * counts[frames.READY],
               "baseline_input_equal_query_count": sum(row["baseline_input_equal"] for row in coverage),
               "excluded_temporal_template_count": sum(c["predicate"] == SAME_INSTANCE for row in plans
                   for c in (row["gate"] or {}).get("claims", [])), **NO_ACTIVITY}
    new_output(out)
    prepared = out / "prepared"
    write_json(prepared / "query_manifest.jsonl", queries, jsonl=True)
    write_json(prepared / "gt_isolation_audit.json", audit)
    write_json(prepared / "prepare_summary.json", summary)
    frames.seal_output(prepared, ("query_manifest.jsonl", "gt_isolation_audit.json", "prepare_summary.json"),
                       format=frames.FORMAT, identity=identity, synthetic_test=source["synthetic_test"], query_count=len(queries))
    write_json(out / "coverage.jsonl", coverage, jsonl=True)
    write_json(out / "prepare_summary.json", summary)
    seal(out, FORMAT, arm="10", synthetic_test=source["synthetic_test"])
    return summary


def reuse(*, bridge_dir, baseline_run_dir, config_path, output_dir):
    bridge, baseline, out = (Path(p).expanduser().resolve() for p in (bridge_dir, baseline_run_dir, output_dir))
    separate_output(out, bridge, baseline, config_path)
    verify(bridge, FORMAT)
    queries, prepared = frames.load_prepared(bridge / "prepared")
    old = verify_spatial(baseline)
    required = {"protocol.json", "runtime_summary.json", *spatial.RESULT_FILES}
    if (old["format"] != spatial.FORMAT or old["execution_mode"] != "run"
            or not required <= old["files"].keys()):
        raise ValueError("SEALED_BASELINE_STAGE3_RUN_REQUIRED")
    summary, protocol = (read_json(baseline / name) for name in ("runtime_summary.json", "protocol.json"))
    config = load_config(config_path)
    spatial._check_config(config)
    if (old["identity"]["protocol_sha256"] != stable_hash(protocol)
            or protocol["prepared_manifest_sha256"] != prepared["identity"]["baseline_prepared_manifest_sha256"]
            or protocol["implementation_sha256"] != spatial._implementation_hash()
            or protocol["config_sha256"] != stable_hash(config)
            or old["identity"]["synthetic_test"] is not prepared["synthetic_test"]
            or (config["backend"]["kind"] == "mock") is not prepared["synthetic_test"]
            or summary["complete_query_selection"] is not True or summary["gt_used"] is not False
            or summary["certificate_writes"] != 0 or summary["new_verified_count"] != 0):
        raise ValueError("BASELINE_STAGE3_CONFIG_CODE_OR_COHORT_MISMATCH")
    coverage = jsonl(bridge / "coverage.jsonl")
    old_rows = jsonl(baseline / "query_results.jsonl")
    by_id = {row["query"]["sample_id"]: row for row in old_rows}
    if (len(by_id) != len(old_rows) or len(coverage) != len(old_rows)
            or list(by_id) != old["identity"]["selected_query_ids"]
            or {row["baseline_query_id"] for row in coverage} != by_id.keys()):
        raise ValueError("BASELINE_STAGE3_QUERY_COVERAGE_MISMATCH")
    if [spatial._evidence_row(row) for row in old_rows] != jsonl(baseline / "evidence.jsonl"):
        raise ValueError("BASELINE_STAGE3_EVIDENCE_EXPORT_MISMATCH")
    frame_root = Path(prepared["identity"]["frame_root"])
    separate_output(out, frame_root)
    results, checked = [], set()
    for query, slot in zip(queries, (row for row in coverage if row["query_id"] is not None), strict=True):
        prior = by_id[slot["baseline_query_id"]]
        if (slot["query_id"] != query["sample_id"] or not slot["baseline_input_equal"]
                or not _same_query_inputs(prior["query"], query)):
            raise ValueError(f'BASELINE_STAGE3_INPUT_NOT_IDENTICAL:{query["sample_id"]}')
        image = (query["frame_path"], query["frame_sha256"])
        if query["binding_status"] == frames.READY and image not in checked:
            spatial._check_frame(query, frame_root)
            checked.add(image)
        results.append({**prior, "query": query})
    evidence = [spatial._evidence_row(row) for row in results]
    by_query = {row["sample_id"]: row for row in evidence}
    counts = Counter(row["status"] for row in evidence)
    recovered = {"SUPPORTED_EVIDENCE", "DEPENDENCY_VERIFIED", "DEPENDENCY_SUPPORTED_NO_CONTROL"}
    coverage_results = [{**row, "status": by_query[row["query_id"]]["status"] if row["query_id"] else "NO_STAGE2_TEMPLATE",
                         "has_regions": bool(row["query_id"] and by_query[row["query_id"]]["regions"])} for row in coverage]
    report = {"format": REUSE_FORMAT, "status": "COMPLETE", "execution_mode": "reuse_baseline_00",
              "synthetic_test": prepared["synthetic_test"], "full_question_count": len({row["sample_key"] for row in coverage}),
              "full_query_count": len(coverage), "reused_query_count": len(evidence),
              "queries_with_evidence": sum(row["has_regions"] for row in coverage_results),
              "spatial_status_counts_all_queries": dict(Counter(row["status"] for row in coverage_results)),
              "evidence_grade_counts": dict(Counter(row["evidence_grade"] for row in evidence)),
              "sufficiency_repair_attempted": sum(row["sufficiency_repair_attempted"] for row in evidence),
              "sufficiency_repair_recovered": sum(any(step["stage"] == "R1_FORMAL" and step["status"] in recovered
                                                      for step in row["trace"]) for row in results),
              "residual_search_attempted": sum(row["residual_search_attempted"] for row in evidence),
              "residual_union_supported": counts["EVIDENCE_SET_VERIFIED"], **NO_ACTIVITY}
    new_output(out)
    write_json(out / "query_results.jsonl", results, jsonl=True)
    write_json(out / "evidence.jsonl", evidence, jsonl=True)
    write_json(out / "coverage_results.jsonl", coverage_results, jsonl=True)
    write_json(out / "runtime_summary.json", report)
    seal(out, REUSE_FORMAT, bridge_manifest_sha256=file_hash(bridge / "manifest.json"),
         baseline_stage3_manifest_sha256=file_hash(baseline / "manifest.json"), config_sha256=stable_hash(config))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    for mode, names in (
        ("prepare", ("stage2-preflight-dir", "stage2-run-dir", "stage2-replay-dir", "baseline-prepared-dir")),
        ("reuse", ("bridge-dir", "baseline-run-dir", "config")),
    ):
        command = commands.add_parser(mode)
        for name in (*names, "output-dir"):
            command.add_argument(f"--{name}", required=True, type=Path)
    args = vars(parser.parse_args())
    mode = args.pop("mode")
    try:
        if mode == "reuse":
            args["config_path"] = args.pop("config")
            report = reuse(**args)
        else:
            report = prepare(**args)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        print(json.dumps({"status": "FAIL", "mode": mode, "error": str(error)}, ensure_ascii=False))
        return 2
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
