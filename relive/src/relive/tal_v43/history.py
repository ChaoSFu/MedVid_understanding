"""Read only real, sealed historical responses and quantify legacy gate loss."""

from collections import Counter
from pathlib import Path

from relive.claim_revalidation.offline import read_json, write
from relive.stage2_single_pass_v41.storage import seal, verify
from relive.stage2_target_aware_v42.sources import fresh_output, load_frozen
from relive.stage2_target_aware_v425.inputs import load_experiment
from relive.stage2_target_aware_v425.report_metrics import _bind_rows, _legacy_coverage, load_arm

from . import VERSION
from .contract import structural_issues

FORMAT = VERSION + "-historical-audit-v1"


def _snapshot(source, raw, gate, *, covered_ids=None):
    event = source["target_set"]["event_targets"][0]
    target_id = event["event_id"]
    mapping = next(m for m in gate["target_mappings"] if m["event_id"] == target_id)
    qualified = set(mapping["structural_claim_ids"] if covered_ids is None else covered_ids)
    candidates = []
    for audit in gate["claim_audit"]:
        claim = audit.get("normalized_claim")
        text = claim.get("text") if isinstance(claim, dict) else None
        if not isinstance(text, str) or not text.strip():
            continue
        scope = claim.get("target_ids") == [target_id]
        issues = structural_issues(text)
        candidates.append({"claim_id": audit["claim_id"], "predicate": text, "target_ids": claim.get("target_ids"),
                           "legacy_errors": audit["errors"], "legacy_coverage_blockers": audit.get("primary_coverage_blockers", []),
                           "legacy_qualified": audit["claim_id"] in qualified, "v43_content_errors": issues,
                           "minimal_structure_candidate": scope and not issues, "status": "UNVERIFIED"})
    return {"sample_key": source["sample_key"], "source_record_index": source["source_record_index"],
            "question_sha256": source["question_sha256"], "requirements_sha256": source["requirements_sha256"],
            "target_id": target_id, "target_action": event["label"], "generation_outcome": gate["generation_outcome"],
            "legacy_qualified": bool(qualified), "legacy_unresolved_reason": mapping["unresolved_reason"],
            "legacy_root_errors": gate["root_errors"], "raw_response": (raw or {}).get("raw_response"),
            "raw_response_sha256": (raw or {}).get("raw_response_sha256"),
            "original_generation_metadata": (raw or {}).get("generation_metadata"), "candidates": candidates}


def v425_control(experiment_dir, run_dir, selected):
    old_experiment, old_cohort, frozen, contexts = load_experiment(experiment_dir)
    arm = load_arm("E3", run_dir, old_experiment, old_cohort, frozen, contexts)
    if arm["manifest"]["synthetic_test"] is not False:
        raise ValueError("TAL_V43_HISTORICAL_CONTROL_MUST_BE_REAL")
    keys = {r["sample_key"]: r for r in selected}
    output = []
    for row, initial, sample in zip(frozen, arm["initial"], arm["samples"]):
        key = row["sample_key"]
        if key not in keys:
            continue
        target_view = sample["initial_targets"]
        result = _snapshot(row, initial["call"], sample["initial_gate"],
                           covered_ids=target_view[keys[key]["target_id"]]["qualified_claim_ids"])
        if any(result[k] != keys[key][k] for k in ("target_action", "target_id", "question_sha256", "requirements_sha256")):
            raise ValueError("TAL_V43_HISTORICAL_INPUT_BINDING_MISMATCH")
        output.append(result)
    if verify(run_dir) != arm["manifest"]:
        raise ValueError("TAL_V43_HISTORICAL_INPUT_MUTATED")
    return {"historical_arm": "V4.2.5-E3-initial", "run_manifest_sha256": arm["manifest"]["manifest_sha256"],
            "backend_fingerprint": arm["backend_fingerprint"], "backend_config_sha256": arm["config_sha256"],
            "record_count": len(output), "planned_target_count": len(selected), "records": output}


def audit_history(*, cohort_dir, output_dir, v423_run=None, v424_run=None):
    """Compare the two real dev90 legacy gates on their already saved TAL rows."""
    if not (v423_run or v424_run):
        raise ValueError("TAL_V43_LEGACY_AUDIT_REQUIRES_A_RUN")
    cohort, frozen = load_frozen(cohort_dir)
    if cohort["cohort"] != "dev90" or sum(r["qa_type"] == "tal" for r in frozen) != 30:
        raise ValueError("TAL_V43_LEGACY_AUDIT_REQUIRES_DEV90")
    protected = [cohort_dir, *[Path(s["path"]).parent for s in cohort["source_files"].values()]]
    protected += [path for path in (v423_run, v424_run) if path]
    out = fresh_output(output_dir, *protected)
    stats, results = {}, []
    for arm, path in (("E0", v423_run), ("E1", v424_run)):
        if not path:
            continue
        manifest = verify(path)
        summary = read_json(Path(path) / "batch_summary.json")
        if (manifest["synthetic_test"] is not False or manifest["execution_mode"] != "run"
                or summary.get("gt_used") is not False or summary.get("image_reads") != 0):
            raise ValueError("TAL_V43_LEGACY_AUDIT_REQUIRES_REAL_ORIGINAL_RUN")
        raw, gated, _, config_sha = _legacy_coverage(arm, Path(path), manifest, cohort)
        for stream in (raw, gated):
            _bind_rows(stream, frozen)
        tal = [{"legacy_arm": arm, **_snapshot(row, b["call"], c["gate"])}
               for row, b, c in zip(frozen, raw, gated) if row["qa_type"] == "tal"]
        stats[arm] = {"target_count": len(tal), "legacy_qualified": sum(r["legacy_qualified"] for r in tal),
                      "with_minimal_candidate": sum(any(c["minimal_structure_candidate"] for c in r["candidates"]) for r in tal),
                      "generation_outcomes": dict(Counter(r["generation_outcome"] for r in tal)),
                      "uncovered_reasons": dict(Counter(r["legacy_unresolved_reason"] for r in tal if not r["legacy_qualified"])),
                      "manifest_sha256": manifest["manifest_sha256"], "backend_config_sha256": config_sha}
        if verify(path) != manifest:
            raise ValueError("TAL_V43_LEGACY_RUN_CHANGED_DURING_AUDIT")
        results.extend(tal)
    result = {"format": FORMAT, "status": "COMPLETE", "arms": stats, "cohort_manifest_sha256": cohort["manifest_sha256"],
              "semantic_usability": "PENDING_INDEPENDENT_REVIEW", "gt_used": False, "image_reads": 0,
              "cache_writes": 0, "new_model_calls": 0, "certificate_writes": 0, "new_verified_count": 0}
    out.mkdir(parents=True)
    write(out / "tal_v43_legacy_targets.jsonl", results, jsonl=True)
    write(out / "tal_v43_legacy_metrics.json", result)
    seal(out, format=FORMAT, cohort_manifest_sha256=cohort["manifest_sha256"])
    verify(out)
    return result
