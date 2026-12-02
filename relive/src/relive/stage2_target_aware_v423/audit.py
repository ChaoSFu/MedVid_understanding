"""Re-evaluate a sealed V4.2.2 run from its saved responses and frozen inputs."""

from collections import Counter
from pathlib import Path

from relive.claim_revalidation.offline import write
from relive.hypothesis_graph.sources import rows
from relive.stage2_single_pass_v41.storage import seal, verify
from relive.stage2_target_aware_v421.runner import BINDING_FIELDS
from relive.stage2_target_aware_v42.contract import output_slots
from relive.stage2_target_aware_v42.sources import check_stage1_sources, fresh_output, load_frozen
from relive.stage2_target_aware_v422 import VERSION as V422
from relive.stage2_target_aware_v422.contract import protocol
from relive.stage2_target_aware_v422.gate import basic_gate, coverage_gate
from relive.stage2_target_aware_v422.reports import generation_metrics
from relive.stage2_target_aware_v422.runner import AUDIT_FILES, NEW_FILES, _evaluate
from relive.storage.artifacts import stable_hash

from . import VERSION
from .normalization import normalize_output


def assess_response(raw, row):
    normalized, edit = normalize_output(raw)
    base = basic_gate(normalized, row)
    base.update(event_targets=row["target_set"]["event_targets"], output_slots=output_slots(row))
    return base, coverage_gate(base, row), {
        **edit, "normalized_response": normalized if edit["edits"] else None,
    }


def _coverage(stream):
    mappings = [m for row in stream for m in row["gate"]["target_mappings"]]
    return {"covered": sum(bool(m["structural_claim_ids"]) for m in mappings), "total": len(mappings)}


def audit(*, source_run_dir, cohort_dir, output_dir):
    source_path = Path(source_run_dir).expanduser().resolve()
    cohort_path = Path(cohort_dir).expanduser().resolve()
    source = verify(source_path)
    cohort, frozen = load_frozen(cohort_path)
    identity = source.get("identity", {})
    if (source["format"] != V422 or source["execution_mode"] not in {"run", "replay"}
            or source["cohort"] != cohort["cohort"] or not frozen
            or identity.get("cohort_manifest_sha256") != cohort["manifest_sha256"]
            or identity.get("cohort_questions_sha256") != cohort["questions_sha256"]
            or identity.get("protocol_sha256") != protocol()["protocol_sha256"]
            or not set(NEW_FILES.values()).issubset(source["files"])):
        raise ValueError("V422_SOURCE_OR_FROZEN_COHORT_MISMATCH")
    out = fresh_output(output_dir, source_path, cohort_path,
                      *[Path(info["path"]).parent for info in cohort["source_files"].values()])
    saved = {name: rows(source_path / file) for name, file in NEW_FILES.items()}
    comparison = AUDIT_FILES["C_v421_under_v422"]
    if comparison in source["files"]:
        saved["C_v421_under_v422"] = rows(source_path / comparison)
    expected = [tuple(r[k] for k in BINDING_FIELDS) for r in frozen]
    if any([tuple(r[k] for k in BINDING_FIELDS) for r in stream] != expected for stream in saved.values()):
        raise ValueError("V422_SOURCE_ROW_BINDING_MISMATCH")
    normalized_b, normalized_c, edits, by_case = [], [], [], []
    for row, old_b, old_c in zip(frozen, saved["B_v422"], saved["C_v422"]):
        call = old_b["call"]
        raw = call["raw_response"] if call else None
        raw_sha = stable_hash(raw) if call else None
        if raw_sha != (call or {}).get("raw_response_sha256"):
            raise ValueError("V422_SOURCE_RAW_RESPONSE_HASH_MISMATCH")
        check_b, check_c = _evaluate(row, call, historical=False, source="B_v422")
        if check_b != old_b or check_c != old_c:
            raise ValueError("V422_SOURCE_GATE_REPLAY_MISMATCH")
        if call and call["execution_status"] == "OK":
            if not isinstance(raw, str):
                raise ValueError("V422_SOURCE_RAW_RESPONSE_MISSING")
            base, gated, edit = assess_response(raw, row)
        else:
            base, gated = old_b["gate"], old_c["gate"]
            edit = {"method": "NO_MODEL_RESPONSE", "source_raw_response_sha256": raw_sha,
                    "normalized_response_sha256": None, "edits": [], "normalized_response": None}
        binding = {k: row[k] for k in BINDING_FIELDS}
        normalized_b.append({"gate": base})
        normalized_c.append({**binding, "source_raw_response_sha256": raw_sha,
                             "normalized_response_sha256": edit["normalized_response_sha256"], "gate": gated})
        edits.append({**binding, **edit, "source_outcome": old_b["gate"]["generation_outcome"],
                      "normalized_outcome": base["generation_outcome"]})
        by_case.append({"source_record_index": row["source_record_index"], "qa_type": row["qa_type"],
                        "method": edit["method"], "target_count": len(gated["target_mappings"]),
                        "source_structural_covered": old_c["gate"]["structural_target_count"],
                        "normalized_structural_covered": gated["structural_target_count"]})
    check_stage1_sources(cohort["source_files"])
    if verify(source_path) != source or verify(cohort_path) != cohort:
        raise ValueError("V423_INPUT_CHANGED_DURING_AUDIT")
    before, after = generation_metrics(saved["B_v422"]), generation_metrics(normalized_b)
    coverage = {"C_v422": _coverage(saved["C_v422"]), "C_v422_normalized": _coverage(normalized_c)}
    if "C_v421_under_v422" in saved:
        coverage["C_v421_under_v422"] = _coverage(saved["C_v421_under_v422"])
    result = {
        "format": VERSION, "status": "COMPLETE", "cohort": cohort["cohort"], "sample_count": len(frozen),
        "source_run_manifest_sha256": source["manifest_sha256"], "source_code_commit": source["code_commit"],
        "cohort_manifest_sha256": cohort["manifest_sha256"], "gate_protocol_sha256": identity["protocol_sha256"],
        "source_model_execution": source["model_execution"], "synthetic_test": source["synthetic_test"],
        "source_engineering_gate": "FAIL" if before["technical_failure_samples"] else "PASS",
        "normalized_engineering_gate": "FAIL" if after["technical_failure_samples"] else "PASS",
        "source_generation_metrics": before, "normalized_generation_metrics": after,
        "normalization_counts": dict(Counter(e["method"] for e in edits)), "structural_coverage": coverage, "cases": by_case,
        "semantic_quality": "NOT_REVIEWED", "gt_used": False, "image_reads": 0, "new_model_calls": 0,
        "cache_opened": False, "cache_writes": 0, "certificate_writes": 0, "new_verified_count": 0,
    }
    out.mkdir(parents=True)
    write(out / "normalization_audit.jsonl", edits, jsonl=True)
    write(out / "C_v422_normalized.jsonl", normalized_c, jsonl=True)
    write(out / "summary.json", result)
    seal(out, format=VERSION, source_run_manifest_sha256=source["manifest_sha256"],
         cohort_manifest_sha256=cohort["manifest_sha256"], synthetic_test=source["synthetic_test"])
    verify(out)
    return result
