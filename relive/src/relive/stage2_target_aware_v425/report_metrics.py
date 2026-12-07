"""Bound historical inputs, paired target metrics, and independent adjudication."""

from collections import Counter
from pathlib import Path

from relive.claim_revalidation.offline import read_json
from relive.hypothesis_graph.sources import rows
from relive.stage2_single_pass_v41.storage import verify
from relive.stage2_target_aware_v42.reports import _cost
from relive.stage2_target_aware_v42.targets import COMPLETE, normalized_label
from relive.stage2_target_aware_v423.batch import FORMAT as V423_BATCH
from relive.stage2_target_aware_v424.batch import BATCH_FORMAT as V424_BATCH

from .gate import candidate_target_ids, observed_fact, target_view
from .runner import FILES, RUN, bindings


def rate(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator,
            "rate": numerator / denominator if denominator else None}


def _bind_rows(stream, frozen):
    if [bindings(r) for r in stream] != [bindings(r) for r in frozen]:
        raise ValueError("V425_COMPARISON_ROW_BINDING_MISMATCH")


def _legacy_coverage(arm, root, outer, cohort):
    if arm == "E0":
        raw = verify(root / "raw_run")
        audit = verify(root / "audit")
        if (outer["format"] != V423_BATCH or audit["source_run_manifest_sha256"] != raw["manifest_sha256"]
                or audit["cohort_manifest_sha256"] != cohort["manifest_sha256"]
                or raw["execution_mode"] != "run" or raw["synthetic_test"] != outer["synthetic_test"]
                or audit["synthetic_test"] != outer["synthetic_test"]):
            raise ValueError("V425_LEGACY_V423_BINDING_MISMATCH")
        generated = rows(root / "raw_run/B_v422.jsonl")
        reviewed = rows(root / "audit/C_v422_normalized.jsonl")
        keyed = (raw, raw["identity"]["cohort_questions_sha256"], raw["identity"]["backend_config_sha256"])
    else:
        if outer["format"] != V424_BATCH or read_json(root / "batch_summary.json")["subset"] != "all":
            raise ValueError("V425_LEGACY_V424_BINDING_MISMATCH")
        generated = rows(root / "B_v424.jsonl")
        reviewed = rows(root / "C_v424_gate.jsonl")
        keyed = (outer, outer["identity"]["questions_sha256"], outer["identity"]["config_sha256"])
    raw_metadata, q_sha, config_sha = keyed
    if (raw_metadata["identity"]["cohort_manifest_sha256"] != cohort["manifest_sha256"]
            or q_sha != cohort["questions_sha256"]):
        raise ValueError("V425_LEGACY_FROZEN_COHORT_MISMATCH")
    return generated, reviewed, raw_metadata["backend_fingerprint"], config_sha


def load_arm(arm, directory, experiment, cohort, frozen, contexts):
    root = Path(directory).resolve()
    outer = verify(root)
    if outer["execution_mode"] != "run":
        raise ValueError("V425_COMPARISON_REQUIRES_ORIGINAL_RUN")
    summary = read_json(root / ("batch_summary.json" if arm in ("E0", "E1") else "run_summary.json"))
    if (summary.get("gt_used") is not False or summary.get("image_reads") != 0
            or summary.get("certificate_writes") != 0 or summary.get("new_verified_count") != 0):
        raise ValueError("V425_RUN_ISOLATION_AUDIT_MISMATCH")
    if arm in ("E0", "E1"):
        initial, reviewed, fingerprint, config_sha = _legacy_coverage(arm, root, outer, cohort)
        _bind_rows(initial, frozen)
        _bind_rows(reviewed, frozen)
        samples = []
        for row, context, record in zip(frozen, contexts, reviewed):
            gate = record["gate"]
            if (gate["event_targets"] != row["target_set"]["event_targets"]
                    or [m["event_id"] for m in gate["target_mappings"]] != [t["event_id"] for t in gate["event_targets"]]):
                raise ValueError("V425_LEGACY_EVENT_BINDING_MISMATCH")
            view = target_view(row, gate, {**context, "direct": None})
            samples.append({**bindings(row), "initial_targets": view, "retry_targets": {},
                            "retry_requested_targets": {}, "final_targets": {
                                tid: {**v, "effective_attempt": "initial"} for tid, v in view.items()},
                            "generation_outcome": gate["generation_outcome"], "initial_gate_corrections": []})
        audit_attempts = [{**b, "gate": c["gate"]} for b, c in zip(initial, reviewed)]
        retries = []
        knowledge = "FROZEN_STAGE1_ONLY"
    else:
        identity = outer["identity"]
        if (outer["format"] != RUN or outer["arm"] != arm or identity["experiment_manifest_sha256"] != experiment["manifest_sha256"]
                or identity["cohort_manifest_sha256"] != cohort["manifest_sha256"]
                or identity["questions_sha256"] != cohort["questions_sha256"]):
            raise ValueError("V425_NEW_ARM_EXPERIMENT_MISMATCH")
        initial, retries, samples = (rows(root / name) for name in FILES)
        _bind_rows(initial, frozen)
        _bind_rows(samples, frozen)
        if any(set(s["final_targets"]) != {t["event_id"] for t in row["target_set"]["event_targets"]}
               or any(v["effective_attempt"] not in {"initial", "retry"} for v in s["final_targets"].values())
               for s, row in zip(samples, frozen)):
            raise ValueError("V425_NEW_ARM_TARGET_BINDING_MISMATCH")
        audit_attempts = [{**r, "gate": s["initial_gate"]} for r, s in zip(initial, samples)]
        audit_attempts += [{**r, "gate": r["reviewed_gate"]} for r in retries]
        fingerprint, config_sha, knowledge = outer["backend_fingerprint"], identity["config_sha256"], identity["knowledge_mode"]
    if isinstance(fingerprint, dict) and fingerprint.get("adapter_version") == "v3-generation-envelope-v1":
        fingerprint = fingerprint["inner"]
    return {"root": root, "manifest": outer, "samples": samples, "attempts": audit_attempts,
            "summary": summary, "knowledge_mode": knowledge, "config_sha256": config_sha,
            "backend_fingerprint": fingerprint, "initial": initial, "retries": retries}


def check_replay(run, path):
    meta = verify(path)
    report = read_json(Path(path) / "run_summary.json")
    if (meta["format"] != RUN or meta["execution_mode"] != "replay"
            or meta["source_run_manifest_sha256"] != run["manifest"]["manifest_sha256"]
            or meta["identity"] != run["manifest"]["identity"]
            or meta["backend_fingerprint"] != run["backend_fingerprint"]
            or report["exact_replay"] != "PASS" or report["new_model_calls"] or report["cache_writes"]
            or report["synthetic_backend_calls"]
            or any(meta["files"][name] != run["manifest"]["files"][name] for name in FILES)):
        raise ValueError("V425_REPLAY_REPORT_BINDING_MISMATCH")
    return meta["manifest_sha256"]


def adjudicated(path, frozen):
    if not path:
        return {}
    by_key = {r["sample_key"]: r["question_sha256"] for r in frozen}
    result, seen = {}, set()
    for row in rows(path):
        key = row["sample_key"]
        if key in seen or row["question_sha256"] != by_key.get(key):
            raise ValueError("V425_TARGET_REVIEW_BINDING_INVALID")
        seen.add(key)
        expected = row["expected_targets"]
        if expected is None and not row["reviewer_id"]:
            continue
        if not isinstance(row["reviewer_id"], str) or not row["reviewer_id"].strip() or not isinstance(expected, list):
            raise ValueError("V425_TARGET_REVIEW_INCOMPLETE")
        labels = {}
        for target in expected:
            label = normalized_label(target["label"])
            if not label or label in labels or type(target["planable"]) is not bool:
                raise ValueError("V425_TARGET_REVIEW_TARGET_INVALID")
            labels[label] = target["planable"]
        result[key] = labels
    return result


def _task_matches(row, task):
    return task is None or row["qa_type"] == task or (task == "dense_captioning" and row["qa_type"].startswith(task))


def _cost_summary(run, task, sample_count):
    initial = [r for r in run["initial"] if _task_matches(r, task)]
    retry = [r for r in run["retries"] if _task_matches(r, task)]
    cost = _cost("B", initial + retry, {}, replay=False, synthetic=run["manifest"]["synthetic_test"],
                 sample_count=sample_count)
    source_summary = run["summary"]
    return {"initial_responses": sum(r["call"] is not None for r in initial), "retry_responses": len(retry),
            "input_tokens": cost["input_tokens"],
            "generated_tokens": cost["output_tokens"],
            "recorded_inference_seconds": cost["recorded_latency_seconds"],
            "new_model_calls_all_tasks": source_summary["new_model_calls"] if "new_model_calls" in source_summary
            else source_summary["model_calls_made"], "cache_hits_all_tasks": source_summary.get("cache_hits"),
            "accounting": "RECORDED_RESPONSE_WORK_INCLUDING_REUSED_INITIAL_AND_CACHE_HITS; NEW_CALLS_PER_INVOCATION"}


def _quality_counts(attempts, legal):
    audits = [a for r in attempts for a in r["gate"]["claim_audit"]]
    scoped = [(r, a) for r in attempts for a in r["gate"]["claim_audit"]]
    audited_texts = [a["raw_claim"]["text"] for a in audits if isinstance(a["raw_claim"], dict)
                     and isinstance(a["raw_claim"].get("text"), str)]
    return {
        "claim_structural_pass_rate": rate(sum(not a["errors"] for a in audits), len(audits)),
        "event_id_binding_accuracy": rate(sum(len(candidate_target_ids(a)) == 1
                                             and set(candidate_target_ids(a)) <= legal[r["sample_key"]]
                                             for r, a in scoped), len(audits)),
        "explicit_evidence_independence_violation_rate": rate(sum(map(observed_fact, audited_texts)), len(audited_texts)),
        "parsed_claim_count": len(audits),
    }


def metrics_for(run, frozen, expected, task=None):
    targets, failures, absent = [], Counter(), Counter()
    total_expected = recalled = planable = planned = planable_exposed = unnecessary = 0
    reviewed = legal = legal_covered = total_questions = complete = eligible = abstained = 0
    extraction_status = Counter()
    retry_requested = retry_recovered = 0
    bound_claims = []
    target_sets = {}
    for row, sample in zip(frozen, run["samples"]):
        if not _task_matches(row, task):
            continue
        key = row["sample_key"]
        status = row["target_set"]["target_extraction_status"]
        by_label = {normalized_label(t["label"]): t["event_id"] for t in row["target_set"]["event_targets"]}
        target_sets[key] = set(by_label.values())
        extract_valid = status == COMPLETE
        model_eligible = bool(row["requirements"]) and extract_valid
        eligible += model_eligible
        abstained += sample["generation_outcome"] == "MODEL_ABSTAINED" and model_eligible
        extraction_status[status] += 1
        final = sample["final_targets"]
        covered = {tid for tid, x in final.items() if x["qualified_claim_ids"]}
        if by_label and extract_valid:
            total_questions += 1
            complete += len(covered) == len(by_label)
        for tid, target in final.items():
            targets.append(target)
            bound_claims.extend(target["claims"])
            if tid not in covered:
                failures[target["failure_class"]] += 1
                absent[target["gate_reason"]] += 1
        retry_requested += len(sample["retry_requested_targets"])
        retry_recovered += sum(t["effective_attempt"] == "retry" for t in final.values())
        if key in expected:
            reviewed += 1
            total_expected += len(expected[key])
            for label, is_planable in expected[key].items():
                tid = by_label.get(label) if extract_valid else None
                recalled += tid is not None
                legal += 1
                legal_covered += tid in covered
                planable += is_planable
                planned += is_planable and tid in covered
                planable_exposed += is_planable and model_eligible and tid is not None
                unnecessary += bool(is_planable and model_eligible and tid
                                    and sample["initial_targets"][tid]["failure_class"] == "MODEL_ABSTENTION")
    statuses = _quality_counts([r for r in run["attempts"] if _task_matches(r, task)], target_sets)
    return {
        "sample_count": sum(extraction_status.values()), "target_extraction_status_counts": dict(extraction_status),
        "independently_reviewed_questions": reviewed,
        "target_extraction_recall": rate(recalled, total_expected),
        "target_coverage_all_extracted": rate(sum(bool(t["qualified_claim_ids"]) for t in targets), len(targets)),
        "target_coverage_independently_reviewed_legal": rate(legal_covered, legal),
        "target_coverage_independently_reviewed_planable": rate(planned, planable),
        "complete_question_coverage": rate(complete, total_questions),
        "model_abstention_rate": rate(abstained, eligible),
        "unnecessary_abstention_rate_on_reviewed_planable_exposed_targets": rate(unnecessary, planable_exposed),
        "claims_per_target": rate(len(bound_claims), len(targets)),
        "retry_recovery_rate": rate(retry_recovered, retry_requested),
        "effective_unverified_claim_rate": rate(sum(c["status"] == "UNVERIFIED" for c in bound_claims), len(bound_claims)),
        "gt_leakage_count": 0, **statuses,
        "uncovered_failure_class_counts": dict(failures),
        "uncovered_gate_reason_counts": dict(absent),
        "inference_cost": _cost_summary(run, task, sum(extraction_status.values())),
    }


def matching_protocol(left, right):
    reasons = []
    for key in ("config_sha256", "knowledge_mode", "backend_fingerprint"):
        if left[key] != right[key] or left[key] is None:
            reasons.append(key)
    if left["manifest"]["synthetic_test"] != right["manifest"]["synthetic_test"]:
        reasons.append("synthetic_test")
    return reasons
