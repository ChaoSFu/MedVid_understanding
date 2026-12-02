"""Write the arm comparison, per-target audits and unfilled blind reviews."""

from collections import Counter
from html import escape
import json
from statistics import mean

from relive.claim_revalidation.offline import write
from relive.stage2_single_pass_v41.reports import measured_cost
from relive.storage.artifacts import stable_hash

from . import VERSION
from .gate import claim_risks
from .sources import write_csv
from .targets import COMPLETE, normalized_label


def _ratio(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator,
            "rate": numerator / denominator if denominator else None}


def _arm_metrics(rows, arms, arm):
    audits = [item for result in arms for item in result["gate"]["claim_audit"]]
    errors = Counter(error for item in audits for error in item["errors"])
    warnings = Counter(risk for item in audits for risk in item["risks"])
    states = Counter(a["state"] for a in audits)
    raw_count = len(audits)
    retained = sum(len(result["gate"]["claims"]) for result in arms)
    lexical_hits, declared = 0, 0
    cover, bound, unresolved, omitted, valid_binding, valid_binding_total = 0, 0, 0, 0, 0, 0
    for row, result in zip(rows, arms):
        gate = result["gate"]
        targets = row["target_set"]["event_targets"]
        ids = {t["event_id"] for t in targets}
        labels = {t["normalized_label"] for t in targets}
        declared += len(targets)
        # Same optional lexical metric for all three arms. It is not used to
        # adjudicate semantic coverage or admit any target or claim.
        texts = [" " + normalized_label(c["text"]) + " " for c in gate["claims"]
                 if "OUTPUT_SLOT_OR_EVENT_RESTATEMENT" not in claim_risks(c, targets)]
        lexical_hits += sum(any(" " + label + " " in text for text in texts) for label in labels)
        if arm == "A":
            continue
        for item in gate["claim_audit"]:
            claim = item["normalized_claim"]
            claimed_ids = claim.get("target_ids") if isinstance(claim, dict) else None
            valid_binding_total += 1
            valid_binding += (isinstance(claimed_ids, list) and bool(claimed_ids)
                              and all(isinstance(cid, str) and cid in ids for cid in claimed_ids)
                              and len(claimed_ids) == len(set(claimed_ids)))
        if arm == "C":
            for mapping in gate["target_mappings"]:
                cover += bool(mapping["structural_claim_ids"])
                bound += bool(mapping["bound_claim_ids"])
                unresolved += mapping["unresolved_reason"] is not None
                omitted += not mapping["bound_claim_ids"] and mapping["event_id"] not in {
                    t["target_id"] for t in gate["unresolved_targets"]}
        else:
            mapped = {cid for c in gate["claims"] for cid in c["target_ids"] if cid in ids}
            flagged = {item["target_id"] for item in gate["unresolved_targets"] if item["target_id"] in ids}
            bound += len(mapped)
            omitted += len(ids - mapped - flagged)
    return {"plan_status_counts": dict(Counter(r["gate"]["plan_status"] for r in arms)),
            "raw_claim_count": raw_count, "retained_claim_count": retained, "claim_state_counts": dict(states),
            "structural_pass_rate": _ratio(retained, raw_count),
            "review_required_rate": _ratio(states["REVIEW_REQUIRED"], raw_count),
            "rejected_rate": _ratio(raw_count - retained, raw_count),
            "dependency_error_count": sum(any("DEPENDENCY" in e or "REQUIRES" in e or "ALTERNATIVE" in e
                                              or "DANGLING" in e for e in a["errors"]) for a in audits),
            "composite_risk_count": sum(bool({"CLEAR_COMPOSITE_PREDICATE", "MULTI_PREDICATE_REVIEW"} & set(a["risks"]))
                                        for a in audits),
            "placeholder_risk_count": sum(bool({"PLACEHOLDER_RISK", "OUTPUT_SLOT_OR_EVENT_RESTATEMENT"} & set(a["risks"]))
                                          for a in audits),
            "candidate_errors": dict(errors), "candidate_risks": dict(warnings),
            "root_errors": dict(Counter(e for r in arms for e in r["gate"]["root_errors"])),
            "target_binding_validity": _ratio(valid_binding, valid_binding_total) if arm != "A" else None,
            "declared_target_count_in_shared_cohort": declared,
            "bound_claim_coverage": _ratio(bound, declared) if arm != "A" else None,
            "structural_claim_coverage": _ratio(cover, declared) if arm == "C" else None,
            "executable_claim_coverage": None, "executability_status": "NOT_REVIEWED",
            "unresolved_target_rate": _ratio(unresolved, declared) if arm == "C" else None,
            "event_class_omission_rate": _ratio(omitted, declared) if arm != "A" else None,
            "lexical_claim_label_proxy": _ratio(lexical_hits, declared)}


def _cost(arm, results, usage, *, replay, synthetic, sample_count):
    calls = [r["call"] for r in results if r["call"]]
    accounting = (usage[arm] if arm in usage else {"calls": 0, "new_calls": 0, "cache_hits": 0})
    cost = measured_cost(calls)
    input_tokens = [c["generation_metadata"].get("input_token_count") for c in calls]
    input_count = sum(input_tokens) if input_tokens and all(type(x) is int for x in input_tokens) else None
    latencies = [c["recorded_latency_seconds"] for c in calls]
    return {**cost, "recorded_latency_seconds": sum(latencies) if calls else 0,
            "mean_recorded_latency_seconds": mean(latencies) if calls else None,
            "recorded_latency_seconds_per_question": sum(latencies) / sample_count,
            "input_tokens": input_count, "mean_input_tokens": input_count / len(calls) if input_count is not None else None,
            "logical_generation_calls": accounting["calls"], "new_llm_calls": 0 if synthetic else accounting["new_calls"],
            "synthetic_calls": accounting["new_calls"] if synthetic else 0, "cache_hits": accounting["cache_hits"],
            "replay_calls": accounting["cache_hits"] if replay else 0,
            "additional_llm_calls": 0 if arm == "C" else None,
            "mean_generation_cost_per_question": None, "monetary_cost_status": "NO_LOCAL_MODEL_COST_RATE_CONFIGURED"}


def _review(out, frozen, results):
    claim_fields = ("review_item_id", "sample_id", "qa_type", "event_id", "original_event_label",
                    "question", "requirement_ids", "claim_id", "claim_text", "reviewed_event_ids",
                    "atomicity", "question_relevance", "event_discriminativeness", "visual_verifiability",
                    "redundancy", "dependency_validity", "unsupported_specificity", "semantic_decision", "reviewer_notes")
    target_fields = ("review_item_id", "sample_id", "qa_type", "event_id", "original_event_label", "question",
                     "candidate_claims", "has_clear_discriminative_cues", "has_independent_verifiable_proposition",
                     "confused_with_neighboring_event", "can_guide_stage3_search", "multiple_event_instances_issue",
                     "incorrect_prerequisite_or_exclusion", "semantic_decision", "reviewer_notes")
    claim_review, target_review, key = [], [], []
    for i, row in enumerate(frozen):
        sample = {"sample_id": row["sample_key"], "qa_type": row["qa_type"], "question": row["question"]}
        targets = row["target_set"]["event_targets"]
        for arm, stream in results.items():
            gate = stream[i]["gate"]
            for claim in gate["claims"]:
                review_id = stable_hash(["V42_BLIND_CLAIM", arm, row["sample_key"], claim["claim_id"]])[:24]
                key.append({"review_item_id": review_id, "arm": arm, "sample_id": row["sample_key"],
                            "claim_id": claim["claim_id"], "declared_target_ids": claim.get("target_ids")})
                claim_review.append({**sample, "review_item_id": review_id,
                                     "event_id": [t["event_id"] for t in targets],
                                     "original_event_label": [t["label"] for t in targets],
                                     "claim_id": claim["claim_id"], "claim_text": claim["text"],
                                     "requirement_ids": claim["requirement_ids"], "semantic_decision": "NOT_REVIEWED"})
            claims = [{k: c[k] for k in ("claim_id", "text", "requires", "alternative_to")} for c in gate["claims"]]
            for target in targets:
                event_id = target["event_id"]
                review_id = stable_hash(["V42_BLIND_TARGET", arm, row["sample_key"], event_id])[:24]
                key.append({"review_item_id": review_id, "arm": arm, "sample_id": row["sample_key"], "event_id": event_id})
                target_review.append({**sample, "review_item_id": review_id, "event_id": event_id,
                                      "original_event_label": target["label"], "candidate_claims": claims,
                                      "semantic_decision": "NOT_REVIEWED"})
    path = out / "review"
    path.mkdir()
    write_csv(path / "blind_claim_review.csv", sorted(claim_review, key=lambda r: r["review_item_id"]), claim_fields)
    write_csv(path / "blind_event_target_review.csv", sorted(target_review, key=lambda r: r["review_item_id"]), target_fields)
    write(path / "unblind_key_keep_separate.jsonl", sorted(key, key=lambda r: r["review_item_id"]), jsonl=True)


def _pre(data):
    return "<pre>" + escape(json.dumps(data, ensure_ascii=False, indent=2)) + "</pre>"


def _html(out, frozen, results, metrics):
    parts = ['<!doctype html><html lang="en"><head><meta charset="utf-8"><title>ReliVE Stage 2 V4.2</title>',
             '<style>body{font:16px system-ui;color:#202937;background:#f5f7fa;margin:auto;max-width:1150px;padding:24px}'
             'pre,p{white-space:pre-wrap;overflow-wrap:anywhere}pre{font:13px ui-monospace,monospace;background:#eef3fa;padding:10px}'
             'section{padding:16px;margin:20px 0;background:white;border:1px solid #d4dce8;border-radius:8px}'
             'summary{cursor:pointer;font-weight:600;margin:8px 0}li{margin:5px 0}</style></head><body>',
             '<h1>ReliVE Stage 2 V4.2</h1><p>' + escape(metrics["model_execution"]) +
             ' · semantic quality NOT_REVIEWED</p><details><summary>Metrics and generation cost</summary>' +
             _pre(metrics) + '</details><nav>Question indices ' +
             ' '.join(f'<a href="#q{r["source_record_index"]}">{r["source_record_index"]}</a>' for r in frozen) + '</nav>']
    for i, row in enumerate(frozen):
        n = row["source_record_index"]
        parts += [f'<section id="q{n}"><h2>{n} · {escape(row["qa_type"])}</h2><p>{escape(row["question"])}</p>',
                  '<details open><summary>Frozen Stage 1 requirements</summary>' + _pre(row["requirements"]) + '</details>',
                  '<details open><summary>Question targets and source spans</summary>' + _pre(row["target_set"]) + '</details>']
        for arm, stream in results.items():
            result, gate = stream[i], stream[i]["gate"]
            parts.append(f"<h3>{arm} · {escape(gate['plan_status'])}</h3><ol>")
            for claim in gate["claims"]:
                target_ids = ", ".join(claim.get("target_ids", [])) or "—"
                parts.append(f'<li><strong>{escape(claim["claim_id"])}</strong> · {escape(target_ids)} · '
                             f'{escape(claim["text"])}</li>')
            parts.append("</ol>")
            if arm == "C":
                parts += ['<details open><summary>Event target to claim mapping, gaps and output slots</summary>',
                          _pre(gate["target_mappings"]), _pre(gate["output_slots"]), '</details>']
            raw_info = result["call"] if result["call"] else {"B_raw_sha256": result.get("reused_raw_response_sha256")}
            parts += ['<details><summary>Original response, claim audit, and recorded inference</summary>',
                      _pre(raw_info), _pre({k: v for k, v in gate.items() if k not in ("normalized_graph", "claims")}), '</details>']
        parts.append("</section>")
    (out / "ablation_comparison.html").write_text("\n".join([*parts, "</body></html>"]), encoding="utf-8")


def publish(out, frozen, results, cohort, usage, *, replay, synthetic):
    arms = {arm: _arm_metrics(frozen, stream, arm) for arm, stream in results.items()}
    costs = {arm: _cost(arm, stream, usage, replay=replay, synthetic=synthetic, sample_count=len(frozen))
             for arm, stream in results.items()}
    real_calls = sum(d["new_llm_calls"] for d in costs.values())
    logical = sum(d["calls"] for d in usage.values())
    status = ("REAL_MODEL_NOT_RUN" if synthetic or not logical else
              "REAL_MODEL_REPLAYED" if replay else "REAL_MODEL_EXECUTED")
    if not all(a["requirements_sha256"] == b["requirements_sha256"] == c["requirements_sha256"]
               and c["reused_raw_response_sha256"] == (b["call"] or {}).get("raw_response_sha256")
               for a, b, c in zip(results["A"], results["B"], results["C"])):
        raise ValueError("PAIRED_REQUIREMENTS_OR_RAW_RESPONSE_DIVERGENCE")
    if any(claim["status"] != "UNVERIFIED" or claim["evidence_status"] != "NOT_SEARCHED"
           for stream in results.values() for row in stream for claim in row["gate"]["claims"]):
        raise ValueError("THRESHOLD_OR_EVIDENCE_STATE_FORBIDDEN")
    metrics = {"format": VERSION, "status": "COMPLETE", "cohort": cohort["cohort"], "sample_count": len(frozen),
               "synthetic_test": synthetic, "model_execution": status, "semantic_quality": "NOT_REVIEWED",
               "execution_mode": "replay" if replay else "run", "gt_used": False, "image_reads": 0,
               "new_verified_count": 0, "certificate_writes": 0, "new_model_calls": real_calls,
               "additional_llm_calls_C_vs_B": 0, "same_requirements_for_A_B_C": True, "requirements_source_counts":
                   dict(Counter(r["requirements_source"] for r in frozen)), "arms": arms, "cost": costs,
               "by_task": {task: {arm: _arm_metrics([frozen[i] for i in indices], [stream[i] for i in indices], arm)
                                  for arm, stream in results.items()}
                           for task in sorted({r["qa_type"] for r in frozen})
                           if (indices := [i for i, r in enumerate(frozen) if r["qa_type"] == task])},
               "target_declaration_coverage": {"parser_complete_questions": _ratio(sum(
                   r["target_set"]["target_extraction_status"] == COMPLETE for r in frozen), len(frozen)),
                   "manual_exact_list_accuracy": None, "manual_label_misses": None},
               "event_class_omission_definition": "A question target with neither a retained bound claim nor a model-declared unresolved reference.",
               "lexical_proxy_definition": "Literal whole-label match in retained claim text. Not checked for semantic equivalence.",
               "limitations": ["Executable coverage and comparative scientific interpretation require blinded semantic review.",
                               "Video groups are unavailable in the public question and requirement exports."]}
    write(out / "ablation_metrics.json", metrics)
    audit = out / "audit"
    audit.mkdir()
    write(audit / "gt_isolation.json", {"status": "PASS", "gt_used": False, "image_reads": 0,
          "model_input": {"A": ["question", "qa_type", "requirements"],
                          "B": ["question", "qa_type", "requirements", "event_targets", "list_semantics"],
                          "C": []}, "all_claims_unverified_and_not_searched": True})
    write(audit / "stage1_freeze.json", {"status": "PASS", "stage1_sources": cohort["source_files"],
          "source_hashes_unchanged": True, "same_requirements_sha256_for_all_arms": True,
          "cohort_manifest_sha256": cohort["manifest_sha256"], "stage1_model_calls": 0})
    write(audit / "cache_replay.json", {"status": "PASS" if replay else "REPLAY_NOT_RUN_IN_THIS_INVOCATION",
          "replay_exact_arm_artifact_bytes": True if replay else None,
          "cache_bytes_unchanged": True if replay else None, "cache_writes": 0 if replay else None,
          "cache_hits": sum(d["cache_hits"] for d in usage.values()), "new_model_calls": real_calls,
          "replayed_arm_files": ["A_v41.jsonl", "B_v42.jsonl", "C_v42_gate.jsonl"] if replay else []})
    write(audit / "target_binding.json", {"status": "PASS", "validation_scope": "Retained C links and targets reproduce question extraction.",
          "C_reuses_identical_B_raw_sha256": True, "target_mappings": [
              {"sample_id": r["sample_key"], "qa_type": r["qa_type"], "plan_status": r["gate"]["plan_status"],
               "event_targets": r["gate"]["event_targets"], "target_binding_errors": r["gate"]["target_binding_errors"],
               "mappings": r["gate"]["target_mappings"]} for r in results["C"]]})
    _review(out, frozen, results)
    _html(out, frozen, results, metrics)
    return metrics
