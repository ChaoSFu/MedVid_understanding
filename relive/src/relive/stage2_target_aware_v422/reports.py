"""Report all-invalid schema samples distinctly from model abstentions."""

from collections import Counter
from html import escape

from relive.claim_revalidation.offline import write
from relive.stage2_target_aware_v421.reports import _metrics
from relive.stage2_target_aware_v42.reports import _cost, _pre, _review

from . import VERSION
from .gate import ALL_INVALID, TECHNICAL_FAILURES


def generation_metrics(stream):
    gates = [r["gate"] for r in stream]
    counts = Counter(g["generation_outcome"] for g in gates)
    diagnostics = [d for g in gates for d in g["claim_schema_diagnostics"]]
    return {"generation_outcome_counts": dict(counts),
            "technical_failure_samples": sum(counts[status] for status in TECHNICAL_FAILURES),
            "all_claims_schema_invalid_samples": counts[ALL_INVALID], "model_abstained_samples": counts["MODEL_ABSTAINED"],
            "empty_plan_samples": counts["EMPTY_PLAN"], "candidate_schema_error_count": len(diagnostics),
            "samples_with_candidate_schema_errors": sum(bool(g["claim_schema_diagnostics"]) for g in gates),
            "missing_claim_field_counts": dict(Counter(k for d in diagnostics for k in d["missing_fields"]))}


def _comparison(out, frozen, arms, metrics):
    target_rows = []
    html = ['<!doctype html><html lang="en"><meta charset="utf-8"><title>ReliVE Stage 2 V4.2.2</title>',
            '<style>body{max-width:78rem;margin:2rem auto;font:16px system-ui;padding:0 1rem}'
            'section{border-top:1px solid #aaa}pre{white-space:pre-wrap;overflow-wrap:anywhere}'
            'summary{font-weight:bold;cursor:pointer}</style>',
            '<h1>ReliVE Stage 2 V4.2.2</h1>',
            '<details><summary>Run metrics</summary>' + _pre(metrics) + '</details>']
    for i, row in enumerate(frozen):
        index = row["source_record_index"]
        html.append(f'<section id="q{index}"><h2>{index} · {escape(row["qa_type"])}</h2><p>{escape(row["question"])}</p>')
        maps = {name: {m["event_id"]: m for m in arm[i]["gate"]["target_mappings"]}
                for name, arm in arms.items() if "target_mappings" in arm[i]["gate"]}
        cases = [{"sample_key": row["sample_key"], "source_record_index": index, "qa_type": row["qa_type"],
                  "event_id": target["event_id"], "label": target["label"],
                  "arms": {name: mapping[target["event_id"]] for name, mapping in maps.items()}}
                 for target in row["target_set"]["event_targets"]]
        target_rows.extend(cases)
        html.append('<details open><summary>Target coverage and review reasons</summary>' + _pre(cases) + '</details>')
        for name, arm in arms.items():
            item = arm[i]
            html.append("<details><summary>" + escape(name + " · " + item["gate"]["plan_status"]) + "</summary>"
                        + _pre(item["gate"]) + _pre(item.get("call")) + "</details>")
        html.append("</section>")
    (out / "ablation_comparison.html").write_text("\n".join(html + ["</html>"]), encoding="utf-8")
    write(out / "target_comparison.jsonl", target_rows, jsonl=True)


def publish(out, frozen, results, old, cohort, usage, *, mode, synthetic, baseline_hash, files):
    arms = {**old, **results}
    b_name = "B_v421_reaudited" if mode == "audit" else "B_v422"
    measured = generation_metrics(results[b_name])
    costs = _cost("B", results.get("B_v422", []), {"B": usage}, replay=mode == "replay",
                  synthetic=synthetic, sample_count=len(frozen))
    real_calls = costs["new_llm_calls"]
    model_status = ("NO_MODEL_CALLS_HISTORICAL_AUDIT" if mode == "audit" else
                    "REAL_MODEL_NOT_RUN" if synthetic or not usage["calls"] else "REAL_MODEL_REPLAYED" if mode == "replay"
                    else "REAL_MODEL_EXECUTED" if real_calls else "REAL_MODEL_CACHE_REUSED")
    metrics = {"format": VERSION, "status": "COMPLETE", "cohort": cohort["cohort"], "sample_count": len(frozen),
               "execution_mode": mode, "synthetic_test": synthetic, "model_execution": model_status,
               "engineering_gate": "FAIL" if measured["technical_failure_samples"] else "PASS",
               "engineering_gate_arm": b_name, **measured, "semantic_quality": "NOT_REVIEWED",
               "new_model_calls": real_calls, "additional_llm_calls_C_vs_B": 0, "baseline_model_calls": 0,
               "v421_baseline_manifest_sha256": baseline_hash, "same_frozen_requirements": True,
               "stage1_model_calls": 0, "gt_used": False, "image_reads": 0, "certificate_writes": 0,
               "new_verified_count": 0, "current_generation_cost": costs,
               "arms": {name: {**_metrics(stream), **(generation_metrics(stream)
                        if "generation_outcome" in stream[0]["gate"] else {})} for name, stream in arms.items()},
               "coverage_policy": {"C_v421": "Frozen original V4.2.1 rules.",
                                   "C_v421_under_v422": "Original responses assessed with the revised gate.",
                                   "C_v422": "New typed responses assessed with the same revised gate.",
                                   "semantic_executable_coverage": None}}
    write(out / "ablation_metrics.json", metrics)
    audit = out / "audit"
    audit.mkdir()
    write(audit / "claim_schema.jsonl", [
        {"arm": name, "sample_key": r["sample_key"], "source_record_index": r["source_record_index"],
         "generation_outcome": r["gate"]["generation_outcome"], "root_errors": r["gate"]["root_errors"],
         "claim_schema_diagnostics": r["gate"]["claim_schema_diagnostics"]}
        for name, stream in results.items() if name.startswith("B") for r in stream], jsonl=True)
    write(audit / "cache_replay.json", {"status": "PASS" if mode == "replay" else "REPLAY_NOT_RUN_IN_THIS_INVOCATION",
          "cache_opened": mode != "audit", "cache_bytes_unchanged": True if mode != "run" else None,
          "cache_writes": 0 if mode != "run" else None, "cache_hits": usage["cache_hits"], "new_model_calls": real_calls,
          "replay_exact_arm_artifact_bytes": True if mode == "replay" else None,
          "replayed_arm_files": list(files.values()) if mode == "replay" else []})
    _comparison(out, frozen, arms, metrics)
    review = {name: arms[name] for name in ("C_v421_under_v422", "C_v422") if name in arms}
    _review(out, frozen, review)
    return metrics
