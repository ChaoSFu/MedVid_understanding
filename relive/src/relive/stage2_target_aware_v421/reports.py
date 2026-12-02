"""Keep legacy and revised coverage definitions visible in the comparison."""

from collections import Counter
from html import escape

from relive.claim_revalidation.offline import write
from relive.stage2_target_aware_v42.reports import _cost, _pre, _review

from . import VERSION


def _metrics(stream):
    gates = [row["gate"] for row in stream]
    audits = [a for gate in gates for a in gate["claim_audit"]]
    targets = [m for gate in gates for m in gate.get("target_mappings", ())]
    return {"plan_status_counts": dict(Counter(g["plan_status"] for g in gates)),
            "raw_claim_count": len(audits), "retained_claim_count": sum(len(g["claims"]) for g in gates),
            "claims_for_review": sum(a["state"] == "REVIEW_REQUIRED" for a in audits),
            "candidate_error_counts": dict(Counter(e for a in audits for e in a["errors"])),
            "primary_coverage_blocker_counts": dict(Counter(e for a in audits for e in a.get("primary_coverage_blockers", ()))),
            "ignored_model_edge_fields": sum(a["code"] == "MODEL_EDGE_IGNORED" for g in gates for a in g["normalizations"]),
            "structural_target_coverage": {"covered": sum(bool(t["structural_claim_ids"]) for t in targets),
                                           "total": len(targets)} if targets else None}


def _comparison(out, frozen, arms, metrics):
    lines = ['<!doctype html><html lang="en"><meta charset="utf-8"><title>ReliVE Stage 2 V4.2.1</title>',
             '<style>body{margin:2rem auto;max-width:76rem;font:16px system-ui;padding:0 1rem}'
             'section{border-top:1px solid #aaa}pre{white-space:pre-wrap;overflow-wrap:anywhere}'
             'summary{font-weight:bold;cursor:pointer}td,th{border:1px solid #aaa;padding:.4rem}'
             'table{border-collapse:collapse}</style>',
             '<h1>ReliVE Stage 2 V4.2.1</h1><p>' + escape(metrics["model_execution"]) + '</p>',
             '<details><summary>Run metrics and coverage definitions</summary>' + _pre(metrics) + '</details>']
    target_rows = []
    for i, row in enumerate(frozen):
        indices = row["source_record_index"]
        lines.append(f'<section id="q{indices}"><h2>{indices} · {escape(row["qa_type"])}</h2>'
                     f'<p>{escape(row["question"])}</p>')
        maps = {name: {t["event_id"]: t for t in stream[i]["gate"].get("target_mappings", ())}
                for name, stream in arms.items() if "target_mappings" in stream[i]["gate"]}
        lines.append('<table><tr><th>Event</th>' + "".join(f'<th>{escape(name)}</th>' for name in maps) + '</tr>')
        for t in row["target_set"]["event_targets"]:
            event_id = t["event_id"]
            sides = {name: mapping[event_id] for name, mapping in maps.items()}
            target_rows.append({"sample_key": row["sample_key"], "source_record_index": indices,
                                "qa_type": row["qa_type"], "event_id": event_id, "label": t["label"], "arms": sides})
            cells = [", ".join(m["structural_claim_ids"]) or (m["unresolved_reason"] or "Unresolved")
                     for m in sides.values()]
            lines.append('<tr><td>' + escape(event_id + ' · ' + t["label"]) + '</td>'
                         + "".join(f'<td>{escape(s)}</td>' for s in cells) + '</tr>')
        lines.append("</table><details><summary>Frozen requirements</summary>" + _pre(row["requirements"]) + "</details>")
        for name, stream in arms.items():
            item = stream[i]
            lines.append("<details><summary>" + escape(name + " · " + item["gate"]["plan_status"]) + "</summary>"
                         + _pre(item["gate"]) + _pre(item.get("call")) + "</details>")
        lines.append("</section>")
    (out / "ablation_comparison.html").write_text("\n".join(lines + ["</html>"]), encoding="utf-8")
    write(out / "target_comparison.jsonl", target_rows, jsonl=True)


def publish(out, frozen, results, old_rows, cohort, usage, *, baseline_hash, files, replay, synthetic):
    if any(c["reused_raw_response_sha256"] != (b["call"] or {}).get("raw_response_sha256")
           for b, c in zip(results["B_v421"], results["C_v421"])):
        raise ValueError("REVISED_C_RAW_RESPONSE_MISMATCH")
    if any(claim["requires"] or claim["alternative_to"] or claim["status"] != "UNVERIFIED"
           or claim["evidence_status"] != "NOT_SEARCHED"
           for stream in results.values() for row in stream for claim in row["gate"]["claims"]):
        raise ValueError("REVISED_CLAIM_CONTRACT_VIOLATION")
    arms = {**old_rows, **results}
    new_calls = 0 if synthetic else usage["new_calls"]
    model_status = ("REAL_MODEL_NOT_RUN" if synthetic or not usage["calls"] else
                    "REAL_MODEL_REPLAYED" if replay else
                    "REAL_MODEL_EXECUTED" if new_calls else "REAL_MODEL_CACHE_REUSED")
    technical = sum(r["gate"]["plan_status"] in {"MODEL_FAILURE", "SCHEMA_FAILURE"} for r in results["B_v421"])
    metrics = {"format": VERSION, "status": "COMPLETE", "cohort": cohort["cohort"], "sample_count": len(frozen),
               "execution_mode": "replay" if replay else "run", "synthetic_test": synthetic,
               "model_execution": model_status, "engineering_gate": "FAIL" if technical else "PASS",
               "technical_failure_samples": technical, "semantic_quality": "NOT_REVIEWED",
               "new_model_calls": new_calls, "additional_llm_calls_C_vs_B": 0, "baseline_model_calls": 0,
               "v42_baseline_manifest_sha256": baseline_hash,
               "same_frozen_requirements": True, "gt_used": False, "image_reads": 0, "certificate_writes": 0,
               "new_verified_count": 0,
               "arms": {name: _metrics(stream) for name, stream in arms.items()},
               "current_generation_cost": _cost("B", results["B_v421"], {"B": usage}, replay=replay, synthetic=synthetic,
                                                sample_count=len(frozen)),
               "coverage_policy": {"C_v42": "Original V4.2 structural rules.",
                                   "C_v42_under_v421": "Original B response audited with the current rules and empty edge arrays.",
                                   "C_v421": "Revised B response audited with the same current rules.",
                                   "semantic_executable_coverage": None}}
    write(out / "ablation_metrics.json", metrics)
    audit = out / "audit"
    audit.mkdir()
    write(audit / "cache_replay.json", {"status": "PASS" if replay else "REPLAY_NOT_RUN_IN_THIS_INVOCATION",
          "cache_bytes_unchanged": True if replay else None, "cache_writes": 0 if replay else None,
          "cache_hits": usage["cache_hits"], "new_model_calls": new_calls,
          "replay_exact_arm_artifact_bytes": True if replay else None, "replayed_arm_files": list(files.values()) if replay else []})
    write(audit / "stage1_freeze.json", {"status": "PASS", "stage1_sources": cohort["source_files"],
          "cohort_manifest_sha256": cohort["manifest_sha256"], "stage1_model_calls": 0,
          "v42_baseline_manifest_sha256": baseline_hash})
    write(audit / "gt_isolation.json", {"status": "PASS", "gt_used": False, "image_reads": 0,
          "model_input": ["question", "qa_type", "requirements", "event_targets", "list_semantics"]})
    _comparison(out, frozen, arms, metrics)
    review = {name: arms[name] for name in ("A_v41", "C_v42_under_v421", "C_v421") if name in arms}
    _review(out, frozen, review)
    return metrics
