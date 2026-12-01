"""Build an arm-blind packet and aggregate explicit reviewer decisions."""

from collections import Counter
from html import escape
from pathlib import Path

from RAG.stage1_rag.common import file_hash, jsonl, new_output, seal, separate_output, stable_hash, verify, write_json
from RAG.stage1_rag_v11.contracts import REQ_FIELDS

from .cohort import NO_GT, QA_TYPES, SEED, load_cohort
from .runner import load_baseline


FORMAT = "stage1-rag-matched-blind-review-v1"
DIMENSIONS = ("question_coverage", "observability", "unsupported_assumptions", "overall")
CHOICES = ("A", "B", "TIE")


def _public_plan(row):
    result = row["result"]
    return {"status": row["status"], "requirements": [
        {field: item[field] for field in REQ_FIELDS} for item in result["requirements"]
    ] if result else []}


def _html(pairs):
    parts = ["""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Stage 1 计划盲审</title>
<style>
body{margin:2rem auto;padding:0 1rem;max-width:75rem;font:16px/1.55 system-ui,sans-serif;color:#172335}
section{border-top:1px solid #ccd5e0;padding:1rem 0}.pair{display:grid;grid-template-columns:repeat(2,1fr);gap:1rem}
article{border:1px solid #ccd5e0;border-radius:.5rem;padding:0 1rem}.tag{color:#415771;font-size:.9rem}
@media(max-width:720px){.pair{grid-template-columns:1fr}}p{white-space:pre-wrap}
</style><h1>Stage 1 计划盲审</h1>
<p>根据原题评价两份计划。检查是否覆盖目标、时间、动作或子任务，需求是否可对应可观察的证据，是否引入题目没有要求的硬条件。题目已足够清楚时，弃答可计为覆盖不足。</p>
<p>在工作副本中填写 <a href="review_template.jsonl">审查表</a>。各维度填 A、B 或 TIE。存在技术失败的题标记为 NOT_COMPARABLE，从语义胜负中单独列出。以题为单位填写 overall，并在 notes 中简述理由。</p>"""]
    for row in pairs:
        parts.append(f"<section><h2>{escape(row['pair_id'])} · {escape(row['qa_type'])}</h2>"
                     f"<p>{escape(row['question'])}</p><div class='pair'>")
        for side in ("A", "B"):
            plan = row[side]
            parts.append(f"<article><h3>{side} · {escape(plan['status'])}</h3><ol>")
            for item in plan["requirements"]:
                label = " / ".join(item[field] for field in ("importance", "type", "evidence_type"))
                parts.append(f"<li><span class='tag'>{escape(label)}</span><p>{escape(item['description'])}</p></li>")
            parts.append("</ol></article>")
        parts.append("</div></section>")
    return "\n".join(parts) + "\n"


def _status_summary(pairs):
    return {
        "pair_count": len(pairs),
        "baseline": dict(sorted(Counter(b["status"] for b, _ in pairs).items())),
        "rag": dict(sorted(Counter(r["status"] for _, r in pairs).items())),
        "joint_status_counts": dict(sorted(Counter(f"{b['status']} | {r['status']}" for b, r in pairs).items())),
        "technical_failure_pairs": sum(any(row["status"] == "MODEL_OR_SCHEMA_FAILURE" for row in pair) for pair in pairs),
    }


def prepare_review(cohort_dir, baseline_dir, output_dir):
    separate_output(output_dir, cohort_dir, baseline_dir)
    _, _, rag = load_cohort(cohort_dir)
    baseline, binding = load_baseline(cohort_dir, baseline_dir)
    pairs = list(zip(baseline, rag, strict=True))
    blinded, key, template = [], [], []
    by_type = {}
    for qa_type in QA_TYPES:
        group = [pair for pair in pairs if pair[0]["qa_type"] == qa_type]
        by_type[qa_type] = _status_summary(group)
        group.sort(key=lambda pair: stable_hash([SEED, "arm-order", pair[0]["sample_key"]]))
        for index, (b, r) in enumerate(group):
            a, other = (r, b) if index < len(group) // 2 else (b, r)
            pair_id = "pair-" + stable_hash([SEED, "blind-id", b["sample_key"]])[:20]
            public = {"pair_id": pair_id, "qa_type": qa_type, "question": b["question"],
                      "A": _public_plan(a), "B": _public_plan(other)}
            blinded.append(public)
            key.append({"pair_id": pair_id, "source_record_index": b["source_record_index"],
                        "qa_type": qa_type, "A": a["arm"], "B": other["arm"]})
            row = {"pair_id": pair_id, **dict.fromkeys(DIMENSIONS), "notes": ""}
            if "MODEL_OR_SCHEMA_FAILURE" in (a["status"], other["status"]):
                row["overall"] = "NOT_COMPARABLE"
            template.append(row)
    # Independent display order so a reviewer cannot infer treatment from its position.
    blinded.sort(key=lambda row: stable_hash([SEED, "display-order", row["pair_id"]]))
    templates_by_id = {r["pair_id"]: r for r in template}
    root = new_output(output_dir)
    public_dir = root / "blind"
    write_json(public_dir / "review_pairs.jsonl", blinded, jsonl=True)
    write_json(public_dir / "review_template.jsonl", [templates_by_id[r["pair_id"]] for r in blinded], jsonl=True)
    (public_dir / "review.html").write_text(_html(blinded), encoding="utf-8")
    write_json(root / "arm_key.jsonl", key, jsonl=True)
    report = {"status": "PENDING_HUMAN_REVIEW", "all_pairs": _status_summary(pairs), "by_qa_type": by_type,
              "semantic_winners_computed": False, "synthetic_test": binding["synthetic_test"],
              "model_calls_made": 0, "cache_writes": 0, **NO_GT}
    write_json(root / "paired_status_report.json", report)
    seal(root, FORMAT, cohort_manifest_sha256=binding["cohort_manifest_sha256"],
         baseline_manifest_sha256=file_hash(Path(baseline_dir) / "manifest.json"),
         synthetic_test=binding["synthetic_test"])
    return report


def score(review_dir, decisions, output_dir):
    separate_output(output_dir, review_dir, decisions)
    root = Path(review_dir)
    manifest = verify(root, FORMAT)
    key = {r["pair_id"]: r for r in jsonl(root / "arm_key.jsonl")}
    reference = {r["pair_id"]: r for r in jsonl(root / "blind" / "review_template.jsonl")}
    entered = jsonl(decisions)
    by_id = {r["pair_id"]: r for r in entered}
    if len(by_id) != len(entered) or not by_id.keys() <= reference.keys():
        raise ValueError("INVALID_REVIEW_PAIR_IDS")
    scores = {qa: {field: Counter() for field in DIMENSIONS} for qa in QA_TYPES}
    outcomes = {qa: Counter() for qa in QA_TYPES}
    for pair_id, expected in reference.items():
        private = key[pair_id]
        qa = private["qa_type"]
        actual = by_id.get(pair_id, expected)
        if set(actual) != set(expected) or not isinstance(actual["notes"], str):
            raise ValueError("INVALID_REVIEW_FIELDS")
        if expected["overall"] == "NOT_COMPARABLE":
            if any(actual[field] != expected[field] for field in DIMENSIONS):
                raise ValueError("TECHNICAL_FAILURE_PAIR_CANNOT_BE_SCORED_SEMANTICALLY")
            outcomes[qa]["technical_failure_pairs"] += 1
            continue
        values = [actual[field] for field in DIMENSIONS]
        if any(choice not in (*CHOICES, None) for choice in values):
            raise ValueError("INVALID_BLIND_VERDICT")
        if None in values:
            outcomes[qa]["pending_pairs"] += 1
            continue
        if not actual["notes"].strip():
            raise ValueError("COMPLETED_BLIND_REVIEW_REQUIRES_NOTES")
        outcomes[qa]["scored_pairs"] += 1
        for field, choice in zip(DIMENSIONS, values):
            scores[qa][field][private[choice] if choice in ("A", "B") else "tie"] += 1
    total = sum(outcomes.values(), Counter())
    counts = {field: sum((group[field] for group in scores.values()), Counter()) for field in DIMENSIONS}
    report = {"status": "PARTIAL_HUMAN_REVIEW" if total["pending_pairs"] else "HUMAN_REVIEW_COMPLETE",
              "outcomes": total, "wins_by_criterion": counts,
              "by_qa_type": {qa: {"outcomes": outcomes[qa], "wins_by_criterion": scores[qa]} for qa in QA_TYPES},
              "blind_manifest_sha256": file_hash(root / "manifest.json"), "decisions_sha256": file_hash(decisions),
              "synthetic_test": manifest["synthetic_test"], "model_calls_made": 0, "cache_writes": 0, **NO_GT}
    write_json(new_output(output_dir) / "paired_quality_report.json", report)
    return report
