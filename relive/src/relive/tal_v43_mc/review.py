"""Separate independent assessment of individual propositions and their sets."""

import csv
from collections import Counter
from pathlib import Path

from relive.claim_revalidation.offline import digest, write
from relive.stage2_single_pass_v41.storage import seal, verify
from relive.stage2_target_aware_v42.sources import fresh_output, write_csv
from relive.storage.artifacts import canonical_json, stable_hash
from relive.tal_v43.report import CASE_TYPES, DIMENSIONS, USABILITY, _rate

from . import VERSION
from .contract import ARMS
from .workflow import NO_EFFECTS, load_pair


CLAIM_FORM = "tal_mc_claim_blind_review.csv"
TARGET_FORM = "tal_mc_target_blind_review.csv"
CLAIM_FLAGS = ("independently_testable", "independent_evidence_value", "redundant", "compound_claim",
               "unsupported_specificity", "unnecessary_conjunction", "unnecessary_exclusion", "observed_video_assertion")
SET_SCORES = (*DIMENSIONS, "visual_semantic_coverage", "complementarity")
TARGET_SCORES = ("semantic_usability", *SET_SCORES, "unnecessary_abstention", "case_types")
REVIEWER_FIELDS = ("reviewer_id", "reviewer_type", "notes")
CONTRASTS = (("MC0", "MC1", "PROMPT"), ("MC1", "MC2", "STAGE1_REQUIREMENTS"), ("MC1", "MC3", "DIRECT_RAG"))


def _queues(inputs, results, salt):
    questions = {r["sample_key"]: r["question"] for r in inputs}
    claim_rows, target_rows, key_rows = {}, {}, {}
    for r in results:
        common = {"target_action": r["target_action"], "public_question": questions[r["sample_key"]]}
        binding = {k: r[k] for k in ("sample_key", "source_record_index", "target_id", "arm")}
        target_id = stable_hash([salt, "target", binding])[:24]
        target_rows[target_id] = {"review_id": target_id, **common,
                                  "claims_json": canonical_json([c["predicate"] for c in r["claims"]]),
                                  "model_abstention_reason": (r["abstention_reason"] or "") if r["status"] == "MODEL_ABSTAINED" else ""}
        key_rows[target_id] = {**binding, "review_id": target_id, "review_level": "target", "claim_count": len(r["claims"])}
        raw_text = [c["predicate"] for c in r["candidates"]]
        for position, candidate in enumerate(r["candidates"], 1):
            claim_id = stable_hash([salt, "claim", binding, position])[:24]
            claim_rows[claim_id] = {"review_id": claim_id, **common, "candidate_position": str(position),
                                   "predicate": candidate["predicate"], "candidate_set_json": canonical_json(raw_text)}
            key_rows[claim_id] = {**binding, "review_id": claim_id, "review_level": "claim", "candidate_position": position,
                                  "structurally_admitted": r["status"] == "STRUCTURALLY_VALID" and not candidate["structural_errors"]}
    return claim_rows, target_rows, key_rows


def _validate_target_review(row, claim_count):
    if row["semantic_usability"] not in USABILITY:
        raise ValueError("MC_TARGET_USABILITY_REQUIRED")
    if claim_count:
        if any(row[name] not in {"0", "1", "2"} for name in (*DIMENSIONS, "visual_semantic_coverage")):
            raise ValueError("MC_TARGET_ORDINAL_SCORES_REQUIRED")
    elif (row["semantic_usability"] != "UNUSABLE" or row["visual_semantic_coverage"] != "0"
          or row["discriminability"] != "0" or any(row[name] for name in DIMENSIONS if name != "discriminability")):
        raise ValueError("MC_EMPTY_TARGET_REQUIRES_UNUSABLE_ZERO_COVERAGE_AND_DISCRIMINABILITY")
    if row["complementarity"] not in ({"0", "1", "2"} if claim_count > 1 else {""}):
        raise ValueError("MC_COMPLEMENTARITY_APPLIES_TO_MULTI_CLAIM_SETS")
    if row["unnecessary_abstention"] not in ({"YES", "NO"} if row["model_abstention_reason"] else {""}):
        raise ValueError("MC_ABSTENTION_REVIEW_MISMATCH")
    case_types = {tag.strip() for tag in row["case_types"].split(",") if tag.strip()}
    if case_types - CASE_TYPES:
        raise ValueError("MC_UNKNOWN_CASE_TYPE")


def _read_review(path, expected, key_rows, scores):
    if path is None:
        return {}
    seen, reviewed = set(), {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not {*scores, *REVIEWER_FIELDS, "review_id"} <= set(reader.fieldnames):
            raise ValueError("MC_REVIEW_HEADER_INVALID")
        for row in reader:
            ident = row["review_id"]
            if (ident in seen or ident not in expected or None in row or any(value is None for value in row.values())
                    or any(row.get(key) != value for key, value in expected[ident].items())):
                raise ValueError("MC_BLINDED_REVIEW_ROW_CHANGED_OR_DUPLICATE")
            seen.add(ident)
            if not any(row[name].strip() for name in (*scores, *REVIEWER_FIELDS)):
                continue
            if not row["reviewer_id"].strip() or row["reviewer_type"] not in {"HUMAN", "AI"}:
                raise ValueError("MC_REVIEWER_ID_AND_TYPE_REQUIRED")
            if scores == CLAIM_FLAGS:
                if any(row[key] not in {"YES", "NO"} for key in CLAIM_FLAGS):
                    raise ValueError("MC_CLAIM_REVIEW_FLAGS_REQUIRED")
            else:
                _validate_target_review(row, key_rows[ident]["claim_count"])
            reviewed[ident] = {name: row[name] for name in (*scores, *REVIEWER_FIELDS)}
    return reviewed


def _assigned_scores(reviews, keys):
    assigned = {}
    for ident, score in reviews.items():
        if score["reviewer_type"] == "HUMAN":
            key = keys[ident]
            target = (key["sample_key"], key["arm"])
            if key["review_level"] == "claim":
                target += (key["candidate_position"],)
            assigned[target] = score
    return assigned


def _mean(values):
    return {"n": len(values), "mean": sum(values) / len(values) if values else None}


def _cost(entries):
    native = [r["call"]["generation_metadata"] for r in entries]
    tokens = {}
    for key in ("input_token_count", "generated_token_count"):
        measured = [m[key] for m in native if type(m.get(key)) is int]
        tokens[key] = {"total": sum(measured) if len(measured) == len(native) else None, "measured_calls": len(measured)}
    return {"requests": len(entries), "tokens": tokens,
            "recorded_latency_seconds": sum(r["call"]["recorded_latency_seconds"] for r in entries),
            "finish_reasons": dict(Counter(m.get("finish_reason") or "UNKNOWN" for m in native))}


def _arm_summary(results, raw, claim_scores, target_scores, arm):
    group = [r for r in results if r["arm"] == arm]
    responses = [r for r in raw if r["arm"] == arm]
    claims = [score for key, score in claim_scores.items() if key[1] == arm]
    assessments = [score for key, score in target_scores.items() if key[1] == arm]
    return {
        "claim_level": {"raw_parseable_candidates": sum(len(r["candidates"]) for r in group),
                        "structurally_admitted_claims": sum(len(r["claims"]) for r in group),
                        "human_reviewed_claims": len(claims),
                        **{key + "_rate": _rate(sum(c[key] == "YES" for c in claims), len(claims)) for key in CLAIM_FLAGS}},
        "target_level": {"targets": len(group), "human_reviewed_targets": len(assessments),
                         "claims_per_target": _mean([len(r["claims"]) for r in group]),
                         "raw_parseable_claims_per_target": _mean([len(r["candidates"]) for r in group]),
                         "structural_coverage": _rate(sum(bool(r["claims"]) for r in group), len(group)),
                         "claim_set_semantic_usability": _rate(sum(a["semantic_usability"] == "USABLE" for a in assessments), len(assessments)),
                         "unnecessary_abstention_rate": _rate(sum(a["unnecessary_abstention"] == "YES" for a in assessments),
                                                               sum(bool(a["unnecessary_abstention"]) for a in assessments)),
                         **{("action_level_discriminability" if k == "discriminability" else k):
                            _mean([int(a[k]) for a in assessments if a[k] != ""]) for k in SET_SCORES}},
        "generation_cost": {"assigned_requests": _cost(responses),
                            "distinct_requests_attributed": _cost([r for r in responses if r["inference_origin_arm"] == arm])},
    }


def _claim_quality_for_target(row, scores):
    expected = [(row["sample_key"], row["arm"], i) for i in range(1, len(row["candidates"]) + 1)]
    if not expected or any(key not in scores for key in expected):
        return {}
    group = [scores[key] for key in expected]
    useful = sum(score["independent_evidence_value"] == "YES" and score["independently_testable"] == "YES"
                 and score["redundant"] == "NO" and row["status"] == "STRUCTURALLY_VALID" and not candidate["structural_errors"]
                 for score, candidate in zip(group, row["candidates"]))
    return {"independent_evidence_count": useful,
            **{key + "_rate": _rate(sum(c[key] == "YES" for c in group), len(group))["rate"] for key in CLAIM_FLAGS}}


def _pairs(results, claim_scores, target_scores):
    pairs = []
    by_key = {(row["sample_key"], row["arm"]): row for row in results}
    ordered_keys = list(dict.fromkeys(row["sample_key"] for row in results))
    for left, right, factor in CONTRASTS:
        for key in ordered_keys:
            a, b = by_key[(key, left)], by_key[(key, right)]
            exposed = factor == "PROMPT" or b["requirements_supplied"] or b["direct_context_supplied"]
            a_score, b_score = target_scores.get((key, left)), target_scores.get((key, right))
            changes = {"claims_per_target": len(b["claims"]) - len(a["claims"])}
            if a_score and b_score:
                for k in ("visual_semantic_coverage", "discriminability", "complementarity"):
                    if a_score[k] != "" and b_score[k] != "":
                        changes[k] = int(b_score[k]) - int(a_score[k])
                changes["claim_set_semantic_usability"] = int(b_score["semantic_usability"] == "USABLE") - int(a_score["semantic_usability"] == "USABLE")
            a_claim, b_claim = _claim_quality_for_target(a, claim_scores), _claim_quality_for_target(b, claim_scores)
            for metric in a_claim.keys() & b_claim.keys():
                if a_claim[metric] is not None and b_claim[metric] is not None:
                    changes[metric] = b_claim[metric] - a_claim[metric]
            pairs.append({"factor": factor, "exposed": exposed, "sample_key": key, "source_record_index": a["source_record_index"],
                          "target_action": a["target_action"], "baseline": a, "variant": b,
                          "both_targets_human_reviewed": bool(a_score and b_score), "changes": changes})
    return pairs


def _pair_summaries(pairs):
    reports, examples = {}, []
    for _, _, factor in CONTRASTS:
        group = [r for r in pairs if r["factor"] == factor]
        eligible = [r for r in group if r["exposed"]]
        metric_names = sorted({k for r in eligible for k in r["changes"]})
        changes = {}
        for name in metric_names:
            values = [r["changes"][name] for r in eligible if name in r["changes"]]
            changes[name] = {**_mean(values), "increased": sum(v > 0 for v in values),
                             "decreased": sum(v < 0 for v in values), "unchanged": sum(v == 0 for v in values)}
        reports[factor] = {"target_pairs": len(group), "exposed_target_pairs": len(eligible),
                           "human_reviewed_exposed_target_pairs": sum(r["both_targets_human_reviewed"] for r in eligible),
                           "variant_minus_baseline": changes}
        for label, matches in (
            ("HUMAN_COVERAGE_OR_DISCRIMINABILITY_GAIN", [r for r in eligible if
             min(r["changes"].get("visual_semantic_coverage", -1), r["changes"].get("discriminability", -1)) >= 0
             and max(r["changes"]["visual_semantic_coverage"], r["changes"]["discriminability"]) > 0]),
            ("HUMAN_COVERAGE_OR_DISCRIMINABILITY_LOSS", [r for r in eligible if
             min(r["changes"].get("visual_semantic_coverage", 0), r["changes"].get("discriminability", 0)) < 0]),
        ):
            if matches:
                examples.append({**matches[0], "selection_reason": label})
    return reports, examples


def _markdown(summary):
    lines = ["# TAL multi-claim 评估", "", f"队列 `{summary['cohort']}` · 状态 `{summary['semantic_status']}`", "",
             "| 实验臂 | 结构覆盖 | 每题结构通过候选数 | 人工覆盖评分均值 | 人工动作判别性均值 |",
             "|---|---:|---:|---:|---:|"]
    for arm, report in summary["by_arm"].items():
        r = report["target_level"]
        cov = r["structural_coverage"]
        scores = [r[k]["mean"] for k in ("claims_per_target", "visual_semantic_coverage", "action_level_discriminability")]
        lines.append("| " + " | ".join([arm, f"{cov['numerator']}/{cov['denominator']}",
                                          *["待审" if value is None else f"{value:.2f}" for value in scores]]) + " |")
    lines += ["", "| 对照 | 传入增量的题数 | 视觉覆盖变化 | 动作判别性变化 | 独立有用候选数变化 | 复合率变化 |",
              "|---|---:|---:|---:|---:|---:|"]
    for left, right, factor in CONTRASTS:
        pair = summary["paired_contrasts"][factor]
        metrics = [pair["variant_minus_baseline"].get(key) for key in (
            "visual_semantic_coverage", "discriminability", "independent_evidence_count", "compound_claim_rate")]
        values = [f"{m['mean']:+.2f} (n={m['n']})" if m and m["n"] else "—" for m in metrics]
        lines.append("| " + " | ".join([f"{right} − {left}", str(pair["exposed_target_pairs"]), *values]) + " |")
    lines += ["", "请结合 `evaluation_summary.json` 中的暴露子集、成对变化和调用成本解读结果。",
              "重点复核保留的独立视觉线索、复合或冗余问题，以及候选组与相近动作的区别。"]
    if summary["semantic_status"] == "HUMAN_SCORES_COMPLETE":
        lines += ["", "优先选择在同题人工评分中提高视觉覆盖和动作判别性、并能控制复合率的最简输入组合。",
                  "只有代表性失败表明候选间的关系影响解释时，才考虑后续角色或关系规划。"]
    else:
        lines += ["", "策略优劣、代表性语义得失和角色或关系规划的价值，仍需完整同题盲审。"]
    return "\n".join(lines) + "\n"


def evaluate(*, experiment_dir, run_dir, replay_dir, output_dir, claim_review_csv=None, target_review_csv=None):
    protected = [experiment_dir, run_dir, replay_dir, *[x for x in (claim_review_csv, target_review_csv) if x]]
    out = fresh_output(output_dir, *protected)
    source_reviews = {name: digest(path) for name, path in (("claim", claim_review_csv), ("target", target_review_csv)) if path}
    experiment, original, replay, inputs, results, raw, run_summary = load_pair(experiment_dir, run_dir, replay_dir)
    claims, targets, keys = _queues(inputs, results, original["manifest_sha256"])
    reviewed_claims = _read_review(claim_review_csv, claims, keys, CLAIM_FLAGS)
    reviewed_targets = _read_review(target_review_csv, targets, keys, TARGET_SCORES)
    claim_scores = _assigned_scores(reviewed_claims, keys)
    target_scores = _assigned_scores(reviewed_targets, keys)
    if original["synthetic_test"]:
        semantic = "SYNTHETIC_ENGINEERING_ONLY"
    elif len(claim_scores) == len(claims) and len(target_scores) == len(targets):
        semantic = "HUMAN_SCORES_COMPLETE"
    else:
        semantic = "HUMAN_REVIEW_PENDING"
    pairs = _pairs(results, claim_scores, target_scores)
    contrasts, examples = _pair_summaries(pairs)
    arms = {arm: _arm_summary(results, raw, claim_scores, target_scores, arm) for arm in ARMS}
    summary = {"format": VERSION + "-evaluation", "status": "COMPLETE", "cohort": experiment["binding"]["cohort"],
               "synthetic_test": original["synthetic_test"], "semantic_status": semantic, "by_arm": arms,
               "engineering_gate": "PASS" if run_summary["technical_failures"] == 0 else "FAIL",
               "technical_failures": run_summary["technical_failures"], "paired_contrasts": contrasts,
               "unique_generation_cost": _cost([r for r in raw if r["arm"] == r["inference_origin_arm"]]),
               "run_usage": run_summary["usage"], "claim_review_total": len(claims), "claim_review_human": len(claim_scores),
               "target_review_total": len(targets), "target_review_human": len(target_scores),
               "reviewed_claims_other": len(reviewed_claims) - len(claim_scores),
               "reviewed_targets_other": len(reviewed_targets) - len(target_scores),
               "review_source_sha256": source_reviews,
               "model_calls_made": 0, "cache_writes": 0, **NO_EFFECTS}
    if verify(run_dir) != original or verify(replay_dir) != replay:
        raise ValueError("MC_RUN_OR_REPLAY_CHANGED_DURING_REVIEW")
    for name, path in (("claim", claim_review_csv), ("target", target_review_csv)):
        if path and digest(path) != source_reviews[name]:
            raise ValueError("MC_REVIEW_SCORES_CHANGED_DURING_EVALUATION")
    out.mkdir(parents=True)
    for name, queue, fields in ((CLAIM_FORM, claims, CLAIM_FLAGS), (TARGET_FORM, targets, TARGET_SCORES)):
        immutable = list(next(iter(queue.values()))) if queue else ["review_id", "target_action", "public_question",
                                                                   "candidate_position", "predicate", "candidate_set_json"]
        write_csv(out / name, [queue[rid] for rid in sorted(queue)], [*immutable, *fields, *REVIEWER_FIELDS])
    write(out / "review_unblind_key.jsonl", [keys[rid] for rid in sorted(keys)], jsonl=True)
    write(out / "submitted_reviews.jsonl", [{**keys[rid], **rating} for rid, rating in
                                            sorted({**reviewed_claims, **reviewed_targets}.items())], jsonl=True)
    write(out / "paired_results.jsonl", pairs, jsonl=True)
    write(out / "representative_cases.jsonl", examples, jsonl=True)
    write(out / "evaluation_summary.json", summary)
    (out / "evaluation_report.md").write_text(_markdown(summary), encoding="utf-8")
    seal(out, format=summary["format"], source_run_sha256=original["manifest_sha256"], replay_sha256=replay["manifest_sha256"])
    return summary
