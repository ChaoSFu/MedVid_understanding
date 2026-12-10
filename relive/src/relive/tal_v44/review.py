"""Mixed historical/new blind review, two-level metrics, and target-paired estimates."""

import csv
from collections import Counter, defaultdict
from functools import lru_cache
import random
from pathlib import Path

from relive.claim_revalidation.offline import digest, write
from relive.stage2_single_pass_v41.storage import seal, verify
from relive.stage2_target_aware_v42.sources import fresh_output, write_csv
from relive.storage.artifacts import stable_hash
from relive.tal_v43_mc.review import (CLAIM_FLAGS, REVIEWER_FIELDS, SET_SCORES, TARGET_SCORES, _cost,
                                     _queues, _read_review)
from relive.tal_v43_mc.workflow import NO_EFFECTS

from . import VERSION
from .contract import ARMS
from .experiment import load_pair


CLAIM_FORM = "tal44_claim_blind_review.csv"
TARGET_FORM = "tal44_target_blind_review.csv"
FAILURE_FIELDS = ("action_semantic_misunderstanding", "neighboring_action_or_granularity_error")
CONTRASTS = (("MC1", "MC2"), ("MC2", "SG1"), ("MC2", "SG2"), ("MC2", "SG3"), ("SG1", "SG3"), ("SG2", "SG3"))
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 44
USEFUL = "independently_testable_useful_nonredundant"
RISK_FLAGS = ("compound_claim", "unsupported_specificity", "unnecessary_conjunction", "unnecessary_exclusion",
              "observed_video_assertion")


def _mean(values):
    return {"n": len(values), "mean": sum(values) / len(values) if values else None}


def _rate(numerator, denominator):
    return {"count": numerator, "n": denominator, "rate": numerator / denominator if denominator else None}


def _diagnoses(path, submitted):
    diagnoses = {}
    if path:
        with Path(path).open(encoding="utf-8-sig", newline="") as stream:
            for r in csv.DictReader(stream):
                values = {k: r.get(k, "") for k in FAILURE_FIELDS}
                if any(value not in {"", "YES", "NO", "UNCERTAIN"} for value in values.values()):
                    raise ValueError("TAL44_FAILURE_REVIEW_VALUE_INVALID")
                if any(values.values()) and r["review_id"] not in submitted:
                    raise ValueError("TAL44_FAILURE_CODE_REQUIRES_TARGET_RATING")
                diagnoses[r["review_id"]] = values
    return diagnoses


def _assigned(keys, claims, targets, diagnoses):
    claim_index, target_index = defaultdict(dict), {}
    for rid, item in claims.items():
        row = keys[rid]
        claim_index[(row["sample_key"], row["arm"])][row["candidate_position"]] = {**item, **row}
    for rid, item in targets.items():
        row = keys[rid]
        target_index[(row["sample_key"], row["arm"])] = {**item, **diagnoses.get(rid, {}), **row}
    return claim_index, target_index


def _is_useful(claim):
    return (claim["structurally_admitted"] and claim["independently_testable"] == "YES"
            and claim["independent_evidence_value"] == "YES" and claim["redundant"] == "NO")


def _claim_counts(annotations):
    return {**{flag: sum(r[flag] == "YES" for r in annotations) for flag in CLAIM_FLAGS},
            USEFUL: sum(_is_useful(r) for r in annotations)}


def _summary_units(results, claim_index, target_index):
    units = {}
    for row in results:
        key = (row["sample_key"], row["arm"])
        claim_reviews = list(claim_index.get(key, {}).values())
        target = target_index.get(key, {})
        counts = _claim_counts(claim_reviews)
        complete = len(claim_reviews) == len(row["candidates"])
        verdict = target.get("semantic_usability")
        # An empty response has no claim rows. It becomes a scored zero once
        # the target review confirms the empty set, rather than by vacuity.
        useful_scored = complete and (bool(row["candidates"]) or verdict is not None)
        scores = {"claims_per_target": len(row["claims"]), "raw_candidates_per_target": len(row["candidates"]),
                  "independent_useful_claims_per_target": counts[USEFUL] if useful_scored else None,
                  "usable": int(verdict == "USABLE") if verdict else None}
        for metric in SET_SCORES:
            value = target.get(metric)
            scores[metric] = int(value) if value else None
        for field in FAILURE_FIELDS:
            label = target.get(field)
            scores[field] = int(label == "YES") if label in {"YES", "NO"} else None
        units[key] = {"row": row, "verdict": verdict, "scores": scores, "claim_counts": counts,
                      "reviewed_claims": len(claim_reviews), "complete_claim_review": complete}
    return units


@lru_cache(maxsize=30)
def _bootstrap_indices(n):
    rng = random.Random(BOOTSTRAP_SEED)
    return [tuple(rng.randrange(n) for _ in range(n)) for _ in range(BOOTSTRAP_DRAWS)]


def _quantiles(draws):
    ordered = sorted(draws)
    return [ordered[int(p * (len(ordered) - 1))] for p in (0.025, 0.975)]


def _paired_delta(values):
    n = len(values)
    if not n:
        return {"n_target_pairs": 0, "delta": None, "ci95": None}
    return {"n_target_pairs": n, "delta": sum(values) / n,
            "ci95": _quantiles(sum(values[i] for i in sample) / n for sample in _bootstrap_indices(n)),
            "increased": sum(v > 0 for v in values), "decreased": sum(v < 0 for v in values)}


def _micro_delta(pairs, flag):
    counts = [(a["claim_counts"][flag], a["reviewed_claims"], b["claim_counts"][flag], b["reviewed_claims"])
              for a, b in pairs]
    n = len(counts)
    if not n:
        return {"n_target_pairs": 0, "delta": None, "ci95": None}
    a, na, b, nb = zip(*counts)
    samples = _bootstrap_indices(n)
    return {"n_target_pairs": n, "delta": sum(b) / sum(nb) - sum(a) / sum(na),
            "ci95": _quantiles(sum(b[i] for i in ids) / sum(nb[i] for i in ids)
                               - sum(a[i] for i in ids) / sum(na[i] for i in ids) for ids in samples)}


def _arm_scores(group, traces):
    claims = {}
    for flag in (*CLAIM_FLAGS, USEFUL):
        claims[flag] = {"micro": _rate(sum(u["claim_counts"][flag] for u in group), sum(u["reviewed_claims"] for u in group)),
                        "target_macro": _mean([u["claim_counts"][flag] / u["reviewed_claims"] for u in group
                                               if u["complete_claim_review"] and u["reviewed_claims"]])}
    metrics = {k: _mean([u["scores"][k] for u in group if u["scores"][k] is not None]) for k in group[0]["scores"]}
    outcomes = Counter(u["verdict"] for u in group if u["verdict"])
    return {"target_count": len(group), "raw_generation_coverage": _rate(sum(bool(u["row"]["candidates"]) for u in group), len(group)),
            "structural_coverage": _rate(sum(bool(u["row"]["claims"]) for u in group), len(group)),
            "target_level": metrics, "target_usability_counts": dict(outcomes), "claim_level": claims,
            "generation_cost": _cost(traces),
            "distinct_requests_attributed": _cost([r for r in traces if r["arm"] == r["inference_origin_arm"]])}


def _compare(units, samples):
    rows, metrics = [], {}
    for old, new in CONTRASTS:
        pairs = [(units[(key, old)], units[(key, new)]) for key in samples]
        labels = Counter(f"{a['verdict']}_TO_{b['verdict']}" for a, b in pairs if a["verdict"] and b["verdict"])
        for a, b in pairs:
            row = a["row"]
            rows.append({"comparison": f"{new}-{old}", "sample_key": row["sample_key"],
                         "source_record_index": row["source_record_index"], "target_action": row["target_action"],
                         "before": a["verdict"], "after": b["verdict"],
                         "changes": {k: b["scores"][k] - value for k, value in a["scores"].items()
                                     if value is not None and b["scores"][k] is not None}})
        scored_claims = [(a, b) for a, b in pairs if all(u["complete_claim_review"] and u["reviewed_claims"] for u in (a, b))]
        metrics[f"{new}-{old}"] = {
            "target_count": len(pairs), "transitions": dict(labels),
            "target_level": {k: _paired_delta([b["scores"][k] - a["scores"][k] for a, b in pairs
                                               if a["scores"][k] is not None and b["scores"][k] is not None])
                             for k in pairs[0][0]["scores"]},
            "claim_level": {flag: {"micro": _micro_delta(scored_claims, flag),
                                   "target_macro": _paired_delta([b["claim_counts"][flag] / b["reviewed_claims"]
                                                                     - a["claim_counts"][flag] / a["reviewed_claims"]
                                                                     for a, b in scored_claims])}
                            for flag in (*CLAIM_FLAGS, USEFUL)},
        }
    cells = [[units[(key, arm)]["scores"] for arm in ("MC2", "SG1", "SG2", "SG3")] for key in samples]
    interaction = {name: _paired_delta([base + both - ground - refine for base, ground, refine, both in
                                        ([unit[name] for unit in row] for row in cells)
                                        if None not in (base, ground, refine, both)]) for name in cells[0][0]}
    return rows, metrics, interaction


def _pilot_candidates(results, claim_index, target_index):
    selected = []
    for row in results:
        key = (row["sample_key"], row["arm"])
        score = target_index.get(key, {})
        if (score.get("semantic_usability") != "USABLE" or score.get("visual_semantic_coverage") != "2"
                or score.get("discriminability") != "2"):
            continue
        claims = [c["candidate_position"] for c in claim_index.get(key, {}).values()
                  if _is_useful(c) and all(c[k] == "NO" for k in RISK_FLAGS)]
        if len(claims) >= 2:
            selected.append({k: row[k] for k in ("source_record_index", "sample_key", "arm", "target_action", "target_id")}
                            | {"review_id": score["review_id"], "candidate_positions": sorted(claims), "status": "UNVERIFIED"})
    return selected


def _report(summary):
    def score(d):
        return "待审" if d["mean"] is None else f'{d["mean"]:.2f} (n={d["n"]})'

    def delta(d):
        return ("待审" if d["delta"] is None else
                f"{d['delta']:+.2f} [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}] (n={d['n_target_pairs']})")

    lines = ["# TAL V4.4 同题诊断", "", f"队列 `{summary['scope']}`，审查状态 `{summary['review_status']}`。",
             "MC1 与 MC2 为历史真实响应。本次语义比较使用同一次混排盲审的评分。", "",
             "| 臂 | 结构覆盖 | 每题候选 | 整组可用率 | 视觉覆盖 | 判别性 | 每题独立有用线索 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for arm, d in summary["by_arm"].items():
        cov = d["structural_coverage"]
        t = d["target_level"]
        fields = ("claims_per_target", "usable", "visual_semantic_coverage", "discriminability", "independent_useful_claims_per_target")
        lines.append("| " + " | ".join([arm, f"{cov['count']}/{cov['n']}", *[score(t[name]) for name in fields]]) + " |")
    lines += ["", "| 比较 | 动作理解错误变化 | 相邻动作或粒度错误变化 | 视觉覆盖变化 | 独立有用线索变化 | 复合命题率变化（macro） |",
              "|---|---:|---:|---:|---:|---:|"]
    for name, d in summary["paired"].items():
        metrics = [d["target_level"][k] for k in (*FAILURE_FIELDS, "visual_semantic_coverage", "independent_useful_claims_per_target")]
        metrics.append(d["claim_level"]["compound_claim"]["target_macro"])
        lines.append("| " + " | ".join([name, *map(delta, metrics)]) + " |")
    lines += ["", "方括号为以题为单位的配对重采样 95% 区间。诊断值 `UNCERTAIN` 单列，不计入是非率。",
              "SG3 相对 SG1、SG2 的比较和二因素交互估计见 `evaluation_summary.json`。",
              "视频里动作是否实际发生、具体起止边界，以及被遮挡的接触或作用对象，留给后续证据搜索与视频验证。"]
    if summary["review_status"] == "RATINGS_COMPLETE":
        proportions = {arm: d["target_level"]["usable"]["mean"] for arm, d in summary["by_arm"].items()}
        best = max(proportions.values())
        leaders = ", ".join(arm for arm, rate in proportions.items() if rate == best)
        n = summary["candidate_groups_for_future_stage3_pilot"]
        lines += ["", f"本队列整组可用率的最高点估计为 {best:.1%}，对应 {leaders}。",
                  f"按独立可查且有用的线索以及组评分筛出了 {n} 个未来试点候选。",
                  "策略选择结合视觉覆盖和判别性变化、附加条件减少与否，以及每题可用证据线索数。"]
    else:
        lines += ["", "同题语义结论与试点筛选等待完整盲审。"]
    return "\n".join(lines) + "\n"


def evaluate(*, experiment_dir, run_dir, replay_dir, output_dir, claim_review_csv=None, target_review_csv=None):
    reviews = {k: p for k, p in (("claim", claim_review_csv), ("target", target_review_csv)) if p}
    source_sha = {k: digest(p) for k, p in reviews.items()}
    out = fresh_output(output_dir, experiment_dir, run_dir, replay_dir, *reviews.values())
    exp, live, replay, inputs, results, raw, run_summary = load_pair(experiment_dir, run_dir, replay_dir)
    salt = stable_hash([exp["manifest_sha256"], live["manifest_sha256"], VERSION])
    claim_queue, target_queue, keys = _queues(inputs, results, salt)
    claims = _read_review(claim_review_csv, claim_queue, keys, CLAIM_FLAGS)
    targets = _read_review(target_review_csv, target_queue, keys, TARGET_SCORES)
    diagnoses = _diagnoses(target_review_csv, targets)
    claim_index, target_index = _assigned(keys, claims, targets, diagnoses)
    reviewers = sorted({(r["reviewer_id"], r["reviewer_type"]) for r in (*claims.values(), *targets.values())})
    if len(claims) == len(claim_queue) and len(targets) == len(target_queue):
        state = "RATINGS_COMPLETE"
    else:
        state = "PARTIAL_REVIEW" if claims or targets else "BLIND_REVIEW_PENDING"
    units = _summary_units(results, claim_index, target_index)
    samples = [r["sample_key"] for r in inputs]
    pairs, comparison, interaction = _compare(units, samples)
    pilot = _pilot_candidates(results, claim_index, target_index) if state == "RATINGS_COMPLETE" else []
    summary = {"format": VERSION + "-evaluation", "status": "COMPLETE", "scope": live["scope"], "review_status": state,
               "engineering_gate": "PASS" if run_summary["technical_failures"] == 0 else "FAIL",
               "reviewers": reviewers, "reviewed_claims": len(claims), "claim_review_rows": len(claim_queue),
               "reviewed_targets": len(targets), "target_review_rows": len(target_queue), "review_source_sha256": source_sha,
               "by_arm": {arm: _arm_scores([units[(key, arm)] for key in samples], [r for r in raw if r["arm"] == arm]) for arm in ARMS},
               "paired": comparison, "interaction_SG3_minus_SG1_minus_SG2_plus_MC2": interaction,
               "diagnosis_review_counts": {k: dict(Counter(d.get(k, "") or "MISSING" for d in target_index.values()))
                                           for k in FAILURE_FIELDS},
               "bootstrap": {"unit": "TARGET", "replicates": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED, "confidence": 0.95},
               "candidate_groups_for_future_stage3_pilot": len(pilot), "run_usage": run_summary["usage"],
               "model_calls_made": 0, "cache_writes": 0, **NO_EFFECTS}
    if (verify(run_dir) != live or verify(replay_dir) != replay or verify(experiment_dir) != exp
            or any(digest(path) != source_sha[k] for k, path in reviews.items())):
        raise ValueError("TAL44_REVIEW_INPUT_CHANGED")
    out.mkdir(parents=True)
    claim_columns = ("review_id", "target_action", "public_question", "candidate_position", "predicate", "candidate_set_json")
    target_columns = ("review_id", "target_action", "public_question", "claims_json", "model_abstention_reason")
    write_csv(out / CLAIM_FORM, [claim_queue[k] for k in sorted(claim_queue)], (*claim_columns, *CLAIM_FLAGS, *REVIEWER_FIELDS))
    write_csv(out / TARGET_FORM, [target_queue[k] for k in sorted(target_queue)],
              (*target_columns, *TARGET_SCORES, *FAILURE_FIELDS, *REVIEWER_FIELDS))
    write(out / "review_unblind_key.jsonl", [keys[k] for k in sorted(keys)], jsonl=True)
    write(out / "submitted_reviews.jsonl", [{**keys[k], **r, **diagnoses.get(k, {})} for k, r in
                                            sorted({**claims, **targets}.items())], jsonl=True)
    write(out / "paired_targets.jsonl", pairs, jsonl=True)
    write(out / "future_stage3_pilot_candidates.jsonl", pilot, jsonl=True)
    write(out / "evaluation_summary.json", summary)
    (out / "evaluation_report.md").write_text(_report(summary), encoding="utf-8")
    seal(out, format=summary["format"], source_run_sha256=live["manifest_sha256"], replay_sha256=replay["manifest_sha256"])
    return summary
