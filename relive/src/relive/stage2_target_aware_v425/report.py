"""Produce paired target comparisons and a fixed, blinded review queue."""

from collections import Counter, defaultdict
import csv
from html import escape
from pathlib import Path

from relive.claim_revalidation.offline import read_json, write
from relive.hypothesis_graph.sources import rows
from relive.stage2_single_pass_v41.storage import seal, verify
from relive.stage2_target_aware_v42.sources import TASKS, fresh_output, write_csv
from relive.stage2_target_aware_v42.targets import OPEN
from relive.storage.artifacts import canonical_json, stable_hash

from . import VERSION
from .contract import ARMS
from .report_metrics import adjudicated, check_replay, load_arm, matching_protocol, metrics_for, rate
from .inputs import REVIEW_FILE, load_experiment

AUDIT = VERSION + "-evaluation-v1"
TRANSITIONS = (("E0", "E1"), ("E1", "E2"), ("E2", "E3"), ("E3", "E4"), ("E4", "E5"), ("E0", "E5"))
DIMENSIONS = ("visual_observability", "atomicity", "target_relevance", "discriminability",
              "knowledge_consistency", "non_redundancy")
FAILURE_ANNOTATIONS = ("NON_OBSERVABLE_CLAIM", "NON_DISCRIMINATIVE_CLAIM", "REDUNDANT_CLAIM",
                       "KNOWLEDGE_INSUFFICIENCY", "OVER_STRICT_GATE", "OTHER")
REVIEW_FIELDS = ("review_item_id", "sample_key", "qa_type", "event_id", "event_label", "question",
                 "requirements_json", "claim_text", *DIMENSIONS, "asserts_video_observation",
                 "failure_annotation", "reviewer_id", "notes")


def _load(experiment_dir, arm_dirs, replay_dirs):
    experiment, cohort, frozen, contexts = load_experiment(experiment_dir)
    if not arm_dirs or not set(replay_dirs) <= set(arm_dirs) & set(ARMS):
        raise ValueError("V425_COMPARISON_ARM_SET_INVALID")
    arms = {a: load_arm(a, arm_dirs[a], experiment, cohort, frozen, contexts) for a in ("E0", "E1", *ARMS)
            if a in arm_dirs}
    if len({x["manifest"]["synthetic_test"] for x in arms.values()}) != 1:
        raise ValueError("V425_REAL_AND_SYNTHETIC_RESULTS_CANNOT_BE_MIXED")
    if "E3" in arms:
        for arm in ("E4", "E5"):
            if arm in arms and arms[arm]["manifest"]["identity"]["parent_manifest_sha256"] != arms["E3"]["manifest"]["manifest_sha256"]:
                raise ValueError("V425_ABLATION_REQUIRES_IDENTICAL_E3_INITIAL_RESULTS")
    replay_hashes = {arm: check_replay(arms[arm], path) for arm, path in replay_dirs.items()}
    return experiment, cohort, frozen, contexts, arms, replay_hashes


def smoke_check(*, experiment_dir, arm_dirs, replay_dirs):
    _, cohort, _, _, arms, replay_hashes = _load(experiment_dir, arm_dirs, replay_dirs)
    if cohort["cohort"] != "smoke6" or set(arms) != set(ARMS) or set(replay_hashes) != set(ARMS):
        raise ValueError("V425_REQUIRES_ALL_SMOKE6_ARMS_AND_REPLAYS")
    checks = {arm: {"engineering_pass": run["summary"]["engineering_gate"] == "PASS",
                    "qualified_cues_tal_and_dense": {"tal", "dense_captioning"} <= {
                        ("tal" if s["qa_type"] == "tal" else "dense_captioning") for s in run["samples"]
                        if any(t["qualified_claim_ids"] for t in s["final_targets"].values())}}
              for arm, run in arms.items()}
    ok = all(c["engineering_pass"] for c in checks.values()) and all(
        checks[a]["qualified_cues_tal_and_dense"] for a in ("E3", "E4", "E5"))
    return {"status": "PASS" if ok else "FAIL", "cohort": "smoke6", "checks": checks,
            "synthetic_test": arms["E2"]["manifest"]["synthetic_test"], "new_model_calls": 0,
            "replay_manifest_sha256": replay_hashes, "semantic_quality": "NOT_REVIEWED"}


def _target_rows(frozen, arms):
    for pos, row in enumerate(frozen):
        status = row["target_set"]["target_extraction_status"]
        binding = {"sample_key": row["sample_key"], "source_record_index": row["source_record_index"],
                   "qa_type": row["qa_type"], "question_sha256": row["question_sha256"],
                   "target_extraction_status": status}
        if not row["target_set"]["event_targets"]:
            yield {**binding, "event_id": None, "label": None, "arms": {},
                   "failure_class": "OPEN_EVENT_DISCOVERY_REQUIRED" if status == OPEN else "TARGET_EXTRACTION_FAILURE"}
        for event in row["target_set"]["event_targets"]:
            tid = event["event_id"]
            views = {}
            for arm, run in arms.items():
                s = run["samples"][pos]
                views[arm] = {"generation_outcome": s["generation_outcome"], "initial": s["initial_targets"][tid],
                              "retry": s["retry_targets"].get(tid), "final": s["final_targets"][tid],
                              "initial_gate_corrections": [change for change in s["initial_gate_corrections"]
                                                           if change["event_id"] == tid]}
            yield {**binding, **event, "arms": views}


def _paired(arms, targets):
    paired = {}
    for left, right in TRANSITIONS:
        if left not in arms or right not in arms:
            continue
        differences = matching_protocol(arms[left], arms[right])
        counts, examples, by_task = Counter(), defaultdict(list), defaultdict(Counter)
        missed, rescued_abstention = 0, 0
        for row in targets:
            if not row["arms"]:
                continue
            a, b = (row["arms"][arm]["final"] for arm in (left, right))
            before, after = bool(a["qualified_claim_ids"]), bool(b["qualified_claim_ids"])
            transition = {(False, True): "RECOVERED", (True, False): "REGRESSED",
                          (True, True): "STILL_COVERED", (False, False): "STILL_UNCOVERED"}[(before, after)]
            missed += not before
            rescued_abstention += not before and after and a["failure_class"] == "MODEL_ABSTENTION"
            counts[transition] += 1
            by_task[row["qa_type"]][transition] += 1
            exemplars = examples[transition]
            if len(exemplars) < 3:
                exemplars.append({"source_record_index": row["source_record_index"], "event_id": row["event_id"],
                                 "label": row["label"], "prior_failure_class": a["failure_class"],
                                 "later_failure_class": b["failure_class"], "qualifying_attempt": b["effective_attempt"]})
        attribution = "MATCHED_INPUTS"
        if differences:
            attribution = "CONFOUNDED"
        elif left == "E0":
            attribution = "HISTORICAL_COMPARISON_INCLUDES_DECODER_CHANGE"
        paired[f"{left}_to_{right}"] = {
            "attribution": attribution, "binding_differences": differences, "counts": dict(counts),
            "recovery_of_uncovered": rate(counts["RECOVERED"], missed), "abstentions_with_recovered_cue": rescued_abstention,
            "by_qa_type": {k: dict(v) for k, v in by_task.items()}, "examples": dict(examples)}
    return paired


def _blind_review(targets, frozen, chosen, salt):
    by_sample = {row["sample_key"]: row for row in frozen}
    review, key = [], []
    for row in targets:
        sample_key = row["sample_key"]
        if sample_key not in chosen or not row["arms"]:
            continue
        frozen_row = by_sample[sample_key]
        for arm, data in row["arms"].items():
            view = data["final"]
            for position, claim in enumerate(view["claims"] or [None]):
                ident = stable_hash([salt, sample_key, row["event_id"], arm, position])[:24]
                review.append({"review_item_id": ident, "sample_key": sample_key, "qa_type": row["qa_type"],
                               "event_id": row["event_id"], "event_label": row["label"], "question": frozen_row["question"],
                               "requirements_json": canonical_json(frozen_row["requirements"]),
                               "claim_text": claim["text"] if claim else ""})
                key.append({"review_item_id": ident, "arm": arm, "sample_key": sample_key, "event_id": row["event_id"],
                            "claim_id": claim["claim_id"] if claim else None, "selection_stratum": chosen[sample_key]})
    return sorted(review, key=lambda r: r["review_item_id"]), key


def _semantic_review(review_path, blind, key):
    if not review_path:
        return {"status": "PENDING_HUMAN_REVIEW", "items_scored": 0, "scores": {}}
    blank = {r["review_item_id"]: r for r in blind}
    private = {r["review_item_id"]: r for r in key}
    scores, failed, observation, seen = defaultdict(list), defaultdict(set), Counter(), set()
    with Path(review_path).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            ident = row["review_item_id"]
            if ident in seen or ident not in blank or any(row[k] != v for k, v in blank[ident].items()):
                raise ValueError("V425_CLAIM_REVIEW_BINDING_INVALID")
            seen.add(ident)
            if not row["reviewer_id"].strip():
                if any(row[k].strip() for k in (*DIMENSIONS, "failure_annotation", "asserts_video_observation")):
                    raise ValueError("V425_CLAIM_REVIEW_REVIEWER_REQUIRED")
                continue
            entry = private[ident]
            arm = entry["arm"]
            if blank[ident]["claim_text"]:
                if any(row[k] not in {"0", "1", "2"} for k in DIMENSIONS) or row["asserts_video_observation"] not in {"YES", "NO"}:
                    raise ValueError("V425_CLAIM_REVIEW_SCORE_INVALID")
                scores[arm].append({k: int(row[k]) for k in DIMENSIONS})
                observation[arm] += row["asserts_video_observation"] == "YES"
            elif any(row[k] for k in (*DIMENSIONS, "asserts_video_observation")):
                raise ValueError("V425_CLAIM_REVIEW_NO_CANDIDATE_TO_SCORE")
            failure = row["failure_annotation"]
            if failure:
                if failure not in FAILURE_ANNOTATIONS:
                    raise ValueError("V425_CLAIM_REVIEW_FAILURE_TYPE_INVALID")
                failed[arm].add((entry["sample_key"], entry["event_id"], failure))
    return {"status": "HUMAN_SCORES_AVAILABLE" if scores or failed else "PENDING_HUMAN_REVIEW",
            "items_scored": sum(len(items) for items in scores.values()),
            "scores": {arm: {"items": len(items), "means": {k: sum(x[k] for x in items) / len(items) for k in DIMENSIONS},
                             "evidence_independence_violations": rate(observation[arm], len(items))}
                       for arm, items in scores.items()},
            "reviewed_target_failure_annotations": {a: dict(Counter(f for _, _, f in values)) for a, values in failed.items()}}


def _case_html(out, targets, frozen, comparisons, synthetic):
    by_sample = {r["sample_key"]: r for r in frozen}
    lines = ['<!doctype html><html lang="en"><meta charset="utf-8"><title>ReliVE V4.2.5 target comparison</title>',
             '<style>body{max-width:75rem;margin:2rem auto;padding:0 1rem;font:16px system-ui;color:#182235}'
             'details{padding:.65rem;border-bottom:1px solid #cad1db}summary{cursor:pointer;font-weight:650}'
             'table{width:100%;border-collapse:collapse}td,th{padding:.55rem;text-align:left;vertical-align:top;'
             'border-bottom:1px solid #cad1db}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style>',
             '<h1>Prospective TAL and Dense Captioning hypotheses</h1>',
             '<p>Synthetic engineering fixture. No scientific result.</p>' if synthetic else
             '<p>Each candidate remains UNVERIFIED. Visual truth is outside this review.</p>',
             '<details><summary>Paired transitions and examples</summary><pre>'
             + escape(canonical_json(comparisons)) + '</pre></details>']
    for row in targets:
        label = row.get("label") or row["target_extraction_status"]
        lines.append(f'<details id="q{row["source_record_index"]}-{escape(row["event_id"] or "open")}">'
                     f'<summary>{row["source_record_index"]} · {escape(row["qa_type"])} · {escape(label)}</summary>'
                     f'<p>{escape(by_sample[row["sample_key"]]["question"])}</p>'
                     '<table><thead><tr><th>Arm</th><th>Planning result</th><th>Candidate cues</th></tr></thead><tbody>')
        for arm, data in row["arms"].items():
            view = data["final"]
            cues = "<br>".join(escape(c["text"]) for c in view["claims"])
            explicit = (view["explicit_abstention"] or {}).get("detail")
            state = "Qualified primary cue" if view["qualified_claim_ids"] else view["failure_class"] or "Unresolved"
            why = " · ".join(x for x in (state, view["effective_attempt"], explicit) if x)
            lines.append(f'<tr><th>{arm}</th><td>{escape(why)}</td><td>{cues}</td></tr>')
        lines.append('</tbody></table></details>')
    (out / "v4_2_5_case_comparison.html").write_text("\n".join(lines + ["</html>", ""]), encoding="utf-8")


def _report_md(out, summary):
    def ratio(info):
        den = info["denominator"]
        num = info["numerator"]
        return f"{num}/{den} ({info['rate']:.1%})" if den else "Pending"

    lines = ["# ReliVE Stage 2 V4.2.5 evaluation", "",
             "Synthetic engineering fixture. No scientific result." if summary["synthetic_test"] else
             "Recorded runs on the frozen public cohort. All candidates remain UNVERIFIED.",
             "", f"- Cohort seal `{summary['cohort_manifest_sha256']}`",
             f"- Experiment seal `{summary['experiment_manifest_sha256']}`",
             f"- Knowledge mode `{summary['knowledge_mode']}`",
             f"- Independent claim review `{summary['semantic_review']['status']}`", "",
             "| Arm | Target coverage | Structural pass | Model abstention | Mean claims / target | New model calls |",
             "|---|---:|---:|---:|---:|---:|"]
    for arm, item in summary["arms"].items():
        overall = item["overall"]
        value = overall["claims_per_target"]["rate"]
        lines.append(f"| {arm} | {ratio(overall['target_coverage_all_extracted'])} "
                     f"| {ratio(overall['claim_structural_pass_rate'])} | {ratio(overall['model_abstention_rate'])} "
                     f"| {value if value is None else round(value, 3)} "
                     f"| {overall['inference_cost']['new_model_calls_all_tasks']} |")
    lines += ["", "## Paired recovery and regression", ""]
    lines.extend(f"- {pair} · {item['attribution']} · {item['counts'].get('RECOVERED', 0)} recovered, "
                 f"{item['counts'].get('REGRESSED', 0)} regressed, "
                 f"{item['abstentions_with_recovered_cue']} prior abstentions with a later cue."
                 for pair, item in summary["paired"].items())
    lines += ["", "## Stage 3 decision", "",
              "Adoption remains on hold pending independent review of observability, discriminability, and knowledge use. "
              "This run did not measure evidence acquisition performance.", ""]
    (out / "v4_2_5_final_report.md").write_text("\n".join(lines), encoding="utf-8")


def evaluate(*, experiment_dir, arm_dirs, replay_dirs, output_dir, target_adjudication=None, claim_review=None):
    experiment, cohort, frozen, contexts, arms, replay_hashes = _load(experiment_dir, arm_dirs, replay_dirs)
    expected = adjudicated(target_adjudication, frozen)
    protected = [experiment_dir, experiment["cohort_dir"], *arm_dirs.values(), *replay_dirs.values(),
                 *[Path(s["path"]).parent for s in cohort["source_files"].values()]]
    protected += [p for p in (target_adjudication, claim_review) if p]
    out = fresh_output(output_dir, *protected)
    targets = list(_target_rows(frozen, arms))
    paired = _paired(arms, targets)
    chosen = {r["sample_key"]: r["selection_stratum"] for r in rows(Path(experiment_dir) / REVIEW_FILE)}
    review, key = _blind_review(targets, frozen, chosen, experiment["manifest_sha256"])
    semantic = _semantic_review(claim_review, review, key)
    preflight = read_json(Path(experiment_dir) / "preflight_summary.json")
    quality = {arm: {"overall": metrics_for(run, frozen, expected),
                     "by_qa_type": {task: metrics_for(run, frozen, expected, task) for task in (*TASKS, "dense_captioning")},
                     "run_manifest_sha256": run["manifest"]["manifest_sha256"],
                     "code_commit": run["manifest"]["code_commit"], "config_sha256": run["config_sha256"],
                     "backend_fingerprint": run["backend_fingerprint"], "knowledge_mode": run["knowledge_mode"],
                     "engineering_gate": run["summary"].get("engineering_gate",
                                                            run["summary"].get("normalized_engineering_gate"))}
               for arm, run in arms.items()}
    failure_cases = {}
    for arm in arms:
        distribution, examples = Counter(), defaultdict(list)
        for row in targets:
            if not row["arms"]:
                continue
            view = row["arms"][arm]["final"]
            failure = view["failure_class"]
            if failure:
                distribution[failure] += 1
                if len(examples[failure]) < 3:
                    examples[failure].append({"source_record_index": row["source_record_index"],
                                              "event_id": row["event_id"], "label": row["label"],
                                              "prior_gate_reason": view["gate_reason"],
                                              "explicit_abstention": view["explicit_abstention"],
                                              "review_blockers": view["review_blockers"]})
        failure_cases[arm] = {f: {"share_of_uncovered": rate(n, sum(distribution.values())), "examples": examples[f]}
                              for f, n in distribution.items()}
    summary = {"format": AUDIT, "status": "COMPLETE", "cohort": cohort["cohort"], "sample_count": len(frozen),
               "cohort_manifest_sha256": cohort["manifest_sha256"], "experiment_manifest_sha256": experiment["manifest_sha256"],
               "knowledge_mode": experiment["knowledge_mode"], "knowledge_provenance": {
                   k: preflight[k] for k in ("stage1_source_sha256", "stage1_rag_index_manifest_sha256",
                                             "direct_index_manifest_sha256", "direct_library_sha256",
                                             "questions_with_upstream_rag_citations", "requirements_with_upstream_citations",
                                             "questions_with_direct_cards", "targets_with_direct_cards")},
               "question_only_target_review_count": len(expected), "semantic_review": semantic,
               "synthetic_test": next(iter(arms.values()))["manifest"]["synthetic_test"],
               "arms": quality, "paired": paired, "failure_audit": failure_cases,
               "extraction_or_open_examples": [row for row in targets if not row["event_id"]],
               "replay_manifest_sha256": replay_hashes, "downstream_publication_allowed": False,
               "new_model_calls": 0, "cache_writes": 0, "gt_used": False, "image_reads": 0,
               "certificate_writes": 0, "new_verified_count": 0}
    if any(verify(run["root"]) != run["manifest"] for run in arms.values()) or verify(experiment_dir) != experiment:
        raise ValueError("V425_COMPARISON_INPUT_CHANGED")
    out.mkdir(parents=True)
    write(out / "v4_2_5_metrics.json", summary)
    write(out / "v4_2_5_target_results.jsonl", targets, jsonl=True)
    write_csv(out / "v4_2_5_claim_quality_review.csv", review, REVIEW_FIELDS)
    write(out / "review_unblind_key.jsonl", key, jsonl=True)
    _case_html(out, targets, frozen, paired, summary["synthetic_test"])
    _report_md(out, summary)
    seal(out, format=AUDIT, experiment_manifest_sha256=experiment["manifest_sha256"], synthetic_test=summary["synthetic_test"])
    verify(out)
    return summary
