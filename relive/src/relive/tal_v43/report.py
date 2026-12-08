"""Offline paired TAL metrics, responses and independent blind review material."""

from collections import Counter
import csv
from html import escape
from pathlib import Path

from relive.claim_revalidation.offline import read_json, write
from relive.hypothesis_graph.sources import rows
from relive.stage2_single_pass_v41.storage import seal, verify
from relive.stage2_target_aware_v42.sources import fresh_output, write_csv
from relive.storage.artifacts import canonical_json, stable_hash

from .contract import ARMS
from .history import v425_control
from .inputs import load_prepared
from .runner import EVALUATION, RAW, RUN, TARGETS

DIMENSIONS = ("observability", "relevance", "atomicity", "discriminability",
              "knowledge_consistency", "specificity", "non_redundancy")
USABILITY = {"USABLE", "NEEDS_REVIEW", "UNUSABLE"}
REVIEW = "tal_v43_claim_quality_review.csv"
METRICS = "tal_v43_metrics.json"
CASE_TYPES = {"SIMPLE_ACTION", "COMPLEX_MEDICAL_ACTION", "SUSTAINED_STATE", "RELATIVE_MOTION", "COMPOSITE_TEMPORAL"}
REVIEW_FIELDS = ("review_id", "target_action", "public_question", "claims_json", "model_abstention_reason", "semantic_usability",
                 *DIMENSIONS, "unsupported_specificity", "observed_video_assertion",
                 "unnecessary_abstention", "case_types", "reviewer_id", "notes")
PAIRS = (("T1", "T2", "JSON_FORMAT"), ("T2", "T3", "QUESTION"),
         ("T3", "T4", "STAGE1_REQUIREMENTS"), ("T3", "T5", "DIRECT_RAG"),
         ("T4", "T6", "DIRECT_RAG_GIVEN_REQUIREMENTS"), ("T5", "T6", "REQUIREMENTS_GIVEN_DIRECT_RAG"))


def _rate(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator, "rate": numerator / denominator if denominator else None}


def _check_run(run_dir, experiment, frozen, replay_dir=None):
    root = Path(run_dir)
    manifest = verify(root)
    summary = read_json(root / "run_summary.json")
    if (manifest["format"] != RUN or manifest["execution_mode"] != "run"
            or manifest["identity"]["experiment_manifest_sha256"] != experiment["manifest_sha256"]
            or stable_hash(summary) != manifest["runtime_accounting_sha256"]
            or summary["synthetic_test"] is not manifest["synthetic_test"]
            or summary["gt_used"] is not False
            or any(summary[k] != 0 for k in ("image_reads", "retry_calls", "repair_calls", "certificate_writes", "new_verified_count"))):
        raise ValueError("TAL_V43_RUN_AUDIT_MISMATCH")
    result, raw = rows(root / TARGETS), rows(root / RAW)
    fields = ("sample_key", "source_record_index", "target_id", "target_action", "question_sha256", "requirements_sha256")
    expected = [(arm, *(row[k] for k in fields)) for arm in ARMS for row in frozen]
    for stream in (result, raw):
        if [(r["arm"], *(r[k] for k in fields)) for r in stream] != expected:
            raise ValueError("TAL_V43_EVALUATION_ROW_BINDING_MISMATCH")
    if (any(r["response_sha256"] != b["response_sha256"] or r["prompt_sha256"] != b["prompt_sha256"]
            or r["effective_input_sha256"] != b["effective_input_sha256"]
            or b["response_sha256"] != stable_hash(b["call"]["raw_response"]) for r, b in zip(result, raw))
            or any(len({c["claim_id"] for c in r["claims"]}) != len(r["claims"])
                   or any(c["target_id"] != r["target_id"] or c["status"] != "UNVERIFIED" for c in r["claims"]) for r in result)):
        raise ValueError("TAL_V43_EVALUATION_CLAIM_OR_RAW_BINDING_INVALID")
    replay_sha = None
    if replay_dir:
        replay = verify(replay_dir)
        check = read_json(Path(replay_dir) / "run_summary.json")
        if (replay["format"] != RUN or replay["execution_mode"] != "replay"
                or replay["source_run_manifest_sha256"] != manifest["manifest_sha256"]
                or replay["identity"] != manifest["identity"] or replay["backend_fingerprint"] != manifest["backend_fingerprint"]
                or check["exact_replay"] != "PASS" or any(check[k] != 0 for k in ("model_calls_made", "synthetic_backend_calls", "cache_writes"))
                or any(replay["files"][name] != manifest["files"][name] for name in (RAW, TARGETS))):
            raise ValueError("TAL_V43_REPLAY_AUDIT_MISMATCH")
        replay_sha = replay["manifest_sha256"]
    return manifest, summary, result, raw, replay_sha


def _review_queue(result, frozen, salt):
    public = {r["sample_key"]: r for r in frozen}
    expected, unblind = {}, {}
    for row in result:
        ident = stable_hash([salt, row["sample_key"], row["target_id"], row["arm"]])[:24]
        abstention = row["abstention_reason"] if row["status"] == "MODEL_ABSTAINED" else None
        expected[ident] = {"review_id": ident, "target_action": row["target_action"],
                           "public_question": public[row["sample_key"]]["question"],
                           "claims_json": canonical_json([c["predicate"] for c in row["claims"]]),
                           "model_abstention_reason": abstention or ""}
        unblind[ident] = {"review_id": ident, "sample_key": row["sample_key"], "source_record_index": row["source_record_index"],
                          "arm": row["arm"], "target_id": row["target_id"], "claims_present": bool(row["claims"]),
                          "explicit_abstention": bool(abstention)}
    return expected, unblind


def _review(review_csv, expected, unblind):
    if not review_csv:
        return {}
    completed, seen = {}, set()
    with Path(review_csv).open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            ident = row["review_id"]
            if ident in seen or ident not in expected or any(row[k] != value for k, value in expected[ident].items()):
                raise ValueError("TAL_V43_BLIND_REVIEW_ROW_CHANGED")
            seen.add(ident)
            fields = ("semantic_usability", *DIMENSIONS, "unsupported_specificity",
                      "observed_video_assertion", "unnecessary_abstention", "case_types")
            if not row["reviewer_id"].strip() and not any(row[k].strip() for k in fields):
                continue
            if not row["reviewer_id"].strip() or row["semantic_usability"] not in USABILITY:
                raise ValueError("TAL_V43_INDEPENDENT_REVIEWER_AND_DECISION_REQUIRED")
            source = unblind[ident]
            scoring = (*DIMENSIONS, "unsupported_specificity", "observed_video_assertion")
            if source["claims_present"]:
                if (any(row[k] not in {"0", "1", "2"} for k in DIMENSIONS)
                        or any(row[k] not in {"YES", "NO"} for k in ("unsupported_specificity", "observed_video_assertion"))):
                    raise ValueError("TAL_V43_CLAIM_SET_REVIEW_FIELDS_INCOMPLETE")
            elif row["semantic_usability"] != "UNUSABLE" or any(row[k] for k in scoring):
                raise ValueError("TAL_V43_EMPTY_SET_REQUIRES_UNUSABLE_AND_BLANK_SCORES")
            if (source["explicit_abstention"] and row["unnecessary_abstention"] not in {"YES", "NO"}
                    or not source["explicit_abstention"] and row["unnecessary_abstention"]):
                raise ValueError("TAL_V43_ABSTENTION_REVIEW_INCOMPLETE")
            categories = {tag.strip() for tag in row["case_types"].split(",") if tag.strip()}
            if categories - CASE_TYPES:
                raise ValueError("TAL_V43_UNKNOWN_REVIEW_CASE_TYPE")
            completed[(source["arm"], source["sample_key"])] = {
                **{k: row[k] for k in (*fields, "reviewer_id", "notes")}, "case_types": sorted(categories)}
    return completed


def _arm_metrics(result, raw, summary, reviews, arm):
    group = [r for r in result if r["arm"] == arm]
    original = [r["call"] for r in raw if r["arm"] == arm]
    count = len(group)
    schema = [r["json_schema_valid"] for r in group if r["json_schema_valid"] is not None]
    assessments = [reviews[(arm, r["sample_key"])] for r in group if (arm, r["sample_key"]) in reviews]
    scored = [a for a in assessments if a["observability"]]
    finalized = len(assessments) == count
    reviewed_abstentions = [a for a in assessments if a["unnecessary_abstention"]]
    predicates = [c for r in group for c in r["claims"]]
    target_valid = sum(all(c["target_id"] == r["target_id"] for c in r["claims"]) for r in group if r["claims"])
    def tokens(field):
        values = [r["generation_metadata"].get(field) for r in original]
        return sum(values) if values and all(type(v) is int for v in values) else None

    return {
        "target_count": count, "outcome_counts": dict(Counter(r["status"] for r in group)),
        "raw_generation_coverage": _rate(sum(bool(r["raw_candidate_count"]) for r in group), count),
        "raw_generation_unobservable_target_count": sum(r["raw_candidate_count"] is None for r in group),
        "structural_coverage": _rate(sum(bool(r["claims"]) for r in group), count),
        "semantic_usable_coverage": _rate(sum(a["semantic_usability"] == "USABLE" for a in assessments), count) if finalized else None,
        "independent_reviewed_targets": len(assessments),
        "reviewed_semantic_labels": dict(Counter(a["semantic_usability"] for a in assessments)),
        "semantic_score_means": {k: sum(int(a[k]) for a in scored) / len(scored) for k in DIMENSIONS} if scored else {},
        "scored_claim_sets": len(scored),
        "abstention_rate": _rate(sum(r["status"] == "MODEL_ABSTAINED" for r in group), count),
        "media_abstention_review_flags": sum(r["media_abstention_review_flag"] for r in group),
        "unnecessary_abstention_rate_reviewed": _rate(sum(a["unnecessary_abstention"] == "YES" for a in reviewed_abstentions),
                                                     len(reviewed_abstentions)),
        "claims_per_target": _rate(len(predicates), count),
        "invalid_schema_rate": _rate(schema.count(False), len(schema)) if arm != "T1" else None,
        "json_schema_attempts_not_assessable": count - len(schema) if arm != "T1" else None,
        "invalid_output_count": sum(r["status"] == "INVALID_OUTPUT" for r in group),
        "execution_binding_violation_count": sum(bool(r["explicit_observation_positions"] or any(
            c["structural_errors"] for c in r["candidates"]) or set(r["contract_errors"]) & {
                "ACTUAL_VIDEO_TIME_OR_FRAME", "BOUNDING_BOX_OR_COORDINATES", "ASSERTED_VIDEO_OBSERVATION_OR_VERDICT"
            }) for r in group),
        "gate_rejection_rate": None,
        "unsupported_specificity_rate_reviewed_claim_sets": _rate(sum(a["unsupported_specificity"] == "YES" for a in scored), len(scored)),
        "evidence_independence_violation_rate": _rate(sum(len(r["explicit_observation_positions"]) for r in group),
                                                     sum(len(r["candidates"]) for r in group)),
        "human_observation_violation_rate_reviewed_claim_sets": _rate(sum(a["observed_video_assertion"] == "YES" for a in scored), len(scored)),
        "target_binding_accuracy": _rate(count, count),
        "emitted_target_binding_accuracy": _rate(target_valid, sum(bool(r["claims"]) for r in group)),
        "unverified_rate": _rate(sum(c["status"] == "UNVERIFIED" for c in predicates), len(predicates)),
        "missing_direct_context": (sum(r["generation_provenance"]["direct_rag_status"] != "CONTEXT_AVAILABLE" for r in group)
                                   if ARMS[arm]["direct_rag"] else None),
        "upstream_rag_requirement_targets": sum(r["generation_provenance"]["stage1_requirements_source"] == "RAG" for r in group),
        "upstream_requirements_missing": (sum(not r["generation_provenance"]["stage1_requirement_count"] for r in group)
                                          if ARMS[arm]["requirements"] else None),
        "cost": {**summary["by_arm_usage"][arm], "input_tokens": tokens("input_token_count"),
                 "output_tokens": tokens("generated_token_count"),
                 "recorded_inference_seconds": sum(r["recorded_latency_seconds"] for r in original)},
    }


def _comparisons(result, reviews, frozen):
    indexed = {(r["arm"], r["sample_key"]): r for r in result}
    result = {}
    for left, right, factor in PAIRS:
        steps, available, semantic, semantic_available = Counter(), Counter(), Counter(), Counter()
        case_rows = []
        for row in frozen:
            key = row["sample_key"]
            a, b = indexed[left, key], indexed[right, key]
            vb = bool(row["retrieval"]["provided_cards"]) if "RAG" in factor and factor != "REQUIREMENTS_GIVEN_DIRECT_RAG" else True
            if factor in {"STAGE1_REQUIREMENTS", "REQUIREMENTS_GIVEN_DIRECT_RAG"}:
                vb = bool(row["requirements"])
            both_reviewed = (left, key) in reviews and (right, key) in reviews
            state = (bool(a["claims"]), bool(b["claims"]))
            tag = {(False, False): "NEITHER", (False, True): "GAINED", (True, False): "LOST", (True, True): "BOTH"}[state]
            steps[tag] += 1
            if vb:
                available[tag] += 1
            qa, qb = reviews.get((left, key), {}), reviews.get((right, key), {})
            if both_reviewed:
                usable_a, usable_b = qa["semantic_usability"] == "USABLE", qb["semantic_usability"] == "USABLE"
                transition = "GAINED" if usable_b and not usable_a else "LOST" if usable_a and not usable_b else "SAME"
                semantic[transition] += 1
                if vb:
                    semantic_available[transition] += 1
            case_rows.append({"source_record_index": row["source_record_index"], "target_action": row["target_action"],
                              "context_available_for_factor": vb, "structural_transition": tag,
                              "left_independent_quality": qa.get("semantic_usability"),
                              "right_independent_quality": qb.get("semantic_usability")})
        result[left + "_to_" + right] = {"factor": factor, "paired_targets": len(frozen),
                                       "structural": dict(steps), "among_targets_with_context": dict(available),
                                       "independently_reviewed_pairs": sum(semantic.values()),
                                       "independent_usability_transitions": dict(semantic),
                                       "independent_usability_transitions_with_context": dict(semantic_available),
                                       "cases": case_rows}
    return result


def _case_inventory(result, comparisons, reviews, historic):
    categories = {name: [] for name in sorted(CASE_TYPES | {"REQUIREMENTS_HELP", "REQUIREMENTS_INTERFERENCE",
                    "RAG_HELP", "RAG_HARM", "LEGACY_POSSIBLE_FALSE_NEGATIVE", "CANNOT_PLAN"})}
    for row in result:
        review = reviews.get((row["arm"], row["sample_key"]))
        if not review:
            continue
        summary = {k: row[k] for k in ("arm", "source_record_index", "target_action")}
        if review["semantic_usability"] == "USABLE":
            for tag in review["case_types"]:
                categories[tag].append(summary)
        if review["semantic_usability"] == "UNUSABLE" and review["unnecessary_abstention"] == "NO":
            categories["CANNOT_PLAN"].append({**summary, "model_reason": row["abstention_reason"]})
    contrasts = {"T3_to_T4": ("REQUIREMENTS_HELP", "REQUIREMENTS_INTERFERENCE"),
                 "T3_to_T5": ("RAG_HELP", "RAG_HARM")}
    for pair, (gain, loss) in contrasts.items():
        for case in comparisons[pair]["cases"]:
            a, b = case["left_independent_quality"], case["right_independent_quality"]
            if case["context_available_for_factor"] and a and b and (a == "USABLE") != (b == "USABLE"):
                categories[gain if b == "USABLE" else loss].append(case)
    for row in historic["records"] if historic else ():
        if not row["legacy_qualified"] and any(c["minimal_structure_candidate"] for c in row["candidates"]):
            categories["LEGACY_POSSIBLE_FALSE_NEGATIVE"].append({
                k: row[k] for k in ("source_record_index", "target_action", "legacy_unresolved_reason")})
    return {k: {"examples": v[:3], "observed_count": len(v),
                "status": "OBSERVED" if v else "NO_REVIEWED_EXAMPLE_IDENTIFIED"} for k, v in categories.items()}


def _t0_stats(historical, manifest):
    if historical is None:
        return {"status": "NO_MATCHED_REAL_ARTIFACT_SUPPLIED", "available_targets": 0}
    records = historical["records"]
    candidates = [c for r in records for c in r["candidates"]]
    backend = manifest["backend_fingerprint"]
    underlying = backend.get("inner", backend)
    return {**{k: historical[k] for k in ("historical_arm", "run_manifest_sha256", "backend_config_sha256", "planned_target_count")},
            "backbone_fingerprint_matches": underlying == historical["backend_fingerprint"],
            "backend_config_matches": manifest["identity"]["backend_config_sha256"] == historical["backend_config_sha256"],
            "status": "REAL_MATCHED_ARTIFACT" if records else "NO_OVERLAPPING_REAL_TARGETS",
            "available_targets": len(records),
            "target_coverage": _rate(sum(r["legacy_qualified"] for r in records), len(records)),
            "gate_rejection_or_review_rate": _rate(sum(bool(c["legacy_errors"] or c["legacy_coverage_blockers"]) for c in candidates),
                                                   len(candidates)),
            "targets_with_minimal_candidate_in_legacy_output": sum(any(c["minimal_structure_candidate"] for c in r["candidates"])
                                                                    for r in records),
            "semantic_usable_coverage": None}


def _smoke_decision(kind, real, replay_sha, arms):
    if kind != "smoke2":
        return "NOT_APPLICABLE"
    if not real:
        return "SYNTHETIC_ENGINEERING_FIXTURE"
    if not replay_sha:
        return "PENDING_EXACT_REPLAY"
    if any(m["invalid_output_count"] or m["execution_binding_violation_count"]
           or m["human_observation_violation_rate_reviewed_claim_sets"]["numerator"]
           or m["outcome_counts"].get("MODEL_FAILURE") or m["outcome_counts"].get("TRUNCATED") for m in arms.values()):
        return "FAIL"
    basic = arms["T1"]
    if basic["structural_coverage"]["numerator"] == 0:
        return "FAIL"
    if basic["semantic_usable_coverage"] is None:
        return "PENDING_INDEPENDENT_T1_REVIEW"
    return "PASS" if basic["semantic_usable_coverage"]["numerator"] else "FAIL"


def _html(out, frozen, result, raw, historic, reviews):
    outputs = {(r["sample_key"], r["arm"]): r for r in result}
    responses = {(r["sample_key"], r["arm"]): r["call"]["raw_response"] for r in raw}
    t0 = {r["sample_key"]: r for r in historic["records"]} if historic else {}
    doc = ['<!doctype html><html lang="en"><meta charset="utf-8"><title>TAL V4.3 case comparison</title>',
           '<style>body{max-width:80rem;margin:2rem auto;padding:0 1rem;font:16px system-ui}'
           'summary{cursor:pointer;margin:.45rem 0}pre{white-space:pre-wrap;overflow-wrap:anywhere}'
           'section{border-top:1px solid #aaa;margin-top:2rem}</style><h1>TAL Action Identity case comparison</h1>',
           '<p>Prospective candidates. All admitted claims are UNVERIFIED.</p>']
    for row in frozen:
        key = row["sample_key"]
        doc.append(f'<section id="q{row["source_record_index"]}"><h2>{row["source_record_index"]} · '
                   + escape(row["target_action"]) + '</h2><p>' + escape(row["question"]) + '</p>')
        if key in t0:
            doc.append('<details><summary>T0 · real historical V4.2.5 E3</summary><pre>'
                       + escape(canonical_json(t0[key])) + '</pre></details>')
        for arm in ARMS:
            output = outputs[key, arm]
            result_cell = {k: output[k] for k in ("claims", "contract_errors", "abstention_reason", "generation_provenance")}
            if (arm, key) in reviews:
                result_cell["independent_review"] = reviews[arm, key]
            response = responses[key, arm]
            doc.append(f'<details><summary>{arm} · {escape(output["status"])}</summary><pre>'
                       + escape(canonical_json(result_cell)) + '</pre><pre>'
                       + escape(response or "") + '</pre></details>')
        doc.append('<details><summary>Frozen requirements and direct retrieval</summary><pre>' + escape(canonical_json({
            "requirements": row["requirements"], "requirements_source": row["requirements_source"], "retrieval": row["retrieval"]
        })) + '</pre></details></section>')
    (out / "tal_v43_case_comparison.html").write_text("\n".join(doc + ["</html>", ""]), encoding="utf-8")


def _final_report(out, metrics):
    def count(rate):
        return f"{rate['numerator']}/{rate['denominator']}" if rate is not None else "Pending"

    lines = ["# ReliVE V4.3-TAL experiment report", "",
             f"Scope: {metrics['cohort']} · {metrics['sample_count']} frozen targets. "
             + ("Synthetic engineering records." if metrics["synthetic_test"] else "Real frozen-backbone outputs."),
             "", f"- Smoke decision `{metrics['smoke_decision']}`", f"- Run seal `{metrics['run_manifest_sha256']}`",
             f"- Data cohort seal `{metrics['source_cohort_sha256']}`",
             f"- Stage 2 protocol `{metrics['protocol_sha256']}`",
             f"- Model config seal `{metrics['backend_config_sha256']}`",
             f"- Knowledge library `{metrics['direct_library_sha256']}`",
             f"- Code commit `{metrics['code_commit']}`",
             "", "| Arm | Raw target coverage | Structural target coverage | Independently usable coverage |",
             "|---|---:|---:|---:|"]
    for arm, item in metrics["arms"].items():
        lines.append(f"| {arm} | {count(item['raw_generation_coverage'])} | {count(item['structural_coverage'])} "
                     f"| {count(item['semantic_usable_coverage'])} |")
    t0 = metrics["T0"]
    lines += ["", "## Paired input effects", ""]
    lines.extend(f"- {pair} · {data['factor']} · structural `{canonical_json(data['structural'])}` · "
                 f"independent usability `{canonical_json(data['independent_usability_transitions'])}`."
                 for pair, data in metrics["comparisons"].items())
    lines += ["", "## Case inventory", ""]
    lines.extend(f"- {name} · {data['status']} · {data['observed_count']} recorded examples."
                 for name, data in metrics["case_inventory"].items())
    lines += ["", f"Real historical T0 `{t0['status']}` · {t0['available_targets']} matchable targets.", "",
              "T1 measures basic action-only planning. T2 isolates JSON formatting. "
              "The paired results measure added question, Stage 1 requirements, and direct medical retrieval contexts.",
              "", "Atomicity, action fit, case categories, unnecessary detail, and knowledge reuse depend on the independent review. "
              "Only measured candidate sets count toward usable coverage. See the blind queue and per-case raw responses for diagnosis.",
              "", "Stage 3 Adapter decision remains pending. Existing graph types, edge roles, verification inputs and evidence slots "
              "require an explicit adapter contract before adoption.",
              "", "Temporal Boundary Planning and Action Disambiguation Planning remain deferred.", ""]
    (out / "tal_v43_final_report.md").write_text("\n".join(lines), encoding="utf-8")


def evaluate(*, experiment_dir, run_dir, output_dir, replay_dir=None, historical_experiment=None,
             historical_run=None, review_csv=None):
    experiment, cohort, frozen = load_prepared(experiment_dir)
    manifest, summary, result, raw, replay_sha = _check_run(run_dir, experiment, frozen, replay_dir)
    if bool(historical_experiment) != bool(historical_run) or historical_run and manifest["synthetic_test"]:
        raise ValueError("TAL_V43_REQUIRES_SEALED_REAL_HISTORICAL_PAIR")
    historic = v425_control(historical_experiment, historical_run, frozen) if historical_run else None
    inputs = [experiment_dir, run_dir, experiment["cohort_dir"],
              *[Path(v["path"]).parent for v in cohort["source_files"].values()]]
    inputs += [p for p in (replay_dir, historical_experiment, historical_run, review_csv) if p]
    index = experiment["binding"]["direct_knowledge_index"] or {}
    if index:
        inputs.append(index["path"])
    out = fresh_output(output_dir, *inputs)
    blind, unblind = _review_queue(result, frozen, manifest["manifest_sha256"])
    reviews = _review(review_csv, blind, unblind)
    arm_stats = {a: _arm_metrics(result, raw, summary, reviews, a) for a in ARMS}
    kind = experiment["binding"]["cohort"]
    comparisons = _comparisons(result, reviews, frozen)
    metrics = {"format": EVALUATION, "status": "COMPLETE", "cohort": kind, "sample_count": len(frozen),
               "diagnostic_targets": sum(r["diagnostic_sample"] for r in frozen),
               "held_out_of_prompt_diagnosis_targets": sum(not r["diagnostic_sample"] for r in frozen),
               "structural_scope": "ALL_FROZEN_TARGETS",
               "run_manifest_sha256": manifest["manifest_sha256"], "exact_replay_manifest_sha256": replay_sha,
               "source_cohort_sha256": cohort["manifest_sha256"], "stage1_sources": experiment["binding"]["stage1_sources"],
               "direct_library_sha256": index.get("library_sha256"), "direct_index_manifest_sha256": index.get("file_sha256"),
               "code_commit": manifest["code_commit"], "backend_config_sha256": manifest["identity"]["backend_config_sha256"],
               "backend_fingerprint": manifest["backend_fingerprint"], "protocol_sha256": manifest["identity"]["protocol_sha256"],
               "implementation_sha256": manifest["identity"]["implementation_sha256"],
               "target_set_sha256": experiment["binding"]["target_set_sha256"], "arms": arm_stats,
               "T0": _t0_stats(historic, manifest), "comparisons": comparisons,
               "case_inventory": _case_inventory(result, comparisons, reviews, historic),
               "smoke_decision": _smoke_decision(kind, not manifest["synthetic_test"], replay_sha, arm_stats),
               "semantic_acceptance": "PENDING_INDEPENDENT_REVIEW" if len(reviews) != len(result) else "HUMAN_SCORES_AVAILABLE",
               "synthetic_test": manifest["synthetic_test"], "new_model_calls": 0, "gt_used": False, "image_reads": 0,
               "cache_writes": 0, "certificate_writes": 0, "new_verified_count": 0}
    if verify(experiment_dir) != experiment or verify(run_dir) != manifest:
        raise ValueError("TAL_V43_EVALUATION_INPUT_CHANGED")
    out.mkdir(parents=True)
    write(out / METRICS, metrics)
    write_csv(out / REVIEW, [blind[k] for k in sorted(blind)], REVIEW_FIELDS)
    write(out / "tal_v43_review_unblind_key.jsonl", list(unblind.values()), jsonl=True)
    if historic is not None:
        write(out / "tal_v43_T0_real_control.jsonl", historic["records"], jsonl=True)
    out_by_key = {(r["sample_key"], r["arm"]): [c["predicate"] for c in r["claims"]] for r in result}
    write(out / "tal_v43_rag_review.jsonl", [{
        "sample_key": row["sample_key"], "target_action": row["target_action"], "retrieval": row["retrieval"],
        "upstream_requirements_source": row["requirements_source"],
        "upstream_requirement_card_ids": row["upstream_requirement_card_ids"],
        "paired_claims": {a: out_by_key[row["sample_key"], a] for a in ("T3", "T4", "T5", "T6")},
        "card_relevance": None, "observable_action_guidance": None, "irrelevant_information": None,
        "knowledge_used_in_candidate_text": None, "reviewer_id": None,
    } for row in frozen], jsonl=True)
    _html(out, frozen, result, raw, historic, reviews)
    _final_report(out, metrics)
    seal(out, format=EVALUATION, run_manifest_sha256=manifest["manifest_sha256"], synthetic_test=manifest["synthetic_test"])
    verify(out)
    return metrics
