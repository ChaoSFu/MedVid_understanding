"""Blind event and claim review and question-clustered comparisons."""

from collections import Counter, defaultdict
import csv
from html import escape
import hashlib
import json
from pathlib import Path

from relive.claim_revalidation.offline import read_json, write
from relive.hypothesis_graph.sources import rows
from relive.stage2_single_pass_v41.storage import seal, verify
from relive.stage2_target_aware_v42.sources import fresh_output, write_csv
from relive.storage.artifacts import stable_hash
from relive.tal_v43_mc.review import CLAIM_FLAGS, REVIEWER_FIELDS, SET_SCORES, TARGET_SCORES, _cost, _validate_target_review
from relive.tal_v44.review import _mean, _paired_delta, _rate

from .inputs import ARMS, TASKS, VERSION
from .runner import EVENTS, METRICS, RAW, event_input, load_experiment, parsed, request

DIAGNOSTICS = ("action_semantic_misunderstanding", "neighboring_event_confusion", "cross_event_claim_contamination")
CLAIM_FORM = "dense_claim_blind_review.csv"
EVENT_FORM = "dense_event_blind_review.csv"


def reviewed(path, form, fields, is_event):
    if path is None:
        return {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        data = list(csv.DictReader(stream))
    seen, ratings = set(), {}
    for row in data:
        rid = row["review_id"]
        if rid in seen or rid not in form or any(row.get(k) != v for k, v in form[rid].items()):
            raise ValueError("DENSE_REVIEW_BINDING_MISMATCH")
        seen.add(rid)
        if not any(row[k] for k in (*fields, *REVIEWER_FIELDS)):
            continue
        if not row["reviewer_id"].strip() or row["reviewer_type"] not in {"AI", "HUMAN"}:
            raise ValueError("DENSE_REVIEWER_ID_AND_TYPE_REQUIRED")
        if is_event:
            count = len(json.loads(row["claims_json"]))
            check = row if count else {**row, "discriminability": row["discriminability"] or "0",
                                      "visual_semantic_coverage": row["visual_semantic_coverage"] or "0"}
            _validate_target_review(check, count)
            if any(row[k] not in {"", "YES", "NO", "UNCERTAIN"} for k in DIAGNOSTICS):
                raise ValueError("DENSE_REVIEW_DIAGNOSTIC_VALUE_INVALID")
        elif any(row[k] not in {"YES", "NO"} for k in CLAIM_FLAGS):
            raise ValueError("DENSE_CLAIM_FLAGS_REQUIRED")
        ratings[rid] = {k: row[k] for k in (*fields, *REVIEWER_FIELDS)}
    return ratings


def queue(events, public, salt):
    claims, groups, keys = {}, {}, {}
    for event in events:
        question = public[event["sample_key"]]
        bind = {k: event[k] for k in ("sample_key", "source_record_index", "target_id", "arm")}
        event_id = stable_hash([salt, "event", bind])[:24]
        group_id = stable_hash([salt, "question", bind["sample_key"], bind["arm"]])[:24]
        common = {"question_review_id": group_id, "question": question["question"], "target_event": event["target_action"]}
        groups[event_id] = {"review_id": event_id, **common,
                            "claims_json": json.dumps([c["predicate"] for c in event["claims"]], ensure_ascii=False),
                            "model_abstention_reason": event["abstention_reason"] or "",
                            "empty_output": str(not event["claims"]).lower()}
        keys[event_id] = {"review_id": event_id, "level": "event", **bind}
        admitted = {c["claim_id"] for c in event["claims"]}
        for index, c in enumerate(event["candidates"], 1):
            rid = stable_hash([salt, "claim", bind, index])[:24]
            claims[rid] = {"review_id": rid, "event_review_id": event_id, **common,
                           "candidate_position": str(index), "predicate": c["predicate"]}
            keys[rid] = {"review_id": rid, "level": "claim", **bind, "event_review_id": event_id,
                         "candidate_position": index, "admitted": c["claim_id"] in admitted}
    return claims, groups, keys


def _arm_metrics(events, questions, traces, event_ratings, claim_ratings):
    qgroups = defaultdict(list)
    for r in events:
        qgroups[r["sample_key"]].append(r)
    score = lambda r: event_ratings.get((r["sample_key"], r["target_id"], r["arm"]))
    claimed = lambda r: bool(r["claims"])
    raw = lambda r: bool(r["candidates"])
    complete = lambda group: all(claimed(r) for r in group)
    eligible = [group for group in qgroups.values() if group]
    fully_rated = [group for group in eligible if all(score(r) for r in group)]
    rated = [r for r in events if score(r)]
    claim_anns = [grade for r in events for grade in claim_ratings.get((r["sample_key"],r["target_id"],r["arm"]), [])]
    useful_by_event = []
    for r in events:
        grades = claim_ratings.get((r["sample_key"],r["target_id"],r["arm"]), [])
        if len(grades) == len(r["candidates"]) and (grades or score(r)):
            useful_by_event.append(sum(g["admitted"] and g["independently_testable"] == "YES"
                                      and g["independent_evidence_value"] == "YES" and g["redundant"] == "NO" for g in grades))
    report = {
        "eligible_question_count": len(eligible),
        "legal_target_extraction_coverage": _rate(len(eligible), len(questions)),
        "raw_event_generation_coverage": _rate(sum(raw(r) for r in events), len(events)),
        "structural_event_coverage": _rate(sum(claimed(r) for r in events), len(events)),
        "question_macro_structural_event_coverage": _mean([sum(map(claimed,g))/len(g) for g in eligible]),
        "complete_question_structural_coverage": _rate(sum(map(complete,eligible)),len(eligible)),
        "semantic_usable_event_coverage": _rate(sum(score(r)["semantic_usability"] == "USABLE" for r in rated),len(rated)),
        "question_macro_semantic_usable_coverage": _mean([sum(score(r)["semantic_usability"] == "USABLE" for r in g)/len(g)
                                                       for g in fully_rated]),
        "complete_question_semantic_coverage": _rate(sum(all(score(r)["semantic_usability"] == "USABLE" for r in g)
                                                        for g in fully_rated), len(fully_rated)),
        "missing_structural_event_rate": _rate(sum(not claimed(r) for r in events),len(events)),
        "declared_event_rows_missing": 0, "duplicate_target_ids": 0, "target_binding_accuracy": _rate(len(events),len(events)),
        "observed_video_assertion_detected": sum(r["observed_video_assertion_detected"] for r in events),
        "observed_video_assertion_review_count": sum(g["observed_video_assertion"] == "YES" for g in claim_anns),
        "independent_useful_claims_per_event": _mean(useful_by_event),
        "event_quality": {k: _mean([int(score(r)[k]) for r in rated if claimed(r) and score(r)[k]]) for k in SET_SCORES},
        "event_diagnoses": {k: dict(Counter(score(r)[k] or "MISSING" for r in rated)) for k in DIAGNOSTICS},
        "candidate_level": {},
        "generation_cost": _cost(traces),
    }
    by_question = defaultdict(list)
    for r in events:
        by_question[r["sample_key"]].extend(claim_ratings.get((r["sample_key"],r["target_id"],r["arm"]), []))
    for flag in CLAIM_FLAGS:
        report["candidate_level"][flag] = {
            "micro":_rate(sum(g[flag]=="YES" for g in claim_anns),len(claim_anns)),
            "question_macro":_mean([sum(g[flag]=="YES" for g in group)/len(group) for group in by_question.values() if group])}
    return report


def evaluate(*, experiment_dir, run_dir, replay_dir, output_dir, claim_review=None, event_review=None):
    out = fresh_output(output_dir, experiment_dir, run_dir, replay_dir, *[p for p in (claim_review,event_review) if p])
    experiment, questions = load_experiment(experiment_dir)
    live, replay = verify(run_dir), verify(replay_dir)
    run_summary, cache = [read_json(Path(d)/"run_summary.json") for d in (run_dir,replay_dir)]
    if (live["identity"]["experiment"] != experiment["manifest_sha256"] or replay["identity"] != live["identity"]
            or cache["exact_replay"] != "PASS" or cache["model_calls_made"] or cache["cache_writes"] != 0
            or replay["source_run_sha256"] != live["manifest_sha256"]
            or any(live["files"][n] != replay["files"][n] for n in (RAW,EVENTS))):
        raise ValueError("DENSE_MATCHED_EXACT_REPLAY_REQUIRED")
    results, raw = [rows(Path(run_dir)/fname) for fname in (EVENTS,RAW)]
    expected = [(event_input(q,t),arm) for q in questions for t in q["events"] for arm in ARMS]
    if not len(results)==len(raw)==len(expected):
        raise ValueError("DENSE_FROZEN_EVENT_COUNT_MISMATCH")
    for (q,arm),r,trace in zip(expected,results,raw):
        if (any(trace[k] != v for k,v in (("arm",arm),("sample_key",q["sample_key"]),("target_id",q["target_id"])))
                or r != parsed(q,arm,trace["call"])
                or hashlib.sha256(request(q,arm,live["identity"])["prompt"].encode()).hexdigest() != trace["call"]["prompt_sha256"]):
            raise ValueError("DENSE_FROZEN_EVENT_OR_RESPONSE_BINDING_MISMATCH")
    public = {r["sample_key"]:r for r in questions}
    claim_form,event_form,keys = queue(results,public,live["manifest_sha256"])
    cr = reviewed(claim_review,claim_form,CLAIM_FLAGS,False)
    er = reviewed(event_review,event_form,(*TARGET_SCORES,*DIAGNOSTICS),True)
    claim_ratings, event_ratings = defaultdict(list), {}
    for rid, grade in cr.items():
        k = keys[rid]
        claim_ratings[(k["sample_key"],k["target_id"],k["arm"])].append({**grade,"admitted":k["admitted"]})
    for rid, grade in er.items():
        k = keys[rid]
        event_ratings[(k["sample_key"],k["target_id"],k["arm"])] = grade
    by_arm, by_type = {}, {}
    for subset in ("all", *TASKS):
        qs = [r for r in questions if subset=="all" or r["qa_type"]==subset]
        ids = {r["sample_key"] for r in qs}
        for arm in ARMS:
            s = _arm_metrics([r for r in results if r["arm"]==arm and r["sample_key"] in ids], qs,
                             [r for r in raw if r["arm"]==arm and r["sample_key"] in ids],event_ratings,claim_ratings)
            if subset=="all":
                by_arm[arm] = s
            else:
                by_type.setdefault(subset,{})[arm] = s
    question_groups = defaultdict(list)
    for r in results:
        question_groups[(r["sample_key"],r["arm"])].append(r)
    pairs, summary_rows = {}, []
    raw_by_question = defaultdict(list)
    for record in raw:
        raw_by_question[record["sample_key"],record["arm"]].append(record)
    use_fraction = {}
    for (key,arm), group in question_groups.items():
        grades = [event_ratings.get((key,r["target_id"],arm)) for r in group]
        structural = sum(bool(r["claims"]) for r in group)
        rated = sum(g is not None for g in grades)
        use = sum(bool(g and g["semantic_usability"]=="USABLE") for g in grades) if rated==len(group) else None
        stamp = stable_hash([live["manifest_sha256"],"question",key,arm])[:24]
        summary_rows.append({"question_review_id":stamp,"question":public[key]["question"],"task_type":public[key]["qa_type"],
                             "declared_targets":len(group),"structural_targets":structural,"reviewed_targets":rated,
                             "usable_targets":use,"complete_semantic_coverage":None if use is None else use==len(group)})
        use_fraction[key,arm] = (structural/len(group), None if use is None else use/len(group))
    for left,right in (("DC1","DC2"),("DC2","DC3")):
        paired = [(use_fraction[q["sample_key"],left],use_fraction[q["sample_key"],right])
                  for q in questions if q["events"]]
        pairs[f"{right}-{left}"] = {"structural_event_fraction":_paired_delta([r[0]-l[0] for l,r in paired]),
           "usable_event_fraction":_paired_delta([r[1]-l[1] for l,r in paired if None not in (l[1],r[1])]),
           "complete_question_semantic_coverage":_paired_delta([int(r[1]==1)-int(l[1]==1) for l,r in paired if None not in (l[1],r[1])])}
    failed = {"MODEL_FAILURE","INVALID_OUTPUT"}
    report = {"scope":experiment["binding"]["scope"],"by_arm":by_arm,"by_qa_type":by_type,"paired_question_bootstrap":pairs,
              "engineering_gate":"PASS" if results and all((s["structural_event_coverage"]["rate"] or 0)>=.95 and
                   s["observed_video_assertion_detected"]==0 and s["observed_video_assertion_review_count"]==0 for s in by_arm.values())
                   and not any(r["status"] in failed for r in results) else "FAIL",
              "semantic_review":"COMPLETE" if len(er)==len(event_form) and len(cr)==len(claim_form) else "PENDING",
              "audit_seal":experiment["binding"]["audit_seal"],"method":live["identity"]["method"],"gt_used":False,
              "synthetic_test":live["synthetic_test"],"backend_fingerprint":live["backend_fingerprint"],
              "run_usage":run_summary["usage"],"image_reads":0,"new_verified_count":0}
    out.mkdir(parents=True)
    for filename, form, review_fields in ((CLAIM_FORM,claim_form,CLAIM_FLAGS),(EVENT_FORM,event_form,(*TARGET_SCORES,*DIAGNOSTICS))):
        items = [form[rid] for rid in sorted(form)]
        if items:
            write_csv(out/filename,items,(*items[0],*review_fields,*REVIEWER_FIELDS))
    if summary_rows:
        write_csv(out/"dense_question_coverage_summary.csv",sorted(summary_rows,key=lambda r:r["question_review_id"]),tuple(summary_rows[0]))
    write(out/"review_unblind_key.jsonl",[keys[k] for k in sorted(keys)],jsonl=True)
    write(out/METRICS,report)
    write(out/"dense_question_generation_cost.jsonl",[{"sample_key":q["sample_key"],"arm":arm,
          "question_cost":_cost(raw_by_question[q["sample_key"],arm])} for q in questions for arm in ARMS],jsonl=True)
    html = ["<!doctype html><meta charset=utf-8><title>Dense event blind review</title><h1>Dense event blind review</h1>"]
    for rid,row in sorted(event_form.items()):
        html.append(f"<section><h2>{escape(row['target_event'])} · {rid}</h2><p>{escape(row['question'])}</p>"
                    f"<pre>{escape(row['claims_json'])}</pre><p>{escape(row['model_abstention_reason'])}</p></section>")
    (out/"dense_case_comparison.html").write_text("\n".join(html),encoding="utf-8")
    report_lines = ["# Dense Captioning Stage 2", "", f"Scope {report['scope']}.",
                    f"Engineering gate {report['engineering_gate']}. Independent review {report['semantic_review']}.",
                    "Question-level intervals resample whole questions. Empty legal targets stay in the denominator.",
                    "Description slots remain deferred. Historical DC0 comparisons are descriptive.", ""]
    for arm,s in by_arm.items():
        report_lines.append(f"- {arm} structural event coverage {s['structural_event_coverage']}, complete structural coverage {s['complete_question_structural_coverage']}.")
    (out/"dense_stage2_report.md").write_text("\n".join(report_lines)+"\n",encoding="utf-8")
    seal(out,format=VERSION+"-evaluation",run_sha256=live["manifest_sha256"],replay_sha256=replay["manifest_sha256"])
    return report
