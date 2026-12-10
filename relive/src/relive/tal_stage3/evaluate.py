"""Validate and independently review unverified temporal evidence packages."""

from collections import Counter, defaultdict
import csv
from html import escape
from pathlib import Path

from PIL import Image

from relive.claim_revalidation.offline import digest, read_json, write
from relive.hypothesis_graph.sources import rows
from relive.stage2_single_pass_v41.storage import seal, verify
from relive.stage2_target_aware_v42.sources import fresh_output, write_csv
from relive.storage.artifacts import canonical_json, stable_hash
from relive.tal_v44.review import _paired_delta

from .acquisition import COARSE, COST, FINE, PACKAGES, _load_inputs, temporal_overlap
from .adapter import localization_inputs
from .freeze import ARMS, NO_EFFECTS, VERSION
from .media import PROFILE

REVIEW = "stage3_evidence_blind_review.csv"
REVIEW_FIELDS = ("observable","relevant","reviewable","distinct_occurrence","reviewer_id","reviewer_type","notes")


def _span_is_covered(lo,hi,intervals):
    bound = lo
    for start,end in sorted(intervals):
        if start>bound+1e-8:
            return False
        bound = max(bound,end)
    return bound>=hi-1e-8


def _check_packages(packages,inputs,proven,plan,fine):
    expected = Counter()
    for source in inputs:
        for arm,origin in ARMS.items():
            queries = [c["claim_id"] for c in proven[source["sample_key"],origin]["claims"]] if origin else ["Q0"]
            for q in queries or [None]:
                expected[source["sample_key"],arm,q] += 1
    if expected!=Counter((r["sample_key"],r["arm"],r["query_id"]) for r in packages):
        raise ValueError("TAL_STAGE3_QUERY_COVERAGE_CHANGED")
    frame_tables = {k:{r["frame_id"]:r for r in m["frames"]} for k,m in plan.items()}
    responses = {(r["sample_key"],r["arm"],r["window"]["window_id"]):r for r in fine}
    index, overlap, interval_groups = {}, [], defaultdict(set)
    for pkg in packages:
        if pkg["status"]!="UNVERIFIED":
            raise ValueError("TAL_STAGE3_CANDIDATE_STATUS_INVALID")
        if pkg["claim_id"] is not None:
            source = proven[pkg["sample_key"],ARMS[pkg["arm"]]]
            predicates = {r["claim_id"]:r["predicate"] for r in source["claims"]}
            if predicates.get(pkg["claim_id"])!=pkg["predicate"]:
                raise ValueError("TAL_STAGE3_PREDICATE_CHANGED")
        candidates = pkg["evidence_candidates"]
        for order,c in enumerate(candidates,1):
            r = responses[pkg["sample_key"],pkg["arm"],c["window_id"]]
            refs = c["frame_references"]
            if (c["status"]!="UNVERIFIED" or len(refs)<2 or c["candidate_rank"]!=order
                    or c["evidence_id"] in index or r["frame_ids"]!=[f["frame_id"] for f in refs]
                    or r["call"]["raw_response_sha256"]!=c["raw_response_sha256"]
                    or [r["window"]["start_sec"],r["window"]["end_sec"]]!=c["context_interval_sec"]):
                raise ValueError("TAL_STAGE3_EVIDENCE_TRACE_BINDING_MISMATCH")
            lo,hi = c["context_interval_sec"]
            by_id = frame_tables[pkg["sample_key"]]
            for pos,f in enumerate(refs,1):
                if (f["model_input_position"]!=pos or any(f[k]!=by_id[f["frame_id"]][k] for k in f if k!="model_input_position")
                        or not lo<=f["timestamp_sec"]<=hi):
                    raise ValueError("TAL_STAGE3_EVIDENCE_FRAME_BINDING_MISMATCH")
            times = [f["timestamp_sec"] for f in refs]
            interval_groups[pkg["sample_key"],pkg["arm"]].add(c["interval_group_id"])
            if c["observed_frame_span_sec"]!=[times[0],times[-1]] or not all(right>left for left,right in zip(times,times[1:])):
                raise ValueError("TAL_STAGE3_NONMONOTONIC_EVIDENCE_FRAMES")
            action = c["candidate_action_interval_sec"]
            if action and (not all(t in times for t in action) or not lo<=action[0]<action[-1]<=hi):
                raise ValueError("TAL_STAGE3_ACTION_INTERVAL_NOT_IN_CONTEXT")
            index[c["evidence_id"]] = (pkg,c,r)
        spans = [c["candidate_action_interval_sec"] or c["context_interval_sec"] for c in candidates]
        overlap.extend(temporal_overlap(a,b) for i,a in enumerate(spans) for b in spans[i+1:])
    if any(len(group)>PROFILE["evidence_interval_budget"] for group in interval_groups.values()):
        raise ValueError("TAL_STAGE3_EVIDENCE_INTERVAL_BUDGET_EXCEEDED")
    return index, overlap


def _review(path, expected):
    if not path:
        return {}
    with Path(path).open(encoding="utf-8-sig",newline="") as stream:
        outcome, seen = {}, set()
        for r in csv.DictReader(stream):
            key = r["review_id"]
            if key in seen or key not in expected or any(r.get(k)!=v for k,v in expected[key].items()):
                raise ValueError("TAL_STAGE3_REVIEW_SOURCE_BINDING_INVALID")
            seen.add(key)
            if not any(r[c] for c in REVIEW_FIELDS):
                continue
            if (not r["reviewer_id"].strip() or r["reviewer_type"] not in {"HUMAN","AI"}
                    or any(r[k] not in {"YES","NO","UNCERTAIN"} for k in REVIEW_FIELDS[:4])):
                raise ValueError("TAL_STAGE3_REVIEW_FIELDS_INVALID")
            outcome[key] = {k:r[k] for k in REVIEW_FIELDS}
        return outcome


def _thumbnails(out, refs, frames):
    imgs = []
    for r in refs:
        name = r["frame_sha256"]+".jpg"
        target = out/"frame_thumbnails"/name
        if not target.is_file():
            frame = frames[r["frame_id"]]
            source = Path(frame["resolved_frame_path"])
            if digest(source)!=r["frame_sha256"]:
                raise ValueError("TAL_STAGE3_REVIEW_MEDIA_CHANGED")
            target.parent.mkdir(exist_ok=True)
            with Image.open(source) as image:
                image.thumbnail((244,180))
                image.convert("RGB").save(target,quality=85)
        stamp = f'{r["timestamp_sec"]:.3f}s'
        imgs.append(f'<figure><img loading="lazy" width="244" src="frame_thumbnails/{name}" alt="{stamp}">'
                    f'<figcaption>{stamp} · source frame {r["source_frame_index"]}</figcaption></figure>')
    return "".join(imgs)



def paired_comparisons(inputs, packages, queue, keys, reviews):
    candidate_groups, rated = defaultdict(set), defaultdict(set)
    has_candidate, grade_for_id = set(), {}
    for rid in queue:
        grade_for_id[keys[rid]["evidence_id"]] = reviews.get(rid)
    complete = defaultdict(lambda: True)
    for package in packages:
        key = package["sample_key"], package["arm"]
        for c in package["evidence_candidates"]:
            has_candidate.add(key)
            group = c["interval_group_id"]
            candidate_groups[key].add(group)
            review = grade_for_id[c["evidence_id"]]
            if review is None:
                complete[key] = False
            elif all(review[k]=="YES" for k in ("observable", "relevant", "reviewable")):
                rated[key].add(group)
    result = {}
    for a,b in (("EA0","EA1"),("EA0","EA2"),("EA1","EA2"),("EA2","EA3")):
        keys_by_target = [((r["sample_key"],a),(r["sample_key"],b)) for r in inputs]
        result[b+"-"+a] = {
            "target_candidate_coverage":_paired_delta([int(y in has_candidate)-int(x in has_candidate) for x,y in keys_by_target]),
            "candidate_interval_groups_per_target":_paired_delta([len(candidate_groups[y])-len(candidate_groups[x]) for x,y in keys_by_target]),
            "independently_reviewable_groups_per_target":_paired_delta([len(rated[y])-len(rated[x]) for x,y in keys_by_target
                if reviews and complete[x] and complete[y]]),
        }
    return result


def evaluate(*,freeze_dir,media_dir,run_dir,replay_dir,output_dir,evidence_review=None):
    protected = [freeze_dir,media_dir,run_dir,replay_dir,*([evidence_review] if evidence_review else [])]
    out = fresh_output(output_dir,*protected)
    frozen,media,inputs,claims,plan,inventory = _load_inputs(freeze_dir,media_dir)
    live,replay = verify(run_dir),verify(replay_dir)
    runtime,replayed = [read_json(Path(p)/COST) for p in (run_dir,replay_dir)]
    if (live["identity"]["stage2_freeze"]!=frozen["manifest_sha256"] or live["identity"]["media"]!=media["manifest_sha256"]
            or live["identity"]!=replay["identity"] or replay["source_run_sha256"]!=live["manifest_sha256"]
            or live["backend_fingerprint"]!=replay["backend_fingerprint"] or replayed["exact_replay"]!="PASS"
            or replayed["model_calls_made"] or replayed["cache_writes"]!=0
            or any(live["files"][k]!=replay["files"][k] for k in (COARSE,FINE,PACKAGES))):
        raise ValueError("TAL_STAGE3_MATCHED_ZERO_CALL_REPLAY_REQUIRED")
    coarse,fine,packages = [rows(Path(run_dir)/n) for n in (COARSE,FINE,PACKAGES)]
    index,overlap = _check_packages(packages,inputs,claims,plan,fine)
    slot = defaultdict(list)
    for r in coarse:
        slot[r["sample_key"],r["arm"]].append(r)
    coverage,paired_cost = {}, []
    coarse_equal = True
    for source in inputs:
        key = source["sample_key"]
        if inventory[key]["status"]!="READY":
            continue
        media_plan = plan[key]
        lo,hi = media_plan["presented_interval_sec"]
        coverage[key] = _span_is_covered(lo,hi,[(w["start_sec"],w["end_sec"]) for w in media_plan["coarse_windows"]])
        expected = [(w["window_id"],w["frame_ids"]) for w in media_plan["coarse_windows"]]
        for arm,origin in ARMS.items():
            group = slot[key,arm]
            active = origin is None or bool(claims[key,origin]["claims"])
            coarse_equal &= [(r["window"]["window_id"],r["frame_ids"]) for r in group] == (expected if active else [])
            if active:
                actual = [(r["window"]["start_sec"],r["window"]["end_sec"]) for r in group if r["call"]]
                paired_cost.append({"sample_key":key,"arm":arm,"coarse_frames_presented":sum(len(r["frame_ids"]) for r in group if r["call"]),
                                    "coarse_search_full_span":_span_is_covered(lo,hi,actual)})
    queue, keys = {}, {}
    for evidence_id,(pkg,c,_) in index.items():
        rid = stable_hash([live["manifest_sha256"],evidence_id])[:24]
        queue[rid] = {"review_id":rid,"target_action":pkg["target_action"],"original_predicate":pkg["predicate"],
                      "timestamp_domain":pkg["timestamp_domain"],"context_interval_sec":c["context_interval_sec"],
                      "candidate_action_interval_sec":c["candidate_action_interval_sec"],
                      "frame_timestamps_sec":[f["timestamp_sec"] for f in c["frame_references"]],
                      "search_observations":c["search_observations"],"uncertainty":c["uncertainty"]}
        keys[rid] = {"review_id":rid,"evidence_id":evidence_id,"sample_key":pkg["sample_key"],"target_id":pkg["target_id"],
                     "arm":pkg["arm"],"query_id":pkg["query_id"]}
    # Round-trip the CSV representation when validating a completed review.
    encoded = {rid:{k:canonical_json(v) if isinstance(v,(dict,list)) else "" if v is None else str(v)
                    for k,v in r.items()} for rid,r in queue.items()}
    reviews = _review(evidence_review,encoded)
    scope = live["scope"]
    per_arm = {}
    for arm in ARMS:
        graded = [r for rid,r in reviews.items() if keys[rid]["arm"]==arm]
        chosen = [r for r in packages if r["arm"]==arm and r["evidence_candidates"]]
        per_arm[arm] = {"targets_with_candidates":len({r["sample_key"] for r in chosen}),"candidate_packages":len(chosen),
                       "queries_with_multiple_candidates":sum(len(r["evidence_candidates"])>1 for r in chosen),
                       "reviews":len(graded),"review_fields":{k:dict(Counter(r[k] for r in graded)) for k in REVIEW_FIELDS[:4]}}
    actual_coverage = bool(paired_cost) and all(r["coarse_search_full_span"] for r in paired_cost)
    paired = paired_comparisons(inputs, packages, queue, keys, reviews)
    losses = any(r["failure_reason"] for r in (*coarse,*fine))
    passed = (len(coverage)==len(inputs) and all(coverage.values()) and coarse_equal and actual_coverage and not losses
              and all(s["targets_with_candidates"]>0 for s in per_arm.values()))
    report = {"scope":scope,"engineering_gate":"PASS" if passed else "FAIL","exact_replay":"PASS",
              "blind_review_status":"COMPLETE" if queue and len(reviews)==len(queue) else "PENDING",
              "from_same_coarse_schedule":coarse_equal,"full_coarse_scope_actual":actual_coverage,
              "full_coarse_scope_planned_count":sum(coverage.values()),"comparison_by_arm":per_arm,
              "paired_target_comparisons":paired,
              "median_candidate_span_tiou":sorted(overlap)[len(overlap)//2] if overlap else None,
              "budget":runtime["by_arm"],"frame_budget_per_sample_and_arm":paired_cost,"loc_accuracy":"NOT_EVALUATED",
              "stage2_freeze":frozen["manifest_sha256"],"config":live["identity"]["config"],
              "implementation":live["identity"]["implementation"],"profile":live["identity"]["profile"],
              "synthetic_test":live["synthetic_test"],"model_calls_made":0,**NO_EFFECTS}
    out.mkdir(parents=True)
    rows_ = [queue[k] for k in sorted(queue)]
    columns = ("review_id","target_action","original_predicate","timestamp_domain","context_interval_sec",
               "candidate_action_interval_sec","frame_timestamps_sec","search_observations","uncertainty")
    write_csv(out/REVIEW,rows_,(*columns,*REVIEW_FIELDS))
    write(out/"review_unblind_key.jsonl",[keys[k] for k in sorted(keys)],jsonl=True)
    frames = {f["frame_id"]:f for m in plan.values() for f in m["frames"]}
    html = ["<!doctype html><meta charset=utf-8><title>TAL Evidence review</title>",
            "<style>body{font:16px system-ui;margin:2rem;color:#153044} section{margin:2rem 0} "
            "figure{display:inline-block;margin:.4rem;vertical-align:top} pre{white-space:pre-wrap} img{height:auto}</style>",
            "<h1>TAL temporal evidence · independent review</h1>"]
    for rid in sorted(queue):
        info = queue[rid]
        _,c,trace = index[keys[rid]["evidence_id"]]
        html.append(f"<section><h2>{escape(info['target_action'])} · {rid}</h2><p>{escape(info['original_predicate'])}</p>"
                    f"<p>{escape(str(info['timestamp_domain']))} · context {info['context_interval_sec']} · "
                    f"candidate {info['candidate_action_interval_sec']}</p>"
                    f"<p>{escape(info['search_observations'])} · {escape(info['uncertainty'])}</p>"
                    + _thumbnails(out,c["frame_references"],frames)
                    + "<details><summary>Raw search response</summary><pre>"
                    + escape(trace["call"]["raw_response"])+"</pre></details></section>")
    (out/"stage3_case_comparison.html").write_text("\n".join(html),encoding="utf-8")
    write(out/"stage3_evaluation.json",report)
    write(out/"temporal_candidates_for_future_evaluator.jsonl",localization_inputs(packages),jsonl=True)
    lines = ["# TAL Stage 3 pilot", "", f"Scope {scope}. Engineering gate {report['engineering_gate']}.",
             f"Independent evidence review {report['blind_review_status']}.",
             "Temporal localization metrics are NOT_EVALUATED. Search scores rank candidates.",
             "Scope is the full public input frame span. Original PTS requires a separate public timebase.",
             "Review adjudicates the observability, relevance, reviewability and distinctness of candidate events.", ""]
    (out/"stage3_pilot_report.md").write_text("\n".join(lines),encoding="utf-8")
    seal(out,format=VERSION+"-evaluation",run_sha256=live["manifest_sha256"],replay_sha256=replay["manifest_sha256"])
    return report
