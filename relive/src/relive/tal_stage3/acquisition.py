"""Bounded coarse-to-fine TAL search with shared observation and exact replay."""

from collections import Counter, defaultdict, deque
import json
import math
from pathlib import Path
import time

from relive.claim_bank.pipeline import ReplayBackend
from relive.claim_revalidation.offline import digest, read_json, write
from relive.config import load_config
from relive.hypothesis_graph.sources import rows
from relive.stage2_single_pass_v41.storage import seal, verify
from relive.stage2_target_aware_v42.runner import MeasuredLocalHF, _cache_contents, _generate
from relive.stage2_target_aware_v42.sources import fresh_output
from relive.storage.artifacts import ArtifactStore, canonical_json, stable_hash
from relive.storage.cache import Budget, CachedInference

from .freeze import ARMS, NO_EFFECTS, VERSION, scope_rows
from .media import PROFILE, window_frames

COARSE = "coarse_search_results.jsonl"
FINE = "fine_search_results.jsonl"
PACKAGES = "candidate_evidence_packages.jsonl"
COST = "stage3_budget_metrics.json"
SEARCH_PROMPT = """Search these ordered frames for possible temporal evidence. The task question and frozen query
propositions are public context, and the propositions may be wrong. Qualify candidates separately. A missing
auxiliary cue does not rule out an event. The same query can have multiple candidates at different times.
Use only the listed frame positions. Scoring is for search ranking, never for verification or a final answer.
Return one JSON object with only a candidates array. Each candidate has these exact keys:
query_id (listed ID), score (0 to 1), observation (visible cue tied to the supplied frames), uncertainty (short text),
and frame_range (null or two increasing 1-based frame positions for a possible action interval).
Only use a non-null frame_range when the supplied frames can support a possible temporal boundary.
Return up to two distinct candidates per query, or an empty array if no reasonable lead is visible."""


class VisualMeasuredHF(MeasuredLocalHF):
    """Count expanded image placeholders in the actual single model input."""

    def _model_inputs(self, messages, images):
        inputs = super()._model_inputs(messages, images)
        image_id = getattr(self.processor, "image_token_id", None)
        if type(image_id) is not int:
            image_id = getattr(self.model.config, "image_token_id", None)
        if type(image_id) is not int:
            raise ValueError("VISION_IMAGE_TOKEN_ID_UNAVAILABLE")
        self.visual_token_count = int((inputs["input_ids"] == image_id).sum().item())
        if self.visual_token_count <= 0:
            raise ValueError("VISION_TOKENS_MISSING_IN_VISUAL_REQUEST")
        return inputs

    def infer_with_generation_metadata(self, request):
        result = super().infer_with_generation_metadata(request)
        meta = result["generation_metadata"]
        meta.update(visual_token_count=self.visual_token_count,
                    text_input_token_count=meta["input_token_count"]-self.visual_token_count)
        return result


class VisualEnvelope:
    """Cache raw visual completions with native measured metadata."""

    def __init__(self, backend):
        self.inner = backend
        self.config = backend.config
        self.synthetic = backend.synthetic

    def fingerprint(self):
        return {"adapter_version":VERSION+"-visual-envelope","inner":self.inner.fingerprint(),
                "synthetic":self.inner.synthetic}

    def infer(self, request):
        if len(request["image_paths"]) < 2 or len(request["image_paths"]) != len(request["frame_ids"]):
            raise ValueError("TAL_SEARCH_REQUIRES_ORDERED_MULTIFRAME_INPUT")
        response = self.inner.infer_with_generation_metadata(request)
        if not isinstance(response["raw_response"],str) or not isinstance(response["generation_metadata"],dict):
            raise ValueError("TAL_VISUAL_METADATA_ENVELOPE_INVALID")
        return canonical_json(response)


def _queries(source, snapshot, arm):
    origin = ARMS[arm]
    if origin is None:
        return [{"query_id":"Q0","claim_id":None,"predicate":source["target_action"]}], "DIRECT_QUERY"
    record = snapshot[source["sample_key"],origin]
    queries = [{"query_id":c["claim_id"],"claim_id":c["claim_id"],"predicate":c["predicate"]} for c in record["claims"]]
    return queries, record["status"]


def request(source, phase, w, frames, queries, identity, arm):
    public = {"question":source["question"],"target_action":source["target_action"],"task":phase,
              "queries":[{"query_id":q["query_id"],"predicate":q["predicate"]} for q in queries],
              "ordered_frames":[{"position":i,"seconds":r["timestamp_sec"]} for i,r in enumerate(frames,1)]}
    return {"stage":"tal_temporal_evidence_"+phase.casefold(),"prompt_version":VERSION,
            "prompt":SEARCH_PROMPT+"\n\nPublic input data:\n"+canonical_json(public),
            "image_paths":[r["resolved_frame_path"] for r in frames],"frame_ids":[r["frame_id"] for r in frames],
            "search_binding":{**identity,"sample_key":source["sample_key"],"arm":arm,"window_id":w["window_id"]}}


def parsed(call, allowed_queries, size):
    if call["execution_status"]!="OK":
        return [], call["failure_reason"] or "BACKEND_FAILURE"
    if call["generation_metadata"].get("reached_max_new_tokens"):
        return [], "MODEL_OUTPUT_TRUNCATED"
    def unique(fields):
        value = dict(fields)
        if len(fields)!=len(value):
            raise ValueError("DUPLICATE_JSON_KEY")
        return value
    try:
        out = json.loads(call["raw_response"], object_pairs_hook=unique)
        if not isinstance(out,dict) or set(out)!={"candidates"} or not isinstance(out["candidates"],list):
            raise ValueError("CANDIDATE_SCHEMA")
        limit = PROFILE["fine_candidates_per_query"]
        counts, seen = Counter(), set()
        for candidate in out["candidates"]:
            if not isinstance(candidate,dict) or set(candidate)!={"query_id","score","observation","uncertainty","frame_range"}:
                raise ValueError("CANDIDATE_FIELDS")
            key = candidate["query_id"]
            if not isinstance(key,str) or key not in allowed_queries:
                raise ValueError("UNKNOWN_QUERY_ID")
            score = candidate["score"]
            if type(score) not in (int,float) or not math.isfinite(score) or not 0<=score<=1:
                raise ValueError("INVALID_SEARCH_SCORE")
            if any(not isinstance(candidate[f],str) or not candidate[f].strip() or len(candidate[f])>1000
                   for f in ("observation","uncertainty")):
                raise ValueError("CANDIDATE_VISUAL_DESCRIPTION_REQUIRED")
            indices = candidate["frame_range"]
            if indices is not None and (not isinstance(indices,list) or len(indices)!=2
                    or any(type(i) is not int for i in indices) or not 1<=indices[0]<indices[1]<=size):
                raise ValueError("CANDIDATE_FRAME_RANGE_INVALID")
            frozen = (key,tuple(indices or []))
            if frozen in seen:
                raise ValueError("DUPLICATE_CANDIDATE_RANGE")
            seen.add(frozen)
            counts[key] += 1
            if counts[key]>limit:
                raise ValueError("CANDIDATE_LIMIT")
    except (TypeError, ValueError, KeyError, OverflowError) as exc:
        return [], "SEARCH_OUTPUT_INVALID:"+str(exc)
    return out["candidates"], None


def temporal_overlap(a,b):
    lo,hi = max(a[0],b[0]),min(a[1],b[1])
    union = max(a[1],b[1])-min(a[0],b[0])
    return max(0,hi-lo)/union if union else 1.


def select_windows(coarse, queries, profile):
    match = defaultdict(list)
    for item in coarse:
        w = item["window"]
        for c in item["candidates"]:
            match[c["query_id"]].append((-c["score"],w["start_sec"],w["window_id"],w))
    queues = deque(deque(x[-1] for x in sorted(match[q["query_id"]],key=lambda x:x[:3]))
                   for q in queries if match[q["query_id"]])
    selected = []
    while queues and len(selected)<profile["fine_window_budget"]:
        candidates = queues.popleft()
        w = candidates.popleft()
        if not any(temporal_overlap((w["start_sec"],w["end_sec"]),(b["start_sec"],b["end_sec"]))
                   >= profile["deduplication_tiou"] for b in selected):
            selected.append(w)
        if candidates:
            queues.append(candidates)
    return selected


def _trace(*, source, arm, phase, window, frames, queries, identity, inference, budget, replay):
    if len(frames)>=2:
        for f in frames:
            if digest(Path(f["resolved_frame_path"]))!=f["frame_sha256"]:
                raise ValueError("TAL_MEDIA_BYTES_CHANGED_AFTER_PREFLIGHT")
        call = _generate(inference,request(source,phase,window,frames,queries,identity,arm),budget,replay=replay)
        candidates,error = parsed(call,{q["query_id"] for q in queries},len(frames))
    else:
        call,candidates,error = None,[],"INSUFFICIENT_ORDERED_FRAMES"
    return {"sample_key":source["sample_key"],"source_record_index":source["source_record_index"],"target_id":source["target_id"],
            "arm":arm,"phase":phase,"window":window,"frame_ids":[f["frame_id"] for f in frames],
            "candidates":candidates,"failure_reason":error,"call":call}


def _fine(window, profile, sampling):
    lo,hi = sampling["presented_interval_sec"]
    start = max(lo,window["start_sec"]-profile["fine_context_margin_sec"])
    end = min(hi,window["end_sec"]+profile["fine_context_margin_sec"])
    return {"window_id":stable_hash(["FINE",window["window_id"],start,end])[:24],"coarse_window_id":window["window_id"],
            "start_sec":start,"end_sec":end,"selection_rule":"QUERY_WISE_RANKED_TEMPORAL_UNION"}


def evidence_packages(source, arm, queries, fine, media, upstream, state):
    base = {k:source[k] for k in ("sample_key","source_record_index","target_id","target_action")}
    common = {**base,"arm":arm,"stage2_status":upstream,"status":"UNVERIFIED"}
    if not queries:
        return [{**common,"query_id":None,"claim_id":None,"predicate":None,
                 "search_status":"NO_FROZEN_CLAIMS","timestamp_domain":None,"evidence_candidates":[]}]
    result = []
    frame_index = {r["frame_id"]:r for r in media["frames"]} if media else {}
    for q in queries:
        candidates = []
        for row in fine:
            w = row["window"]
            fr = [frame_index[k] for k in row["frame_ids"]]
            sources = [{**{k:r[k] for k in ("frame_id","frame_order","source_frame_index","source_frame_index_kind","source_frame_reference",
                                           "timestamp_sec","presentation_timestamp_sec","frame_sha256","width","height")},
                        "model_input_position":i} for i,r in enumerate(fr,1)]
            for c in row["candidates"]:
                if c["query_id"]!=q["query_id"]:
                    continue
                cue = c["frame_range"]
                action = [fr[i-1]["timestamp_sec"] for i in cue] if cue is not None else None
                if action and action[1]<=action[0]:
                    action = None
                candidates.append({"window_id":w["window_id"],"coarse_window_id":w["coarse_window_id"],
                    "context_interval_sec":[w["start_sec"],w["end_sec"]],"candidate_action_interval_sec":action,
                    "observed_frame_span_sec":[fr[0]["timestamp_sec"],fr[-1]["timestamp_sec"]],
                    "frame_references":sources,"search_score":c["score"],"search_observations":c["observation"],
                    "uncertainty":c["uncertainty"],"raw_response_sha256":row["call"]["raw_response_sha256"],"status":"UNVERIFIED"})
        def interval(c):
            return c["candidate_action_interval_sec"] or c["context_interval_sec"]
        kept = []
        for c in sorted(candidates,key=lambda x:(-x["search_score"],interval(x)[0],x["window_id"])):
            if any(temporal_overlap(interval(c),interval(prev))>=PROFILE["deduplication_tiou"] for prev in kept):
                continue
            ref = stable_hash([base,arm,q["query_id"],c["window_id"],interval(c)])[:24]
            kept.append({**c,"evidence_id":ref,"candidate_rank":len(kept)+1})
        result.append({**common,**q,"timestamp_domain":media["timestamp_domain"] if media else None,
                       "source_timebase":media["source_timebase"] if media else None,
                       "search_status":"CANDIDATES_ACQUIRED" if kept else state,"evidence_candidates":kept})
    return _apply_interval_budget(result)


def _apply_interval_budget(packages):
    """Share one interval budget across the queries without intersecting them."""
    queues = deque((package, deque(package["evidence_candidates"])) for package in packages if package["evidence_candidates"])
    for package, _ in queues:
        package["evidence_candidates"] = []
    interval_groups = []
    while queues:
        package, pending = queues.popleft()
        candidate = pending.popleft()
        interval = candidate["candidate_action_interval_sec"] or candidate["context_interval_sec"]
        shared = next((key for key, other in interval_groups
                       if temporal_overlap(interval, other)>=PROFILE["deduplication_tiou"]), None)
        if shared is None and len(interval_groups)<PROFILE["evidence_interval_budget"]:
            shared = stable_hash([package["sample_key"], package["arm"], interval])[:24]
            interval_groups.append((shared, interval))
        if shared is not None:
            package["evidence_candidates"].append({**candidate, "interval_group_id":shared,
                                                    "candidate_rank":len(package["evidence_candidates"])+1})
        if pending:
            queues.append((package, pending))
    for package in packages:
        if package["search_status"]=="CANDIDATES_ACQUIRED" and not package["evidence_candidates"]:
            package["search_status"] = "EVIDENCE_INTERVAL_BUDGET_EXHAUSTED"
    return packages


def search(inputs, snapshots, media, inventory, inference, budget, identity, *, replay, progress=False):
    coarse, fine, packages = [], [], []
    for ordinal, source in enumerate(inputs,1):
        key = source["sample_key"]
        m = media.get(key) if inventory[key]["status"]=="READY" else None
        for arm in ARMS:
            query, upstream = _queries(source,snapshots,arm)
            if not query or m is None:
                packages.extend(evidence_packages(source,arm,query,[],None,upstream,inventory[key]["status"]))
                continue
            frame_by_id = {r["frame_id"]:r for r in m["frames"]}
            traces = [_trace(source=source,arm=arm,phase="COARSE",window=w,frames=[frame_by_id[i] for i in w["frame_ids"]],
                             queries=query,identity=identity,inference=inference,budget=budget,replay=replay) for w in m["coarse_windows"]]
            coarse.extend(traces)
            local = []
            for w in select_windows(traces,query,PROFILE):
                fine_window = _fine(w,PROFILE,m)
                ff = window_frames(m["frames"],fine_window["start_sec"],fine_window["end_sec"],PROFILE["fine_frames"])
                local.append(_trace(source=source,arm=arm,phase="FINE",window=fine_window,frames=ff,queries=query,
                                    identity=identity,inference=inference,budget=budget,replay=replay))
            fine.extend(local)
            state = ("SEARCH_OUTPUT_FAILURE" if any(r["failure_reason"] for r in (*traces,*local)) else
                     "NO_FINE_CANDIDATE" if local else "NO_COARSE_CANDIDATE")
            packages.extend(evidence_packages(source,arm,query,local,m,upstream,state))
        if progress:
            print(canonical_json({"processed":ordinal,"sample_count":len(inputs),"new_calls":budget.new_calls,
                                  "cache_hits":budget.cache_hits}),flush=True)
    return {COARSE:coarse,FINE:fine,PACKAGES:packages}


def _load_inputs(freeze_dir,media_dir):
    media = verify(media_dir)
    base = Path(media_dir)
    binding = media["binding"]
    freeze,inputs,claims = scope_rows(freeze_dir,binding["scope"])
    if (media["format"]!=VERSION+"-media" or binding["metadata_only"] or binding["profile"]!=PROFILE
            or binding["stage2_freeze_sha256"]!=freeze["manifest_sha256"]):
        raise ValueError("TAL_STAGE3_REQUIRES_MATCHED_REAL_MEDIA_PREFLIGHT")
    plan = {r["sample_key"]:r for r in rows(base/"video_sampling_manifest.jsonl")}
    inventory = {r["sample_key"]:r for r in rows(base/"video_inventory.jsonl")}
    if set(inventory)!={r["sample_key"] for r in inputs}:
        raise ValueError("TAL_STAGE3_MEDIA_COHORT_MISMATCH")
    return freeze,media,inputs,claims,plan,inventory


def _summary(streams, budget, inventory, synthetic):
    costs = {}
    for arm in ARMS:
        both = [r for name in (COARSE,FINE) for r in streams[name] if r["arm"]==arm]
        entries = [r for r in both if r["call"]]
        frames = [f for r in entries for f in r["frame_ids"]]
        metadata = [r["call"]["generation_metadata"] for r in entries]
        tokens = {k:sum(m[k] for m in metadata) if all(type(m.get(k)) is int for m in metadata) else None
                  for k in ("visual_token_count","text_input_token_count","generated_token_count")}
        pkgs = [r for r in streams[PACKAGES] if r["arm"]==arm]
        costs[arm] = {"model_request_count":len(entries),"coarse_requests":sum(r["phase"]=="COARSE" for r in entries),
                      "fine_requests":sum(r["phase"]=="FINE" for r in entries),
                      "unique_frames_observed":len(set(frames)),"total_frame_presentations":len(frames),"tokens":tokens,
                      "recorded_inference_seconds":sum(r["call"]["recorded_latency_seconds"] for r in entries),
                      "failure_reason_counts":dict(Counter(r["failure_reason"] for r in both if r["failure_reason"])),
                      "candidate_evidence_count":sum(len(r["evidence_candidates"]) for r in pkgs),
                      "distinct_candidate_interval_groups":len({c["interval_group_id"] for r in pkgs for c in r["evidence_candidates"]}),
                      "package_status_counts":dict(Counter(r["search_status"] for r in pkgs))}
    return {"by_arm":costs,"usage":budget.snapshot(),"synthetic_test":synthetic,
            "materialized_videos":sum(r["status"]=="READY" for r in inventory.values()),
            "sample_count":len(inventory),"ranking_score_semantics":"UNCALIBRATED_SEARCH_SIGNAL",
            "localization_accuracy":"NOT_EVALUATED","future_temporal_evaluator_metrics":{
                k:"NOT_EVALUATED" for k in ("recall_at_k_tiou_0_3","recall_at_k_tiou_0_5","best_candidate_tiou",
                                          "multi_instance_recall","temporal_boundary_error","candidate_budget_sensitivity")}}


def run(*, freeze_dir,media_dir,config,cache_dir,output_dir,replay_of=None,smoke_evaluation=None,progress=False,_backend=None):
    frozen,media,inputs,claims,plan,inventory = _load_inputs(freeze_dir,media_dir)
    cfg = load_config(config)["backend"]
    prior = verify(replay_of) if replay_of else None
    synthetic = cfg["kind"]=="mock"
    if _backend is not None and (not synthetic or not _backend.synthetic or prior):
        raise ValueError("TAL_STAGE3_FIXTURE_BACKEND_FOR_TESTS_ONLY")
    if synthetic and not (_backend or prior and prior["synthetic_test"]):
        raise ValueError("TAL_STAGE3_FIXTURE_BACKEND_REQUIRED")
    original = read_json(Path(freeze_dir)/"stage2_freeze_manifest.json")
    if not synthetic and stable_hash(cfg)!=original["backend_config_sha256"]:
        raise ValueError("TAL_STAGE3_BACKBONE_CONFIG_DIFFERS_FROM_STAGE2")
    if not any(r["status"]=="READY" for r in inventory.values()):
        raise ValueError("NO_REAL_MEDIA_READY_FOR_TAL_STAGE3")
    profile_sha = stable_hash(PROFILE)
    code = Path(__file__).parent
    implementation = stable_hash({n:digest(code/n) for n in ("acquisition.py","media.py","freeze.py")})
    identity = {"stage2_freeze":frozen["manifest_sha256"],"media":media["manifest_sha256"],"profile":profile_sha,
                "implementation":implementation,"config":stable_hash(cfg),"prompt":stable_hash(SEARCH_PROMPT)}
    scope = media["binding"]["scope"]
    authorization = None
    if not synthetic and not prior and scope=="pilot":
        if not smoke_evaluation:
            raise ValueError("TAL_STAGE3_PILOT_REQUIRES_REAL_SMOKE_EVALUATION")
        smoke = verify(smoke_evaluation)
        report = read_json(Path(smoke_evaluation)/"stage3_evaluation.json")
        if (smoke["format"]!=VERSION+"-evaluation" or report["scope"]!="smoke" or report["synthetic_test"] is not False
                or report["engineering_gate"]!="PASS" or report["profile"]!=profile_sha
                or report["stage2_freeze"]!=frozen["manifest_sha256"] or report["config"]!=identity["config"]
                or report["implementation"]!=implementation):
            raise ValueError("TAL_STAGE3_SMOKE_GATE_OR_IDENTITY_MISMATCH")
        authorization = smoke["manifest_sha256"]
    if prior and (prior["format"]!=VERSION+"-run" or prior["identity"]!=identity or prior["mode"]!="run"
                  or prior["synthetic_test"] is not synthetic):
        raise ValueError("TAL_STAGE3_REPLAY_IDENTITY_MISMATCH")
    protected = [freeze_dir,media_dir,config,*[p for p in (replay_of,smoke_evaluation) if p]]
    if media["binding"]["frame_root"]:
        protected.append(media["binding"]["frame_root"])
    cache = Path(cache_dir).resolve()/VERSION/("fixture" if synthetic else "real")
    if any(cache.is_relative_to(Path(p).resolve()) or Path(p).resolve().is_relative_to(cache) for p in protected):
        raise ValueError("TAL_STAGE3_CACHE_OVERLAPS_INPUT")
    out = fresh_output(output_dir,cache,*protected)
    if prior and not cache.is_dir():
        raise ValueError("TAL_STAGE3_REPLAY_CACHE_MISSING")
    before = _cache_contents(cache) if prior else None
    engine = ReplayBackend(prior["backend_fingerprint"],cfg) if prior else VisualEnvelope(_backend or VisualMeasuredHF(cfg))
    fingerprint = engine.fingerprint()
    if not synthetic and fingerprint["inner"]["scientific_identity"]!=original["backbone"]["inner"]["scientific_identity"]:
        raise ValueError("TAL_STAGE3_CHECKPOINT_OR_PREPROCESSING_FINGERPRINT_MISMATCH")
    cap = sum((len(plan[k]["coarse_windows"])+PROFILE["fine_window_budget"])*len(ARMS)
              for k,r in inventory.items() if r["status"]=="READY")
    budget = Budget(cap)
    started = time.perf_counter()
    streams = search(inputs,claims,plan,inventory,CachedInference(engine,ArtifactStore(cache)),budget,identity,
                     replay=bool(prior),progress=progress)
    if verify(freeze_dir)!=frozen or verify(media_dir)!=media:
        raise ValueError("TAL_STAGE3_FROZEN_INPUT_CHANGED")
    if prior:
        for name,stream in streams.items():
            expected = (Path(replay_of)/name).read_bytes()
            if "".join(canonical_json(r)+"\n" for r in stream).encode()!=expected:
                raise ValueError("TAL_STAGE3_EXACT_REPLAY_MISMATCH:"+name)
        if budget.new_calls or before!=_cache_contents(cache) or verify(replay_of)!=prior:
            raise ValueError("TAL_STAGE3_REPLAY_MUTATION")
    summary = {**_summary(streams,budget,inventory,synthetic),"scope":scope,"mode":"replay" if prior else "run",
               "wall_seconds":time.perf_counter()-started,"model_calls_made":budget.new_calls,
               "cache_writes":0 if prior else None,"exact_replay":"PASS" if prior else None,**NO_EFFECTS}
    out.mkdir(parents=True)
    for name,stream in streams.items():
        write(out/name,stream,jsonl=True)
    write(out/COST,summary)
    seal(out,format=VERSION+"-run",mode=summary["mode"],identity=identity,backend_fingerprint=fingerprint,
         source_run_sha256=prior["manifest_sha256"] if prior else None,synthetic_test=synthetic,scope=scope,
         real_smoke_authorization=authorization)
    return summary
