"""Map an acquired temporal candidate to the existing V2 hypothesis contract."""

from collections import defaultdict

from relive.storage.artifacts import stable_hash
from relive.v2.temporal_search_plan import validate_hypothesis_claim


def as_v2_hypothesis(package, candidate, *, requirement_id, clip_origin_sec):
    """Keep an explicit external requirement binding and the original evidence provenance."""
    if package["status"]!="UNVERIFIED" or candidate["status"]!="UNVERIFIED" or not requirement_id:
        raise ValueError("CANDIDATE_WITH_EXPLICIT_REQUIREMENT_BINDING_REQUIRED")
    interval = candidate["candidate_action_interval_sec"]
    if interval is None:
        raise ValueError("CANDIDATE_ACTION_INTERVAL_REQUIRED_FOR_V2")
    start,end = [t-clip_origin_sec for t in interval]
    if start<0 or end<=start:
        raise ValueError("CLIP_LOCAL_ACTION_COORDINATE_INVALID")
    value = {"hypothesis_id":stable_hash([package["sample_key"],requirement_id,candidate["evidence_id"]])[:24],
             "requirement_id":requirement_id,"parent_claim_id":None,"claim_role":"TARGET_HYPOTHESIS",
             "target_event":package["target_action"],"polarity":"POSITIVE",
             "candidate_interval":{"start_seconds":start,"end_seconds":end,"timestamp_domain":"CLIP_LOCAL"},
             "generation_source":"TAL_STAGE3_CLAIM_GUIDED_ACQUISITION","status":"CANDIDATE_UNVERIFIED",
             "supporting_window_ids":[candidate["window_id"]],"retrieval_rank":candidate["candidate_rank"],
             "provenance":{"evidence_id":candidate["evidence_id"],"claim_id":package["claim_id"],
                          "source_timebase":package["source_timebase"],"source_interval_sec":interval,
                          "frame_ids":[f["frame_id"] for f in candidate["frame_references"]]}}
    validate_hypothesis_claim(value)
    return value




def localization_inputs(packages):
    """Serialize frozen ranked action alternatives for a later isolated scorer."""
    grouped = defaultdict(list)
    for package in packages:
        grouped[(package["sample_key"],package["arm"])].append(package)
    output = []
    for (sample,arm), group in grouped.items():
        source = group[0]
        flat = [c for p in group for c in p["evidence_candidates"] if c["candidate_action_interval_sec"] is not None]
        selected = {}
        for c in sorted(flat,key=lambda x:(-x["search_score"],x["candidate_action_interval_sec"],x["evidence_id"])):
            selected.setdefault(c["interval_group_id"],c)
        output.append({"sample_key":sample,"arm":arm,"target_id":source["target_id"],
                       "timestamp_domain":source["timestamp_domain"],"statuses":sorted({p["search_status"] for p in group}),
                       "candidates":[{"evidence_id":c["evidence_id"],"rank":i,
                                      "candidate_action_interval_sec":c["candidate_action_interval_sec"]}
                                     for i,c in enumerate(selected.values(),1)],"evaluation_status":"NOT_EVALUATED"})
    return output
