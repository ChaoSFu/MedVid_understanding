"""Bind public video frames to named source time coordinates and acquisition windows."""

from collections import Counter
import math
from pathlib import Path, PurePosixPath
import re

from relive.claim_bank.data import load_runtime
from relive.claim_revalidation.offline import digest, read_json, write
from relive.hypothesis_graph.sources import rows
from relive.stage2_single_pass_v41.storage import seal, verify
from relive.stage2_target_aware_v42.sources import fresh_output
from relive.storage.artifacts import stable_hash
from relive.v2.video_index import FrameRootMapper, VideoIndexError, _frame_row

from .freeze import NO_EFFECTS, VERSION, scope_rows

PROFILE = {"coarse_seconds": 24, "overlap": .35, "maximum_windows": 8, "coarse_frames": 8,
           "fine_window_budget": 3, "fine_frames": 12, "fine_context_margin_sec": 3,
           "deduplication_tiou": .65, "fine_candidates_per_query": 2, "evidence_interval_budget": 6}
BANK_CLOCKS = {"NurViD": ("frames_2fps", 2), "AVOS": ("frames_15fps", 15),
               "CoPESD": ("high_light_images", 1), "CholecT50": ("videos", 1)}


def finite(value):
    if type(value) not in {float, int} or not math.isfinite(value):
        raise ValueError("INVALID_MEDIA_SECONDS")
    return float(value)


def native_map(public):
    dataset = public["data_source"]
    if dataset not in BANK_CLOCKS or public["dataset_name"] != dataset:
        raise ValueError("PUBLIC_SOURCE_PTS_OR_REGISTERED_FRAME_BANK_TIMEBASE_REQUIRED")
    prefix, rate = BANK_CLOCKS[dataset]
    files, indices, meta = public["video"], public["sampled_video_frames"], public["metadata"]
    if len(indices)!=len(files) or len(files)<2 or any(type(i) is not int or i<0 for i in indices):
        raise ValueError("SOURCE_FRAME_INDEX_MISSING")
    for name, index in zip(files,indices):
        path = PurePosixPath(name)
        if (not path.is_absolute() or ".." in path.parts or prefix not in path.parts
                or path.parent.name != meta.get("video_id") or not path.stem.isdecimal()
                or int(path.stem)!=index):
            raise ValueError("REGISTERED_FRAME_BANK_PATH_OR_REFERENCE_MISMATCH")
    if any(right<left or right==left and files[i]!=files[i+1]
           for i,(left,right) in enumerate(zip(indices,indices[1:]))) or indices[0]==indices[-1]:
        raise ValueError("SOURCE_FRAME_REFERENCE_ORDER_INVALID")
    span = (indices[-1]-indices[0])/rate
    try:
        provided_fps = float(meta["fps"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("PUBLIC_SAMPLING_FPS_MISSING") from exc
    if not math.isfinite(provided_fps) or provided_fps<=0:
        raise ValueError("PUBLIC_SAMPLING_FPS_INVALID")
    nominal_span = (len(files)-1)/provided_fps
    if abs(span-nominal_span)>max(4/provided_fps, .15*nominal_span):
        raise ValueError("REGISTERED_BANK_AND_PUBLIC_SAMPLE_SPACING_DISAGREE")
    times = [i/rate for i in indices]
    origin = "FRAME_BANK_INDEX_ZERO"
    return {"timestamp_domain":"DATASET_FRAME_BANK_SECONDS","timestamp_origin":origin,"frame_bank_rate_hz":rate,
            "original_video_pts_verified":False,"original_video_duration_sec":None,
            "source_frame_index_kind":"DATASET_FRAME_BANK_REFERENCE",
            "source_timebase":f"medvidu-{dataset}-{prefix}-v1","source_fps_kind":"PUBLISHED_OR_DECLARED_FRAME_BANK_RATE",
            "public_sample_fps":provided_fps,"frames":list(zip(indices,times,[None]*len(times)))}


def mapped_pts(public, supplied):
    fields = {"sample_key","public_record_sha256","original_video_sha256","original_video_duration_sec","frames"}
    if set(supplied)!=fields or supplied["public_record_sha256"]!=public["public_record_sha256"] or not re.fullmatch(
            r"[0-9a-f]{64}",supplied["original_video_sha256"]):
        raise ValueError("PUBLIC_PTS_MANIFEST_IDENTITY_MISMATCH")
    duration = finite(supplied["original_video_duration_sec"])
    source = supplied["frames"]
    if not isinstance(source,list) or len(source)!=len(public["video"]) or len(source)<2:
        raise ValueError("PUBLIC_PTS_FRAME_COUNT_MISMATCH")
    frames = []
    for name, r in zip(public["video"],source):
        if (set(r)!={"source_frame_reference","source_frame_index","presentation_timestamp_sec"}
                or r["source_frame_reference"]!=name or type(r["source_frame_index"]) is not int or r["source_frame_index"]<0):
            raise ValueError("PUBLIC_PTS_FRAME_BINDING_MISMATCH")
        ts = finite(r["presentation_timestamp_sec"])
        if not 0<=ts<=duration:
            raise ValueError("PUBLIC_PTS_OUTSIDE_SOURCE_DURATION")
        frames.append((r["source_frame_index"],ts,ts))
    if (frames[0][1]>=frames[-1][1] or any(b[1]<a[1] or b[0]<a[0] or (b[0]==a[0]) != (b[1]==a[1])
            for a,b in zip(frames,frames[1:]))):
        raise ValueError("PUBLIC_PTS_NONMONOTONIC_OR_INCONSISTENT")
    return {"timestamp_domain":"SOURCE_VIDEO_PTS_SECONDS","timestamp_origin":"SOURCE_VIDEO",
            "original_video_duration_sec":duration,"original_video_sha256":supplied["original_video_sha256"],
            "original_video_pts_verified":False,"original_video_pts_provided":True,"frame_bank_rate_hz":None,
            "source_timebase":"EXPLICIT_PUBLIC_PER_FRAME_PTS_V1","source_fps_kind":"EXPLICIT_PTS_NOT_FPS",
            "source_frame_index_kind":"SOURCE_MEDIA_INDEX_FROM_PUBLIC_PTS_MANIFEST",
            "frames":frames}


def window_frames(frames, start, end, cap):
    seen, eligible = set(), []
    for row in frames:
        if start<=row["timestamp_sec"]<=end and row["source_frame_reference"] not in seen:
            seen.add(row["source_frame_reference"])
            eligible.append(row)
    if len(eligible)<=cap:
        return eligible
    return [eligible[round(i*(len(eligible)-1)/(cap-1))] for i in range(cap)]


def coarse_windows(key, frames, profile):
    a,b = frames[0]["timestamp_sec"],frames[-1]["timestamp_sec"]
    d = b-a
    cap, overlap = profile["maximum_windows"], profile["overlap"]
    width = min(d,max(profile["coarse_seconds"],d/(1+(cap-1)*(1-overlap))))
    count = min(cap, 1+math.ceil(max(0,d-width)/(width*(1-overlap))-1e-10))
    windows = []
    for j in range(count):
        start = a if count==1 else a+(d-width)*j/(count-1)
        end = b if j==count-1 else start+width
        sample = window_frames(frames,start,end,profile["coarse_frames"])
        label = stable_hash([key,"COARSE",start,end,profile])[:24]
        windows.append({"window_id":label,"start_sec":start,"end_sec":end,"frame_ids":[r["frame_id"] for r in sample]})
    return windows


def media(*, freeze_dir, runtime, scope, output_dir, frame_root=None, source_prefix="/root/data",
          timestamp_manifest=None, metadata_only=False):
    freeze,_inputs,_ = scope_rows(freeze_dir,scope)
    root = Path(freeze_dir)
    info = read_json(root/"stage2_freeze_manifest.json")
    runtime_sha = digest(Path(runtime))
    public = {r["sample_key"]:r for r in load_runtime(runtime)}
    timestamp_sha = digest(Path(timestamp_manifest)) if timestamp_manifest else None
    timestamps = rows(timestamp_manifest) if timestamp_manifest else []
    timestamp_index = {r["sample_key"]:r for r in timestamps}
    if len(timestamp_index)!=len(timestamps):
        raise ValueError("PUBLIC_PTS_DUPLICATE_SAMPLE_KEY")
    if not metadata_only and not frame_root:
        raise ValueError("FRAME_ROOT_REQUIRED_FOR_REAL_MEDIA_PREFLIGHT")
    mapper = None if metadata_only else FrameRootMapper.create(source_prefix,Path(frame_root))
    protected = [freeze_dir,runtime]+([frame_root] if frame_root else [])+([timestamp_manifest] if timestamp_manifest else [])
    out = fresh_output(output_dir,*protected)
    inventory, plan = [], []
    for row in _inputs:
        r = public[row["sample_key"]]
        if (info["dataset_sha256"]!=r["dataset_sha256"] or row["source_record_index"]!=r["source_record_index"]
                or row["question"]!=r["question"] or r["qa_type"]!="tal"):
            raise ValueError("TAL_VIDEO_AND_FROZEN_QUESTION_MISMATCH")
        base = {k:r[k] for k in ("sample_key","source_record_index","data_source","dataset_sha256","public_record_sha256")}
        record = {**base,"public_frame_count":len(r["video"]),"video_id":r["metadata"].get("video_id"),
                  "full_scope":"ENTIRE_PUBLIC_INPUT_VIDEO_SPAN","status":"UNRESOLVED_TIMEBASE"}
        try:
            timebase = mapped_pts(r,timestamp_index[r["sample_key"]]) if r["sample_key"] in timestamp_index else native_map(r)
            bound = timebase.pop("frames")
            record.update(timebase, span_sec=bound[-1][1]-bound[0][1],
                          presented_interval_sec=[bound[0][1],bound[-1][1]], source_frame_indices=[bound[0][0],bound[-1][0]])
        except ValueError as exc:
            record["failure_reason"] = str(exc)
            inventory.append(record)
            continue
        record["status"] = "PATHS_AND_TIMELINE_AUDITED" if metadata_only else "READY"
        record["source_references_sha256"] = stable_hash(r["video"])
        if not metadata_only:
            frames, cached = [], {}
            try:
                for order,(file,(source_index,stamp,pts)) in enumerate(zip(r["video"],bound)):
                    if file not in cached:
                        cached[file] = _frame_row(order,file,mapper)
                    image = cached[file]
                    frame_id = stable_hash([r["sample_key"],order,file,image["frame_sha256"]])[:24]
                    frames.append({**image,"frame_order":order,"source_frame_index":source_index,"frame_id":frame_id,
                                   "timestamp_sec":stamp,"presentation_timestamp_sec":pts,
                                   "source_frame_index_kind":record["source_frame_index_kind"]})
            except (VideoIndexError, OSError, ValueError) as exc:
                record.update(status="MISSING_OR_BAD_FRAMES",failure_reason=str(exc))
            else:
                windows = coarse_windows(r["sample_key"],frames,PROFILE)
                if not any(len(w["frame_ids"])>=2 for w in windows):
                    record.update(status="INSUFFICIENT_ORDERED_FRAMES",failure_reason="NO_WINDOW_WITH_TWO_DISTINCT_FRAMES")
                record["frame_fingerprints_sha256"] = stable_hash([f["frame_sha256"] for f in frames])
                record["resolutions"] = [list(d) for d in sorted({(f["width"],f["height"]) for f in frames})]
                plan.append({**base,"frames":frames,"coarse_windows":windows,"timestamp_domain":record["timestamp_domain"],
                             "source_timebase":record["source_timebase"],"presented_interval_sec":record["presented_interval_sec"]})
        inventory.append(record)
    if (verify(freeze_dir)!=freeze or digest(Path(runtime))!=runtime_sha
            or (timestamp_manifest and digest(Path(timestamp_manifest))!=timestamp_sha)):
        raise ValueError("FROZEN_MEDIA_INPUT_CHANGED")
    report = {"format":VERSION+"-media","scope":scope,"metadata_only":metadata_only,"video_count":len(inventory),
              "status_counts":dict(Counter(r["status"] for r in inventory)),"runtime_sha256":runtime_sha,
              "timestamp_manifest_sha256":timestamp_sha,
              "stage2_freeze_sha256":freeze["manifest_sha256"],"profile":PROFILE,"frame_root":str(mapper.resolved_root) if mapper else None,"model_calls_made":0,**NO_EFFECTS}
    out.mkdir(parents=True)
    write(out/"video_inventory.jsonl",inventory,jsonl=True)
    write(out/"video_sampling_manifest.jsonl",plan,jsonl=True)
    write(out/"media_summary.json",report)
    write(out/"stage3_experiment_config.yaml",{"version":VERSION,**PROFILE})
    seal(out,format=VERSION+"-media",binding=report)
    return report
