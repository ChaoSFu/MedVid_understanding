"""Freeze exact historical TAL claims and independently bind the pilot membership."""

from pathlib import Path
import re

from relive.claim_revalidation.offline import digest, read_json, write
from relive.hypothesis_graph.sources import rows
from relive.stage2_single_pass_v41.storage import seal, verify
from relive.stage2_target_aware_v42.sources import fresh_output
from relive.storage.artifacts import stable_hash
from relive.tal_v43_mc.workflow import load_pair as load_mc
from relive.tal_v44.experiment import PUBLIC_FIELDS, load_pair

VERSION = "relive-tal-stage3-evidence-v1"
ARMS = {"EA0": None, "EA1": "MC0", "EA2": "MC2", "EA3": "SG1"}
NORMAL = {283, 895, 1016, 1297, 266, 1343}
DIAGNOSTIC = {71, 1199, 829, 1014, 1315}
SMOKE = {266, 829}
NO_EFFECTS = {"gt_used": False, "new_verified_count": 0, "critic_calls": 0, "repair_calls": 0,
              "adaptation_calls": 0, "stage4_calls": 0, "certificate_writes": 0}


def freeze(*, v44_root, mc_root, selection, output_dir):
    root, old_root = Path(v44_root), Path(mc_root)
    v44, live, replay, inputs, results, raw, _ = load_pair(root/"inputs", root/"tal30_run", root/"tal30_replay")
    mc, mc_live, mc_replay, old_inputs, old_results, old_raw, _ = load_mc(
        old_root/"tal30_inputs", old_root/"tal30_run", old_root/"tal30_replay")
    hashes = {"experiment": mc["manifest_sha256"], "run": mc_live["manifest_sha256"], "replay": mc_replay["manifest_sha256"]}
    if (any(v44["binding"]["historical_"+name+"_sha256"] != sha for name, sha in hashes.items())
            or inputs != [{k:r[k] for k in PUBLIC_FIELDS} for r in old_inputs]
            or len(inputs) != 30 or live["scope"] != "tal30"):
        raise ValueError("TAL_STAGE2_HISTORICAL_CONTROL_IDENTITY_MISMATCH")
    arm_set = set(ARMS.values()) - {None}
    accepted = [r for r in old_results if r["arm"]=="MC0"] + [r for r in results if r["arm"] in {"MC2","SG1"}]
    traces = [r for r in old_raw if r["arm"]=="MC0"] + [r for r in raw if r["arm"] in {"MC2","SG1"}]
    source_keys = [(r["sample_key"],r["arm"]) for r in accepted]
    expected = {(r["sample_key"],arm) for r in inputs for arm in arm_set}
    if len(source_keys)!=len(expected) or set(source_keys)!=expected:
        raise ValueError("TAL_STAGE2_FREEZE_MISSING_OR_DUPLICATE_ARM")
    index = {r["source_record_index"]:r for r in inputs}
    picked = read_json(selection)
    if (picked["chosen_arm"]!="SG1" or picked["run_manifest_sha256"]!=live["manifest_sha256"]
            or picked["cohort_sha256"]!=v44["binding"]["source_cohort_sha256"]):
        raise ValueError("TAL_PILOT_SELECTION_NOT_BOUND_TO_REAL_RUN")
    membership = []
    for field, required, role in (("engineering_samples", NORMAL, "ENGINEERING"), ("diagnostic_samples", DIAGNOSTIC, "DIAGNOSTIC")):
        group = picked[field]
        if len(group)!=len(required) or {r["source_record_index"] for r in group}!=required:
            raise ValueError("TAL_PILOT_SELECTION_MISSING_FIXED_CASE")
        for item in group:
            source = index[item["source_record_index"]]
            names = ("sample_key","source_record_index","target_id","target_action")
            if any(item[k]!=source[k] for k in names):
                raise ValueError("TAL_PILOT_SELECTION_SOURCE_MISMATCH")
            membership.append({**{k:source[k] for k in names}, "role": role})
    for r in accepted:
        if any(c["target_id"]!=r["target_id"] or c["status"]!="UNVERIFIED" for c in r["claims"]):
            raise ValueError("TAL_STAGE2_INVALID_CLAIM_TO_TARGET")
    dataset_hashes = {re.fullmatch(r"medvidu-([0-9a-f]{64})-\d+",r["sample_key"])[1] for r in inputs}
    if len(dataset_hashes)!=1:
        raise ValueError("TAL_STAGE2_MIXED_DATASET")
    out = fresh_output(output_dir, v44_root, mc_root, selection)
    out.mkdir(parents=True)
    write(out/"frozen_tal_inputs.jsonl",inputs,jsonl=True)
    write(out/"frozen_stage2_claim_sets.jsonl",accepted,jsonl=True)
    write(out/"frozen_stage2_raw_requests.jsonl",traces,jsonl=True)
    # Only case membership crosses the independent-review boundary.
    write(out/"pilot_membership.jsonl",sorted(membership,key=lambda r:r["source_record_index"]),jsonl=True)
    info = {"format":VERSION+"-stage2-freeze","status":"FROZEN","dataset_sha256":dataset_hashes.pop(),
            "target_count":30,"arm_target_rows":len(accepted),"source_mc":hashes,
            "source_sg1":{"experiment":v44["manifest_sha256"],"run":live["manifest_sha256"],"replay":replay["manifest_sha256"]},
            "source_cohort_sha256":v44["binding"]["source_cohort_sha256"], "source_stage1_sha256":v44["binding"]["stage1_bank_sha256"],
            "source_stage1_manifest_sha256":v44["binding"]["stage1_bank_manifest_sha256"],
            "source_sg1_protocol":read_json(root/"inputs/protocol.json"),"selection_sha256":digest(selection),
            "backbone":live["backend_fingerprint"],"backend_config_sha256":live["identity"]["backend_config_sha256"],
            "review_used_for_inference":False, "model_calls_made":0, **NO_EFFECTS}
    info["contents_sha256"] = {p.name:digest(p) for p in sorted(out.glob("*.jsonl"))}
    write(out/"stage2_freeze_manifest.json",info)
    seal(out,format=VERSION+"-stage2-freeze")
    return info


def scope_rows(freeze_dir, scope):
    manifest = verify(freeze_dir)
    if manifest["format"]!=VERSION+"-stage2-freeze" or scope not in {"smoke","pilot"}:
        raise ValueError("TAL_STAGE2_FROZEN_INPUT_REQUIRED")
    base = Path(freeze_dir)
    membership = rows(base/"pilot_membership.jsonl")
    expected = SMOKE if scope=="smoke" else NORMAL|DIAGNOSTIC
    picked = {r["sample_key"]:r for r in membership if r["source_record_index"] in expected}
    inputs = [r for r in rows(base/"frozen_tal_inputs.jsonl") if r["sample_key"] in picked]
    if len(picked)!=len(inputs) or {r["source_record_index"] for r in inputs}!=expected:
        raise ValueError("TAL_PILOT_COHORT_INCOMPLETE")
    results = rows(base/"frozen_stage2_claim_sets.jsonl")
    claims = {(r["sample_key"],r["arm"]):r for r in results}
    for r in inputs:
        if stable_hash(r["question"])!=r["question_sha256"]:
            raise ValueError("TAL_FROZEN_QUESTION_MISMATCH")
        for arm in ARMS.values():
            if arm is not None and (r["sample_key"],arm) not in claims:
                raise ValueError("TAL_FROZEN_CLAIM_SET_INCOMPLETE")
    return manifest, inputs, claims
