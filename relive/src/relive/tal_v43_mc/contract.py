"""Use the original T3 prompt as MC0 and keep its JSON parser on every arm."""

from collections import Counter
from pathlib import Path
import re

from relive.claim_revalidation.offline import digest
from relive.config import load_config
from relive.hypothesis_graph.sources import rows
from relive.stage2_single_pass_v41.storage import verify
from relive.storage.artifacts import canonical_json, stable_hash
from relive.tal_v43 import contract as legacy
from relive.tal_v43 import runner as legacy_run
from relive.tal_v43_plain import RUN as PLAIN_RUN

from . import VERSION


ARMS = {"MC0": "T3", "MC1": "T3", "MC2": "T4", "MC3": "T5"}
PROMPT = Path(__file__).resolve().parents[1] / "prompts/tal_v43_multi_claim.txt"
CONFIG_SHA256 = "4408e5b2d6d16253a9c6dd535b7f6c8ded195e93a37d0565028ba0048dd84f20"
COUNT = r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|several|multiple)"
ACTUAL_COUNT = re.compile(r"\b(?:the|this|target)\s+(?:target\s+)?(?:action|event)\s+"
                          r"(?:occurs?|happens?|is performed)\s+(?:once|twice|thrice|" + COUNT + r"\s+times)\b|"
                          r"\b" + COUNT + r"\s+(?:occurrences|instances)\s+of\s+(?:this|the)\s+(?:target\s+)?(?:action|event)\b", re.I)
CLIP_FACT = re.compile(r"\b(?:this|the (?:current|provided|supplied))\s+(?:video|clip|footage|recording)\s+"
                       r"(?:contains?|records?|captured|has captured)\b", re.I)


def protocol():
    spec = {"format": VERSION, "arms": ARMS, "legacy_protocol_sha256": legacy.protocol()["protocol_sha256"],
            "multi_claim_prompt_sha256": digest(PROMPT), "json_rendering": legacy.RENDER["JSON"],
            "truth_status": "UNVERIFIED", "decoder": "FROZEN_GREEDY_ORDINARY_GENERATION",
            "retry_calls": 0, "repair_calls": 0, "critic_calls": 0,
            "common_structural_checks": ["LEGACY_V43", "EXPLICIT_CLIP_FACT_OR_ACTUAL_EVENT_COUNT"],
            "missing_optional_context": "REUSE_IDENTICAL_MC1_REQUEST"}
    return {**spec, "protocol_sha256": stable_hash(spec)}


def request(row, arm, identity):
    old_arm = ARMS[arm]
    payload = legacy.model_input(row, old_arm)
    if arm == "MC0":
        prompt = legacy.request(row, old_arm, {})["prompt"]
    else:
        prompt = (PROMPT.read_text(encoding="utf-8").strip() + "\n\n" + legacy.RENDER["JSON"]
                  + "\n\n" + legacy.BOUNDARY + canonical_json(payload))
    # Both the model request and cache identity agree when optional context is empty.
    return {"stage": "tal_v43_multi_claim", "prompt_version": VERSION, "prompt": prompt,
            "image_paths": [], "frame_ids": [], "context": {"task": "tal"},
            "planning_binding": {**identity, "sample_key": row["sample_key"], "target_id": row["target_id"],
                                 "model_input_sha256": stable_hash(payload)}}


def parse_result(row, arm, call):
    result = legacy_run._parse_row(row, ARMS[arm], call)
    rejected = set()
    for pos, candidate in enumerate(result["candidates"], 1):
        claim_id = f'{row["target_id"]}_C{pos:02}'
        candidate.update(claim_id=claim_id, target_id=row["target_id"], status="UNVERIFIED")
        text = candidate["predicate"]
        issue = "ACTUAL_EVENT_OCCURRENCE_COUNT" if ACTUAL_COUNT.search(text) else (
            "ASSERTED_VIDEO_OBSERVATION_OR_VERDICT" if CLIP_FACT.search(text) else None)
        if issue:
            candidate["structural_errors"] = list(dict.fromkeys([*candidate["structural_errors"], issue]))
            rejected.add(claim_id)
    if rejected and result["status"] == "STRUCTURALLY_VALID":
        result["claims"] = [claim for claim in result["claims"] if claim["claim_id"] not in rejected]
        if not result["claims"]:
            result["status"] = "ALL_CANDIDATES_REJECTED"
    return result


def _historical_counts(directory):
    root = Path(directory)
    manifest = verify(root)
    if (manifest["format"] not in {legacy_run.RUN, PLAIN_RUN} or manifest["execution_mode"] != "run"
            or manifest["synthetic_test"] is not False):
        raise ValueError("MC_ROOT_CAUSE_REQUIRES_REAL_HISTORICAL_TAL_RUN")
    result = {(r["arm"], r["sample_key"], r["target_id"]): r for r in rows(root / legacy_run.TARGETS)}
    counts = {}
    for raw in rows(root / legacy_run.RAW):
        target = result[(raw["arm"], raw["sample_key"], raw["target_id"])]
        call = raw["call"]
        native = call["generation_metadata"]
        at_limit = native.get("reached_max_new_tokens") is True or native.get("finish_reason") == "MAX_NEW_TOKENS"
        parsed = legacy.explain(call["raw_response"], target["output_mode"], execution_status=call["execution_status"],
                                failure_reason=call["failure_reason"], truncated=at_limit)
        if target["response_sha256"] != stable_hash(call["raw_response"]) or any(
                target[k] != parsed[k] for k in ("candidates", "status", "raw_candidate_count")):
            raise ValueError("MC_HISTORICAL_RESPONSE_BINDING_MISMATCH")
        group = counts.setdefault(raw["arm"], Counter())
        seen, admitted = parsed["raw_candidate_count"], len(target["claims"])
        group.update({"responses": 1, "single_before_gate": seen == 1, "multiple_before_gate": seen is not None and seen > 1,
                      "single_after_gate": admitted == 1, "multiple_reduced_to_one": seen is not None and seen > 1 and admitted == 1,
                      "reached_token_limit": at_limit, "stopping_metadata_available": bool(native.get("finish_reason"))})
        group["finish:" + (native.get("finish_reason") or "UNKNOWN")] += 1
    return {"run_sha256": manifest["manifest_sha256"], "by_arm": {arm: dict(group) for arm, group in counts.items()}}


def audit(config, historical_runs=()):
    cfg = load_config(config)["backend"]
    # This fixture tests preservation by the original parser and structural gate.
    probe = [f"Marker {index} changes its orientation." for index in range(1, 7)]
    raw = canonical_json({"claims": [{"predicate": text} for text in probe]})
    parsed = legacy.explain(raw, "JSON", execution_status="OK")
    kept = [r["predicate"] for r in parsed["candidates"] if not r["structural_errors"]]
    if kept != probe or parsed["status"] != "STRUCTURALLY_VALID":
        raise ValueError("MC_LEGACY_MULTI_CLAIM_PROBE_FAILED")
    return {"format": VERSION + "-root-cause-audit", "legacy_prompt_sha256": digest(legacy.PROMPT),
            "legacy_prompt_single_claim_instruction": "Use one hypothesis when it suffices.",
            "legacy_json_array_has_fixed_maximum": False, "legacy_constrained_decoder_used": False,
            "parser_and_structural_gate_probe": {"submitted": len(probe), "retained": len(kept)},
            "configured_max_new_tokens": cfg.get("generation", {}).get("max_new_tokens"),
            "backend_config_sha256": stable_hash(cfg), "one_claim_encouragement_present": True,
            "historical_stopping_metadata": [_historical_counts(path) for path in historical_runs],
            "causal_prompt_effect": "REQUIRES_PAIRED_GENERATION", "model_calls_made": 0}
