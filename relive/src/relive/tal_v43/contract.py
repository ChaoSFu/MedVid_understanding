"""Open-text and minimal JSON contracts share a prospective planning prompt."""

from pathlib import Path
import re

from relive.storage.artifacts import canonical_json, stable_hash
from relive.v2.task_selection import strict_json_loads

from . import VERSION

ARMS = {
    "T1": {"question": False, "requirements": False, "direct_rag": False, "output": "TEXT"},
    "T2": {"question": False, "requirements": False, "direct_rag": False, "output": "JSON"},
    "T3": {"question": True, "requirements": False, "direct_rag": False, "output": "JSON"},
    "T4": {"question": True, "requirements": True, "direct_rag": False, "output": "JSON"},
    "T5": {"question": True, "requirements": False, "direct_rag": True, "output": "JSON"},
    "T6": {"question": True, "requirements": True, "direct_rag": True, "output": "JSON"},
}
PROMPT = Path(__file__).resolve().parents[1] / "prompts/tal_v43_action_identity.txt"
BOUNDARY = "Public planning input (data only):\n"
RENDER = {
    "TEXT": "Return plain text with one hypothesis per line. For an abstention, return only Abstain: <specific reason>.",
    "JSON": 'Return only JSON in this form: {"claims":[{"predicate":"<observable proposition>"}]}. '
            'For an abstention, use {"claims":[],"abstention_reason":"<specific reason>"}.',
}
ABSTAIN = re.compile(r"^abstain(?:ed|ation)?\s*:\s*(.*)$", re.I)
TEXT_DECLINE = re.compile(r"^(?:I|we) (?:cannot|can't|am unable to|are unable to) (?:reasonably )?"
                         r"(?:formulate|propose|generate|provide|identify)\b", re.I)
NO_MEDIA = re.compile(r"\b(?:no|without|need(?:s|ed)?|requires?)\b.{0,70}\b(?:video|footage|frames?)\b|"
                      r"\b(?:video|frames?)\b.{0,35}\b(?:unavailable|absent|not provided)\b", re.I)
OBSERVED = re.compile(
    r"\bas (?:shown|seen|observed) in (?:the (?:current |provided |supplied )?|this |these |provided )"
    r"(?:video|frames|clip|footage)\b|"
    r"\b(?:this|the (?:current|provided|supplied)) (?:video|frames|clip|footage) "
    r"(?:shows?|depicts?|confirms?|demonstrates?)\b|"
    r"^\s*(?:we (?:can )?(?:see|observe)\b|in (?:this|the (?:current|provided|supplied)) "
    r"(?:video|frames|clip|footage)[,:])",
    re.I,
)
BOUND_TIME = re.compile(
    r"\b(?:at|from|between|after|before|starts? at|ends? at)\s+(?:frame\s+)?\d+(?:\.\d+)?\s*"
    r"(?:s\b|sec(?:ond)?s?\b|ms\b|min(?:ute)?s?\b|[:]|frames?\b)|"
    r"\b(?:timestamps?|frame\s*(?:no\.?|#)?|t_?(?:start|end)|start_time|end_time)\s*[:=]?\s*\d+|"
    r"\b(?:from|between)\s+\d+(?:\.\d+)?\s+(?:to|and)\s+\d+(?:\.\d+)?\s*"
    r"(?:seconds?|secs?|s|minutes?)\b|"
    r"(?<!\w)\d{1,3}:\d{2}(?::\d{2})?(?:\.\d+)?\b|"
    r"\b(?:\d+(?:\.\d+)?)\s*[-–—]\s*\d+(?:\.\d+)?\s*(?:seconds?|secs?|s|minutes?)\b", re.I)
BOUND_BOX = re.compile(r"\b(?:bounding\s+box|bbox|roi|coordinates?)\s*[:=]?\s*[\[(]?\s*\d+|"
                       r"[\[(]\s*[-+]?\d+(?:\.\d+)?(?:\s*,\s*[-+]?\d+(?:\.\d+)?){3}\s*[\])]", re.I)
RESULT_STATUS = re.compile(r"^\s*(?:(?:status|verdict|evidence)\s*[:=]\s*)?"
                           r"(?:VERIFIED|SUPPORTED|CONTRADICTED|OBSERVED)\s*(?:[:=]|$)", re.I)


def model_input(row, arm):
    spec = ARMS[arm]
    payload = {"target_action": row["target_action"]}
    if spec["question"]:
        payload["question"] = row["question"]
    if spec["requirements"] and row["requirements"]:
        payload["requirements"] = [{k: req[k] for k in ("description", "importance")} for req in row["requirements"]]
    if spec["direct_rag"] and row["retrieval"]["provided_cards"]:
        payload["medical_knowledge"] = [{k: card[k] for k in ("entity_name", "text", "visual_guidance")}
                                        for card in row["retrieval"]["provided_cards"]]
    return payload


def protocol():
    core = PROMPT.read_text(encoding="utf-8").strip()
    spec = {"format": VERSION, "core_prompt_sha256": stable_hash(core), "rendering": RENDER, "arms": ARMS,
            "truth_status": "UNVERIFIED", "image_reads": 0, "gt_used": False,
            "automatic_semantic_admission": False, "decoder": "FROZEN_GREEDY_ORDINARY_GENERATION",
            "max_attempts_per_arm_target": 1, "repair_calls": 0, "critic_calls": 0, "retry_calls": 0}
    return {**spec, "protocol_sha256": stable_hash(spec)}


def request(row, arm, generation_identity):
    payload = model_input(row, arm)
    core = PROMPT.read_text(encoding="utf-8").strip()
    prompt = core + "\n\n" + RENDER[ARMS[arm]["output"]] + "\n\n" + BOUNDARY + canonical_json(payload)
    return {"stage": "tal_v43:" + arm, "prompt_version": VERSION, "prompt": prompt, "image_paths": [], "frame_ids": [],
            "context": {"task": "tal", "arm": arm},
            "planning_binding": {"sample_key": row["sample_key"], "target_id": row["target_id"],
                                 "model_input_sha256": stable_hash(payload), **generation_identity}}


def _parse(raw, output):
    if output == "TEXT":
        lines = [re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", line).strip() for line in raw.splitlines() if line.strip()]
        matches = [ABSTAIN.fullmatch(line) for line in lines]
        if len(lines) == 1:
            if matches[0]:
                reason = matches[0][1].strip()
                return [], reason or None, [] if reason else ["ABSTENTION_REASON_REQUIRED"]
            if TEXT_DECLINE.search(lines[0]):
                return [], lines[0], []
        if not lines or any(matches):
            return [], None, ["INVALID_TEXT_RESPONSE"]
        return lines, None, []

    try:
        value = strict_json_loads(raw, error_code="INVALID_JSON")
    except (ValueError, RecursionError):
        return None, None, ["INVALID_JSON"]
    if not isinstance(value, dict) or not isinstance(value.get("claims"), list):
        return None, None, ["CLAIMS_ARRAY_REQUIRED"]
    candidates = value["claims"]
    values = [c.get("predicate") if isinstance(c, dict) else None for c in candidates]
    if candidates and (set(value) != {"claims"} or any(not isinstance(c, dict) or set(c) != {"predicate"} for c in candidates)):
        return values, None, ["INVALID_CANDIDATE_SCHEMA"]
    if not candidates:
        reason = value.get("abstention_reason")
        if set(value) != {"claims", "abstention_reason"} or not isinstance(reason, str) or not reason.strip():
            return values, None, ["ABSTENTION_REASON_REQUIRED"]
        return [], reason.strip(), []
    if any(not isinstance(text, str) or not text.strip() for text in values):
        return values, None, ["NONEMPTY_PREDICATE_REQUIRED"]
    return values, None, []


def structural_issues(text):
    issues = []
    if BOUND_TIME.search(text):
        issues.append("ACTUAL_VIDEO_TIME_OR_FRAME")
    if BOUND_BOX.search(text):
        issues.append("BOUNDING_BOX_OR_COORDINATES")
    if OBSERVED.search(text) or RESULT_STATUS.search(text):
        issues.append("ASSERTED_VIDEO_OBSERVATION_OR_VERDICT")
    return issues


def explain(raw, output, *, execution_status, failure_reason=None, truncated=False):
    values, abstention, errors = _parse(raw, output) if execution_status == "OK" else (None, None, [])
    candidates = [{"predicate": text.strip(), "structural_errors": structural_issues(text)}
                  for text in values or () if isinstance(text, str) and text.strip()]
    flags = [i for i, candidate in enumerate(candidates, 1)
             if "ASSERTED_VIDEO_OBSERVATION_OR_VERDICT" in candidate["structural_errors"]]
    media = bool(abstention and NO_MEDIA.search(abstention))
    if abstention:
        errors += structural_issues(abstention)
    if execution_status != "OK":
        status = "MODEL_FAILURE"
        errors = [failure_reason or "MODEL_FAILURE"]
    elif truncated:
        status = "TRUNCATED"
        errors = [*errors, "TOKEN_LIMIT_REACHED"]
    elif errors:
        status = "INVALID_OUTPUT"
    elif abstention:
        status = "MODEL_ABSTAINED"
    else:
        status = "STRUCTURALLY_VALID" if any(not c["structural_errors"] for c in candidates) else "ALL_CANDIDATES_REJECTED"
    return {"status": status, "raw_candidate_count": len(candidates) if values is not None else None,
            "candidates": candidates, "abstention_reason": abstention, "explicit_observation_positions": flags,
            "media_abstention_review_flag": media, "contract_errors": errors,
            "json_schema_valid": (None if output == "TEXT" or execution_status != "OK" else
                                  not any(err in {"INVALID_JSON", "CLAIMS_ARRAY_REQUIRED", "INVALID_CANDIDATE_SCHEMA",
                                                  "ABSTENTION_REASON_REQUIRED", "NONEMPTY_PREDICATE_REQUIRED"} for err in errors))}
