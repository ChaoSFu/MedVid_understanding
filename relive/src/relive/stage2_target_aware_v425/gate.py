"""Keep the inherited gate, with one evidence-backed correction for E4 and E5."""

import re

from relive.stage2_lite_ablation.gate import canonical_text
from relive.stage2_target_aware_v42.contract import claim_limit
from relive.stage2_target_aware_v42.targets import COMPLETE
from relive.stage2_target_aware_v422.gate import TECHNICAL_FAILURES

EXCLUSION = "UNREQUESTED_EXCLUSION_REVIEW"
STABILITY_TARGET = re.compile(
    r"\b(?:stabili[sz]\w*|keep\w* .{1,55} steady|maintain\w* (?:the )?(?:relative )?position)\b", re.I
)
SUSTAINED_HOLD = re.compile(
    r"[\w -]{1,90}\b(?:holds?|maintains?|keeps?) [\w -]{1,85} in (?:a |the )?"
    r"(?:fixed|stable|steady) position relative to [\w -]{1,100} without "
    r"(?:(?:significant|visible|relative) )?(?:displacement|movement|motion)[.!]?",
    re.I,
)
OBSERVED_FACT = re.compile(
    r"\b(?:as (?:seen|shown|observed) in (?:the|this|these|provided) |"
    r"(?:this|the (?:current|provided|supplied)) (?:video|footage|clip|frames) "
    r"(?:shows?|demonstrates?|confirms?|depicts?)\b|"
    r"we (?:can )?(?:see|observe)\b)|^\s*in (?:this|the (?:current|provided|supplied)) "
    r"(?:video|footage|clip|frames)[,:]",
    re.I,
)
# A conservative, reportable match for abstentions justified solely by no media.
# Statements with another asserted ambiguity remain unchanged.
MEDIA_ONLY_DETAIL = re.compile(
    r"(?:no (?:video )?frames (?:(?:are|were) )?(?:provided|available)"
    r"(?: to (?:confirm|inspect|verify|observe|see) [^.!?;]{1,220})?|"
    r"(?:there (?:is|are) )?no (?:available )?(?:video|footage|visual (?:evidence|context|data))"
    r"(?: (?:(?:is|was|were) )?(?:available|provided))?"
    r"(?: to (?:confirm|identify|inspect|assess|determine|verify|observe|see) [^.!?;]{1,220})?|"
    r"(?:the )?(?:video|footage|visual evidence) (?:is|was) not (?:available|provided)|"
    r"(?:this|the) (?:action|event|target) (?:requires|needs) (?:viewing|seeing|observing) (?:the )?(?:video|footage|frames))"
    r"[.!]?",
    re.I,
)
MEDIA_DETAIL_WITH_OTHER_GAP = re.compile(r"\b(?:but|however|unspecified|ambiguous|unclear|undefined)\b", re.I)


def apply_stable_hold_fix(gate):
    """Credit a positive, single stability cue whose only blocker was exclusion."""
    targets = {target["event_id"]: target for target in gate["event_targets"]}
    audits = {entry["claim_id"]: entry for entry in gate["claim_audit"] if not entry["errors"]}
    explicit = {item["target_id"] for item in gate["unresolved_targets"]}
    changes = []
    for mapping in gate["target_mappings"]:
        target_id = mapping["event_id"]
        if target_id in explicit or not STABILITY_TARGET.search(targets[target_id]["label"]):
            continue
        for claim_id, blockers in list(mapping["primary_claims_for_review"].items()):
            audit = audits[claim_id]
            claim = audit["normalized_claim"]
            if (blockers != [EXCLUSION] or claim["type"] != "TEMPORAL_EVENT"
                    or claim["target_ids"] != [target_id]
                    or not SUSTAINED_HOLD.fullmatch(claim["text"].strip())
                    or re.search(r"\b(?:and|or|while|then|before|after|until)\b", claim["text"], re.I)):
                continue
            audit["primary_coverage_blockers"] = []
            audit["risks"] = sorted(set(audit["risks"]) - {EXCLUSION})
            audit["coverage_correction"] = "POSITIVE_RELATIVE_STABILITY_CUE"
            del mapping["primary_claims_for_review"][claim_id]
            mapping["structural_claim_ids"].append(claim_id)
            mapping["executability"] = "EXECUTABILITY_REVIEW_REQUIRED"
            mapping["unresolved_reason"] = None
            changes.append({"event_id": target_id, "claim_id": claim_id, "removed_blocker": EXCLUSION})
    if changes:
        count = sum(bool(m["structural_claim_ids"]) for m in gate["target_mappings"])
        gate["structural_target_count"] = count
        gate["plan_status"] = ("PLANNED" if count == len(targets) and not gate["target_binding_errors"]
                               else "INCOMPLETE_TARGET_COVERAGE")
    return changes


def observed_fact(text):
    return bool(OBSERVED_FACT.search(text))


def protocol_issues(claim, target_ids):
    issues = []
    if len(claim["target_ids"]) != 1 or not set(claim["target_ids"]) <= target_ids:
        issues.append("EVENT_SCOPE_NOT_SINGLE_VALID_TARGET")
    if claim["status"] != "UNVERIFIED" or claim["evidence_status"] != "NOT_SEARCHED":
        issues.append("CANDIDATE_STATUS_INVALID")
    if observed_fact(claim["text"]):
        issues.append("EXPLICIT_VIDEO_OBSERVATION_CLAIM")
    return issues


def candidate_target_ids(audit):
    raw = audit.get("normalized_claim")
    ids = raw.get("target_ids") if isinstance(raw, dict) else None
    return ids if isinstance(ids, list) and all(isinstance(t, str) for t in ids) else []


def _failure(mapping, gate, audits, explicit):
    outcome = gate["generation_outcome"]
    if outcome == "REQUIREMENTS_UNAVAILABLE":
        return "REQUIREMENTS_UNAVAILABLE"
    if outcome == "MODEL_FAILURE":
        return "MODEL_EXECUTION_FAILURE"
    if outcome in TECHNICAL_FAILURES:
        return "INVALID_SCHEMA"
    if explicit and explicit["reason"] != "BUDGET_EXHAUSTED":
        return "MODEL_ABSTENTION"
    if any("EXACT_DUPLICATE_TEXT" in a["errors"] for a in audits):
        return "REDUNDANT_CLAIM"
    if any(a["errors"] for a in audits) and not mapping["bound_claim_ids"]:
        return "INVALID_CANDIDATE"
    if mapping["primary_claims_for_review"]:
        return "PRIMARY_CUE_REVIEW_REQUIRED"
    if mapping["bound_claim_ids"]:
        return "MISSING_PRIMARY_CLAIM"
    return "MISSING_CLAIM"


def target_view(row, gate, context):
    ids = {t["event_id"] for t in row["target_set"]["event_targets"]}
    explicit = {u["target_id"]: u for u in gate["unresolved_targets"]}
    claims = {c["claim_id"]: c for c in gate["claims"]}
    result = {}
    for mapping in gate["target_mappings"]:
        tid = mapping["event_id"]
        audits = [a for a in gate["claim_audit"] if tid in candidate_target_ids(a)]
        bound = [claims[cid] for cid in mapping["bound_claim_ids"]]
        scoped = []
        errors = {}
        for claim in bound:
            issues = protocol_issues(claim, ids)
            if issues:
                errors[claim["claim_id"]] = issues
                continue
            cites = {rid: context["requirement_card_ids"][rid] for rid in claim["requirement_ids"]
                     if rid in context["requirement_card_ids"]}
            direct = context.get("direct") or {}
            scoped.append({**claim, "provenance": {
                "requirements_source": context["requirements_source"], "linked_stage1_citations": cites,
                "candidate_direct_card_ids": direct.get("candidate_card_ids_by_event", {}).get(tid, []),
                "stage2_knowledge_use": "NOT_ESTABLISHED", "basis": "PROSPECTIVE_TEXT_PLAN"}})
        admitted = {c["claim_id"] for c in scoped}
        qualified = [cid for cid in mapping["structural_claim_ids"] if cid in admitted]
        unresolved = explicit.get(tid)
        result[tid] = {
            "claims": scoped, "qualified_claim_ids": qualified,
            "legacy_gate_qualified_claim_ids": mapping["structural_claim_ids"],
            "failure_class": None if qualified else (
                "OUTPUT_PROTOCOL_VIOLATION" if errors else _failure(mapping, gate, audits, unresolved)),
            "gate_reason": None if qualified else (mapping["unresolved_reason"] or mapping["executability"]),
            "explicit_abstention": unresolved, "protocol_issues": errors,
            "review_blockers": mapping["primary_claims_for_review"],
            "candidate_errors": {str(a["candidate_index"]): a["errors"] for a in audits if a["errors"]},
            "root_errors": gate["root_errors"],
        }
    return result


def retry_targets(row, view):
    if not row["requirements"] or row["target_set"]["target_extraction_status"] != COMPLETE:
        return {}
    result = {}
    for tid, target in view.items():
        if target["qualified_claim_ids"]:
            continue
        explicit = target["explicit_abstention"]
        detail = explicit["detail"].strip() if explicit else ""
        media_only = MEDIA_ONLY_DETAIL.fullmatch(detail) and not MEDIA_DETAIL_WITH_OTHER_GAP.search(detail)
        if explicit and explicit["reason"] != "BUDGET_EXHAUSTED" and not media_only:
            continue
        # Keep structurally valid primary cues awaiting semantic review intact.
        if any(claim["role"] == "TARGET" for claim in target["claims"]):
            continue
        result[tid] = {"failure_class": target["failure_class"], "reason": target["gate_reason"],
                       "candidate_errors": target["candidate_errors"], "root_errors": target["root_errors"],
                       "previous_limitation": explicit}
    return result


def retry_scope_errors(gate, selected):
    given = set(selected)
    foreign_claim = any(not set(candidate_target_ids(a)) <= given for a in gate["claim_audit"])
    foreign_metadata = any(t["target_id"] not in given for t in gate["unresolved_targets"])
    errors = []
    if foreign_claim or foreign_metadata:
        errors.append("RETRY_OUTSIDE_REQUESTED_EVENT_SCOPE")
    if len(gate["claim_audit"]) > claim_limit(selected):
        errors.append("RETRY_CLAIM_LIMIT_EXCEEDED")
    return errors


def merge_retry(initial, retried, selected, scope_errors):
    """Keep original answers; admit only scoped recoveries that add a distinct cue."""
    effective = {tid: {**view, "effective_attempt": "initial"} for tid, view in initial.items()}
    initial_text = {canonical_text(c["text"]) for view in initial.values() for c in view["claims"]}
    merge_errors = {}
    if scope_errors:
        return effective, merge_errors
    for tid in selected:
        candidate = retried[tid]
        claims = [c for c in candidate["claims"] if canonical_text(c["text"]) not in initial_text]
        accepted_ids = {c["claim_id"] for c in claims}
        qualified = [cid for cid in candidate["qualified_claim_ids"] if cid in accepted_ids]
        if len(claims) != len(candidate["claims"]):
            merge_errors[tid] = "DUPLICATE_WITH_INITIAL_PLAN"
        if qualified:
            effective[tid] = {**candidate, "qualified_claim_ids": qualified, "claims": claims,
                              "effective_attempt": "retry"}
            initial_text.update(canonical_text(c["text"]) for c in claims)
    return effective, merge_errors
