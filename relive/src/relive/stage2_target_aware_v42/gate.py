"""Separate B's admissible JSON graph from C's deterministic target-level audit."""

from collections import Counter
from copy import deepcopy
import re

from relive.claim_planner.contract import shape_errors
from relive.hypothesis_graph_v31.predicates import abstract_reference, analyze, numeric_audit
from relive.stage2_lite_ablation.gate import canonical_text
from relive.stage2_single_pass_v41.gate import warnings_for
from relive.stage2_single_pass_v41.normalization import normalize
from relive.v2.task_selection import strict_json_loads

from .contract import CLAIM, SCHEMA, claim_limit, output_slots
from .targets import COMPLETE, extract_targets, normalized_label

# Language diagnostics only. No event-specific medical or dataset decisions.
_BOUNDARY = re.compile(
    r"\b(?:has|have) (?:a |a defined )?(?:start and (?:an )?end|onset and cessation)|"
    r"\b(?:starts?|begins?) at (?:time )?t_?start\b|\b(?:ends?|finishes?) at (?:time )?t_?end\b|"
    r"\b(?:start|end) (?:time|timestamp) (?:is|can be) (?:identified|defined|observed|recorded)\b", re.I
)
_COMPOSITE = re.compile(
    r"\b(?:while|then)\s+(?:\w+\s+){0,6}\w+(?:s|ing|ed)\b|"
    r"\b(?:and|or)\s+(?:\w+\s+){0,3}(?:forms?|forming|passes?|passing|cuts?|cutting|ties|tying|"
    r"grasps?|grasping|dissects?|dissecting|retracts?|retracting|opens?|opening|closes?|closing|"
    r"moves?|moving|lifts?|lifting|separates?|separating|pulls?|pulling|pushes|pushing|"
    r"rotates?|rotating|lowers?|lowering|tightens?|tightening|removes?|removing)\b", re.I
)
_NEGATION = re.compile(r"\b(?:never|without|no longer|none|no)\b|\b(?:does|is|are|do) not\b", re.I)


def claim_risks(claim, targets):
    """Identify clear placeholder/composite forms and advisory scope hazards."""
    text = claim["text"]
    normalized = normalized_label(text)
    stubs = {form for target in targets for label in [target["normalized_label"]] for form in
             (label, f"{label} occurs", f"the {label} occurs", f"the {label} event occurs",
              f"there is {label}", f"there is a {label} event", f"{label} is observed",
              f"{label} is visible", f"the {label} action is performed")}
    risks = []
    if _BOUNDARY.search(text) or normalized in stubs:
        risks.append("OUTPUT_SLOT_OR_EVENT_RESTATEMENT")
    if _COMPOSITE.search(text):
        risks.append("CLEAR_COMPOSITE_PREDICATE")
    if _NEGATION.search(text):
        risks.append("NEGATION_OR_EXCLUSIVITY_REVIEW")
    return risks


def _declared_targets(row):
    if row["target_set"] != extract_targets(row["question"], row["qa_type"]):
        raise ValueError("EVENT_TARGET_SET_IS_NOT_QUESTION_DERIVED")
    return row["target_set"]["event_targets"]


def _edge_checks(audits):
    nodes = {a["claim_id"]: a for a in audits if not a["errors"]}
    edges = {i: a["normalized_claim"]["requires"] for i, a in nodes.items()}

    def reaches(start, current, visited):
        return any(dst == start or dst not in visited and reaches(start, dst, visited | {dst})
                   for dst in edges.get(current, ()))

    for cid, audit in nodes.items():
        if reaches(cid, cid, {cid}):
            audit["errors"].append("DEPENDENCY_CYCLE")
        if any(nodes[q]["normalized_claim"]["type"] == "HIGH_LEVEL" for q in edges[cid] if q in nodes):
            audit["risks"].append("UNVERIFIED_HIGH_LEVEL_PREREQUISITE_REVIEW")
    while True:
        active = {a["claim_id"] for a in audits if not a["errors"]}
        blocked = [a for a in audits if not a["errors"] and any(
            dst not in active for field in ("requires", "alternative_to") for dst in a["normalized_claim"][field])]
        if not blocked:
            break
        for audit in blocked:
            audit["errors"].append("DANGLING_RETAINED_EDGE")
    for audit in audits:
        audit["errors"] = sorted(set(audit["errors"]))
        audit["risks"] = sorted(set(audit["risks"]))
        audit["state"] = ("BLOCKED_BY_DEPENDENCY" if "DANGLING_RETAINED_EDGE" in audit["errors"]
                          else "REJECTED" if audit["errors"]
                          else "REVIEW_REQUIRED" if audit["risks"] else "ACCEPTED_STRUCTURAL")


def _retained(audits):
    return [{**a["normalized_claim"], "status": "UNVERIFIED", "evidence_status": "NOT_SEARCHED"}
            for a in audits if not a["errors"]]


def basic_gate(raw, row):
    targets = _declared_targets(row)
    # The inherited normalizer only supplies edge defaults and enum aliases.
    norm = normalize(raw)
    value = norm["graph"]
    root_shape = deepcopy(SCHEMA)
    root_shape["properties"]["claims"]["items"] = {}
    reasons = list(norm["parse_errors"])
    if isinstance(value, dict) and {"$schema", "properties", "$defs"} & set(value):
        reasons.append("MODEL_SCHEMA_ECHO")
    else:
        reasons.extend("ROOT_SCHEMA:" + reason for reason in shape_errors(value, root_shape))
    req_ids = {req["requirement_id"] for req in row["requirements"]}
    if not reasons:
        for issue in value["requirement_issues"]:
            if issue["requirement_id"] not in req_ids:
                reasons.append("REQUIREMENT_ISSUE_REFERENCE_INVALID")
            if numeric_audit(issue["issue"], (), req_ids)["errors"]:
                reasons.append("REQUIREMENT_ISSUE_NUMERIC_BINDING_FORBIDDEN")
        if any(numeric_audit(t["detail"])["errors"] for t in value["unresolved_targets"]):
            reasons.append("UNRESOLVED_DETAIL_NUMERIC_BINDING_FORBIDDEN")
    source = value.get("claims") if isinstance(value, dict) else []
    source = source if isinstance(source, list) else []
    parsed = strict_json_loads(raw, error_code="STRICT_JSON_PARSE_FAILURE") if isinstance(raw, str) and value is not None else raw
    originals = parsed.get("claims", []) if isinstance(parsed, dict) else []
    counts = Counter(c["claim_id"] for c in source if isinstance(c, dict) and isinstance(c.get("claim_id"), str))
    seen, audits = set(), []
    for i, c in enumerate(source):
        cid = c.get("claim_id") if isinstance(c, dict) and isinstance(c.get("claim_id"), str) else None
        errors = ["CLAIM_SCHEMA:" + e for e in shape_errors(c, CLAIM)]
        risks = []
        if not errors:
            if counts[cid] != 1:
                errors.append("DUPLICATE_CLAIM_ID")
            if i >= claim_limit(targets):
                errors.append("DYNAMIC_CLAIM_LIMIT_EXCEEDED")
            if set(c["requirement_ids"]) - req_ids:
                errors.append("REQUIREMENT_REFERENCE_INVALID")
            for field in ("requires", "alternative_to", "target_ids", "requirement_ids"):
                if len(set(c[field])) != len(c[field]):
                    errors.append(field.upper() + "_DUPLICATE_REFERENCE")
            for field in ("requires", "alternative_to"):
                if cid in c[field] or set(c[field]) - set(counts):
                    errors.append(field.upper() + "_REFERENCE_INVALID")
            key = canonical_text(c["text"])
            if key in seen:
                errors.append("EXACT_DUPLICATE_TEXT")
            else:
                seen.add(key)
            numbers = numeric_audit(c["text"], counts, req_ids)
            errors.extend(numbers["errors"])
            risks.extend(numbers["risks"])
            risks.extend(claim_risks(c, targets))
            predicate = analyze(c["text"])
            if (predicate["status"] == "PARSED" and predicate["type"] != c["type"]
                    and "CLEAR_COMPOSITE_PREDICATE" not in risks):
                errors.append("TYPE_PREDICATE_CONFLICT")
            if re.search(r"\bH[1-9][0-9]*\b", c["text"]):
                risks.append("ENTITY_REFERENCE_IN_CLAIM_TEXT_REVIEW")
            if abstract_reference(c["text"]) or predicate.get("reason") == "UNRESOLVED_ENTITY_REFERENCE":
                risks.append("UNBOUND_VISUAL_ARGUMENT")
            risks.extend(warnings_for(c, row))
        if reasons:
            errors.append("ROOT_CONTRACT_INVALID")
        audits.append({"candidate_index": i, "claim_id": cid, "normalized_claim": c,
                       "raw_claim": originals[i] if isinstance(originals, list) and i < len(originals) else None,
                       "errors": errors, "risks": risks})
    _edge_checks(audits)
    claims = _retained(audits)
    return {"plan_status": ("SCHEMA_FAILURE" if reasons else "CANDIDATES_GENERATED" if claims else "NO_VALID_CLAIMS"),
            "claims": claims, "claim_audit": audits, "generation_limit": claim_limit(targets),
            "root_errors": sorted(set(reasons)), "normalizations": norm["normalizations"],
            "unresolved_targets": value["unresolved_targets"] if not reasons else [],
            "requirement_issues": value["requirement_issues"] if not reasons else []}


def _structurally_discriminating(audit):
    claim = audit["normalized_claim"]
    missing_argument = {"PLACEHOLDER_RISK", "UNBOUND_VISUAL_ARGUMENT", "LOCALIZATION_OUTPUT_AS_HYPOTHESIS_REVIEW"}
    return (claim["role"] in {"TARGET", "DISAMBIGUATOR"} and claim["type"] not in {"HIGH_LEVEL", "OBJECT"}
            and not missing_argument.intersection(audit["risks"]))


def coverage_gate(base, row):
    targets = _declared_targets(row)
    ids = {t["event_id"] for t in targets}
    result = deepcopy(base)
    audits = result["claim_audit"]
    nodes = {a["claim_id"]: a["normalized_claim"] for a in audits if not a["errors"]}
    for audit in audits:
        if audit["errors"]:
            continue
        claim = audit["normalized_claim"]
        if not claim["target_ids"] or set(claim["target_ids"]) - ids:
            audit["errors"].append("INVALID_EVENT_TARGET_REFERENCE")
        for risk in ("OUTPUT_SLOT_OR_EVENT_RESTATEMENT", "CLEAR_COMPOSITE_PREDICATE"):
            if risk in audit["risks"]:
                audit["errors"].append(risk)
        for alternate in claim["alternative_to"]:
            if alternate in nodes and set(claim["target_ids"]) != set(nodes[alternate]["target_ids"]):
                audit["errors"].append("ALTERNATIVE_TARGET_SCOPE_MISMATCH")
    _edge_checks(audits)
    result["claims"] = _retained(audits)
    limit = base["generation_limit"]
    budget_exhausted = limit is not None and len(audits) >= limit
    unresolved = {}
    target_errors = []
    for item in base["unresolved_targets"]:
        tid = item["target_id"]
        if numeric_audit(item["detail"])["errors"]:
            target_errors.append("UNRESOLVED_DETAIL_NUMERIC_BINDING_FORBIDDEN:" + tid)
        elif tid not in ids or tid in unresolved:
            target_errors.append("INVALID_OR_DUPLICATE_UNRESOLVED_REFERENCE:" + tid)
        elif item["reason"] == "BUDGET_EXHAUSTED" and not budget_exhausted:
            target_errors.append("UNSUBSTANTIATED_BUDGET_EXHAUSTION:" + tid)
        else:
            unresolved[tid] = item
    mappings = []
    for target in targets:
        tid = target["event_id"]
        valid = [a for a in audits if not a["errors"] and tid in a["normalized_claim"]["target_ids"]]
        structural = [a["claim_id"] for a in valid if _structurally_discriminating(a)]
        if structural and tid in unresolved:
            target_errors.append("CONFLICTING_COVERED_AND_UNRESOLVED_TARGET:" + tid)
        if structural:
            reason = None
        elif tid in unresolved:
            reason = unresolved[tid]["reason"]
        elif base["plan_status"] in {"REQUIREMENTS_UNAVAILABLE", "MODEL_FAILURE", "SCHEMA_FAILURE"}:
            reason = base["plan_status"]
        elif budget_exhausted:
            reason = "BUDGET_EXHAUSTED"
        else:
            reason = "NO_STRUCTURALLY_ELIGIBLE_CLAIM"
        mappings.append({"event_id": tid, "label": target["label"],
                         "bound_claim_ids": [a["claim_id"] for a in valid],
                         "structural_claim_ids": structural,
                         "executability": "EXECUTABILITY_REVIEW_REQUIRED" if structural else "NO_STRUCTURAL_CANDIDATE",
                         "unresolved_reason": reason})
    covered = sum(bool(mapping["structural_claim_ids"]) for mapping in mappings)
    status = base["plan_status"]
    if status not in {"MODEL_FAILURE", "SCHEMA_FAILURE", "REQUIREMENTS_UNAVAILABLE"}:
        if row["target_set"]["target_extraction_status"] != COMPLETE:
            status = row["target_set"]["target_extraction_status"]
        elif target_errors or 0 < covered < len(targets):
            status = "INCOMPLETE_TARGET_COVERAGE"
        elif not covered:
            status = "UNRESOLVED_TARGET"
        else:
            status = "PLANNED"
    return {**result, "plan_status": status, "event_targets": targets, "target_binding_errors": sorted(target_errors),
            "output_slots": output_slots(row), "unresolved_targets": list(unresolved.values()),
            "target_mappings": mappings, "structural_target_count": covered,
            "executable_target_count": None, "semantic_quality": "NOT_REVIEWED",
            "downstream_publication_allowed": False}
