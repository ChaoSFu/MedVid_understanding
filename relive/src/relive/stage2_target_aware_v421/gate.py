"""Review independent primary cues on top of the frozen V4.2 input checks."""

from copy import deepcopy
import re

from relive.stage2_target_aware_v42 import gate as original
from relive.stage2_target_aware_v42.targets import normalized_label
from relive.v2.task_selection import strict_json_loads

from .contract import EDGE_FIELDS

_SEQUENCE = re.compile(r"\b(?:followed by|then|subsequently|afterwards|and later)\b", re.I)
_CONJOINED = re.compile(
    r"\b(?:and|or)\s+(?:(?:is|are|was|were)\s+)?"
    r"(?:changes?|enters?|exits?|introduc(?:e[sd]?|ing)|manipulat(?:e[sd]?|ing)|"
    r"position(?:s|ed|ing)?|releas(?:e[sd]?|ing)|holds?|secures?|adjusts?|engages?)\b", re.I
)
_ABSENCE = re.compile(
    r"^\s*(?:no|neither|nothing|none|there\s+(?:is|are|was|were)\s+(?:no|not)|"
    r"(?:the\s+)?absence\s+of)\b|\b(?:does|do|did|is|are|was|were)\s+not\b|"
    r"\b(?:is|are|was|were|remains?)\s+(?:absent|invisible)\b", re.I
)
_EXCLUSION = re.compile(r"\b(?:without|with no|in the absence of)\b", re.I)
_EXPLICIT_EXCLUSION = re.compile(r"\b(?:only|without|no|neither|absence)\b", re.I)
_STASIS = re.compile(
    r"\b(?:is|are|was|were|remains?|stays?)\s+(?:visibly\s+)?(?:stationary|motionless|unchanged|still)\b", re.I
)
_STATE_TARGET = re.compile(
    r"\b(?:stabili[sz](?:e[sd]?|ing|ation)|hold(?:s|ing)?|maintain(?:s|ing)?|stays?|"
    r"remains?|stationary|motionless|unchanged|stable|still)\b", re.I
)
_EVENT_INTENT = re.compile(
    r"\b(?:matches?|consistent with|indicative of|classif(?:y|ied|ication) as|"
    r"to (?:confirm|identify|validate|classify)|(?:action|event) is)\s+([^.!?;]+)", re.I
)
_AMBIGUOUS_EVENT_INTENT = re.compile(r"\b(?:or|versus|vs|distinguish\w*|differentiat\w*|compar\w*)\b", re.I)
_WEAK_RISKS = {"PLACEHOLDER_RISK", "UNBOUND_VISUAL_ARGUMENT", "LOCALIZATION_OUTPUT_AS_HYPOTHESIS_REVIEW"}


def basic_gate(raw, row):
    if isinstance(raw, str):
        try:
            value = strict_json_loads(raw, error_code="STRICT_JSON_PARSE_FAILURE")
        except (ValueError, RecursionError):
            return original.basic_gate(raw, row)
    else:
        value = raw
    if not isinstance(value, dict) or not isinstance(value.get("claims"), list):
        return original.basic_gate(raw, row)
    source = value["claims"]
    claims = [{**candidate, **{field: [] for field in EDGE_FIELDS}} if isinstance(candidate, dict) else candidate
              for candidate in source]
    result = original.basic_gate({**value, "claims": claims}, row)
    for audit, candidate in zip(result["claim_audit"], source):
        audit["raw_claim"] = deepcopy(candidate)
        if not isinstance(candidate, dict):
            continue
        for field in EDGE_FIELDS:
            if field in candidate and candidate[field] != []:
                result["normalizations"].append({"scope": "claim_field", "candidate_index": audit["candidate_index"],
                    "claim_id": audit["claim_id"], "field": field, "code": "MODEL_EDGE_IGNORED",
                    "before": deepcopy(candidate[field]), "after": [], "semantic_independence_established": False})
    return result


def _named_events(text, targets):
    """Recognize explicitly named event intent. Unmatched language stays unknown."""
    clauses = [" " + normalized_label(match[1]) + " " for match in _EVENT_INTENT.finditer(text)
               if not _AMBIGUOUS_EVENT_INTENT.search(match[1])]
    return {target["event_id"] for target in targets
            if any(" " + target["normalized_label"] + " " in clause for clause in clauses)}


def _coverage_blockers(audit, targets, requirement_events):
    claim = audit["normalized_claim"]
    risks = set(audit["risks"])
    text = claim["text"]
    linked = set(claim["target_ids"])
    labels = [t["label"] for t in targets if t["event_id"] in linked]
    blockers = []
    if claim["role"] != "TARGET":
        blockers.append("AUXILIARY_ROLE_ONLY")
    elif len(linked) != 1:
        blockers.append("PRIMARY_SINGLE_TARGET_REVIEW")
    if claim["type"] in {"OBJECT", "HIGH_LEVEL"} or risks & _WEAK_RISKS:
        blockers.append("NON_DISCRIMINATING_CUE_REVIEW")
    if "ENTITY_REFERENCE_IN_CLAIM_TEXT_REVIEW" in risks:
        blockers.append("CLAIM_TEXT_DEPENDENCY_REVIEW")
    if _ABSENCE.search(text):
        blockers.append("ABSENCE_ONLY_REVIEW")
    if _STASIS.search(text) and not any(_STATE_TARGET.search(label) for label in labels):
        blockers.append("STASIS_ONLY_REVIEW")
    if _EXCLUSION.search(text) and not any(_EXPLICIT_EXCLUSION.search(label) for label in labels):
        blockers.append("UNREQUESTED_EXCLUSION_REVIEW")
    if _SEQUENCE.search(text):
        blockers.append("SEQUENTIAL_PREDICATES_REVIEW")
    if "CLEAR_COMPOSITE_PREDICATE" in risks or _CONJOINED.search(text):
        blockers.append("COMPOSITE_PREDICATE_REVIEW")
    text_events = _named_events(text, targets)
    cited_events = set().union(*(requirement_events[q] for q in claim["requirement_ids"]))
    if ((text_events and not text_events & linked)
            or (cited_events and not cited_events & linked and not text_events & linked)):
        blockers.append("TARGET_ALIGNMENT_REVIEW")
    return blockers


def coverage_gate(base, row):
    targets = row["target_set"]["event_targets"]
    requirement_events = {r["requirement_id"]: _named_events(r["description"], targets) for r in row["requirements"]}
    candidate_view = deepcopy(base)
    for audit in candidate_view["claim_audit"]:
        blockers = [] if audit["errors"] else _coverage_blockers(audit, targets, requirement_events)
        audit["primary_coverage_blockers"] = blockers
        # Lexical composition flags stay auditable as review candidates. Hard
        # schema/input/target-ID errors and output-slot restatements still fail.
        audit["risks"] = [risk for risk in audit["risks"] if risk != "CLEAR_COMPOSITE_PREDICATE"]
        audit["risks"].extend(code for code in blockers if code != "AUXILIARY_ROLE_ONLY")
    result = original.coverage_gate(candidate_view, row)
    audits = {a["claim_id"]: a for a in result["claim_audit"] if not a["errors"]}
    declared_unresolved = {u["target_id"]: u["reason"] for u in result["unresolved_targets"]}
    covered = set()
    for mapping in result["target_mappings"]:
        tid = mapping["event_id"]
        primary = [cid for cid in mapping["bound_claim_ids"] if audits[cid]["normalized_claim"]["role"] == "TARGET"]
        qualified = [cid for cid in mapping["structural_claim_ids"] if not audits[cid]["primary_coverage_blockers"]]
        mapping["primary_claim_ids"] = primary
        mapping["primary_claims_for_review"] = {cid: audits[cid]["primary_coverage_blockers"]
                                                for cid in primary if cid not in qualified}
        mapping["structural_claim_ids"] = qualified
        if qualified:
            covered.add(tid)
            continue
        mapping["executability"] = "PRIMARY_CLAIM_REVIEW_REQUIRED" if primary else "NO_STRUCTURAL_CANDIDATE"
        if tid in declared_unresolved:
            mapping["unresolved_reason"] = declared_unresolved[tid]
        elif primary:
            mapping["unresolved_reason"] = "PRIMARY_CLAIM_REVIEW_REQUIRED"
        elif mapping["bound_claim_ids"]:
            mapping["unresolved_reason"] = "AUXILIARY_CLAIMS_ONLY"
    conflict = "CONFLICTING_COVERED_AND_UNRESOLVED_TARGET:"
    result["target_binding_errors"] = [err for err in result["target_binding_errors"]
                                       if not err.startswith(conflict) or err.removeprefix(conflict) in covered]
    result["structural_target_count"] = len(covered)
    if result["plan_status"] in {"PLANNED", "INCOMPLETE_TARGET_COVERAGE", "UNRESOLVED_TARGET"}:
        result["plan_status"] = (
            "INCOMPLETE_TARGET_COVERAGE" if result["target_binding_errors"] or 0 < len(covered) < len(targets)
            else "PLANNED" if covered else "UNRESOLVED_TARGET"
        )
    return result
