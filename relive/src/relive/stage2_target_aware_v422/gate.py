"""Diagnose schema loss and exclude multi-action main cues from coverage."""

from copy import deepcopy
import re

from relive.claim_planner.contract import shape_errors
from relive.stage2_target_aware_v421 import gate as previous
from relive.stage2_target_aware_v42.contract import CLAIM
from relive.stage2_target_aware_v42.runner import _empty
from relive.v2.task_selection import strict_json_loads

from .contract import CLAIM_TYPES, ROOT_SCHEMA

ALL_INVALID = "ALL_CLAIMS_SCHEMA_INVALID"
TECHNICAL_FAILURES = {"MODEL_FAILURE", "SCHEMA_FAILURE", ALL_INVALID}
_DUPLICATE_TYPE = "CLAIM_SCHEMA:$.type:UNEXPECTED_IN_TYPE_BUCKET"
_SEQUENCE = re.compile(r"\bfollowed\s+(?:(?:[a-z]+ly|soon|later)\s+|right\s+away\s+){1,2}by\b", re.I)
_CLAIM_ID = re.compile(r"H[1-9][0-9]*")


def _claim_order(item):
    claim = item[1]
    cid = claim.get("claim_id") if isinstance(claim, dict) else None
    if isinstance(cid, str) and _CLAIM_ID.fullmatch(cid):
        return 0, len(cid), cid
    return 1, 0, ""


def _typed_gate(raw, row):
    try:
        value = strict_json_loads(raw, error_code="STRICT_JSON_PARSE_FAILURE") if isinstance(raw, str) else raw
    except (ValueError, RecursionError):
        return _empty("SCHEMA_FAILURE", "STRICT_JSON_PARSE_FAILURE")
    problems = shape_errors(value, ROOT_SCHEMA)
    if problems:
        result = _empty("SCHEMA_FAILURE")
        result["root_errors"] = ["TYPED_OUTPUT_SCHEMA:" + e for e in problems]
        return result
    items = sorted(((kind, claim) for kind in CLAIM_TYPES for claim in value["claims"].get(kind, ())),
                   key=_claim_order)
    # A second type makes that item invalid before duplicate-text checks, so a
    # malformed candidate cannot crowd out another otherwise valid candidate.
    normalized = [{**claim, "type": None if "type" in claim else kind} if isinstance(claim, dict) else claim
                  for kind, claim in items]
    result = previous.basic_gate({**value, "claims": normalized}, row)
    for audit, (kind, claim) in zip(result["claim_audit"], items):
        audit["raw_claim"] = deepcopy(claim)
        audit["declared_type_bucket"] = kind
        if not isinstance(claim, dict):
            continue
        if "type" in claim:
            audit["errors"] = sorted({e for e in audit["errors"] if e != "CLAIM_SCHEMA:$.type:ENUM"} | {_DUPLICATE_TYPE})
        else:
            result["normalizations"].append({"scope": "claim_field", "candidate_index": audit["candidate_index"],
                "claim_id": audit["claim_id"], "field": "type", "code": "TYPE_FROM_MODEL_BUCKET", "after": kind})
    return result


def empty_generation(status, failure=None):
    return {**_empty(status, failure), "generation_outcome": status, "claim_schema_diagnostics": []}


def basic_gate(raw, row, *, historical=False):
    """Read the new typed contract or explicitly audit a frozen flat response."""
    gate = previous.basic_gate(raw, row) if historical else _typed_gate(raw, row)
    diagnostics = []
    expected = set(CLAIM["required"])
    properties = set(CLAIM["properties"])
    for audit in gate["claim_audit"]:
        errors = [e for e in audit["errors"] if e.startswith("CLAIM_SCHEMA:")]
        if not errors:
            continue
        fields = audit["normalized_claim"]
        missing = sorted(expected - set(fields)) if isinstance(fields, dict) else []
        unexpected = set(fields) - properties if isinstance(fields, dict) else set()
        if _DUPLICATE_TYPE in errors:
            unexpected.add("type")
        details = {"candidate_index": audit["candidate_index"], "claim_id": audit["claim_id"],
                   "missing_fields": missing, "unexpected_fields": sorted(unexpected), "schema_errors": errors}
        audit["claim_schema_diagnostics"] = details
        diagnostics.append(details)
    outcome = gate["plan_status"]
    if outcome != "SCHEMA_FAILURE":
        if diagnostics and len(diagnostics) == len(gate["claim_audit"]):
            outcome = ALL_INVALID
        elif not gate["claim_audit"]:
            ids = {t["event_id"] for t in row["target_set"]["event_targets"]}
            unresolved = gate["unresolved_targets"]
            named = {u["target_id"] for u in unresolved}
            explicit = (unresolved and len(unresolved) == len(named) and named <= ids
                        and all(u["reason"] != "BUDGET_EXHAUSTED" for u in unresolved))
            outcome = "MODEL_ABSTAINED" if explicit else "EMPTY_PLAN"
    return {**gate, "generation_outcome": outcome, "claim_schema_diagnostics": diagnostics}


def coverage_gate(base, row):
    result = previous.coverage_gate(base, row)
    additions = {}
    for audit in result["claim_audit"]:
        if audit["errors"] or audit["normalized_claim"]["role"] != "TARGET":
            continue
        reasons = set(audit["primary_coverage_blockers"])
        if _SEQUENCE.search(audit["normalized_claim"]["text"]):
            reasons.add("SEQUENTIAL_PREDICATES_REVIEW")
        if "MULTI_PREDICATE_REVIEW" in audit["risks"]:
            reasons.add("MULTI_PREDICATE_REVIEW")
        if reasons != set(audit["primary_coverage_blockers"]):
            audit["primary_coverage_blockers"] = sorted(reasons)
            audit["risks"] = sorted(set(audit["risks"]) | reasons)
            audit["state"] = "REVIEW_REQUIRED"
            additions[audit["claim_id"]] = sorted(reasons)
    explicit = {item["target_id"]: item["reason"] for item in result["unresolved_targets"]}
    covered = set()
    for target in result["target_mappings"]:
        tid = target["event_id"]
        qualified = [cid for cid in target["structural_claim_ids"] if cid not in additions]
        target["primary_claims_for_review"].update({cid: additions[cid] for cid in target["primary_claim_ids"]
                                                    if cid in additions})
        target["structural_claim_ids"] = qualified
        if qualified:
            covered.add(tid)
        elif target["primary_claims_for_review"]:
            target["executability"] = "PRIMARY_CLAIM_REVIEW_REQUIRED"
            target["unresolved_reason"] = explicit.get(tid, "PRIMARY_CLAIM_REVIEW_REQUIRED")
        elif base["generation_outcome"] == ALL_INVALID:
            target["unresolved_reason"] = explicit.get(tid, ALL_INVALID)
    conflict = "CONFLICTING_COVERED_AND_UNRESOLVED_TARGET:"
    result["target_binding_errors"] = [e for e in result["target_binding_errors"]
                                      if not e.startswith(conflict) or e.removeprefix(conflict) in covered]
    result["structural_target_count"] = len(covered)
    if base["generation_outcome"] == ALL_INVALID:
        result["plan_status"] = ALL_INVALID
    elif result["plan_status"] in {"PLANNED", "INCOMPLETE_TARGET_COVERAGE", "UNRESOLVED_TARGET"}:
        result["plan_status"] = (
            "INCOMPLETE_TARGET_COVERAGE" if result["target_binding_errors"] or 0 < len(covered) < len(result["target_mappings"])
            else "PLANNED" if covered else "UNRESOLVED_TARGET"
        )
    return result
