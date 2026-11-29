"""Validate STG plans and recover explicitly bound legacy visibility templates."""
from collections import Counter, defaultdict
from copy import deepcopy
from decimal import Decimal
import json
import re

from relive.claim_planner.contract import shape_errors
from relive.hypothesis_graph_v31.predicates import numeric_audit
from relive.stage2_single_pass_v41.contract import CLAIM as V41_CLAIM, NORMALIZED_SCHEMA
from relive.stage2_single_pass_v41.normalization import normalize as normalize_v41
from relive.v2.task_selection import strict_json_loads

from .contract import CLAIM, MODEL_SCHEMA, SAME_INSTANCE, SLOT, VISIBLE
from .scope import scope_from_question


def _root_schema(schema):
    root = deepcopy(schema)
    for field in ("claims", "unresolved_slots"):
        root["properties"][field]["items"] = {}
    return root


_ROOT_SCHEMA = _root_schema(MODEL_SCHEMA)
_V41_ROOT_SCHEMA = _root_schema(NORMALIZED_SCHEMA)
_V41_SLOT = NORMALIZED_SCHEMA["properties"]["unresolved_slots"]["items"]
_VISIBILITY = re.compile(
    r"(?P<target>.+?)\s+(?:(?:is|are)\s+visible|can be seen|(?:is|are)\s+present(?=\s+in\b))"
    r"(?:\s+in the (?:(?:video|surgical|endoscopic|egocentric) )?"
    r"(?:frame|image|field(?: of view)?|scene))?"
    r"\s+at\s+(?:time\s+|timestamp\s+)?"
    r"(?:(?P<symbol>t(?:_[ij])?)|(?:t\s*=\s*)?(?P<seconds>\d{1,8}(?:\.\d{1,6})?)\s*(?:s|seconds?))\.?",
    re.IGNORECASE,
)


def _identifier_counts(items, field):
    return Counter(item[field] for item in items
                   if isinstance(item, dict) and isinstance(item.get(field), str))


def _items(graph, field):
    values = graph.get(field) if isinstance(graph, dict) else None
    return values if isinstance(values, list) else []


def _label_key(label):
    label = re.sub(r"^(?:the\s+)?(?:question(?:-specified)?|queried)\s+target\s+", "", label, flags=re.I)
    label = re.sub(r"^(?:the|a|an)\s+", "", label, flags=re.I)
    quote_pairs = {('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’")}
    # Legacy completions sometimes call the exactly quoted target an "object".
    if label.casefold().endswith(" object"):
        quoted_label = label[:-len(" object")].rstrip()
        if len(quoted_label) >= 2 and (quoted_label[0], quoted_label[-1]) in quote_pairs:
            label = quoted_label
    if len(label) >= 2 and (label[0], label[-1]) in quote_pairs:
        label = label[1:-1]
    return " ".join(label.casefold().split())


def _legacy_visibility(candidate, scope, query_times):
    if candidate["requires"] or candidate["alternative_to"]:
        return None, "LEGACY_DEPENDENCIES_REQUIRE_REVIEW"
    match = _VISIBILITY.fullmatch(candidate["text"].strip())
    if candidate["type"] != "OBJECT" or not match:
        return None, "LEGACY_NOT_AN_STG_VISIBILITY_TEMPLATE"
    if _label_key(match["target"]) != _label_key(scope["target_label"]):
        return None, "STG_TARGET_LABEL_MISMATCH"
    if match["seconds"] is None:
        return None, None
    seconds = Decimal(match["seconds"])
    if seconds not in query_times:
        return None, "STG_QUERY_TIME_NOT_REQUESTED"
    return query_times[seconds], None


def _compile_template(nodes, scope):
    first = nodes[0]
    predicate = first["predicate"]
    label = json.dumps(scope["target_label"], ensure_ascii=False)
    same = predicate == SAME_INSTANCE
    if same:
        text = f"The target {label} at time t_i is the same instance as the target at time t_j."
    else:
        text = f"The target {label} is visible at time t."
    numeric_only = all(node["numeric_query_time_seconds"] is not None for node in nodes)
    grid = scope["query_times_seconds"]
    if numeric_only:
        cited = {node["numeric_query_time_seconds"] for node in nodes}
        grid = [time for time in grid if time in cited]
    return {
        "claim_id": first["claim_id"],
        "predicate": predicate,
        "text": text,
        "type": "TEMPORAL_EVENT" if same else "OBJECT",
        "role": "DISAMBIGUATOR" if same else "TARGET",
        "requirement_ids": list(dict.fromkeys(
            rid for node in nodes for rid in node["normalized_claim"]["requirement_ids"]
        )),
        "requires": [],
        "alternative_to": [],
        "source_claim_ids": [node["claim_id"] for node in nodes],
        "status": "UNVERIFIED",
        "evidence_status": "NOT_SEARCHED",
        "query_binding": {
            "target_label": scope["target_label"],
            "kind": "DISTINCT_QUERY_TIME_PAIR" if same else "PER_QUERY_TIME",
            "parameters": ["t_i", "t_j"] if same else ["t"],
            "eligible_query_times_seconds": grid,
            "basis": "LEGACY_CITED_QUESTION_TIMES" if numeric_only else "QUESTION_QUERY_GRID",
            "frame_binding": "UNBOUND",
        },
    }


def _validate_slots(graph, scope, claim_ids, requirement_ids, root_errors, legacy):
    slots = _items(graph, "unresolved_slots")
    counts = _identifier_counts(slots, "slot_id")
    audit = []
    retained = []
    for slot in slots:
        errors = shape_errors(slot, _V41_SLOT if legacy else SLOT)
        if not errors:
            if counts[slot["slot_id"]] != 1:
                errors.append("DUPLICATE_SLOT_ID")
            if legacy:
                numeric = numeric_audit(slot["purpose"], claim_ids, requirement_ids)
                errors.append("LEGACY_SLOT_NUMERIC_BINDING_QUARANTINED" if numeric["errors"]
                              else "LEGACY_SLOT_REQUIRES_REVIEW")
            elif slot["purpose"] == "INSTANCE_ASSOCIATION_PENDING" and not scope["same_instance_allowed"]:
                errors.append("STG_INSTANCE_ASSOCIATION_OUT_OF_SCOPE")
        if root_errors:
            errors.append("ROOT_CONTRACT_INVALID")
        if not errors:
            retained.append(slot)
        audit.append({"raw_slot": slot, "state": "REJECTED" if errors else "RETAINED", "errors": errors})
    return retained, audit


def validate(raw, row, *, legacy=False, constraint_errors=()):
    scope = scope_from_question(row["question"])
    requirement_ids = {item["requirement_id"] for item in row["requirements"]}
    root_errors = []
    try:
        original = strict_json_loads(raw, error_code="STRICT_JSON_PARSE_FAILURE") if isinstance(raw, str) else raw
    except (ValueError, TypeError, RecursionError):
        original = None
        root_errors.append("STRICT_JSON_PARSE_FAILURE")
    graph = original
    if not root_errors:
        if legacy:
            graph = normalize_v41(original)["graph"]
        root_schema = _V41_ROOT_SCHEMA if legacy else _ROOT_SCHEMA
        root_errors.extend("ROOT_SCHEMA:" + error for error in shape_errors(graph, root_schema))
    source_claims = _items(graph, "claims")
    model_status = graph.get("plan_status") if isinstance(graph, dict) else None
    if model_status in ("UNABLE_TO_PLAN", "UNRESOLVED_TARGET_REFERENCE") and source_claims:
        root_errors.append("ABSTENTION_WITH_CLAIMS")
    if legacy and not root_errors:
        for issue in graph["requirement_issues"]:
            if issue["requirement_id"] not in requirement_ids:
                root_errors.append("REQUIREMENT_ISSUE_REFERENCE_INVALID")
    root_errors.extend(constraint_errors)
    counts = _identifier_counts(source_claims, "claim_id")
    raw_claims = _items(original, "claims")
    query_times = {Decimal(str(time)): time for time in scope["query_times_seconds"]}
    claim_audit = []
    groups = defaultdict(list)
    for index, candidate in enumerate(source_claims):
        errors = ["CLAIM_SCHEMA:" + err for err in shape_errors(candidate, V41_CLAIM if legacy else CLAIM)]
        risks = []
        predicate, seconds = None, None
        claim_id = candidate.get("claim_id") if isinstance(candidate, dict) else None
        if not errors:
            if counts[claim_id] != 1:
                errors.append("DUPLICATE_CLAIM_ID")
            links = candidate["requirement_ids"]
            if len(links) != len(set(links)) or not set(links) <= requirement_ids:
                errors.append("REQUIREMENT_REFERENCE_INVALID")
            if not links:
                risks.append("QUESTION_ONLY_RELEVANCE_REVIEW")
            if scope["status"] != "QUESTION_BOUND":
                errors.append("STG_QUERY_SCOPE_UNRESOLVED")
            elif legacy:
                predicate = VISIBLE
                seconds, error = _legacy_visibility(candidate, scope, query_times)
                if error:
                    errors.append(error)
                risks.append("LEGACY_TEMPLATE_REVALIDATION_REVIEW")
            else:
                predicate = candidate["predicate"]
                if predicate == SAME_INSTANCE and not scope["same_instance_allowed"]:
                    errors.append("STG_INSTANCE_ASSOCIATION_OUT_OF_SCOPE")
        if root_errors:
            errors.append("ROOT_CONTRACT_INVALID")
        node = {
            "candidate_index": index,
            "claim_id": claim_id,
            "raw_claim": raw_claims[index],
            "normalized_claim": candidate,
            "predicate": predicate,
            "numeric_query_time_seconds": seconds,
            "state": "REJECTED" if errors else "REVIEW_REQUIRED" if risks else "ACCEPTED_STRUCTURAL",
            "errors": errors,
            "risks": risks,
        }
        claim_audit.append(node)
        if errors:
            continue
        if not legacy and groups[predicate]:
            node["state"] = "REJECTED"
            node["errors"].append("DUPLICATE_STG_TEMPLATE")
        else:
            groups[predicate].append(node)

    if not groups.get(VISIBLE):
        for node in groups.pop(SAME_INSTANCE, []):
            node["state"] = "REJECTED"
            node["errors"].append("STG_VISIBILITY_TEMPLATE_REQUIRED")

    claims = []
    for predicate in (VISIBLE, SAME_INSTANCE):
        if not groups.get(predicate):
            continue
        nodes = groups[predicate]
        for node in nodes[1:]:
            node["state"] = "MERGED_INTO_STG_TEMPLATE"
            node["merged_into_claim_id"] = nodes[0]["claim_id"]
        claims.append(_compile_template(nodes, scope))

    slots, slot_audit = _validate_slots(graph, scope, counts, requirement_ids, root_errors, legacy)
    required = {item["requirement_id"] for item in row["requirements"] if item["importance"] == "REQUIRED"}
    covered = required & {rid for claim in claims for rid in claim["requirement_ids"]}
    if root_errors:
        plan_status = "MODEL_OR_SCHEMA_FAILURE"
    elif not claims:
        plan_status = "NO_ADMITTED_HYPOTHESES"
    elif model_status != "PLANNED" or required - covered or any(
        a["state"] == "REJECTED" for a in claim_audit + slot_audit
    ):
        plan_status = "INCOMPLETE_PLAN"
    else:
        plan_status = "PLANNED"
    return {
        "query_scope": scope,
        "claims": claims,
        "unresolved_slots": slots,
        "claim_audit": claim_audit,
        "slot_audit": slot_audit,
        "root_errors": sorted(set(root_errors)),
        "model_plan_status": model_status,
        "plan_status": plan_status,
        "required_ids": sorted(required),
        "covered_required_ids": sorted(covered),
        "uncovered_required_ids": sorted(required - covered),
        "semantic_quality": "NOT_REVIEWED",
        "upstream_review_required": row.get("conditioning") == "QUESTION_ONLY_UPSTREAM_UNPLANNED",
        "downstream_publication_allowed": False,
        "spatial_admission": "NOT_PERFORMED",
    }


def generation_status(gate):
    if gate["root_errors"]:
        return "MODEL_OR_SCHEMA_FAILURE"
    if gate["query_scope"]["status"] != "QUESTION_BOUND":
        return "UNRESOLVED_QUERY_SCOPE"
    return "GENERATED" if gate["claims"] else "NO_VALID_CLAIMS"
