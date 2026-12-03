"""Bind the constrained wire format to the existing Stage 2 validators."""

from hashlib import sha256

from relive.claim_planner.contract import shape_errors
from relive.stage2_target_aware_v422.contract import MODEL_SCHEMA, prompt_for as previous_prompt, protocol as previous_protocol
from relive.storage.artifacts import canonical_json, stable_hash
from relive.v2.task_selection import strict_json_loads

from . import VERSION

WIRE_INSTRUCTION = ("Return compact JSON with keys in lexicographic order at every level, as in the result instance. "
                    "Use all three top-level fields. Use an explicit empty array for a metadata field with no entries. "
                    "Only claim-type arrays belong inside claims.\n\n")


def prompt_for(row):
    return WIRE_INSTRUCTION + previous_prompt(row)


def protocol(grammar):
    spec = {"format": VERSION, "previous_protocol_sha256": previous_protocol()["protocol_sha256"],
            "wire_instruction": WIRE_INSTRUCTION, "model_schema": MODEL_SCHEMA, "grammar": grammar.identity(),
            "generation_calls_per_eligible_question": 1, "repair_calls": 0, "critic_calls": 0,
            "truth_status": "UNVERIFIED", "evidence_status": "NOT_SEARCHED", "gt_used": False, "image_reads": 0}
    return {**spec, "protocol_sha256": stable_hash(spec)}


def completion_errors(grammar, call):
    raw = call["raw_response"]
    generation = call["generation_metadata"]
    metadata = call["constraint_metadata"]
    execution, binding = metadata.get("execution"), metadata.get("binding")
    errors = []
    if not isinstance(execution, dict) or not isinstance(binding, dict):
        errors.append("STAGE2_TOKEN_CONSTRAINT_METADATA_MISSING")
    else:
        if any(part.get("grammar_spec_sha256") != grammar.spec_sha256 for part in (execution, binding)):
            errors.append("STAGE2_TOKEN_CONSTRAINT_BINDING_MISMATCH")
        if "constraint_failure" not in execution or execution["constraint_failure"] is not None:
            errors.append("STAGE2_TOKEN_CONSTRAINT_EXECUTION_FAILED")
        if execution.get("final_prefix_status") != "COMPLETE":
            errors.append("STAGE2_TOKEN_CONSTRAINT_INCOMPLETE")
        if execution.get("generated_text_sha256") != sha256(raw.encode("utf-8")).hexdigest():
            errors.append("STAGE2_TOKEN_CONSTRAINT_TEXT_HASH_MISMATCH")
    if generation.get("reached_max_new_tokens") is True or generation.get("finish_reason") == "MAX_NEW_TOKENS":
        errors.append("STAGE2_TOKEN_CONSTRAINT_TOKEN_LIMIT")
    elif generation.get("finish_reason") != "EOS_TOKEN" or generation.get("reached_max_new_tokens") is not False:
        errors.append("STAGE2_TOKEN_CONSTRAINT_EOS_NOT_CONFIRMED")
    if grammar.prefix_state(raw).status != "COMPLETE":
        errors.append("STAGE2_TOKEN_CONSTRAINT_WIRE_FORMAT_INVALID")
    try:
        value = strict_json_loads(raw, error_code="STAGE2_CONSTRAINED_JSON")
        canonical_json(value).encode("utf-8")
    except (ValueError, RecursionError):
        errors.append("STAGE2_CONSTRAINED_JSON_INVALID")
    else:
        errors.extend("STAGE2_CONSTRAINED_SCHEMA:" + error for error in shape_errors(value, MODEL_SCHEMA))
    return errors
