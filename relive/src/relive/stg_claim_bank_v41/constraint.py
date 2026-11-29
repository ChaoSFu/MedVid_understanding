"""The finite output language for STG's question-bound claim templates."""
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
import json
import re

from relive.storage.artifacts import stable_hash
from relive.v2.token_json_constraint import IMPLEMENTATION_VERSION, PrefixState

from .contract import GRAMMAR_VERSION, PLAN_STATUSES, SAME_INSTANCE, SLOT_PURPOSES, VISIBLE


_INVALID = object()


def _compact(value):
    return json.dumps(value, separators=(",", ":"))


def _subsets(items):
    return (subset for count in range(len(items) + 1) for subset in combinations(items, count))


def _prefix_branches(branches):
    """Share common literal prefixes; a None state is the completed object."""
    if len(branches) == 1:
        text, state = branches[0]
        for char in reversed(text):
            state = {char: state}
        return state
    groups = defaultdict(list)
    for text, state in branches:
        if not text:
            raise ValueError("STG_GRAMMAR_BRANCH_AMBIGUOUS")
        groups[text[0]].append((text[1:], state))
    return {char: _prefix_branches(group) for char, group in groups.items()}


class STGClaimJsonGrammar:
    """Fixed claim order and bounded choices, compiled from the public plan."""

    grammar_version = GRAMMAR_VERSION
    implementation_version = IMPLEMENTATION_VERSION

    def __init__(self, requirement_ids, same_instance_allowed):
        ids = tuple(requirement_ids)
        if (len(ids) > 6 or any(not isinstance(rid, str) or not re.fullmatch(r"R[1-6]", rid) for rid in ids)
                or len(set(ids)) != len(ids) or type(same_instance_allowed) is not bool):
            raise ValueError("STG_TOKEN_GRAMMAR_INPUT_INVALID")
        ids = tuple(sorted(ids))
        purposes = SLOT_PURPOSES if same_instance_allowed else SLOT_PURPOSES[:1]
        self.spec = {
            "grammar_version": self.grammar_version,
            "implementation_version": self.implementation_version,
            "surface": "compact_json_only",
            "plan_statuses": list(PLAN_STATUSES),
            "requirement_ids": list(ids),
            "claim_order": [VISIBLE, SAME_INSTANCE] if same_instance_allowed else [VISIBLE],
            "slot_order": list(purposes),
            "allow_trailing_text": False,
        }
        self.spec_sha256 = stable_hash(self.spec)

        slot_arrays = []
        for subset in _subsets(purposes):
            slots = [
                {"slot_id": f"S{i}", "purpose": purpose, "status": "UNBOUND"}
                for i, purpose in enumerate(subset, 1)
            ]
            slot_arrays.append((',"unresolved_slots":' + _compact(slots) + "}", None))
        tail = _prefix_branches(slot_arrays)
        requirement_arrays = [_compact(subset) for subset in _subsets(ids)]

        def claim(claim_id, predicate, continuation):
            start = f'{{"claim_id":"{claim_id}","predicate":"{predicate}","requirement_ids":'
            link_choices = _prefix_branches([(array + "}", continuation) for array in requirement_arrays])
            return _prefix_branches([(start, link_choices)])

        visible_endings = [("]", tail)]
        if same_instance_allowed:
            association = claim("H2", SAME_INSTANCE, _prefix_branches([("]", tail)]))
            visible_endings.append((",", association))
        visibility = claim("H1", VISIBLE, _prefix_branches(visible_endings))
        self._start = _prefix_branches([
            (f'{{"plan_status":"{status}","claims":[' + ("]" if status == "UNABLE_TO_PLAN" else ""),
             tail if status == "UNABLE_TO_PLAN" else visibility)
            for status in PLAN_STATUSES
        ])

    @classmethod
    def for_row(cls, row):
        return cls(
            [item["requirement_id"] for item in row["requirements"]],
            row["query_scope"]["same_instance_allowed"],
        )

    def identity(self):
        return {
            "enforcement": "ACTUAL_GENERATE_LOGITS_MASK_WITH_FAIL_CLOSED_PREFIX_GRAMMAR",
            "grammar_version": self.grammar_version,
            "implementation_version": self.implementation_version,
            "grammar_spec_sha256": self.spec_sha256,
            "grammar_spec": self.spec,
        }

    def _state_after(self, text):
        if not isinstance(text, str):
            return _INVALID
        state = self._start
        for char in text:
            if state is None:
                return _INVALID
            state = state.get(char, _INVALID)
            if state is _INVALID:
                return _INVALID
        return state

    def prefix_state(self, text):
        state = self._state_after(text)
        if state is _INVALID:
            return PrefixState("INVALID", "STG_JSON_GRAMMAR_VIOLATION")
        return PrefixState("COMPLETE" if state is None else "PREFIX")

    def next_characters(self, text):
        state = self._state_after(text)
        return set(state) if state is not None and state is not _INVALID else set()


def completion_errors(grammar, raw, generation_metadata, constraint_metadata):
    """Check the decoder's completion evidence and the returned bytes independently."""
    errors = []
    execution = constraint_metadata.get("execution")
    binding = constraint_metadata.get("binding")
    if not isinstance(execution, dict) or not isinstance(binding, dict):
        return ["STG_TOKEN_CONSTRAINT_METADATA_MISSING"]
    if (binding.get("grammar_spec_sha256") != grammar.spec_sha256
            or execution.get("grammar_spec_sha256") != grammar.spec_sha256):
        errors.append("STG_TOKEN_CONSTRAINT_BINDING_MISMATCH")
    if "constraint_failure" not in execution or execution["constraint_failure"] is not None:
        errors.append("STG_TOKEN_CONSTRAINT_EXECUTION_FAILED")
    if execution.get("final_prefix_status") != "COMPLETE" or grammar.prefix_state(raw).status != "COMPLETE":
        errors.append("STG_TOKEN_CONSTRAINT_INCOMPLETE_OR_INVALID")
    if not isinstance(raw, str) or execution.get("generated_text_sha256") != sha256(raw.encode("utf-8")).hexdigest():
        errors.append("STG_TOKEN_CONSTRAINT_TEXT_HASH_MISMATCH")
    if generation_metadata.get("reached_max_new_tokens") is True or generation_metadata.get("finish_reason") == "MAX_NEW_TOKENS":
        errors.append("STG_TOKEN_CONSTRAINT_TOKEN_LIMIT")
    elif generation_metadata.get("finish_reason") != "EOS_TOKEN" or generation_metadata.get("reached_max_new_tokens") is not False:
        errors.append("STG_TOKEN_CONSTRAINT_EOS_NOT_CONFIRMED")
    return errors
