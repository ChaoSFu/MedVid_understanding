"""Deterministic prefix grammar for compact typed Stage 2 result instances."""

import json
import string

from relive.stage2_target_aware_v422.contract import CLAIM_TYPES, MODEL_SCHEMA
from relive.storage.artifacts import stable_hash
from relive.v2.token_json_constraint import PrefixState

GRAMMAR_VERSION = "relive-stage2-typed-json-grammar-v1"
IMPLEMENTATION_VERSION = "relive-stage2-cached-token-mask-v1"
BUCKETS = tuple(sorted(CLAIM_TYPES))
PROPERTIES = MODEL_SCHEMA["properties"]
ROLES = PROPERTIES["claims"]["properties"]["OBJECT"]["items"]["properties"]["role"]["enum"]
REASONS = PROPERTIES["unresolved_targets"]["items"]["properties"]["reason"]["enum"]


class State:
    """Literal edges and the optional transition for ordinary string content."""

    def __init__(self, edges=None):
        self.edges = {} if edges is None else edges
        self.string_content = None


_COMPLETE = State()


def advance(state, fragment):
    for char in fragment:
        successor = state.edges.get(char)
        if successor is None and char >= " " and char not in '"\\':
            successor = state.string_content
        if successor is None:
            return None
        state = successor
    return state


def _branches(options):
    start = State()
    for literal, tail in options:
        state = start
        for char in literal[:-1]:
            state = state.edges.setdefault(char, State())
        if literal[-1] in state.edges:
            raise ValueError("STAGE2_GRAMMAR_AMBIGUOUS_LITERAL")
        state.edges[literal[-1]] = tail
    return start


def _literal(text, tail):
    return _branches([(text, tail)])


def _string(tail):
    body = State({'"': tail})
    first = State()
    body.string_content = first.string_content = body
    unicode_tail = body
    for _ in range(4):
        unicode_tail = State(dict.fromkeys(string.hexdigits, unicode_tail))
    escape = State({**dict.fromkeys('"\\/bfnrt', body), "u": unicode_tail})
    first.edges["\\"] = body.edges["\\"] = escape
    return _literal('"', first)


def _identifier(prefix, tail):
    digits = State({'"': tail})
    digits.edges.update(dict.fromkeys(string.digits, digits))
    return _literal('"' + prefix, State(dict.fromkeys(string.digits[1:], digits)))


def _array(item, tail, *, empty=True):
    delimiter = State({"]": tail})
    head = item(delimiter)
    delimiter.edges[","] = head
    first = State({**head.edges, "]": tail}) if empty else head
    return _literal("[", first)


def _object(fields, tail):
    state = _literal("}", tail)
    for index, (key, value) in reversed(list(enumerate(fields))):
        delimiter = "," if index else "{"
        state = _literal(delimiter + json.dumps(key) + ":", value(state))
    return state


def _claim(tail):
    after_targets = _literal(',"text":', _string(_literal("}", tail)))
    multi_target = _array(lambda state: _identifier("E", state), after_targets, empty=False)
    one_target = _literal("[", _identifier("E", _literal("]", after_targets)))
    roles = _branches([(json.dumps(role) + ',"target_ids":', one_target if role == "TARGET" else multi_target)
                       for role in ROLES])
    requirements = _array(lambda state: _identifier("R", state), _literal(',"role":', roles))
    return _literal('{"claim_id":', _identifier("H", _literal(',"requirement_ids":', requirements)))


def _claims(tail):
    initial, continued = [("}", tail)], [("}", tail)]
    for kind in reversed(BUCKETS):
        group = json.dumps(kind) + ":"
        array = _array(_claim, _branches(continued))
        initial.append((group, array))
        continued.append(("," + group, array))
    return _literal("{", _branches(initial))


def _unresolved(tail):
    reason = lambda state: _branches([(json.dumps(value), state) for value in REASONS])
    return _object([("detail", _string), ("reason", reason), ("target_id", lambda state: _identifier("E", state))], tail)


def _issue(tail):
    return _object([("issue", _string), ("requirement_id", lambda state: _identifier("R", state))], tail)


class Stage2Grammar:
    grammar_version = GRAMMAR_VERSION
    implementation_version = IMPLEMENTATION_VERSION

    def __init__(self):
        self.spec = {"format": GRAMMAR_VERSION, "root_keys": sorted(PROPERTIES), "claim_type_keys": list(BUCKETS),
                     "wire_format": "COMPACT_JSON_LEXICOGRAPHIC_KEYS", "target_role_has_one_target_id": True,
                     "id_syntax": "POSITIVE_DECIMAL_IDS", "instance_schema_sha256": stable_hash(MODEL_SCHEMA),
                     "strict_schema_check_after_decoding": True}
        self.spec_sha256 = stable_hash(self.spec)
        self.start = _object([("claims", _claims), ("requirement_issues", lambda tail: _array(_issue, tail)),
                              ("unresolved_targets", lambda tail: _array(_unresolved, tail))], _COMPLETE)

    def identity(self):
        return {"enforcement": "ACTUAL_GENERATE_LOGITS_MASK_WITH_FAIL_CLOSED_PREFIX_GRAMMAR",
                "grammar_version": self.grammar_version, "implementation_version": self.implementation_version,
                "grammar_spec_sha256": self.spec_sha256, "grammar_spec": self.spec}

    def prefix_state(self, text):
        state = advance(self.start, text) if isinstance(text, str) else None
        if state is None:
            return PrefixState("INVALID", "STAGE2_TYPED_JSON_GRAMMAR_VIOLATION")
        return PrefixState("COMPLETE" if state is _COMPLETE else "PREFIX")
