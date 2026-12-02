"""Apply only unambiguous fixes to the typed V4.2.2 response envelope."""

import re

from relive.claim_planner.contract import shape_errors
from relive.stage2_target_aware_v422.contract import ROOT_SCHEMA
from relive.storage.artifacts import canonical_json, stable_hash
from relive.v2.task_selection import strict_json_loads

_METADATA = ("requirement_issues", "unresolved_targets")
# Consume an entire JSON string before considering structural punctuation.
_TOKEN = re.compile(r'"(?:[^"\\]|\\[\s\S])*"|[{}\[\],]')
_METADATA_KEY = re.compile(r'\s*"(?:requirement_issues|unresolved_targets)"\s*:')


def _read(raw):
    return strict_json_loads(raw, error_code="V423_JSON")


def _closing_brace_positions(raw):
    stack, positions = [], []
    for match in _TOKEN.finditer(raw):
        token = match[0]
        if token in ("{", "["):
            stack.append(token)
        elif token in ("}", "]"):
            if not stack or stack.pop() != ("{" if token == "}" else "["):
                return []
        elif token == "," and stack == ["{", "{"] and _METADATA_KEY.match(raw, match.end()):
            positions.append(match.start())
    return positions if stack == ["{"] else []


def _record(raw, normalized, method, edits=()):
    return normalized, {
        "method": method,
        "source_raw_response_sha256": stable_hash(raw),
        "normalized_response_sha256": stable_hash(normalized),
        "edits": list(edits),
    }


def _repairable_payload(value):
    if shape_errors(value, ROOT_SCHEMA):
        return None
    # Ensure every candidate can survive a UTF-8 JSON artifact round trip.
    encoded = canonical_json(value)
    encoded.encode("utf-8")
    return encoded


def normalize_output(raw):
    """Return the text for validation and a replayable edit audit."""
    try:
        value = _read(raw)
    except (ValueError, RecursionError):
        successes = []
        for offset in _closing_brace_positions(raw):
            candidate = raw[:offset] + "}" + raw[offset:]
            try:
                if _repairable_payload(_read(candidate)) is not None:
                    successes.append((offset, candidate))
            except (ValueError, RecursionError):
                continue
        if len(successes) == 1:
            offset, candidate = successes[0]
            return _record(raw, candidate, "INSERT_CLAIMS_CLOSING_BRACE",
                           [{"op": "insert", "char_offset": offset, "text": "}"}])
        return _record(raw, raw, "UNREPAIRED")
    if not shape_errors(value, ROOT_SCHEMA):
        return _record(raw, raw, "UNCHANGED")
    if isinstance(value, dict) and set(value) == {"claims"}:
        claims = value["claims"]
        if isinstance(claims, dict) and set(_METADATA).issubset(claims):
            payload = {"claims": {k: v for k, v in claims.items() if k not in _METADATA},
                       **{k: claims[k] for k in _METADATA}}
            try:
                normalized = _repairable_payload(payload)
            except (ValueError, RecursionError):
                return _record(raw, raw, "UNREPAIRED")
            if normalized is not None:
                return _record(raw, normalized, "MOVE_METADATA_OUT_OF_CLAIMS",
                               [{"op": "move", "from": "/claims/" + k, "path": "/" + k} for k in _METADATA])
    return _record(raw, raw, "UNREPAIRED")
