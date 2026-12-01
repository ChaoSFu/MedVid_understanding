"""The same tight-box output contract for both STG question-answering arms."""
from __future__ import annotations

import json

from relive.spatial import normalized_1000_to_region, normalized_to_pixel_bbox
from relive.spatial_reliability.proposal_constraint import ProposalJsonGrammar
from relive.storage.artifacts import canonical_json, stable_hash
from relive.v2.token_json_constraint import IMPLEMENTATION_VERSION, PrefixState


VERSION = "relive-stg-qa-ab-v1"
MAX_IMAGES = 8
MAX_ANSWER_TOKENS = 384
ARMS = ("A", "B")
ANSWER_GRAMMAR = "relive-stg-ordered-box-list-v1"

INSTRUCTIONS = (
    "Answer the original surgical video localization question using the supplied original images. "
    "Images are in chronological order with the timestamps listed below. For each supplied image, "
    "locate the target instance in that image and predict one tight bounding box around its visible "
    "extent. Use surrounding context and the sequence when needed to identify the target. For a "
    "tracking question, maintain instance identity when the images let you resolve it. "
    "If the target is absent, occluded beyond localization, or ambiguous, return null for that image."
)
HINT_INSTRUCTIONS = (
    "ReliVE proposes the following search regions for some images. They are fallible and can contain "
    "extra context or point to a different instance. Reinspect the whole original image for the "
    "requested target. Use the cues to direct attention and localize a fresh, tight box. "
    "All region coordinates below are relative to the original image, on the 0–1000 scale."
)
OUTPUT_INSTRUCTIONS = (
    'Reply with compact JSON only, for example {"boxes":[[100,120,210,340],null]}. '
    "Return exactly one entry per supplied image, in image order. Each non-null entry contains four "
    "integers [x1,y1,x2,y2] on the 0–1000 scale of that original image, with top-left then "
    "bottom-right and strictly ordered endpoints. No additional keys, text, or formatting."
)


class AnswerGrammar:
    """Recognize prefixes of a fixed-length JSON list of boxes or nulls."""

    grammar_version = ANSWER_GRAMMAR
    implementation_version = IMPLEMENTATION_VERSION

    def __init__(self, count: int):
        if type(count) is not int or not 1 <= count <= MAX_IMAGES:
            raise ValueError("STG_QA_BOX_COUNT_OUT_OF_RANGE")
        self.count = count
        self.spec = {"version": self.grammar_version, "key": "boxes", "slots": count,
                     "entry": "four_integers_0_to_1000_or_null", "surface": "compact_ascii_json"}
        self.spec_sha256 = stable_hash(self.spec)

    def identity(self) -> dict:
        return {"grammar_version": self.grammar_version, "implementation_version": self.implementation_version,
                "grammar_spec": self.spec, "grammar_spec_sha256": self.spec_sha256}

    def prefix_state(self, text: str) -> PrefixState:
        if not isinstance(text, str) or not text.isascii():
            return PrefixState("INVALID", "ASCII_JSON_REQUIRED")
        literal = ProposalJsonGrammar._literal
        number = ProposalJsonGrammar._number
        start = literal(text, 0, '{"boxes":[')
        if start is None:
            return PrefixState("INVALID", "BOX_LIST_REQUIRED")
        pos, pending = start
        if pending:
            return PrefixState("PREFIX")
        for slot in range(self.count):
            if pos == len(text):
                return PrefixState("PREFIX")
            if text[pos] == "n":
                token = literal(text, pos, "null")
                if token is None:
                    return PrefixState("INVALID", "INVALID_NULL")
                pos, pending = token
                if pending:
                    return PrefixState("PREFIX")
            elif text[pos] == "[":
                pos += 1
                for axis in range(4):
                    token = number(text, pos)
                    if token is None:
                        return PrefixState("INVALID", "INVALID_COORDINATE")
                    pos, pending = token
                    if pending:
                        return PrefixState("PREFIX")
                    token = literal(text, pos, "," if axis < 3 else "]")
                    if token is None:
                        return PrefixState("INVALID", "INVALID_BOX_DELIMITER")
                    pos, pending = token
                    if pending:
                        return PrefixState("PREFIX")
            else:
                return PrefixState("INVALID", "BOX_OR_NULL_REQUIRED")
            token = literal(text, pos, "," if slot + 1 < self.count else "]}")
            if token is None:
                return PrefixState("INVALID", "INVALID_BOX_LIST_LENGTH")
            pos, pending = token
            if pending:
                return PrefixState("PREFIX")
        return PrefixState("COMPLETE") if pos == len(text) else PrefixState("INVALID", "TRAILING_TEXT")

    def next_characters(self, text: str) -> set[str]:
        if self.prefix_state(text).status != "PREFIX":
            return set()
        return {ch for ch in '{}[]":,0123456789boxesnul'
                if self.prefix_state(text + ch).status != "INVALID"}


def answer_request(question: dict, frames: list[dict], *, use_hints: bool) -> tuple[dict, AnswerGrammar]:
    grammar = AnswerGrammar(len(frames))
    schedule = [{"image": i, "clip_seconds": frame["query_time_seconds"]}
                for i, frame in enumerate(frames, 1)]
    parts = [
        INSTRUCTIONS, "Original question:\n" + question["question"].removeprefix("<video>").strip(),
        "Image schedule:\n" + canonical_json(schedule),
    ]
    if use_hints:
        hints = [{"image": i, "clip_seconds": frame["query_time_seconds"],
                  "search_regions": frame["hints_0_1000"]}
                 for i, frame in enumerate(frames, 1) if frame["hints_0_1000"]]
        if hints:
            parts.extend((HINT_INSTRUCTIONS, canonical_json(hints)))
    parts.append(OUTPUT_INSTRUCTIONS)
    request = {"stage": "relive_stg_qa_answer", "prompt_version": VERSION, "prompt": "\n\n".join(parts),
               "image_paths": [frame["frame_path"] for frame in frames],
               "frame_ids": [frame["sample_id"] for frame in frames],
               "token_constraint_identity": grammar.identity()}
    return request, grammar


def parse_slot(box: list[int] | None, frame: dict) -> dict:
    if box is None:
        return {"status": "ABSTAIN", "xyxy_0_1000": None, "xyxy_pixels": None}
    try:
        region = normalized_1000_to_region(box)
        pixels = normalized_to_pixel_bbox(region, frame["frame_width"], frame["frame_height"])
    except ValueError:
        return {"status": "INVALID_BOX_GEOMETRY", "xyxy_0_1000": box, "xyxy_pixels": None}
    return {"status": "PREDICTED", "xyxy_0_1000": box, "xyxy_pixels": list(pixels)}


def decode_boxes(call: dict, grammar: AnswerGrammar, *, constrained: bool) -> tuple[list | None, str]:
    if call["execution_status"] != "OK":
        return None, call["failure_reason"] or "INFERENCE_FAILED"
    raw = call["raw_text"]
    if constrained:
        execution = (call.get("constraint_metadata") or {}).get("execution", {})
        generation = call.get("generation_metadata") or {}
        if execution.get("constraint_failure") or execution.get("final_prefix_status") != "COMPLETE":
            return None, execution.get("constraint_failure") or "CONSTRAINT_INCOMPLETE"
        if generation.get("reached_max_new_tokens") or generation.get("finish_reason") != "EOS_TOKEN":
            return None, "OUTPUT_TOKEN_LIMIT_OR_UNEXPECTED_STOP"
    if grammar.prefix_state(raw).status != "COMPLETE":
        return None, "ANSWER_CONTRACT_INVALID"
    return json.loads(raw)["boxes"], "OK"
