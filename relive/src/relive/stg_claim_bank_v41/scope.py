"""Compile the literal target and query grid from public MedVidU STG questions."""
import re
from decimal import Decimal


_SECONDS = r"seconds?"
_NUMBER = r"\d{1,8}(?:\.\d{1,6})?"
_START = rf"(?P<start>{_NUMBER})"
_END = rf"(?P<end>{_NUMBER})"
_STEP = rf"(?P<step>{_NUMBER})\s+{_SECONDS}"
# Preserve the given label, including laterality and punctuation inside labels
# such as "Suture, Suture Needle". Do not infer aliases from clinical context.
_TARGET = r"(?:the\s+)?(?P<target>[\w][\w \t,'’/()-]*?)"
_FROM = rf"from\s+{_START}\s+to\s+{_END}\s+{_SECONDS}"
_BETWEEN = rf"between\s+{_START}(?:\s+{_SECONDS})?\s+and\s+{_END}\s+{_SECONDS}"
_PATTERNS = {
    "TRACK": rf"track\s+{_TARGET}\s+{_FROM},\s+predicting its location every\s+{_STEP}",
    "POSITIONS": rf"list the positions of\s+{_TARGET}\s+{_BETWEEN},\s+sampled every\s+{_STEP}",
    "BOXES_BETWEEN": rf"give the bounding boxes for\s+{_TARGET}\s+at every\s+{_STEP}\s+{_BETWEEN}",
    "BOXES_FROM": rf"what are the bounding boxes of\s+{_TARGET}\s+sampled every\s+{_STEP}\s+{_FROM}",
    "WHERE_IS": rf"{_BETWEEN},\s+where is\s+{_TARGET}\s+every\s+{_STEP}",
}
_PATTERNS = {name: re.compile(pattern + r"[.?]?", re.IGNORECASE) for name, pattern in _PATTERNS.items()}
_MAX_QUERY_TIMES = 4096


def scope_from_question(question):
    """Resolve a unique supported request, without reading media metadata or answers."""
    unresolved = {
        "status": "UNRESOLVED",
        "source": "QUESTION",
        "target_label": None,
        "question_quote": None,
        "request_pattern": None,
        "start_seconds": None,
        "end_seconds": None,
        "stride_seconds": None,
        "query_times_seconds": [],
        "same_instance_allowed": False,
        "frame_binding": "UNBOUND",
    }
    sentences = re.split(r"(?<=[.!?])\s+|\n+|<video>", question.strip())
    matches = []
    for sentence in sentences:
        quote = sentence.strip()
        for name, pattern in _PATTERNS.items():
            match = pattern.fullmatch(quote)
            if match:
                matches.append((name, quote, match))
    if len(matches) != 1:
        reason = "AMBIGUOUS_STG_REQUEST" if matches else "UNRECOGNIZED_STG_REQUEST"
        return {**unresolved, "reason": reason}

    name, quote, match = matches[0]
    target = match["target"]
    if re.search(r"\b(?:from|between|at|every)\s+\d", target, re.I):
        return {**unresolved, "reason": "AMBIGUOUS_STG_TARGET", "question_quote": quote}
    start, end, stride = (Decimal(match[k]) for k in ("start", "end", "step"))
    if stride <= 0 or start > end:
        return {**unresolved, "reason": "INVALID_STG_QUERY_GRID", "question_quote": quote}
    count = int((end - start) // stride) + 1
    if count > _MAX_QUERY_TIMES:
        return {**unresolved, "reason": "STG_QUERY_GRID_TOO_LARGE", "question_quote": quote}
    times = [float(start + i * stride) for i in range(count)]
    return {
        **unresolved,
        "status": "QUESTION_BOUND",
        "reason": None,
        "target_label": target,
        "question_quote": quote,
        "request_pattern": name,
        "start_seconds": float(start),
        "end_seconds": float(end),
        "stride_seconds": float(stride),
        "query_times_seconds": times,
        "same_instance_allowed": name == "TRACK" and len(times) >= 2,
    }
