"""Extract target declarations from the visible question text alone."""

import re
import unicodedata


TASKS = ("tal", "dense_captioning_gpt", "dense_captioning_gemini")
COMPLETE = "COMPLETE"
REVIEW = "TARGET_EXTRACTION_REVIEW_REQUIRED"
OPEN = "OPEN_EVENT_DISCOVERY"

_LABEL = r"(?P<label>[^.!?\n]+?)"
_TAL = tuple(re.compile(p, re.I) for p in (
    rf"\bwhen\s+(?:does|did)\s+{_LABEL}\s+(?:happen|occur|take place)(?:\s+in\s+(?:the|this)\s+(?:video|clip|footage))?\s*(?=[.!?]|$)",
    rf"\bwhat\s+is\s+the\s+(?:time\s+span|time\s+interval|time\s+range)\s+(?:of|for)\s+{_LABEL}\s*(?=[.!?]|$)",
    rf"\bwhen\s+can\s+I\s+see\s+{_LABEL}(?:\s+in\s+(?:the|this)\s+(?:video|clip|footage))?\s*(?=[.!?]|$)",
    rf"\b(?:find|locate|identify)\s+(?:the\s+)?(?:segment\(s\)|segments?|intervals?)\s+(?:in\s+which|where)\s+{_LABEL}\s+(?:happens?|occurs?|takes? place)\s*(?=[.!?]|$)",
))
_DENSE_CUE = re.compile(
    r"\b(?:find\s+(?:all\s+)?occurrences\s+of|all\s+occurrences\s+of|events?\s+matching|"
    r"actions?\s+from\s+(?:this\s+list\s*:\s*|(?!(?:the|this|that)\s+(?:provided\s+|above\s+)?list\b)(?=\S))|"
    r"restricted\s+to\s+(?:actions?|events?)\s+in|"
    r"(?P<list_heading>(?:the\s+)?following\s+(?:action\s+categories|event\s+categories|actions?|events?|steps?)\s*:|"
    r"(?:candidate|allowed)\s+(?:actions?|events?|event\s+categories)\s*(?:are\b|include\b|:))|"
    r"(?:actions?|events?)\s+to\s+(?:detect|find|caption)\s*:)", re.I,
)
_POSSIBLE_ACTIONS = re.compile(
    r"\b(?:possible|candidate|allowed|following)\s+(?:actions?|steps?|events?|phases?)\s*(?:include\b|are\b|:)|"
    r"\bpossible\s+(?:actions?|events?)\s+in\s+(?:the|this)\s+(?:video|clip)\s+include\b|"
    r"\b(?:actions?|events?)\s+such\s+as\b|"
    r"\b(?:actions?|steps?|events?|phases?)\s+that\s+(?:may|can)\s+(?:occur|appear)"
    r"(?:\s+in\s+(?:the|this)\s+(?:video|clip))?\s+(?:are|include)\s*:|"
    r"\b(?:procedure|video|clip)\s+may\s+(?:involve|include)\s*:", re.I,
)
_STOP = re.compile(
    r"\band\s+(?:list|return|report|provide|give)\s+(?:them|each|their|the\s+(?:results?|segments?|timestamps?))\b|"
    r"(?:[.!?;]\s*|\n\s*)(?=(?:for\s+each|return|skip|omit|output|give|provide|report|include|any\s+content)\b)", re.I,
)
_REQUEST = re.compile(r"\b(?:find|detect|identify|list|locate|caption|report|summarize|return|select|restrict)\b", re.I)
_QUOTED = re.compile(r'''(?<!\w)(?:'(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*"|“[^”]*”|‘[^’]*’)''')
_NUMBER = re.compile(r"(?:\(\d+\)|\d+[.)])\s+")
_OUTPUT_NAMES = {"start", "end", "start time", "end time", "timestamp", "time span", "time interval",
                 "description", "caption", "event description", "coordinates", "bbox", "label", "event label"}
_NON_LABEL = re.compile(r"\b(?:timestamps?|coordinates?)\s+\d|^(?:and|or|etc|other\s+actions|unknown|no\s+event|it)\s*$", re.I)


def normalized_label(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold(), re.UNICODE))


def _trim(q, start, end, chars=" \t\r\n:.,;!?"):
    while start < end and q[start] in chars:
        start += 1
    while end > start and q[end - 1] in chars:
        end -= 1
    return start, end


def _label_span(q, start, end):
    start, end = _trim(q, start, end)
    wrappers = {"'": "'", '"': '"', "“": "”", "‘": "’"}
    if end > start + 1 and wrappers.get(q[start]) == q[end - 1]:
        start, end = _trim(q, start + 1, end - 1)
    text = q[start:end]
    key = normalized_label(text)
    if (not key or key in _OUTPUT_NAMES or len(text) > 180 or not any(c.isalpha() for c in text)
            or any(c in text for c in "[];\n") or _NON_LABEL.search(text)):
        return None
    return start, end


def _list(q, start, end):
    start, end = _trim(q, start, end)
    if start == end:
        return [], "ENUMERATION", "EMPTY_EVENT_LIST"
    if q[start] == "[":
        close = q.find("]", start + 1, end)
        if close < 0 or "[" in q[start + 1:close]:
            return [], "ENUMERATION", "MALFORMED_BRACKET_LIST"
        if q[close + 1:end].strip(" \t\r\n.,؛;!?"):
            return [], "ENUMERATION", "UNPARSED_TEXT_AFTER_BRACKET_LIST"
        start, end = start + 1, close
    text = q[start:end]
    masked = list(text)
    for match in _QUOTED.finditer(text):
        masked[match.start():match.end()] = " " * (match.end() - match.start())
    masked = "".join(masked)
    disjunction = bool(re.search(r"(?<!\S)or(?!\S)", masked, re.I))
    # Delimiters in quoted labels are kept. Bare internal "and" can be part of
    # a benchmark label, e.g. an action involving two instruments.
    stops = [(m.start(), m.end()) for m in re.finditer(r"[,;\n]|(?<!\S)or(?!\S)", masked, re.I)]
    stops += [(m.start(), m.end()) for m in _NUMBER.finditer(masked)]
    pieces = []
    left = 0
    for begin, right in sorted(stops):
        if begin < left:
            continue
        pieces.append((left, begin))
        left = right
    pieces.append((left, len(text)))
    result = []
    for a, b in pieces:
        a, b = _trim(q, start + a, start + b)
        connective = re.match(r"(?:and|or)\s+", q[a:b], re.I)
        if connective:
            a += connective.end()
        if a >= b:
            continue  # Numbered items or Oxford-comma conjunctions.
        item = _label_span(q, a, b)
        if item is None:
            return [], "DISJUNCTIVE" if disjunction else "ENUMERATION", "INVALID_EVENT_LABEL"
        result.append(item)
    return result, "DISJUNCTIVE" if disjunction else "ENUMERATION", None if result else "EMPTY_EVENT_LIST"


def _lists_from_cues(q, pattern):
    lists = []
    for cue in pattern.finditer(q):
        if cue["list_heading"]:
            prefix = re.split(r"[.!?\n]", q[:cue.start()])[-1].strip()
            if prefix and not _REQUEST.search(prefix):
                continue
        # "Find all occurrences of" also matches its shorter suffix in the
        # alternation, but regex iteration consumes it as a single anchor.
        end = _STOP.search(q, cue.end())
        boundary = end.start() if end else len(q)
        labels, semantics, error = _list(q, cue.end(), boundary)
        lists.append((cue.span(), labels, semantics, error))
    return lists


def _record(q, spans):
    result, positions = [], {}
    for a, b in spans:
        label = q[a:b]
        # Preserve distinctly written labels, including medically similar ones.
        key = unicodedata.normalize("NFKC", " ".join(label.split())).casefold()
        if key in positions:
            result[positions[key]]["duplicate_source_spans"].append([a, b])
            continue
        positions[key] = len(result)
        result.append({"event_id": f"E{len(result) + 1}", "label": label, "source": "QUESTION_EXPLICIT",
                       "source_quote": label, "source_span": [a, b], "normalized_label": normalized_label(label),
                       "duplicate_source_spans": []})
    return result


def _named_coordination(label, candidates):
    if normalized_label(label) in {normalized_label(c) for c in candidates}:
        return True
    # A repeated instrumental qualifier can join two arguments of one event.
    # Require the exact qualifier in the question's own candidate inventory.
    match = re.search(r"\bwith\s+[^,;]+\s+and\s+[^,;]+$", label, re.I)
    if not match:
        return False
    qualifier = " " + normalized_label(match[0])
    return any(normalized_label(candidate).endswith(qualifier) for candidate in candidates)


def extract_targets(question, qa_type):
    if qa_type not in TASKS or not isinstance(question, str) or not question.strip():
        raise ValueError("PUBLIC_TAL_OR_DENSE_QUESTION_REQUIRED")
    result = {"format": "relive-event-target-set-v1", "task_type": "tal" if qa_type == "tal" else "dense_captioning",
              "target_extraction_status": REVIEW, "event_targets": [], "list_semantics": None,
              "explicit_list_detected": False, "ambiguous": False, "reason": None,
              "query_source_span": None, "non_target_candidates": []}
    if qa_type == "tal":
        matches = sorted((m for pattern in _TAL for m in pattern.finditer(question)), key=lambda m: m.start())
        spans = [_label_span(question, *m.span("label")) for m in matches]
        if not spans or any(span is None for span in spans):
            return {**result, "reason": "NO_UNAMBIGUOUS_TAL_QUERY_CLAUSE"}
        distinct = {normalized_label(question[a:b]) for a, b in spans}
        if len(distinct) != 1 or any(re.search(r"(?<!\S)or(?!\S)", question[a:b], re.I) for a, b in spans):
            return {**result, "ambiguous": True, "reason": "MULTIPLE_POSSIBLE_TAL_TARGETS"}
        candidate_spans = set()
        for cue in _POSSIBLE_ACTIONS.finditer(question[:matches[0].start()]):
            end = question.find(".", cue.end(), matches[0].start())
            boundary = matches[0].start() if end < 0 else end
            parsed, _, error = _list(question, cue.end(), boundary)
            if not error:
                candidate_spans.update(parsed)
        neighbors = [r for r in _record(question, sorted(candidate_spans)) if r["normalized_label"] not in distinct]
        targets = _record(question, spans)
        if len(targets) != 1:
            return {**result, "ambiguous": True, "reason": "MULTIPLE_POSSIBLE_TAL_TARGETS"}
        if (re.search(r"\s+and\s+", targets[0]["label"], re.I)
                and not _named_coordination(targets[0]["label"], [question[a:b] for a, b in candidate_spans])):
            return {**result, "ambiguous": True, "reason": "TAL_CONJUNCTION_WITHOUT_NAMED_CANDIDATE"}
        return {**result, "event_targets": targets, "target_extraction_status": COMPLETE,
                "list_semantics": "UNIQUE", "query_source_span": list(matches[0].span()),
                "non_target_candidates": [{"label": r["label"], "source_span": r["source_span"]} for r in neighbors]}

    found = _lists_from_cues(question, _DENSE_CUE)
    if not found:
        # Explicit-looking but unrecognized event-list syntax stays reviewable.
        suspicious = re.search(r"\b(?:event|action)\s+(?:categories|classes|labels|list)\s*(?::|=|\[)|"
                               r"\b(?:events?|actions?)\s+(?:from|in)\s*\[", question, re.I)
        return {**result, "target_extraction_status": REVIEW if suspicious else OPEN,
                "explicit_list_detected": bool(suspicious),
                "reason": "UNSUPPORTED_EXPLICIT_ENUMERATION" if suspicious else "NO_EXPLICIT_EVENT_ENUMERATION"}
    if any(row[3] for row in found):
        return {**result, "explicit_list_detected": True, "reason": next(row[3] for row in found if row[3])}
    signatures = {tuple(question[a:b].casefold() for a, b in spans) for _, spans, _, _ in found}
    if len(signatures) != 1:
        return {**result, "explicit_list_detected": True, "ambiguous": True, "reason": "CONFLICTING_EVENT_LISTS"}
    cue, spans, semantics, _ = found[0]
    return {**result, "explicit_list_detected": True, "event_targets": _record(question, spans),
            "target_extraction_status": COMPLETE, "list_semantics": semantics,
            "query_source_span": [cue[0], spans[-1][1]]}
