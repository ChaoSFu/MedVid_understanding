"""Freeze public Dense Captioning targets and conservative Stage 1 associations."""

from collections import Counter
from pathlib import Path
import re

from relive.claim_revalidation.offline import digest, read_json, write
from relive.hypothesis_graph.sources import rows
from relive.stage2_single_pass_v41.storage import seal, verify
from relive.stage2_target_aware_v42.sources import (
    EXPECTED, _checked_bank, _plan, _questions, fresh_output,
)
from relive.stage2_target_aware_v42.targets import COMPLETE, OPEN, extract_targets, normalized_label
from relive.storage.artifacts import stable_hash
from relive.tal_v43_mc.contract import CONFIG_SHA256
from relive.tal_v44.contract import protocol as sg_protocol

VERSION = "relive-dense-event-planning-v1"
TASKS = ("dense_captioning_gpt", "dense_captioning_gemini")
ARMS = ("DC1", "DC2", "DC3")
SMOKE = {2790, 2791, 3540, 3541}
DESCRIPTION = re.compile(r"\b(?:captions?|captioning|describe|descriptions?)\b", re.I)


def public_event_set(question, qa_type):
    extracted = extract_targets(question, qa_type)
    status = extracted["target_extraction_status"]
    if status != COMPLETE:
        return ("C" if status == OPEN else "REVIEW_REQUIRED"), extracted
    start, end = extracted["query_source_span"]
    prefix = re.split(r"[.!?\n]", question[:start])[-1]
    return ("B" if DESCRIPTION.search(prefix + " " + question[end:]) else "A"), extracted


def associate(requirement, events):
    text = " " + normalized_label(requirement["description"]) + " "
    spans = []
    for event in events:
        label = normalized_label(event["label"])
        spans.extend((m.start(), m.end(), event["event_id"])
                     for m in re.finditer(r"(?<!\w)" + re.escape(label) + r"(?!\w)", text))
    # When one legal label contains another, the longest mention identifies
    # the named event. Equal-span duplicates remain ambiguous.
    matches = sorted({event_id for a, b, event_id in spans if not any(
        x <= a and b <= y and (x, y) != (a, b) for x, y, _ in spans
    )})
    return {"requirement_id": requirement["requirement_id"], "requirement": requirement,
            "target_ids": matches, "status": "ASSIGNED" if len(matches) == 1 else
            "MULTIPLE_EXPLICIT_TARGETS" if matches else "NO_EXACT_TARGET_MENTION"}


def audit(*, questions, plain_bank, output_dir, history_summary=None):
    questions, plain_bank = Path(questions).resolve(), Path(plain_bank).resolve()
    question_sha = digest(questions)
    public = _questions(questions, EXPECTED)
    bank, bank_source = _checked_bank(plain_bank, {r["sample_key"]: r for r in public}, rag=False)
    if bank_source["upstream_manifest_verified"] is not True:
        raise ValueError("DENSE_FROZEN_PLAIN_BANK_REQUIRED")
    inventory, associations = [], []
    per_type = {}
    for row in public:
        if row["qa_type"] not in TASKS:
            continue
        kind, extracted = public_event_set(row["question"], row["qa_type"])
        requirements, stage1_status = _plan(bank.get(row["sample_key"]), rag=False)
        events = extracted["event_targets"]
        links = [associate(r, events) for r in requirements or []]
        base = {**row, "task_type": kind, "extraction_status": extracted["target_extraction_status"],
                "extraction_reason": extracted["reason"], "stage1_status": stage1_status or "PLANNED", "events": events}
        inventory.append(base)
        associations.extend({**link, "sample_key": row["sample_key"], "source_record_index": row["source_record_index"]}
                            for link in links)
    for task in TASKS:
        group = [r for r in inventory if r["qa_type"] == task]
        per_type[task] = {
            "questions": len(group), "types": dict(Counter(r["task_type"] for r in group)),
            "targets": sum(len(r["events"]) for r in group),
            "events_per_question": dict(sorted(Counter(len(r["events"]) for r in group).items())),
            "repeated_label_mentions": sum(len(t["duplicate_source_spans"]) for r in group for t in r["events"]),
            "ambiguous_or_unsupported_explicit_questions": sum(r["task_type"] == "REVIEW_REQUIRED" for r in group),
            "stage1_statuses": dict(Counter(r["stage1_status"] for r in group)),
        }
    linked_events = {(r["sample_key"], r["target_ids"][0]) for r in associations if r["status"] == "ASSIGNED"}
    history = None
    if history_summary:
        source = Path(history_summary)
        history = {"status": "DESCRIPTIVE_ONLY", "sha256": digest(source),
                   "file_name": source.name, "recorded_format": read_json(source).get("format")}
    report = {"format": VERSION, "by_qa_type": per_type,
              "requirement_mapping": dict(Counter(r["status"] for r in associations)), "events_with_requirements": len(linked_events),
              "dc0": history or {"status": "NOT_RUN_HISTORICAL_REFERENCE_ONLY"},
              "source_questions_sha256": question_sha, "plain_stage1": bank_source,
              "type_c": "NOT_EVALUATED_VIDEO_DISCOVERY_REQUIRED", "gt_used": False, "model_calls_made": 0}
    if digest(questions) != question_sha or digest(plain_bank) != bank_source["sha256"]:
        raise ValueError("PUBLIC_DENSE_SOURCE_CHANGED")
    out = fresh_output(output_dir, questions, plain_bank, *([history_summary] if history_summary else []))
    out.mkdir(parents=True)
    write(out / "dense_target_inventory.jsonl", inventory, jsonl=True)
    write(out / "dense_event_requirement_mapping.jsonl", associations, jsonl=True)
    write(out / "audit_summary.json", report)
    lines = ["# Dense Captioning public task audit", "",
             "| Source | Questions | A | B | C | Explicit targets |",
             "|---|---:|---:|---:|---:|---:|"]
    for task, s in per_type.items():
        lines.append(f"| {task} | {s['questions']} | {s['types'].get('A',0)} | {s['types'].get('B',0)} "
                     f"| {s['types'].get('C',0)} | {s['targets']} |")
    lines += ["", "A asks for localization. B also requests a description. C requires visual event discovery.",
              "The pilot plans hypotheses for named events. Description slots are a later separate experiment.",
              "Stage 1 requirements are assigned only when a single declared event has an exact normalized mention.",
              "Generic and ambiguous requirements stay in the mapping audit without entering any event prompt.",
              "DC0 is a descriptive reference. The historical joint-output runs used different prompts, input policies and gates.", ""]
    (out / "dense_task_type_audit.md").write_text("\n".join(lines), encoding="utf-8")
    seal(out, format=VERSION + "-audit", dataset_sha256=public[0]["dataset_sha256"], audit=report)
    return report


def _legal_events(question, stored, declared):
    """Keep the declared identifiers, including separately declared same-name events."""
    allowed = {(tuple(span), event["label"]) for event in declared
               for span in (event["source_span"], *event["duplicate_source_spans"])}
    taken, ids = set(), set()
    last = -1
    for event in stored:
        if set(event) != {"event_id", "label", "source", "source_quote", "source_span", "normalized_label", "duplicate_source_spans"}:
            raise ValueError("FROZEN_DENSE_EVENT_FIELD_ALLOWLIST_REQUIRED")
        span, label = event["source_span"], event["label"]
        identity = (tuple(span), label)
        identifier = event["event_id"]
        if (identity not in allowed or identity in taken or span[0] <= last or question[slice(*span)] != label
                or event["source"] != "QUESTION_EXPLICIT" or not re.fullmatch(r"E[1-9][0-9]*", identifier)
                or identifier in ids):
            raise ValueError("FROZEN_DENSE_EVENT_PUBLIC_SPAN_OR_ID_MISMATCH")
        last = span[0]
        taken.add(identity)
        ids.add(identifier)
    bases = {(tuple(e["source_span"]),e["label"]) for e in declared}
    if not bases <= taken:
        raise ValueError("FROZEN_DENSE_DECLARATION_MISSING_TARGET")
    return stored


def _balanced(rows_, count=6):
    order = sorted(rows_, key=lambda r: (len(r["events"]), stable_hash([VERSION, r["sample_key"]])))
    if len(order) < count:
        raise ValueError("DENSE_DEV_POOL_TOO_SMALL")
    return [order[round(i * (len(order)-1)/(count-1))] for i in range(count)]


def prepare(*, audit_dir, frozen_dir, scope, output_dir):
    audited, cohort = verify(audit_dir), verify(frozen_dir)
    expected = "smoke6" if scope == "smoke" else "dev90"
    if scope not in {"smoke", "dev"} or cohort["cohort"] != expected or audited["format"] != VERSION + "-audit":
        raise ValueError("DENSE_FROZEN_COHORT_REQUIRED")
    inventory = {r["sample_key"]: r for r in rows(Path(audit_dir) / "dense_target_inventory.jsonl")}
    original_links = {}
    for link in rows(Path(audit_dir) / "dense_event_requirement_mapping.jsonl"):
        original_links.setdefault(link["sample_key"], []).append(link["requirement"])
    joined = []
    for old in rows(Path(frozen_dir) / "frozen_questions.jsonl"):
        if old["qa_type"] not in TASKS:
            continue
        public = inventory[old["sample_key"]]
        if any(old[k] != public[k] for k in ("question", "question_sha256", "source_record_index", "qa_type")):
            raise ValueError("DENSE_FROZEN_QUESTION_MISMATCH")
        declared = old["target_set"]["event_targets"]
        if old["target_set"]["target_extraction_status"] != public["extraction_status"]:
            raise ValueError("DENSE_FROZEN_EXTRACTION_STATUS_MISMATCH")
        events = _legal_events(public["question"], declared, public["events"])
        mapping = [associate(r, events) for r in original_links.get(public["sample_key"], [])]
        joined.append({**public, "events": events, "mapping": mapping})
    if scope == "smoke":
        if {r["source_record_index"] for r in joined} != SMOKE:
            raise ValueError("DENSE_SMOKE6_REFERENCE_QUESTION_SET_MISMATCH")
        selected = joined
    else:
        selected = [r for task in TASKS for r in _balanced([r for r in joined if r["qa_type"] == task
                    and r["source_record_index"] not in SMOKE and r["task_type"] in {"A", "B"}])]
    selected.sort(key=lambda r: r["source_record_index"])
    count = sum(len(r["events"]) for r in selected)
    mapped = sum(len({link["target_ids"][0] for link in r["mapping"] if link["status"] == "ASSIGNED"}) for r in selected)
    if verify(audit_dir)!=audited or verify(frozen_dir)!=cohort:
        raise ValueError("DENSE_FROZEN_INPUT_CHANGED")
    report = {"scope": scope, "question_count": len(selected), "event_count": count,
              "planned_call_ceiling": count * len(ARMS), "planned_distinct_requests": 2 * count + mapped,
              "events_with_assigned_requirements": mapped, "cohort_seal": cohort["manifest_sha256"],
              "audit_seal": audited["manifest_sha256"], "dataset_sha256": audited["dataset_sha256"],
              "selection": [r["source_record_index"] for r in selected],
              "selection_policy": "smoke6_dense_members" if scope == "smoke" else "six per qa_type across event-count ranks, stable question hash as tiebreaker",
              "gt_used": False, "model_calls_made": 0}
    out = fresh_output(output_dir, audit_dir, frozen_dir)
    out.mkdir(parents=True)
    write(out / "questions.jsonl", selected, jsonl=True)
    write(out / "prepare_summary.json", report)
    write(out / "dense_stage2_experiment_config.yaml", {**report, "checkpoint_config_sha256":CONFIG_SHA256,
          "sg1_protocol_sha256":sg_protocol()["protocol_sha256"], "direct_rag":False, "safety_scope":"TEXT_ONLY_UNVERIFIED"})
    seal(out, format=VERSION + "-experiment", binding=report)
    return report
