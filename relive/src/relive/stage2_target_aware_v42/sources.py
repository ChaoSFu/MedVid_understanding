"""Public-question extraction and shared frozen requirements for every arm."""

from collections import Counter, defaultdict
import csv
from pathlib import Path
import re

from relive.claim_bank.contracts_v11 import parse as parse_requirements
from relive.claim_revalidation.offline import digest, read_json, write
from relive.hypothesis_graph.sources import rows
from relive.stage2_lite_ablation.contract import event_labels as legacy_labels
from relive.stage2_single_pass_v41.storage import seal, verify
from relive.storage.artifacts import canonical_json, stable_hash

from .targets import COMPLETE, REVIEW, OPEN, TASKS, extract_targets


EXTRACTION = "relive-v42-target-extraction-v1"
COHORT = "relive-v42-frozen-cohort-v1"
EXPECTED = dict(zip(TASKS, (1700, 750, 730)))
SMOKE6 = (0, 1, 2790, 2791, 3540, 3541)
DEFAULT_SEED = "relive-v42-dev90-v1"
QUESTION_FIELDS = {"format", "sample_key", "source_record_index", "dataset_sha256", "question", "qa_type", "question_sha256"}
IDENTITY = ("sample_key", "source_record_index", "qa_type", "question")
REQUIREMENT_FIELDS = {"requirement_id", "description", "type", "evidence_type", "importance"}


def fresh_output(output, *protected):
    out = Path(output).expanduser().resolve()
    if out.exists():
        raise ValueError("NEW_OUTPUT_DIRECTORY_REQUIRED")
    for path in map(lambda x: Path(x).resolve(), protected):
        if out.is_relative_to(path) or path.is_relative_to(out):
            raise ValueError("OUTPUT_OVERLAPS_INPUT")
    return out


def write_csv(path, records, fields):
    with Path(path).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for record in records:
            writer.writerow({k: canonical_json(v) if isinstance(v, (dict, list)) else v for k, v in record.items()})


def _questions(path, expected_counts):
    result, identities, datasets = [], set(), set()
    for row in rows(path):
        if (set(row) != QUESTION_FIELDS or row["format"] != "stage1-rag-question-v1"
                or not isinstance(row["question"], str) or not row["question"].strip()
                or not isinstance(row["qa_type"], str) or not isinstance(row["dataset_sha256"], str)
                or not re.fullmatch(r"[0-9a-f]{64}", row["dataset_sha256"])):
            raise ValueError("PUBLIC_QUESTION_FIELD_ALLOWLIST_REQUIRED")
        idx = row["source_record_index"]
        if (type(idx) is not int or idx < 0 or idx in identities or row["question_sha256"] != stable_hash(row["question"])
                or row["sample_key"] != f'medvidu-{row["dataset_sha256"]}-{idx:06d}'):
            raise ValueError("QUESTION_ID_OR_HASH_MISMATCH")
        identities.add(idx)
        datasets.add(row["dataset_sha256"])
        if row["qa_type"] in TASKS:
            result.append(row)
    if len(datasets) != 1 or Counter(row["qa_type"] for row in result) != expected_counts:
        raise ValueError("EXPECTED_FULL_TAL_DENSE_QUESTION_COVERAGE_REQUIRED")
    return sorted(result, key=lambda x: x["source_record_index"])


def _sample_extraction_review(questions):
    strata = defaultdict(list)
    for row in questions:
        targets = row["target_set"]
        styles = (row["qa_type"], targets["target_extraction_status"], bool(row["legacy_labels"]),
                  len(targets["event_targets"]))
        strata[styles].append(row)
    return sorted([min(group, key=lambda r: stable_hash(["v42-extraction-audit", r["sample_key"]]))
                   for group in strata.values()], key=lambda row: row["source_record_index"])


def extract(*, questions, output_dir, expected_counts=EXPECTED):
    source = Path(questions).resolve()
    out = fresh_output(output_dir, source.parent)
    source_sha = digest(source)
    public = _questions(source, expected_counts)
    data = [{**q, "target_set": extract_targets(q["question"], q["qa_type"]), "legacy_labels": legacy_labels(q)}
            for q in public]
    if digest(source) != source_sha:
        raise ValueError("QUESTION_SOURCE_CHANGED_DURING_EXTRACTION")
    report = {"status": "COMPLETE", "question_count": len(data), "source_questions_sha256": source_sha, "tasks": {},
              "human_exact_list_accuracy": None, "human_label_misses": None, "human_background_false_positive_rate": None,
              "semantic_review_status": "NOT_REVIEWED", "new_model_calls": 0, "gt_used": False, "image_reads": 0}
    for task in expected_counts:
        group = [r for r in data if r["qa_type"] == task]
        targets = [r["target_set"] for r in group]
        recovered = [r for r in group if not r["legacy_labels"]] if task != "tal" else []
        report["tasks"][task] = {"questions": len(group), "complete": sum(t["target_extraction_status"] == COMPLETE for t in targets),
            "open_event_discovery": sum(t["target_extraction_status"] == OPEN for t in targets),
            "explicit_parse_failures": sum(t["target_extraction_status"] == REVIEW and t["explicit_list_detected"] for t in targets),
            "review_required": sum(t["target_extraction_status"] == REVIEW for t in targets),
            "ambiguous": sum(t["ambiguous"] for t in targets),
            "declared_label_count": sum(len(t["event_targets"]) for t in targets),
            "target_count_histogram": dict(Counter(str(len(t["event_targets"])) for t in targets)),
            "legacy_empty": len(recovered) if task != "tal" else None,
            "legacy_empty_status_counts": dict(Counter(r["target_set"]["target_extraction_status"] for r in recovered)),
            "legacy_nonempty_exact_matches": sum(bool(r["legacy_labels"]) and r["legacy_labels"] ==
                 [t["label"] for t in r["target_set"]["event_targets"]] for r in group) if task != "tal" else None,
            "representative_failures": [{"index": r["source_record_index"], "question": r["question"],
                 "reason": r["target_set"]["reason"]} for r in group if r["target_set"]["target_extraction_status"] == REVIEW][:10]}
    review = _sample_extraction_review(data)
    report["review_queue_size"] = len(review)
    out.mkdir(parents=True)
    names = dict(zip(TASKS, ("tal_targets.jsonl", "dense_gpt_targets.jsonl", "dense_gemini_targets.jsonl")))
    for task in expected_counts:
        write(out / names[task], [r for r in data if r["qa_type"] == task], jsonl=True)
    write(out / "extraction_audit.json", report)
    write_csv(out / "target_extraction_review.csv", [
        {"sample_id": r["sample_key"], "source_record_index": r["source_record_index"], "qa_type": r["qa_type"],
         "question": r["question"], "extracted_labels": [t["label"] for t in r["target_set"]["event_targets"]],
         "legacy_labels": r["legacy_labels"], "extraction_status": r["target_set"]["target_extraction_status"],
         "expected_labels": "", "missed_labels": "", "background_false_positive_labels": "",
         "review_status": "NOT_REVIEWED", "reviewer_notes": ""} for r in review],
        ("sample_id", "source_record_index", "qa_type", "question", "extracted_labels", "legacy_labels", "extraction_status",
         "expected_labels", "missed_labels", "background_false_positive_labels", "review_status", "reviewer_notes"))
    lines = ["# V4.2 target extraction", "", "Only the public question manifest was read. Counts describe the parser output.",
             "", "| Task | Questions | Complete | Open | Explicit parse failures | Ambiguous | Legacy empty |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for task, info in report["tasks"].items():
        lines.append(f"| {task} | {info['questions']} | {info['complete']} | {info['open_event_discovery']} | "
                     f"{info['explicit_parse_failures']} | {info['ambiguous']} | {info['legacy_empty']} |")
    lines += ["", "Human exact-list accuracy and label precision are pending the review CSV.", ""]
    (out / "extraction_report.md").write_text("\n".join(lines), encoding="utf-8")
    seal(out, format=EXTRACTION, question_count=len(data), dataset_sha256=public[0]["dataset_sha256"],
         questions_sha256=source_sha, extractor_sha256=digest(Path(__file__).with_name("targets.py")))
    return report


def _checked_bank(path, public, *, rag):
    parent = path.parent
    meta = parent / ("manifest.json" if rag else "bank_manifest.json")
    source_hash = digest(path)
    sealed = False
    if meta.is_file():
        manifest = read_json(meta)
        artifact = "artifacts" if rag else "artifact_sha256"
        if (manifest.get(artifact, {}).get(path.name) != source_hash
                or (rag and manifest.get("format") != "stage1-rag-batch-run-v1")
                or (not rag and (manifest.get("stage") != 1 or manifest.get("dry_run") is not False))
                or manifest.get("synthetic_test", False)):
            raise ValueError("INVALID_STAGE1_SOURCE_SEAL")
        sealed = True
    result = {}
    for item in rows(path):
        if item["qa_type"] not in TASKS:
            continue
        key = item["sample_key"]
        q = public.get(key)
        if (q is None or key in result or type(item["source_record_index"]) is not int
                or any(item[k] != q[k] for k in IDENTITY)):
            raise ValueError("STAGE1_QUESTION_ID_OR_TEXT_MISMATCH")
        if (rag and item["arm"] != "rag") or (not rag and (item["stage"] != 1 or item["dataset_sha256"] != q["dataset_sha256"])):
            raise ValueError("STAGE1_ARM_OR_DATASET_MISMATCH")
        plan = item.get("result") if rag else item
        projection = {k: plan.get(k) for k in ("planning_status", "planning_reason", "requirements")} if isinstance(plan, dict) else None
        result[key] = {"status": item["status"], "result": projection} if rag else {**projection, "data_source": item.get("data_source")}
    if digest(path) != source_hash:
        raise ValueError("STAGE1_SOURCE_CHANGED_DURING_FREEZE")
    return result, {"path": str(path), "sha256": source_hash, "row_count": len(result),
                    "upstream_manifest_verified": sealed, "upstream_manifest_sha256": digest(meta) if sealed else None}


def _plan(item, *, rag):
    if item is None:
        return None, "RECORD_MISSING"
    plan = (item["result"] or {}) if rag else item
    status = item["status"] if rag else item["planning_status"]
    if status != "PLANNED":
        return None, status
    projected = {k: plan.get(k) for k in ("planning_status", "planning_reason", "requirements")}
    value, errors = parse_requirements(canonical_json(projected), 1)
    if errors or value["planning_status"] != "PLANNED" or any(set(r) != REQUIREMENT_FIELDS for r in value["requirements"]):
        return None, "INVALID_REQUIREMENT_CONTRACT"
    return projected["requirements"], None


def _question_group(row):
    return stable_hash(" ".join(row["question"].casefold().split()))


def select_cohort(data, cohort, seed):
    if cohort == "smoke6":
        selected = [r for r in data if r["source_record_index"] in SMOKE6]
        if tuple(r["source_record_index"] for r in selected) != SMOKE6 or tuple(r["qa_type"] for r in selected) != tuple(t for t in TASKS for _ in range(2)):
            raise ValueError("SMOKE6_SOURCE_RECORD_MAPPING_INVALID")
        return selected
    if cohort != "dev90":
        raise ValueError("UNKNOWN_V42_COHORT")
    excluded = {_question_group(r) for r in data if r["source_record_index"] in SMOKE6}
    selected, seen = [], set(excluded)
    for task in TASKS:
        groups = defaultdict(list)
        for row in data:
            if row["qa_type"] == task:
                groups[row["public_source"]].append(row)
        groups = [iter(sorted(group, key=lambda r: stable_hash([seed, r["sample_key"]])))
                  for name, group in sorted(groups.items(), key=lambda item: stable_hash([seed, task, item[0]]))]
        count = 0
        while count < 30 and groups:
            remaining = []
            for group in groups:
                picked = next((row for row in group if _question_group(row) not in seen), None)
                if picked is not None:
                    selected.append(picked)
                    seen.add(_question_group(picked))
                    count += 1
                    remaining.append(group)
                    if count == 30:
                        break
            groups = remaining
        if count != 30:
            raise ValueError(f'INSUFFICIENT_DISTINCT_DEV_QUESTIONS:{task}')
    return sorted(selected, key=lambda r: r["source_record_index"])


def load_extraction(directory):
    root = Path(directory).resolve()
    manifest = verify(root)
    if manifest["format"] != EXTRACTION or manifest["extractor_sha256"] != digest(Path(__file__).with_name("targets.py")):
        raise ValueError("EXTRACTION_IMPLEMENTATION_OR_FORMAT_MISMATCH")
    names = ("tal_targets.jsonl", "dense_gpt_targets.jsonl", "dense_gemini_targets.jsonl")
    data = sorted((r for name in names for r in rows(root / name)), key=lambda r: r["source_record_index"])
    if len(data) != manifest["question_count"] or len({r["sample_key"] for r in data}) != len(data):
        raise ValueError("EXTRACTION_QUESTION_COVERAGE_MISMATCH")
    if any(r["question_sha256"] != stable_hash(r["question"]) or r["dataset_sha256"] != manifest["dataset_sha256"]
           or r["target_set"] != extract_targets(r["question"], r["qa_type"]) for r in data):
        raise ValueError("EXTRACTION_TARGET_BINDING_MISMATCH")
    return data


def freeze(*, extraction_dir, plain_bank, rag_plans, cohort, output_dir, seed=DEFAULT_SEED):
    plain_path, rag_path = (Path(p).expanduser().resolve() for p in (plain_bank, rag_plans))
    out = fresh_output(output_dir, extraction_dir, plain_path.parent, rag_path.parent)
    data = load_extraction(extraction_dir)
    public = {r["sample_key"]: r for r in data}
    rag, rag_meta = _checked_bank(rag_path, public, rag=True)
    plain, plain_meta = _checked_bank(plain_path, public, rag=False)
    for row in data:
        original = plain.get(row["sample_key"])
        row["public_source"] = original.get("data_source") or "UNKNOWN" if original else "UNKNOWN"
    chosen = select_cohort(data, cohort, seed)
    frozen = []
    for row in chosen:
        key = row["sample_key"]
        req, reason = _plan(rag.get(key), rag=True)
        fallback = None
        if req is None:
            fallback = f"RAG_{reason}"
            req, reason = _plan(plain.get(key), rag=False)
            origin = "PLAIN_FALLBACK" if req is not None else "REQUIREMENTS_UNAVAILABLE"
            if req is None:
                fallback = f"{fallback};PLAIN_{reason}"
        else:
            origin = "RAG"
        frozen.append({**{k: row[k] for k in (*IDENTITY, "question_sha256", "target_set", "public_source")},
                       "requirements": req or [], "requirements_sha256": stable_hash(req or []),
                       "requirements_source": origin, "fallback_reason": fallback})
    report = {"status": "FROZEN", "cohort": cohort, "seed": seed, "question_count": len(frozen),
              "qa_type_counts": dict(Counter(r["qa_type"] for r in frozen)),
              "requirement_source_counts": dict(Counter(r["requirements_source"] for r in frozen)),
              "source_record_indices": [r["source_record_index"] for r in frozen],
              "source_files": {"plain": plain_meta, "rag": rag_meta},
              "selection_rule": "Fixed smoke6 global indices" if cohort == "smoke6" else
                  "30 per task; seeded round-robin over public data sources; exclude smoke and normalized duplicate questions",
              "video_grouping": "UNAVAILABLE_IN_PUBLIC_QUESTION_AND_REQUIREMENT_EXPORTS",
              "selection_uses_model_results": False, "new_model_calls": 0, "gt_used": False}
    out.mkdir(parents=True)
    write(out / "frozen_questions.jsonl", frozen, jsonl=True)
    write(out / "frozen_sample_manifest.json", report)
    seal(out, format=COHORT, cohort=cohort, question_count=len(frozen), questions_sha256=stable_hash(frozen),
         extraction_sha256=digest(Path(extraction_dir) / "manifest.json"), source_files=report["source_files"])
    return report


def check_stage1_sources(source_files):
    if any(digest(meta["path"]) != meta["sha256"] for meta in source_files.values()):
        raise ValueError("FROZEN_STAGE1_SOURCE_CHANGED")


def load_frozen(cohort_dir):
    root = Path(cohort_dir).resolve()
    manifest = verify(root)
    frozen = rows(root / "frozen_questions.jsonl")
    if (manifest["format"] != COHORT or len(frozen) != manifest["question_count"]
            or stable_hash(frozen) != manifest["questions_sha256"] or len({r["sample_key"] for r in frozen}) != len(frozen)):
        raise ValueError("FROZEN_V42_COHORT_MISMATCH")
    expected = {*IDENTITY, "question_sha256", "target_set", "public_source", "requirements", "requirements_sha256",
                "requirements_source", "fallback_reason"}
    for r in frozen:
        if (set(r) != expected or r["question_sha256"] != stable_hash(r["question"])
                or r["requirements_sha256"] != stable_hash(r["requirements"])
                or any(set(q) != REQUIREMENT_FIELDS for q in r["requirements"])
                or r["target_set"] != extract_targets(r["question"], r["qa_type"])
                or bool(r["requirements"]) != (r["requirements_source"] != "REQUIREMENTS_UNAVAILABLE")):
            raise ValueError("FROZEN_QUESTION_REQUIREMENT_OR_TARGET_MISMATCH")
    check_stage1_sources(manifest["source_files"])
    return manifest, frozen
