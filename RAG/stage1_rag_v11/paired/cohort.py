"""Freeze a stratified cohort before any question-only inference."""

from collections import Counter
from pathlib import Path

from RAG.knowledge_builder.common import norm, strict_loads
from RAG.stage1_rag.common import file_hash, jsonl, new_output, seal, separate_output, stable_hash, verify, write_json
from RAG.stage1_rag.protocol import load_questions, select


FORMAT = "stage1-rag-matched-cohort-v1"
QA_TYPES = ("dense_captioning_gemini", "dense_captioning_gpt", "stg", "tal")
SEED = "relive-stage1-rag-matched-120-v1"
IDENTITY_FIELDS = ("sample_key", "source_record_index", "qa_type", "question")
NO_GT = {"gt_used": False, "images_opened": 0, "certificate_writes": 0, "new_verified_count": 0}


def select_cohort(questions, per_qa_type):
    if type(per_qa_type) is not int or per_qa_type < 1:
        raise ValueError("INVALID_PER_QA_TYPE")
    smoke = select(questions, per_qa_type=2)
    excluded = {norm(row["question"]) for row in smoke}
    eligible = {}
    for row in sorted(questions, key=lambda row: row["source_record_index"]):
        text = norm(row["question"])
        if row["qa_type"] in QA_TYPES and text not in excluded:
            eligible.setdefault((row["qa_type"], text), row)
    counts = Counter()
    selected = []
    used = set()
    for qa_type, text in sorted(eligible, key=lambda key: (stable_hash([SEED, *key]), key)):
        if counts[qa_type] < per_qa_type and text not in used:
            selected.append(eligible[qa_type, text])
            used.add(text)
            counts[qa_type] += 1
    if counts != {qa_type: per_qa_type for qa_type in QA_TYPES}:
        raise ValueError("INSUFFICIENT_DISTINCT_NON_SMOKE_QUESTIONS")
    return sorted(selected, key=lambda row: row["source_record_index"]), {
        "seed": SEED,
        "method": "Rank whitespace-normalized question text and qa_type by seeded SHA-256. "
                  "Take the earliest source record for each key, with a quota per qa_type. "
                  "A question can be selected once across all types. Plan outcomes are never used for selection.",
        "eligible_unique_questions_by_qa_type": dict(sorted(Counter(qa for qa, _ in eligible).items())),
        "excluded_exploratory_indices": [r["source_record_index"] for r in smoke],
        "excludes_all_whitespace_equivalent_exploratory_questions": True,
    }


def _check_pair_identity(question, plan, arm):
    if plan["arm"] != arm or any(question[key] != plan[key] for key in IDENTITY_FIELDS):
        raise ValueError("QUESTION_PLAN_BINDING_MISMATCH")


def prepare(runtime_manifest, rag_plans, rag_traces, output_dir, *, per_qa_type=30):
    inputs = {"runtime_manifest": Path(runtime_manifest), "rag_plans": Path(rag_plans), "rag_traces": Path(rag_traces)}
    separate_output(output_dir, *(path.parent for path in inputs.values()))
    hashes = {name: file_hash(path) for name, path in inputs.items()}
    questions = load_questions(runtime_manifest)
    selected, policy = select_cohort(questions, per_qa_type)
    keys = {row["sample_key"] for row in selected}
    batch_questions = [row for row in questions if row["qa_type"] in QA_TYPES]
    cohort_plans = []
    experiments = set()
    fingerprints = set()
    with inputs["rag_traces"].open(encoding="utf-8") as stream:
        traces = (strict_loads(line) for line in stream if line.strip())
        for question, plan, trace in zip(batch_questions, jsonl(rag_plans), traces, strict=True):
            _check_pair_identity(question, plan, "rag")
            if {key: value for key, value in trace.items() if key != "traces"} != plan or not trace["traces"]:
                raise ValueError("RAG_TRACE_PLAN_MISMATCH")
            for attempt in trace["traces"]:
                request = attempt["request"]
                context = request["context"]
                if (request["image_paths"] or request["frame_ids"] or context["arm"] != "rag"
                        or context["sample_key"] != question["sample_key"]):
                    raise ValueError("RAG_TRACE_INPUT_MISMATCH")
                experiments.add(context["experiment_sha256"])
                audit = attempt["generation_audit"]
                if "backend_fingerprint_sha256" in audit:
                    if audit["request_sha256"] != stable_hash(request):
                        raise ValueError("RAG_REQUEST_HASH_MISMATCH")
                    fingerprints.add(audit["backend_fingerprint_sha256"])
            if question["sample_key"] in keys:
                cohort_plans.append(plan)
    if len(experiments) != 1 or len(fingerprints) != 1:
        raise ValueError("SINGLE_ORIGINAL_EXPERIMENT_AND_BACKEND_REQUIRED")
    if any(file_hash(path) != hashes[name] for name, path in inputs.items()):
        raise ValueError("COHORT_SOURCE_CHANGED_DURING_PREPARATION")

    root = new_output(output_dir)
    write_json(root / "questions.jsonl", selected, jsonl=True)
    write_json(root / "rag_plans.jsonl", cohort_plans, jsonl=True)
    return seal(
        root, FORMAT, status="PENDING_BASELINE", pair_count=len(selected),
        qa_type_counts=dict(sorted(Counter(row["qa_type"] for row in selected).items())),
        rag_status_counts=dict(sorted(Counter(row["status"] for row in cohort_plans).items())),
        dataset_sha256=selected[0]["dataset_sha256"], source_sha256=hashes, sampling_policy=policy,
        rag_experiment_sha256=next(iter(experiments)), backend_fingerprint_sha256=next(iter(fingerprints)),
        model_calls_made=0, cache_writes=0, **NO_GT,
    )


def load_cohort(directory):
    root = Path(directory)
    manifest = verify(root, FORMAT)
    questions = load_questions(root / "questions.jsonl")
    rag = jsonl(root / "rag_plans.jsonl")
    counts = Counter(row["qa_type"] for row in questions)
    if (manifest["pair_count"] != len(questions) or counts != manifest["qa_type_counts"]
            or set(counts) != set(QA_TYPES) or len(set(counts.values())) != 1
            or len({norm(row["question"]) for row in questions}) != len(questions)
            or questions[0]["dataset_sha256"] != manifest["dataset_sha256"]):
        raise ValueError("COHORT_CONTRACT_MISMATCH")
    for question, row in zip(questions, rag, strict=True):
        _check_pair_identity(question, row, "rag")
    return manifest, questions, rag
