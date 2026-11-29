"""Select tasks from the original question manifest and run one RAG plan per row."""

from collections import Counter
from pathlib import Path

from relive.claim_bank.pipeline import ReplayBackend
from relive.storage.artifacts import ArtifactStore
from relive.storage.cache import Budget, CachedInference
from RAG.stage1_rag.common import (
    canonical, file_hash, jsonl, new_output, read_json, run_lock, seal, separate_output,
    stable_hash, verify, write_json,
)
from RAG.stage1_rag.corpus import Retriever
from RAG.stage1_rag.protocol import legacy, load_questions
from RAG.stage1_rag.runner import _cache_snapshot, load_experiment as load_smoke_v1
from RAG.stage1_rag_v11.contracts import VERSION, parse, protocol
from RAG.stage1_rag_v11.inference import AuditedBackend
from RAG.stage1_rag_v11.runner import _cache_owner, _export, cost, plan_one, semantic, trace_signature

PREFLIGHT = "stage1-rag-batch-preflight-v1"
RUN = "stage1-rag-batch-run-v1"
QA_TYPES = sorted((*legacy.QA_TYPES, "dense_captioning"))
SEMANTIC_EXPORTS = ("plans.jsonl", "requirements.jsonl", "requirement_provenance.jsonl")


def _expanded_types(qa_types):
    selected = set(qa_types)
    if not selected or not selected <= set(QA_TYPES):
        raise ValueError("INVALID_BATCH_QA_TYPES")
    if "dense_captioning" in selected:
        selected.remove("dense_captioning")
        selected.update(("dense_captioning_gpt", "dense_captioning_gemini"))
    return sorted(selected)


def _preflight_hash():
    # Keep this identity separate from the v1.1 paired planner and its smoke artifacts.
    files = {p.name: file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    return stable_hash({"files": files, "planner_sha256": protocol()["protocol_sha256"]})


def _retrieve(index, questions):
    return [
        {"sample_key": row["sample_key"], **index.retrieve(row["question"], row["qa_type"])}
        for row in questions
    ]


def preflight(source_preflight, runtime_manifest, index_dir, output_dir, qa_types):
    qa_types = _expanded_types(qa_types)
    runtime_manifest, source_preflight = Path(runtime_manifest), Path(source_preflight)
    separate_output(output_dir, source_preflight, index_dir, runtime_manifest.parent)
    reference, _, _, config = load_smoke_v1(source_preflight, index_dir)
    runtime_sha = reference["source_runtime_sha256"]
    if file_hash(runtime_manifest) != runtime_sha:
        raise ValueError("SOURCE_QUESTION_MANIFEST_MISMATCH")
    all_questions = load_questions(runtime_manifest)
    if file_hash(runtime_manifest) != runtime_sha:
        raise ValueError("SOURCE_QUESTION_MANIFEST_MISMATCH")
    questions = [row for row in all_questions if row["qa_type"] in qa_types]
    counts = Counter(row["qa_type"] for row in questions)
    if set(counts) != set(qa_types):
        raise ValueError("REQUESTED_QA_TYPE_HAS_NO_QUESTIONS")

    root = new_output(output_dir)
    retrieval = _retrieve(Retriever(index_dir), questions)
    write_json(root / "selected_questions.jsonl", questions, jsonl=True)
    write_json(root / "retrieval.jsonl", retrieval, jsonl=True)
    config_bytes = source_preflight / "frozen_config.json"
    write_json(root / "frozen_config.json", config)
    if file_hash(root / "frozen_config.json") != file_hash(config_bytes):
        raise ValueError("FROZEN_CONFIG_CHANGED")
    write_json(root / "protocol.json", protocol())
    max_calls = len(questions) * 2 * (config["backend"].get("max_retries", 0) + 1)
    return seal(
        root, PREFLIGHT, batch_protocol_sha256=_preflight_hash(),
        source_preflight_sha256=file_hash(source_preflight / "manifest.json"),
        source_runtime_sha256=runtime_sha, dataset_sha256=questions[0]["dataset_sha256"],
        index_manifest_sha256=reference["index_manifest_sha256"],
        source_library_sha256=reference["source_library_sha256"],
        qa_types=qa_types, qa_type_counts=dict(sorted(counts.items())), sample_count=len(questions),
        retrieval_status_counts=dict(sorted(Counter(item["status"] for item in retrieval).items())),
        arms=["rag"], max_calls=max_calls, synthetic_test=reference["synthetic_test"],
        knowledge_policy=reference["knowledge_policy"], model_calls_made=0, gt_used=False,
    )


def _load_batch(root, index_dir):
    root = Path(root)
    manifest = verify(root, PREFLIGHT)
    if manifest["batch_protocol_sha256"] != _preflight_hash():
        raise ValueError("BATCH_PROTOCOL_OR_CODE_CHANGED")
    index = Retriever(index_dir)
    if manifest["index_manifest_sha256"] != file_hash(Path(index_dir) / "manifest.json"):
        raise ValueError("INDEX_BINDING_CHANGED")
    questions = load_questions(root / "selected_questions.jsonl")
    counts = Counter(row["qa_type"] for row in questions)
    if (len(questions) != manifest["sample_count"] or sorted(counts) != manifest["qa_types"]
            or counts != manifest["qa_type_counts"]
            or questions[0]["dataset_sha256"] != manifest["dataset_sha256"]):
        raise ValueError("BATCH_COHORT_CHANGED")
    retrieval = jsonl(root / "retrieval.jsonl")
    if retrieval != _retrieve(index, questions):
        raise ValueError("RETRIEVAL_CHANGED")
    return manifest, questions, retrieval, read_json(root / "frozen_config.json")


def _experiment_sha(preflight_dir):
    return file_hash(Path(preflight_dir) / "manifest.json")


def _validate_run(run_dir, experiment_sha, batch):
    manifest, questions, retrieval, _ = batch
    root = Path(run_dir)
    frozen_run = verify(root, RUN)
    binding = read_json(root / "binding.json")
    if (frozen_run["experiment_sha256"] != experiment_sha
            or binding["experiment_sha256"] != experiment_sha
            or binding["synthetic_test"] != manifest["synthetic_test"]):
        raise ValueError("BATCH_EXPERIMENT_BINDING_MISMATCH")
    plans = jsonl(root / "plans.jsonl")
    if len(plans) != len(questions):
        raise ValueError("BATCH_PLAN_COVERAGE_MISMATCH")
    seen = Counter()
    for row, question, context in zip(plans, questions, retrieval):
        if row["arm"] != "rag" or any(
            row[k] != question[k] for k in ("sample_key", "question", "qa_type", "source_record_index")
        ):
            raise ValueError("QUESTION_BINDING_MISMATCH")
        cards = context["provided_cards"]
        if row["knowledge_chunk_ids"] != [card["chunk_id"] for card in cards]:
            raise ValueError("PLAN_KNOWLEDGE_BINDING_MISMATCH")
        if row["result"] is None:
            if row["status"] != "MODEL_OR_SCHEMA_FAILURE":
                raise ValueError("PLAN_STATUS_INVALID")
        else:
            result, errors = parse(canonical(row["result"]), cards)
            if errors or row["status"] != result["planning_status"]:
                raise ValueError("SAVED_PLAN_INVALID")
        seen[row["status"]] += 1
    summary = read_json(root / "generation_summary.json")
    engineering_gate = "FAIL" if seen["MODEL_OR_SCHEMA_FAILURE"] else "PASS"
    if summary["plan_count"] != len(plans) or summary["planning_status_counts"] != seen:
        raise ValueError("BATCH_SUMMARY_MISMATCH")
    if summary["engineering_gate"] != engineering_gate:
        raise ValueError("ENGINEERING_GATE_MISMATCH")
    if any(summary[k] for k in ("gt_used", "images_opened", "certificate_writes", "new_verified_count")):
        raise ValueError("FORBIDDEN_ACTIVITY")
    return {"status": "PASS", "engineering_gate": engineering_gate, "plan_count": len(plans),
            "qa_type_counts": manifest["qa_type_counts"], "semantic_quality": "HUMAN_REVIEW_REQUIRED",
            "model_calls_made": 0, "cache_writes": 0, "synthetic_test": manifest["synthetic_test"]}


def validate(run_dir, preflight_dir, index_dir):
    return _validate_run(run_dir, _experiment_sha(preflight_dir), _load_batch(preflight_dir, index_dir))


def _checkpointed_plans(root, rows, contexts, experiment_sha, binding, inference, max_calls, replay):
    def checkpoint(row):
        return root / "checkpoints" / f"{row['source_record_index']:06d}-rag.json"

    expected = {checkpoint(row) for row in rows}
    if set((root / "checkpoints").glob("*.json")) - expected:
        raise ValueError("UNEXPECTED_CHECKPOINT")
    binding_sha = stable_hash(binding)
    saved = {}
    for path in sorted(expected):
        if path.exists():
            entry = read_json(path)
            if entry["binding_sha256"] != binding_sha:
                raise ValueError("CHECKPOINT_BINDING_MISMATCH")
            saved[path] = entry["row"]
    consumed = sum(cost(row) for row in saved.values())
    if consumed > max_calls:
        raise ValueError("CHECKPOINT_BUDGET_EXCEEDED")
    budget = Budget(max(1, max_calls - consumed))
    result = []
    for row, context in zip(rows, contexts):
        path = checkpoint(row)
        cards = context["provided_cards"]
        if path in saved:
            previous = saved[path]
            checked = plan_one(row, cards, "rag", experiment_sha, inference,
                               Budget(max(1, cost(previous))), readonly=True)
            if semantic(checked) != semantic(previous) or trace_signature(checked) != trace_signature(previous):
                raise ValueError("CHECKPOINT_CONTENT_MISMATCH")
            current = previous
        else:
            if consumed + budget.calls >= max_calls:
                raise ValueError("EXPERIMENT_CALL_BUDGET_EXHAUSTED")
            current = plan_one(row, cards, "rag", experiment_sha, inference, budget, readonly=replay)
            write_json(path, {"binding_sha256": binding_sha, "row": current})
        result.append(current)
        print(canonical({"progress": len(result), "total_plans": len(rows), "qa_type": row["qa_type"],
                         "source_record_index": row["source_record_index"], "status": current["status"]}), flush=True)
    return result, budget, len(saved)


def _summary(plans, manifest, experiment_sha, replay):
    counts = Counter(row["status"] for row in plans)
    finish_reasons = Counter(
        (trace["generation_audit"].get("generation_metadata") or {}).get("finish_reason", "UNAVAILABLE")
        for row in plans for trace in row["traces"]
    )
    by_type = {}
    for qa_type in manifest["qa_types"]:
        group = [row for row in plans if row["qa_type"] == qa_type]
        by_type[qa_type] = {
            "plan_count": len(group),
            "planning_status_counts": dict(sorted(Counter(row["status"] for row in group).items())),
            "requirement_count": sum(len(row["result"]["requirements"]) for row in group if row["result"]),
        }
    return {
        "format": RUN, "status": "COMPLETE", "execution_mode": "replay" if replay else "run",
        "experiment_sha256": experiment_sha, "engineering_gate": "FAIL" if counts["MODEL_OR_SCHEMA_FAILURE"] else "PASS",
        "sample_count": len(plans), "plan_count": len(plans), "arms": ["rag"],
        "planning_status_counts": dict(sorted(counts.items())), "by_qa_type": by_type,
        "requirement_count": sum(group["requirement_count"] for group in by_type.values()),
        "citation_requirement_count": sum(len(row["result"]["knowledge_citations"]) for row in plans if row["result"]),
        "format_repair_count": sum(len(row["traces"]) - 1 for row in plans),
        "native_finish_reason_counts": dict(sorted(finish_reasons.items())),
        "retrieval_status_counts": manifest["retrieval_status_counts"],
        "review_flag_counts": dict(sorted(Counter(flag for row in plans for flag in row["review_flags"]).items())),
        "failure_reason_counts": dict(sorted(Counter(reason for row in plans for reason in row["failure_reasons"]).items())),
        "total_logical_attempts": sum(cost(row) for row in plans), "frozen_max_calls": manifest["max_calls"],
        "knowledge_policy": manifest["knowledge_policy"], "semantic_quality": "HUMAN_REVIEW_REQUIRED",
        "synthetic_test": manifest["synthetic_test"], "gt_used": False, "images_opened": 0,
        "certificate_writes": 0, "new_verified_count": 0,
    }


def run(preflight_dir, index_dir, cache_dir, output_dir, *, resume=False, replay_source=None):
    immutable = [preflight_dir, index_dir] + ([replay_source] if replay_source is not None else [])
    separate_output(output_dir, cache_dir, *immutable)
    separate_output(cache_dir, *immutable)
    replay = replay_source is not None
    if replay and resume:
        raise ValueError("REPLAY_RESUME_NOT_ALLOWED")
    batch = _load_batch(preflight_dir, index_dir)
    manifest, questions, contexts, config = batch
    experiment_sha = _experiment_sha(preflight_dir)
    root, cache = Path(output_dir), Path(cache_dir).resolve()
    _cache_owner(cache, experiment_sha, readonly=replay)
    job = {"experiment_sha256": experiment_sha, "execution_mode": "replay" if replay else "run"}
    if root.exists():
        if not resume:
            raise ValueError("NEW_OUTPUT_DIRECTORY_REQUIRED")
        if not (root / "job.json").exists() or read_json(root / "job.json") != job:
            raise ValueError("RESUME_BINDING_MISMATCH")
    else:
        new_output(root)
    if replay:
        _validate_run(replay_source, experiment_sha, batch)
        before = _cache_snapshot(cache)

    with run_lock(root):
        write_json(root / "job.json", job)
        if (root / "manifest.json").exists():
            _validate_run(root, experiment_sha, batch)
            return read_json(root / "generation_summary.json")
        store = ArtifactStore(cache)
        if replay:
            binding = read_json(Path(replay_source) / "binding.json")
            backend = ReplayBackend(binding["backend_fingerprint"], config["backend"])
        else:
            from relive.backends import make_backend
            backend = AuditedBackend(make_backend(config["backend"]), store)
            binding = {"experiment_sha256": experiment_sha, "backend_fingerprint": backend.fingerprint(),
                       "synthetic_test": bool(backend.synthetic)}
            # The shared v1.1 owner marker rejects older caches and foreign experiments.
            write_json(cache / "stage1_rag_v11_owner.json", {"format": VERSION, "experiment_sha256": experiment_sha})
        if binding["synthetic_test"] != manifest["synthetic_test"]:
            raise ValueError("SYNTHETIC_BACKEND_MISMATCH")
        if (root / "binding.json").exists() and read_json(root / "binding.json") != binding:
            raise ValueError("RESUME_BINDING_MISMATCH")
        write_json(root / "binding.json", binding)
        inference = CachedInference(backend, store)
        plans, budget, resumed = _checkpointed_plans(
            root, questions, contexts, experiment_sha, binding, inference, manifest["max_calls"], replay,
        )
        _export(root, plans, contexts)
        if replay:
            source = Path(replay_source)
            if any(file_hash(root / name) != file_hash(source / name) for name in SEMANTIC_EXPORTS):
                raise ValueError("REPLAY_RESULT_MISMATCH")
            traces = jsonl(source / "execution_traces.jsonl")
            if len(plans) != len(traces) or any(trace_signature(a) != trace_signature(b) for a, b in zip(plans, traces)):
                raise ValueError("REPLAY_TRACE_MISMATCH")
            if before != _cache_snapshot(cache):
                raise ValueError("REPLAY_CACHE_MUTATION")
        audit = {"status": "PASS" if replay else "NOT_EXECUTED", "exact_result_comparison": True if replay else None,
                 "new_model_calls": 0 if replay else None, "cache_writes": 0 if replay else None,
                 "cache_bytes_unchanged": True if replay else None}
        write_json(root / "cache_replay_audit.json", audit)
        summary = _summary(plans, manifest, experiment_sha, replay)
        path = root / "generation_summary.json"
        if path.exists():
            # Recover if the last invocation wrote the summary but exited before sealing it.
            previous = read_json(path)
            if any(previous.get(key) != value for key, value in summary.items()):
                raise ValueError("BATCH_SUMMARY_MISMATCH")
            summary = previous
        else:
            summary.update({
                "usage_scope": "THIS_INVOCATION_EXCLUDING_RESUMED_CHECKPOINTS",
                "usage": budget.snapshot(), "resumed_checkpoint_count": resumed,
                "model_calls_made": 0 if manifest["synthetic_test"] else budget.new_calls,
                "synthetic_backend_calls": budget.new_calls if manifest["synthetic_test"] else 0,
            })
            write_json(path, summary)
        seal(root, RUN, experiment_sha256=experiment_sha, synthetic_test=manifest["synthetic_test"],
             replay_source_manifest_sha256=file_hash(Path(replay_source) / "manifest.json") if replay else None)
    return summary
