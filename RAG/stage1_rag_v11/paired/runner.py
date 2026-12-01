"""Generate only the missing arm under the original sealed model contract."""

from collections import Counter
from pathlib import Path

from RAG.stage1_rag.common import (
    canonical, file_hash, jsonl, new_output, read_json, run_lock, seal, separate_output,
    stable_hash, verify, write_json,
)
from RAG.stage1_rag.runner import _cache_snapshot
from RAG.stage1_rag_v11.batch.runner import _experiment_sha, _load_batch, _validate_run
from RAG.stage1_rag_v11.contracts import VERSION, parse
from RAG.stage1_rag_v11.inference import AuditedBackend
from RAG.stage1_rag_v11.runner import _cache_owner, _export, cost, plan_one, request_for, semantic, trace_signature
from relive.claim_bank.pipeline import ReplayBackend
from relive.storage.artifacts import ArtifactStore
from relive.storage.cache import Budget, CachedInference

from .cohort import NO_GT, _check_pair_identity, load_cohort


FORMAT = "stage1-rag-matched-baseline-v1"


def _original_binding(cohort_dir, source_preflight, source_run, index_dir):
    study, questions, rag = load_cohort(cohort_dir)
    experiment_sha = _experiment_sha(source_preflight)
    source_run, source_preflight = Path(source_run), Path(source_preflight)
    if (experiment_sha != study["rag_experiment_sha256"]
            or file_hash(source_run / "plans.jsonl") != study["source_sha256"]["rag_plans"]
            or file_hash(source_run / "execution_traces.jsonl") != study["source_sha256"]["rag_traces"]):
        raise ValueError("ORIGINAL_RAG_EXPERIMENT_MISMATCH")
    batch = _load_batch(source_preflight, index_dir)
    validation = _validate_run(source_run, experiment_sha, batch)
    manifest, population, retrieval, config = batch
    if (manifest["source_runtime_sha256"] != study["source_sha256"]["runtime_manifest"]
            or manifest["dataset_sha256"] != study["dataset_sha256"]):
        raise ValueError("ORIGINAL_QUESTION_POPULATION_MISMATCH")
    selected = {q["sample_key"] for q in questions}
    if ([q for q in population if q["sample_key"] in selected] != questions
            or [r for r in jsonl(source_run / "plans.jsonl") if r["sample_key"] in selected] != rag):
        raise ValueError("SELECTED_SOURCE_ROWS_MISMATCH")
    contexts = {row["sample_key"]: row["provided_cards"] for row in retrieval if row["sample_key"] in selected}
    traces = {row["sample_key"]: row["traces"][0]["request"]
              for row in jsonl(source_run / "execution_traces.jsonl") if row["sample_key"] in selected}
    for question in questions:
        key = question["sample_key"]
        if traces[key] != request_for(question, contexts[key], "rag", experiment_sha):
            raise ValueError("ORIGINAL_RAG_PROMPT_MISMATCH")
    fingerprint = read_json(source_run / "binding.json")["backend_fingerprint"]
    if stable_hash(fingerprint) != study["backend_fingerprint_sha256"]:
        raise ValueError("ORIGINAL_MODEL_FINGERPRINT_MISMATCH")
    identity = {
        "format": FORMAT,
        "cohort_manifest_sha256": file_hash(Path(cohort_dir) / "manifest.json"),
        "rag_run_manifest_sha256": file_hash(source_run / "manifest.json"),
        "rag_preflight_manifest_sha256": experiment_sha,
        "frozen_config_sha256": file_hash(source_preflight / "frozen_config.json"),
        "backend_fingerprint_sha256": stable_hash(fingerprint),
        "synthetic_test": validation["synthetic_test"],
        "max_calls": len(questions) * 2 * (config["backend"].get("max_retries", 0) + 1),
    }
    binding = {**identity, "baseline_experiment_sha256": stable_hash(identity)}
    return binding, questions, config["backend"], fingerprint


def load_baseline(cohort_dir, baseline_dir):
    study, questions, _ = load_cohort(cohort_dir)
    root = Path(baseline_dir)
    manifest = verify(root, FORMAT)
    binding = read_json(root / "binding.json")
    if (manifest["binding_sha256"] != stable_hash(binding)
            or binding["cohort_manifest_sha256"] != file_hash(Path(cohort_dir) / "manifest.json")
            or binding["backend_fingerprint_sha256"] != study["backend_fingerprint_sha256"]):
        raise ValueError("BASELINE_COHORT_BINDING_MISMATCH")
    rows = jsonl(root / "plans.jsonl")
    for question, row in zip(questions, rows, strict=True):
        _check_pair_identity(question, row, "baseline")
        value = row["result"]
        if row["knowledge_chunk_ids"]:
            raise ValueError("BASELINE_RECEIVED_KNOWLEDGE")
        if value is None:
            if row["status"] != "MODEL_OR_SCHEMA_FAILURE":
                raise ValueError("BASELINE_INVALID_STATUS")
        else:
            parsed, errors = parse(canonical(value), [])
            if errors or parsed["planning_status"] != row["status"]:
                raise ValueError("BASELINE_INVALID_PLAN")
    return rows, binding


def baseline(cohort_dir, source_preflight, source_run, index_dir, cache_dir, output_dir, *, resume=False):
    sources = (cohort_dir, source_preflight, source_run, index_dir)
    separate_output(output_dir, cache_dir, *sources)
    separate_output(cache_dir, *sources)
    binding, questions, config, fingerprint = _original_binding(*sources)
    root, cache = Path(output_dir), Path(cache_dir).resolve()
    experiment = binding["baseline_experiment_sha256"]
    _cache_owner(cache, experiment)
    if root.exists():
        if (not resume or not (root / "binding.json").is_file()
                or read_json(root / "binding.json") != binding):
            raise ValueError("NEW_OUTPUT_DIRECTORY_OR_MATCHING_RESUME_REQUIRED")
    else:
        new_output(root)
    with run_lock(root):
        if (root / "manifest.json").is_file():
            load_baseline(cohort_dir, root)
            return read_json(root / "generation_summary.json")
        write_json(root / "binding.json", binding)
        store = ArtifactStore(cache)
        from relive.backends import make_backend
        backend = AuditedBackend(make_backend(config), store)
        if backend.fingerprint() != fingerprint:
            raise ValueError("LIVE_BACKEND_DIFFERS_FROM_FROZEN_RAG_BACKEND")
        write_json(cache / "stage1_rag_v11_owner.json", {"format": VERSION, "experiment_sha256": experiment})
        inference = CachedInference(backend, store)
        budget = Budget(binding["max_calls"])
        plans = []
        for question in questions:
            checkpoint = root / "checkpoints" / f"{question['source_record_index']:06d}.json"
            if checkpoint.is_file():
                plan = read_json(checkpoint)
                checked = plan_one(question, [], "baseline", experiment, inference, budget, readonly=True)
                if semantic(checked) != semantic(plan) or trace_signature(checked) != trace_signature(plan):
                    raise ValueError("BASELINE_CHECKPOINT_MISMATCH")
            else:
                plan = plan_one(question, [], "baseline", experiment, inference, budget)
                write_json(checkpoint, plan)
            plans.append(plan)
            print(canonical({"progress": len(plans), "total": len(questions),
                             "qa_type": question["qa_type"], "status": plan["status"]}), flush=True)
        _export(root, plans, [{"sample_key": q["sample_key"], "provided_cards": []} for q in questions])
        status_counts = dict(sorted(Counter(plan["status"] for plan in plans).items()))
        summary_path = root / "generation_summary.json"
        summary = {
            "status": "COMPLETE", "engineering_gate": "FAIL" if status_counts.get("MODEL_OR_SCHEMA_FAILURE") else "PASS",
            "sample_count": len(plans), "planning_status_counts": status_counts, "synthetic_test": binding["synthetic_test"],
            "total_logical_attempts": sum(cost(plan) for plan in plans), "frozen_max_calls": binding["max_calls"],
            "model_calls_made": 0 if binding["synthetic_test"] else budget.new_calls,
            "synthetic_backend_calls": budget.new_calls if binding["synthetic_test"] else 0,
            "usage_scope": "THIS_INVOCATION", "usage": budget.snapshot(), **NO_GT,
        }
        if summary_path.exists():
            previous = read_json(summary_path)
            first_invocation_only = {"model_calls_made", "synthetic_backend_calls", "usage"}
            if any(previous[k] != v for k, v in summary.items() if k not in first_invocation_only):
                raise ValueError("BASELINE_SUMMARY_MISMATCH")
            summary = previous
        write_json(summary_path, summary)
        seal(root, FORMAT, binding_sha256=stable_hash(binding))
    return summary


def replay(cohort_dir, source_preflight, source_run, index_dir, baseline_dir, cache_dir, output_dir):
    inputs = (cohort_dir, source_preflight, source_run, index_dir)
    separate_output(output_dir, baseline_dir, cache_dir, *inputs)
    separate_output(cache_dir, baseline_dir, *inputs)
    binding, questions, config, fingerprint = _original_binding(*inputs)
    saved_plans, saved_binding = load_baseline(cohort_dir, baseline_dir)
    if binding != saved_binding:
        raise ValueError("BASELINE_REPLAY_BINDING_MISMATCH")
    saved_traces = jsonl(Path(baseline_dir) / "execution_traces.jsonl")
    cache = Path(cache_dir).resolve()
    experiment = binding["baseline_experiment_sha256"]
    _cache_owner(cache, experiment, readonly=True)
    before = _cache_snapshot(cache)
    inference = CachedInference(ReplayBackend(fingerprint, config), ArtifactStore(cache))
    budget = Budget(binding["max_calls"])
    for question, plan, trace in zip(questions, saved_plans, saved_traces, strict=True):
        result = plan_one(question, [], "baseline", experiment, inference, budget, readonly=True)
        if semantic(result) != plan or trace_signature(result) != trace_signature(trace):
            raise ValueError("BASELINE_REPLAY_RESULT_MISMATCH")
    if budget.new_calls or _cache_snapshot(cache) != before:
        raise ValueError("BASELINE_REPLAY_NOT_READ_ONLY")
    root = new_output(output_dir)
    report = {"status": "PASS", "exact_result_comparison": True, "sample_count": len(questions),
              "new_model_calls": 0, "cache_writes": 0, "cache_bytes_unchanged": True,
              "synthetic_test": binding["synthetic_test"], "usage": budget.snapshot(), **NO_GT}
    write_json(root / "cache_replay_audit.json", report)
    return report
