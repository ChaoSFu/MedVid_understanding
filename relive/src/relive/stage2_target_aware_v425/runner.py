"""Run and exactly replay the four prospective planning arms."""

from collections import Counter
from pathlib import Path

from relive.backends import make_backend
from relive.claim_bank.pipeline import ReplayBackend
from relive.claim_revalidation.offline import digest, write
from relive.config import load_config
from relive.hypothesis_graph.sources import rows
from relive.stage2_single_pass_v41.storage import seal, verify
from relive.stage2_target_aware_v42.contract import claim_limit
from relive.stage2_target_aware_v42.reports import _cost
from relive.stage2_target_aware_v42.runner import _cache_contents, _read_only_attempt
from relive.stage2_target_aware_v42.sources import check_stage1_sources, fresh_output
from relive.stage2_target_aware_v421.runner import BINDING_FIELDS
from relive.stage2_target_aware_v422.gate import coverage_gate
from relive.stage2_target_aware_v422.reports import generation_metrics
from relive.stage2_target_aware_v424.batch import _eligible, _evaluate, _implementation_hash as v424_hash
from relive.stage2_target_aware_v424.constraint import Stage2TokenConstraint, TokenVocabulary
from relive.stage2_target_aware_v424.fixtures import MockAdapter
from relive.stage2_target_aware_v424.grammar import Stage2Grammar
from relive.storage.artifacts import ArtifactStore, canonical_json, stable_hash
from relive.storage.cache import Budget, CachedInference

from . import VERSION
from .contract import ARMS, prompt_for, prompt_variant, protocol
from .gate import apply_stable_hold_fix, candidate_target_ids, merge_retry, retry_scope_errors, retry_targets, target_view
from .inputs import load_experiment

RUN = VERSION + "-run-v1"
FILES = ("initial_results.jsonl", "retry_results.jsonl", "sample_results.jsonl")


def bindings(row):
    return {k: row[k] for k in BINDING_FIELDS}


def _request(row, arm, grammar, context, generation_identity, retry):
    direct = context["direct"]
    if retry and direct:
        links = {tid: direct["candidate_card_ids_by_event"][tid] for tid in retry}
        allowed = {cid for ids in links.values() for cid in ids}
        direct = {"cards": [c for c in direct["cards"] if c["chunk_id"] in allowed],
                  "candidate_card_ids_by_event": links}
    variant = prompt_variant(arm)
    stage_suffix = "retry" if retry else "initial"
    return {"stage": f"stage2_target_aware_v425_{variant}_{stage_suffix}", "prompt_version": VERSION,
            "prompt": prompt_for(row, arm, knowledge=direct, retry=retry), "image_paths": [], "frame_ids": [],
            "context": {"qa_type": row["qa_type"], "arm": "B"}, "token_constraint_identity": grammar.identity(),
            "planning_binding": {**bindings(row), "generation_contract_sha256": stable_hash(generation_identity)}}


def _call(request, grammar, vocabulary, inference, budget, replay):
    if replay:
        key, ref, raw = _read_only_attempt(inference, request, budget)
    else:
        result = inference.call_with_token_constraint(request, budget, lambda: Stage2TokenConstraint(grammar, vocabulary))
        key, ref = result["cache_key"], result["raw_response_ref"]
        raw = inference.store.get_json(ref)
    constraint = raw.get("constraint_metadata") or {}
    generation = dict(raw.get("generation_metadata") or {})
    tokens = constraint.get("tokenizer_binding", {}).get("prompt_token_count")
    if type(tokens) is int:
        generation["input_token_count"] = tokens
    return {"execution_status": raw["execution_status"], "failure_reason": raw["failure_reason"],
            "raw_response": raw["raw_text"], "raw_response_sha256": stable_hash(raw["raw_text"]),
            "raw_cache_ref": str(Path(ref).relative_to(inference.store.root)), "cache_key": key,
            "raw_cache_sha256": stable_hash(raw), "prompt_sha256": raw["identity"]["prompt_sha256"],
            "recorded_latency_seconds": raw["latency_seconds"], "constraint_metadata": constraint,
            "generation_metadata": generation}


def _cost_for(stream, budget, synthetic, replay, sample_count):
    return _cost("B", stream, {"B": budget.snapshot()}, replay=replay, synthetic=synthetic, sample_count=sample_count)


def _projection(row, call, grammar, arm, context, retry=None):
    base, reviewed = _evaluate(row, call, grammar)
    gate = reviewed["gate"]
    if retry and base["gate"]["generation_limit"] is not None:
        # The source row keeps its full event list for binding. Only the retry
        # claim budget is computed from the subset in the request.
        base["gate"]["generation_limit"] = claim_limit(retry)
        gate = coverage_gate(base["gate"], row)
    corrections = apply_stable_hold_fix(gate) if arm in ("E4", "E5") else []
    return base, gate, target_view(row, gate, context), corrections


def _invalid_event_bindings(gate):
    events = {t["event_id"] for t in gate["event_targets"]}
    return [a["candidate_index"] for a in gate["claim_audit"]
            if len(candidate_target_ids(a)) != 1 or not set(candidate_target_ids(a)) <= events]


def _read_run(path, expected, arm):
    prior = verify(path)
    if (prior["format"] != RUN or prior["execution_mode"] != "run" or prior["arm"] != arm
            or any(prior["identity"].get(k) != v for k, v in expected.items())
            or not set(FILES) <= set(prior["files"])):
        raise ValueError("V425_RUN_BINDING_MISMATCH:" + arm)
    return prior


def execute(*, experiment_dir, arm, config_path, cache_dir, output_dir, parent_run=None,
            replay_of=None, no_retry=False, progress=False, _backend=None):
    experiment, cohort, frozen, contexts = load_experiment(experiment_dir)
    if arm not in ARMS or (arm in ("E4", "E5")) != (parent_run is not None) or (no_retry and arm != "E5"):
        raise ValueError("V425_INVALID_ARM_OR_PARENT")
    cfg = load_config(config_path)["backend"]
    synthetic = cfg["kind"] == "mock"
    if cfg.get("max_retries", 0) != 0 or (not synthetic and (
            cfg["kind"] != "local_hf" or cfg["generation"].get("do_sample") is not False)):
        raise ValueError("FROZEN_LOCAL_HF_GREEDY_NO_RETRIES_REQUIRED")
    if _backend is not None and (not synthetic or not _backend.synthetic or replay_of or arm == "E4"):
        raise ValueError("BACKEND_INJECTION_IS_SYNTHETIC_TEST_ONLY")
    grammar = Stage2Grammar()
    code = Path(__file__).parent
    generation_identity = {"protocol_sha256": protocol(grammar)["protocol_sha256"], "config_sha256": stable_hash(cfg),
                           "implementation_sha256": stable_hash({
                               "v424": v424_hash(), "v425": {p.name: digest(p) for p in sorted(code.glob("*.py"))}}),
                           "knowledge_mode": experiment["knowledge_mode"],
                           "direct_index_manifest_sha256": experiment["direct_index_manifest_sha256"]}
    common = {**generation_identity, "experiment_manifest_sha256": experiment["manifest_sha256"],
              "cohort_manifest_sha256": cohort["manifest_sha256"], "questions_sha256": cohort["questions_sha256"],
              "synthetic_test": synthetic}
    parent = _read_run(parent_run, common, "E3") if parent_run else None
    retry_enabled = arm == "E5" and not no_retry
    identity = {**common, "retry_enabled": retry_enabled, "parent_manifest_sha256": (parent or {}).get("manifest_sha256")}

    old = _read_run(replay_of, identity, arm) if replay_of else None
    cache = Path(cache_dir).expanduser().resolve() / VERSION / ("synthetic" if synthetic else "real")
    protected = [experiment_dir, experiment["cohort_dir"], config_path,
                 *[Path(v["path"]).parent for v in cohort["source_files"].values()]]
    protected += [d for d in (parent_run, replay_of) if d]
    if any(cache.is_relative_to(Path(d).resolve()) or Path(d).resolve().is_relative_to(cache) for d in protected):
        raise ValueError("V425_CACHE_OVERLAPS_INPUT")
    out = fresh_output(output_dir, cache, *protected)

    first = rows(Path(parent_run) / FILES[0]) if parent else None
    if first is not None and [bindings(r) for r in first] != [bindings(r) for r in frozen]:
        raise ValueError("V425_PARENT_SAMPLE_BINDING_MISMATCH")
    recorded_fingerprint = (old or parent or {}).get("backend_fingerprint")
    if old and parent and recorded_fingerprint != parent["backend_fingerprint"]:
        raise ValueError("V425_PARENT_BACKBONE_CHANGED")
    cache_before = _cache_contents(cache) if old else None
    fingerprint, inference = recorded_fingerprint, None
    vocabulary, initial_budget, retry_budget = TokenVocabulary(), Budget(len(frozen)), Budget(len(frozen))

    def infer(row, context, retry=None):
        nonlocal fingerprint, inference
        if inference is None:
            if old and not cache.is_dir():
                raise ValueError("V425_REPLAY_CACHE_MISSING")
            if old:
                backend = ReplayBackend(recorded_fingerprint, cfg)
            elif synthetic:
                backend = _backend or MockAdapter(cfg)
            else:
                backend = make_backend(cfg)
            if not old and not callable(getattr(backend, "infer_with_token_constraint", None)):
                raise ValueError("STAGE2_TOKEN_CONSTRAINT_BACKEND_UNAVAILABLE")
            fingerprint = backend.fingerprint()
            if parent and fingerprint != recorded_fingerprint:
                raise ValueError("V425_PARENT_BACKBONE_CHANGED")
            inference = CachedInference(backend, ArtifactStore(cache))
        request = _request(row, arm, grammar, context, generation_identity, retry)
        return _call(request, grammar, vocabulary, inference, retry_budget if retry else initial_budget, bool(old))

    initial, retries, samples = [], [], []
    for pos, (row, context) in enumerate(zip(frozen, contexts)):
        if first is not None:
            call = first[pos]["call"]
        else:
            call = infer(row, context) if _eligible(row) else None
        if (call is not None) != _eligible(row):
            raise ValueError("V425_GENERATION_ELIGIBILITY_MISMATCH")
        base, gate, first_view, fixes = _projection(row, call, grammar, arm, context)
        if first is not None and first[pos] != base:
            raise ValueError("V425_PARENT_INITIAL_REEVALUATION_MISMATCH")
        initial.append(base)

        requested = retry_targets(row, first_view) if retry_enabled else {}
        retry_view, scope_errors, retry_fix = {}, [], []
        if requested:
            retry_call = infer(row, context, requested)
            retry_base, retry_gate, retry_view, retry_fix = _projection(row, retry_call, grammar, arm, context, retry=requested)
            # Scope-check the base so filtered invalid references cannot disappear.
            scope_errors = retry_scope_errors(retry_base["gate"], requested)
            retries.append({**retry_base, "reviewed_gate": retry_gate, "requested_targets": requested,
                            "scope_errors": scope_errors,
                            "target_binding_errors": retry_gate["target_binding_errors"],
                            "invalid_event_bindings": _invalid_event_bindings(retry_gate)})
        final, merge_errors = merge_retry(first_view, retry_view, requested, scope_errors)
        samples.append({**bindings(row), "target_extraction_status": row["target_set"]["target_extraction_status"],
                        "generation_outcome": base["gate"]["generation_outcome"], "output_slots": gate["output_slots"],
                        "initial_gate": gate, "initial_gate_corrections": fixes, "retry_gate_corrections": retry_fix,
                        "initial_binding_errors": gate["target_binding_errors"],
                        "initial_invalid_event_bindings": _invalid_event_bindings(gate),
                        "initial_targets": first_view, "retry_requested_targets": requested,
                        "retry_targets": {tid: retry_view[tid] for tid in requested}, "final_targets": final,
                        "retry_scope_errors": scope_errors, "retry_merge_errors": merge_errors})
        if progress and ((pos + 1) % 10 == 0 or pos + 1 == len(frozen)):
            print(canonical_json({"arm": arm, "processed": pos + 1, "total": len(frozen),
                                  "new_attempts": initial_budget.new_calls + retry_budget.new_calls}), flush=True)

    check_stage1_sources(cohort["source_files"])
    sealed_inputs = [(experiment_dir, experiment), (experiment["cohort_dir"], cohort)]
    sealed_inputs += [(p, m) for p, m in ((parent_run, parent), (replay_of, old)) if p]
    if any(verify(path) != manifest for path, manifest in sealed_inputs):
        raise ValueError("V425_INPUT_CHANGED_DURING_RUN")
    if initial_budget.calls != (0 if parent else sum(_eligible(r) for r in frozen)) or retry_budget.calls != len(retries):
        raise ValueError("V425_CALL_ACCOUNTING_MISMATCH")
    streams = dict(zip(FILES, (initial, retries, samples)))
    if old:
        for name, stream in streams.items():
            expected = "".join(canonical_json(r) + "\n" for r in stream).encode("utf-8")
            if expected != (Path(replay_of) / name).read_bytes():
                raise ValueError("V425_EXACT_REPLAY_MISMATCH:" + name)
        if initial_budget.new_calls or retry_budget.new_calls or cache_before != _cache_contents(cache):
            raise ValueError("V425_REPLAY_CACHE_MUTATION")

    stage = generation_metrics(initial)
    retry_stage = generation_metrics(retries)
    constraint_failures = sum(bool(r["constraint_errors"]) for r in initial + retries)
    protocol_failures = sum(bool(s["initial_binding_errors"] or s["initial_invalid_event_bindings"]
                                 or s["retry_scope_errors"] or any(
        v["protocol_issues"] for v in [*s["initial_targets"].values(), *s["retry_targets"].values()])) for s in samples)
    protocol_failures += sum(bool(r["target_binding_errors"] or r["invalid_event_bindings"]) for r in retries)
    initial_cost = _cost_for(initial, initial_budget, synthetic, bool(old), len(frozen))
    retry_cost = _cost_for(retries, retry_budget, synthetic, bool(old), len(frozen))
    targets = [t for sample in samples for t in sample["final_targets"].values()]
    technical = stage["technical_failure_samples"] + retry_stage["technical_failure_samples"]
    transition = "replay" if old else "run"
    report = {"format": RUN, "status": "COMPLETE", "arm": arm, "execution_mode": transition,
              "cohort": cohort["cohort"], "sample_count": len(frozen), "declared_target_count": len(targets),
              "qualified_target_count": sum(bool(t["qualified_claim_ids"]) for t in targets),
              "generation_outcome_counts": stage["generation_outcome_counts"],
              "technical_failure_attempts": technical, "constraint_failure_attempts": constraint_failures,
              "protocol_failure_count": protocol_failures, "engineering_gate": "FAIL" if technical or protocol_failures else "PASS",
              "gate_correction_count": sum(len(s["initial_gate_corrections"]) for s in samples),
              "retry_enabled": retry_enabled, "retried_targets": sum(len(s["retry_requested_targets"]) for s in samples),
              "recovered_targets": sum(t["effective_attempt"] == "retry" for t in targets),
              "initial_cost": initial_cost, "retry_cost": retry_cost, "parent_initial_reuses": (
                  sum(r["call"] is not None for r in initial) if parent else 0),
              "new_model_calls": initial_cost["new_llm_calls"] + retry_cost["new_llm_calls"],
              "synthetic_backend_calls": initial_cost["synthetic_calls"] + retry_cost["synthetic_calls"],
              "cache_hits": initial_budget.cache_hits + retry_budget.cache_hits,
              "cache_writes": 0 if old or arm == "E4" else None, "exact_replay": "PASS" if old else None,
              "synthetic_test": synthetic, "gt_used": False, "image_reads": 0, "new_verified_count": 0,
              "certificate_writes": 0, "downstream_publication_allowed": False, "semantic_quality": "NOT_REVIEWED"}
    out.mkdir(parents=True)
    for name, stream in streams.items():
        write(out / name, stream, jsonl=True)
    write(out / "run_summary.json", report)
    write(out / "protocol.json", protocol(grammar))
    seal(out, format=RUN, identity=identity, arm=arm, execution_mode=transition, backend_fingerprint=fingerprint,
         source_run_manifest_sha256=(old or {}).get("manifest_sha256"), synthetic_test=synthetic)
    verify(out)
    return report
