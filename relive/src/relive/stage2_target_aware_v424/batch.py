"""Run constrained V4.2.4 generation and exact replay on existing frozen inputs."""

import argparse
from collections import Counter
import json
from pathlib import Path

from relive.backends import make_backend
from relive.claim_bank.pipeline import ReplayBackend
from relive.claim_revalidation.offline import digest, write
from relive.config import load_config
from relive.stage2_single_pass_v41.storage import seal, verify
from relive.stage2_target_aware_v42.contract import output_slots
from relive.stage2_target_aware_v42.reports import _cost
from relive.stage2_target_aware_v42.runner import _cache_contents, _read_only_attempt
from relive.stage2_target_aware_v42.sources import check_stage1_sources, fresh_output
from relive.stage2_target_aware_v42.targets import COMPLETE
from relive.stage2_target_aware_v421.runner import BINDING_FIELDS
from relive.stage2_target_aware_v422.gate import basic_gate, coverage_gate, empty_generation
from relive.stage2_target_aware_v422.reports import generation_metrics
from relive.stage2_target_aware_v423.batch import _load_cohort, _workload
from relive.storage.artifacts import ArtifactStore, canonical_json, stable_hash
from relive.storage.cache import Budget, CachedInference

from . import VERSION
from .constraint import Stage2TokenConstraint, TokenVocabulary
from .contract import completion_errors, prompt_for, protocol
from .grammar import Stage2Grammar

BATCH_FORMAT = VERSION + "-batch-v1"
FAILURE8 = (1370, 2923, 3120, 3433, 3486, 3608, 3721, 3959)
FILES = {"B": "B_v424.jsonl", "C": "C_v424_gate.jsonl"}


def _eligible(row):
    return bool(row["requirements"] and row["target_set"]["target_extraction_status"] == COMPLETE)


def _select(cohort_dir, subset):
    cohort, frozen = _load_cohort(cohort_dir)
    if subset == "all":
        return cohort, frozen
    if subset != "failure8" or cohort["cohort"] != "dev90":
        raise ValueError("FAILURE8_REQUIRES_FROZEN_DEV90")
    chosen = [row for row in frozen if row["source_record_index"] in FAILURE8]
    if sorted(r["source_record_index"] for r in chosen) != list(FAILURE8) or not all(map(_eligible, chosen)):
        raise ValueError("FAILURE8_FROZEN_ROW_MISMATCH")
    return cohort, chosen


def _implementation_hash():
    root = Path(__file__).resolve().parent
    dependencies = [root.parent / name for name in ("v2/token_json_constraint.py", "backends/local_hf.py",
                    "storage/cache.py", "stage2_target_aware_v422/gate.py", "stage2_target_aware_v421/gate.py",
                    "stage2_target_aware_v42/gate.py")]
    return stable_hash({str(p.relative_to(root.parent)): digest(p) for p in [*sorted(root.glob("*.py")), *dependencies]})


def _request(row, identity, grammar):
    return {"stage": "stage2_target_aware_v424", "prompt_version": VERSION, "prompt": prompt_for(row),
            "image_paths": [], "frame_ids": [], "context": {"qa_type": row["qa_type"], "arm": "B"},
            "token_constraint_identity": grammar.identity(),
            "planning_binding": {"experiment_sha256": stable_hash(identity), "sample_key": row["sample_key"],
                "question_sha256": row["question_sha256"], "requirements_sha256": row["requirements_sha256"]}}


def _call(row, identity, grammar, vocabulary, inference, budget, *, replay):
    request = _request(row, identity, grammar)
    if replay:
        key, ref, record = _read_only_attempt(inference, request, budget)
    else:
        result = inference.call_with_token_constraint(request, budget, lambda: Stage2TokenConstraint(grammar, vocabulary))
        key, ref = result["cache_key"], result["raw_response_ref"]
        record = inference.store.get_json(ref)

    # The raw response and decoder evidence are immutable cache data.
    raw = record["raw_text"]
    constraint = record.get("constraint_metadata") or {}
    generation = dict(record.get("generation_metadata") or {})
    prompt_tokens = constraint.get("tokenizer_binding", {}).get("prompt_token_count")
    if type(prompt_tokens) is int:
        generation["input_token_count"] = prompt_tokens
    return {"execution_status": record["execution_status"], "failure_reason": record["failure_reason"],
            "raw_response": raw, "raw_response_sha256": stable_hash(raw), "cache_key": key,
            "raw_cache_ref": str(Path(ref).relative_to(inference.store.root)), "raw_cache_sha256": stable_hash(record),
            "prompt_sha256": record["identity"]["prompt_sha256"], "recorded_latency_seconds": record["latency_seconds"],
            "generation_metadata": generation, "constraint_metadata": constraint}


def _evaluate(row, call, grammar):
    errors = []
    if not row["requirements"]:
        base = empty_generation("REQUIREMENTS_UNAVAILABLE")
    elif not _eligible(row):
        base = empty_generation(row["target_set"]["target_extraction_status"])
    elif call is None:
        raise ValueError("MISSING_CONSTRAINED_GENERATION_CALL")
    elif call["execution_status"] != "OK":
        base = empty_generation("MODEL_FAILURE", call["failure_reason"])
    else:
        errors = completion_errors(grammar, call)
        if errors:
            base = empty_generation("SCHEMA_FAILURE")
            base["root_errors"] = errors.copy()
        else:
            base = basic_gate(call["raw_response"], row)
    base.update(event_targets=row["target_set"]["event_targets"], output_slots=output_slots(row))
    binding = {k: row[k] for k in BINDING_FIELDS}
    return ({**binding, "gate": base, "call": call, "constraint_errors": errors},
            {**binding, "gate": coverage_gate(base, row), "call": None, "additional_llm_calls": 0,
             "reused_raw_response_sha256": (call or {}).get("raw_response_sha256")})


def _coverage(stream):
    mappings = [m for row in stream for m in row["gate"]["target_mappings"]]
    missed = [m for m in mappings if not m["structural_claim_ids"]]
    return {"structural_coverage": {"covered": len(mappings) - len(missed), "total": len(mappings)},
            "uncovered_target_reasons": dict(Counter(m["unresolved_reason"] or m["executability"] for m in missed))}


def plan(*, cohort_dir, subset="all"):
    cohort, selected = _select(cohort_dir, subset)
    return {"format": BATCH_FORMAT, "status": "FROZEN", "cohort": cohort["cohort"], "subset": subset,
            "cohort_manifest_sha256": cohort["manifest_sha256"], **_workload(selected),
            "new_model_calls": 0, "gt_used": False}


def execute(*, cohort_dir, config_path, cache_dir, output_dir, subset="all", replay_of=None, progress=False, _backend=None):
    cohort, selected = _select(cohort_dir, subset)
    config = load_config(config_path)["backend"]
    synthetic = config["kind"] == "mock"
    if config.get("max_retries", 0) != 0 or (not synthetic and (config["kind"] != "local_hf"
            or config["generation"].get("do_sample") is not False)):
        raise ValueError("FROZEN_LOCAL_HF_GREEDY_NO_RETRIES_REQUIRED")
    if _backend is not None and (not synthetic or not _backend.synthetic or replay_of):
        raise ValueError("BACKEND_INJECTION_IS_SYNTHETIC_TEST_ONLY")

    grammar = Stage2Grammar()
    spec = protocol(grammar)
    identity = {"cohort_manifest_sha256": cohort["manifest_sha256"], "questions_sha256": cohort["questions_sha256"],
                "config_sha256": stable_hash(config), "protocol_sha256": spec["protocol_sha256"],
                "implementation_sha256": _implementation_hash()}
    # The selection is a run binding, not prompt data. An eight-question smoke
    # can populate the same constrained cache for those rows in dev90.
    selection_sha = stable_hash([r["sample_key"] for r in selected])
    prior_path = Path(replay_of).expanduser().resolve() if replay_of else None
    inputs = [Path(cohort_dir).resolve(), *[Path(v["path"]).parent for v in cohort["source_files"].values()]]
    if prior_path:
        inputs.append(prior_path)
    cache = Path(cache_dir).expanduser().resolve() / VERSION / ("synthetic" if synthetic else "real")
    if any(cache.is_relative_to(p) or p.is_relative_to(cache) for p in inputs):
        raise ValueError("CACHE_OVERLAPS_FROZEN_INPUT")
    out = fresh_output(output_dir, config_path, cache, *inputs)
    prior = verify(prior_path) if prior_path else None
    if prior:
        if (prior["format"] != BATCH_FORMAT or prior["execution_mode"] != "run" or prior["identity"] != identity
                or prior["selection_sha256"] != selection_sha or prior["synthetic_test"] is not synthetic
                or not set(FILES.values()).issubset(prior["files"])):
            raise ValueError("CONSTRAINED_REPLAY_IDENTITY_MISMATCH")
        if not cache.is_dir():
            raise ValueError("REPLAY_CACHE_DIRECTORY_MISSING")
        unchanged = _cache_contents(cache)
        backend = ReplayBackend(prior["backend_fingerprint"], config)
    elif synthetic:
        from .fixtures import MockAdapter
        backend = _backend or MockAdapter(config)
    else:
        backend = make_backend(config)
    if not prior and not callable(getattr(backend, "infer_with_token_constraint", None)):
        raise ValueError("STAGE2_TOKEN_CONSTRAINT_BACKEND_UNAVAILABLE")

    out.mkdir(parents=True)
    inference = CachedInference(backend, ArtifactStore(cache))
    vocabulary, budget = TokenVocabulary(), Budget(len(selected))
    B, C = [], []
    for position, row in enumerate(selected, 1):
        call = (_call(row, identity, grammar, vocabulary, inference, budget, replay=bool(prior))
                if _eligible(row) else None)
        b, c = _evaluate(row, call, grammar)
        B.append(b)
        C.append(c)
        if progress and (position % 10 == 0 or position == len(selected)):
            print(canonical_json({"processed": position, "total": len(selected), "new_attempts": budget.new_calls,
                                  "cache_hits": budget.cache_hits, "outcome": b["gate"]["generation_outcome"]}), flush=True)
    check_stage1_sources(cohort["source_files"])
    if verify(cohort_dir) != cohort:
        raise ValueError("FROZEN_COHORT_CHANGED_DURING_RUN")
    workload = _workload(selected)
    if budget.calls != workload["max_new_model_calls"] or budget.calls != budget.cache_hits + budget.new_calls:
        raise ValueError("CONSTRAINED_CALL_ACCOUNTING_MISMATCH")
    streams = {"B": B, "C": C}
    if prior:
        for arm, name in FILES.items():
            expected = "".join(canonical_json(row) + "\n" for row in streams[arm]).encode("utf-8")
            if expected != (prior_path / name).read_bytes():
                raise ValueError("EXACT_CONSTRAINED_REPLAY_RESULT_MISMATCH:" + arm)
        if budget.new_calls or unchanged != _cache_contents(cache) or verify(prior_path) != prior:
            raise ValueError("CONSTRAINED_REPLAY_INPUT_OR_CACHE_MUTATION")

    metrics = generation_metrics(B)
    costs = _cost("B", B, {"B": budget.snapshot()}, replay=bool(prior), synthetic=synthetic, sample_count=len(selected))
    by_task = {task: {**_coverage([r for r in C if r["qa_type"] == task]),
                    **generation_metrics([r for r in B if r["qa_type"] == task])} for task in workload["qa_type_counts"]}
    mode = "replay" if prior else "run"
    result = {"format": BATCH_FORMAT, "status": "COMPLETE", "execution_mode": mode, "cohort": cohort["cohort"],
              "subset": subset, "cohort_manifest_sha256": cohort["manifest_sha256"], "selection_sha256": selection_sha,
              **workload, **metrics, **_coverage(C), "by_qa_type": by_task,
              "engineering_gate": "FAIL" if metrics["technical_failure_samples"] else "PASS",
              "constraint_failure_samples": sum(bool(r["constraint_errors"]) for r in B),
              "constraint_error_counts": dict(Counter(e for r in B for e in r["constraint_errors"])),
              "finish_reason_counts": dict(Counter(r["call"]["generation_metadata"].get("finish_reason", "UNAVAILABLE")
                                                    for r in B if r["call"])),
              "model_calls_made": costs["new_llm_calls"], "synthetic_backend_calls": costs["synthetic_calls"],
              "logical_generation_calls": budget.calls, "cache_hits": budget.cache_hits,
              "recorded_latency_seconds": costs["recorded_latency_seconds"], "cache_writes": 0 if prior else None,
              "exact_replay": "PASS" if prior else None, "repair_calls": 0, "semantic_quality": "NOT_REVIEWED",
              "synthetic_test": synthetic, "gt_used": False, "image_reads": 0, "certificate_writes": 0, "new_verified_count": 0}
    for arm, name in FILES.items():
        write(out / name, streams[arm], jsonl=True)
    write(out / "batch_summary.json", result)
    write(out / "protocol.json", spec)
    seal(out, format=BATCH_FORMAT, identity=identity, selection_sha256=selection_sha, execution_mode=mode,
         source_run_manifest_sha256=prior["manifest_sha256"] if prior else None,
         backend_fingerprint=backend.fingerprint(), synthetic_test=synthetic)
    verify(out)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    commands.add_parser("plan", help="show eligibility without loading a model")
    for mode in ("run", "replay"):
        command = commands.add_parser(mode)
        command.add_argument("--config", dest="config_path", required=True)
        command.add_argument("--cache-dir", required=True)
        command.add_argument("--output-dir", required=True)
        if mode == "replay":
            command.add_argument("--run-dir", dest="replay_of", required=True)
    for command in commands.choices.values():
        command.add_argument("--cohort-dir", required=True)
        command.add_argument("--subset", choices=("all", "failure8"), default="all")
    args = vars(parser.parse_args(argv))
    mode = args.pop("mode")
    try:
        if mode == "plan":
            result = plan(**args)
        else:
            print(canonical_json(plan(cohort_dir=args["cohort_dir"], subset=args["subset"])), flush=True)
            result = execute(**args, progress=True)
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        print(canonical_json({"status": "FAIL", "mode": mode, "error": str(exc)}))
        return 2
    print(canonical_json(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
