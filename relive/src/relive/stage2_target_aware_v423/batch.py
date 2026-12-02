"""Scale the V4.2.2 generator and V4.2.3 audit on frozen TAL and Dense questions."""

import argparse
from collections import Counter
import json
from pathlib import Path

from relive.claim_revalidation.offline import digest, read_json, write
from relive.hypothesis_graph.sources import rows
from relive.stage2_single_pass_v41.storage import seal, verify
from relive.stage2_target_aware_v42.sources import (
    COHORT, DEFAULT_SEED, EXPECTED, IDENTITY, SMOKE6, TASKS, _checked_bank, _plan,
    check_stage1_sources, freeze, fresh_output, load_extraction, load_frozen,
)
from relive.stage2_target_aware_v42.targets import COMPLETE
from relive.stage2_target_aware_v422.runner import run as run_v422
from relive.storage.artifacts import stable_hash

from .audit import audit

FORMAT = "relive-stage2-target-aware-v423-batch-v1"
EXPECTED_COUNTS = {"dev90": dict.fromkeys(TASKS, 30), "full": EXPECTED}
NORMALIZED_FILES = ("C_v422_normalized.jsonl", "normalization_audit.jsonl")


def freeze_batch(*, extraction_dir, plain_bank, rag_plans, cohort, output_dir, seed=DEFAULT_SEED):
    if cohort == "dev90":
        freeze(extraction_dir=extraction_dir, plain_bank=plain_bank, rag_plans=rag_plans,
               cohort=cohort, output_dir=output_dir, seed=seed)
        return plan(cohort_dir=output_dir)
    if cohort != "full":
        raise ValueError("UNKNOWN_BATCH_COHORT")

    extraction, plain_path, rag_path = (Path(p).expanduser().resolve()
                                        for p in (extraction_dir, plain_bank, rag_plans))
    out = fresh_output(output_dir, extraction, plain_path.parent, rag_path.parent)
    extraction_sha = digest(extraction / "manifest.json")
    data = load_extraction(extraction)
    if Counter(r["qa_type"] for r in data) != EXPECTED or len({r["source_record_index"] for r in data}) != len(data):
        raise ValueError("FULL_TAL_DENSE_QUESTION_COVERAGE_MISMATCH")
    public = {r["sample_key"]: r for r in data}
    plain, plain_meta = _checked_bank(plain_path, public, rag=False)
    rag, rag_meta = _checked_bank(rag_path, public, rag=True)
    source_files = {"plain": plain_meta, "rag": rag_meta}
    frozen = []
    for row in data:
        key = row["sample_key"]
        plain_row = plain.get(key)
        requirements, reason = _plan(rag.get(key), rag=True)
        origin, fallback = "RAG", None
        if requirements is None:
            fallback = f"RAG_{reason}"
            requirements, reason = _plan(plain_row, rag=False)
            origin = "PLAIN_FALLBACK" if requirements is not None else "REQUIREMENTS_UNAVAILABLE"
            if requirements is None:
                fallback = f"{fallback};PLAIN_{reason}"
        requirements = requirements or []
        frozen.append({**{k: row[k] for k in (*IDENTITY, "question_sha256", "target_set")},
                       "public_source": (plain_row or {}).get("data_source") or "UNKNOWN",
                       "requirements": requirements, "requirements_sha256": stable_hash(requirements),
                       "requirements_source": origin, "fallback_reason": fallback})
    check_stage1_sources(source_files)
    if digest(extraction / "manifest.json") != extraction_sha:
        raise ValueError("EXTRACTION_CHANGED_DURING_BATCH_FREEZE")
    out.mkdir(parents=True)
    write(out / "frozen_questions.jsonl", frozen, jsonl=True)
    write(out / "frozen_sample_manifest.json", {"status": "FROZEN", "cohort": cohort,
          **_workload(frozen), "source_files": source_files,
          "source_record_indices": [r["source_record_index"] for r in frozen],
          "selection_rule": "All public TAL and Dense question rows in global source-record order",
          "selection_uses_model_results": False, "new_model_calls": 0, "gt_used": False})
    seal(out, format=COHORT, cohort=cohort, question_count=len(frozen), questions_sha256=stable_hash(frozen),
         extraction_sha256=extraction_sha, source_files=source_files)
    return plan(cohort_dir=out)


def _load_cohort(path):
    cohort, frozen = load_frozen(path)
    indices = {r["source_record_index"] for r in frozen}
    if (cohort["cohort"] not in EXPECTED_COUNTS
            or Counter(r["qa_type"] for r in frozen) != EXPECTED_COUNTS[cohort["cohort"]]
            or len(indices) != len(frozen)):
        raise ValueError("BATCH_COHORT_CARDINALITY_MISMATCH")
    if cohort["cohort"] == "dev90" and indices.intersection(SMOKE6):
        raise ValueError("DEV90_OVERLAPS_SMOKE6")
    return cohort, frozen


def _workload(frozen):
    counts = Counter()
    for row in frozen:
        extraction_status = row["target_set"]["target_extraction_status"]
        if not row["requirements"]:
            counts["REQUIREMENTS_UNAVAILABLE"] += 1
        else:
            counts["ELIGIBLE" if extraction_status == COMPLETE else extraction_status] += 1
    return {"sample_count": len(frozen), "qa_type_counts": dict(Counter(r["qa_type"] for r in frozen)),
            "requirement_source_counts": dict(Counter(r["requirements_source"] for r in frozen)),
            "target_extraction_counts": dict(Counter(r["target_set"]["target_extraction_status"] for r in frozen)),
            "generation_eligibility_counts": dict(counts), "max_new_model_calls": counts["ELIGIBLE"],
            "declared_target_count": sum(len(r["target_set"]["event_targets"]) for r in frozen)}


def plan(*, cohort_dir):
    cohort, frozen = _load_cohort(cohort_dir)
    return {"format": FORMAT, "status": "FROZEN", "cohort": cohort["cohort"],
            "cohort_manifest_sha256": cohort["manifest_sha256"], **_workload(frozen),
            "contains_smoke6_indices": sorted({r["source_record_index"] for r in frozen}.intersection(SMOKE6)),
            "new_model_calls": 0, "gt_used": False}


def _task_metrics(frozen, audited, normalized):
    result = {}
    for task in TASKS:
        examples = [r for r in frozen if r["qa_type"] == task]
        cases = [r for r in audited["cases"] if r["qa_type"] == task]
        gates = [r["gate"] for r in normalized if r["qa_type"] == task]
        missed = [m for gate in gates for m in gate["target_mappings"] if not m["structural_claim_ids"]]
        result[task] = {**_workload(examples),
                        "source_structural_covered": sum(c["source_structural_covered"] for c in cases),
                        "normalized_structural_covered": sum(c["normalized_structural_covered"] for c in cases),
                        "normalized_outcome_counts": dict(Counter(g["generation_outcome"] for g in gates)),
                        "uncovered_target_reasons": dict(Counter(m["unresolved_reason"] or m["executability"]
                                                                  for m in missed))}
    return result


def execute(*, cohort_dir, config_path, cache_dir, output_dir, baseline_run_dir=None, replay_of=None):
    cohort, frozen = _load_cohort(cohort_dir)
    prior_path = Path(replay_of).expanduser().resolve() if replay_of else None
    protected = [cohort_dir, config_path, cache_dir, *[Path(s["path"]).parent for s in cohort["source_files"].values()]]
    protected.extend(p for p in (baseline_run_dir, prior_path) if p)
    out = fresh_output(output_dir, *protected)
    prior = verify(prior_path) if prior_path else None
    if prior and (prior["format"] != FORMAT or prior["execution_mode"] != "run"
                  or prior["cohort_manifest_sha256"] != cohort["manifest_sha256"]):
        raise ValueError("BATCH_REPLAY_COHORT_MISMATCH")

    out.mkdir(parents=True)
    raw_dir = out / "raw_run"
    audit_dir = out / "audit"
    raw = run_v422(cohort_dir=cohort_dir, config_path=config_path, cache_dir=cache_dir, output_dir=raw_dir,
                   baseline_run_dir=baseline_run_dir, replay_run=prior_path / "raw_run" if prior_path else None)
    audited = audit(source_run_dir=raw_dir, cohort_dir=cohort_dir, output_dir=audit_dir)
    if prior:
        replay_audit = read_json(raw_dir / "audit/cache_replay.json")
        if (replay_audit["status"] != "PASS" or replay_audit["new_model_calls"] or replay_audit["cache_writes"]
                or not replay_audit["replay_exact_arm_artifact_bytes"]):
            raise ValueError("BATCH_RAW_REPLAY_FAILED")
        if (any(digest(audit_dir / name) != digest(prior_path / "audit" / name) for name in NORMALIZED_FILES)
                or verify(prior_path) != prior):
            raise ValueError("BATCH_NORMALIZED_REPLAY_MISMATCH")

    normalized = rows(audit_dir / NORMALIZED_FILES[0])
    costs = raw["current_generation_cost"]
    workload = _workload(frozen)
    if (costs["logical_generation_calls"] != workload["max_new_model_calls"]
            or costs["logical_generation_calls"] != raw["new_model_calls"] + costs["synthetic_calls"] + costs["cache_hits"]):
        raise ValueError("BATCH_GENERATION_CALL_ACCOUNTING_MISMATCH")
    mode = "replay" if prior else "run"
    result = {"format": FORMAT, "status": "COMPLETE", "execution_mode": mode, "cohort": cohort["cohort"],
              "cohort_manifest_sha256": cohort["manifest_sha256"],
              "v421_baseline_manifest_sha256": raw["v421_baseline_manifest_sha256"],
              **workload, "logical_generation_calls": costs["logical_generation_calls"],
              "model_calls_made": raw["new_model_calls"], "synthetic_backend_calls": costs["synthetic_calls"],
              "cache_hits": costs["cache_hits"], "recorded_latency_seconds": costs["recorded_latency_seconds"],
              "cache_writes": 0 if prior else None, "exact_replay": "PASS" if prior else None,
              "source_engineering_gate": audited["source_engineering_gate"],
              "normalized_engineering_gate": audited["normalized_engineering_gate"],
              "normalized_technical_failure_samples": audited["normalized_generation_metrics"]["technical_failure_samples"],
              "normalization_counts": audited["normalization_counts"], "structural_coverage": audited["structural_coverage"],
              "by_qa_type": _task_metrics(frozen, audited, normalized), "semantic_quality": audited["semantic_quality"],
              "synthetic_test": raw["synthetic_test"], "gt_used": False, "image_reads": 0,
              "normalization_model_calls": audited["new_model_calls"], "certificate_writes": 0, "new_verified_count": 0}
    write(out / "batch_summary.json", result)
    seal(out, format=FORMAT, execution_mode=mode, cohort_manifest_sha256=cohort["manifest_sha256"],
         source_batch_manifest_sha256=prior["manifest_sha256"] if prior else None, synthetic_test=raw["synthetic_test"])
    verify(out)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    freeze_parser = commands.add_parser("freeze", help="freeze dev90 or the full TAL and Dense cohort")
    for option in ("extraction-dir", "plain-bank", "rag-plans", "output-dir"):
        freeze_parser.add_argument("--" + option, required=True)
    freeze_parser.add_argument("--cohort", choices=EXPECTED_COUNTS, required=True)
    freeze_parser.add_argument("--seed", default=DEFAULT_SEED)
    commands.add_parser("plan", help="report eligibility and the call ceiling without inference").add_argument(
        "--cohort-dir", required=True)
    for mode in ("run", "replay"):
        command = commands.add_parser(mode, help=f"{mode} generation and normalize saved responses")
        for option in ("cohort-dir", "cache-dir", "output-dir"):
            command.add_argument("--" + option, required=True)
        command.add_argument("--config", dest="config_path", required=True)
        command.add_argument("--baseline-run-dir", help="optional V4.2.1 run on the exact same cohort")
        if mode == "replay":
            command.add_argument("--run-dir", dest="replay_of", required=True)
    args = vars(parser.parse_args(argv))
    mode = args.pop("mode")
    try:
        if mode in ("run", "replay"):
            print(json.dumps({**plan(cohort_dir=args["cohort_dir"]), "execution_mode": mode},
                             ensure_ascii=False, sort_keys=True), flush=True)
        result = {"freeze": freeze_batch, "plan": plan, "run": execute, "replay": execute}[mode](**args)
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        print(json.dumps({"status": "FAIL", "mode": mode, "error": str(exc)}, ensure_ascii=False))
        return 2
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
