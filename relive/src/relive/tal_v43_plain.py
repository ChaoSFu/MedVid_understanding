"""TAL Stage 2 using the frozen, question-only Stage 1 requirements."""

import argparse
from collections import Counter
from pathlib import Path

from relive.claim_bank.pipeline import ReplayBackend
from relive.claim_revalidation.offline import digest, read_json, write
from relive.config import load_config
from relive.hypothesis_graph.runner import GenerationEnvelope
from relive.hypothesis_graph.sources import rows
from relive.stage2_single_pass_v41.storage import seal, verify
from relive.stage2_target_aware_v42.runner import MeasuredLocalHF, _cache_contents, _generate
from relive.stage2_target_aware_v42.sources import COHORT, _plan, fresh_output, write_csv
from relive.stage2_target_aware_v42.targets import COMPLETE, extract_targets
from relive.storage.artifacts import ArtifactStore, canonical_json, stable_hash
from relive.storage.cache import Budget, CachedInference
from relive.tal_v43 import runner as v43_runner
from relive.tal_v43.contract import protocol, request
from relive.tal_v43.inputs import COHORTS, SMOKE_INDICES, load_prepared
from relive.tal_v43.report import REVIEW_FIELDS, _check_run, _rate, _review_queue


VERSION = "relive-tal-v43-plain-v1"
ARM = "T4_PLAIN"
EXPERIMENT = VERSION + "-experiment"
RUN = VERSION + "-run"
INPUTS = "tal_plain_inputs.jsonl"
RAW = v43_runner.RAW
TARGETS = v43_runner.TARGETS
PAIR_FIELDS = ("sample_key", "source_record_index", "question_sha256", "target_id", "target_action")
NO_EFFECTS = {"gt_used": False, "image_reads": 0, "direct_rag_queries": 0,
              "certificate_writes": 0, "new_verified_count": 0}
CHECKPOINT = "e8028cd2e14f4d3fe26e6c90020d07f6f3e5aacc8bcf9ebfadfb12ae89241cec"


def _public_targets(cohort_dir):
    # Use the existing cohort seal and project only question-derived fields.
    # The historical RAG plans and knowledge index are unnecessary here.
    cohort = verify(cohort_dir)
    if cohort["format"] != COHORT or cohort["cohort"] not in COHORTS:
        raise ValueError("TAL_PLAIN_REQUIRES_ORIGINAL_SMOKE6_OR_DEV90")
    frozen = rows(Path(cohort_dir) / "frozen_questions.jsonl")
    if len(frozen) != cohort["question_count"] or stable_hash(frozen) != cohort["questions_sha256"]:
        raise ValueError("TAL_PLAIN_COHORT_SEAL_MISMATCH")
    kind, count = COHORTS[cohort["cohort"]]
    selected = [r for r in frozen if r["qa_type"] == "tal"]
    indices = {r["source_record_index"] for r in selected}
    if (len(selected) != count or len(indices) != count or len({r["sample_key"] for r in selected}) != count
            or (kind == "smoke2" and indices != SMOKE_INDICES) or (kind == "tal30" and indices & SMOKE_INDICES)):
        raise ValueError("TAL_PLAIN_FROZEN_SELECTION_MISMATCH")
    targets = []
    for row in selected:
        parsed = extract_targets(row["question"], "tal")
        if (parsed != row["target_set"] or row["question_sha256"] != stable_hash(row["question"])
                or parsed["target_extraction_status"] != COMPLETE or len(parsed["event_targets"]) != 1):
            raise ValueError("TAL_PLAIN_TARGET_BINDING_MISMATCH")
        event = parsed["event_targets"][0]
        targets.append({**{k: row[k] for k in ("sample_key", "source_record_index", "question_sha256", "qa_type", "question")},
                        "target_id": event["event_id"], "target_action": event["label"],
                        "diagnostic_sample": kind == "smoke2"})
    return cohort, kind, targets


def _plain_plans(path, source, targets):
    bank_hash = digest(path)
    meta_path = path.parent / "bank_manifest.json"
    audit_path = path.parent / "gt_isolation_audit.json"
    meta, audit = read_json(meta_path), read_json(audit_path)
    if (bank_hash != source["sha256"] or not source["upstream_manifest_verified"]
            or digest(meta_path) != source["upstream_manifest_sha256"]
            or meta["format"] != "relive-claimgen-bank-manifest-v1" or meta["stage"] != 1
            or meta["dry_run"] is not False or meta["synthetic_test"] is not False
            or meta["artifact_sha256"].get("claim_bank.jsonl") != bank_hash
            or meta["artifact_sha256"].get(audit_path.name) != digest(audit_path)
            or audit.get("status") != "PASS" or audit.get("gt_used") is not False
            or audit.get("forbidden_source_values_accessed") is not False):
        raise ValueError("TAL_PLAIN_INVALID_STAGE1_BANK_OR_GT_AUDIT")

    selected = {r["sample_key"]: r for r in targets}
    plans = {}
    plain = rows(path)
    for item in plain:
        key = item["sample_key"]
        if key not in selected:
            continue
        target = selected[key]
        if (key in plans or type(item["source_record_index"]) is not int or item["stage"] != 1
                or any(item[k] != target[k] for k in ("qa_type", "question", "source_record_index"))
                or key != f'medvidu-{item["dataset_sha256"]}-{item["source_record_index"]:06d}'):
            raise ValueError("TAL_PLAIN_STAGE1_QUESTION_OR_DATASET_MISMATCH")
        requirements, reason = _plan(item, rag=False)
        plans[key] = {"requirements": requirements or [], "requirements_sha256": stable_hash(requirements or []),
                      "requirements_source": "PLAIN" if requirements else "REQUIREMENTS_UNAVAILABLE",
                      "stage1_status": item["planning_status"], "skip_reason": reason,
                      "upstream_requirement_card_ids": {}}
    if (plans.keys() != selected.keys() or len(plain) != meta["sample_count"] or digest(path) != bank_hash
            or digest(meta_path) != source["upstream_manifest_sha256"]):
        raise ValueError("TAL_PLAIN_INCOMPLETE_OR_CHANGED_STAGE1_BANK")
    return plans


def prepare(*, cohort_dir, output_dir, plain_bank=None):
    cohort, kind, targets = _public_targets(cohort_dir)
    source = cohort["source_files"]["plain"]
    bank = Path(plain_bank or source["path"]).expanduser().resolve()
    out = fresh_output(output_dir, cohort_dir, bank.parent)
    plans = _plain_plans(bank, source, targets)
    inputs = [{**r, **plans[r["sample_key"]]} for r in targets]
    if verify(cohort_dir) != cohort:
        raise ValueError("TAL_PLAIN_COHORT_CHANGED_DURING_PREPARATION")
    summary = {"format": EXPERIMENT, "status": "FROZEN", "arm": ARM, "cohort": kind,
               "source_cohort_sha256": cohort["manifest_sha256"], "stage1_no_rag_bank_sha256": source["sha256"],
               "stage1_bank_manifest_sha256": source["upstream_manifest_sha256"],
               "target_count": len(inputs), "eligible_targets": sum(bool(r["requirements"]) for r in inputs),
               "stage1_status_counts": dict(Counter(r["stage1_status"] for r in inputs)),
               "skipped_source_indices": [r["source_record_index"] for r in inputs if not r["requirements"]],
               "model_calls_made": 0, **NO_EFFECTS}
    out.mkdir(parents=True)
    write(out / INPUTS, inputs, jsonl=True)
    write(out / "prepare_summary.json", summary)
    seal(out, format=EXPERIMENT, binding=summary, input_dirs=[str(Path(cohort_dir).resolve()), str(bank.parent)],
         protocol_sha256=protocol()["protocol_sha256"])
    return summary


def _load(experiment_dir):
    manifest = verify(experiment_dir)
    if manifest["format"] != EXPERIMENT or manifest["protocol_sha256"] != protocol()["protocol_sha256"]:
        raise ValueError("TAL_PLAIN_EXPERIMENT_OR_PROTOCOL_MISMATCH")
    inputs = rows(Path(experiment_dir) / INPUTS)
    if (len(inputs) != manifest["binding"]["target_count"]
            or sum(bool(row["requirements"]) for row in inputs) != manifest["binding"]["eligible_targets"]):
        raise ValueError("TAL_PLAIN_INPUT_COUNT_MISMATCH")
    return manifest, inputs


def _implementation_hash():
    package = Path(__file__).resolve().parent
    files = ("tal_v43_plain.py", "tal_v43/contract.py", "tal_v43/runner.py", "storage/cache.py",
             "backends/local_hf.py", "hypothesis_graph/runner.py", "stage2_target_aware_v42/runner.py")
    return stable_hash({name: digest(package / name) for name in files})


def execute(*, experiment_dir, config_path, cache_dir, output_dir, replay_of=None, progress=False, _backend=None):
    experiment, inputs = _load(experiment_dir)
    cfg = load_config(config_path)["backend"]
    prior = verify(replay_of) if replay_of else None
    synthetic = cfg["kind"] == "mock"
    if synthetic and not ((_backend and _backend.synthetic) or (prior and prior["synthetic_test"])):
        raise ValueError("TAL_PLAIN_MOCK_ALLOWED_IN_TESTS_ONLY")
    if _backend is not None and (not synthetic or replay_of):
        raise ValueError("TAL_PLAIN_BACKEND_INJECTION_FORBIDDEN")
    if cfg.get("max_retries", 0) != 0 or not synthetic and (
            cfg["kind"] != "local_hf" or cfg["model"] != "Qwen3.5-9B" or cfg["generation"].get("do_sample") is not False
            or cfg.get("checkpoint_metadata_sha256") != CHECKPOINT):
        raise ValueError("TAL_PLAIN_REQUIRES_ORIGINAL_GREEDY_QWEN35_9B")
    identity = {"experiment_manifest_sha256": experiment["manifest_sha256"],
                "protocol_sha256": experiment["protocol_sha256"], "backend_config_sha256": stable_hash(cfg),
                "implementation_sha256": _implementation_hash()}
    if prior and (prior["format"] != RUN or prior["execution_mode"] != "run" or prior["identity"] != identity
                  or prior["synthetic_test"] is not synthetic):
        raise ValueError("TAL_PLAIN_REPLAY_BINDING_MISMATCH")
    protected = [experiment_dir, config_path, *experiment["input_dirs"]]
    if replay_of:
        protected.append(replay_of)
    cache = Path(cache_dir).resolve() / VERSION / ("synthetic" if synthetic else "real")
    if any(cache.is_relative_to(Path(x).resolve()) or Path(x).resolve().is_relative_to(cache) for x in protected):
        raise ValueError("TAL_PLAIN_CACHE_OVERLAPS_INPUT")
    out = fresh_output(output_dir, cache, *protected)
    if prior and not cache.is_dir():
        raise ValueError("TAL_PLAIN_REPLAY_CACHE_MISSING")
    before = _cache_contents(cache) if prior else None
    backend = (ReplayBackend(prior["backend_fingerprint"], cfg) if prior
               else GenerationEnvelope(_backend or MeasuredLocalHF(cfg)))
    fingerprint = backend.fingerprint()
    inference = CachedInference(backend, ArtifactStore(cache))
    eligible = experiment["binding"]["eligible_targets"]
    budget = Budget(max(eligible, 1))
    raw, results = [], []
    for row in inputs:
        if row["requirements"]:
            call = _generate(inference, request(row, "T4", identity), budget, replay=bool(prior))
            binding = v43_runner._binding(row, "T4", call)
            raw.append({**binding, "arm": ARM, "call": call})
            result = v43_runner._parse_row(row, "T4", call)
        else:
            result = {**{k: row[k] for k in (*PAIR_FIELDS, "requirements_sha256")}, "claims": [],
                      "status": "PLAIN_REQUIREMENTS_UNAVAILABLE", "skip_reason": row["skip_reason"]}
        results.append({**result, "arm": ARM, "plain_stage1_status": row["stage1_status"]})
        if progress:
            print(canonical_json({"source_record_index": row["source_record_index"], "status": result["status"],
                                  "processed": len(results), "target_count": len(inputs)}), flush=True)
    if budget.calls != eligible or budget.calls != budget.new_calls + budget.cache_hits:
        raise ValueError("TAL_PLAIN_SINGLE_ATTEMPT_ACCOUNTING_MISMATCH")
    if verify(experiment_dir) != experiment:
        raise ValueError("TAL_PLAIN_INPUT_CHANGED_DURING_RUN")
    streams = {RAW: raw, TARGETS: results}
    if prior:
        for name, stream in streams.items():
            observed = "".join(canonical_json(row) + "\n" for row in stream).encode("utf-8")
            if observed != (Path(replay_of) / name).read_bytes():
                raise ValueError("TAL_PLAIN_EXACT_REPLAY_MISMATCH:" + name)
        if budget.new_calls or before != _cache_contents(cache) or verify(replay_of) != prior:
            raise ValueError("TAL_PLAIN_REPLAY_MUTATED_INPUT_OR_CACHE")
    summary = {"format": RUN, "status": "COMPLETE", "execution_mode": "replay" if prior else "run", "arm": ARM,
               "cohort": experiment["binding"]["cohort"], "target_count": len(results), "eligible_targets": eligible,
               "outcomes": dict(Counter(row["status"] for row in results)), "usage": budget.snapshot(),
               "structural_coverage": _rate(sum(bool(r["claims"]) for r in results), len(results)),
               "model_calls_made": 0 if synthetic else budget.new_calls,
               "synthetic_backend_calls": budget.new_calls if synthetic else 0, "synthetic_test": synthetic,
               "cache_writes": 0 if prior else None, "exact_replay": "PASS" if prior else None,
               "semantic_quality": "NOT_REVIEWED", "retry_calls": 0, "repair_calls": 0, **NO_EFFECTS}
    out.mkdir(parents=True)
    for name, stream in streams.items():
        write(out / name, stream, jsonl=True)
    write(out / "run_summary.json", summary)
    write(out / "protocol.json", protocol())
    seal(out, format=RUN, identity=identity, synthetic_test=synthetic, execution_mode=summary["execution_mode"],
         source_run_manifest_sha256=prior["manifest_sha256"] if prior else None, backend_fingerprint=fingerprint)
    return summary


def compare(*, experiment_dir, run_dir, replay_dir, reference_experiment, reference_run, output_dir):
    out = fresh_output(output_dir, experiment_dir, run_dir, replay_dir, reference_experiment, reference_run)
    exp, inputs = _load(experiment_dir)
    run, replay = verify(run_dir), verify(replay_dir)
    replay_summary = read_json(Path(replay_dir) / "run_summary.json")
    if (run["format"] != RUN or run["execution_mode"] != "run" or replay["format"] != RUN
            or replay["execution_mode"] != "replay" or replay["identity"] != run["identity"]
            or replay["source_run_manifest_sha256"] != run["manifest_sha256"] or replay_summary["exact_replay"] != "PASS"
            or run["identity"]["experiment_manifest_sha256"] != exp["manifest_sha256"]
            or any(run["files"][name] != replay["files"][name] for name in (RAW, TARGETS))
            or any(replay_summary[k] != 0 for k in ("model_calls_made", "cache_writes", "synthetic_backend_calls"))):
        raise ValueError("TAL_PLAIN_COMPARISON_REPLAY_MISMATCH")
    reference_exp, cohort, reference_inputs = load_prepared(reference_experiment)
    ref, _, reference, _, _ = _check_run(reference_run, reference_exp, reference_inputs)
    if (cohort["manifest_sha256"] != exp["binding"]["source_cohort_sha256"]
            or run["synthetic_test"] != ref["synthetic_test"]
            or run["backend_fingerprint"] != ref["backend_fingerprint"]
            or any(run["identity"][key] != ref["identity"][key] for key in ("backend_config_sha256", "protocol_sha256"))):
        raise ValueError("TAL_PLAIN_COMPARISON_COHORT_OR_BACKBONE_MISMATCH")
    plain = rows(Path(run_dir) / TARGETS)
    reference = [row for row in reference if row["arm"] == "T4"]
    expected = [tuple(row[k] for k in PAIR_FIELDS) for row in inputs]
    if any([tuple(row[k] for k in PAIR_FIELDS) for row in group] != expected for group in (plain, reference)):
        raise ValueError("TAL_PLAIN_COMPARISON_TARGET_MISMATCH")
    pairs, review_rows = [], []
    for a, b in zip(plain, reference):
        source = b["generation_provenance"]["stage1_requirements_source"]
        if b["generation_provenance"]["direct_rag_status"] != "NOT_SUPPLIED":
            raise ValueError("TAL_PLAIN_COMPARISON_REQUIRES_NO_DIRECT_RAG")
        matched = a["status"] != "PLAIN_REQUIREMENTS_UNAVAILABLE" and source == "RAG"
        pairs.append({**{k: a[k] for k in PAIR_FIELDS}, "both_planned_and_distinct_arms": matched,
                      "plain_t4": a, "reference_t4": b, "reference_stage1_source": source})
        if matched:
            review_rows.extend((a, {**b, "arm": "T4_RAG_REQUIREMENTS"}))
    salt = stable_hash([run["manifest_sha256"], ref["manifest_sha256"]])
    queue, key_map = _review_queue(review_rows, inputs, salt)
    matched_pairs = [p for p in pairs if p["both_planned_and_distinct_arms"]]
    matched_count = len(matched_pairs)
    plain_valid = sum(bool(p["plain_t4"]["claims"]) for p in matched_pairs)
    rag_valid = sum(bool(p["reference_t4"]["claims"]) for p in matched_pairs)
    summary = {"status": "COMPLETE", "cohort": exp["binding"]["cohort"], "synthetic_test": run["synthetic_test"],
               "paired_targets": len(pairs), "paired_with_plain_and_rag_requirements": matched_count,
               "plain_structural_coverage_on_paired_subset": _rate(plain_valid, matched_count),
               "rag_structural_coverage_on_paired_subset": _rate(rag_valid, matched_count),
               "semantic_quality": "NOT_REVIEWED", "comparison_scope": "REPLACEMENT_OF_EXISTING_STAGE1_PLANS",
               "model_calls_made": 0, "cache_writes": 0, **NO_EFFECTS}
    out.mkdir(parents=True)
    write(out / "paired_results.jsonl", pairs, jsonl=True)
    write_csv(out / "tal_plain_blind_review.csv", [queue[rid] for rid in sorted(queue)], REVIEW_FIELDS)
    write(out / "review_unblind_key.jsonl", [key_map[rid] for rid in sorted(key_map)], jsonl=True)
    write(out / "comparison_summary.json", summary)
    seal(out, format=VERSION + "-comparison", plain_run=run["manifest_sha256"], reference_run=ref["manifest_sha256"])
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode, arguments in {
        "prepare": ("cohort-dir", "output-dir"),
        "run": ("experiment-dir", "config", "cache-dir", "output-dir"),
        "replay": ("experiment-dir", "config", "cache-dir", "run-dir", "output-dir"),
        "compare": ("experiment-dir", "run-dir", "replay-dir", "reference-experiment", "reference-run", "output-dir"),
    }.items():
        command = sub.add_parser(mode)
        for name in arguments:
            command.add_argument("--" + name, required=True)
    sub.choices["prepare"].add_argument("--plain-bank")
    sub.choices["run"].add_argument("--progress", action="store_true")
    args = vars(parser.parse_args())
    mode = args.pop("mode")
    try:
        if mode == "prepare":
            summary = prepare(**args)
        elif mode == "compare":
            summary = compare(**args)
        else:
            args["config_path"] = args.pop("config")
            args["replay_of"] = args.pop("run_dir", None)
            summary = execute(**args)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(canonical_json({"status": "FAIL", "mode": mode, "error": str(exc)}), flush=True)
        return 2
    print(canonical_json(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
