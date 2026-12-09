"""Freeze public TAL inputs and run or replay the four-arm paired workload."""

from collections import Counter
from pathlib import Path

from relive.claim_bank.pipeline import ReplayBackend
from relive.claim_revalidation.offline import digest, read_json, write
from relive.config import load_config
from relive.hypothesis_graph.runner import GenerationEnvelope
from relive.hypothesis_graph.sources import rows
from relive.stage2_single_pass_v41.storage import seal, verify
from relive.stage2_target_aware_v42.runner import MeasuredLocalHF, _cache_contents, _generate
from relive.stage2_target_aware_v42.sources import fresh_output
from relive.storage.artifacts import ArtifactStore, canonical_json, stable_hash
from relive.storage.cache import Budget, CachedInference
from relive.tal_v43.inputs import _medical_context
from relive.tal_v43.runner import _binding
from relive.tal_v43_plain import _plain_plans, _public_targets

from . import VERSION
from .contract import ARMS, CONFIG_SHA256, parse_result, protocol, request


EXPERIMENT = VERSION + "-experiment"
RUN = VERSION + "-run"
INPUTS = "frozen_tal_inputs.jsonl"
RAW = "raw_claim_sets.jsonl"
TARGETS = "target_results.jsonl"
NO_EFFECTS = {"gt_used": False, "image_reads": 0, "certificate_writes": 0, "new_verified_count": 0,
              "retry_calls": 0, "repair_calls": 0, "critic_calls": 0}
TECHNICAL_FAILURES = {"INVALID_OUTPUT", "TRUNCATED", "MODEL_FAILURE"}


def _open_index(path):
    from RAG.stage1_rag.corpus import Retriever

    return Retriever(path)


def prepare(*, cohort_dir, index_dir, output_dir, plain_bank=None, _index=None):
    cohort, kind, targets = _public_targets(cohort_dir)
    source = cohort["source_files"]["plain"]
    bank = Path(plain_bank or source["path"]).expanduser().resolve()
    index_dir = Path(index_dir).expanduser().resolve()
    protected = [Path(cohort_dir).resolve(), bank.parent, index_dir]
    out = fresh_output(output_dir, *protected)
    index_path = index_dir / "manifest.json"
    index_sha = digest(index_path)
    index = _index or _open_index(index_dir)
    if index.manifest["synthetic_test"] is not (_index is not None):
        raise ValueError("MC_PREPARE_REQUIRES_REAL_INDEX_EXCEPT_IN_FIXTURE_TESTS")
    plans = _plain_plans(bank, source, targets)
    inputs = []
    for target in targets:
        inputs.append({**target, **plans[target["sample_key"]],
                       "retrieval": _medical_context(index, target["target_action"])})
    if verify(cohort_dir) != cohort or digest(index_path) != index_sha:
        raise ValueError("MC_INPUT_CHANGED_DURING_PREPARE")
    req = sum(bool(r["requirements"]) for r in inputs)
    context = sum(bool(r["retrieval"]["provided_cards"]) for r in inputs)
    summary = {"format": EXPERIMENT, "status": "FROZEN", "cohort": kind, "target_count": len(inputs),
               "source_cohort_sha256": cohort["manifest_sha256"], "arm_target_rows": len(ARMS) * len(inputs),
               "stage1_source": "PLAIN", "stage1_bank_sha256": source["sha256"],
               "stage1_bank_manifest_sha256": source["upstream_manifest_sha256"],
               "index_manifest_sha256": index_sha, "library_sha256": index.manifest["source_library_sha256"],
               "knowledge_policy": index.manifest["knowledge_policy"], "synthetic_inputs": _index is not None,
               "targets_with_requirements": req, "targets_with_direct_context": context,
               "index_queries": len(inputs), "maximum_distinct_requests": 2 * len(inputs) + req + context,
               "targets_without_requirements": [r["source_record_index"] for r in inputs if not r["requirements"]],
               "model_calls_made": 0, **NO_EFFECTS}
    out.mkdir(parents=True)
    write(out / INPUTS, inputs, jsonl=True)
    write(out / "prepare_summary.json", summary)
    write(out / "protocol.json", protocol())
    seal(out, format=EXPERIMENT, binding=summary, input_dirs=[str(p) for p in protected])
    verify(out)
    return summary


def _load_experiment(directory):
    root = Path(directory)
    manifest = verify(root)
    if manifest["format"] != EXPERIMENT or read_json(root / "protocol.json") != protocol():
        raise ValueError("MC_EXPERIMENT_OR_PROTOCOL_MISMATCH")
    inputs = rows(root / INPUTS)
    summary = manifest["binding"]
    if (len(inputs) != summary["target_count"] or len({r["sample_key"] for r in inputs}) != len(inputs)
            or any(r["qa_type"] != "tal" or stable_hash(r["question"]) != r["question_sha256"]
                   or stable_hash(r["requirements"]) != r["requirements_sha256"]
                   or r["upstream_requirement_card_ids"] or r["requirements_source"] not in {"PLAIN", "REQUIREMENTS_UNAVAILABLE"}
                   for r in inputs)):
        raise ValueError("MC_FROZEN_INPUT_BINDING_INVALID")
    return manifest, inputs


def _implementation_sha256():
    src = Path(__file__).resolve().parents[1]
    files = ("tal_v43_mc/__init__.py", "tal_v43_mc/contract.py", "tal_v43_mc/workflow.py", "tal_v43/contract.py",
             "tal_v43/runner.py", "hypothesis_graph/runner.py", "stage2_target_aware_v42/runner.py",
             "storage/cache.py", "backends/local_hf.py")
    return stable_hash({name: digest(src / name) for name in files})


def _result(row, arm, origin, call):
    parsed = parse_result(row, arm, call)
    return {**parsed, "arm": arm, "inference_origin_arm": origin,
            "requirements_supplied": arm == "MC2" and bool(row["requirements"]),
            "direct_context_supplied": arm == "MC3" and bool(row["retrieval"]["provided_cards"])}


def run(*, experiment_dir, config, cache_dir, output_dir, replay_of=None, progress=False, _backend=None):
    experiment, inputs = _load_experiment(experiment_dir)
    cfg = load_config(config)["backend"]
    synthetic = cfg["kind"] == "mock"
    prior = verify(replay_of) if replay_of else None
    if _backend is not None and (not synthetic or not _backend.synthetic or prior):
        raise ValueError("MC_BACKEND_INJECTION_FOR_FIXTURES_ONLY")
    if synthetic and not (_backend or prior and prior["synthetic_test"]):
        raise ValueError("MC_SYNTHETIC_RUN_REQUIRES_FIXTURE_BACKEND")
    if cfg.get("max_retries", 0) != 0 or (not synthetic and (
            stable_hash(cfg) != CONFIG_SHA256 or experiment["binding"]["synthetic_inputs"])):
        raise ValueError("MC_REQUIRES_ORIGINAL_QWEN35_9B_GREEDY_CONFIG_AND_REAL_INPUTS")
    identity = {"experiment_manifest_sha256": experiment["manifest_sha256"],
                "protocol_sha256": protocol()["protocol_sha256"], "implementation_sha256": _implementation_sha256(),
                "backend_config_sha256": stable_hash(cfg)}
    if prior and (prior["format"] != RUN or prior["execution_mode"] != "run" or prior["identity"] != identity
                  or prior["synthetic_test"] is not synthetic):
        raise ValueError("MC_REPLAY_BINDING_MISMATCH")
    cache = Path(cache_dir).resolve() / VERSION / ("synthetic" if synthetic else "real")
    protected = [experiment_dir, config, *experiment["input_dirs"]]
    if replay_of:
        protected.append(replay_of)
    if any(cache.is_relative_to(Path(x).resolve()) or Path(x).resolve().is_relative_to(cache) for x in protected):
        raise ValueError("MC_CACHE_OVERLAPS_INPUT")
    out = fresh_output(output_dir, cache, *protected)
    if prior and not cache.is_dir():
        raise ValueError("MC_REPLAY_CACHE_MISSING")
    before = _cache_contents(cache) if prior else None
    backend = (ReplayBackend(prior["backend_fingerprint"], cfg) if prior
               else GenerationEnvelope(_backend or MeasuredLocalHF(cfg)))
    fingerprint = backend.fingerprint()
    inference = CachedInference(backend, ArtifactStore(cache))
    budget = Budget(experiment["binding"]["maximum_distinct_requests"])
    raw, results = [], []
    for index, row in enumerate(inputs, 1):
        by_request = {}
        for arm, legacy_arm in ARMS.items():
            model_request = request(row, arm, identity)
            request_hash = stable_hash(model_request)
            if request_hash not in by_request:
                by_request[request_hash] = (arm, _generate(inference, model_request, budget, replay=bool(prior)))
            origin, call = by_request[request_hash]
            raw.append({**_binding(row, legacy_arm, call), "arm": arm, "inference_origin_arm": origin, "call": call})
            results.append(_result(row, arm, origin, call))
        if progress:
            print(canonical_json({"processed": index, "target_count": len(inputs), "new_calls": budget.new_calls,
                                  "cache_hits": budget.cache_hits}), flush=True)
    if budget.calls != budget.max_calls or budget.calls != budget.cache_hits + budget.new_calls:
        raise ValueError("MC_DISTINCT_REQUEST_ACCOUNTING_MISMATCH")
    if verify(experiment_dir) != experiment:
        raise ValueError("MC_EXPERIMENT_CHANGED_DURING_RUN")
    streams = {RAW: raw, TARGETS: results}
    if prior:
        for name, stream in streams.items():
            observed = "".join(canonical_json(row) + "\n" for row in stream).encode("utf-8")
            if observed != (Path(replay_of) / name).read_bytes():
                raise ValueError("MC_EXACT_REPLAY_MISMATCH:" + name)
        if budget.new_calls or _cache_contents(cache) != before or verify(replay_of) != prior:
            raise ValueError("MC_REPLAY_MUTATED_CACHE_OR_SOURCE")
    by_arm = {arm: dict(Counter(r["status"] for r in results if r["arm"] == arm)) for arm in ARMS}
    summary = {"format": RUN, "status": "COMPLETE", "execution_mode": "replay" if prior else "run",
               "cohort": experiment["binding"]["cohort"], "target_count": len(inputs), "arm_target_rows": len(results),
               "technical_failures": sum(r["status"] in TECHNICAL_FAILURES for r in results), "by_arm_outcomes": by_arm,
               "identical_requests_reused": len(results) - budget.calls, "usage": budget.snapshot(),
               "synthetic_test": synthetic, "model_calls_made": 0 if synthetic else budget.new_calls,
               "synthetic_backend_calls": budget.new_calls if synthetic else 0,
               "cache_writes": 0 if prior else None, "exact_replay": "PASS" if prior else None, **NO_EFFECTS}
    out.mkdir(parents=True)
    for name, stream in streams.items():
        write(out / name, stream, jsonl=True)
    write(out / "run_summary.json", summary)
    seal(out, format=RUN, identity=identity, synthetic_test=synthetic, execution_mode=summary["execution_mode"],
         source_run_manifest_sha256=prior["manifest_sha256"] if prior else None, backend_fingerprint=fingerprint)
    verify(out)
    return summary


def load_pair(experiment_dir, run_dir, replay_dir):
    experiment, inputs = _load_experiment(experiment_dir)
    original, replay = verify(run_dir), verify(replay_dir)
    summary = read_json(Path(run_dir) / "run_summary.json")
    check = read_json(Path(replay_dir) / "run_summary.json")
    if (original["format"] != RUN or replay["format"] != RUN or original["execution_mode"] != "run"
            or replay["execution_mode"] != "replay" or original["identity"] != replay["identity"]
            or original["identity"]["experiment_manifest_sha256"] != experiment["manifest_sha256"]
            or replay["source_run_manifest_sha256"] != original["manifest_sha256"]
            or original["backend_fingerprint"] != replay["backend_fingerprint"]
            or check["exact_replay"] != "PASS" or any(check[key] != 0 for key in ("model_calls_made", "cache_writes"))
            or any(original["files"][name] != replay["files"][name] for name in (RAW, TARGETS))):
        raise ValueError("MC_REPORT_REQUIRES_MATCHED_EXACT_REPLAY")
    results, raw = rows(Path(run_dir) / TARGETS), rows(Path(run_dir) / RAW)
    expected = [(row, arm) for row in inputs for arm in ARMS]
    if len(raw) != len(expected) or len(results) != len(expected) or summary["synthetic_test"] is not original["synthetic_test"]:
        raise ValueError("MC_REPORT_RESULT_COUNTS_MISMATCH")
    for (row, arm), target, entry in zip(expected, results, raw):
        call = entry["call"]
        if (entry["arm"] != arm or entry["sample_key"] != row["sample_key"]
                or stable_hash(call["raw_response"]) != entry["response_sha256"]
                or target != _result(row, arm, entry["inference_origin_arm"], call)):
            raise ValueError("MC_REPORT_RESULT_BINDING_MISMATCH")
    return experiment, original, replay, inputs, results, raw, summary
