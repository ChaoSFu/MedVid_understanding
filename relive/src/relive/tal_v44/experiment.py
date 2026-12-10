"""Freeze TAL30 historical controls, generate SG variants once, and replay read-only."""

from collections import Counter
import hashlib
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
from relive.tal_v43.runner import _binding
from relive.tal_v43_mc import contract as mc
from relive.tal_v43_mc import workflow as history

from . import VERSION
from .contract import CONTROLS, VARIANTS, protocol, request


EXPERIMENT = VERSION + "-experiment"
RUN = VERSION + "-run"
INPUTS = "frozen_tal_inputs.jsonl"
RAW = "raw_claim_sets.jsonl"
TARGETS = "target_results.jsonl"
CONTROL_RAW = "historical_controls_raw.jsonl"
CONTROL_TARGETS = "historical_controls_targets.jsonl"
SCOPES = ("smoke3", "tal30")
PUBLIC_FIELDS = ("sample_key", "source_record_index", "question_sha256", "qa_type", "question", "target_id",
                 "target_action", "diagnostic_sample", "requirements", "requirements_sha256", "requirements_source",
                 "upstream_requirement_card_ids")
REQUIREMENT_FIELDS = {"requirement_id", "description", "type", "evidence_type", "importance"}


def _prompt_sha256(model_request):
    return hashlib.sha256(model_request["prompt"].encode("utf-8")).hexdigest()


def prepare(*, historical_root, output_dir):
    root = Path(historical_root).resolve()
    out = fresh_output(output_dir, root)
    experiment, live, replay, inputs, results, raw, summary = history.load_pair(
        root / "tal30_inputs", root / "tal30_run", root / "tal30_replay")
    bind = experiment["binding"]
    identity = live["identity"]
    if (bind["cohort"] != "tal30" or len(inputs) != 30 or bind["stage1_source"] != "PLAIN"
            or live["synthetic_test"] is not False or bind["synthetic_inputs"] is not False
            or identity["backend_config_sha256"] != mc.CONFIG_SHA256
            or identity["implementation_sha256"] != history._implementation_sha256()
            or identity["protocol_sha256"] != mc.protocol()["protocol_sha256"]
            or any(summary[k] != v for k, v in history.NO_EFFECTS.items())):
        raise ValueError("TAL44_REQUIRES_MATCHED_REAL_TAL30_BASELINES")

    public = [{key: row[key] for key in PUBLIC_FIELDS} for row in inputs]
    by_key = {row["sample_key"]: row for row in public}
    baseline, traces = [], []
    for result, entry in zip(results, raw):
        if result["arm"] not in CONTROLS:
            continue
        payload = mc.request(by_key[result["sample_key"]], result["arm"], identity)
        if (result["direct_context_supplied"] or result["generation_provenance"]["upstream_requirement_card_ids"]
                or _prompt_sha256(payload) != result["prompt_sha256"]
                or payload["planning_binding"]["model_input_sha256"] != result["effective_input_sha256"]):
            raise ValueError("TAL44_BASELINE_PROMPT_OR_CONTEXT_MISMATCH")
        baseline.append(result)
        traces.append(entry)

    spec = protocol()
    smoke_keys = sorted(by_key, key=lambda key: stable_hash([spec["smoke_seed"], key]))[:spec["smoke_count"]]
    binding = {"format": EXPERIMENT, "status": "FROZEN", "target_count": len(public),
               "smoke_source_indices": [by_key[key]["source_record_index"] for key in smoke_keys],
               "target_sha256": stable_hash(public), "historical_control_rows": len(baseline),
               "targets_with_requirements": sum(bool(row["requirements"]) for row in public),
               "source_cohort_sha256": bind["source_cohort_sha256"], "stage1_bank_sha256": bind["stage1_bank_sha256"],
               "stage1_bank_manifest_sha256": bind["stage1_bank_manifest_sha256"],
               "source_library_sha256": bind["library_sha256"], "source_index_manifest_sha256": bind["index_manifest_sha256"],
               "historical_experiment_sha256": experiment["manifest_sha256"], "historical_run_sha256": live["manifest_sha256"],
               "historical_replay_sha256": replay["manifest_sha256"], "protocol_sha256": spec["protocol_sha256"],
               "generalization_status": "TAL30_DEVELOPMENT_DIAGNOSTIC", "model_calls_made": 0,
               "stage2_direct_rag_queries": 0, **history.NO_EFFECTS}
    out.mkdir(parents=True)
    for name, values in ((INPUTS, public), (CONTROL_TARGETS, baseline), (CONTROL_RAW, traces)):
        write(out / name, values, jsonl=True)
    write(out / "prepare_summary.json", binding)
    write(out / "protocol.json", spec)
    seal(out, format=EXPERIMENT, binding=binding, source_root=str(root), smoke_keys=smoke_keys,
         baseline_backend_fingerprint=live["backend_fingerprint"])
    verify(out)
    return binding


def _prepared(path):
    path = Path(path)
    manifest = verify(path)
    data = rows(path / INPUTS)
    if (manifest["format"] != EXPERIMENT or read_json(path / "protocol.json") != protocol()
            or len(data) != manifest["binding"]["target_count"] or stable_hash(data) != manifest["binding"]["target_sha256"]
            or len({r["sample_key"] for r in data}) != len(data)
            or any(set(r) != set(PUBLIC_FIELDS) or r["qa_type"] != "tal" or r["upstream_requirement_card_ids"]
                   or r["question_sha256"] != stable_hash(r["question"]) or r["requirements_sha256"] != stable_hash(r["requirements"])
                   or any(set(q) != REQUIREMENT_FIELDS for q in r["requirements"]) for r in data)):
        raise ValueError("TAL44_FROZEN_PUBLIC_INPUT_MISMATCH")
    return manifest, data


def _selected(manifest, inputs, scope):
    if scope not in SCOPES:
        raise ValueError("TAL44_UNKNOWN_SCOPE")
    if scope == "tal30":
        return inputs
    keys = set(manifest["smoke_keys"])
    sample = [r for r in inputs if r["sample_key"] in keys]
    if len(sample) != protocol()["smoke_count"] or len(sample) != len(keys):
        raise ValueError("TAL44_SMOKE_SELECTION_MISMATCH")
    return sample


def _identity(experiment):
    path = Path(__file__).resolve().parent
    return {"experiment_manifest_sha256": experiment["manifest_sha256"],
            "protocol_sha256": protocol()["protocol_sha256"], "backend_config_sha256": mc.CONFIG_SHA256,
            "implementation_sha256": stable_hash({"comparison": history._implementation_sha256(),
                                                    **{name: digest(path / name) for name in ("contract.py", "experiment.py")}})}


def _result(row, arm, call):
    parsed = mc.parse_result(row, "MC2", call)
    return {**parsed, "arm": arm, "inference_origin_arm": arm, "requirements_supplied": bool(row["requirements"]),
            "direct_context_supplied": False,
            "generation_provenance": {**parsed["generation_provenance"], "tal44_prompt_factors": VARIANTS[arm]}}


def _raw(row, arm, call):
    return {**_binding(row, "T4", call), "arm": arm, "inference_origin_arm": arm, "call": call}


def run(*, experiment_dir, scope, config, cache_dir, output_dir, replay_of=None, progress=False):
    experiment, frozen = _prepared(experiment_dir)
    inputs = _selected(experiment, frozen, scope)
    identity = _identity(experiment)
    cfg = load_config(config)["backend"]
    if stable_hash(cfg) != identity["backend_config_sha256"]:
        raise ValueError("TAL44_REQUIRES_ORIGINAL_QWEN35_9B_CONFIG")
    prior = verify(replay_of) if replay_of else None
    if prior and (prior["format"] != RUN or prior["execution_mode"] != "run" or prior["scope"] != scope
                  or prior["identity"] != identity or prior["synthetic_test"] is not False):
        raise ValueError("TAL44_REPLAY_BINDING_MISMATCH")
    protected = [experiment_dir, config, experiment["source_root"], *([replay_of] if replay_of else [])]
    cache = Path(cache_dir).resolve() / VERSION
    if any(cache.is_relative_to(Path(x).resolve()) or Path(x).resolve().is_relative_to(cache) for x in protected):
        raise ValueError("TAL44_CACHE_OVERLAPS_INPUT")
    out = fresh_output(output_dir, cache, *protected)
    if prior and not cache.is_dir():
        raise ValueError("TAL44_REPLAY_CACHE_MISSING")
    before = _cache_contents(cache) if prior else None
    backend = ReplayBackend(prior["backend_fingerprint"], cfg) if prior else GenerationEnvelope(MeasuredLocalHF(cfg))
    fingerprint = backend.fingerprint()
    if fingerprint != experiment["baseline_backend_fingerprint"] or fingerprint.get("synthetic") is not False:
        raise ValueError("TAL44_BACKBONE_DIFFERS_FROM_REAL_BASELINES")
    inference = CachedInference(backend, ArtifactStore(cache))
    budget = Budget(len(inputs) * len(VARIANTS))
    raw, results = [], []
    for index, row in enumerate(inputs, 1):
        for arm in VARIANTS:
            call = _generate(inference, request(row, arm, identity), budget, replay=bool(prior))
            raw.append(_raw(row, arm, call))
            results.append(_result(row, arm, call))
        if progress:
            print(canonical_json({"processed": index, "target_count": len(inputs),
                                  "new_calls": budget.new_calls, "cache_hits": budget.cache_hits}), flush=True)
    if budget.calls != budget.max_calls or budget.calls != budget.new_calls + budget.cache_hits:
        raise ValueError("TAL44_SINGLE_ATTEMPT_ACCOUNTING_MISMATCH")
    if verify(experiment_dir) != experiment:
        raise ValueError("TAL44_EXPERIMENT_CHANGED_DURING_RUN")
    streams = {RAW: raw, TARGETS: results}
    if prior:
        for name, stream in streams.items():
            expected = (Path(replay_of) / name).read_bytes()
            if "".join(canonical_json(row) + "\n" for row in stream).encode("utf-8") != expected:
                raise ValueError("TAL44_EXACT_REPLAY_MISMATCH:" + name)
        if budget.new_calls or before != _cache_contents(cache) or verify(replay_of) != prior:
            raise ValueError("TAL44_REPLAY_MUTATED_CACHE_OR_RUN")
    summary = {"format": RUN, "status": "COMPLETE", "execution_mode": "replay" if prior else "run", "scope": scope,
               "target_count": len(inputs), "new_arm_target_rows": len(results), "model_calls_made": budget.new_calls,
               "cached_requests": budget.cache_hits, "usage": budget.snapshot(), "synthetic_test": False,
               "historical_baseline_model_calls": 0, "stage2_direct_rag_queries": 0,
               "outcomes_by_arm": {arm: dict(Counter(r["status"] for r in results if r["arm"] == arm)) for arm in VARIANTS},
               "technical_failures": sum(r["status"] in history.TECHNICAL_FAILURES for r in results),
               "exact_replay": "PASS" if prior else None, "cache_writes": 0 if prior else None, **history.NO_EFFECTS}
    out.mkdir(parents=True)
    for name, stream in streams.items():
        write(out / name, stream, jsonl=True)
    write(out / "run_summary.json", summary)
    seal(out, format=RUN, execution_mode=summary["execution_mode"], scope=scope, identity=identity, synthetic_test=False,
         backend_fingerprint=fingerprint, source_run_manifest_sha256=prior["manifest_sha256"] if prior else None)
    verify(out)
    return summary


def load_pair(experiment_dir, run_dir, replay_dir):
    experiment, frozen = _prepared(experiment_dir)
    live, replay = verify(run_dir), verify(replay_dir)
    summary = read_json(Path(run_dir) / "run_summary.json")
    check = read_json(Path(replay_dir) / "run_summary.json")
    inputs = _selected(experiment, frozen, live["scope"])
    identity = _identity(experiment)
    if (live["format"] != RUN or replay["format"] != RUN or live["execution_mode"] != "run"
            or replay["execution_mode"] != "replay" or live["scope"] != replay["scope"]
            or live["identity"] != identity or replay["identity"] != identity
            or replay["source_run_manifest_sha256"] != live["manifest_sha256"]
            or live["backend_fingerprint"] != replay["backend_fingerprint"]
            or live["backend_fingerprint"] != experiment["baseline_backend_fingerprint"]
            or live["synthetic_test"] is not False or replay["synthetic_test"] is not False
            or check["exact_replay"] != "PASS" or any(check[k] != 0 for k in ("model_calls_made", "cache_writes"))
            or any(live["files"][name] != replay["files"][name] for name in (RAW, TARGETS))):
        raise ValueError("TAL44_REPORT_REQUIRES_MATCHED_EXACT_REPLAY")
    raw, results = rows(Path(run_dir) / RAW), rows(Path(run_dir) / TARGETS)
    expected = [(row, arm) for row in inputs for arm in VARIANTS]
    if len(raw) != len(expected) or len(results) != len(expected):
        raise ValueError("TAL44_OUTPUT_COUNT_MISMATCH")
    for (row, arm), entry, result in zip(expected, raw, results):
        call = entry["call"]
        if (call["prompt_sha256"] != _prompt_sha256(request(row, arm, identity))
                or call["raw_response_sha256"] != stable_hash(call["raw_response"])
                or entry != _raw(row, arm, call) or result != _result(row, arm, call)):
            raise ValueError("TAL44_RESULT_OR_PROMPT_BINDING_MISMATCH")
    keys = {row["sample_key"] for row in inputs}
    controls = [r for r in rows(Path(experiment_dir) / CONTROL_TARGETS) if r["sample_key"] in keys]
    control_raw = [r for r in rows(Path(experiment_dir) / CONTROL_RAW) if r["sample_key"] in keys]
    if len(controls) != len(keys) * len(CONTROLS) or len(control_raw) != len(controls):
        raise ValueError("TAL44_HISTORICAL_CONTROL_COVERAGE_MISMATCH")
    return experiment, live, replay, inputs, controls + results, control_raw + raw, summary
