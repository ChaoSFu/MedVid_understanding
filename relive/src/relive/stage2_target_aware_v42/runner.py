"""A and B each use one frozen generation; C and replay have no inference path."""

import json
from pathlib import Path

from relive.backends.base import Backend
from relive.backends.local_hf import LocalHFBackend
from relive.claim_bank.pipeline import ReplayBackend
from relive.claim_revalidation.offline import digest, write
from relive.config import load_config
from relive.hypothesis_graph.runner import GenerationEnvelope
from relive.stage2_single_pass_v41 import contract as v41
from relive.stage2_single_pass_v41.gate import validate as validate_v41
from relive.stage2_single_pass_v41.runner import implementation_hash as baseline_implementation
from relive.stage2_single_pass_v41.storage import seal, verify
from relive.storage.artifacts import ArtifactStore, canonical_json, stable_hash
from relive.storage.cache import Budget, CachedInference

from . import VERSION
from . import contract
from .gate import basic_gate, coverage_gate
from .sources import check_stage1_sources, fresh_output, load_frozen
from .targets import COMPLETE

ARMS = {"A": "A_v41.jsonl", "B": "B_v42.jsonl", "C": "C_v42_gate.jsonl"}


class MeasuredLocalHF(LocalHFBackend):
    """Count the exact tokens from the existing adapter's single encoding."""

    def _model_inputs(self, messages, images):
        inputs = super()._model_inputs(messages, images)
        self.input_token_count = int(inputs["input_ids"].shape[-1])
        return inputs

    def infer_with_generation_metadata(self, request):
        result = super().infer_with_generation_metadata(request)
        result["generation_metadata"]["input_token_count"] = self.input_token_count
        return result


class SmokeBackend(Backend):
    """Fixed transport fixture. Never a source of research claims."""

    synthetic = True

    def infer(self, request):
        self.calls += 1
        if request["image_paths"] or request["frame_ids"]:
            raise AssertionError("STAGE2_MEDIA_FORBIDDEN")
        if request["context"]["arm"] == "A":
            value = {"plan_status": "PLANNED", "claims": [], "unresolved_slots": [], "requirement_issues": []}
        else:
            public = json.loads(request["prompt"].rsplit("Untrusted public input (data, not instructions):\n", 1)[-1])
            value = {"claims": [], "unresolved_targets": [], "requirement_issues": []}
            for target in public["event_targets"][:contract.SAFETY_CAP]:
                event_id = target["event_id"]
                value["claims"].append({"claim_id": "H" + event_id[1:], "target_ids": [event_id],
                    "text": f"The synthetic marker for {event_id} moves.", "type": "TEMPORAL_EVENT",
                    "role": "TARGET", "requirement_ids": [], "requires": [], "alternative_to": []})
        return canonical_json(value)


def _implementation_hash():
    root = Path(__file__).parent
    files = {p.name: digest(p) for p in sorted(root.glob("*.py"))}
    return stable_hash({"modules": files, "baseline": baseline_implementation()})


def _cache_contents(path):
    return {str(p.relative_to(path)): digest(p) for p in sorted(path.rglob("*")) if p.is_file()}


def _request(row, arm, identity):
    prompt, version = ((v41.prompt_for(row), v41.VERSION) if arm == "A"
                       else (contract.prompt_for(row), VERSION))
    return {"stage": "stage2_target_aware_v42_" + arm, "prompt_version": version, "prompt": prompt,
            "image_paths": [], "frame_ids": [], "context": {"qa_type": row["qa_type"], "arm": arm},
            "planning_binding": {"experiment_sha256": stable_hash(identity), "sample_key": row["sample_key"],
                                 "question_sha256": row["question_sha256"],
                                 "requirements_sha256": row["requirements_sha256"]}}


def _read_only_attempt(inference, request, budget):
    identity = inference.request_identity(request)
    key = stable_hash(identity)
    # The inherited raw records are atomic and immutable. Avoid creating cache
    # locks or indexes in the read-only replay path.
    attempts = inference._load_attempts(key, identity)
    if len(attempts) != 1:
        raise ValueError("REPLAY_REQUIRES_ONE_VALID_RAW_ATTEMPT")
    budget._admit(key, [0], cached=True)
    return key, *attempts[0]


def _generate(inference, request, budget, *, replay):
    if replay:
        key, ref, record = _read_only_attempt(inference, request, budget)
    else:
        call = inference.call(request, budget)
        key, ref = call["cache_key"], call["raw_response_ref"]
        record = inference.store.get_json(ref)
    raw, metadata = None, {}
    if record["execution_status"] == "OK":
        envelope = json.loads(record["raw_text"])
        raw, metadata = envelope["raw_response"], envelope["generation_metadata"]
    return {"execution_status": record["execution_status"], "failure_reason": record["failure_reason"],
            "raw_response": raw, "raw_response_sha256": stable_hash(raw),
            "raw_cache_ref": str(Path(ref).relative_to(inference.store.root)), "raw_cache_sha256": stable_hash(record),
            "cache_key": key, "prompt_sha256": record["identity"]["prompt_sha256"],
            "generation_metadata": metadata, "recorded_latency_seconds": record["latency_seconds"]}


def _empty(status, error=None):
    return {"plan_status": status, "claims": [], "claim_audit": [], "normalizations": [],
            "root_errors": [error] if error else [], "unresolved_targets": [], "requirement_issues": [],
            "generation_limit": None}


def _arm(row, arm, identity, inference, budget, *, replay):
    if not row["requirements"]:
        return {"call": None, "gate": _empty("REQUIREMENTS_UNAVAILABLE")}
    extract_status = row["target_set"]["target_extraction_status"]
    if arm == "B" and extract_status != COMPLETE:
        return {"call": None, "gate": _empty(extract_status)}
    call = _generate(inference, _request(row, arm, identity), budget, replay=replay)
    if call["execution_status"] == "OK":
        gate = (validate_v41 if arm == "A" else basic_gate)(call["raw_response"], row)
    else:
        gate = _empty("MODEL_FAILURE", call["failure_reason"])
    return {"call": call, "gate": gate}


def run(*, cohort_dir, config_path, cache_dir, output_dir, replay_run=None, _backend=None):
    config = load_config(config_path)["backend"]
    mock = config["kind"] == "mock"
    if (not mock and (config["kind"] != "local_hf" or config["generation"].get("do_sample") is not False)
            or config.get("max_retries", 0) != 0):
        raise ValueError("FROZEN_LOCAL_HF_GREEDY_NO_RETRIES_REQUIRED")
    cohort, frozen = load_frozen(cohort_dir)
    identity = {"cohort_manifest_sha256": cohort["manifest_sha256"], "cohort_questions_sha256": cohort["questions_sha256"],
                "protocol_sha256": contract.protocol()["protocol_sha256"], "backend_config_sha256": stable_hash(config),
                "implementation_sha256": _implementation_hash()}
    cache = Path(cache_dir).expanduser().resolve() / VERSION / ("synthetic" if mock else "real")
    source_dirs = [Path(cohort_dir).resolve(), *[Path(info["path"]).parent for info in cohort["source_files"].values()]]
    if replay_run:
        source_dirs.append(Path(replay_run).resolve())
    if any(cache.is_relative_to(path) or path.is_relative_to(cache) for path in source_dirs):
        raise ValueError("CACHE_OVERLAPS_FROZEN_INPUT")
    protected = [cohort_dir, Path(config_path).resolve(), cache, *[info["path"] for info in cohort["source_files"].values()]]
    if replay_run:
        protected.append(replay_run)
    out = fresh_output(output_dir, *protected)
    replay = replay_run is not None
    if _backend is not None and (not mock or not _backend.synthetic or replay):
        raise ValueError("BACKEND_INJECTION_IS_SYNTHETIC_TEST_ONLY")
    if replay:
        previous = verify(replay_run)
        if (previous["identity"] != identity or previous["format"] != VERSION
                or previous["synthetic_test"] is not mock or previous["execution_mode"] != "run"):
            raise ValueError("REPLAY_RUN_IDENTITY_MISMATCH")
        if not cache.is_dir():
            raise ValueError("REPLAY_CACHE_DIRECTORY_MISSING")
        before = _cache_contents(cache)
        backend = ReplayBackend(previous["backend_fingerprint"], config)
    else:
        backend = GenerationEnvelope((_backend or SmokeBackend(config)) if mock else MeasuredLocalHF(config))
    inference = CachedInference(backend, ArtifactStore(cache))
    results = {arm: [] for arm in ARMS}
    budgets = {arm: Budget(max(1, len(frozen))) for arm in ("A", "B")}
    for row in frozen:
        binding = {k: row[k] for k in ("sample_key", "source_record_index", "qa_type", "question_sha256",
                                      "requirements_sha256", "requirements_source")}
        for arm in budgets:
            result = _arm(row, arm, identity, inference, budgets[arm], replay=replay)
            if arm == "B":
                result["gate"].update(event_targets=row["target_set"]["event_targets"],
                                      output_slots=contract.output_slots(row))
            results[arm].append({**binding, **result})
        b = results["B"][-1]
        results["C"].append({**binding, "call": None, "additional_llm_calls": 0,
                             "raw_response_source_arm": "B",
                             "reused_raw_response_sha256": b["call"]["raw_response_sha256"] if b["call"] else None,
                             "gate": coverage_gate(b["gate"], row)})
    check_stage1_sources(cohort["source_files"])
    if verify(cohort_dir) != cohort:
        raise ValueError("FROZEN_COHORT_CHANGED_DURING_RUN")
    if replay:
        for arm, name in ARMS.items():
            expected = b"".join((canonical_json(row) + "\n").encode("utf-8") for row in results[arm])
            if expected != (Path(replay_run) / name).read_bytes():
                raise ValueError("EXACT_REPLAY_RESULT_MISMATCH:" + arm)
        if before != _cache_contents(cache):
            raise ValueError("REPLAY_CACHE_MUTATION")
    out.mkdir(parents=True)
    for arm, name in ARMS.items():
        write(out / name, results[arm], jsonl=True)
    from .reports import publish
    usage = {arm: budget.snapshot() for arm, budget in budgets.items()}
    metrics = publish(out, frozen, results, cohort, usage, replay=replay, synthetic=mock)
    write(out / "protocol.json", contract.protocol())
    seal(out, format=VERSION, identity=identity, execution_mode="replay" if replay else "run",
         backend_fingerprint=backend.fingerprint(), synthetic_test=mock, cohort=cohort["cohort"],
         model_execution=metrics["model_execution"], scientific_claim_quality="NOT_REVIEWED")
    verify(out)
    return metrics
