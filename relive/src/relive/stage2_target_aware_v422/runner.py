"""Run one typed completion per question or audit saved V4.2.1 responses."""

import json
from pathlib import Path

from relive.claim_bank.pipeline import ReplayBackend
from relive.claim_revalidation.offline import digest, write
from relive.config import load_config
from relive.hypothesis_graph.runner import GenerationEnvelope
from relive.hypothesis_graph.sources import rows
from relive.stage2_single_pass_v41.storage import seal, verify
from relive.stage2_target_aware_v421 import VERSION as V421
from relive.stage2_target_aware_v421.runner import BINDING_FIELDS, FILES as PREVIOUS_FILES, _identity as previous_identity
from relive.stage2_target_aware_v42.contract import output_slots
from relive.stage2_target_aware_v42.runner import MeasuredLocalHF, SmokeBackend as FlatSmokeBackend, _cache_contents, _generate
from relive.stage2_target_aware_v42.sources import check_stage1_sources, fresh_output, load_frozen
from relive.stage2_target_aware_v42.targets import COMPLETE
from relive.storage.artifacts import ArtifactStore, canonical_json, stable_hash
from relive.storage.cache import Budget, CachedInference

from . import VERSION
from .contract import prompt_for, protocol
from .gate import basic_gate, coverage_gate, empty_generation
from .reports import publish

NEW_FILES = {"B_v422": "B_v422.jsonl", "C_v422": "C_v422_gate.jsonl"}
AUDIT_FILES = {"B_v421_reaudited": "B_v421_reaudited.jsonl", "C_v421_under_v422": "C_v421_under_v422.jsonl"}


class SmokeBackend(FlatSmokeBackend):
    def infer(self, request):
        response = json.loads(super().infer(request))
        groups = {}
        for claim in response["claims"]:
            groups.setdefault(claim.pop("type"), []).append(claim)
        return canonical_json({**response, "claims": groups})


def _load_baseline(path, frozen, cohort, expected_identity, *, synthetic):
    manifest = verify(path)
    actual_identity = {k: v for k, v in manifest["identity"].items() if k != "v42_baseline_manifest_sha256"}
    if (manifest["format"] != V421 or manifest["execution_mode"] != "run" or manifest["synthetic_test"] is not synthetic
            or manifest["cohort"] != cohort["cohort"] or actual_identity != expected_identity
            or not set(PREVIOUS_FILES.values()).issubset(manifest["files"])):
        raise ValueError("V421_BASELINE_IDENTITY_MISMATCH")
    old = {arm: rows(path / filename) for arm, filename in PREVIOUS_FILES.items()}
    bindings = [tuple(r[k] for k in BINDING_FIELDS) for r in frozen]
    if any([tuple(r[k] for k in BINDING_FIELDS) for r in stream] != bindings for stream in old.values()):
        raise ValueError("V421_BASELINE_ROW_BINDING_MISMATCH")
    for row, b, c in zip(frozen, old["B_v421"], old["C_v421"]):
        targets = row["target_set"]["event_targets"]
        if b["gate"]["event_targets"] != targets or c["gate"]["event_targets"] != targets:
            raise ValueError("V421_BASELINE_TARGET_BINDING_MISMATCH")
        call = b["call"]
        sha = stable_hash(call["raw_response"]) if call else None
        if (sha != (call or {}).get("raw_response_sha256") or sha != c["reused_raw_response_sha256"]
                or c["additional_llm_calls"] != 0 or c["call"] is not None):
            raise ValueError("V421_BASELINE_RAW_RESPONSE_MISMATCH")
    return manifest, old


def _request(row, identity):
    return {"stage": "stage2_target_aware_v422_B", "prompt_version": VERSION, "prompt": prompt_for(row),
            "image_paths": [], "frame_ids": [], "context": {"qa_type": row["qa_type"], "arm": "B"},
            "planning_binding": {"experiment_sha256": stable_hash(identity), "sample_key": row["sample_key"],
                                 "question_sha256": row["question_sha256"], "requirements_sha256": row["requirements_sha256"]}}


def _evaluate(row, call, *, historical, source):
    binding = {k: row[k] for k in BINDING_FIELDS}
    extraction = row["target_set"]["target_extraction_status"]
    if not row["requirements"]:
        base = empty_generation("REQUIREMENTS_UNAVAILABLE")
    elif extraction != COMPLETE:
        base = empty_generation(extraction)
    elif call is None:
        raise ValueError("MISSING_ORDINARY_GENERATION_CALL")
    elif call["execution_status"] != "OK":
        base = empty_generation("MODEL_FAILURE", call["failure_reason"])
    else:
        base = basic_gate(call["raw_response"], row, historical=historical)
    base.update(event_targets=row["target_set"]["event_targets"], output_slots=output_slots(row))
    return ({**binding, "gate": base, "call": call},
            {**binding, "gate": coverage_gate(base, row), "call": None, "additional_llm_calls": 0,
             "raw_response_source_arm": source, "reused_raw_response_sha256": (call or {}).get("raw_response_sha256")})


def run(*, cohort_dir, config_path, output_dir, baseline_run_dir=None, cache_dir=None, replay_run=None,
        audit_only=False, _backend=None):
    if audit_only and (not baseline_run_dir or cache_dir or replay_run or _backend is not None):
        raise ValueError("AUDIT_REQUIRES_BASELINE_WITHOUT_CACHE_OR_BACKEND")
    if not audit_only and not cache_dir:
        raise ValueError("GENERATION_OR_REPLAY_REQUIRES_CACHE")
    config = load_config(config_path)["backend"]
    synthetic = config["kind"] == "mock"
    if (not synthetic and (config["kind"] != "local_hf" or config["generation"].get("do_sample") is not False)
            or config.get("max_retries", 0) != 0):
        raise ValueError("FROZEN_LOCAL_HF_GREEDY_NO_RETRIES_REQUIRED")
    if _backend is not None and (not synthetic or not _backend.synthetic or replay_run):
        raise ValueError("BACKEND_INJECTION_IS_SYNTHETIC_TEST_ONLY")
    cohort, frozen = load_frozen(cohort_dir)
    if not frozen:
        raise ValueError("EMPTY_FROZEN_COHORT")
    _, prev = previous_identity(cohort, config)
    code = {p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    generation_identity = {**prev, "protocol_sha256": protocol()["protocol_sha256"],
                           "implementation_sha256": stable_hash({"previous": prev["implementation_sha256"], "v422": code})}
    baseline_path = Path(baseline_run_dir).expanduser().resolve() if baseline_run_dir else None
    baseline, old = (_load_baseline(baseline_path, frozen, cohort, prev, synthetic=synthetic) if baseline_path else (None, {}))
    identity = {**generation_identity, "v421_baseline_manifest_sha256": (baseline or {}).get("manifest_sha256")}
    replay = replay_run is not None
    mode = "audit" if audit_only else "replay" if replay else "run"
    protected = [Path(cohort_dir).resolve(), *[Path(info["path"]).parent for info in cohort["source_files"].values()]]
    protected += [Path(p).resolve() for p in (baseline_path, replay_run) if p]
    cache = Path(cache_dir).expanduser().resolve() / VERSION / ("synthetic" if synthetic else "real") if cache_dir else None
    if cache is not None:
        if any(cache.is_relative_to(path) or path.is_relative_to(cache) for path in protected):
            raise ValueError("CACHE_OVERLAPS_FROZEN_INPUT")
        protected.append(cache)
    out = fresh_output(output_dir, *protected, config_path)
    files = {**({} if audit_only else NEW_FILES), **(AUDIT_FILES if baseline else {})}
    budget = Budget(len(frozen))
    fingerprint = (baseline or {}).get("backend_fingerprint")
    if not audit_only:
        if replay:
            saved = verify(replay_run)
            if (saved["format"] != VERSION or saved["identity"] != identity or saved["execution_mode"] != "run"
                    or saved["synthetic_test"] is not synthetic or not set(files.values()).issubset(saved["files"])):
                raise ValueError("REPLAY_RUN_IDENTITY_MISMATCH")
            if not cache.is_dir():
                raise ValueError("REPLAY_CACHE_DIRECTORY_MISSING")
            before = _cache_contents(cache)
            backend = ReplayBackend(saved["backend_fingerprint"], config)
        else:
            inner = (_backend or SmokeBackend(config)) if synthetic else MeasuredLocalHF(config)
            backend = GenerationEnvelope(inner)
        fingerprint = backend.fingerprint()
        if baseline and fingerprint != baseline["backend_fingerprint"]:
            raise ValueError("V421_BASELINE_BACKEND_FINGERPRINT_MISMATCH")
        inference = CachedInference(backend, ArtifactStore(cache))
    results = {arm: [] for arm in files}
    for i, row in enumerate(frozen):
        if baseline:
            b, c = _evaluate(row, old["B_v421"][i]["call"], historical=True, source="B_v421")
            results["B_v421_reaudited"].append(b)
            results["C_v421_under_v422"].append(c)
        if not audit_only:
            call = (_generate(inference, _request(row, generation_identity), budget, replay=replay)
                    if row["requirements"] and row["target_set"]["target_extraction_status"] == COMPLETE else None)
            b, c = _evaluate(row, call, historical=False, source="B_v422")
            results["B_v422"].append(b)
            results["C_v422"].append(c)
    check_stage1_sources(cohort["source_files"])
    if verify(cohort_dir) != cohort or baseline and verify(baseline_path) != baseline:
        raise ValueError("FROZEN_INPUT_CHANGED_DURING_RUN")
    if replay:
        for arm, name in files.items():
            expected = "".join(canonical_json(r) + "\n" for r in results[arm]).encode("utf-8")
            if expected != (Path(replay_run) / name).read_bytes():
                raise ValueError("EXACT_REPLAY_RESULT_MISMATCH:" + arm)
        if before != _cache_contents(cache):
            raise ValueError("REPLAY_CACHE_MUTATION")
    out.mkdir(parents=True)
    for arm, name in files.items():
        write(out / name, results[arm], jsonl=True)
    metrics = publish(out, frozen, results, old, cohort, budget.snapshot(), mode=mode, synthetic=synthetic,
                      baseline_hash=identity["v421_baseline_manifest_sha256"], files=files)
    write(out / "protocol.json", protocol())
    seal(out, format=VERSION, identity=identity, execution_mode=mode, backend_fingerprint=fingerprint,
         synthetic_test=synthetic, cohort=cohort["cohort"], model_execution=metrics["model_execution"],
         semantic_quality="NOT_REVIEWED")
    verify(out)
    return metrics
