"""Single-pass revised generation with optional read-only V4.2 comparison."""

from pathlib import Path

from relive.claim_bank.pipeline import ReplayBackend
from relive.claim_revalidation.offline import digest, write
from relive.config import load_config
from relive.hypothesis_graph.runner import GenerationEnvelope
from relive.hypothesis_graph.sources import rows
from relive.stage2_single_pass_v41.storage import seal, verify
from relive.stage2_target_aware_v42 import VERSION as V42
from relive.stage2_target_aware_v42.contract import output_slots, protocol as v42_protocol
from relive.stage2_target_aware_v42.runner import (
    ARMS as V42_ARMS, MeasuredLocalHF, SmokeBackend, _cache_contents, _empty, _generate,
    _implementation_hash as v42_implementation_hash,
)
from relive.stage2_target_aware_v42.sources import check_stage1_sources, fresh_output, load_frozen
from relive.stage2_target_aware_v42.targets import COMPLETE
from relive.storage.artifacts import ArtifactStore, canonical_json, stable_hash
from relive.storage.cache import Budget, CachedInference

from . import VERSION
from .contract import prompt_for, protocol
from .gate import basic_gate, coverage_gate
from .reports import publish

FILES = {"B_v421": "B_v421.jsonl", "C_v421": "C_v421_gate.jsonl"}
COMMON_BASELINE = "C_v42_under_v421"
BINDING_FIELDS = ("sample_key", "source_record_index", "qa_type", "question_sha256",
                  "requirements_sha256", "requirements_source")


def _identity(cohort, config):
    v42_identity = {"cohort_manifest_sha256": cohort["manifest_sha256"],
                    "cohort_questions_sha256": cohort["questions_sha256"],
                    "backend_config_sha256": stable_hash(config),
                    "protocol_sha256": v42_protocol()["protocol_sha256"],
                    "implementation_sha256": v42_implementation_hash()}
    root = Path(__file__).parent
    revision_identity = {**v42_identity, "protocol_sha256": protocol()["protocol_sha256"],
                         "implementation_sha256": stable_hash({
                             "v42": v42_identity["implementation_sha256"],
                             "current": {p.name: digest(p) for p in sorted(root.glob("*.py"))},
                         })}
    return v42_identity, revision_identity


def _load_baseline(path, cohort, frozen, old_identity, *, synthetic):
    manifest = verify(path)
    if (manifest["format"] != V42 or manifest["execution_mode"] != "run" or manifest["synthetic_test"] is not synthetic
            or manifest["cohort"] != cohort["cohort"] or manifest["identity"] != old_identity
            or not set(V42_ARMS.values()).issubset(manifest["files"])):
        raise ValueError("V42_BASELINE_IDENTITY_MISMATCH")
    streams = {f"{arm}_v41" if arm == "A" else f"{arm}_v42": rows(path / name) for arm, name in V42_ARMS.items()}
    expected = [tuple(row[k] for k in BINDING_FIELDS) for row in frozen]
    if any([tuple(row[k] for k in BINDING_FIELDS) for row in stream] != expected for stream in streams.values()):
        raise ValueError("V42_BASELINE_ROW_BINDING_MISMATCH")
    for row, b, c in zip(frozen, streams["B_v42"], streams["C_v42"]):
        targets = row["target_set"]["event_targets"]
        mappings = c["gate"]["target_mappings"]
        if (c["gate"]["event_targets"] != targets or b["gate"]["event_targets"] != targets
                or [(t["event_id"], t["label"]) for t in mappings] != [(t["event_id"], t["label"]) for t in targets]):
            raise ValueError("V42_BASELINE_TARGET_BINDING_MISMATCH")
        call = b["call"]
        raw_hash = stable_hash(call["raw_response"]) if call else None
        if (raw_hash != (call or {}).get("raw_response_sha256")
                or raw_hash != c["reused_raw_response_sha256"] or c["additional_llm_calls"] != 0 or c["call"] is not None):
            raise ValueError("V42_BASELINE_RAW_RESPONSE_MISMATCH")
    return manifest, streams


def _basic(row, call):
    if not row["requirements"]:
        return _empty("REQUIREMENTS_UNAVAILABLE")
    status = row["target_set"]["target_extraction_status"]
    if status != COMPLETE:
        return _empty(status)
    if call is None:
        raise ValueError("MISSING_ORDINARY_GENERATION_CALL")
    if call["execution_status"] != "OK":
        return _empty("MODEL_FAILURE", call["failure_reason"])
    return basic_gate(call["raw_response"], row)


def _request(row, identity):
    return {"stage": "stage2_target_aware_v421_B", "prompt_version": VERSION, "prompt": prompt_for(row),
            "image_paths": [], "frame_ids": [], "context": {"qa_type": row["qa_type"], "arm": "B"},
            "planning_binding": {"experiment_sha256": stable_hash(identity), "sample_key": row["sample_key"],
                                 "question_sha256": row["question_sha256"],
                                 "requirements_sha256": row["requirements_sha256"]}}


def _gated_row(row, call, base, *, source):
    return {**{k: row[k] for k in BINDING_FIELDS}, "call": None, "additional_llm_calls": 0,
            "raw_response_source_arm": source,
            "reused_raw_response_sha256": (call or {}).get("raw_response_sha256"),
            "gate": coverage_gate(base, row)}


def run(*, cohort_dir, config_path, cache_dir, output_dir, baseline_run_dir=None, replay_run=None, _backend=None):
    config = load_config(config_path)["backend"]
    synthetic = config["kind"] == "mock"
    if (not synthetic and (config["kind"] != "local_hf" or config["generation"].get("do_sample") is not False)
            or config.get("max_retries", 0) != 0):
        raise ValueError("FROZEN_LOCAL_HF_GREEDY_NO_RETRIES_REQUIRED")
    cohort, frozen = load_frozen(cohort_dir)
    if not frozen:
        raise ValueError("EMPTY_FROZEN_COHORT")
    before_v42, generation_identity = _identity(cohort, config)
    baseline_path = Path(baseline_run_dir).expanduser().resolve() if baseline_run_dir is not None else None
    baseline, old_rows = (_load_baseline(baseline_path, cohort, frozen, before_v42, synthetic=synthetic)
                          if baseline_path else (None, {}))
    identity = {**generation_identity, "v42_baseline_manifest_sha256": (baseline or {}).get("manifest_sha256")}
    cache = Path(cache_dir).expanduser().resolve() / VERSION / ("synthetic" if synthetic else "real")
    protected = [Path(cohort_dir).resolve(), *[Path(info["path"]).parent for info in cohort["source_files"].values()]]
    if baseline_path:
        protected.append(baseline_path)
    if replay_run:
        protected.append(Path(replay_run).resolve())
    if any(cache.is_relative_to(path) or path.is_relative_to(cache) for path in protected):
        raise ValueError("CACHE_OVERLAPS_FROZEN_INPUT")
    out = fresh_output(output_dir, *protected, config_path, cache)
    replay = replay_run is not None
    files = {**FILES, **({COMMON_BASELINE: COMMON_BASELINE + ".jsonl"} if baseline else {})}
    if _backend is not None and (not synthetic or not _backend.synthetic or replay):
        raise ValueError("BACKEND_INJECTION_IS_SYNTHETIC_TEST_ONLY")
    if replay:
        old_run = verify(replay_run)
        if (old_run["format"] != VERSION or old_run["identity"] != identity or old_run["execution_mode"] != "run"
                or old_run["synthetic_test"] is not synthetic or not set(files.values()).issubset(old_run["files"])):
            raise ValueError("REPLAY_RUN_IDENTITY_MISMATCH")
        if not cache.is_dir():
            raise ValueError("REPLAY_CACHE_DIRECTORY_MISSING")
        before = _cache_contents(cache)
        backend = ReplayBackend(old_run["backend_fingerprint"], config)
    else:
        inner = (_backend or SmokeBackend(config)) if synthetic else MeasuredLocalHF(config)
        backend = GenerationEnvelope(inner)
    if baseline and backend.fingerprint() != baseline["backend_fingerprint"]:
        raise ValueError("V42_BASELINE_BACKEND_FINGERPRINT_MISMATCH")
    inference = CachedInference(backend, ArtifactStore(cache))
    budget = Budget(len(frozen))
    results = {arm: [] for arm in files}
    for i, row in enumerate(frozen):
        call = None
        if row["requirements"] and row["target_set"]["target_extraction_status"] == COMPLETE:
            call = _generate(inference, _request(row, generation_identity), budget, replay=replay)
        base = _basic(row, call)
        base.update(event_targets=row["target_set"]["event_targets"], output_slots=output_slots(row))
        results["B_v421"].append({**{k: row[k] for k in BINDING_FIELDS}, "call": call, "gate": base})
        results["C_v421"].append(_gated_row(row, call, base, source="B_v421"))
        if baseline:
            old_call = old_rows["B_v42"][i]["call"]
            results[COMMON_BASELINE].append(_gated_row(row, old_call, _basic(row, old_call), source="B_v42"))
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
    metrics = publish(out, frozen, results, old_rows, cohort, budget.snapshot(),
                      baseline_hash=identity["v42_baseline_manifest_sha256"], files=files,
                      replay=replay, synthetic=synthetic)
    write(out / "protocol.json", protocol())
    seal(out, format=VERSION, identity=identity, execution_mode="replay" if replay else "run",
         backend_fingerprint=backend.fingerprint(), synthetic_test=synthetic, cohort=cohort["cohort"],
         model_execution=metrics["model_execution"], semantic_quality="NOT_REVIEWED")
    verify(out)
    return metrics
