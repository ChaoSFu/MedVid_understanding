"""Run and exactly replay STG localization and the existing spatial Adapt."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

from relive.backends import make_backend
from relive.claim_bank.pipeline import ReplayBackend
from relive.config import load_config
from relive.spatial import normalized_to_pixel_bbox
from relive.spatial_reliability.common import (
    SpatialReliabilityError, runtime_gt_audit, sha256_path, strict_json_load, write_once,
)
from relive.spatial_reliability.inference import ModelSession
from relive.spatial_reliability.protocol import protocol_manifest
from relive.spatial_reliability.runtime import run_frame
from relive.stage2_single_pass_v41.storage import checkpoint, verify
from relive.storage.artifacts import ArtifactStore, stable_hash
from relive.storage.cache import Budget, BudgetExceeded, CachedInference

from .materialize import READY, load_prepared, seal_output


FORMAT = "relive-stg-spatial-evidence-v1"
# R0 and R1 each allow a proposal and four views. R2 allows a residual
# proposal, KEEP_RESIDUAL, KEEP_UNION and DROP_UNION. No technical retries.
MAX_CALLS_PER_QUERY = 14
RESULT_FILES = ("query_results.jsonl", "evidence.jsonl")


class _FreshCallBudget(Budget):
    def __init__(self, max_calls: int, max_new_calls: int):
        super().__init__(max(1, max_calls))
        self.max_calls = max_calls
        self.max_new_calls = max_new_calls

    def _admit(self, key, indexes, *, cached):
        if not cached and self.new_calls + len(indexes) > self.max_new_calls:
            raise BudgetExceeded("STG_SPATIAL_NEW_CALL_BUDGET_EXHAUSTED")
        super()._admit(key, indexes, cached=cached)


class _ReplayBackend(ReplayBackend):
    def infer_with_token_constraint(self, request, constraint):
        return self.infer(request)


class _ReadOnlyInference(CachedInference):
    """Read the frozen zero-retry raw attempts without locks or index writes."""

    def call(self, request, budget):
        identity = self.request_identity(request)
        key = stable_hash(identity)
        attempts = self._load_attempts(key, identity)
        if len(attempts) != 1:
            raise SpatialReliabilityError("EXACT_REPLAY_CACHE_MISS_OR_INVALID_ATTEMPT_COUNT")
        ref, record = attempts[0]
        budget._admit(key, [0], cached=True)
        return {**record, "raw_response_ref": ref, "cache_hit": True}

    def call_with_token_constraint(self, request, budget, constraint_factory):
        return self.call(request, budget)


class _Session(ModelSession):
    def __init__(self, config, backend, store, budget, *, replay):
        self.config, self.backend, self.budget = config, backend, budget
        inference_cls = _ReadOnlyInference if replay else CachedInference
        self.inference = inference_cls(backend, store)


def _implementation_hash() -> str:
    here = Path(__file__).parent
    src = here.parent
    shared = (
        "spatial.py", "interventions.py", "config.py", "verification.py",
        "storage/cache.py", "storage/artifacts.py", "backends/local_hf.py",
        "v2/token_json_constraint.py",
    )
    files = [*here.glob("*.py"), *(src / "spatial_reliability").glob("*.py"),
             *(src / name for name in shared)]
    return stable_hash({str(p.relative_to(src)): sha256_path(p) for p in files})


def _selected(queries: list[dict], per_dataset: int | None) -> list[dict]:
    if per_dataset is None:
        return queries
    if type(per_dataset) is not int or per_dataset < 1:
        raise SpatialReliabilityError("QUESTIONS_PER_DATASET_MUST_BE_POSITIVE")
    sample_keys = {}
    for row in queries:
        keys = sample_keys.setdefault(row["dataset_name"], set())
        if len(keys) < per_dataset:
            keys.add(row["sample_key"])
    return [r for r in queries if r["sample_key"] in sample_keys[r["dataset_name"]]]


def _check_config(config: dict) -> None:
    backend, spatial = config["backend"], config["spatial"]
    if (backend["kind"] not in {"local_hf", "mock"} or backend.get("max_retries", 0) != 0
            or (backend["kind"] == "local_hf" and backend["generation"].get("do_sample") is not False)):
        raise SpatialReliabilityError("GREEDY_ZERO_RETRY_SPATIAL_BACKEND_REQUIRED")
    if (spatial["intervention"]["operator"] != "opaque_gray"
            or spatial["control_count"] != 1 or spatial["control_aggregation"] != "all"
            or spatial["control_version"] != "relive-matched-corners-edges-v1"
            or config["adaptation"]["enabled"] is not True):
        raise SpatialReliabilityError("OPAQUE_GRAY_MATCHED_CONTROL_ADAPT_CONFIG_REQUIRED")


def _check_frame(row: dict, frame_root: Path) -> None:
    path = Path(row["frame_path"])
    if (not path.is_absolute() or path.resolve() != path or not path.is_relative_to(frame_root)
            or not path.is_file() or sha256_path(path) != row["frame_sha256"]):
        raise SpatialReliabilityError(f'SOURCE_FRAME_MISSING_OR_CHANGED:{row["sample_id"]}')


def _stable_result(value):
    """Strip invocation accounting from the shared trace, preserving raw references."""
    if isinstance(value, dict):
        return {k: _stable_result(v) for k, v in value.items() if k != "cache_hit"}
    if isinstance(value, list):
        return [_stable_result(v) for v in value]
    return value


def _evaluate(row: dict, session, cache: Path, frame_root: Path, operator: dict, replay: bool, synthetic: bool) -> dict:
    if row["binding_status"] != READY:
        return {"query": row, "synthetic_test": synthetic, "status": row["binding_status"], "regions": [],
                "repair_attempts": 0, "residual_attempts": 0, "trace": [], "details": None}
    result = run_frame(row=row, session=session, sample_dir=cache / "interventions" / row["sample_id"],
                       operator=operator, strict_audits=True, existing_interventions_only=replay)
    _check_frame(row, frame_root)
    return {"query": row, "synthetic_test": synthetic, **_stable_result(result)}


def _evidence_row(result: dict) -> dict:
    row = result["query"]
    status = result["status"]
    primary_stage = "R1" if any(step["stage"] == "R1_FORMAL" for step in result["trace"]) else "R0"
    grade, origins, regions = "NO_ADMITTED_EVIDENCE", [], []
    if status == "DEPENDENCY_VERIFIED":
        grade, origins, regions = "MATCHED_CONTROL_DEPENDENCY", [primary_stage], result["regions"][:1]
    elif status == "DEPENDENCY_SUPPORTED_NO_CONTROL":
        grade, origins, regions = "DEPENDENCY_SUPPORTED_NO_CONTROL", [primary_stage], result["regions"][:1]
    elif status == "EVIDENCE_SET_VERIFIED":
        grade, origins, regions = "UNION_SUPPORTED_WITHOUT_MATCHED_CONTROL", [primary_stage, "R2"], result["regions"]
    elif status in {"DEPENDENCY_UNRESOLVED", "RESIDUAL_REGION_NOT_SUFFICIENT", "SUPPORTED_EVIDENCE"} and any(
        step["stage"] == primary_stage + "_FORMAL" and step["status"] == "SUPPORTED_EVIDENCE"
        for step in result["trace"]
    ):
        grade, origins, regions = "PRIMARY_SUFFICIENT_ONLY", [primary_stage], result["regions"][:1]
    size = (row["frame_width"], row["frame_height"])
    return {**row, "synthetic_test": result["synthetic_test"], "status": status, "evidence_grade": grade,
            "regions": [{"stage": stage, "xyxy_normalized_0_1": region,
                         "xyxy_pixels_half_open": list(normalized_to_pixel_bbox(region, *size))}
                        for stage, region in zip(origins, regions)],
            "sufficiency_repair_attempted": bool(result["repair_attempts"]),
            "residual_search_attempted": bool(result["residual_attempts"])}


def run(*, prepared_dir, config_path, cache_dir, output_dir, questions_per_dataset=None,
        max_new_calls=None, resume=False, replay_from=None, progress_every=10) -> dict:
    prepared, cache_base, out = (Path(p).expanduser().resolve() for p in (prepared_dir, cache_dir, output_dir))
    replay = replay_from is not None
    if replay and (resume or max_new_calls not in {None, 0}):
        raise SpatialReliabilityError("REPLAY_REQUIRES_FRESH_OUTPUT_AND_ZERO_MODEL_BUDGET")
    if type(progress_every) is not int or progress_every < 0:
        raise SpatialReliabilityError("INVALID_PROGRESS_INTERVAL")
    queries, source = load_prepared(prepared)
    frame_root = Path(source["identity"]["frame_root"])
    if (any(target.is_relative_to(protected) for target in (out, cache_base) for protected in (frame_root, prepared))
            or cache_base.is_relative_to(out) or out.is_relative_to(cache_base)):
        raise SpatialReliabilityError("OUTPUT_AND_CACHE_MUST_BE_SEPARATE_FROM_EACH_OTHER_AND_INPUTS")
    if out.exists() and not resume:
        raise SpatialReliabilityError("NEW_OUTPUT_DIRECTORY_REQUIRED")
    selected = _selected(queries, questions_per_dataset)
    bound_count = sum(r["binding_status"] == READY for r in selected)
    upper_bound = MAX_CALLS_PER_QUERY * bound_count
    budget_limit = (0 if replay else upper_bound) if max_new_calls is None else max_new_calls
    if type(budget_limit) is not int or not 0 <= budget_limit <= upper_bound:
        raise SpatialReliabilityError(f"INVALID_MAX_NEW_CALLS:expected 0..{upper_bound}")
    config = load_config(config_path)
    _check_config(config)
    synthetic = config["backend"]["kind"] == "mock"
    if source["synthetic_test"] and not synthetic:
        raise SpatialReliabilityError("SYNTHETIC_BANK_FOR_REAL_MODEL_FORBIDDEN")
    protocol = {
        "format": FORMAT, "implementation_sha256": _implementation_hash(),
        "prepared_manifest_sha256": sha256_path(prepared / "manifest.json"),
        "config_sha256": stable_hash(config), "spatial_protocol": protocol_manifest(),
        "max_calls_per_ready_query": MAX_CALLS_PER_QUERY,
        "pixel_audit_required": True, "matched_control_target_overlap_allowed": False,
        "replay_cache_writes": 0, "temporal_association": False,
    }
    cache = cache_base / FORMAT / stable_hash(protocol)
    identity = {
        "protocol_sha256": stable_hash(protocol), "cache_directory": str(cache),
        "selected_query_ids": [r["sample_id"] for r in selected], "synthetic_test": synthetic,
    }
    prior, prior_dir = None, None
    if replay:
        prior_dir = Path(replay_from).expanduser().resolve()
        if any(path.is_relative_to(prior_dir) for path in (out, cache)):
            raise SpatialReliabilityError("REPLAY_MUST_BE_SEPARATE_FROM_FRESH_RUN")
        prior = verify(prior_dir)
        if (prior["format"] != FORMAT or prior["execution_mode"] != "run"
                or prior["identity"] != identity or not set(RESULT_FILES) <= prior["files"].keys()):
            raise SpatialReliabilityError("EXACT_REPLAY_IDENTITY_MISMATCH")
        if bound_count and not cache.is_dir():
            raise SpatialReliabilityError("EXACT_REPLAY_CACHE_DIRECTORY_MISSING")
    binding_path = out / "run_binding.json"
    out.mkdir(parents=True, exist_ok=resume)
    with ArtifactStore(out).run_lock():
        if (out / "manifest.json").exists():
            sealed = verify(out)
            if sealed["format"] != FORMAT or sealed["execution_mode"] != "run" or sealed["identity"] != identity:
                raise SpatialReliabilityError("RESUME_IDENTITY_MISMATCH")
            return strict_json_load(out / "runtime_summary.json")
        if resume and not binding_path.is_file() and any(p.name != ".run.lock" for p in out.iterdir()):
            raise SpatialReliabilityError("UNBOUND_RESUME_DIRECTORY")
        if resume and binding_path.is_file() and strict_json_load(binding_path)["identity"] != identity:
            raise SpatialReliabilityError("RESUME_IDENTITY_MISMATCH")
        for row in selected:
            if row["binding_status"] == READY:
                _check_frame(row, frame_root)
        budget = _FreshCallBudget(upper_bound, budget_limit)
        backend, session = None, None
        if bound_count:
            backend = (_ReplayBackend(prior["backend_fingerprint"], config["backend"]) if prior
                       else make_backend(config["backend"]))
            if backend.synthetic is not synthetic:
                raise SpatialReliabilityError("BACKEND_SYNTHETIC_MODE_MISMATCH")
            session = _Session(config, backend, ArtifactStore(cache), budget, replay=replay)
        binding = {"identity": identity, "backend_fingerprint": backend.fingerprint() if backend else None}
        write_once(binding_path, binding)
        results, resumed = [], 0
        for number, row in enumerate(selected, 1):
            path = out / "checkpoints" / f'{row["sample_id"]}.json'
            if resume and path.exists():
                result = checkpoint(path, identity["protocol_sha256"])
                if result["query"] != row:
                    raise SpatialReliabilityError("CHECKPOINT_QUERY_BINDING_MISMATCH")
                resumed += 1
            else:
                result = _evaluate(row, session, cache, frame_root, config["spatial"]["intervention"], replay, synthetic)
                if not replay:
                    write_once(path, {"identity": identity["protocol_sha256"], "result": result,
                                      "sha256": stable_hash(result)})
            results.append(result)
            if progress_every and (number % progress_every == 0 or number == len(selected)):
                print(json.dumps({"queries_done": number, "selected": len(selected),
                                  "new_model_calls": budget.new_calls, "cache_hits": budget.cache_hits,
                                  "last_status": result["status"]}), flush=True)

        evidence = [_evidence_row(result) for result in results]
        mode = "replay" if replay else "run"
        for name, content in zip(RESULT_FILES, (results, evidence)):
            write_once(out / name, content, jsonl=True)
            if replay and sha256_path(out / name) != prior["files"][name]:
                raise SpatialReliabilityError(f"EXACT_REPLAY_RESULT_MISMATCH:{name}")
        if replay and budget.new_calls != 0:
            raise SpatialReliabilityError("REPLAY_MODEL_EXECUTION_FORBIDDEN")
        counts = Counter(r["status"] for r in results)
        recovered = {"SUPPORTED_EVIDENCE", "DEPENDENCY_VERIFIED", "DEPENDENCY_SUPPORTED_NO_CONTROL"}
        summary = {
            "format": FORMAT, "status": "SYNTHETIC_TEST_ONLY" if synthetic else "COMPLETE",
            "execution_mode": mode, "synthetic_test": synthetic,
            "question_count": len({r["sample_key"] for r in selected}),
            "question_counts_by_dataset": dict(Counter({r["sample_key"]: r["dataset_name"] for r in selected}.values())),
            "query_count": len(selected), "ready_query_count": bound_count,
            "complete_query_selection": len(selected) == len(queries),
            "binding_status_counts": dict(Counter(r["binding_status"] for r in selected)),
            "spatial_status_counts": dict(counts),
            "evidence_grade_counts": dict(Counter(r["evidence_grade"] for r in evidence)),
            "queries_with_evidence": sum(bool(r["regions"]) for r in evidence),
            "sufficiency_repair_attempted": sum(r["repair_attempts"] for r in results),
            "sufficiency_repair_recovered": sum(any(step["stage"] == "R1_FORMAL" and step["status"] in recovered
                                                   for step in r["trace"]) for r in results),
            "residual_search_attempted": sum(r["residual_attempts"] for r in results),
            "residual_union_supported": counts["EVIDENCE_SET_VERIFIED"],
            "usage_this_invocation": budget.snapshot(),
            "new_model_calls": budget.new_calls, "cache_hits": budget.cache_hits,
            "max_new_calls_this_invocation": budget_limit, "resumed_checkpoints": resumed,
            "gt_used": False, "certificate_writes": 0, "new_verified_count": 0,
        }
        write_once(out / "gt_isolation_audit.json", runtime_gt_audit(selected))
        write_once(out / "protocol.json", protocol)
        summary_path = out / "runtime_summary.json"
        if resume and summary_path.exists():
            # A process stopped after exporting its final receipt may finish
            # sealing it without rewriting the recorded invocation counters.
            accounting = {"usage_this_invocation", "new_model_calls", "cache_hits",
                          "max_new_calls_this_invocation", "resumed_checkpoints"}
            recorded = strict_json_load(summary_path)
            if any(recorded[key] != summary[key] for key in summary.keys() - accounting):
                raise SpatialReliabilityError("INCOMPLETE_SEAL_SUMMARY_MISMATCH")
            summary = recorded
        write_once(summary_path, summary)
        audit = {"status": "NOT_RUN", "execution_mode": mode}
        if replay:
            audit.update(status="PASS", exact_result_comparison="PASS", compared_files=list(RESULT_FILES),
                         new_model_calls=budget.new_calls, cache_hits=budget.cache_hits,
                         cache_writes=0, model_loaded=False)
        write_once(out / "cache_replay_audit.json", audit)
        seal_output(out, (*RESULT_FILES, "run_binding.json", "gt_isolation_audit.json", "protocol.json",
                          "runtime_summary.json", "cache_replay_audit.json"),
                    format=FORMAT, execution_mode=mode, identity=identity,
                    backend_fingerprint=binding["backend_fingerprint"])
        return summary
