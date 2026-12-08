"""Run a paired text-only TAL experiment and replay immutable cache records."""

from collections import Counter
from pathlib import Path

from relive.claim_bank.pipeline import ReplayBackend
from relive.claim_revalidation.offline import digest, read_json, write
from relive.config import load_config
from relive.hypothesis_graph.runner import GenerationEnvelope
from relive.stage2_single_pass_v41.storage import seal, verify
from relive.stage2_target_aware_v42.runner import MeasuredLocalHF, _cache_contents, _generate
from relive.stage2_target_aware_v42.sources import check_stage1_sources, fresh_output
from relive.storage.artifacts import ArtifactStore, canonical_json, stable_hash
from relive.storage.cache import Budget, CachedInference

from . import VERSION
from .contract import ARMS, explain, model_input, protocol, request
from .inputs import load_prepared

RUN = VERSION + "-run-v1"
EVALUATION = VERSION + "-evaluation-v1"
RAW = "tal_v43_raw_outputs.jsonl"
TARGETS = "tal_v43_target_results.jsonl"


def _binding(row, arm, call):
    return {**{k: row[k] for k in ("sample_key", "source_record_index", "question_sha256", "requirements_sha256",
                                    "target_id", "target_action", "diagnostic_sample")},
            "arm": arm, "response_sha256": call["raw_response_sha256"], "prompt_sha256": call["prompt_sha256"],
            "output_mode": ARMS[arm]["output"], "effective_input_sha256": stable_hash(model_input(row, arm))}


def _parse_row(row, arm, call):
    spec = ARMS[arm]
    native = call["generation_metadata"]
    parsed = explain(call["raw_response"], spec["output"], execution_status=call["execution_status"],
                     failure_reason=call["failure_reason"],
                     truncated=native.get("reached_max_new_tokens") is True or native.get("finish_reason") == "MAX_NEW_TOKENS")
    provenance = {"used_question": spec["question"],
                  "stage1_requirements_source": row["requirements_source"] if spec["requirements"] else "NOT_SUPPLIED",
                  "stage1_requirement_count": len(row["requirements"]) if spec["requirements"] else 0,
                  "upstream_requirement_card_ids": row["upstream_requirement_card_ids"] if spec["requirements"] else {},
                  "direct_rag_status": row["retrieval"]["status"] if spec["direct_rag"] else "NOT_SUPPLIED",
                  "provided_direct_card_ids": [c["chunk_id"] for c in row["retrieval"]["provided_cards"]] if spec["direct_rag"] else [],
                  "knowledge_use": "PENDING_INDEPENDENT_REVIEW"}
    claims = []
    if parsed["status"] == "STRUCTURALLY_VALID":
        for index, candidate in enumerate(parsed["candidates"], 1):
            if not candidate["structural_errors"]:
                claims.append({"claim_id": f'{row["target_id"]}_C{index:02}', "target_id": row["target_id"],
                               "predicate": candidate["predicate"], "status": "UNVERIFIED"})
    if any(c["target_id"] != row["target_id"] or c["status"] != "UNVERIFIED" for c in claims
           ) or len({c["claim_id"] for c in claims}) != len(claims):
        raise ValueError("TAL_V43_INTERNAL_TARGET_OR_CLAIM_BINDING_INVALID")
    return {**_binding(row, arm, call), **parsed, "claims": claims, "generation_provenance": provenance,
            "semantic_state": "PENDING_INDEPENDENT_REVIEW", "downstream_publication_allowed": False}


def _dev_smoke_authorization(path, prepared, generation):
    if path is None:
        raise ValueError("TAL30_REQUIRES_REAL_SMOKE2_REVIEW")
    path = Path(path)
    manifest = verify(path)
    report = read_json(path / "tal_v43_metrics.json")
    if (manifest["format"] != EVALUATION or report["cohort"] != "smoke2" or report["smoke_decision"] != "PASS"
            or report["synthetic_test"] is not False or report["backend_config_sha256"] != generation["backend_config_sha256"]
            or report["implementation_sha256"] != generation["implementation_sha256"]
            or report["direct_library_sha256"] != prepared["binding"]["direct_knowledge_index"]["library_sha256"]
            or report["direct_index_manifest_sha256"] != prepared["binding"]["direct_knowledge_index"]["file_sha256"]
            or report["stage1_sources"] != prepared["binding"]["stage1_sources"]
            or report["protocol_sha256"] != protocol()["protocol_sha256"]):
        raise ValueError("TAL30_REQUIRES_MATCHED_REAL_SMOKE2_REVIEW")
    return {"manifest_sha256": manifest["manifest_sha256"], "backend_fingerprint": report["backend_fingerprint"]}


def execute(*, experiment_dir, config_path, cache_dir, output_dir, replay_of=None, smoke_evaluation=None, progress=False,
            _backend=None):
    prepared, cohort, frozen = load_prepared(experiment_dir)
    cfg = load_config(config_path)["backend"]
    prior = verify(replay_of) if replay_of else None
    synthetic = cfg["kind"] == "mock"
    if synthetic and not (_backend and _backend.synthetic or prior and prior["synthetic_test"]):
        raise ValueError("TAL_V43_MOCK_ALLOWED_IN_TESTS_ONLY")
    if _backend is not None and (not synthetic or replay_of):
        raise ValueError("TAL_V43_BACKEND_INJECTION_FORBIDDEN")
    if cfg.get("max_retries", 0) != 0 or not synthetic and (
            cfg["kind"] != "local_hf" or cfg["generation"].get("do_sample") is not False):
        raise ValueError("TAL_V43_REQUIRES_FROZEN_GREEDY_BACKBONE_WITHOUT_RETRIES")
    if not synthetic and (cfg["model"] != "Qwen3.5-9B" or cfg.get("checkpoint_metadata_sha256") !=
                          "e8028cd2e14f4d3fe26e6c90020d07f6f3e5aacc8bcf9ebfadfb12ae89241cec"):
        raise ValueError("TAL_V43_REQUIRES_ORIGINAL_QWEN35_9B_CHECKPOINT")
    if not synthetic and not prepared["binding"]["direct_knowledge_index"]:
        raise ValueError("TAL_V43_DIRECT_RAG_INDEX_REQUIRED_FOR_PAIRED_ARMS")
    code = Path(__file__).resolve().parent
    deps = [code.parent / path for path in ("storage/cache.py", "backends/local_hf.py",
                                          "hypothesis_graph/runner.py", "stage2_target_aware_v42/runner.py")]
    generation = {"protocol_sha256": protocol()["protocol_sha256"], "backend_config_sha256": stable_hash(cfg),
                  "implementation_sha256": stable_hash({str(p.relative_to(code.parent)): digest(p)
                                                        for p in [*sorted(code.glob("*.py")), *deps]})}
    kind = prepared["binding"]["cohort"]
    authorization = None
    if not synthetic and kind == "tal30":
        authorization = _dev_smoke_authorization(smoke_evaluation, prepared, generation)
    identity = {**generation, "experiment_manifest_sha256": prepared["manifest_sha256"],
                "smoke_review_manifest_sha256": authorization["manifest_sha256"] if authorization else None}
    if prior and (prior["format"] != RUN or prior["execution_mode"] != "run"
                  or prior["identity"] != identity or prior["synthetic_test"] is not synthetic
                  or not {RAW, TARGETS} <= set(prior["files"])):
        raise ValueError("TAL_V43_REPLAY_BINDING_MISMATCH")

    cache = Path(cache_dir).resolve() / VERSION / ("synthetic" if synthetic else "real")
    protected = [experiment_dir, prepared["cohort_dir"], config_path,
                 *[Path(v["path"]).parent for v in cohort["source_files"].values()]]
    protected += [p for p in (replay_of, smoke_evaluation) if p]
    if prepared["binding"]["direct_knowledge_index"]:
        protected.append(prepared["binding"]["direct_knowledge_index"]["path"])
    if any(cache.is_relative_to(Path(p).resolve()) or Path(p).resolve().is_relative_to(cache) for p in protected):
        raise ValueError("TAL_V43_CACHE_OVERLAPS_INPUT")
    out = fresh_output(output_dir, cache, *protected)
    before = _cache_contents(cache) if prior else None
    if prior and not cache.is_dir():
        raise ValueError("TAL_V43_REPLAY_CACHE_MISSING")
    backend = (ReplayBackend(prior["backend_fingerprint"], cfg) if prior
               else GenerationEnvelope(_backend or MeasuredLocalHF(cfg)))
    fingerprint = backend.fingerprint()
    if authorization and authorization["backend_fingerprint"] != fingerprint:
        raise ValueError("TAL30_BACKBONE_DIFFERS_FROM_SMOKE2")
    inference = CachedInference(backend, ArtifactStore(cache))
    totals, raw, results = {}, [], []
    for arm in ARMS:
        budget = Budget(len(frozen))
        for row in frozen:
            call = _generate(inference, request(row, arm, generation), budget, replay=bool(prior))
            raw.append({**_binding(row, arm, call), "call": call})
            results.append(_parse_row(row, arm, call))
        if budget.calls != len(frozen) or budget.calls != budget.cache_hits + budget.new_calls:
            raise ValueError("TAL_V43_SINGLE_ATTEMPT_ACCOUNTING_MISMATCH")
        totals[arm] = budget.snapshot()
        if progress:
            print(canonical_json({"cohort": kind, "arm": arm, "processed": len(frozen), "new_calls": budget.new_calls}), flush=True)
    check_stage1_sources(cohort["source_files"])
    if verify(experiment_dir) != prepared or verify(prepared["cohort_dir"]) != cohort:
        raise ValueError("TAL_V43_INPUT_CHANGED_DURING_RUN")
    new = sum(s["new_calls"] for s in totals.values())
    streams = {RAW: raw, TARGETS: results}
    if prior:
        for name, stream in streams.items():
            observed = "".join(canonical_json(row) + "\n" for row in stream).encode("utf-8")
            if observed != (Path(replay_of) / name).read_bytes():
                raise ValueError("TAL_V43_EXACT_REPLAY_MISMATCH:" + name)
        if new or before != _cache_contents(cache) or verify(replay_of) != prior:
            raise ValueError("TAL_V43_REPLAY_MUTATED_INPUT_OR_CACHE")
    summary = {"format": RUN, "status": "COMPLETE", "execution_mode": "replay" if prior else "run",
               "cohort": kind, "target_count": len(frozen), "arm_target_rows": len(results), "by_arm_usage": totals,
               "outcomes": dict(Counter(r["status"] for r in results)), "synthetic_test": synthetic,
               "model_calls_made": 0 if synthetic else new, "synthetic_backend_calls": new if synthetic else 0,
               "cache_writes": 0 if prior else None, "exact_replay": "PASS" if prior else None,
               "retry_calls": 0, "repair_calls": 0, "gt_used": False, "image_reads": 0,
               "certificate_writes": 0, "new_verified_count": 0}
    out.mkdir(parents=True)
    for name, stream in streams.items():
        write(out / name, stream, jsonl=True)
    write(out / "run_summary.json", summary)
    write(out / "protocol.json", protocol())
    seal(out, format=RUN, identity=identity, synthetic_test=synthetic, execution_mode=summary["execution_mode"],
         source_run_manifest_sha256=prior["manifest_sha256"] if prior else None, backend_fingerprint=fingerprint,
         runtime_accounting_sha256=stable_hash(summary))
    verify(out)
    return summary
