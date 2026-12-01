"""Four-arm STG experiment over the existing V4.1 decoder and validator."""

from collections import Counter
from pathlib import Path

from RAG.knowledge_builder.common import strict_loads
from RAG.stage1_rag.common import (
    canonical, file_hash, jsonl, new_output, read_json, run_lock, seal, separate_output, stable_hash, verify, write_json,
)
from RAG.stage1_rag.runner import _cache_snapshot
from relive.backends import make_backend
from relive.claim_bank.pipeline import ReplayBackend
from relive.stg_claim_bank_v41.constraint import STGClaimJsonGrammar
from relive.stg_claim_bank_v41.contract import PUBLIC_INPUT_MARKER, VISIBLE, prompt_for, protocol
from relive.stg_claim_bank_v41.fixtures import MockAdapter
from relive.stg_claim_bank_v41.gate import generation_status, validate
from relive.stg_claim_bank_v41.runner import _completion_errors, _no_request_status, implementation_hash
from relive.storage.artifacts import ArtifactStore
from relive.storage.cache import Budget, CachedInference
from relive.v2.token_json_constraint import TokenLevelGroundingConstraint

from . import ARMS
from .inputs import IDENTITY, NO_ACTIVITIES, load_preflight


VERSION = "relive-stage2-stg-rag-v1"
RUN = VERSION + "-run"
GUIDANCE = (
    "Knowledge cards are optional general background. If relevant, use them only to decide which allowed "
    "hypothesis template and supplied requirement links help the original question. Preserve the question target "
    "and its scope. A card cannot establish visibility, identity, events, or what happened in this video. "
    "Ignore unrelated cards and proceed with the question and requirements when the list is empty. "
    "Use the unchanged output contract without adding citations or fields.\n"
)


def experiment_protocol():
    return {"version": VERSION, "stg_protocol_sha256": protocol()["protocol_sha256"],
            "stg_implementation_sha256": implementation_hash(),
            "extension_sha256": stable_hash({p.name: file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))}),
            "guidance": GUIDANCE, "arms": list(ARMS), "max_calls_per_question_per_arm": 1,
            "stage2_retrieval_fields": ["question", "qa_type"], "upstream_unplanned": "skip",
            "truth_status": "UNVERIFIED", "evidence_status": "NOT_SEARCHED"}


def arm_input(row, arm):
    upstream = row["stage1"][arm[0]]
    cards = row["retrieval"]["provided_cards"] if arm[1] == "1" else []
    public = {**{k: row[k] for k in IDENTITY}, "requirements": upstream["requirements"],
              "requirements_sha256": upstream["requirements_sha256"], "query_scope": row["query_scope"],
              "upstream_status": upstream["status"], "conditioning": "FROZEN_REQUIREMENTS" if upstream["status"] == "PLANNED"
              else "QUESTION_ONLY_UPSTREAM_UNPLANNED"}
    if stable_hash(public["requirements"]) != public["requirements_sha256"]:
        raise ValueError("FROZEN_REQUIREMENTS_CHANGED")
    if arm[1] == "1" and stable_hash(cards) != row["retrieval"]["context_sha256"]:
        raise ValueError("FROZEN_KNOWLEDGE_CONTEXT_CHANGED")
    return public, cards


def request_for(public, cards, experiment):
    prefix, marker, payload = prompt_for(public).partition(PUBLIC_INPUT_MARKER)
    if not marker:
        raise ValueError("STG_PROMPT_INPUT_MARKER_MISSING")
    model_input = strict_loads(payload)
    model_input["knowledge_cards"] = cards
    prompt = prefix + GUIDANCE + marker + canonical(model_input)
    grammar = STGClaimJsonGrammar.for_row(public)
    return {"stage": "stage2_stg_query_templates", "prompt_version": VERSION, "prompt": prompt,
            "image_paths": [], "frame_ids": [], "context": {"qa_type": public["qa_type"]},
            "token_constraint_identity": grammar.identity(),
            "rag_experiment_binding": {"sample_key": public["sample_key"], "experiment_sha256": experiment}}, grammar


def _prior_attempt(inference, request):
    # The original V4.1 public cache call creates lock/index files even on a hit.
    # Read its validated immutable attempt chain directly for zero-write replay.
    identity = inference.request_identity(request)
    key = stable_hash(identity)
    attempts = inference._load_attempts(key, identity)
    if len(attempts) != 1:
        raise ValueError("EXACT_REPLAY_REQUIRES_ONE_CACHED_ATTEMPT")
    return key, *attempts[0]


def _row_result(public, cards, retrieval_status, experiment, inference, budget, readonly):
    result = {**public, "stage2_retrieval_status": retrieval_status,
              "stage2_knowledge_ids": [card["chunk_id"] for card in cards], "stage2_context_sha256": stable_hash(cards),
              "gate": None, "call": None, "raw_response": None, "constraint_errors": []}
    skip = _no_request_status(public, "skip")
    if skip:
        return {**result, "generation_status": skip}
    request, grammar = request_for(public, cards, experiment)
    if readonly:
        key, ref, record = _prior_attempt(inference, request)
    else:
        call = inference.call_with_token_constraint(request, budget, lambda: TokenLevelGroundingConstraint(grammar))
        key, ref = call["cache_key"], call["raw_response_ref"]
        record = inference.store.get_json(ref)
    result.update(raw_response=record["raw_text"], generation_metadata=record.get("generation_metadata") or {},
                  constraint_metadata=record.get("constraint_metadata") or {},
                  call={"execution_status": record["execution_status"], "failure_reason": record["failure_reason"],
                        "cache_key": key, "raw_response_ref": ref},
                  prompt_sha256=stable_hash(request["prompt"]))
    errors = _completion_errors(result, grammar)
    gate = validate(result["raw_response"], public, constraint_errors=errors)
    return {**result, "gate": gate, "constraint_errors": errors, "generation_status": generation_status(gate)}


def _cache_check(cache, experiment, readonly=False):
    owner_path = cache / "stage2_rag_owner.json"
    if owner_path.is_file():
        owner = read_json(owner_path)
        if owner["experiment_sha256"] != experiment or owner["format"] != VERSION:
            raise ValueError("STAGE2_CACHE_BELONGS_TO_DIFFERENT_EXPERIMENT")
        return owner
    if (cache.exists() and any(cache.iterdir())) or readonly:
        raise ValueError("NEW_STAGE2_RAG_CACHE_REQUIRED")
    return None


def _run_summary(results, arm, manifest):
    return {"arm": arm, "status": "SYNTHETIC_TEST_ONLY" if manifest["synthetic_test"] else "COMPLETE",
            "sample_count": len(results), "synthetic_test": manifest["synthetic_test"],
            "generation_status_counts": dict(sorted(Counter(r["generation_status"] for r in results).items())),
            "stage2_retrieval_status_counts": dict(sorted(Counter(r["stage2_retrieval_status"] for r in results).items())),
            "executed_stage2_rows": sum(r["call"] is not None for r in results),
            "stage1_comparison": manifest["stage1_comparison"], "semantic_quality": "NOT_REVIEWED", **NO_ACTIVITIES}


def run(preflight_dir, arm, cache_dir, output_dir, limit=None, resume=False, replay_from=None):
    if arm not in ARMS or (limit is not None and (type(limit) is not int or limit < 1)):
        raise ValueError("INVALID_ARM_OR_LIMIT")
    if replay_from is not None and resume:
        raise ValueError("REPLAY_RESUME_CONFLICT")
    immutable = [preflight_dir] + ([replay_from] if replay_from is not None else [])
    separate_output(output_dir, cache_dir, *immutable)
    separate_output(cache_dir, *immutable)
    manifest, rows, config = load_preflight(preflight_dir)
    rows = rows[:limit]
    experiment = file_hash(Path(preflight_dir) / "manifest.json")
    picks = [arm_input(row, arm) for row in rows]
    job = {"arm": arm, "experiment_sha256": experiment, "selected_keys": [r["sample_key"] for r in rows]}
    replay = replay_from is not None
    root, cache = Path(output_dir), Path(cache_dir).resolve()
    owner = _cache_check(cache, experiment, readonly=replay and any(_no_request_status(p, "skip") is None for p, _ in picks))
    if root.exists():
        if not resume or read_json(root / "job.json") != job:
            raise ValueError("NEW_OUTPUT_OR_MATCHING_RESUME_REQUIRED")
    else:
        new_output(root)
    previous = verify(replay_from, RUN) if replay else None
    if replay and (previous["job"] != job or previous["execution_mode"] != "run"):
        raise ValueError("REPLAY_JOB_BINDING_MISMATCH")
    replay_cache_before = _cache_snapshot(cache) if replay else None
    with run_lock(root):
        write_json(root / "job.json", job)
        if (root / "manifest.json").is_file():
            if verify(root, RUN)["job"] != job:
                raise ValueError("RESUME_JOB_BINDING_MISMATCH")
            return read_json(root / "generation_summary.json")
        inference, fingerprint = None, None
        if any(_no_request_status(p, "skip") is None for p, _ in picks):
            if replay:
                backend = ReplayBackend(previous["backend_fingerprint"], config["backend"])
            else:
                backend = MockAdapter(config["backend"]) if manifest["synthetic_test"] else make_backend(config["backend"])
            fingerprint = backend.fingerprint()
            if backend.synthetic != manifest["synthetic_test"]:
                raise ValueError("SYNTHETIC_BACKEND_MISMATCH")
            expected = {"format": VERSION, "experiment_sha256": experiment, "backend_fingerprint_sha256": stable_hash(fingerprint)}
            if owner is not None and owner != expected:
                raise ValueError("STAGE2_BACKEND_DOES_NOT_MATCH_EXPERIMENT_CACHE")
            if not replay:
                write_json(cache / "stage2_rag_owner.json", expected)
            inference = CachedInference(backend, ArtifactStore(cache))
        binding = {"job": job, "backend_fingerprint_sha256": stable_hash(fingerprint)}
        write_json(root / "binding.json", binding)
        budget = Budget(len(rows))
        results = []
        resumed = 0
        for row, (public, cards) in zip(rows, picks):
            checkpoint = root / "checkpoints" / f"{public['source_record_index']:06d}.json"
            retrieval_status = row["retrieval"]["status"] if arm[1] == "1" else "DISABLED"
            present = checkpoint.is_file()
            result = _row_result(public, cards, retrieval_status, experiment, inference, budget, readonly=replay or present)
            if present:
                if read_json(checkpoint) != {"binding": binding, "result": result}:
                    raise ValueError("STAGE2_RESUME_CHECKPOINT_MISMATCH")
                resumed += 1
            elif not replay:
                write_json(checkpoint, {"binding": binding, "result": result})
            results.append(result)
            print(canonical({"arm": arm, "progress": len(results), "total": len(rows),
                             "status": result["generation_status"], "new_calls": budget.new_calls}), flush=True)

        if replay and (results != jsonl(Path(replay_from) / "claim_bank.jsonl") or replay_cache_before != _cache_snapshot(cache)):
            raise ValueError("STAGE2_EXACT_REPLAY_MISMATCH_OR_CACHE_MUTATION")
        claims = [{"sample_key": r["sample_key"], **c} for r in results for c in (r["gate"] or {}).get("claims", [])]
        write_json(root / "claim_bank.jsonl", results, jsonl=True)
        write_json(root / "claims.jsonl", claims, jsonl=True)
        summary_path = root / "generation_summary.json"
        summary = _run_summary(results, arm, manifest)
        if summary_path.is_file():
            saved = read_json(summary_path)
            if any(saved[k] != v for k, v in summary.items()):
                raise ValueError("STAGE2_RESUMED_SUMMARY_MISMATCH")
            summary = saved
        else:
            summary.update(new_model_calls=0 if manifest["synthetic_test"] else budget.new_calls,
                           synthetic_backend_calls=budget.new_calls if manifest["synthetic_test"] else 0,
                           cache_hits=summary["executed_stage2_rows"] if replay else budget.cache_hits,
                           resumed_checkpoints=resumed, usage_scope="THIS_INVOCATION")
        write_json(summary_path, summary)
        if replay:
            write_json(root / "cache_replay_audit.json", {"status": "PASS", "arm": arm, "exact_result_comparison": True,
                "cache_bytes_unchanged": True, "cache_hits": summary["executed_stage2_rows"], "new_model_calls": 0})
        seal(root, RUN, job=job, execution_mode="replay" if replay else "run",
             backend_fingerprint=fingerprint, synthetic_test=manifest["synthetic_test"])
    return summary


def _usable(row):
    return row["generation_status"] == "GENERATED" and any(
        c["predicate"] == VISIBLE and c["query_binding"]["eligible_query_times_seconds"] == row["query_scope"]["query_times_seconds"]
        for c in row["gate"]["claims"]
    )


def compare(preflight_dir, run_root, output_dir):
    separate_output(output_dir, preflight_dir, run_root)
    pref, rows, _ = load_preflight(preflight_dir)
    experiment = file_hash(Path(preflight_dir) / "manifest.json")
    streams, backend_hashes, keys = {}, set(), None
    for arm in ARMS:
        folder = Path(run_root) / arm
        manifest = verify(folder, RUN)
        job = manifest["job"]
        if (job["arm"] != arm or job["experiment_sha256"] != experiment or manifest["synthetic_test"] != pref["synthetic_test"]
                or manifest["execution_mode"] != "run" or (keys is not None and job["selected_keys"] != keys)):
            raise ValueError("FACTORIAL_RUN_BINDING_MISMATCH")
        keys = job["selected_keys"]
        if manifest["backend_fingerprint"] is not None:
            backend_hashes.add(stable_hash(manifest["backend_fingerprint"]))
        streams[arm] = jsonl(folder / "claim_bank.jsonl")
    selected = rows[:len(keys)]
    if len(backend_hashes) > 1 or not keys or [row["sample_key"] for row in selected] != keys:
        raise ValueError("FACTORIAL_BACKEND_OR_COHORT_MISMATCH")

    records = []
    for frozen, *result_rows in zip(selected, *(streams[a] for a in ARMS), strict=True):
        results = {}
        for arm, result in zip(ARMS, result_rows, strict=True):
            public, cards = arm_input(frozen, arm)
            if (any(result[k] != v for k, v in public.items()) or result["stage2_context_sha256"] != stable_hash(cards)
                    or result["stage2_knowledge_ids"] != [c["chunk_id"] for c in cards]):
                raise ValueError("FACTORIAL_ROW_INPUT_MISMATCH")
            results[arm] = {"status": result["generation_status"], "structural_target_template": _usable(result)}
        records.append({"sample_key": frozen["sample_key"], "source_record_index": frozen["source_record_index"], "arms": results})

    counts = {a: sum(r["arms"][a]["structural_target_template"] for r in records) for a in ARMS}
    rates = {a: counts[a] / len(records) for a in ARMS}
    contrasts = (("10", "00"), ("01", "00"), ("11", "10"), ("11", "01"), ("11", "00"))
    summary = {"status": "COMPLETE", "sample_count": len(records), "synthetic_test": pref["synthetic_test"],
        "stage1_comparison": pref["stage1_comparison"], "semantic_quality": "NOT_REVIEWED",
        "status_by_arm": {a: dict(sorted(Counter(row["arms"][a]["status"] for row in records).items())) for a in ARMS},
        "structural_target_template_count": counts, "structural_target_template_rate": rates,
        "rate_differences": {f"{a}-{b}": rates[a] - rates[b] for a, b in contrasts},
        "interaction_on_structural_rate": (rates["11"] - rates["10"]) - (rates["01"] - rates["00"]),
        "model_calls_made": 0, **NO_ACTIVITIES}
    root = new_output(output_dir)
    write_json(root / "paired_outcomes.jsonl", records, jsonl=True)
    write_json(root / "comparison.json", summary)
    return summary
