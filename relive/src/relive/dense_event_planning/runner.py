"""Execute one SG1/MC1/MC2 text request per legal event and verify cache replay."""

from collections import Counter
from pathlib import Path
import time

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
from relive.tal_v43 import contract as base
from relive.tal_v43_mc import contract as mc
from relive.tal_v44 import contract as v44

from .inputs import ARMS, VERSION

RAW = "dense_stage2_raw_outputs.jsonl"
EVENTS = "dense_event_claim_sets.jsonl"
QUESTIONS = "dense_question_claim_sets.jsonl"
METRICS = "dense_stage2_metrics.json"
ARMS_SOURCE = {"DC1": "MC1", "DC2": "MC2", "DC3": "SG1"}
DENSE_SCOPE = (
    "Dense Captioning scope: plan only the named current target event in the public input. "
    "Other listed events and requested descriptions provide semantic context. They may coexist and their list order "
    "does not determine occurrence order. Generate identification hypotheses for the current event only. Treat any "
    "requested time bounds and description as future tasks. No video was inspected. Respond with the existing minimal JSON."
)
OBSERVED_ERRORS = {"ASSERTED_VIDEO_OBSERVATION_OR_VERDICT", "ACTUAL_EVENT_OCCURRENCE_COUNT",
                   "GROUNDED_TIME_OR_COORDINATES", "VISUAL_ASSERTION"}


def method():
    sources = {p.name: digest(p) for p in Path(__file__).parent.glob("*.py") if p.name != "review.py"}
    return {"protocol": v44.protocol()["protocol_sha256"], "dense_scope_sha256": stable_hash(DENSE_SCOPE),
            "implementation_sha256": stable_hash(sources), "arms": ARMS_SOURCE, "frame_reads": 0,
            "direct_rag": False, "retry": 0, "critic": 0, "repair": 0, "truth_status": "UNVERIFIED"}


def event_input(question, target):
    requirements = [r["requirement"] for r in question["mapping"]
                    if r["status"] == "ASSIGNED" and r["target_ids"] == [target["event_id"]]]
    return {**{k: question[k] for k in ("sample_key", "source_record_index", "question", "question_sha256", "qa_type")},
            "target_id": target["event_id"], "target_action": target["label"], "requirements": requirements,
            "requirements_sha256": stable_hash(requirements), "diagnostic_sample": True,
            "requirements_source": "PLAIN_EVENT_EXPLICIT_MENTION" if requirements else "REQUIREMENTS_UNAVAILABLE",
            "upstream_requirement_card_ids": {}}


def request(event, arm, identity):
    source = ARMS_SOURCE[arm]
    inherited = v44.request(event, "SG1", identity) if source == "SG1" else mc.request(event, source, identity)
    prompt, boundary, data = inherited["prompt"].partition(base.BOUNDARY)
    if not boundary:
        raise ValueError("DENSE_PROMPT_BOUNDARY_MISSING")
    return {**inherited, "stage": "dense_stage2_event_conditioned", "prompt_version": VERSION,
            "prompt": prompt.rstrip() + "\n\n" + DENSE_SCOPE + "\n\n" + boundary + data,
            "context": {"task": "dense_captioning"}}


def parsed(event, arm, call):
    result = mc.parse_result(event, "MC1" if arm == "DC1" else "MC2", call)
    flags = [err for item in result["candidates"] for err in item["structural_errors"]]
    # Retain all candidates and their errors. The inherited parser assigns IDs
    # in program code and keeps invalid raw responses separately.
    return {**result, "arm": arm, "qa_type": event["qa_type"], "planning_strategy": ARMS_SOURCE[arm],
            "observed_video_assertion_detected": any(err in OBSERVED_ERRORS or "OBSERV" in err for err in flags)}


def load_experiment(directory):
    manifest = verify(directory)
    questions = rows(Path(directory) / "questions.jsonl")
    binding = manifest["binding"]
    if (manifest["format"] != VERSION + "-experiment" or len(questions) != binding["question_count"]
            or sum(len(q["events"]) for q in questions) != binding["event_count"]):
        raise ValueError("DENSE_EXPERIMENT_BINDING_MISMATCH")
    return manifest, questions


def _smoke(path, experiment, identity, backend):
    if path is None:
        raise ValueError("DENSE_DEV_REQUIRES_REAL_SMOKE_EVALUATION")
    seal_ = verify(path)
    report = read_json(Path(path) / METRICS)
    if (seal_["format"] != VERSION + "-evaluation" or report["scope"] != "smoke"
            or report["engineering_gate"] != "PASS" or report["synthetic_test"] is not False
            or report["audit_seal"] != experiment["binding"]["audit_seal"] or report["method"] != identity["method"]
            or report["backend_fingerprint"] != backend):
        raise ValueError("DENSE_DEV_SMOKE_GATE_OR_IDENTITY_MISMATCH")
    return seal_["manifest_sha256"]


def streams_for(questions, inference, budget, identity, replay, progress=False):
    raw, results, aggregated = [], [], []
    for ordinal, q in enumerate(questions, 1):
        by_arm = {arm: [] for arm in ARMS}
        for target in q["events"]:
            event = event_input(q, target)
            for arm in ARMS:
                call = _generate(inference, request(event, arm, identity), budget, replay=replay)
                row = parsed(event, arm, call)
                results.append(row)
                by_arm[arm].append({k: row[k] for k in ("target_id", "target_action", "status", "claims", "abstention_reason")})
                raw.append({"sample_key": q["sample_key"], "source_record_index": q["source_record_index"],
                            "target_id": event["target_id"], "arm": arm, "call": call})
        for arm, events in by_arm.items():
            aggregated.append({"sample_key": q["sample_key"], "source_record_index": q["source_record_index"],
                               "qa_type": q["qa_type"], "arm": arm, "task_type": q["task_type"],
                               "status": "PLANNED_EVENTS" if events else "NOT_EVALUATED_NO_LEGAL_EVENT",
                               "events": events})
        if progress:
            print(canonical_json({"processed_questions": ordinal, "total_questions": len(questions),
                                  "new_calls": budget.new_calls, "cache_hits": budget.cache_hits}), flush=True)
    return {RAW: raw, EVENTS: results, QUESTIONS: aggregated}


def run(*, experiment_dir, config, cache_dir, output_dir, replay_of=None, smoke_evaluation=None,
        progress=False, _backend=None):
    experiment, questions = load_experiment(experiment_dir)
    cfg = load_config(config)["backend"]
    synthetic = cfg["kind"] == "mock"
    prior = verify(replay_of) if replay_of else None
    if _backend is not None and (not synthetic or not _backend.synthetic or prior):
        raise ValueError("DENSE_BACKEND_INJECTION_FOR_TESTS_ONLY")
    if synthetic and not (_backend or prior and prior["synthetic_test"]):
        raise ValueError("DENSE_EXPLICIT_TEST_BACKEND_REQUIRED")
    if not synthetic and stable_hash(cfg) != mc.CONFIG_SHA256:
        raise ValueError("DENSE_REQUIRES_FROZEN_QWEN35_9B_CONFIG")
    protected = [experiment_dir, config, *([replay_of] if replay_of else []),
                 *([smoke_evaluation] if smoke_evaluation else [])]
    cache = Path(cache_dir).resolve() / VERSION / ("fixture" if synthetic else "real")
    if any(cache.is_relative_to(Path(p).resolve()) or Path(p).resolve().is_relative_to(cache) for p in protected):
        raise ValueError("DENSE_CACHE_OVERLAPS_INPUT")
    out = fresh_output(output_dir, cache, *protected)
    if prior and not cache.is_dir():
        raise ValueError("DENSE_REPLAY_CACHE_MISSING")
    identity = {"experiment": experiment["manifest_sha256"], "method": method(), "backend_config": stable_hash(cfg)}
    if prior and (prior["format"] != VERSION + "-run" or prior["identity"] != identity or prior["mode"] != "run"
                  or prior["synthetic_test"] is not synthetic):
        raise ValueError("DENSE_REPLAY_IDENTITY_MISMATCH")
    before = _cache_contents(cache) if prior else None
    envelope = ReplayBackend(prior["backend_fingerprint"], cfg) if prior else GenerationEnvelope(_backend or MeasuredLocalHF(cfg))
    fingerprint = envelope.fingerprint()
    scope = experiment["binding"]["scope"]
    authorization = _smoke(smoke_evaluation, experiment, identity, fingerprint) if scope == "dev" and not synthetic and not prior else None
    budget = Budget(experiment["binding"]["planned_call_ceiling"])
    started = time.perf_counter()
    streams = streams_for(questions, CachedInference(envelope, ArtifactStore(cache)), budget, identity, bool(prior), progress)
    distinct_requests = {r["call"]["cache_key"] for r in streams[RAW]}
    if verify(experiment_dir) != experiment or budget.calls != len(distinct_requests):
        raise ValueError("DENSE_INPUT_OR_BUDGET_CHANGED")
    if prior:
        for fname, stream in streams.items():
            if (Path(replay_of) / fname).read_bytes() != "".join(canonical_json(r) + "\n" for r in stream).encode():
                raise ValueError("DENSE_EXACT_REPLAY_MISMATCH:" + fname)
        if budget.new_calls or before != _cache_contents(cache) or verify(replay_of) != prior:
            raise ValueError("DENSE_REPLAY_MUTATION")
    summary = {"format": VERSION, "mode": "replay" if prior else "run", "scope": scope, "status": "COMPLETE",
               "synthetic_test": synthetic, "raw_event_count": len(streams[EVENTS]),
               "identical_requests_reused":len(streams[RAW])-len(distinct_requests), "usage": budget.snapshot(),
               "outcomes": dict(Counter(r["status"] for r in streams[EVENTS])), "wall_seconds": time.perf_counter()-started,
               "exact_replay": "PASS" if prior else None, "cache_writes": 0 if prior else None,
               "model_calls_made": budget.new_calls, "gt_used": False, "image_reads": 0, "new_verified_count": 0}
    out.mkdir(parents=True)
    for name, records in streams.items():
        write(out / name, records, jsonl=True)
    write(out / "run_summary.json", summary)
    seal(out, format=VERSION + "-run", mode=summary["mode"], identity=identity, backend_fingerprint=fingerprint,
         synthetic_test=synthetic, real_smoke_authorization=authorization,
         source_run_sha256=prior["manifest_sha256"] if prior else None)
    return summary
