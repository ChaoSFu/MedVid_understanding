"""Freeze public question inputs and separately bind any optional medical priors."""

from collections import Counter
from pathlib import Path

import yaml

from relive.claim_revalidation.offline import digest, read_json, write
from relive.hypothesis_graph.sources import rows
from relive.stage2_single_pass_v41.storage import seal, verify
from relive.stage2_target_aware_v42.sources import TASKS, fresh_output, load_frozen
from relive.stage2_target_aware_v423.batch import _load_cohort, _workload
from relive.stage2_target_aware_v424.batch import FAILURE8
from relive.storage.artifacts import canonical_json, stable_hash

from . import VERSION

EXPERIMENT = VERSION + "-experiment-v1"
DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "configs/v4_2_5_experiment_config.yaml"
ROLE_DIAGNOSIS_SAMPLE = frozenset((96, 266, 283, 2803, 3106, 3509, 3587, 4032, 4057))
KNOWLEDGE_FILE = "knowledge_contexts.jsonl"
REVIEW_FILE = "review_selection.jsonl"


def _frozen(path):
    meta, frozen = load_frozen(path)
    if meta["cohort"] == "dev90":
        return _load_cohort(path)
    if meta["cohort"] != "smoke6" or Counter(r["qa_type"] for r in frozen) != dict.fromkeys(TASKS, 2):
        raise ValueError("V425_REQUIRES_SMOKE6_OR_DEV90")
    return meta, frozen


def _requirements_provenance(cohort, frozen):
    rag = cohort["source_files"]["rag"]
    source = Path(rag["path"])
    rag_rows = {r["sample_key"]: r for r in rows(source)}
    index_sha = None
    if rag["upstream_manifest_verified"]:
        manifest = source.parent / "manifest.json"
        if digest(manifest) != rag["upstream_manifest_sha256"]:
            raise ValueError("FROZEN_RAG_MANIFEST_CHANGED")
        index_sha = read_json(manifest).get("index_manifest_sha256")
    result = {}
    for row in frozen:
        key = row["sample_key"]
        result[key] = {}
        if row["requirements_source"] != "RAG":
            continue
        source_row = rag_rows[key]
        plan = source_row["result"]
        if plan["requirements"] != row["requirements"] or source_row["question"] != row["question"]:
            raise ValueError("RAG_REQUIREMENT_PROJECTION_CHANGED")
        requirement_ids = {req["requirement_id"] for req in row["requirements"]}
        supplied_cards = set(source_row.get("knowledge_chunk_ids", []))
        for cite in plan.get("knowledge_citations", []):
            rid, ids = cite["requirement_id"], cite["chunk_ids"]
            if rid not in requirement_ids or not set(ids) <= supplied_cards or rid in result[key]:
                raise ValueError("RAG_REQUIREMENT_CITATION_INVALID")
            if ids:
                result[key][rid] = sorted(set(ids))
    return result, index_sha


def _direct_context(retriever, row, limits):
    """Reuse the sealed question retriever with each public target label as a query."""
    provided, bindings, retrieved = {}, {}, {}
    by_target = []
    for target in row["target_set"]["event_targets"]:
        search = retriever.retrieve(target["label"], row["qa_type"])
        tid = target["event_id"]
        terms = set(search["query_terms"])
        # The existing OR retrieval can match "withdraw" and miss "nebulizer".
        # A direct cue needs literal overlap with the whole named target query.
        matching = {hit["chunk_id"] for hit in search["selected"] if terms and terms <= set(hit["matched_terms"])}
        cards = search["provided_cards"]
        retrieved[tid] = {"raw_card_count": len(cards), "eligible_card_count": len(matching)}
        by_target.append((tid, [card for card in cards if card["chunk_id"] in matching]))
    # Round robin prevents one event from taking the entire context budget.
    for rank in range(limits["top_k"]):
        for _, cards in by_target:
            if rank >= len(cards) or len(provided) >= limits["top_k"]:
                continue
            card = cards[rank]
            projected = {k: card[k] for k in (
                "chunk_id", "entity_name", "text", "discriminative_features", "evidence_guidance",
                "visual_features", "source_refs", "knowledge_basis", "review_status") if k in card}
            candidate = {**provided, card["chunk_id"]: projected}
            if len(canonical_json(list(candidate.values())).encode("utf-8")) <= limits["context_bytes"]:
                provided = candidate
    for event_id, cards in by_target:
        bindings[event_id] = [card["chunk_id"] for card in cards if card["chunk_id"] in provided]
    return {"cards": list(provided.values()), "candidate_card_ids_by_event": bindings,
            "retrieval_counts_by_event": retrieved}


def _selection(frozen, config):
    review = config["review"]
    seen = ROLE_DIAGNOSIS_SAMPLE | set(FAILURE8)
    chosen = {}
    for row in frozen:
        index = row["source_record_index"]
        if index in seen:
            chosen[index] = "HISTORICAL_ABSTENTION" if index in ROLE_DIAGNOSIS_SAMPLE else "HISTORICAL_FORMAT_FAILURE"
    for task in TASKS:
        pool = [r for r in frozen if r["qa_type"] == task and r["source_record_index"] not in chosen]
        pool.sort(key=lambda row: stable_hash([review["fixed_seed"], row["sample_key"]]))
        for row in pool[:review["additional_dev_questions_per_qa_type"]]:
            chosen[row["source_record_index"]] = "FIXED_TASK_STRATUM"
    return [{"sample_key": r["sample_key"], "source_record_index": r["source_record_index"], "qa_type": r["qa_type"],
             "selection_stratum": chosen[r["source_record_index"]]} for r in frozen if r["source_record_index"] in chosen]


def prepare(*, cohort_dir, output_dir, experiment_config=DEFAULT_CONFIG, knowledge_index=None):
    cohort, frozen = _frozen(cohort_dir)
    config_path = Path(experiment_config).resolve()
    config_bytes = config_path.read_bytes()
    config = yaml.safe_load(config_bytes)
    if config["format"] != EXPERIMENT or cohort["cohort"] not in (config["cohort"], config["smoke_cohort"]):
        raise ValueError("V425_EXPERIMENT_CONFIG_MISMATCH")
    protected = [cohort_dir, config_path, *[Path(v["path"]).parent for v in cohort["source_files"].values()]]
    if knowledge_index:
        protected.append(knowledge_index)
    out = fresh_output(output_dir, *protected)
    citations, upstream_index_sha = _requirements_provenance(cohort, frozen)
    retriever, index_sha, library_sha = None, None, None
    if knowledge_index:
        from RAG.stage1_rag.corpus import Retriever
        retriever = Retriever(knowledge_index)
        if retriever.manifest.get("synthetic_test") is not False:
            raise ValueError("SYNTHETIC_KNOWLEDGE_INDEX_FORBIDDEN")
        index_sha = digest(retriever.root / "manifest.json")
        library_sha = retriever.manifest["source_library_sha256"]
    limits = config["knowledge"]["direct_stratum_limits"]
    if limits != {"top_k": 4, "context_bytes": 6000}:
        raise ValueError("V425_KNOWLEDGE_RETRIEVAL_LIMIT_MISMATCH")
    contexts = [{"sample_key": row["sample_key"], "requirements_source": row["requirements_source"],
                 "requirement_card_ids": citations[row["sample_key"]],
                 "direct": _direct_context(retriever, row, limits) if retriever else None}
                for row in frozen]
    if verify(cohort_dir) != cohort:
        raise ValueError("FROZEN_COHORT_CHANGED_DURING_PREPARE")
    if retriever and digest(retriever.root / "manifest.json") != index_sha:
        raise ValueError("KNOWLEDGE_INDEX_CHANGED_DURING_PREPARE")
    out.mkdir(parents=True)
    review = _selection(frozen, config)
    write(out / KNOWLEDGE_FILE, contexts, jsonl=True)
    write(out / REVIEW_FILE, review, jsonl=True)
    write(out / "target_adjudication_template.jsonl", [
        {"sample_key": row["sample_key"], "question_sha256": row["question_sha256"], "qa_type": row["qa_type"],
         "question": row["question"], "extracted_targets": row["target_set"]["event_targets"],
         "expected_targets": None, "reviewer_id": None} for row in frozen], jsonl=True)
    (out / "v4_2_5_experiment_config.yaml").write_bytes(config_bytes)
    summary = {**_workload(frozen), "format": EXPERIMENT, "status": "FROZEN", "cohort": cohort["cohort"],
               "cohort_manifest_sha256": cohort["manifest_sha256"], "questions_sha256": cohort["questions_sha256"],
               "stage1_source_sha256": {k: v["sha256"] for k, v in cohort["source_files"].items()},
               "stage1_rag_index_manifest_sha256": upstream_index_sha,
               "knowledge_mode": "FROZEN_STAGE1_PLUS_DIRECT_INDEX" if retriever else "FROZEN_STAGE1_ONLY",
               "direct_index_manifest_sha256": index_sha, "direct_library_sha256": library_sha,
               "questions_with_upstream_rag_citations": sum(bool(r["requirement_card_ids"]) for r in contexts),
               "requirements_with_upstream_citations": sum(len(r["requirement_card_ids"]) for r in contexts),
               "questions_with_direct_cards": sum(bool(r["direct"] and r["direct"]["cards"]) for r in contexts),
               "targets_with_direct_cards": sum(bool(ids) for r in contexts if r["direct"]
                                                for ids in r["direct"]["candidate_card_ids_by_event"].values()),
               "review_selection_count": len(review), "gt_used": False, "image_reads": 0, "new_model_calls": 0}
    write(out / "preflight_summary.json", summary)
    seal(out, format=EXPERIMENT, cohort_dir=str(Path(cohort_dir).resolve()), **{
        key: summary[key] for key in ("cohort_manifest_sha256", "questions_sha256", "knowledge_mode",
                                      "direct_index_manifest_sha256", "direct_library_sha256")})
    return summary


def load_experiment(experiment_dir):
    root = Path(experiment_dir).resolve()
    manifest = verify(root)
    if manifest["format"] != EXPERIMENT:
        raise ValueError("V425_EXPERIMENT_FORMAT_MISMATCH")
    cohort, frozen = _frozen(manifest["cohort_dir"])
    if (cohort["manifest_sha256"] != manifest["cohort_manifest_sha256"]
            or cohort["questions_sha256"] != manifest["questions_sha256"]):
        raise ValueError("V425_EXPERIMENT_COHORT_MISMATCH")
    contexts = rows(root / KNOWLEDGE_FILE)
    if [r["sample_key"] for r in frozen] != [r["sample_key"] for r in contexts]:
        raise ValueError("V425_KNOWLEDGE_ROW_BINDING_MISMATCH")
    return manifest, cohort, frozen, contexts
