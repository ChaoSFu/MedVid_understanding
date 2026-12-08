"""Seal the original TAL targets and read-only medical retrieval context."""

from pathlib import Path

import yaml

from relive.claim_revalidation.offline import digest, read_json, write
from relive.hypothesis_graph.sources import rows
from relive.stage2_single_pass_v41.storage import seal, verify
from relive.stage2_target_aware_v42.sources import SMOKE6, fresh_output, load_frozen
from relive.stage2_target_aware_v42.targets import COMPLETE
from relive.stage2_target_aware_v425.inputs import _requirements_provenance
from relive.storage.artifacts import stable_hash

from . import VERSION
from .contract import ARMS

EXPERIMENT = VERSION + "-experiment-v1"
DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "configs/tal_v43_experiment_config.yaml"
COHORTS = {"smoke6": ("smoke2", 2), "dev90": ("tal30", 30)}
SMOKE_INDICES = frozenset(SMOKE6[:2])
INPUTS = "tal_v43_inputs.jsonl"


def cohort_rows(cohort_dir):
    cohort, frozen = load_frozen(cohort_dir)
    if cohort["cohort"] not in COHORTS:
        raise ValueError("TAL_V43_REQUIRES_ORIGINAL_SMOKE6_OR_DEV90_COHORT")
    kind, count = COHORTS[cohort["cohort"]]
    selected = [row for row in frozen if row["qa_type"] == "tal"]
    if len(selected) != count or any(row["target_set"]["target_extraction_status"] != COMPLETE
                                     or len(row["target_set"]["event_targets"]) != 1 for row in selected):
        raise ValueError("TAL_V43_FROZEN_TARGET_SET_MISMATCH")
    indices = {row["source_record_index"] for row in selected}
    if len(indices) != count or (kind == "smoke2" and indices != SMOKE_INDICES) or (kind == "tal30" and indices & SMOKE_INDICES):
        raise ValueError("TAL_V43_DIAGNOSTIC_COHORT_OVERLAP_OR_MISMATCH")
    return cohort, kind, selected


def _medical_context(retriever, label):
    if retriever is None:
        return {"query": label, "query_terms": [], "ranked_candidates": [], "provided_cards": [],
                "status": "INDEX_NOT_CONFIGURED"}
    result = retriever.retrieve(label, "tal")
    terms = set(result["query_terms"])
    # Reuse the index's literal matching signal and V4.2.5's conservative policy.
    eligible = {item["chunk_id"] for item in result["selected"] if terms and terms <= set(item["matched_terms"])}
    cards = []
    for card in result["provided_cards"]:
        if card["chunk_id"] not in eligible:
            continue
        guidance = [feature["text"] for key in ("visual_features", "discriminative_features")
                    for feature in card.get(key, [])]
        guidance += [cue["text"] for group in card.get("evidence_guidance", {}).values() for cue in group]
        cards.append({**{k: card[k] for k in ("chunk_id", "entity_name", "text", "source_refs", "review_status")},
                      "visual_guidance": list(dict.fromkeys(guidance))})
    raw_ids = [item["chunk_id"] for item in result["provided_cards"]]
    return {"query": label, "query_terms": result["query_terms"], "ranked_candidates": result["ranked_candidates"],
            "raw_selected_card_ids": raw_ids, "excluded_by_full_query_match": [cid for cid in raw_ids if cid not in eligible],
            "provided_cards": cards, "status": "CONTEXT_AVAILABLE" if cards else "NO_ELIGIBLE_CONTEXT"}


def prepare(*, cohort_dir, output_dir, knowledge_index=None, experiment_config=DEFAULT_CONFIG):
    cohort, kind, selected = cohort_rows(cohort_dir)
    spec_path = Path(experiment_config).resolve()
    spec = yaml.safe_load(spec_path.read_bytes())
    if (not isinstance(spec, dict) or spec.get("format") != EXPERIMENT or spec.get("arms") != ARMS
            or any(spec.get(k) != 0 for k in ("retry_calls", "repair_calls", "critic_calls"))):
        raise ValueError("TAL_V43_EXPERIMENT_CONFIG_MISMATCH")
    protected = [cohort_dir, spec_path, *[Path(s["path"]).parent for s in cohort["source_files"].values()]]
    retriever, index = None, None
    if knowledge_index:
        protected.append(knowledge_index)
        from RAG.stage1_rag.corpus import Retriever

        retriever = Retriever(knowledge_index)
        if retriever.manifest.get("synthetic_test") is not False:
            raise ValueError("TAL_V43_SYNTHETIC_KNOWLEDGE_INDEX_FORBIDDEN")
        index = {"path": str(retriever.root), "file_sha256": digest(retriever.root / "manifest.json"),
                 "library_sha256": retriever.manifest["source_library_sha256"],
                 "knowledge_policy": retriever.manifest["knowledge_policy"]}
    out = fresh_output(output_dir, *protected)
    citations, stage1_index_sha = _requirements_provenance(cohort, selected)
    payload = []
    for row in selected:
        target = row["target_set"]["event_targets"][0]
        payload.append({**{k: row[k] for k in ("sample_key", "source_record_index", "qa_type", "question",
                                                "question_sha256", "requirements", "requirements_sha256",
                                                "requirements_source", "fallback_reason")},
                        "target_id": target["event_id"], "target_action": target["label"],
                        "target_source_span": target["source_span"], "diagnostic_sample": kind == "smoke2",
                        "upstream_requirement_card_ids": citations[row["sample_key"]],
                        "retrieval": _medical_context(retriever, target["label"])})
    if verify(cohort_dir) != cohort or index and digest(Path(index["path"]) / "manifest.json") != index["file_sha256"]:
        raise ValueError("TAL_V43_SOURCE_CHANGED_DURING_PREPARE")
    out.mkdir(parents=True)
    write(out / INPUTS, payload, jsonl=True)
    (out / "tal_v43_experiment_config.yaml").write_bytes(spec_path.read_bytes())
    summary = {"format": EXPERIMENT, "status": "FROZEN", "cohort": kind, "target_count": len(payload),
               "target_set_sha256": stable_hash([(r["sample_key"], r["target_id"], r["target_action"]) for r in payload]),
               "source_cohort_sha256": cohort["manifest_sha256"], "source_questions_sha256": cohort["questions_sha256"],
               "stage1_sources": {name: item["sha256"] for name, item in cohort["source_files"].items()},
               "stage1_rag_index_manifest_sha256": stage1_index_sha, "direct_knowledge_index": index,
               "targets_with_direct_context": sum(bool(r["retrieval"]["provided_cards"]) for r in payload),
               "targets_with_upstream_rag_requirements": sum(r["requirements_source"] == "RAG" for r in payload),
               "targets_with_upstream_card_citations": sum(bool(r["upstream_requirement_card_ids"]) for r in payload),
               "targets_without_requirements": sum(not r["requirements"] for r in payload),
               "diagnostic_targets": sum(r["diagnostic_sample"] for r in payload),
               "max_new_model_calls": len(payload) * len(ARMS), "model_calls_made": 0,
               "gt_used": False, "image_reads": 0}
    write(out / "prepare_summary.json", summary)
    seal(out, format=EXPERIMENT, cohort_dir=str(Path(cohort_dir).resolve()), binding=summary)
    verify(out)
    return summary


def load_prepared(directory):
    root = Path(directory).resolve()
    manifest = verify(root)
    if manifest["format"] != EXPERIMENT or not {INPUTS, "prepare_summary.json"} <= set(manifest["files"]):
        raise ValueError("TAL_V43_EXPERIMENT_MANIFEST_INVALID")
    binding = manifest["binding"]
    cohort, kind, frozen = cohort_rows(manifest["cohort_dir"])
    prepared = rows(root / INPUTS)
    expected = [(r["sample_key"], r["target_set"]["event_targets"][0]["event_id"],
                 r["target_set"]["event_targets"][0]["label"]) for r in frozen]
    ids = [(r["sample_key"], r["target_id"], r["target_action"]) for r in prepared]
    fields = ("source_record_index", "qa_type", "question", "question_sha256", "requirements",
              "requirements_sha256", "requirements_source")
    if (binding != read_json(root / "prepare_summary.json") or kind != binding["cohort"] or ids != expected
            or stable_hash(ids) != binding["target_set_sha256"] or cohort["manifest_sha256"] != binding["source_cohort_sha256"]
            or any(a[k] != b[k] for a, b in zip(prepared, frozen) for k in fields)):
        raise ValueError("TAL_V43_EXPERIMENT_BINDING_CHANGED")
    return manifest, cohort, prepared
