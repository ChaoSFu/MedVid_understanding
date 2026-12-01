"""Bind existing Stage 1 outputs and freeze one Stage 2 retrieval per question."""

from collections import Counter
from pathlib import Path

from RAG.stage1_rag.common import (
    canonical, file_hash, jsonl, new_output, read_json, seal, separate_output, stable_hash, verify, write_json,
)
from RAG.stage1_rag.corpus import Retriever
from RAG.stage1_rag.protocol import load_questions
from RAG.stage1_rag_v11.inference import AUDIT_VERSION
from relive.claim_bank.contracts_v11 import parse as parse_stage1
from relive.claim_bank.pipeline import validate_bank
from relive.config import load_config
from relive.stg_claim_bank_v41.scope import scope_from_question

from . import ARMS


PREFLIGHT = "relive-stage2-rag-stg-preflight-v1"
IDENTITY = ("sample_key", "source_record_index", "qa_type", "question")
NO_ACTIVITIES = {"stage1_new_calls": 0, "image_reads": 0, "gt_used": False,
                 "certificate_writes": 0, "new_verified_count": 0}


def _stage1_plain(directory, cohort_dir, cohort):
    root = Path(directory)
    if (root / "bank_manifest.json").is_file():
        audit = validate_bank(root)
        manifest = read_json(root / "bank_manifest.json")
        binding = read_json(root / "run_binding.json")
        if manifest["stage"] != 1 or manifest["dry_run"] or binding["synthetic_test"] != audit["synthetic_test"]:
            raise ValueError("EXECUTED_STAGE1_BANK_REQUIRED")
        fingerprint = binding["backend_fingerprint"]
        audited_fingerprint = {"adapter_version": AUDIT_VERSION, "synthetic": binding["synthetic_test"],
                               "wrapped_backend": fingerprint}
        if stable_hash(audited_fingerprint) != cohort["backend_fingerprint_sha256"]:
            raise ValueError("HISTORICAL_STAGE1_BACKEND_UNVERIFIED_AGAINST_RAG_COHORT")
        bank = root / "claim_bank.jsonl"
        rows = jsonl(bank)
        if file_hash(bank) != manifest["artifact_sha256"][bank.name]:
            raise ValueError("STAGE1_BANK_CHANGED_DURING_PREFLIGHT")
        return rows, {
            "kind": "HISTORICAL_NO_RAG_DIFFERENT_PROMPT_CONTRACT",
            "manifest_sha256": file_hash(root / "bank_manifest.json"), "synthetic": audit["synthetic_test"],
        }
    manifest = verify(root, "stage1-rag-matched-baseline-v1")
    binding = read_json(root / "binding.json")
    if (manifest["binding_sha256"] != stable_hash(binding)
            or binding["cohort_manifest_sha256"] != file_hash(Path(cohort_dir) / "manifest.json")
            or binding["backend_fingerprint_sha256"] != cohort["backend_fingerprint_sha256"]):
        raise ValueError("MATCHED_STAGE1_BASELINE_BINDING_MISMATCH")
    return jsonl(root / "plans.jsonl"), {
        "kind": "MATCHED_STAGE1_EMPTY_KNOWLEDGE_CARDS",
        "manifest_sha256": file_hash(root / "manifest.json"), "synthetic": binding["synthetic_test"],
    }


def _lookup(rows):
    mapped = {row["sample_key"]: row for row in rows}
    if len(mapped) != len(rows):
        raise ValueError("DUPLICATE_STAGE1_SAMPLE_KEY")
    return mapped


def _frozen_plan(question, row, arm):
    if row is None or any(row.get(key) != question[key] for key in IDENTITY):
        raise ValueError("STAGE1_QUESTION_BINDING_MISMATCH")
    if "planning_status" in row:
        if arm != "baseline" or row.get("stage") != 1 or row.get("dataset_sha256") != question["dataset_sha256"]:
            raise ValueError("HISTORICAL_STAGE1_DATASET_MISMATCH")
        plan = row
        status = row["planning_status"]
    else:
        if row.get("arm") != arm:
            raise ValueError("STAGE1_ARM_MISMATCH")
        plan = row.get("result") or {}
        status = row["status"]
        if (plan and plan.get("planning_status") != status) or (not plan and status != "MODEL_OR_SCHEMA_FAILURE"):
            raise ValueError("SAVED_STAGE1_STATUS_MISMATCH")
        if arm == "baseline" and (row["knowledge_chunk_ids"] or plan.get("knowledge_citations")):
            raise ValueError("STAGE1_BASELINE_RECEIVED_KNOWLEDGE")
    requirements = plan.get("requirements", [])
    if status == "PLANNED":
        _, errors = parse_stage1(canonical({"planning_status": status, "planning_reason": None,
                                            "requirements": requirements}), 1)
        if errors:
            raise ValueError("STAGE1_REQUIREMENT_CONTRACT_INVALID")
    elif status not in {"UNABLE_TO_PLAN", "MODEL_OR_SCHEMA_FAILURE"} or requirements != []:
        raise ValueError("UNSUPPORTED_STAGE1_STATUS_OR_REQUIREMENTS")
    return {"status": status, "requirements": requirements, "requirements_sha256": stable_hash(requirements)}


def config_at(path):
    config = load_config(path)
    backend = config["backend"]
    if (backend["kind"] not in {"mock", "local_hf"} or backend.get("max_retries", 0) != 0
            or (backend["kind"] != "mock" and backend["generation"].get("do_sample") is not False)):
        raise ValueError("STG_V41_REQUIRES_LOCAL_HF_GREEDY_ZERO_RETRIES_OR_MOCK")
    return config


def prepare(cohort_dir, stage1_no_rag, index_dir, config_path, output_dir):
    from .engine import experiment_protocol

    separate_output(output_dir, cohort_dir, stage1_no_rag, index_dir, config_path)
    frozen = verify(cohort_dir, "stage1-rag-matched-cohort-v1")
    cohort_sha = file_hash(Path(cohort_dir) / "manifest.json")
    questions = load_questions(Path(cohort_dir) / "questions.jsonl")
    rag = _lookup(jsonl(Path(cohort_dir) / "rag_plans.jsonl"))
    if (len(questions) != frozen["pair_count"] or {r["sample_key"] for r in questions} != rag.keys()
            or questions[0]["dataset_sha256"] != frozen["dataset_sha256"]):
        raise ValueError("FROZEN_COHORT_IDENTITY_MISMATCH")
    plain_rows, binding = _stage1_plain(stage1_no_rag, cohort_dir, frozen)
    plain = _lookup(plain_rows)
    config = config_at(config_path)
    retriever = Retriever(index_dir)
    index_sha = file_hash(Path(index_dir) / "manifest.json")
    synthetic = config["backend"]["kind"] == "mock"
    if not synthetic and (binding["synthetic"] or retriever.manifest["synthetic_test"]):
        raise ValueError("SYNTHETIC_INPUTS_FOR_REAL_EXPERIMENT_FORBIDDEN")

    rows = []
    retrieval_counts = Counter()
    for q in questions:
        if q["qa_type"] != "stg":
            continue
        result = retriever.retrieve(q["question"], q["qa_type"])
        retrieval_counts[result["status"]] += 1
        rows.append({**{k: q[k] for k in IDENTITY}, "query_scope": scope_from_question(q["question"]),
            "stage1": {"0": _frozen_plan(q, plain.get(q["sample_key"]), "baseline"),
                       "1": _frozen_plan(q, rag.get(q["sample_key"]), "rag")},
            "retrieval": {key: result[key] for key in ("status", "provided_cards", "context_sha256")}})
    if not rows or len(rows) != frozen["qa_type_counts"].get("stg"):
        raise ValueError("FROZEN_STG_SELECTION_INVALID")
    if index_sha != file_hash(Path(index_dir) / "manifest.json") or cohort_sha != file_hash(Path(cohort_dir) / "manifest.json"):
        raise ValueError("PREFLIGHT_INPUT_CHANGED")

    root = new_output(output_dir)
    protocol = experiment_protocol()
    write_json(root / "inputs.jsonl", rows, jsonl=True)
    write_json(root / "config.json", config)
    write_json(root / "protocol.json", protocol)
    upstream_counts = {side: dict(sorted(Counter(row["stage1"][side]["status"] for row in rows).items()))
                       for side in ("0", "1")}
    return seal(root, PREFLIGHT, status="READY", sample_count=len(rows), arms=list(ARMS),
        upstream_status_counts=upstream_counts, retrieval_status_counts=dict(sorted(retrieval_counts.items())),
        stage1_comparison=binding["kind"], stage1_no_rag_manifest_sha256=binding["manifest_sha256"],
        cohort_manifest_sha256=cohort_sha, index_manifest_sha256=index_sha,
        protocol_sha256=stable_hash(protocol), synthetic_test=synthetic, new_model_calls=0, **NO_ACTIVITIES)


def load_preflight(directory):
    from .engine import experiment_protocol

    root = Path(directory)
    manifest = verify(root, PREFLIGHT)
    if manifest["protocol_sha256"] != stable_hash(experiment_protocol()):
        raise ValueError("STAGE2_PROTOCOL_OR_IMPLEMENTATION_CHANGED")
    rows = jsonl(root / "inputs.jsonl")
    if len(_lookup(rows)) != manifest["sample_count"]:
        raise ValueError("FROZEN_STG_SELECTION_INVALID")
    return manifest, rows, config_at(root / "config.json")
