"""Versioned offline comparison against a sealed STG V4.1 run."""
from collections import Counter, defaultdict
from pathlib import Path

from relive.claim_revalidation.offline import digest, write
from relive.hypothesis_graph.sources import rows
from relive.stage2_single_pass_v41.contract import protocol as v41_protocol
from relive.stage2_single_pass_v41.storage import seal, verify
from relive.storage.artifacts import stable_hash

from .contract import LEGACY_BATCH_VERSION, protocol
from .data import load_data
from .gate import generation_status, validate
from .scope import scope_from_question


VERSION = "relive-stg-v41-offline-template-revalidation-v1"


def revalidate(*, run_dir, data_dir, output_dir):
    source, data, out = (Path(path).resolve() for path in (run_dir, data_dir, output_dir))
    if out.exists() or any(out.is_relative_to(root) for root in (source, data)):
        raise ValueError("NEW_SEPARATE_REVALIDATION_DIRECTORY_REQUIRED")
    manifest = verify(source)
    if (manifest["format"] != LEGACY_BATCH_VERSION or manifest["dry_run"] or not manifest["complete"]
            or manifest["identity"]["generator_protocol_sha256"] != v41_protocol()["protocol_sha256"]):
        raise ValueError("SEALED_COMPLETE_STG_V41_RUN_REQUIRED")
    runtime, _ = load_data(data)
    if manifest["identity"]["data_manifest_sha256"] != digest(data / "manifest.json"):
        raise ValueError("STG_DATA_MANIFEST_BINDING_MISMATCH")
    bank_hash = manifest["files"]["claim_bank.jsonl"]
    previous = rows(source / "claim_bank.jsonl")
    if not previous or [row["sample_key"] for row in previous] != manifest["selected_keys"]:
        raise ValueError("LEGACY_SAMPLE_ORDER_OR_COVERAGE_MISMATCH")
    by_key = {row["sample_key"]: row for row in runtime}
    if len(set(manifest["selected_keys"])) != len(previous):
        raise ValueError("LEGACY_DUPLICATE_SAMPLE_KEY")

    diagnostics = []
    transitions = Counter()
    conditioning = defaultdict(Counter)
    root_errors, claim_errors, slot_errors = Counter(), Counter(), Counter()
    claim_states = Counter()
    for old in previous:
        public = by_key.get(old["sample_key"])
        if (not public or public["qa_type"] != "stg" or old["qa_type"] != "stg"
                or any(public[key] != old[key] for key in ("source_record_index", "question"))
                or old["question_sha256"] != stable_hash(public["question"])
                or old["requirements_sha256"] != stable_hash(old["requirements"])
                or old["synthetic_test"] != manifest["synthetic_test"]):
            raise ValueError("LEGACY_PUBLIC_INPUT_BINDING_MISMATCH")
        gate = validate(old["raw_response"], old, legacy=True) if old["gate"] is not None else None
        status = generation_status(gate) if gate is not None else old["generation_status"]
        old_gate = old["gate"] or {}
        old_ids = [claim["claim_id"] for claim in old_gate.get("claims", [])]
        new_claims = gate["claims"] if gate is not None else []
        if old_ids and new_claims:
            transition = "RETAINED_BEFORE_AND_AFTER"
        elif new_claims:
            transition = "GAINED_RETAINED_TEMPLATE"
        elif old_ids:
            transition = "LOST_ALL_RETAINED_TEMPLATES"
        else:
            transition = "EMPTY_BEFORE_AND_AFTER"
        transitions[transition] += 1
        conditioning[old["conditioning"]][transition] += 1
        if gate is not None:
            root_errors.update(gate["root_errors"])
            claim_errors.update(error for item in gate["claim_audit"] for error in item["errors"])
            slot_errors.update(error for item in gate["slot_audit"] for error in item["errors"])
            claim_states.update(item["state"] for item in gate["claim_audit"])
        diagnostics.append({
            "sample_key": old["sample_key"],
            "source_record_index": old["source_record_index"],
            "conditioning": old["conditioning"],
            "question": public["question"],
            "requirements": old["requirements"],
            "query_scope": gate["query_scope"] if gate is not None else scope_from_question(public["question"]),
            "raw_response": old["raw_response"],
            "previous_generation_status": old["generation_status"],
            "previous_claim_ids": old_ids,
            "previous_root_errors": old_gate.get("root_errors", []),
            "generation_status": status,
            "coverage_transition": transition,
            "gate": gate,
            "diagnostic_only": True,
        })
    if bank_hash != digest(source / "claim_bank.jsonl"):
        raise ValueError("LEGACY_SOURCE_BANK_CHANGED")
    source_binding = {
        "run_manifest_sha256": manifest["manifest_sha256"],
        "claim_bank_sha256": bank_hash,
        "data_manifest_sha256": manifest["identity"]["data_manifest_sha256"],
    }
    generator = protocol()
    here = Path(__file__).parent
    policy_binding = {
        "protocol_sha256": generator["protocol_sha256"],
        "implementation_sha256": stable_hash({
            name: digest(here / name) for name in ("contract.py", "scope.py", "gate.py", "revalidation.py")
        }),
    }
    report = {
        "format": VERSION,
        "status": "DIAGNOSTIC_COMPLETE",
        "diagnostic_only": True,
        "synthetic_test": manifest["synthetic_test"],
        "source_binding": source_binding,
        "policy_binding": policy_binding,
        "sample_count": len(diagnostics),
        "complete_source_coverage": len(diagnostics) == len(runtime),
        "query_scope_status_counts": dict(Counter(row["query_scope"]["status"] for row in diagnostics)),
        "previous_generation_status_counts": dict(Counter(row["previous_generation_status"] for row in diagnostics)),
        "revalidated_generation_status_counts": dict(Counter(row["generation_status"] for row in diagnostics)),
        "previous_samples_with_claims": sum(bool(row["previous_claim_ids"]) for row in diagnostics),
        "revalidated_samples_with_templates": sum(row["generation_status"] == "GENERATED" for row in diagnostics),
        "revalidated_template_count": sum(len(row["gate"]["claims"]) for row in diagnostics if row["gate"]),
        "coverage_transitions": dict(transitions),
        "coverage_transitions_by_conditioning": {key: dict(value) for key, value in conditioning.items()},
        "root_error_counts": dict(root_errors),
        "claim_error_counts": dict(claim_errors),
        "slot_error_counts": dict(slot_errors),
        "claim_state_counts": dict(claim_states),
        "semantic_quality": "NOT_REVIEWED",
        "downstream_publication_allowed": False,
        "model_calls_made": 0,
        "cache_writes": 0,
        "image_reads": 0,
        "gt_used": False,
        "certificate_writes": 0,
        "new_verified_count": 0,
    }
    out.mkdir(parents=True)
    write(out / "revalidation_rows.jsonl", diagnostics, jsonl=True)
    write(out / "revalidation_report.json", report)
    write(out / "protocol.json", generator)
    seal(out, format=VERSION, source_binding=source_binding, policy_binding=policy_binding, diagnostic_only=True,
         synthetic_test=manifest["synthetic_test"], selected_keys=manifest["selected_keys"])
    verify(out)
    return {**report, "output_dir": str(out)}
