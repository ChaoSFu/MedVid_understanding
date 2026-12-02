"""Regression tests for deterministic typed response envelope recovery."""

import json
import unittest
from unittest.mock import patch

from relive.claim_revalidation.offline import digest
from relive.hypothesis_graph.sources import rows
from relive.stage2_single_pass_v41.storage import verify
from relive.stage2_target_aware_v42 import runner as v42_runner
from relive.stage2_target_aware_v422.gate import ALL_INVALID
from relive.stage2_target_aware_v422.runner import NEW_FILES, SmokeBackend, run
from relive.stage2_target_aware_v423.audit import assess_response, audit
from relive.stage2_target_aware_v423.normalization import normalize_output
from relive.storage.artifacts import canonical_json, stable_hash
from tests import test_stage2_target_aware_v42 as v42
from tests.test_stage2_target_aware_v422 import typed


def missing_closing_brace(payload, *, swap=False):
    metadata = ("requirement_issues", "unresolved_targets")
    if swap:
        metadata = tuple(reversed(metadata))
    members = [f'"claims":{canonical_json(payload["claims"])[:-1]}']
    members.extend(f'"{key}":{canonical_json(payload[key])}' for key in metadata)
    return "{" + ",".join(members) + "}"


def misplaced_metadata(payload):
    return canonical_json({"claims": {**payload["claims"],
                                      "requirement_issues": payload["requirement_issues"],
                                      "unresolved_targets": payload["unresolved_targets"]}})


class OutputNormalizationTests(unittest.TestCase):
    def setUp(self):
        text = 'The panel showing 切口 and `},"requirement_issues":[]` moves.'
        self.payload = typed(v42.node(text=text), unresolved=[
            {"target_id": "E2", "reason": "INSUFFICIENT_INPUT", "detail": 'A quoted "unresolved_targets".'},
        ])
        self.payload["requirement_issues"] = [{"requirement_id": "R1", "issue": "Cue is underspecified."}]

    def test_insert_one_brace_with_either_metadata_order(self):
        for swap in (False, True):
            with self.subTest(swap=swap):
                raw = missing_closing_brace(self.payload, swap=swap)
                normalized, provenance = normalize_output(raw)
                self.assertEqual(provenance["method"], "INSERT_CLAIMS_CLOSING_BRACE")
                self.assertEqual(len(provenance["edits"]), 1)
                offset = provenance["edits"][0]["char_offset"]
                self.assertEqual(normalized, raw[:offset] + "}" + raw[offset:])
                self.assertEqual(json.loads(normalized), self.payload)
                self.assertEqual(provenance["source_raw_response_sha256"], stable_hash(raw))
                self.assertEqual(provenance["normalized_response_sha256"], stable_hash(normalized))

    def test_move_both_metadata_arrays_without_modifying_claims_or_values(self):
        normalized, provenance = normalize_output(misplaced_metadata(self.payload))
        self.assertEqual(json.loads(normalized), self.payload)
        self.assertEqual(provenance["method"], "MOVE_METADATA_OUT_OF_CLAIMS")
        self.assertEqual(provenance["edits"], [
            {"op": "move", "from": f"/claims/{key}", "path": f"/{key}"}
            for key in ("requirement_issues", "unresolved_targets")
        ])

    def test_valid_envelope_preserves_original_text_and_hash(self):
        raw = " \n" + json.dumps(self.payload, indent=2) + "\n"
        normalized, provenance = normalize_output(raw)
        self.assertEqual(normalized, raw)
        self.assertEqual(provenance["method"], "UNCHANGED")
        self.assertEqual(provenance["edits"], [])
        self.assertEqual(provenance["normalized_response_sha256"], provenance["source_raw_response_sha256"])

    def test_other_invalid_envelopes_fail_closed(self):
        cases = {
            "duplicate metadata": '{"claims":{},"requirement_issues":[],"unresolved_targets":[],"requirement_issues":[]}',
            "truncated outside claims": '{"claims":{},"requirement_issues":[],"unresolved_targets":[]',
            "missing metadata": '{"claims":{"requirement_issues":[]}}',
            "partially misplaced": '{"claims":{"requirement_issues":[]},"unresolved_targets":[]}',
            "invalid metadata": '{"claims":{"requirement_issues":{},"unresolved_targets":[]}}',
            "unknown bucket": '{"claims":{"UNKNOWN":[],"requirement_issues":[],"unresolved_targets":[]}}',
            "unterminated string": '{"claims":{"TEMPORAL_EVENT":["missing],"requirement_issues":[],"unresolved_targets":[]}',
            "overflow": '{"claims":{"OBJECT":[1e999],"requirement_issues":[],"unresolved_targets":[]}',
            "bad Unicode": r'{"claims":{"OBJECT":["\ud800"],"requirement_issues":[],"unresolved_targets":[]}}',
        }
        for reason, raw in cases.items():
            with self.subTest(reason=reason):
                normalized, provenance = normalize_output(raw)
                self.assertEqual(normalized, raw)
                self.assertEqual(provenance["method"], "UNREPAIRED")
                self.assertEqual(provenance["edits"], [])

    def test_repair_never_supplies_a_missing_required_claim_field(self):
        del self.payload["claims"]["TEMPORAL_EVENT"][0]["role"]
        base, gate, edit = assess_response(missing_closing_brace(self.payload), v42.graph_row())
        self.assertEqual(edit["method"], "INSERT_CLAIMS_CLOSING_BRACE")
        self.assertEqual(base["generation_outcome"], ALL_INVALID)
        self.assertIn("role", base["claim_schema_diagnostics"][0]["missing_fields"])
        self.assertEqual(gate["structural_target_count"], 0)

    def test_multi_predicate_claim_still_held_for_review(self):
        payload = typed(v42.node(text="The sheet shifts, followed immediately by the handle lifting."))
        _, gate, _ = assess_response(misplaced_metadata(payload), v42.graph_row())
        self.assertEqual(gate["structural_target_count"], 0)
        self.assertIn("SEQUENTIAL_PREDICATES_REVIEW", gate["target_mappings"][0]["primary_claims_for_review"]["H1"])
        self.assertEqual(gate["claims"][0]["status"], "UNVERIFIED")


class MalformedEnvelopeBackend(SmokeBackend):
    def infer(self, request):
        payload = json.loads(super().infer(request))
        return missing_closing_brace(payload) if self.calls % 2 else misplaced_metadata(payload)


class NoCallAuditTests(unittest.TestCase):
    def setUp(self):
        v42.PipelineTests.setUp(self)
        v42.PipelineTests.prepare(self)
        self.source = self.root / "source_run"
        self.cache = self.root / "inference_cache"
        backend = MalformedEnvelopeBackend(v42_runner.load_config(v42.MOCK_CONFIG)["backend"])
        self.before = run(cohort_dir=self.cohort, config_path=v42.MOCK_CONFIG,
                          cache_dir=self.cache, output_dir=self.source, _backend=backend)
        self.args = {"source_run_dir": self.source, "cohort_dir": self.cohort}

    def test_sealed_audit_is_deterministic_and_leaves_inputs_byte_identical(self):
        protected = (self.source, self.cache, self.cohort)
        before = {p: digest(p) for root in protected for p in root.rglob("*") if p.is_file()}
        output = self.root / "audit"
        with patch("relive.stage2_target_aware_v422.runner.GenerationEnvelope", side_effect=AssertionError), \
             patch("relive.stage2_target_aware_v422.runner.ArtifactStore", side_effect=AssertionError):
            result = audit(**self.args, output_dir=output)
            self.assertEqual(result, audit(**self.args, output_dir=self.root / "repeat"))
        self.assertEqual(self.before["engineering_gate"], "FAIL")
        self.assertEqual((result["source_engineering_gate"], result["normalized_engineering_gate"]), ("FAIL", "PASS"))
        self.assertEqual(result["normalization_counts"], {"INSERT_CLAIMS_CLOSING_BRACE": 3,
                         "MOVE_METADATA_OUT_OF_CLAIMS": 2, "NO_MODEL_RESPONSE": 1})
        self.assertEqual((result["new_model_calls"], result["cache_writes"], result["certificate_writes"],
                          result["new_verified_count"]), (0, 0, 0, 0))
        self.assertEqual(sum(r["normalized_response_sha256"] is not None for r in rows(output / "normalization_audit.jsonl")), 5)
        self.assertEqual(verify(output)["files"], verify(self.root / "repeat")["files"])
        self.assertEqual({p: digest(p) for root in protected for p in root.rglob("*") if p.is_file()}, before)
        with self.assertRaisesRegex(ValueError, "NEW_OUTPUT_DIRECTORY_REQUIRED"):
            audit(**self.args, output_dir=output)

    def test_file_hash_mismatch_fails_before_publishing(self):
        with (self.source / NEW_FILES["B_v422"]).open("a", encoding="utf-8") as stream:
            stream.write("\n")
        output = self.root / "audit"
        with self.assertRaisesRegex(ValueError, "ARTIFACT_HASH_INVALID"):
            audit(**self.args, output_dir=output)
        self.assertFalse(output.exists())
