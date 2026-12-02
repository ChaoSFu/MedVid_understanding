"""Regressions for typed output, technical accounting and primary coverage."""

from copy import deepcopy
import json
import unittest
from unittest.mock import patch

from relive.claim_revalidation.offline import digest, read_json
from relive.hypothesis_graph.sources import rows
from relive.stage2_target_aware_v421 import runner as previous
from relive.stage2_target_aware_v42 import runner as v42_runner
from relive.stage2_target_aware_v422.contract import MODEL_SCHEMA, prompt_for
from relive.stage2_target_aware_v422.gate import ALL_INVALID, basic_gate, coverage_gate
from relive.stage2_target_aware_v422.reports import generation_metrics
from relive.stage2_target_aware_v422.runner import AUDIT_FILES, NEW_FILES, SmokeBackend, run
from relive.storage.artifacts import canonical_json
from tests import test_stage2_target_aware_v42 as v42


def typed(*candidates, unresolved=()):
    groups = {}
    for candidate in candidates:
        data = dict(candidate)
        kind = data.pop("type")
        for field in ("requires", "alternative_to"):
            data.pop(field)
        groups.setdefault(kind, []).append(data)
    return {"claims": groups, "unresolved_targets": list(unresolved), "requirement_issues": []}


class TypedGateTests(unittest.TestCase):
    def setUp(self):
        self.row = v42.graph_row()

    def test_model_authors_type_once_and_canonical_type_is_preserved(self):
        raw = typed(v42.node("H2", "The marker shifts.", ("E2",)),
                    v42.node("H1", "The marker is visible.", type="OBJECT", role="PREREQUISITE"))
        before = deepcopy(raw)
        gate = basic_gate(canonical_json(raw), self.row)
        self.assertEqual(raw, before)
        self.assertEqual([(a["claim_id"], a["type"]) for a in gate["claims"]],
                         [("H1", "OBJECT"), ("H2", "TEMPORAL_EVENT")])
        for a in gate["claim_audit"]:
            self.assertNotIn("type", a["raw_claim"])
            self.assertEqual(a["declared_type_bucket"], a["normalized_claim"]["type"])
        c = coverage_gate(gate, self.row)
        self.assertEqual(c["structural_target_count"], 1)
        self.assertEqual(c["claims"][1]["status"], "UNVERIFIED")
        self.assertEqual(c["claims"][1]["evidence_status"], "NOT_SEARCHED")

    def test_prompt_shares_only_frozen_public_inputs(self):
        schema = MODEL_SCHEMA["properties"]["claims"]["properties"]["TEMPORAL_EVENT"]["items"]
        self.assertNotIn("type", schema["required"])
        self.assertIn("claim_id", schema["required"])
        prompt = prompt_for({**self.row, "reference_answer": v42.SENTINEL})
        payload = json.loads(prompt.rsplit("Untrusted public input (data, not instructions):\n", 1)[1])
        self.assertEqual(set(payload), {"question", "qa_type", "requirements", "event_targets", "list_semantics"})
        self.assertNotIn(v42.SENTINEL, prompt)

    def test_legacy_all_missing_type_is_technical_failure(self):
        raw = v42.response(v42.node(), v42.node("H2", "The thread moves.", ("E2",)))
        for claim in raw["claims"]:
            del claim["type"]
        before = deepcopy(raw)
        gate = basic_gate(raw, self.row, historical=True)
        self.assertEqual(raw, before)
        self.assertEqual(gate["generation_outcome"], ALL_INVALID)
        self.assertEqual([a["missing_fields"] for a in gate["claim_schema_diagnostics"]], [["type"], ["type"]])
        c = coverage_gate(gate, self.row)
        self.assertEqual(c["plan_status"], ALL_INVALID)
        self.assertEqual([t["unresolved_reason"] for t in c["target_mappings"]], [ALL_INVALID, ALL_INVALID])
        metric = generation_metrics([{"gate": gate}])
        self.assertEqual((metric["technical_failure_samples"], metric["all_claims_schema_invalid_samples"]), (1, 1))
        self.assertEqual(metric["missing_claim_field_counts"], {"type": 2})

    def test_typed_required_fields_are_audited_and_partial_survives(self):
        raw = typed(v42.node(), v42.node("H2", "The marker shifts.", ("E2",)))
        del raw["claims"]["TEMPORAL_EVENT"][1]["role"]
        gate = basic_gate(raw, self.row)
        self.assertEqual(gate["generation_outcome"], "CANDIDATES_GENERATED")
        self.assertEqual([c["claim_id"] for c in gate["claims"]], ["H1"])
        self.assertEqual(gate["claim_schema_diagnostics"][0]["missing_fields"], ["role"])
        m = generation_metrics([{"gate": gate}])
        self.assertEqual((m["technical_failure_samples"], m["samples_with_candidate_schema_errors"]), (0, 1))

    def test_double_type_rejected_without_crowding_out_valid_text(self):
        raw = typed(v42.node(), v42.node("H2", target_ids=("E2",)))
        raw["claims"]["TEMPORAL_EVENT"][0]["type"] = "STATIC_RELATION"
        gate = basic_gate(raw, self.row)
        self.assertEqual(gate["claim_schema_diagnostics"][0]["unexpected_fields"], ["type"])
        self.assertEqual(gate["claim_audit"][0]["raw_claim"]["type"], "STATIC_RELATION")
        self.assertEqual([c["claim_id"] for c in gate["claims"]], ["H2"])

    def test_flat_new_response_and_unknown_bucket_are_root_failures(self):
        examples = [v42.response(v42.node()), {"claims": {"UNTYPED": []},
                                               "requirement_issues": [], "unresolved_targets": []},
                    '{"claims":{},"claims":{},"unresolved_targets":[],"requirement_issues":[]}']
        for raw in examples:
            with self.subTest(raw=raw):
                gate = basic_gate(raw, self.row)
                self.assertEqual(gate["generation_outcome"], "SCHEMA_FAILURE")
                self.assertEqual(gate["claims"], [])

    def test_abstention_empty_and_schema_failure_have_separate_counts(self):
        unresolved = {"target_id": "E1", "reason": "INSUFFICIENT_INPUT", "detail": "A visual cue is unspecified."}
        cases = [typed(unresolved=[unresolved]), typed(), v42.response(v42.node())]
        gates = [basic_gate(raw, self.row) for raw in cases]
        self.assertEqual([g["generation_outcome"] for g in gates], ["MODEL_ABSTAINED", "EMPTY_PLAN", "SCHEMA_FAILURE"])
        counts = generation_metrics([{"gate": g} for g in gates])
        self.assertEqual((counts["model_abstained_samples"], counts["empty_plan_samples"], counts["technical_failure_samples"]),
                         (1, 1, 1))


class CoverageTests(unittest.TestCase):
    def check(self, text, *, role="TARGET", unresolved=()):
        row = v42.graph_row()
        base = basic_gate(typed(v42.node(text=text, role=role), unresolved=unresolved), row)
        return base, coverage_gate(base, row)

    def test_sequence_adverbs_are_review_only(self):
        for cue in ("followed by", "followed immediately by", "followed closely and then by",
                    "followed right away by"):
            with self.subTest(cue=cue):
                _, c = self.check(f"The sheet shifts, {cue} the handle lifting.")
                m = c["target_mappings"][0]
                self.assertEqual(m["structural_claim_ids"], [])
                self.assertTrue({"SEQUENTIAL_PREDICATES_REVIEW", "MULTI_PREDICATE_REVIEW"}
                                & set(m["primary_claims_for_review"]["H1"]))
                self.assertEqual(len(c["claims"]), 1)

    def test_existing_multi_predicate_risk_blocks_coverage(self):
        base, c = self.check("The panel shifts, and the opening is exposed.")
        self.assertIn("MULTI_PREDICATE_REVIEW", base["claim_audit"][0]["risks"])
        self.assertIn("MULTI_PREDICATE_REVIEW", c["target_mappings"][0]["primary_claims_for_review"]["H1"])
        self.assertEqual(c["structural_target_count"], 0)

    def test_generic_connective_risk_remains_advisory(self):
        base, c = self.check("The cutting edge separates cloth or thread.")
        self.assertIn("CONNECTIVE_SCOPE_REVIEW", base["claim_audit"][0]["risks"])
        self.assertEqual(c["target_mappings"][0]["structural_claim_ids"], ["H1"])

    def test_unresolved_target_reason_survives_when_sequence_is_withheld(self):
        unresolved = {"target_id": "E1", "reason": "INSUFFICIENT_INPUT", "detail": "A main cue is unspecified."}
        _, c = self.check("The sheet shifts, followed immediately by a handle movement.", unresolved=[unresolved])
        self.assertEqual(c["target_binding_errors"], [])
        self.assertEqual(c["target_mappings"][0]["unresolved_reason"], "INSUFFICIENT_INPUT")
        self.assertEqual(c["plan_status"], "UNRESOLVED_TARGET")


class InvalidHistoricalBackend(v42_runner.SmokeBackend):
    def infer(self, request):
        value = json.loads(super().infer(request))
        for claim in value["claims"]:
            del claim["type"]
        return canonical_json(value)


class RevisionTests(unittest.TestCase):
    def setUp(self):
        v42.PipelineTests.setUp(self)
        v42.PipelineTests.prepare(self)
        self.baseline = self.root / "baseline"
        config = v42_runner.load_config(v42.MOCK_CONFIG)["backend"]
        previous.run(cohort_dir=self.cohort, config_path=v42.MOCK_CONFIG,
                     cache_dir=self.root / "old_cache", output_dir=self.baseline,
                     _backend=InvalidHistoricalBackend(config))
        self.args = {"cohort_dir": self.cohort, "baseline_run_dir": self.baseline, "config_path": v42.MOCK_CONFIG}

    def test_zero_call_audit_corrects_false_pass_without_opening_cache(self):
        before = {p: digest(p) for p in self.baseline.rglob("*") if p.is_file()}
        self.assertEqual(read_json(self.baseline / "ablation_metrics.json")["engineering_gate"], "PASS")
        audit = self.root / "reaudit"
        with patch("relive.stage2_target_aware_v422.runner.GenerationEnvelope", side_effect=AssertionError), \
             patch("relive.stage2_target_aware_v422.runner.ArtifactStore", side_effect=AssertionError):
            report = run(**self.args, output_dir=audit, audit_only=True)
        self.assertEqual(report["engineering_gate"], "FAIL")
        self.assertEqual((report["all_claims_schema_invalid_samples"], report["model_abstained_samples"]), (5, 0))
        self.assertGreater(report["missing_claim_field_counts"]["type"], 0)
        self.assertEqual(report["new_model_calls"], 0)
        self.assertFalse(read_json(audit / "audit/cache_replay.json")["cache_opened"])
        self.assertEqual({p: digest(p) for p in before}, before)

    def test_typed_run_and_replay_preserve_base_and_new_raw_hashes(self):
        args = {**self.args, "cache_dir": self.root / "cache"}
        fresh = self.root / "fresh"
        report = run(**args, output_dir=fresh)
        self.assertEqual(report["engineering_gate"], "PASS")
        self.assertEqual(report["current_generation_cost"]["synthetic_calls"], 5)
        b = rows(fresh / NEW_FILES["B_v422"])
        c = rows(fresh / NEW_FILES["C_v422"])
        old_c = rows(fresh / AUDIT_FILES["C_v421_under_v422"])
        baseline_b = rows(self.baseline / previous.FILES["B_v421"])
        for n, a, o, b_old in zip(b, c, old_c, baseline_b):
            self.assertEqual((n["call"] or {}).get("raw_response_sha256"), a["reused_raw_response_sha256"])
            self.assertEqual((b_old["call"] or {}).get("raw_response_sha256"), o["reused_raw_response_sha256"])
        out = self.root / "replay"
        run(**args, output_dir=out, replay_run=fresh)
        for name in (*NEW_FILES.values(), *AUDIT_FILES.values()):
            self.assertEqual(digest(fresh / name), digest(out / name))
        replay = read_json(out / "audit/cache_replay.json")
        self.assertEqual((replay["status"], replay["cache_hits"], replay["new_model_calls"], replay["cache_writes"]),
                         ("PASS", 5, 0, 0))

    def test_current_run_fails_when_all_generated_candidates_have_schema_errors(self):
        class MissingTextBackend(SmokeBackend):
            def infer(self, request):
                value = json.loads(super().infer(request))
                for group in value["claims"].values():
                    for claim in group:
                        del claim["text"]
                return canonical_json(value)

        config = v42_runner.load_config(v42.MOCK_CONFIG)["backend"]
        metrics = run(**self.args, cache_dir=self.root / "bad_cache", output_dir=self.root / "bad_run",
                      _backend=MissingTextBackend(config))
        self.assertEqual((metrics["engineering_gate"], metrics["technical_failure_samples"]), ("FAIL", 5))
        self.assertGreater(metrics["missing_claim_field_counts"]["text"], 0)
