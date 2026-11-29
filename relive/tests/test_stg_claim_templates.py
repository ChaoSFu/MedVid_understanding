"""Regressions for question timing, minimal STG hypotheses, and legacy slot isolation."""
from pathlib import Path
import unittest

from relive.hypothesis_graph.sources import rows
from relive.stg_claim_bank_v41.contract import SAME_INSTANCE, VISIBLE
from relive.stg_claim_bank_v41.gate import validate
from relive.stg_claim_bank_v41.scope import scope_from_question


TRACK = "Track the Own hands left from 8.0 to 40.0 seconds, predicting its location every 8 seconds."
LOCALIZE = "List the positions of the forceps between 0 and 8 seconds, sampled every 8 seconds."
R1 = {"requirement_id": "R1", "importance": "REQUIRED"}


def public(question=TRACK):
    return {"question": question, "qa_type": "stg", "requirements": [R1]}


def plan(*claims, slots=()):
    return {"plan_status": "PLANNED", "claims": list(claims), "unresolved_slots": list(slots)}


def typed(claim_id="H1", predicate=VISIBLE, requirements=("R1",)):
    return {"claim_id": claim_id, "predicate": predicate, "requirement_ids": list(requirements)}


def historical(claim_id, text, **extra):
    return {"claim_id": claim_id, "text": text, "type": "OBJECT", "role": "TARGET",
            "requirement_ids": ["R1"], "requires": [], "alternative_to": [], **extra}


class QueryScopeTests(unittest.TestCase):
    def test_five_question_forms_and_exact_targets(self):
        examples = [
            (TRACK, "Own hands left", "TRACK", [8, 16, 24, 32, 40]),
            (LOCALIZE, "forceps", "POSITIONS", [0, 8]),
            ("Give the bounding boxes for the scissors at every 4 seconds between 146.0 and 154.0 seconds.",
             "scissors", "BOXES_BETWEEN", [146, 150, 154]),
            ("What are the bounding boxes of the hook sampled every 4 seconds from 127.0 to 135.0 seconds?",
             "hook", "BOXES_FROM", [127, 131, 135]),
            ("Between 18 seconds and 23 seconds, where is the specimen-bag every 4 seconds?",
             "specimen-bag", "WHERE_IS", [18, 22]),
        ]
        for question, target, pattern, times in examples:
            with self.subTest(pattern=pattern):
                scope = scope_from_question("<video>\nContext: 30 seconds of operating footage. " + question)
                self.assertEqual(scope["question_quote"], question)
                self.assertEqual(scope["target_label"], target)
                self.assertEqual(scope["request_pattern"], pattern)
                self.assertEqual(scope["query_times_seconds"], times)
                self.assertEqual(scope["frame_binding"], "UNBOUND")

    def test_decimal_grid_keeps_only_aligned_endpoints_and_literal_multicomponent_label(self):
        sample = "Track the Suture, Suture Needle from 0.1 to 0.35 seconds, predicting its location every 0.1 seconds."
        scope = scope_from_question(sample)
        self.assertEqual(scope["target_label"], "Suture, Suture Needle")
        self.assertEqual(scope["query_times_seconds"], [0.1, 0.2, 0.3])

    def test_unknown_ambiguous_and_invalid_queries_leave_scope_unbound(self):
        ambiguous_target = "Track the forceps from 0 to 8 seconds and the knife from 0 to 8 seconds, predicting its location every 8 seconds."
        for question, reason in [
            ("Where is the forceps?", "UNRECOGNIZED_STG_REQUEST"),
            (LOCALIZE + " " + TRACK, "AMBIGUOUS_STG_REQUEST"),
            (ambiguous_target, "AMBIGUOUS_STG_TARGET"),
            (LOCALIZE.replace("every 8", "every 0"), "INVALID_STG_QUERY_GRID"),
            (LOCALIZE.replace("between 0 and 8", "between 8 and 0"), "INVALID_STG_QUERY_GRID"),
        ]:
            with self.subTest(reason=reason):
                scope = scope_from_question(question)
                self.assertEqual(scope["status"], "UNRESOLVED")
                self.assertEqual(scope["reason"], reason)
                self.assertEqual(scope["query_times_seconds"], [])

    def test_uploaded_stg_cohort_has_no_unresolved_question_scope(self):
        root = Path(__file__).resolve().parents[2]
        source = root / "data_json/medvidu_task_subsets_trainval_v1/stg_v41_inputs/runtime_manifest.jsonl"
        public_rows = rows(source)
        self.assertEqual(len(public_rows), 780)
        self.assertEqual(len({row["dataset_name"] for row in public_rows[:15]}), 3)
        self.assertEqual(len({scope_from_question(row["question"])["request_pattern"]
                              for row in public_rows[:15]}), 5)
        for row in public_rows:
            scope = scope_from_question(row["question"])
            self.assertEqual(scope["status"], "QUESTION_BOUND", msg=row["sample_key"])
            self.assertIn(scope["target_label"], row["question"])
            self.assertTrue(scope["query_times_seconds"])


class GateTests(unittest.TestCase):
    def test_typed_visibility_occurs_once_and_association_uses_only_public_grid(self):
        gate = validate(plan(typed(), typed("H2", SAME_INSTANCE)), public())
        self.assertEqual([item["predicate"] for item in gate["claims"]], [VISIBLE, SAME_INSTANCE])
        duplicate = validate(plan(typed(), typed("H2")), public())
        self.assertEqual(len(duplicate["claims"]), 1)
        self.assertIn("DUPLICATE_STG_TEMPLATE", duplicate["claim_audit"][1]["errors"])
        visibility, association = gate["claims"]
        self.assertEqual(visibility["text"], 'The target "Own hands left" is visible at time t.')
        self.assertEqual(association["query_binding"]["parameters"], ["t_i", "t_j"])
        for candidate in gate["claims"]:
            self.assertEqual(candidate["query_binding"]["eligible_query_times_seconds"], [8, 16, 24, 32, 40])
            self.assertEqual(candidate["query_binding"]["frame_binding"], "UNBOUND")
            self.assertEqual((candidate["status"], candidate["evidence_status"]), ("UNVERIFIED", "NOT_SEARCHED"))

    def test_same_instance_is_optional_and_only_for_tracking_multiple_times(self):
        for question in [LOCALIZE, TRACK.replace("to 40.0", "to 8.0")]:
            with self.subTest(question=question):
                gate = validate(plan(typed(), typed("H2", SAME_INSTANCE)), public(question))
                self.assertEqual(len(gate["claims"]), 1)
                self.assertIn("STG_INSTANCE_ASSOCIATION_OUT_OF_SCOPE", gate["claim_audit"][1]["errors"])
        gate = validate(plan(typed("H1", SAME_INSTANCE)), public())
        self.assertEqual(gate["claims"], [])
        self.assertIn("STG_VISIBILITY_TEMPLATE_REQUIRED", gate["claim_audit"][0]["errors"])

    def test_illegal_numeric_slot_is_local_to_slot(self):
        gate = validate(plan(typed(), slots=[{
            "slot_id": "S1", "purpose": "Seek at 0, 4, and 8 seconds", "status": "UNBOUND",
        }]), public(LOCALIZE))
        self.assertEqual(gate["root_errors"], [])
        self.assertEqual(len(gate["claims"]), 1)
        self.assertEqual(gate["unresolved_slots"], [])
        self.assertEqual(gate["slot_audit"][0]["state"], "REJECTED")

    def test_fresh_candidates_cannot_supply_action_laterality_or_execution_values(self):
        invalid = [
            typed("H2", "CUTTING_ACTION"),
            {**typed("H3"), "timestamp": 4, "bbox": [0, 0, 1, 1]},
            {**typed("H4"), "target": "forceps"},
            typed("H5", requirements=("R404",)),
        ]
        for candidate in invalid:
            with self.subTest(candidate=candidate):
                gate = validate(plan(typed(), candidate), public())
                self.assertEqual(gate["root_errors"], [])
                self.assertEqual([item["claim_id"] for item in gate["claims"]], ["H1"])
                self.assertEqual(gate["claim_audit"][1]["state"], "REJECTED")

    def test_malformed_graph_still_blocks_all_claims(self):
        for raw in [
            "\x60" * 3 + "json\n{}\n" + "\x60" * 3,
            '{"plan_status":"PLANNED","plan_status":"UNABLE_TO_PLAN","claims":[],"unresolved_slots":[]}',
            {**plan(typed()), "unresolved_slots": {}},
            {**plan(typed()), "plan_status": "UNABLE_TO_PLAN"},
        ]:
            with self.subTest(raw=raw):
                gate = validate(raw, public())
                self.assertEqual(gate["claims"], [])
                self.assertTrue(gate["root_errors"])

    def test_historical_question_times_merge_without_adding_unmentioned_times(self):
        payload = plan(
            historical("H1", "The 'Own hands left' object is visible in the egocentric field at time t=8.0s."),
            historical("H2", "The Own hands left is visible at time t=16.0s."),
            historical("H3", "The Own hands left is visible at 12 seconds."),
            historical("H4", "The Own hands right is visible at time t."),
            historical("H5", "The Own hands left is cutting tissue at time t.", type="TEMPORAL_EVENT"),
            slots=[{"slot_id": "S1", "purpose": "Seek at 8, 12, and 16 seconds.", "status": "UNBOUND"}],
        )
        payload["requirement_issues"] = []
        gate = validate(payload, public(), legacy=True)
        self.assertEqual(gate["root_errors"], [])
        self.assertEqual(len(gate["claims"]), 1)
        template = gate["claims"][0]
        self.assertEqual(template["source_claim_ids"], ["H1", "H2"])
        self.assertEqual(template["query_binding"]["eligible_query_times_seconds"], [8, 16])
        self.assertEqual(gate["claim_audit"][1]["state"], "MERGED_INTO_STG_TEMPLATE")
        self.assertIn("STG_QUERY_TIME_NOT_REQUESTED", gate["claim_audit"][2]["errors"])
        self.assertIn("STG_TARGET_LABEL_MISMATCH", gate["claim_audit"][3]["errors"])
        self.assertIn("LEGACY_NOT_AN_STG_VISIBILITY_TEMPLATE", gate["claim_audit"][4]["errors"])
        self.assertIn("LEGACY_SLOT_NUMERIC_BINDING_QUARANTINED", gate["slot_audit"][0]["errors"])

    def test_legacy_does_not_delete_declared_dependencies_or_broaden_target(self):
        payload = plan(
            historical("H1", "The surgeon's hands are visible at time t."),
            historical("H2", "The Own hands left is visible at time t.", requires=["H1"]),
        )
        payload["requirement_issues"] = []
        gate = validate(payload, public(), legacy=True)
        self.assertEqual(gate["claims"], [])
        self.assertIn("STG_TARGET_LABEL_MISMATCH", gate["claim_audit"][0]["errors"])
        self.assertIn("LEGACY_DEPENDENCIES_REQUIRE_REVIEW", gate["claim_audit"][1]["errors"])


if __name__ == "__main__":
    unittest.main()
