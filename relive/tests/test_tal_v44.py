"""Verify the two isolated factors, inherited output contract, and paired review."""

import json
import unittest

from relive.storage.artifacts import canonical_json, stable_hash
from relive.tal_v43.contract import BOUNDARY
from relive.tal_v43_mc.contract import request as old_request
from relive.tal_v43_mc.review import CLAIM_FLAGS, _queues
from relive.tal_v44.contract import ARMS, PROMPTS, VARIANTS, protocol, request
from relive.tal_v44.experiment import _result, _selected
from relive.tal_v44.review import FAILURE_FIELDS, _assigned, _compare, _summary_units


def public_row():
    question = "When does the marker turn during the fixture exercise?"
    requirements = [{"requirement_id": "R1", "description": "Track the marker orientation.", "type": "ACTION",
                     "evidence_type": "TEMPORAL", "importance": "REQUIRED"}]
    return {"question": question, "target_id": "E1", "target_action": "turn marker", "sample_key": "synthetic-fixture",
            "diagnostic_sample": True, "source_record_index": 17, "question_sha256": stable_hash(question),
            "requirements": requirements, "requirements_sha256": stable_hash(requirements), "requirements_source": "PLAIN",
            "upstream_requirement_card_ids": {}}


def raw_call():
    text = canonical_json({"claims": [{"predicate": "The marker rotates relative to the surface."},
                                     {"predicate": "The target action occurs twice."},
                                     {"predicate": "The marker orientation changes between views."}]})
    return {"generation_metadata": {"finish_reason": "EOS_TOKEN"}, "raw_response": text,
            "execution_status": "OK", "failure_reason": None, "raw_response_sha256": stable_hash(text), "prompt_sha256": "test"}


class TAL44Tests(unittest.TestCase):
    def test_only_the_intended_prompt_blocks_differ(self):
        row = {**public_row(), "gt_answer": "SECRET_FIXTURE", "retrieval": {"provided_cards": ["SECRET_FIXTURE"]}}
        expected = old_request(row, "MC2", {})["planning_binding"]["model_input_sha256"]
        base_input = old_request(row, "MC2", {})["prompt"].split(BOUNDARY, 1)[1]
        for arm, factors in VARIANTS.items():
            result = request(row, arm, {})
            prompt, payload = result["prompt"].split(BOUNDARY, 1)
            self.assertEqual(payload, base_input)
            self.assertEqual(set(json.loads(payload)), {"target_action", "question", "requirements"})
            self.assertEqual(result["planning_binding"]["model_input_sha256"], expected)
            self.assertEqual(result["image_paths"], [])
            self.assertNotIn("SECRET_FIXTURE", prompt)
            for name, path in PROMPTS.items():
                self.assertEqual(path.read_text().strip() in prompt, name in factors)
        self.assertFalse(protocol()["stage2_direct_rag"])
        self.assertEqual(protocol()["attempts_per_arm_target"], 1)

    def test_parser_keeps_all_raw_candidates_with_the_original_structural_gate(self):
        parsed = _result(public_row(), "SG2", raw_call())
        self.assertEqual([c["claim_id"] for c in parsed["claims"]], ["E1_C01", "E1_C03"])
        self.assertEqual(len(parsed["candidates"]), 3)
        self.assertTrue(all(c["status"] == "UNVERIFIED" for c in parsed["candidates"]))
        self.assertEqual(parsed["generation_provenance"]["tal44_prompt_factors"], ["atomic_refinement"])

    def test_smoke_selection_retains_bound_input_rows(self):
        sample = [{"sample_key": f"fixture{i}"} for i in range(5)]
        manifest = {"smoke_keys": ["fixture0", "fixture3", "fixture4"]}
        self.assertEqual(_selected(manifest, sample, "smoke3"), [sample[i] for i in (0, 3, 4)])
        self.assertEqual(_selected(manifest, sample, "tal30"), sample)

    def test_blind_metrics_separate_candidate_and_target_scores(self):
        row = public_row()
        results = [{**_result(row, "SG1", raw_call()), "arm": arm} for arm in ARMS]
        claims, targets, keys = _queues([row], results, "test-only-salt")
        self.assertTrue(all("arm" not in r for r in (*claims.values(), *targets.values())))
        annotations = {rid: {**dict.fromkeys(CLAIM_FLAGS, "NO"), "independently_testable": "YES",
                             "independent_evidence_value": "YES"} for rid in claims}
        ratings = {rid: {"semantic_usability": "USABLE", "visual_semantic_coverage": "2" if keys[rid]["arm"] == "SG3" else "1"}
                   for rid in targets}
        diagnostics = {rid: {FAILURE_FIELDS[0]: "UNCERTAIN", FAILURE_FIELDS[1]: "NO"} for rid in targets}
        claim_index, target_index = _assigned(keys, annotations, ratings, diagnostics)
        cases, comparisons, interaction = _compare(_summary_units(results, claim_index, target_index), [row["sample_key"]])
        self.assertEqual(len(cases), 6)
        self.assertEqual(comparisons["SG3-MC2"]["target_level"]["independent_useful_claims_per_target"]["delta"], 0)
        self.assertEqual(comparisons["SG3-MC2"]["target_level"][FAILURE_FIELDS[0]]["n_target_pairs"], 0)
        self.assertEqual(interaction["visual_semantic_coverage"]["delta"], 1)

    def test_empty_result_needs_target_review_before_contributing_semantic_zero(self):
        row = public_row()
        abstention = canonical_json({"claims": [], "abstention_reason": "The target does not identify a specific action."})
        invalid = "{"
        empty = {"SG1": abstention, "SG3": invalid}
        results = []
        for arm in ARMS:
            text = empty.get(arm, raw_call()["raw_response"])
            call = {**raw_call(), "raw_response": text, "raw_response_sha256": stable_hash(text)}
            results.append({**_result(row, "SG1", call), "arm": arm})
        key = row["sample_key"]
        metric = "independent_useful_claims_per_target"
        pending = _summary_units(results, {}, {})
        self.assertEqual([pending[(key, a)]["row"]["status"] for a in empty], ["MODEL_ABSTAINED", "INVALID_OUTPUT"])
        self.assertTrue(all(pending[(key, a)]["scores"][metric] is None for a in empty))
        self.assertTrue(all(pending[(key, a)]["scores"]["claims_per_target"] == 0 for a in empty))
        _, pairs, _ = _compare(pending, [key])
        self.assertEqual(pairs["SG3-SG1"]["target_level"][metric], {"n_target_pairs": 0, "delta": None, "ci95": None})
        reviews = {(key, a): {"semantic_usability": "UNUSABLE", "visual_semantic_coverage": "0", "discriminability": "0"}
                   for a in empty}
        scored = _summary_units(results, {}, reviews)
        self.assertTrue(all(scored[(key, a)]["scores"][metric] == 0 for a in empty))
