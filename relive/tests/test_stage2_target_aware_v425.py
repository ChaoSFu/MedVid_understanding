"""Prospective prompt, narrowly audited gate, limited retry and paired replay."""

from hashlib import sha256
import json
from pathlib import Path
import unittest

from relive.claim_revalidation.offline import digest, read_json, write
from relive.hypothesis_graph.sources import rows
from relive.stage2_target_aware_v42.sources import TASKS, freeze
from relive.stage2_target_aware_v422.gate import basic_gate, coverage_gate
from relive.stage2_target_aware_v424.fixtures import MockAdapter
from relive.stage2_target_aware_v424.grammar import Stage2Grammar
from relive.stage2_target_aware_v425.contract import PUBLIC_BOUNDARY, prompt_for
from relive.stage2_target_aware_v425.gate import (
    apply_stable_hold_fix, merge_retry, retry_scope_errors, retry_targets, target_view,
)
from relive.stage2_target_aware_v425.inputs import _direct_context, prepare
from relive.stage2_target_aware_v425.report import evaluate, smoke_check
from relive.stage2_target_aware_v425.runner import execute
from relive.storage.artifacts import canonical_json

from tests import test_stage2_target_aware_v42 as fixtures
from tests import test_stage2_target_aware_v423_batch as batch_fixtures

CONTEXT = {"requirements_source": "RAG", "requirement_card_ids": {"R1": ["src-one"]}, "direct": None}


def typed_claim(text, event_id="E1", claim_id="H1"):
    return {"text": text, "target_ids": [event_id], "claim_id": claim_id, "role": "TARGET", "requirement_ids": ["R1"]}


def plan(*claims, unresolved=()):
    return {"claims": {"TEMPORAL_EVENT": list(claims)}, "requirement_issues": [], "unresolved_targets": list(unresolved)}


def gate_for(row, output):
    return coverage_gate(basic_gate(canonical_json(output), row), row)


class GateTests(unittest.TestCase):
    def test_real_stable_hold_cue_passes_only_the_narrow_correction(self):
        row = fixtures.graph_row("Find all occurrences of [stabilize flap with forceps, lift flap with forceps].")
        text = "The forceps hold the flap in a fixed position relative to the underlying tissue without significant displacement."
        gate = gate_for(row, plan(typed_claim(text)))
        self.assertEqual(gate["target_mappings"][0]["primary_claims_for_review"], {"H1": ["UNREQUESTED_EXCLUSION_REVIEW"]})
        self.assertEqual(apply_stable_hold_fix(gate), [{
            "event_id": "E1", "claim_id": "H1", "removed_blocker": "UNREQUESTED_EXCLUSION_REVIEW"}])
        self.assertEqual(gate["target_mappings"][0]["structural_claim_ids"], ["H1"])
        self.assertEqual(gate["claims"][0]["status"], "UNVERIFIED")
        self.assertEqual(gate["plan_status"], "INCOMPLETE_TARGET_COVERAGE")
        for event_id, negative in [("E2", text), ("E1", text.replace("significant displacement", "knife contact")),
                                   ("E1", text.replace("without significant displacement", "and moves it without significant displacement"))]:
            with self.subTest(event_id=event_id, negative=negative):
                other = gate_for(row, plan(typed_claim(negative, event_id)))
                self.assertEqual(apply_stable_hold_fix(other), [])
                self.assertFalse(other["target_mappings"][int(event_id[1:]) - 1]["structural_claim_ids"])

    def test_observed_facts_and_shared_auxiliary_claims_are_excluded_from_export(self):
        row = fixtures.graph_row()
        shared = {**typed_claim("The thread loop closes.", claim_id="H2"), "role": "PREREQUISITE",
                  "target_ids": ["E1", "E2"]}
        gate = gate_for(row, plan(typed_claim("In this video, the instrument separates tissue."), shared))
        view = target_view(row, gate, CONTEXT)
        self.assertEqual(view["E1"]["claims"], [])
        self.assertEqual(view["E1"]["protocol_issues"]["H1"], ["EXPLICIT_VIDEO_OBSERVATION_CLAIM"])
        self.assertEqual(view["E2"]["protocol_issues"]["H2"], ["EVENT_SCOPE_NOT_SINGLE_VALID_TARGET"])

    def test_retry_preserves_covered_targets_and_genuine_abstention(self):
        row = fixtures.graph_row()
        initial = plan(typed_claim("The instrument separates tissue."))
        initial["unresolved_targets"] = [{"target_id": "E2", "reason": "INSUFFICIENT_INPUT",
                                          "detail": "The movable interface is unspecified."}]
        self.assertEqual(retry_targets(row, target_view(row, gate_for(row, initial), CONTEXT)), {})
        initial["unresolved_targets"][0]["detail"] = "No video frames were provided."
        first = target_view(row, gate_for(row, initial), CONTEXT)
        requested = retry_targets(row, first)
        self.assertEqual(set(requested), {"E2"})
        self.assertEqual(requested["E2"]["previous_limitation"]["detail"], "No video frames were provided.")
        duplicated = gate_for(row, plan(typed_claim("The instrument separates tissue.", event_id="E2")))
        final, errors = merge_retry(first, target_view(row, duplicated, CONTEXT), requested, [])
        self.assertEqual(final["E2"]["effective_attempt"], "initial")
        self.assertEqual(errors, {"E2": "DUPLICATE_WITH_INITIAL_PLAN"})
        foreign = basic_gate(plan(typed_claim("The loop constricts around the material.")), row)
        self.assertEqual(retry_scope_errors(foreign, requested), ["RETRY_OUTSIDE_REQUESTED_EVENT_SCOPE"])

    def test_prompt_uses_public_projection_and_preserves_original_retry_id(self):
        row = fixtures.graph_row() | {k: fixtures.SENTINEL for k in
                                     ("answer", "video", "struc_info", "bbox", "gt_temporal_span", "RC_info")}
        for arm in ("E2", "E3", "E4", "E5"):
            text = prompt_for(row, arm)
            self.assertNotIn(fixtures.SENTINEL, text)
            self.assertNotIn("You have not seen the video", text)
            self.assertIn("UNVERIFIED", text)
        self.assertEqual(prompt_for(row, "E3"), prompt_for(row, "E4"))
        self.assertEqual(prompt_for(row, "E3"), prompt_for(row, "E5"))
        retry = prompt_for(row, "E5", retry={"E2": {"previous_limitation": "No nearby cue specified."}})
        payload = json.loads(retry.rsplit(PUBLIC_BOUNDARY, 1)[1])
        self.assertEqual([t["event_id"] for t in payload["event_targets"]], ["E2"])
        self.assertNotIn("medical_knowledge_context", payload)
        self.assertEqual(Stage2Grammar().prefix_state(canonical_json(plan())).status, "COMPLETE")

    def test_direct_knowledge_is_an_event_bound_prior_and_drops_non_public_fields(self):
        class Retriever:
            def retrieve(self, event_label, qa_type):
                card = {"chunk_id": event_label, "entity_name": event_label, "text": "Named prior.",
                        "source_refs": [], "GT_ANSWER": fixtures.SENTINEL}
                unrelated = {"chunk_id": "irrelevant", "entity_name": "Unrelated name", "text": "Unrelated prior."}
                return {"provided_cards": [card, unrelated], "query_terms": [event_label],
                        "selected": [{"chunk_id": event_label, "matched_terms": [event_label]},
                                     {"chunk_id": "irrelevant", "matched_terms": ["generic"]}]}

        row = fixtures.graph_row()
        context = _direct_context(Retriever(), row, {"top_k": 4, "context_bytes": 6000})
        self.assertEqual(context["candidate_card_ids_by_event"], {"E1": ["cutting"], "E2": ["tying"]})
        prompt = prompt_for(row, "E3", knowledge=context)
        self.assertIn("medical_knowledge_context", prompt)
        self.assertNotIn(fixtures.SENTINEL, prompt)


class SelectiveBackend(MockAdapter):
    """Deliberately miss E2 on one synthetic Dense example."""

    def infer_with_token_constraint(self, request, constraint):
        public = json.loads(request["prompt"].rsplit(PUBLIC_BOUNDARY, 1)[1])
        assert not request["image_paths"] and not request["frame_ids"]
        assert fixtures.SENTINEL not in request["prompt"]
        self.calls += 1
        value = {}
        for event in public["event_targets"]:
            tid = event["event_id"]
            if "Fixture 2790." in public["question"] and tid == "E2" and "prior_planning_failures" not in public:
                continue
            cue = ("The instrument separates tissue." if tid == "E1" else "The thread loop narrows around the material.")
            value[tid] = typed_claim(cue, tid, "H" + tid[1:])
        raw = canonical_json(plan(*value.values()))
        grammar = constraint.grammar
        return {"raw_response": raw,
                "generation_metadata": {"finish_reason": "EOS_TOKEN", "reached_max_new_tokens": False},
                "constraint_metadata": {"binding": {"grammar_spec_sha256": grammar.spec_sha256}, "execution": {
                    "grammar_spec_sha256": grammar.spec_sha256, "constraint_failure": None,
                    "final_prefix_status": grammar.prefix_state(raw).status,
                    "generated_text_sha256": sha256(raw.encode("utf-8")).hexdigest()}},
                "synthetic_test": True}


class RunTests(unittest.TestCase):
    def test_smoke_runs_paired_replays_review_and_input_integrity(self):
        from relive.config import load_config

        root, inputs = batch_fixtures.BatchTests.make_sources(self, dict.fromkeys(TASKS, 6))
        cohort = root / "smoke6"
        freeze(**inputs, cohort="smoke6", output_dir=cohort)
        exp, cache = root / "experiment", root / "cache"
        prepared = prepare(cohort_dir=cohort, output_dir=exp)
        self.assertEqual((prepared["sample_count"], prepared["new_model_calls"]), (6, 0))
        arm_dirs, replay_dirs = {}, {}
        config = load_config(fixtures.MOCK_CONFIG)["backend"]
        for arm in ("E2", "E3", "E4", "E5"):
            arm_dirs[arm], replay_dirs[arm] = root / arm, root / ("replay_" + arm)
            common = {"experiment_dir": exp, "arm": arm, "config_path": fixtures.MOCK_CONFIG, "cache_dir": cache,
                      "parent_run": arm_dirs["E3"] if arm in ("E4", "E5") else None}
            original = execute(**common, output_dir=arm_dirs[arm],
                               _backend=None if arm == "E4" else SelectiveBackend(config))
            if arm == "E4":
                self.assertEqual((original["synthetic_backend_calls"], original["cache_writes"]), (0, 0))
            if arm == "E5":
                self.assertEqual((original["retried_targets"], original["recovered_targets"]), (1, 1))
                self.assertEqual(original["retry_cost"]["synthetic_calls"], 1)
                retry = rows(arm_dirs[arm] / "retry_results.jsonl")[0]
                self.assertEqual(set(retry["requested_targets"]), {"E2"})
            replay = execute(**common, output_dir=replay_dirs[arm], replay_of=arm_dirs[arm])
            self.assertEqual((replay["exact_replay"], replay["new_model_calls"], replay["cache_writes"]), ("PASS", 0, 0))
        disabled = execute(experiment_dir=exp, arm="E5", config_path=fixtures.MOCK_CONFIG, cache_dir=cache,
                           parent_run=arm_dirs["E3"], output_dir=root / "E5_disabled", no_retry=True)
        self.assertEqual((disabled["retried_targets"], disabled["recovered_targets"], disabled["synthetic_backend_calls"]),
                         (0, 0, 0))
        self.assertEqual(digest(arm_dirs["E3"] / "initial_results.jsonl"), digest(arm_dirs["E4"] / "initial_results.jsonl"))
        self.assertEqual(digest(arm_dirs["E3"] / "initial_results.jsonl"), digest(arm_dirs["E5"] / "initial_results.jsonl"))
        smoke = smoke_check(experiment_dir=exp, arm_dirs=arm_dirs, replay_dirs=replay_dirs)
        self.assertTrue(smoke["synthetic_test"])
        self.assertEqual(smoke["status"], "PASS")
        review = rows(exp / "target_adjudication_template.jsonl")
        review[0]["reviewer_id"] = "test-reviewer"
        review[0]["expected_targets"] = [
            {"label": review[0]["extracted_targets"][0]["label"], "planable": True},
            {"label": "extra publicly adjudicated target", "planable": False}]
        write(root / "adjudication.jsonl", review, jsonl=True)
        report_dir = root / "report"
        summary = evaluate(experiment_dir=exp, arm_dirs=arm_dirs, replay_dirs=replay_dirs, output_dir=report_dir,
                           target_adjudication=root / "adjudication.jsonl")
        self.assertTrue(summary["synthetic_test"])
        self.assertEqual(summary["paired"]["E4_to_E5"]["counts"]["RECOVERED"], 1)
        self.assertEqual(summary["arms"]["E2"]["overall"]["target_extraction_recall"]["rate"], 0.5)
        blind = (report_dir / "v4_2_5_claim_quality_review.csv").read_text(encoding="utf-8")
        header = blind.splitlines()[0].split(",")
        self.assertNotIn("arm", header)
        self.assertNotIn(fixtures.SENTINEL, blind)
        self.assertEqual(read_json(report_dir / "v4_2_5_metrics.json"), summary)
        with self.assertRaisesRegex(ValueError, "NEW_OUTPUT_DIRECTORY_REQUIRED"):
            evaluate(experiment_dir=exp, arm_dirs=arm_dirs, replay_dirs=replay_dirs, output_dir=report_dir)
