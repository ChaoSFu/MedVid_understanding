"""TAL-only projection, minimal structural admission, and exact replay."""

import csv
from copy import deepcopy
import json
import unittest

from relive.backends.base import Backend
from relive.claim_revalidation.offline import digest
from relive.config import load_config
from relive.hypothesis_graph.sources import rows
from relive.stage2_target_aware_v42.sources import TASKS, freeze
from relive.tal_v43.contract import ARMS, BOUNDARY, _parse, explain, model_input, request
from relive.tal_v43.inputs import _medical_context, prepare
from relive.tal_v43.report import DIMENSIONS, REVIEW, _smoke_decision, evaluate
from relive.tal_v43.runner import RAW, TARGETS, execute
from relive.storage.artifacts import canonical_json

from tests.test_stage2_target_aware_v42 import MOCK_CONFIG, SENTINEL
from tests import test_stage2_target_aware_v423_batch as batch_fixtures


class ContractTests(unittest.TestCase):
    def test_minimal_json_and_natural_language_share_prompt_core(self):
        row = {"target_action": "Rotate the marker", "sample_key": "fixture", "target_id": "E1",
               "question": "When does the marker rotate?",
               "requirements": [{"description": "Track the marker orientation.", "importance": "REQUIRED",
                                 "forbidden": SENTINEL}],
               "retrieval": {"provided_cards": [{"entity_name": "Rotation", "text": "Orientation may change.",
                                                  "visual_guidance": [], "source_private": SENTINEL}]},
               **dict.fromkeys(("video", "frame_paths", "gt_interval", "gt_bbox", "answer", "GT_CAPTION"), SENTINEL)}
        expected = [
            {"target_action"}, {"target_action"}, {"target_action", "question"},
            {"target_action", "question", "requirements"}, {"target_action", "question", "medical_knowledge"},
            {"target_action", "question", "requirements", "medical_knowledge"},
        ]
        cores = set()
        for arm, keys in zip(ARMS, expected):
            payload = request(row, arm, {})
            cores.add(payload["prompt"].split("\n\n")[0])
            self.assertNotIn(SENTINEL, canonical_json(payload))
            self.assertFalse(payload["image_paths"] or payload["frame_ids"])
            self.assertEqual(set(json.loads(payload["prompt"].rsplit(BOUNDARY, 1)[-1])), keys)
        self.assertEqual(len(cores), 1)
        missing = {**row, "requirements": [], "retrieval": {"provided_cards": []}}
        self.assertEqual(model_input(missing, "T3"), model_input(missing, "T6"))

    def test_strict_validation_preserves_negated_stable_and_temporal_cues(self):
        values = ["The gap between the jaws increases.", "The flap stays in a stable position.",
                  "No gap is visible between the edge and the surface.",
                  "The clip stays in contact as the surface changes orientation."]
        raw = canonical_json({"claims": [{"predicate": t} for t in values]})
        result = explain(raw, "JSON", execution_status="OK")
        self.assertEqual(result["status"], "STRUCTURALLY_VALID")
        self.assertEqual([c["predicate"] for c in result["candidates"]], values)
        self.assertTrue(all(not c["structural_errors"] for c in result["candidates"]))
        for malformed in ("{", '{"claims":[{"predicate":"  "}]}', '{"claims":[]}',
                          '{"claims": [{}], "claims": []}', '{"claims":[{"predicate":"A cue.","claim_id":"H1"}]}'):
            with self.subTest(malformed=malformed):
                result = explain(malformed, "JSON", execution_status="OK")
                self.assertEqual(result["status"], "INVALID_OUTPUT")
                self.assertIs(result["json_schema_valid"], False)

    def test_video_results_are_rejected_while_ordinary_numbered_context_remains(self):
        texts = ["In this video, the tool moved.", "The tip moves from 3 to 5 seconds.",
                 "The object appears in frame 67.", "The box is [33, 28, 45, 81].", "VERIFIED",
                 "Two contacts transition to one contact across successive frames."]
        result = explain(canonical_json({"claims": [{"predicate": t} for t in texts]}), "JSON", execution_status="OK")
        self.assertEqual(result["explicit_observation_positions"], [1, 5])
        self.assertEqual([bool(c["structural_errors"]) for c in result["candidates"]], [True] * 5 + [False])
        self.assertIs(result["json_schema_valid"], True)
        cut = explain('{"claims":[{"predicate":"A cue."}]}', "JSON", execution_status="OK", truncated=True)
        self.assertEqual(cut["status"], "TRUNCATED")

    def test_abstentions_and_text_format_have_distinct_counters(self):
        self.assertEqual(_parse("1. The marker rotates.", "TEXT"), (["The marker rotates."], None, []))
        self.assertEqual(explain("Abstain:", "TEXT", execution_status="OK")["status"], "INVALID_OUTPUT")
        absent = explain("I cannot formulate a cue because no video was supplied.", "TEXT", execution_status="OK")
        self.assertEqual(absent["status"], "MODEL_ABSTAINED")
        self.assertTrue(absent["media_abstention_review_flag"])
        self.assertIsNone(absent["json_schema_valid"])
        valid = explain('{"claims":[],"abstention_reason":"The action object is unspecified."}', "JSON", execution_status="OK")
        self.assertEqual(valid["status"], "MODEL_ABSTAINED")
        self.assertFalse(valid["media_abstention_review_flag"])

    def test_retrieval_keeps_trace_and_excludes_partial_match(self):
        good = {"chunk_id": "cue", "entity_name": "Joint marker", "text": "Changes orientation.",
                "visual_features": [{"text": "The marker turns."}], "source_refs": [{"source_id": "ref", "page_start": 2}],
                "review_status": "pending", "dataset_gt": SENTINEL}
        partial = {**good, "chunk_id": "partial"}
        class Retriever:
            def retrieve(self, question, qa_type):
                hits = [{"chunk_id": "cue", "matched_terms": ["rotate", "marker"]},
                        {"chunk_id": "partial", "matched_terms": ["marker"]}]
                return {"query_terms": ["rotate", "marker"], "ranked_candidates": hits, "selected": hits,
                        "provided_cards": [good, partial]}
        view = _medical_context(Retriever(), "Rotate marker")
        self.assertEqual([c["chunk_id"] for c in view["provided_cards"]], ["cue"])
        self.assertEqual(view["excluded_by_full_query_match"], ["partial"])
        self.assertNotIn(SENTINEL, canonical_json(view))


class FixtureBackend(Backend):
    synthetic = True
    def infer(self, request):
        self.calls += 1
        assert not request["image_paths"] and not request["frame_ids"]
        assert SENTINEL not in canonical_json(request)
        cue = "The test marker rotates relative to the background."
        if request["context"]["arm"] == "T1":
            return cue
        return canonical_json({"claims": [{"predicate": cue}]})


class WorkflowTests(unittest.TestCase):
    def test_frozen_smoke_and_dev_scope_and_independent_review(self):
        root, inputs = batch_fixtures.BatchTests.make_sources(self, dict.fromkeys(TASKS, 32))
        smoke, dev = root / "smoke", root / "dev"
        freeze(**inputs, cohort="smoke6", output_dir=smoke)
        freeze(**inputs, cohort="dev90", output_dir=dev)
        exp, dev_exp, cache = root / "exp", root / "dev-exp", root / "cache"
        self.assertEqual(prepare(cohort_dir=smoke, output_dir=exp)["target_count"], 2)
        self.assertEqual(prepare(cohort_dir=dev, output_dir=dev_exp)["target_count"], 30)
        mock = FixtureBackend(load_config(MOCK_CONFIG)["backend"])
        base = {"experiment_dir": exp, "config_path": MOCK_CONFIG, "cache_dir": cache}
        out, replay = root / "run", root / "replay"
        with self.assertRaisesRegex(ValueError, "MOCK_ALLOWED_IN_TESTS_ONLY"):
            execute(**base, output_dir=out)
        actual = execute(**base, output_dir=out, _backend=mock)
        self.assertEqual((actual["synthetic_backend_calls"], actual["model_calls_made"], actual["retry_calls"]), (12, 0, 0))
        self.assertEqual(mock.calls, 12)
        repeated = execute(**base, output_dir=replay, replay_of=out)
        self.assertEqual((repeated["exact_replay"], repeated["cache_writes"], repeated["synthetic_backend_calls"]), ("PASS", 0, 0))
        self.assertEqual(digest(out / RAW), digest(replay / RAW))
        self.assertEqual(digest(out / TARGETS), digest(replay / TARGETS))
        self.assertTrue(all(c["status"] == "UNVERIFIED" and c["target_id"] == r["target_id"]
                            for r in rows(out / TARGETS) for c in r["claims"]))
        self.assertNotIn(SENTINEL, (out / TARGETS).read_text())
        report = root / "reports"
        flags = {"experiment_dir": exp, "run_dir": out, "replay_dir": replay}
        summary = evaluate(**flags, output_dir=report)
        self.assertEqual(summary["smoke_decision"], "SYNTHETIC_ENGINEERING_FIXTURE")
        self.assertEqual(summary["T0"]["available_targets"], 0)
        self.assertIsNone(summary["arms"]["T1"]["invalid_schema_rate"])
        self.assertIsNone(summary["arms"]["T1"]["semantic_usable_coverage"])
        self.assertEqual(summary["arms"]["T4"]["structural_coverage"]["rate"], 1.0)
        with (report / REVIEW).open(newline="") as f:
            reader = csv.DictReader(f)
            fields, contents = reader.fieldnames, list(reader)
        self.assertNotIn("arm", fields)
        keys = rows(report / "tal_v43_review_unblind_key.jsonl")
        tal_only_ids = {r["review_id"] for r in keys if r["arm"] == "T1"}
        for row in contents:
            if row["review_id"] in tal_only_ids:
                row.update({**dict.fromkeys(DIMENSIONS, "2"), "semantic_usability": "USABLE",
                            "reviewer_id": "test-reviewer", "unsupported_specificity": "NO", "observed_video_assertion": "NO"})
        rated = root / "rated.csv"
        with rated.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(contents)
        checked = evaluate(**flags, output_dir=root / "rated-report", review_csv=rated)
        self.assertEqual(checked["arms"]["T1"]["semantic_usable_coverage"]["numerator"], 2)
        self.assertIsNone(checked["arms"]["T2"]["semantic_usable_coverage"])
        self.assertEqual(checked["smoke_decision"], "SYNTHETIC_ENGINEERING_FIXTURE")
        self.assertEqual(_smoke_decision("smoke2", True, "verified-replay", checked["arms"]), "PASS")
        still = deepcopy(checked["arms"])
        still["T1"]["semantic_usable_coverage"] = {"numerator": 0, "denominator": 2}
        self.assertEqual(_smoke_decision("smoke2", True, "verified-replay", still), "FAIL")
