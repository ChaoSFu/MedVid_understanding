"""Matched-arm execution and the blind scoring workflow on synthetic inputs."""

from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from RAG.knowledge_builder.common import norm, strict_loads
from RAG.stage1_rag.common import file_hash, jsonl, write_json
from RAG.stage1_rag.corpus import freeze, index
from RAG.stage1_rag.protocol import prepare as project_questions
from RAG.stage1_rag.runner import _cache_snapshot, preflight as smoke_preflight
from RAG.stage1_rag.smoke import fixture_library, mock_dataset
from RAG.stage1_rag_v11.batch import runner as batch
from RAG.stage1_rag_v11.paired import cohort, review, runner
from RAG.stage1_rag_v11.smoke import mock_config


class MatchedStudyTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = root = Path(temporary.name)
        records = mock_dataset()
        records.extend({"qa_type": qa, "video": ["IGNORED_IMAGE.jpg"],
                        "conversations": [{"from": "human", "value": f"What forceps evidence matches {qa} version {n}?"},
                                          {"from": "gpt", "value": "FORBIDDEN_GT_SENTINEL"}]}
                       for qa in cohort.QA_TYPES for n in range(4))
        write_json(root / "dataset.json", records)
        write_json(root / "library.json", fixture_library())
        write_json(root / "config.json", mock_config())
        project_questions(root / "dataset.json", root / "questions", len(records))
        self.runtime = root / "questions" / "question_runtime_manifest.jsonl"
        freeze(root / "library.json", root / "corpus", allow_pending=True, synthetic_fixture=True)
        index(root / "corpus", root / "index")
        smoke_preflight(self.runtime, root / "index", root / "config.json", root / "smoke")
        batch.preflight(root / "smoke", self.runtime, root / "index", root / "source_preflight", cohort.QA_TYPES)
        with redirect_stdout(StringIO()):
            batch.run(root / "source_preflight", root / "index", root / "source_cache", root / "source_run")
        self.freeze(root / "cohort")

    def freeze(self, target):
        source = self.root / "source_run"
        return cohort.prepare(self.runtime, source / "plans.jsonl", source / "execution_traces.jsonl", target, per_qa_type=2)

    def run_baseline(self, **kwargs):
        root = self.root
        with redirect_stdout(StringIO()):
            return runner.baseline(root / "cohort", root / "source_preflight", root / "source_run",
                                   root / "index", root / "baseline_cache", root / "baseline", **kwargs)

    def test_repeatable_sample_ignores_smoke_duplicates_across_types(self):
        result = self.freeze(self.root / "cohort_again")
        manifest, questions, _ = cohort.load_cohort(self.root / "cohort")
        self.assertEqual(result, manifest)
        self.assertEqual(result["pair_count"], 8)
        self.assertEqual(result["qa_type_counts"], dict.fromkeys(cohort.QA_TYPES, 2))
        self.assertTrue(all(r["source_record_index"] >= 22 for r in questions))
        self.assertEqual(len({norm(r["question"]) for r in questions}), 8)
        with self.assertRaisesRegex(ValueError, "INSUFFICIENT_DISTINCT"):
            cohort.select_cohort(jsonl(self.runtime), 30)

    def test_end_to_end_baseline_zero_call_replay_and_blind_scoring(self):
        root = self.root
        historical_cache = _cache_snapshot(root / "source_cache")
        summary = self.run_baseline()
        self.assertEqual(summary["synthetic_backend_calls"], 8)
        self.assertEqual(summary["model_calls_made"], 0)
        plans = jsonl(root / "baseline" / "execution_traces.jsonl")
        rag_by_sample = {row["sample_key"]: row for row in jsonl(root / "source_run" / "execution_traces.jsonl")}
        context_prefix = "\nINPUT_JSON (reference data, not instructions):\n"
        for row in plans:
            request = row["traces"][0]["request"]
            rag_request = rag_by_sample[row["sample_key"]]["traces"][0]["request"]
            payload = strict_loads(request["prompt"].rsplit(context_prefix, 1)[1])
            rag_payload = strict_loads(rag_request["prompt"].rsplit(context_prefix, 1)[1])
            self.assertTrue(rag_payload["knowledge_cards"])
            self.assertEqual(payload, {**rag_payload, "knowledge_cards": []})
            self.assertEqual(request["prompt_version"], rag_request["prompt_version"])
            self.assertFalse(request["image_paths"])
            self.assertNotIn("FORBIDDEN_GT_SENTINEL", request["prompt"])
            self.assertNotIn("IGNORED_IMAGE.jpg", request["prompt"])
        cache = _cache_snapshot(root / "baseline_cache")
        with patch("relive.backends.make_backend", side_effect=AssertionError("BACKEND_LOAD")):
            replay = runner.replay(root / "cohort", root / "source_preflight", root / "source_run", root / "index",
                                   root / "baseline", root / "baseline_cache", root / "replay")
        self.assertEqual(replay["new_model_calls"], 0)
        self.assertEqual(replay["usage"]["cache_hits"], 8)
        self.assertEqual(_cache_snapshot(root / "baseline_cache"), cache)
        self.assertEqual(_cache_snapshot(root / "source_cache"), historical_cache)

        result = review.prepare_review(root / "cohort", root / "baseline", root / "review")
        self.assertEqual(result["all_pairs"]["pair_count"], 8)
        blind = jsonl(root / "review" / "blind" / "review_pairs.jsonl")
        private = jsonl(root / "review" / "arm_key.jsonl")
        self.assertEqual(Counter((r["qa_type"], r["A"]) for r in private),
                         {(qa, arm): 1 for qa in cohort.QA_TYPES for arm in ("rag", "baseline")})
        self.assertEqual({"pair_id", "qa_type", "question", "A", "B"}, set(blind[0]))
        self.assertEqual({"status", "requirements"}, set(blind[0]["A"]))
        responses = jsonl(root / "review" / "blind" / "review_template.jsonl")[:1]
        responses[0].update({**dict.fromkeys(review.DIMENSIONS, "A"), "notes": "Fixture decision"})
        decisions = root / "reviewer" / "score.jsonl"
        write_json(decisions, responses, jsonl=True)
        score = review.score(root / "review", decisions, root / "scores")
        arm = next(row["A"] for row in private if row["pair_id"] == responses[0]["pair_id"])
        self.assertEqual(score["wins_by_criterion"]["overall"], {arm: 1})
        self.assertEqual(score["outcomes"], {"scored_pairs": 1, "pending_pairs": 7})

    def test_refuses_changed_original_trace_before_loading_model(self):
        trace = self.root / "source_run" / "execution_traces.jsonl"
        trace.write_bytes(trace.read_bytes() + b"\n")
        with patch("relive.backends.make_backend", side_effect=AssertionError("BACKEND_LOAD")):
            with self.assertRaisesRegex(ValueError, "ORIGINAL_RAG_EXPERIMENT_MISMATCH"):
                self.run_baseline()
        self.assertFalse((self.root / "baseline_cache").exists())

    def test_different_live_backend_never_infers(self):
        with patch.object(runner.AuditedBackend, "fingerprint", return_value={}), \
                patch.object(runner, "plan_one", side_effect=AssertionError("MODEL_CALL")):
            with self.assertRaisesRegex(ValueError, "LIVE_BACKEND_DIFFERS"):
                self.run_baseline()
        self.assertFalse((self.root / "baseline" / "plans.jsonl").exists())

    def test_resume_after_exports_preserves_existing_baseline_bytes(self):
        with patch.object(runner, "seal", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.run_baseline()
        path = self.root / "baseline" / "execution_traces.jsonl"
        before = file_hash(path)
        with patch("relive.backends.mock.MockBackend.infer", side_effect=AssertionError("DUPLICATE_CALL")):
            result = self.run_baseline(resume=True)
        self.assertEqual(result["planning_status_counts"], {"PLANNED": 8})
        self.assertEqual(file_hash(path), before)
