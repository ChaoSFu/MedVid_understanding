"""Regression coverage for task selection and the RAG-only execution path."""

from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from RAG.stage1_rag.common import file_hash, jsonl, read_json, write_json
from RAG.stage1_rag.corpus import freeze, index
from RAG.stage1_rag.protocol import prepare
from RAG.stage1_rag.runner import _cache_snapshot, preflight as smoke_preflight
from RAG.stage1_rag.smoke import fixture_library, mock_dataset
from RAG.stage1_rag_v11.batch import runner
from RAG.stage1_rag_v11.batch.__main__ import main
from RAG.stage1_rag_v11.smoke import mock_config


class BatchTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        root = self.root
        write_json(root / "dataset.json", mock_dataset())
        write_json(root / "library.json", fixture_library())
        write_json(root / "config.json", mock_config())
        prepare(root / "dataset.json", root / "questions", expected_count=22)
        self.questions = root / "questions" / "question_runtime_manifest.jsonl"
        freeze(root / "library.json", root / "corpus", allow_pending=True, synthetic_fixture=True)
        index(root / "corpus", root / "index")
        smoke_preflight(self.questions, root / "index", root / "config.json", root / "smoke")

    def preflight(self, *qa_types):
        root = self.root
        return runner.preflight(root / "smoke", self.questions, root / "index", root / "preflight", qa_types)

    def run_batch(self, **kwargs):
        root = self.root
        with redirect_stdout(StringIO()):
            return runner.run(root / "preflight", root / "index", root / "cache", root / "run", **kwargs)

    def test_dense_alias_preserves_both_labels_and_original_source_ids(self):
        root = self.root
        before = file_hash(root / "smoke" / "manifest.json")
        manifest = self.preflight("tal", "stg", "dense_captioning", "dense_captioning_gpt")
        expected = {k: 2 for k in ("tal", "stg", "dense_captioning_gpt", "dense_captioning_gemini")}
        self.assertEqual(manifest["qa_type_counts"], expected)
        self.assertEqual(manifest["max_calls"], 16)
        self.assertEqual(manifest["arms"], ["rag"])
        self.assertEqual(file_hash(root / "preflight" / "frozen_config.json"),
                         file_hash(root / "smoke" / "frozen_config.json"))
        self.assertEqual(file_hash(root / "smoke" / "manifest.json"), before)
        selected = jsonl(root / "preflight" / "selected_questions.jsonl")
        self.assertEqual(selected, [row for row in jsonl(self.questions) if row["qa_type"] in expected])

    def test_mismatched_runtime_manifest_rejected_before_output(self):
        self.questions.write_bytes(self.questions.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "SOURCE_QUESTION_MANIFEST_MISMATCH"):
            self.preflight("tal")
        self.assertFalse((self.root / "preflight").exists())

    def test_run_replay_validate_end_to_end_without_baseline_or_gt(self):
        self.preflight("tal", "stg", "dense_captioning")
        root = self.root
        cache = root / "cache"
        with patch("PIL.Image.open", side_effect=AssertionError("IMAGE_READ")):
            result = self.run_batch()
        self.assertEqual(result["engineering_gate"], "PASS")
        self.assertEqual(result["synthetic_backend_calls"], 8)
        self.assertEqual(result["total_logical_attempts"], 8)
        plans = jsonl(root / "run" / "plans.jsonl")
        self.assertEqual(Counter(row["arm"] for row in plans), {"rag": 8})
        traces = jsonl(root / "run" / "execution_traces.jsonl")
        for row in traces:
            for trace in row["traces"]:
                request = trace["request"]
                self.assertFalse(request["image_paths"])
                self.assertNotIn("FORBIDDEN_GT_SENTINEL", request["prompt"])
                self.assertNotIn("MUST_NOT_OPEN.jpg", request["prompt"])
        snapshot = _cache_snapshot(cache)
        with patch("relive.backends.make_backend", side_effect=AssertionError("MODEL_LOAD")), redirect_stdout(StringIO()):
            replay = runner.run(root / "preflight", root / "index", cache, root / "replay", replay_source=root / "run")
        self.assertEqual(replay["model_calls_made"], 0)
        self.assertEqual(replay["usage"]["cache_hits"], 8)
        self.assertEqual(_cache_snapshot(cache), snapshot)
        self.assertTrue(read_json(root / "replay" / "cache_replay_audit.json")["exact_result_comparison"])
        self.assertEqual(runner.validate(root / "run", root / "preflight", root / "index")["plan_count"], 8)

    def test_interrupted_batch_resumes_from_checkpoint(self):
        self.preflight("dense_captioning")
        original = runner.plan_one
        finished = False

        def run_one(*args, **kwargs):
            nonlocal finished
            if finished:
                raise KeyboardInterrupt()
            result = original(*args, **kwargs)
            finished = True
            return result

        with patch.object(runner, "plan_one", side_effect=run_one):
            with self.assertRaises(KeyboardInterrupt):
                self.run_batch()
        resumed = self.run_batch(resume=True)
        self.assertEqual(resumed["resumed_checkpoint_count"], 1)
        self.assertEqual(resumed["synthetic_backend_calls"], 3)
        self.assertEqual(resumed["total_logical_attempts"], 4)

    def test_resume_after_summary_was_written_before_seal(self):
        self.preflight("tal")
        with patch.object(runner, "seal", side_effect=KeyboardInterrupt()):
            with self.assertRaises(KeyboardInterrupt):
                self.run_batch()
        path = self.root / "run" / "generation_summary.json"
        before = file_hash(path)
        with patch("relive.backends.mock.MockBackend.infer", side_effect=AssertionError("DUPLICATE_CALL")):
            resumed = self.run_batch(resume=True)
        self.assertEqual(file_hash(path), before)
        self.assertEqual(resumed["plan_count"], 2)
        self.assertTrue((self.root / "run" / "manifest.json").is_file())

    def test_historical_cache_is_rejected_before_model_load(self):
        self.preflight("stg")
        write_json(self.root / "cache" / "historical.json", {"historical": True})
        snapshot = _cache_snapshot(self.root / "cache")
        with patch("relive.backends.make_backend", side_effect=AssertionError("MODEL_LOAD")):
            with self.assertRaisesRegex(ValueError, "HISTORICAL_CACHE"):
                self.run_batch()
        self.assertEqual(_cache_snapshot(self.root / "cache"), snapshot)

    def test_cli_selects_multiple_task_flags(self):
        root = self.root
        argv = ["batch", "preflight", "--source-preflight", str(root / "smoke"),
                "--runtime-manifest", str(self.questions), "--index-dir", str(root / "index"),
                "--qa-type", "tal", "--qa-type", "dense_captioning", "--output-dir", str(root / "preflight")]
        with patch("sys.argv", argv), redirect_stdout(StringIO()):
            self.assertEqual(main(), 0)
        self.assertEqual(read_json(root / "preflight" / "manifest.json")["sample_count"], 6)
