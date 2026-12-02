"""Regression tests for frozen cohorts and cache-backed batch replay."""

from pathlib import Path
import tempfile
import unittest

from relive.claim_revalidation.offline import digest, read_json, write
from relive.hypothesis_graph.sources import rows
from relive.stage2_target_aware_v42.sources import EXPECTED, SMOKE6, TASKS, extract
from relive.stage2_target_aware_v423.batch import NORMALIZED_FILES, execute, freeze_batch, plan
from relive.storage.artifacts import stable_hash
from tests.test_stage2_target_aware_v42 import MOCK_CONFIG, REQUIREMENT, SENTINEL


class BatchTests(unittest.TestCase):
    def make_sources(self, counts):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        source = root / "source"
        source.mkdir()
        public, plain, rag = [], [], []
        data_hash = stable_hash("batch-test-dataset")
        for task, start in zip(TASKS, SMOKE6[::2]):
            for offset in range(counts[task]):
                index = start + offset
                q = (f"When does rotating marker {index} happen?" if task == "tal" else
                     f"Fixture {index}. Find all occurrences of [cutting, tying].")
                if task == TASKS[-1] and offset == 3:
                    q = "For each detected event give [start, end, description]."
                key = {"sample_key": f"medvidu-{data_hash}-{index:06d}", "question": q,
                       "qa_type": task, "source_record_index": index}
                public.append({**key, "format": "stage1-rag-question-v1", "dataset_sha256": data_hash,
                               "question_sha256": stable_hash(q)})
                plain_ok = task != "tal" or offset != 2
                rag_ok = task != "tal" or offset >= 4
                plain.append({**key, "stage": 1, "dataset_sha256": data_hash, "data_source": "fixture",
                              "planning_status": "PLANNED" if plain_ok else "UNABLE_TO_PLAN", "planning_reason": None,
                              "requirements": [REQUIREMENT] if plain_ok else [], "reference_answer": SENTINEL})
                rag.append({**key, "arm": "rag", "status": "PLANNED" if rag_ok else "MODEL_OR_SCHEMA_FAILURE",
                            "result": {"planning_status": "PLANNED", "planning_reason": None,
                                       "requirements": [REQUIREMENT], "gt_temporal_span": SENTINEL}})
        write(source / "questions.jsonl", public, jsonl=True)
        write(source / "plain.jsonl", plain, jsonl=True)
        write(source / "rag.jsonl", rag, jsonl=True)
        extract(questions=source / "questions.jsonl", output_dir=root / "extraction", expected_counts=counts)
        return root, {"extraction_dir": root / "extraction", "plain_bank": source / "plain.jsonl",
                      "rag_plans": source / "rag.jsonl"}

    def test_full_freezes_all_three_tasks_and_retains_unavailable_rows(self):
        root, inputs = self.make_sources(EXPECTED)
        frozen_dir = root / "frozen"
        workload = freeze_batch(**inputs, cohort="full", output_dir=frozen_dir)
        self.assertEqual(workload["qa_type_counts"], EXPECTED)
        self.assertEqual(workload["sample_count"], 3180)
        self.assertEqual(workload["contains_smoke6_indices"], list(SMOKE6))
        self.assertEqual(workload["generation_eligibility_counts"], {
            "ELIGIBLE": 3178, "OPEN_EVENT_DISCOVERY": 1, "REQUIREMENTS_UNAVAILABLE": 1,
        })
        self.assertEqual(workload["new_model_calls"], 0)
        cases = rows(frozen_dir / "frozen_questions.jsonl")
        self.assertFalse(any(SENTINEL in str(row) for row in cases))
        self.assertEqual(cases[2]["fallback_reason"], "RAG_MODEL_OR_SCHEMA_FAILURE;PLAIN_UNABLE_TO_PLAN")
        self.assertEqual(cases[3]["requirements_source"], "PLAIN_FALLBACK")
        self.assertEqual(cases[3]["requirements"], [REQUIREMENT])
        self.assertEqual(cases[4]["requirements_source"], "RAG")

    def test_full_rejects_a_partial_extraction(self):
        root, inputs = self.make_sources(dict.fromkeys(TASKS, 32))
        with self.assertRaisesRegex(ValueError, "FULL_TAL_DENSE_QUESTION_COVERAGE_MISMATCH"):
            freeze_batch(**inputs, cohort="full", output_dir=root / "partial")
        self.assertFalse((root / "partial").exists())

    def test_dev90_run_resume_and_replay_use_the_same_frozen_inputs(self):
        root, inputs = self.make_sources(dict.fromkeys(TASKS, 32))
        frozen_dir = root / "frozen"
        budget = freeze_batch(**inputs, cohort="dev90", output_dir=frozen_dir)
        self.assertEqual(plan(cohort_dir=frozen_dir), budget)
        self.assertEqual(budget["qa_type_counts"], dict.fromkeys(TASKS, 30))
        self.assertEqual(budget["contains_smoke6_indices"], [])
        self.assertEqual(budget["max_new_model_calls"], 88)
        cache = root / "cache"
        args = {"cohort_dir": frozen_dir, "config_path": MOCK_CONFIG, "cache_dir": cache}
        out = root / "run"
        fresh = execute(**args, output_dir=out)
        self.assertTrue(fresh["synthetic_test"])
        self.assertEqual(fresh["synthetic_backend_calls"], 88)
        self.assertEqual(fresh["normalized_engineering_gate"], "PASS")
        self.assertEqual(fresh["by_qa_type"]["tal"]["normalized_outcome_counts"]["REQUIREMENTS_UNAVAILABLE"], 1)
        self.assertEqual(fresh["by_qa_type"][TASKS[-1]]["normalized_outcome_counts"]["OPEN_EVENT_DISCOVERY"], 1)

        resumed = execute(**args, output_dir=root / "resume")
        self.assertEqual((resumed["cache_hits"], resumed["synthetic_backend_calls"]), (88, 0))
        before = {p: digest(p) for directory in (out, frozen_dir, cache) for p in directory.rglob("*") if p.is_file()}
        replayed = execute(**args, output_dir=root / "replay", replay_of=out)
        self.assertEqual(replayed["exact_replay"], "PASS")
        self.assertEqual((replayed["model_calls_made"], replayed["cache_writes"], replayed["synthetic_backend_calls"]), (0, 0, 0))
        self.assertEqual(replayed["by_qa_type"], fresh["by_qa_type"])
        for name in NORMALIZED_FILES:
            self.assertEqual(digest(out / "audit" / name), digest(root / "replay/audit" / name))
        self.assertEqual({p: digest(p) for p in before}, before)
        self.assertEqual(read_json(out / "batch_summary.json"), fresh)

    def test_protected_source_cannot_be_used_as_batch_output(self):
        root, inputs = self.make_sources(dict.fromkeys(TASKS, 32))
        frozen_dir = root / "frozen"
        freeze_batch(**inputs, cohort="dev90", output_dir=frozen_dir)
        output = inputs["plain_bank"].parent / "batch"
        with self.assertRaisesRegex(ValueError, "OUTPUT_OVERLAPS_INPUT"):
            execute(cohort_dir=frozen_dir, config_path=MOCK_CONFIG, cache_dir=root / "cache", output_dir=output)
        self.assertFalse(output.exists())
