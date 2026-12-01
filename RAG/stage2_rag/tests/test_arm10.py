"""Check full-STG selection, the single-arm contract, and exact replay."""

from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from RAG.stage1_rag.common import jsonl, read_json, seal, stable_hash, write_json
from RAG.stage1_rag.protocol import project
from RAG.stage1_rag_v11.batch.runner import RUN as STAGE1_RUN
from RAG.stage2_rag import engine
from RAG.stage2_rag.arm10.__main__ import bind_stg_records, prepare
from relive.stg_claim_bank_v41.contract import PUBLIC_INPUT_MARKER


class FullStgArm10Test(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name)
        specs = (
            ("stg", "List the positions of the forceps between 2 and 6 seconds, sampled every 4 seconds.", "PLANNED"),
            ("tal", "When is the grasping action visible?", "PLANNED"),
            ("stg", "List the positions of the knife between 2 and 6 seconds, sampled every 4 seconds.", "UNABLE_TO_PLAN"),
            ("stg", "List the positions of the knife between 2 and 6 seconds, sampled every 4 seconds.", "MODEL_OR_SCHEMA_FAILURE"),
            ("stg", "Track the forceps.", "PLANNED"),
        )
        dataset_sha = "a" * 64
        self.questions = [project({"qa_type": task, "conversations": [{"from": "human", "value": question}]}, index, dataset_sha)
                          for index, (task, question, _) in enumerate(specs)]
        self.plans = []
        for question, (_, _, status) in zip(self.questions, specs, strict=True):
            reqs = [{"requirement_id": "R1", "description": "Identify the requested target at each specified time.",
                     "type": "OBJECT", "evidence_type": "SPATIAL", "importance": "REQUIRED"}] if status == "PLANNED" else []
            plan = None if status == "MODEL_OR_SCHEMA_FAILURE" else {"planning_status": status, "requirements": reqs}
            self.plans.append({**question, "arm": "rag", "status": status, "result": plan,
                               "oracle": "GT_SENTINEL", "knowledge_chunk_ids": ["PRIVATE_CARD_SENTINEL"]})
        write_json(root / "questions" / "question_runtime_manifest.jsonl", self.questions, jsonl=True)
        seal(root / "questions", "stage1-rag-questions-v1", dataset_sha256=dataset_sha, sample_count=len(specs))
        write_json(root / "stage1" / "plans.jsonl", self.plans, jsonl=True)
        binding = {"experiment_sha256": stable_hash(specs), "synthetic_test": True}
        write_json(root / "stage1" / "binding.json", binding)
        stg_counts = Counter(row["status"] for row in self.plans if row["qa_type"] == "stg")
        write_json(root / "stage1" / "generation_summary.json", {
            **binding, "format": STAGE1_RUN, "status": "COMPLETE", "arms": ["rag"], "plan_count": len(self.plans),
            "by_qa_type": {"stg": {"plan_count": 4, "planning_status_counts": dict(stg_counts)}},
            "gt_used": False, "images_opened": 0, "certificate_writes": 0, "new_verified_count": 0,
        })
        seal(root / "stage1", STAGE1_RUN, **binding)
        write_json(root / "config.json", {"framework_version": "ReliVE-v1", "backend": {
            "kind": "mock", "model": "full-stg-fixture", "max_retries": 0, "rules": [],
        }})

    def prepare(self):
        r = self.root
        return prepare(r / "questions", r / "stage1", r / "config.json", r / "preflight", expected_count=4)

    def test_full_preflight_run_and_exact_replay(self):
        r = self.root
        manifest = self.prepare()
        self.assertEqual(manifest["arms"], ["10"])
        self.assertEqual(manifest["sample_count"], 4)
        self.assertEqual(manifest["stage2_readiness_counts"], {
            "READY": 1, "UPSTREAM_NOT_PLANNED": 2, "UNRESOLVED_QUERY_SCOPE": 1,
        })
        self.assertEqual(manifest["stage2_eligible_count"], 1)
        rows = jsonl(r / "preflight" / "inputs.jsonl")
        self.assertEqual([row["source_record_index"] for row in rows], [0, 2, 3, 4])
        public, cards = engine.arm_input(rows[0], "10")
        self.assertEqual(public["requirements"], self.plans[0]["result"]["requirements"])
        request, _ = engine.request_for(public, cards, "fixture")
        self.assertEqual(json.loads(request["prompt"].partition(PUBLIC_INPUT_MARKER)[2])["knowledge_cards"], [])
        self.assertEqual(request["image_paths"], [])
        self.assertNotIn("SENTINEL", json.dumps(rows))
        for wrong_arm in ("00", "01", "11"):
            with self.subTest(arm=wrong_arm), self.assertRaises(KeyError):
                engine.run(r / "preflight", wrong_arm, r / "cache", r / wrong_arm)
            self.assertFalse((r / wrong_arm).exists())

        with redirect_stdout(StringIO()):
            result = engine.run(r / "preflight", "10", r / "cache", r / "run")
            with patch.object(engine, "make_backend", side_effect=AssertionError("MODEL_LOAD")), \
                 patch.object(engine.MockAdapter, "infer_with_token_constraint", side_effect=AssertionError("INFERENCE")):
                engine.run(r / "preflight", "10", r / "cache", r / "replay", replay_from=r / "run")
        self.assertEqual(result["sample_count"], 4)
        self.assertEqual(result["stage1_new_calls"], 0)
        self.assertEqual(result["synthetic_backend_calls"], 1)
        self.assertEqual(result["stage2_retrieval_status_counts"], {"DISABLED": 4})
        self.assertEqual(result["generation_status_counts"], {
            "GENERATED": 1, "UPSTREAM_NOT_PLANNED": 2, "UNRESOLVED_QUERY_SCOPE": 1,
        })
        self.assertEqual((r / "replay" / "claim_bank.jsonl").read_bytes(), (r / "run" / "claim_bank.jsonl").read_bytes())
        audit = read_json(r / "replay" / "cache_replay_audit.json")
        self.assertEqual(audit["new_model_calls"], 0)
        self.assertTrue(audit["cache_bytes_unchanged"])

    def test_missing_duplicate_and_mismatched_records_rejected(self):
        with self.assertRaisesRegex(ValueError, "EXPECTED_STG_QUESTION_COUNT"):
            bind_stg_records(self.questions[:4], self.plans, expected_count=4)
        with self.assertRaisesRegex(ValueError, "STAGE1_STG_COVERAGE_MISMATCH"):
            bind_stg_records(self.questions, self.plans[:4], expected_count=4)
        with self.assertRaisesRegex(ValueError, "DUPLICATE_STAGE1_SAMPLE_KEY"):
            bind_stg_records(self.questions, self.plans + [self.plans[0]], expected_count=4)
        wrong = [{**self.plans[0], "question": "A different source question"}, *self.plans[1:]]
        with self.assertRaisesRegex(ValueError, "STAGE1_QUESTION_BINDING_MISMATCH"):
            bind_stg_records(self.questions, wrong, expected_count=4)

    def test_modified_stage1_export_rejected_before_preflight(self):
        source = self.root / "stage1" / "plans.jsonl"
        source.write_bytes(source.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "ARTIFACT_HASH_MISMATCH"):
            self.prepare()
        self.assertFalse((self.root / "preflight").exists())
