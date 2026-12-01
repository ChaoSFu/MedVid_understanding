"""Exercise the saved-Stage-1 adapter, all four arms, and the frozen cache."""

from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from RAG.stage1_rag.common import file_hash, jsonl, read_json, seal, stable_hash, write_json
from RAG.stage1_rag.corpus import freeze, index
from RAG.stage1_rag.runner import _cache_snapshot
from RAG.stage1_rag.smoke import fixture_library
from RAG.stage2_rag import ARMS, engine, inputs
from relive.stg_claim_bank_v41.contract import PUBLIC_INPUT_MARKER


class Stage2RagTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = root = Path(temporary.name)
        dataset_sha = "b" * 64
        questions = []
        for i, text in enumerate(("What are the bounding boxes of the forceps sampled every 4 seconds from 2 to 18 seconds?",
                                  "Track the forceps from 12 to 20 seconds, predicting its location every 4 seconds.",
                                  "Give the bounding boxes for the forceps at every 4 seconds between 6 and 18 seconds.")):
            questions.append({"format": "stage1-rag-question-v1", "sample_key": f"medvidu-{dataset_sha}-{i:06d}",
                              "dataset_sha256": dataset_sha, "source_record_index": i, "qa_type": "stg", "question": text,
                              "question_sha256": stable_hash(text)})
        self.rag_rows = self.plans(questions, "rag", ["PLANNED", "UNABLE_TO_PLAN", "PLANNED"])
        plain = self.plans(questions, "baseline", ["PLANNED", "PLANNED", "MODEL_OR_SCHEMA_FAILURE"])
        cohort = root / "cohort"
        write_json(cohort / "questions.jsonl", questions, jsonl=True)
        write_json(cohort / "rag_plans.jsonl", self.rag_rows, jsonl=True)
        fingerprint = "c" * 64
        seal(cohort, "stage1-rag-matched-cohort-v1", pair_count=len(questions), qa_type_counts={"stg": len(questions)},
             dataset_sha256=dataset_sha, backend_fingerprint_sha256=fingerprint)
        write_json(root / "plain" / "plans.jsonl", plain, jsonl=True)
        binding = {"cohort_manifest_sha256": file_hash(cohort / "manifest.json"),
                   "backend_fingerprint_sha256": fingerprint, "synthetic_test": True}
        write_json(root / "plain" / "binding.json", binding)
        seal(root / "plain", "stage1-rag-matched-baseline-v1", binding_sha256=stable_hash(binding))
        write_json(root / "library.json", fixture_library())
        freeze(root / "library.json", root / "corpus", allow_pending=True, synthetic_fixture=True)
        index(root / "corpus", root / "index")
        write_json(root / "config.json", {"framework_version": "ReliVE-v1",
            "backend": {"kind": "mock", "model": "stage2-rag-fixture", "max_retries": 0, "rules": []}})

    @staticmethod
    def plans(questions, arm, statuses):
        rows = []
        for i, (q, status) in enumerate(zip(questions, statuses)):
            result = {"planning_status": status, "planning_reason": "Fixture abstention" if status == "UNABLE_TO_PLAN" else None,
                      "requirements": [], "knowledge_citations": []}
            if status == "PLANNED":
                result["requirements"] = [{"requirement_id": "R2" if arm == "rag" else "R1",
                    "description": f"Find the {arm} visibility cue for this question.",
                    "type": "OBJECT", "evidence_type": "SPATIAL", "importance": "REQUIRED"}]
            if status == "MODEL_OR_SCHEMA_FAILURE":
                result = None
            rows.append({**{k: q[k] for k in inputs.IDENTITY}, "arm": arm, "status": status, "result": result,
                         "knowledge_chunk_ids": ["stage1-card"] if arm == "rag" else [], "oracle": "NEVER_USE_ORACLE_SENTINEL",
                         "details": "NEVER_USE_GT_SENTINEL" if i else "also not a public input"})
        return rows

    def prepare(self):
        r = self.root
        return inputs.prepare(r/"cohort", r/"plain", r/"index", r/"config.json", r/"preflight")

    def arm(self, arm, *, output=None, **kwargs):
        r = self.root
        with redirect_stdout(StringIO()):
            return engine.run(r/"preflight", arm, r/"cache", output or r/"runs"/arm, **kwargs)

    def test_exact_treatment_parameters_and_question_scope(self):
        manifest = self.prepare()
        self.assertTrue(manifest["synthetic_test"])
        self.assertEqual(manifest["sample_count"], 3)
        self.assertEqual(manifest["retrieval_status_counts"], {"RETRIEVED": 3})
        _, rows, _ = inputs.load_preflight(self.root / "preflight")
        row = rows[0]
        payloads, prompts = {}, {}
        for arm in ARMS:
            public, cards = engine.arm_input(row, arm)
            request, grammar = engine.request_for(public, cards, "fixture")
            text, _, payload = request["prompt"].partition(PUBLIC_INPUT_MARKER)
            payloads[arm] = json.loads(payload)
            prompts[arm] = text
            self.assertEqual(request["image_paths"], [])
            self.assertEqual(request["frame_ids"], [])
            self.assertNotIn("SENTINEL", json.dumps(request))
            self.assertNotIn("stage1-card", request["prompt"])
            self.assertEqual(set(payloads[arm]), {"question", "qa_type", "requirements", "question_target",
                                                 "same_instance_allowed", "knowledge_cards"})
            self.assertEqual(request["token_constraint_identity"], grammar.identity())
        self.assertEqual(len(set(prompts.values())), 1)
        self.assertEqual(payloads["00"]["knowledge_cards"], [])
        self.assertEqual(payloads["10"]["knowledge_cards"], [])
        self.assertEqual(payloads["01"]["knowledge_cards"], payloads["11"]["knowledge_cards"])
        self.assertTrue(payloads["01"]["knowledge_cards"])
        self.assertEqual(payloads["00"], {**payloads["01"], "knowledge_cards": []})
        self.assertEqual(payloads["10"], {**payloads["11"], "knowledge_cards": []})
        self.assertNotEqual(payloads["10"]["requirements"], payloads["00"]["requirements"])
        self.assertEqual(row["query_scope"]["query_times_seconds"], [2, 6, 10, 14, 18])

    def test_four_arms_resume_compare_and_exact_read_only_replay(self):
        self.prepare()
        r = self.root
        for arm in ARMS:
            report = self.arm(arm)
            self.assertEqual(report["generation_status_counts"], {"GENERATED": 2, "UPSTREAM_NOT_PLANNED": 1})
            self.assertEqual(report["stage1_new_calls"], 0)
            self.assertEqual(report["synthetic_backend_calls"], 2)
            self.assertEqual(report["new_model_calls"], 0)
            self.assertEqual(report["image_reads"], 0)
            bank = jsonl(r/"runs"/arm/"claim_bank.jsonl")
            self.assertTrue(all(row["call"] is None for row in bank if row["generation_status"] == "UPSTREAM_NOT_PLANNED"))
            claims = jsonl(r/"runs"/arm/"claims.jsonl")
            self.assertTrue(claims and all(c["status"] == "UNVERIFIED" and c["evidence_status"] == "NOT_SEARCHED" for c in claims))
        snapshot = _cache_snapshot(r/"cache")
        with patch.object(engine, "make_backend", side_effect=AssertionError("NO_MODEL_LOAD")), \
                patch.object(engine.MockAdapter, "infer_with_token_constraint", side_effect=AssertionError("NO_INFERENCE")):
            replay = self.arm("11", output=r/"replay", replay_from=r/"runs"/"11")
            self.assertEqual(self.arm("10", resume=True), read_json(r/"runs"/"10"/"generation_summary.json"))
        self.assertEqual(replay["cache_hits"], 2)
        self.assertEqual(_cache_snapshot(r/"cache"), snapshot)
        self.assertEqual((r/"replay"/"claim_bank.jsonl").read_bytes(), (r/"runs"/"11"/"claim_bank.jsonl").read_bytes())
        summary = engine.compare(r/"preflight", r/"runs", r/"comparison")
        self.assertEqual(summary["structural_target_template_count"], dict.fromkeys(ARMS, 2))
        self.assertEqual(summary["interaction_on_structural_rate"], 0)
        self.assertEqual(Counter(summary["rate_differences"].values()), {0.0: 5})

    def test_cache_miss_cannot_fall_back_to_inference(self):
        self.prepare()
        self.arm("10")
        r = self.root
        call = next(row["call"] for row in jsonl(r/"runs"/"10"/"claim_bank.jsonl") if row["call"])
        Path(call["raw_response_ref"]).unlink()
        snapshot = _cache_snapshot(r/"cache")
        with patch.object(engine.MockAdapter, "infer_with_token_constraint", side_effect=AssertionError("NO_INFERENCE")):
            with self.assertRaisesRegex(ValueError, "EXACT_REPLAY_REQUIRES_ONE_CACHED_ATTEMPT"):
                self.arm("10", output=r/"replay", replay_from=r/"runs"/"10")
        self.assertEqual(_cache_snapshot(r/"cache"), snapshot)

    def test_compare_rejects_inconsistent_cohorts(self):
        self.prepare()
        for arm in ARMS:
            self.arm(arm, limit=1 if arm == "11" else None)
        r = self.root
        with self.assertRaisesRegex(ValueError, "FACTORIAL_RUN_BINDING_MISMATCH"):
            engine.compare(r/"preflight", r/"runs", r/"comparison")

    def test_resume_preserves_existing_export_bytes(self):
        self.prepare()
        with patch.object(engine, "seal", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.arm("01")
        r = self.root
        before = file_hash(r/"runs"/"01"/"claim_bank.jsonl")
        with patch.object(engine.MockAdapter, "infer_with_token_constraint", side_effect=AssertionError("DUPLICATE_INFERENCE")):
            self.arm("01", resume=True)
        self.assertEqual(file_hash(r/"runs"/"01"/"claim_bank.jsonl"), before)

    def test_tampered_rag_plan_rejected_before_writes(self):
        input_file = self.root/"cohort"/"rag_plans.jsonl"
        input_file.write_bytes(input_file.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "ARTIFACT_HASH_MISMATCH"):
            self.prepare()
        self.assertFalse((self.root/"preflight").exists())
