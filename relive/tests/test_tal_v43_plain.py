"""Plain Stage 1 provenance, one-call TAL planning, and read-only replay."""

import csv
import io
from contextlib import redirect_stdout
from unittest.mock import patch
import unittest

from relive.claim_revalidation.offline import digest, write
from relive.config import load_config
from relive.hypothesis_graph.sources import rows
from relive.stage2_target_aware_v42.sources import TASKS, freeze
from relive.storage.artifacts import canonical_json
from relive.tal_v43.contract import BOUNDARY
from relive.tal_v43.inputs import prepare as prepare_v43
from relive.tal_v43.runner import execute as execute_v43
from relive.tal_v43_plain import INPUTS, RAW, TARGETS, compare, execute, main, prepare

from tests import test_stage2_target_aware_v423_batch as fixtures
from tests.test_stage2_target_aware_v42 import MOCK_CONFIG, SENTINEL
from tests.test_tal_v43 import FixtureBackend


class RecordingBackend(FixtureBackend):
    def __init__(self, config):
        super().__init__(config)
        self.requests = []

    def infer(self, request):
        self.requests.append(request)
        return super().infer(request)


class PlainTalTests(unittest.TestCase):
    def sources(self, *, abstain=False):
        root, inputs = fixtures.BatchTests.make_sources(self, dict.fromkeys(TASKS, 32))
        plain, rag = rows(inputs["plain_bank"]), rows(inputs["rag_plans"])
        path = inputs["plain_bank"].with_name("claim_bank.jsonl")
        inputs["plain_bank"] = path
        for record in plain:
            if record["requirements"]:
                record["requirements"] = [{**r, "description": "Track the visible marker orientation."}
                                          for r in record["requirements"]]
        if abstain:
            plain[1].update(planning_status="UNABLE_TO_PLAN", requirements=[])
        for record in rag:
            record["status"] = "PLANNED"
            record["result"]["requirements"] = [{**r, "description": "RAG-only suggestion."}
                                                for r in record["result"]["requirements"]]
        write(path, plain, jsonl=True)
        inputs["rag_plans"].unlink()
        write(inputs["rag_plans"], rag, jsonl=True)
        audit = path.with_name("gt_isolation_audit.json")
        write(audit, {"status": "PASS", "gt_used": False, "forbidden_source_values_accessed": False})
        write(path.with_name("bank_manifest.json"), {"format": "relive-claimgen-bank-manifest-v1", "stage": 1,
              "synthetic_test": False, "dry_run": False, "sample_count": len(plain),
              "artifact_sha256": {p.name: digest(p) for p in (path, audit)}})
        cohort = root / "smoke6"
        freeze(**inputs, cohort="smoke6", output_dir=cohort)
        return root, inputs, cohort

    def test_plain_projection_and_replay_when_rag_source_is_absent(self):
        root, paths, cohort = self.sources(abstain=True)
        paths["rag_plans"].unlink()
        exp, run, replay = root / "exp", root / "run", root / "replay"
        prepared = prepare(cohort_dir=cohort, output_dir=exp)
        self.assertEqual((prepared["target_count"], prepared["eligible_targets"], prepared["skipped_source_indices"]), (2, 1, [1]))
        binding = {"experiment_dir": exp, "config_path": MOCK_CONFIG, "cache_dir": root / "cache"}
        backend = RecordingBackend(load_config(MOCK_CONFIG)["backend"])
        result = execute(**binding, output_dir=run, _backend=backend)
        self.assertTrue(result["synthetic_test"])
        self.assertEqual((result["model_calls_made"], result["synthetic_backend_calls"]), (0, 1))
        self.assertEqual(result["outcomes"], {"STRUCTURALLY_VALID": 1, "PLAIN_REQUIREMENTS_UNAVAILABLE": 1})
        req, = backend.requests
        self.assertEqual(req["image_paths"], [])
        self.assertNotIn(SENTINEL, canonical_json(req))
        self.assertNotIn("RAG-only", req["prompt"])
        self.assertIn('"description":"Track the visible marker orientation."', req["prompt"].split(BOUNDARY)[1])
        self.assertNotIn("medical_knowledge", req["prompt"].split(BOUNDARY)[1])
        targets = rows(run / TARGETS)
        self.assertEqual(targets[0]["generation_provenance"]["stage1_requirements_source"], "PLAIN")
        self.assertEqual(targets[0]["claims"][0]["status"], "UNVERIFIED")
        self.assertEqual(targets[1]["skip_reason"], "UNABLE_TO_PLAN")
        self.assertNotIn(SENTINEL, (exp / INPUTS).read_text())
        bad = root / "missing"
        with self.assertRaisesRegex(ValueError, "REPLAY_CACHE_MISSING"):
            execute(**{**binding, "cache_dir": bad}, output_dir=replay, replay_of=run)
        self.assertFalse(bad.exists())
        with patch("sys.argv", ["tal_v43_plain", "replay", "--experiment-dir", str(exp), "--config", str(MOCK_CONFIG),
                                "--cache-dir", str(root / "cache"), "--run-dir", str(run), "--output-dir", str(replay)]):
            with redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(main(), 0)
            self.assertIn('"exact_replay":"PASS"', stdout.getvalue())
        self.assertEqual((run / RAW).read_bytes(), (replay / RAW).read_bytes())
        self.assertEqual((run / TARGETS).read_bytes(), (replay / TARGETS).read_bytes())

    def test_plain_bank_bytes_must_match_frozen_source(self):
        root, paths, cohort = self.sources()
        path = paths["plain_bank"]
        path.write_bytes(path.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "INVALID_STAGE1_BANK"):
            prepare(cohort_dir=cohort, output_dir=root / "exp")
        self.assertFalse((root / "exp").exists())

    def test_same_target_comparison_keeps_review_blind_and_synthetic_label(self):
        root, _, cohort = self.sources()
        exp, orig, run, prior, replay = (root / name for name in ("exp", "orig", "run", "prior", "replay"))
        prepare(cohort_dir=cohort, output_dir=exp)
        prepare_v43(cohort_dir=cohort, output_dir=orig)
        params = {"config_path": MOCK_CONFIG, "cache_dir": root / "cache"}
        backend = FixtureBackend(load_config(MOCK_CONFIG)["backend"])
        execute_v43(**params, experiment_dir=orig, output_dir=prior, _backend=backend)
        execute(**params, experiment_dir=exp, output_dir=run, _backend=backend)
        execute(**params, experiment_dir=exp, output_dir=replay, replay_of=run)
        report = root / "comparison"
        metrics = compare(experiment_dir=exp, run_dir=run, replay_dir=replay, reference_experiment=orig,
                          reference_run=prior, output_dir=report)
        self.assertEqual(metrics["paired_with_plain_and_rag_requirements"], 2)
        self.assertTrue(metrics["synthetic_test"])
        self.assertEqual(metrics["semantic_quality"], "NOT_REVIEWED")
        with (report / "tal_plain_blind_review.csv").open(newline="") as stream:
            review = csv.DictReader(stream)
            self.assertNotIn("arm", review.fieldnames)
            self.assertEqual(len(list(review)), 4)
