"""Paired TAL prompt parity, exposure, full candidate retention, and blind review."""

import csv
from contextlib import redirect_stdout
import io
import json
import unittest
from unittest.mock import patch

from relive.backends.base import Backend
from relive.claim_revalidation.offline import write
from relive.config import load_config
from relive.hypothesis_graph.sources import rows
from relive.stage2_target_aware_v42.sources import write_csv
from relive.storage.artifacts import canonical_json
from relive.tal_v43 import contract as legacy
from relive.tal_v43_mc.__main__ import main
from relive.tal_v43_mc.contract import PROMPT, audit, request
from relive.tal_v43_mc.review import CLAIM_FLAGS, CLAIM_FORM, TARGET_FORM, evaluate
from relive.tal_v43_mc.workflow import INPUTS, RAW, TARGETS, prepare, run

from tests import test_tal_v43_plain as plain_fixtures
from tests.test_stage2_target_aware_v42 import MOCK_CONFIG, SENTINEL


class FixtureIndex:
    manifest = {"synthetic_test": True, "source_library_sha256": "fixture", "knowledge_policy": "TEST_ONLY"}

    def retrieve(self, question, qa_type):
        assert qa_type == "tal"
        card = {"chunk_id": "card-1", "entity_name": "Marker", "text": "A fixture card about marker alignment.",
                "source_refs": [{"source_id": "fixture", "page_start": 1}], "review_status": "pending",
                "source_fact_secret": SENTINEL}
        if question.endswith("0"):
            return {"query_terms": ["marker"], "ranked_candidates": [], "provided_cards": [card],
                    "selected": [{"chunk_id": "card-1", "matched_terms": ["marker"]}]}
        return {"query_terms": ["marker"], "ranked_candidates": [], "provided_cards": [], "selected": []}


class FixtureBackend(Backend):
    synthetic = True

    def infer(self, model_request):
        return self.infer_with_generation_metadata(model_request)["raw_response"]

    def infer_with_generation_metadata(self, model_request):
        self.calls += 1
        assert not model_request["image_paths"] and not model_request["frame_ids"]
        assert SENTINEL not in canonical_json(model_request)
        prompt = model_request["prompt"]
        payload = json.loads(prompt.split(legacy.BOUNDARY)[1])
        assert set(payload) <= {"question", "target_action", "requirements", "medical_knowledge"}
        texts = ["The marker changes orientation."]
        if prompt.startswith(PROMPT.read_text().strip()):
            texts.append("The target action occurs twice.")
            texts.append("The marker moves relative to the reference surface.")
        return {"raw_response": canonical_json({"claims": [{"predicate": t} for t in texts]}),
                "generation_metadata": {"input_token_count": 42, "generated_token_count": 15,
                                        "finish_reason": "EOS_TOKEN", "reached_max_new_tokens": False}}


class MultiClaimTests(unittest.TestCase):
    def setUp(self):
        self.root, _, self.cohort = plain_fixtures.PlainTalTests.sources(self, abstain=True)
        self.exp = self.root / "exp"
        index = self.root / "index"
        index.mkdir()
        write(index / "manifest.json", FixtureIndex.manifest)
        self.prepared = prepare(cohort_dir=self.cohort, index_dir=index, output_dir=self.exp, _index=FixtureIndex())
        self.binding = {"experiment_dir": self.exp, "config": MOCK_CONFIG, "cache_dir": self.root / "cache"}

    def test_cli_reports_placement_failure_kind_without_raw_cause(self):
        def fail_placement(**_kwargs):
            try:
                raise RuntimeError("CUDA out of memory. Internal diagnostic details.")
            except RuntimeError as cause:
                raise RuntimeError("LOCAL_HF_MODEL_PLACEMENT_FAILURE") from cause

        args = ["run", "--experiment-dir", "inputs", "--config", "config", "--cache-dir", "cache", "--output-dir", "out"]
        with patch("relive.tal_v43_mc.__main__.run", side_effect=fail_placement), redirect_stdout(io.StringIO()) as log:
            self.assertEqual(main(args), 2)
        result = json.loads(log.getvalue())
        self.assertEqual(result["placement_diagnostic"], "CUDA_OUT_OF_MEMORY")
        self.assertEqual(result["status"], "FAIL")
        self.assertNotIn("Internal diagnostic details", log.getvalue())

    def test_prompt_parity_and_unexposed_variants(self):
        exposed, missing = rows(self.exp / INPUTS)
        base = request(exposed, "MC0", {})
        self.assertEqual(base["prompt"], legacy.request(exposed, "T3", {})["prompt"])
        self.assertEqual(request(missing, "MC1", {}), request(missing, "MC2", {}))
        self.assertEqual(request(missing, "MC1", {}), request(missing, "MC3", {}))
        for arm, expected_fields in (("MC2", {"requirements"}), ("MC3", {"medical_knowledge"})):
            payload = json.loads(request(exposed, arm, {})["prompt"].split(legacy.BOUNDARY)[1])
            self.assertEqual(set(payload) - {"question", "target_action"}, expected_fields)
            self.assertNotIn(SENTINEL, canonical_json(payload))
        self.assertNotIn("token_constraint", base)
        self.assertEqual(audit(MOCK_CONFIG)["parser_and_structural_gate_probe"], {"submitted": 6, "retained": 6})

    def generate_and_replay(self):
        live_dir, replay_dir = self.root / "run", self.root / "replay"
        backend = FixtureBackend(load_config(MOCK_CONFIG)["backend"])
        fresh = run(**self.binding, output_dir=live_dir, _backend=backend)
        self.assertEqual(fresh["usage"]["calls"], 6)
        self.assertEqual(backend.calls, 6)
        self.assertEqual(fresh["identical_requests_reused"], 2)
        repeated = run(**self.binding, output_dir=replay_dir, replay_of=live_dir)
        self.assertEqual((repeated["exact_replay"], repeated["model_calls_made"], repeated["cache_writes"]), ("PASS", 0, 0))
        self.assertEqual(repeated["usage"]["cache_hits"], 6)
        self.assertEqual(repeated["synthetic_backend_calls"], 0)
        self.assertEqual((live_dir / RAW).read_bytes(), (replay_dir / RAW).read_bytes())
        self.assertEqual((live_dir / TARGETS).read_bytes(), (replay_dir / TARGETS).read_bytes())
        return {"experiment_dir": self.exp, "run_dir": live_dir, "replay_dir": replay_dir}

    def test_raw_candidates_survive_and_accepted_claims_remain_unverified(self):
        self.assertEqual(self.prepared["maximum_distinct_requests"], 6)
        with self.assertRaisesRegex(ValueError, "FIXTURE_BACKEND"):
            run(**self.binding, output_dir=self.root / "unexpected")
        paths = self.generate_and_replay()
        data = rows(paths["run_dir"] / TARGETS)
        sample = data[1]
        self.assertEqual(sample["arm"], "MC1")
        self.assertEqual((len(sample["candidates"]), len(sample["claims"])), (3, 2))
        self.assertEqual(sample["candidates"][1]["structural_errors"], ["ACTUAL_EVENT_OCCURRENCE_COUNT"])
        self.assertEqual([c["claim_id"] for c in sample["claims"]], ["E1_C01", "E1_C03"])
        self.assertTrue(all(c["status"] == "UNVERIFIED" for row in data for c in row["claims"]))
        self.assertTrue(all(c["status"] == "UNVERIFIED" for row in data for c in row["candidates"]))

    def test_separate_blind_review_metrics_exposure_and_validation(self):
        paths = self.generate_and_replay()
        blind = self.root / "blind"
        empty = evaluate(**paths, output_dir=blind)
        self.assertEqual(empty["semantic_status"], "SYNTHETIC_ENGINEERING_ONLY")
        self.assertEqual(empty["paired_contrasts"]["STAGE1_REQUIREMENTS"]["exposed_target_pairs"], 1)
        self.assertEqual(empty["paired_contrasts"]["DIRECT_RAG"]["exposed_target_pairs"], 1)
        self.assertIsNone(empty["by_arm"]["MC1"]["target_level"]["action_level_discriminability"]["mean"])
        self.assertEqual(empty["unique_generation_cost"]["tokens"]["input_token_count"]["total"], 6 * 42)
        self.assertEqual(empty["claim_review_total"], 20)
        self.assertEqual(empty["target_review_total"], 8)
        for form in (CLAIM_FORM, TARGET_FORM):
            with (blind / form).open(newline="") as stream:
                reader = csv.DictReader(stream)
                fields, data = reader.fieldnames, list(reader)
            self.assertFalse({"arm", "sample_key", "requirements", "source_record_index"} & set(fields))
            for record in data:
                record.update(reviewer_id="fixture", reviewer_type="HUMAN")
                if form == CLAIM_FORM:
                    record.update(dict.fromkeys(CLAIM_FLAGS, "NO"))
                    record["independently_testable"] = record["independent_evidence_value"] = "YES"
                else:
                    count = len(json.loads(record["claims_json"]))
                    record.update(dict.fromkeys(("observability", "relevance", "atomicity", "discriminability", "knowledge_consistency",
                                                  "specificity", "non_redundancy", "visual_semantic_coverage"), str(count)))
                    record.update(semantic_usability="USABLE", complementarity="1" if count > 1 else "")
            write_csv(self.root / form, data, fields)
        result = evaluate(**paths, output_dir=self.root / "reviewed", claim_review_csv=self.root / CLAIM_FORM,
                          target_review_csv=self.root / TARGET_FORM)
        delta = result["paired_contrasts"]["PROMPT"]["variant_minus_baseline"]
        self.assertEqual(delta["visual_semantic_coverage"]["mean"], 1)
        self.assertEqual(delta["independent_evidence_count"]["mean"], 1)
        self.assertEqual(result["by_arm"]["MC1"]["claim_level"]["human_reviewed_claims"], 6)
        self.assertEqual(result["by_arm"]["MC1"]["target_level"]["human_reviewed_targets"], 2)
        self.assertEqual(result["semantic_status"], "SYNTHETIC_ENGINEERING_ONLY")
        edited = self.root / CLAIM_FORM
        original = edited.read_text()
        edited.write_text(original.replace("The marker changes orientation.", "Changed candidate."))
        with self.assertRaisesRegex(ValueError, "BLINDED_REVIEW_ROW_CHANGED"):
            evaluate(**paths, output_dir=self.root / "bad", claim_review_csv=edited)
