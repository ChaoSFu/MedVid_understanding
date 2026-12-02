"""Same-frame 00/10 answering with independent caches and offline scoring."""

from contextlib import redirect_stdout
from io import StringIO
import json
import unittest
from unittest.mock import patch

from RAG.stage1_rag.common import file_hash, jsonl, seal, stable_hash, verify, write_json
from RAG.stage2_rag.arm10 import stage3, stage4
from RAG.stage2_rag.tests import test_arm10_stage3 as fixtures
from relive.backends.base import Backend
from relive.stg_claim_bank_v41.data import prepare as project_stg
from relive.stg_qa_ab.protocol import HINT_INSTRUCTIONS
from relive.stg_spatial_evidence import materialize as frames, runner as spatial


class SpatialModel(fixtures.SpatialFixture):
    def __init__(self, cfg, alternate):
        super().__init__(cfg)
        self.alternate = alternate

    def infer(self, request):
        if self.alternate and request["stage"] == "relive_spatial_refine":
            return '{"status":"PROPOSED","bbox_normalized_0_1000":[100,100,400,400],"reason":"VISIBLE_EVIDENCE_REGION"}'
        return super().infer(request)


class AnswerModel(Backend):
    synthetic = True

    def __init__(self, cfg):
        super().__init__(cfg)
        self.requests = []

    def infer(self, request):
        assert "GT_SENTINEL" not in json.dumps(request)
        self.requests.append(request)
        box = None
        if HINT_INSTRUCTIONS in request["prompt"]:
            box = [100, 100, 400, 400] if "[100,100,400,400]" in request["prompt"] else [100, 100, 350, 350]
        return json.dumps({"boxes": [box] * len(request["image_paths"])}, separators=(",", ":"))


class PairedDownstreamTest(unittest.TestCase):
    def setUp(self):
        fixture = fixtures.Arm10Stage3Test()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.root = root = fixture.root
        self.data = root / "data"
        public = self.data / "stg_v41_inputs"
        self.annotations = self.data / "medvidu_trainval_stg.json"
        self.index = self.data / "stg_source_record_index.jsonl"
        sources = jsonl(fixture.prepare_args["stage2_preflight_dir"] / "inputs.jsonl")
        raw, index = [], []
        for i, source in enumerate(sources):
            record = {"id": "fixture", "qa_type": "stg", "data_source": "CoPESD", "dataset_name": "CoPESD",
                      "video": [f"/root/data/CoPESD/{i}/{n}.jpg" for n in (10, 12)], "sampled_video_frames": [10, 12],
                      "metadata": {"input_video_start_frame": "10", "input_video_end_frame": "12"},
                      "conversations": [{"from": "human", "value": source["question"]}, {"from": "gpt", "value": "GT_SENTINEL"}],
                      "struc_info": [{"bbox_dict": {"0": [6, 4, 23, 17], "2": [6, 4, 23, 17]}}]}
            raw.append(record)
            index.append({"subset": "stg", "subset_file": self.annotations.name, "subset_record_index": i,
                          "source_record_index": i, "source_dataset_sha256": "a" * 64, "source_sample_key": source["sample_key"],
                          "source_record_canonical_sha256": stable_hash(record)})
        write_json(self.annotations, raw)
        write_json(self.index, index, jsonl=True)
        project_stg(self.annotations, self.index, public, expected_count=2)
        baseline = root / "stage3_00"
        prepared00 = baseline / "prepared"
        write_json(prepared00 / "query_manifest.jsonl", fixture.baseline_queries, jsonl=True)
        frames.seal_output(prepared00, ("query_manifest.jsonl",), format=frames.FORMAT, query_count=4, synthetic_test=True,
            identity={"frame_root": str(root / "frames"), "timebase_version": frames.TIMEBASE_VERSION,
                      "public_data_manifest_sha256": file_hash(public / "manifest.json")})
        stage3.prepare(**{**fixture.prepare_args, "baseline_prepared_dir": prepared00})
        for arm, prepared, run in (("00", prepared00, baseline / "full"),
                                   ("10", fixture.bridge / "prepared", root / "stage3_10")):
            with patch.object(spatial, "make_backend", side_effect=lambda cfg: SpatialModel(cfg, arm == "10")):
                spatial.run(prepared_dir=prepared, output_dir=run, config_path=fixture.config, cache_dir=root / ("cache" + arm),
                            progress_every=0)
        self.prepare_args = dict(stage3_00_root=baseline, bridge_dir=fixture.bridge, stage3_10_run_dir=root / "stage3_10",
                                 public_dir=public, output_dir=root / "stage4_input")
        self.run_args = dict(prepared_dir=self.prepare_args["output_dir"], config_path=fixture.config,
                             cache_dir=root / "stage4_cache", output_dir=root / "stage4_fresh")

    def test_paired_hints_full_denominator_exact_replay_and_offline_scoring(self):
        saved = {p: p.read_bytes() for p in (self.annotations, self.index)}
        for p in saved:
            p.unlink()
        report = stage4.prepare(**self.prepare_args)
        self.assertEqual(report["all_queries"]["query_count"], 4)
        self.assertEqual(report["common_stage3_inputs"]["query_count"], 2)
        self.assertEqual(report["all_queries"]["arms"]["10"]["status_counts"]["NO_STAGE2_TEMPLATE"], 2)
        model = AnswerModel({"kind": "mock", "model": "paired-test", "max_retries": 0})
        with patch.object(stage4.qa, "make_backend", return_value=model), redirect_stdout(StringIO()):
            fresh = stage4.run(**self.run_args)
        requests = model.requests
        self.assertEqual(fresh["synthetic_backend_calls"], 4)
        self.assertEqual(requests[0]["image_paths"], requests[1]["image_paths"])
        self.assertEqual(requests[2]["frame_ids"], requests[3]["frame_ids"])
        self.assertIn("[100,100,350,350]", requests[0]["prompt"])
        self.assertNotIn("[100,100,400,400]", requests[0]["prompt"])
        self.assertIn("[100,100,400,400]", requests[1]["prompt"])
        self.assertNotIn("[100,100,350,350]", requests[1]["prompt"])
        self.assertNotIn(HINT_INSTRUCTIONS, requests[3]["prompt"])
        replay_dir = self.root / "stage4_replay"
        with patch.object(stage4.qa, "make_backend", side_effect=AssertionError("UNEXPECTED_MODEL")), redirect_stdout(StringIO()):
            replay = stage4.run(**{**self.run_args, "output_dir": replay_dir}, replay_from=self.run_args["output_dir"])
        self.assertEqual(replay["new_model_calls"], 0)
        self.assertEqual(file_hash(replay_dir / "answers.jsonl"), file_hash(self.run_args["output_dir"] / "answers.jsonl"))
        for p, original in saved.items():
            p.write_bytes(original)
        evaluation = stage4.evaluate(run_dir=self.run_args["output_dir"], data_dir=self.data, output_dir=self.root / "eval")
        self.assertEqual(evaluation["overall"]["scored_gt_queries"], 4)
        self.assertEqual(evaluation["overall"]["arms"]["00"]["recall_at_0_5"], 1.0)
        self.assertEqual(evaluation["overall"]["arms"]["10"]["recall_at_0_5"], 0.5)
        self.assertEqual(evaluation["no_stage2_template_in_10"]["scored_gt_queries"], 2)

    def test_reused_stage3_results_are_refused(self):
        reused = self.root / "reused"
        seal(reused, stage3.REUSE_FORMAT)
        with self.assertRaisesRegex(ValueError, "INDEPENDENT_SEALED_STAGE3_RUN_REQUIRED"):
            stage4.prepare(**{**self.prepare_args, "stage3_10_run_dir": reused})

    def test_identical_qa_inputs_still_execute_in_separate_arms(self):
        stage4.prepare(**self.prepare_args)
        normal = self.run_args["prepared_dir"]
        source = verify(normal, stage4.PREPARED)
        questions = jsonl(normal / "questions.jsonl")[:1]
        for frame in questions[0]["queries"]:
            frame["arms"]["10"] = frame["arms"]["00"]
        same = self.root / "same_inputs"
        write_json(same / "questions.jsonl", questions, jsonl=True)
        seal(same, stage4.PREPARED, **{k: v for k, v in source.items() if k not in {"format", "artifacts"}})
        model = AnswerModel({"kind": "mock", "model": "paired-test", "max_retries": 0})
        with patch.object(stage4.qa, "make_backend", return_value=model), redirect_stdout(StringIO()):
            report = stage4.run(**{**self.run_args, "prepared_dir": same})
        self.assertEqual(len(model.requests), 2)
        self.assertEqual(model.requests[0], model.requests[1])
        self.assertEqual(report["usage_by_arm"]["00"]["new_calls"], 1)
        self.assertEqual(report["usage_by_arm"]["10"]["new_calls"], 1)
