"""Paired STG answering, source-frame parity, exact replay, and offline scoring."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from relive.backends.base import Backend
from relive.claim_bank.data import load_runtime, rows
from relive.spatial_reliability.common import sha256_path, write_once
from relive.stg_claim_bank_v41.data import prepare as project_stg
from relive.stg_claim_bank_v41.scope import scope_from_question
from relive.stg_qa_ab.evaluate import evaluate
from relive.stg_qa_ab.protocol import AnswerGrammar, HINT_INSTRUCTIONS, decode_boxes
from relive.stg_qa_ab.runner import replay, run
from relive.stg_spatial_evidence.materialize import (
    FORMAT as PREPARED_FORMAT, TIMEBASE_VERSION, _bind_question, seal_output,
)
from relive.stg_spatial_evidence.runner import FORMAT as SPATIAL_FORMAT, _evidence_row
from relive.storage.artifacts import stable_hash


class _FixtureModel(Backend):
    synthetic = True

    def __init__(self, cfg):
        super().__init__(cfg)
        self.requests = []

    def infer(self, request):
        self.requests.append(request)
        if "GT_SENTINEL" in json.dumps(request):
            raise AssertionError("Reference answer leaked")
        if len(request["image_paths"]) == 1:
            boxes = [None]
        else:
            boxes = [[100, 100, 300, 300], [300, 300, 500, 500] if HINT_INSTRUCTIONS in request["prompt"]
                     else [0, 0, 200, 200]]
        return json.dumps({"boxes": boxes}, separators=(",", ":"))


class AnswerContractTests(unittest.TestCase):
    def test_fixed_order_and_prefix(self):
        grammar = AnswerGrammar(2)
        complete = '{"boxes":[null,[0,1,997,1000]]}'
        self.assertEqual(grammar.prefix_state(complete).status, "COMPLETE")
        for pos, char in enumerate(complete):
            self.assertIn(char, grammar.next_characters(complete[:pos]))
        for bad in ('{"boxes":[null]}', '{"boxes":[null,null,null]}', '{"boxes":[null,[0,0,1,1001]]}',
                    '{"boxes":[null,[01,0,1,1]]}', complete + "x"):
            self.assertEqual(grammar.prefix_state(bad).status, "INVALID", bad)

    def test_incomplete_decoder_record_cannot_admit_a_valid_looking_box(self):
        raw = {"execution_status": "OK", "raw_text": '{"boxes":[[1,2,3,4]]}',
               "constraint_metadata": {"execution": {"final_prefix_status": "COMPLETE"}},
               "generation_metadata": {"finish_reason": "MAX_NEW_TOKENS", "reached_max_new_tokens": True}}
        self.assertEqual(decode_boxes(raw, AnswerGrammar(1), constrained=True),
                         (None, "OUTPUT_TOKEN_LIMIT_OR_UNEXPECTED_STOP"))


class PairedSTGTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.data = self.root / "data"
        self.data.mkdir()
        self.public = self.data / "stg_v41_inputs"
        self.media = self.root / "frames"
        self.media.mkdir()
        cases = (
            (10, "CoPESD", [10, 12], "List the positions of the forceps between 0 and 2 seconds, sampled every 1 second.",
             {"0": [10, 10, 30, 30], "2": [30, 30, 50, 50]}),
            (20, "EgoSurgery", [30], "List the positions of the pen between 0 and 0 seconds, sampled every 1 second.", {}),
        )
        raw, index = [], []
        for rid, dataset, frame_numbers, question, annotation in cases:
            names = [f"{dataset}-{frame}.png" for frame in frame_numbers]
            for name in names:
                Image.new("RGB", (100, 100), (70, 125, 210)).save(self.media / name)
            record = {
                "id": "DUPLICATE_PUBLIC_ID", "qa_type": "stg", "data_source": dataset, "dataset_name": dataset,
                "video": [f"/root/data/{name}" for name in names], "sampled_video_frames": frame_numbers,
                "metadata": {"input_video_start_frame": str(frame_numbers[0]), "input_video_end_frame": str(frame_numbers[-1])},
                "conversations": [{"from": "human", "value": question}, {"from": "gpt", "value": "GT_SENTINEL"}],
                "struc_info": [{"bbox_dict": annotation}],
            }
            index.append({"subset": "stg", "subset_file": "medvidu_trainval_stg.json",
                          "subset_record_index": len(raw), "source_record_index": rid,
                          "source_dataset_sha256": "0" * 64, "source_sample_key": f'medvidu-{"0"*64}-{rid:06d}',
                          "source_record_canonical_sha256": stable_hash(record)})
            raw.append(record)
        self.annotation = self.data / "medvidu_trainval_stg.json"
        self.source_index = self.data / "stg_source_record_index.jsonl"
        write_once(self.annotation, raw)
        write_once(self.source_index, index, jsonl=True)
        project_stg(self.annotation, self.source_index, self.public, expected_count=2)

        spatial = self.root / "old_spatial"
        prepared, full = spatial / "prepared", spatial / "full"
        queries = []
        for item in load_runtime(str(self.public / "runtime_manifest.jsonl")):
            scope = scope_from_question(item["question"])
            label = scope["target_label"]
            claim = {
                "claim_id": "target", "text": f'The target "{label}" is visible at time t.',
                "role": "TARGET", "requires": [], "alternative_to": [],
                "query_binding": {"target_label": label, "kind": "PER_QUERY_TIME", "parameters": ["t"],
                                  "eligible_query_times_seconds": scope["query_times_seconds"],
                                  "basis": "QUESTION_QUERY_GRID", "frame_binding": "UNBOUND"},
            }
            queries.extend({**q, "source_conditioning": "FIXTURE", "source_template_gate_state": "ADMITTED"}
                           for q in _bind_question(item, claim, self.media, {}))
        write_once(prepared / "query_manifest.jsonl", queries, jsonl=True)
        seal_output(prepared, ("query_manifest.jsonl",), format=PREPARED_FORMAT, query_count=len(queries),
                    identity={"timebase_version": TIMEBASE_VERSION, "frame_root": str(self.media),
                              "public_data_manifest_sha256": sha256_path(self.public / "manifest.json")})
        original = []
        for q in queries:
            time = q["query_time_seconds"]
            status, regions = q["binding_status"], []
            if status == "READY" and q["source_record_index"] == 10:
                status = "DEPENDENCY_VERIFIED"
                regions = [[0.05, 0.05, 0.4, 0.4]] if time == 0 else [[0.3, 0.3, 0.5, 0.5]]
            original.append(_evidence_row({"query": q, "status": status, "regions": regions, "trace": [],
                                           "synthetic_test": True, "repair_attempts": 0, "residual_attempts": 0}))
        write_once(full / "evidence.jsonl", original, jsonl=True)
        write_once(full / "runtime_summary.json", {"complete_query_selection": True, "gt_used": False,
                                                   "synthetic_test": True})
        write_once(full / "protocol.json", {"prepared_manifest_sha256": sha256_path(prepared / "manifest.json")})
        seal_output(full, ("evidence.jsonl", "runtime_summary.json", "protocol.json"), format=SPATIAL_FORMAT,
                    execution_mode="run", identity={"selected_query_ids": [q["sample_id"] for q in queries]})
        self.config = self.root / "mock.json"
        write_once(self.config, {"backend": {"kind": "mock", "model": "paired-fixture", "max_retries": 0}})
        self.cache, self.fresh = self.root / "ab_cache", self.root / "ab_run"
        self.run_args = dict(evidence_root=spatial, public_dir=self.public, config_path=self.config,
                             cache_dir=self.cache, output_dir=self.fresh)

    def test_paired_frames_replay_and_eval(self):
        # Verify the runtime can execute with both annotation siblings absent.
        annotation_bytes, index_bytes = self.annotation.read_bytes(), self.source_index.read_bytes()
        self.annotation.unlink()
        self.source_index.unlink()
        model = None

        def fixture(cfg):
            nonlocal model
            model = _FixtureModel(cfg)
            return model

        with patch("relive.stg_qa_ab.runner.make_backend", side_effect=fixture):
            summary = run(**self.run_args)
        self.assertEqual(summary["usage_this_invocation"]["new_calls"], 3)  # One shared request lacks hints.
        self.assertEqual((summary["question_count"], summary["query_count"], summary["ready_query_count"]), (2, 4, 3))
        a, b = model.requests[:2]
        self.assertEqual({k: v for k, v in a.items() if k != "prompt"}, {k: v for k, v in b.items() if k != "prompt"})
        self.assertNotIn("search_regions", a["prompt"])
        self.assertIn("search_regions", b["prompt"])
        answers = rows(self.fresh / "answers.jsonl")
        self.assertEqual(answers[0]["arms"]["A"]["predictions"][1]["status"], "QUERY_TIME_NOT_EXACT")
        self.assertEqual(answers[1]["arms"]["A"]["call"], answers[1]["arms"]["B"]["call"])
        cache_before = {f: sha256_path(f) for f in self.cache.rglob("*") if f.is_file()}
        r = self.root / "replay"
        with patch("relive.stg_qa_ab.runner.make_backend", side_effect=AssertionError("Model load during replay")):
            replay(run_dir=self.fresh, config_path=self.config, cache_dir=self.cache, output_dir=r)
        self.assertEqual(cache_before, {f: sha256_path(f) for f in self.cache.rglob("*") if f.is_file()})
        self.assertEqual((self.fresh / "answers.jsonl").read_bytes(), (r / "answers.jsonl").read_bytes())

        self.annotation.write_bytes(annotation_bytes)
        self.source_index.write_bytes(index_bytes)
        report = evaluate(run_dir=self.fresh, data_dir=self.data, output_dir=self.root / "eval")
        stats = report["overall"]
        self.assertEqual(stats["arms"]["A"]["recall_at_0_5"], 0.5)
        self.assertEqual(stats["arms"]["B"]["recall_at_0_5"], 1.0)
        self.assertEqual(stats["threshold_transitions_a_to_b"], {"1_to_1": 1, "0_to_1": 1})
        self.assertEqual(stats["eval_status_counts"], {"SCORED": 2, "QUERY_TIME_NOT_EXACT": 1, "GT_TIME_MISSING": 1})
        self.assertEqual(stats["b_exact_hint_copy_rate"], 0.5)
        self.assertEqual(report["new_model_calls"], 0)

    def test_mutated_original_frame_fails_before_model_load(self):
        next(self.media.glob("*.png")).write_bytes(b"changed")
        with patch("relive.stg_qa_ab.runner.make_backend", side_effect=AssertionError("Model loaded")):
            with self.assertRaisesRegex(ValueError, "SOURCE_FRAME_MISSING_OR_CHANGED"):
                run(**self.run_args)
        self.assertFalse(self.fresh.exists())
