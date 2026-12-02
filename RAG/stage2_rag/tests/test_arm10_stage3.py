"""Replay-backed arm 10 preparation and read-only reuse of actual Stage 3 traces."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from RAG.stage1_rag.common import file_hash, jsonl, seal, stable_hash, write_json
from RAG.stage2_rag import engine, inputs
from RAG.stage2_rag.arm10 import stage3
from relive.backends.base import Backend
from relive.spatial_reliability.common import runtime_gt_audit
from relive.stg_claim_bank_v41.scope import scope_from_question
from relive.stg_spatial_evidence import materialize as frames, runner as spatial


class SpatialFixture(Backend):
    synthetic = True

    def infer(self, request):
        proposal, refine = [100, 100, 240, 240], [100, 100, 350, 350]
        if request["stage"] in {"relive_spatial_proposal", "relive_spatial_refine"}:
            box = proposal if request["stage"] == "relive_spatial_proposal" else refine
            return json.dumps({"status": "PROPOSED", "bbox_normalized_0_1000": box,
                               "reason": "VISIBLE_EVIDENCE_REGION"}, separators=(",", ":"))
        spatial_id = request["spatial_protocol_identity"]
        variant = spatial_id["verification_mode"]
        initial = spatial_id["bbox_normalized_0_1_xyxy"] == [0.1, 0.1, 0.24, 0.24]
        insufficient = variant == "DROP_TARGET" or (variant == "KEEP_TARGET" and initial)
        return json.dumps({"status": "INSUFFICIENT" if insufficient else "SUPPORTED", "observation": "Fixture.", "frame_index": 0})


class Arm10Stage3Test(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name).resolve()
        self.baseline = root / "00_prepared"
        media = root / "frames"
        questions = []
        self.baseline_queries = []
        for i in range(2):
            key = f'medvidu-{"a" * 64}-{i:06d}'
            text = "List the positions of the forceps between 0 and 2 seconds, sampled every 2 seconds."
            scope = scope_from_question(text)
            requirements = [{"requirement_id": "R1", "description": "Locate the forceps.", "type": "OBJECT",
                             "evidence_type": "SPATIAL", "importance": "REQUIRED"}] if i == 0 else []
            status = "PLANNED" if i == 0 else "UNABLE_TO_PLAN"
            questions.append({"sample_key": key, "source_record_index": i, "qa_type": "stg", "question": text,
                              "query_scope": scope, "stage1": {"1": {"status": status, "requirements": requirements,
                                                                       "requirements_sha256": stable_hash(requirements)}}})
            relpaths = [Path("CoPESD") / str(i) / f"{n}.jpg" for n in (10, 12)]
            for relpath in relpaths:
                path = media / relpath
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (64, 48), (48, 30, 10)).save(path)
            runtime = {"sample_key": key, "source_record_index": i, "dataset_name": "CoPESD", "question": text,
                       "sampled_video_frames": [10, 12], "video": [str(Path("/root/data") / p) for p in relpaths],
                       "metadata": {"input_video_start_frame": "10", "input_video_end_frame": "12"}}
            template = {"claim_id": "H1", "role": "TARGET", "requires": [], "alternative_to": [],
                        "text": 'The target "forceps" is visible at time t.',
                        "query_binding": {"target_label": "forceps", "kind": "PER_QUERY_TIME", "parameters": ["t"],
                                          "eligible_query_times_seconds": [0.0, 2.0], "basis": "QUESTION_QUERY_GRID",
                                          "frame_binding": "UNBOUND"}}
            self.baseline_queries.extend({**row, "source_conditioning": "QUESTION_ONLY_UPSTREAM_UNPLANNED",
                                          "source_template_gate_state": "ACCEPTED_STRUCTURAL"}
                                         for row in frames._bind_question(runtime, template, media, {}))
        write_json(self.baseline / "query_manifest.jsonl", self.baseline_queries, jsonl=True)
        frames.seal_output(self.baseline, ("query_manifest.jsonl",), format=frames.FORMAT,
                           identity={"frame_root": str(media), "timebase_version": frames.TIMEBASE_VERSION},
                           synthetic_test=True, query_count=4)
        backend = {"kind": "mock", "model": "mock-stg-stage3", "max_retries": 0, "rules": []}
        preflight = root / "stage2_preflight"
        write_json(preflight / "inputs.jsonl", questions, jsonl=True)
        write_json(preflight / "config.json", {"framework_version": "ReliVE-v1", "backend": backend})
        seal(preflight, inputs.PREFLIGHT, sample_count=2, arms=["10"], synthetic_test=True,
             stage1_comparison="FROZEN_RAG_STAGE1_SINGLE_ARM", protocol_sha256=stable_hash(engine.experiment_protocol()))
        run, replay = root / "stage2_run", root / "stage2_replay"
        with redirect_stdout(StringIO()):
            engine.run(preflight, "10", root / "stage2_cache", run)
            engine.run(preflight, "10", root / "stage2_cache", replay, replay_from=run)
        self.bridge = root / "bridge"
        self.prepare_args = dict(stage2_preflight_dir=preflight, stage2_run_dir=run, stage2_replay_dir=replay,
                                 baseline_prepared_dir=self.baseline, output_dir=self.bridge)
        self.config = root / "spatial_config.json"
        write_json(self.config, {"backend": backend, "spatial": {"intervention": {"operator": "opaque_gray",
            "operator_version": "relive-opaque-gray-hard-mask-v1", "parameters": {"fill_rgb": [127, 127, 127]}}}})

    def test_prepared_runtime_runs_original_adapt_and_keeps_all_denominators(self):
        summary = stage3.prepare(**self.prepare_args)
        self.assertEqual((summary["full_question_count"], summary["full_query_count"]), (2, 4))
        self.assertEqual((summary["question_count"], summary["ready_query_count"]), (1, 2))
        self.assertEqual(summary["stage2_query_status_counts"], {"GENERATED": 2, "UPSTREAM_NOT_PLANNED": 2})
        queries, _ = frames.load_prepared(self.bridge / "prepared")
        self.assertEqual([q["sample_id"] for q in queries], [q["sample_id"] for q in self.baseline_queries[:2]])
        self.assertTrue(all(q["source_conditioning"] == "FROZEN_REQUIREMENTS" for q in queries))
        self.assertEqual(runtime_gt_audit(queries)["status"], "PASS")
        with patch.object(spatial, "make_backend", side_effect=SpatialFixture):
            run = spatial.run(prepared_dir=self.bridge / "prepared", config_path=self.config,
                              cache_dir=self.root / "cache10", output_dir=self.root / "run10", progress_every=0)
        self.assertEqual(run["sufficiency_repair_attempted"], 2)
        self.assertEqual(run["spatial_status_counts"], {"DEPENDENCY_VERIFIED": 2})

    def test_readonly_baseline_reuse_preserves_adapt_and_skipped_queries(self):
        stage3.prepare(**self.prepare_args)
        old = self.root / "old00"
        with patch.object(spatial, "make_backend", side_effect=SpatialFixture):
            spatial.run(prepared_dir=self.baseline, config_path=self.config, cache_dir=self.root / "cache00",
                        output_dir=old, progress_every=0)
        before = {p: file_hash(p) for folder in (self.baseline, old, self.root / "cache00")
                  for p in folder.rglob("*") if p.is_file()}
        output = self.root / "reuse10"
        args = dict(bridge_dir=self.bridge, baseline_run_dir=old, config_path=self.config, output_dir=output)
        with patch.object(spatial, "make_backend", side_effect=AssertionError("MODEL_LOAD")):
            report = stage3.reuse(**args)
        self.assertEqual(report["new_model_calls"], 0)
        self.assertEqual(report["cache_writes"], 0)
        self.assertEqual(report["spatial_status_counts_all_queries"], {"DEPENDENCY_VERIFIED": 2, "NO_STAGE2_TEMPLATE": 2})
        self.assertEqual(report["sufficiency_repair_attempted"], 2)
        self.assertEqual(before, {p: file_hash(p) for p in before})
        self.assertEqual(jsonl(output / "evidence.jsonl")[0]["regions"], jsonl(old / "evidence.jsonl")[0]["regions"])
        self.assertTrue(all(not row["has_regions"] for row in jsonl(output / "coverage_results.jsonl") if row["query_id"] is None))
        changed = self.root / "changed_config.json"
        config = json.loads(self.config.read_text())
        config["backend"]["model"] = "different-model"
        write_json(changed, config)
        with self.assertRaisesRegex(ValueError, "BASELINE_STAGE3_CONFIG_CODE_OR_COHORT_MISMATCH"):
            stage3.reuse(**{**args, "config_path": changed, "output_dir": self.root / "rejected"})

    def test_rejects_non_replay_and_mismatched_query_grid(self):
        with self.assertRaisesRegex(ValueError, "STAGE2_FRESH_REPLAY_BINDING_MISMATCH"):
            stage3.prepare(**{**self.prepare_args, "stage2_replay_dir": self.prepare_args["stage2_run_dir"]})
        plans = jsonl(self.prepare_args["stage2_run_dir"] / "claim_bank.jsonl")
        changed = [{**self.baseline_queries[0], "query_time_seconds": 1.0}, *self.baseline_queries[1:]]
        with self.assertRaisesRegex(ValueError, "BASELINE_TARGET_OR_QUERY_GRID_MISMATCH"):
            stage3.bind_queries(plans, changed)
