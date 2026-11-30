"""STG source binding, spatial Adapt routes, and exact read-only replay."""
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from relive.backends.base import Backend
from relive.claim_bank.data import rows
from relive.claim_bank.pipeline import generate
from relive.spatial_reliability.common import sha256_path
from relive.stg_claim_bank_v41.data import prepare as prepare_source
from relive.stg_claim_bank_v41.runner import run as generate_templates
from relive.stg_spatial_evidence.materialize import prepare
from relive.stg_spatial_evidence.runner import run
from relive.storage.artifacts import stable_hash
from relive.storage.cache import BudgetExceeded


ROOT = Path(__file__).resolve().parents[1]


def _proposal(box):
    return json.dumps({"status": "PROPOSED", "bbox_normalized_0_1000": box,
                       "reason": "VISIBLE_EVIDENCE_REGION"}, separators=(",", ":"))


class _SpatialFixture(Backend):
    synthetic = True
    bad_union = False

    def infer(self, request):
        self.calls += 1
        assert "GT_SENTINEL" not in json.dumps(request)
        stage = request["stage"]
        if stage == "relive_spatial_proposal":
            return _proposal([100, 100, 240, 240])
        if stage == "relive_spatial_refine":
            return _proposal([100, 100, 350, 350])
        if stage == "relive_spatial_residual":
            return _proposal([600, 600, 800, 800])
        assert stage == "relive_spatial_verify"
        scope = request["spatial_protocol_identity"]
        variant = scope["verification_mode"]
        forceps = '"forceps"' in request["prompt"]
        if forceps:
            first_region = scope.get("bbox_normalized_0_1_xyxy") == [0.1, 0.1, 0.24, 0.24]
            insufficient = variant == "DROP_TARGET" or (variant == "KEEP_TARGET" and first_region)
        else:
            if self.bad_union and variant == "DROP_UNION":
                return "{}"
            insufficient = variant == "DROP_UNION"
        return json.dumps({"status": "INSUFFICIENT" if insufficient else "SUPPORTED",
                           "observation": "Synthetic test observation.", "frame_index": 0})


class STGSpatialTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        media = self.root / "frames"
        cases = (
            ("CoPESD", [100, 102, 104, 106],
             "List the positions of the forceps between 0 and 6 seconds, sampled every 1 seconds.", {104}),
            ("EgoSurgery", [305, 307, 309],
             "Track the Own hands left from 0.0 to 8.0 seconds, predicting its location every 4 seconds.", set()),
            ("CoPESD", [800, 802],
             "List the positions of the forceps between 0 and 2 seconds, sampled every 2 seconds.", set()),
        )
        raw = []
        for i, (dataset, refs, question, missing) in enumerate(cases):
            folder = Path(dataset) / f"test{i}"
            (media / folder).mkdir(parents=True)
            paths = [folder / f"{frame}.jpg" for frame in refs]
            for frame, name in zip(refs, paths):
                if frame not in missing:
                    Image.new("RGB", (64, 48), (22, 132, 244)).save(media / name)
            raw.append({"id": "DUPLICATE", "qa_type": "stg", "dataset_name": dataset, "data_source": dataset,
                        "video": [str(Path("/root/data") / p) for p in paths], "sampled_video_frames": refs,
                        "metadata": {"input_video_start_frame": str(refs[0]), "input_video_end_frame": str(refs[-1]),
                                     "fps": "123", "hidden": "GT_SENTINEL"},
                        "conversations": [{"from": "human", "value": question},
                                          {"from": "gpt", "value": "GT_SENTINEL"}],
                        "struc_info": "GT_SENTINEL", "RC_info": "GT_SENTINEL"})
        raw_path, map_path, self.data = (self.root / x for x in ("raw.json", "source_index.jsonl", "data"))
        raw_path.write_text(json.dumps(raw))
        mapping = [{"subset": "stg", "subset_record_index": i, "subset_file": raw_path.name,
                    "source_record_index": i + 100, "source_dataset_sha256": "a" * 64,
                    "source_sample_key": f'medvidu-{"a"*64}-{i+100:06d}',
                    "source_record_canonical_sha256": stable_hash(record)} for i, record in enumerate(raw)]
        map_path.write_text("".join(json.dumps(item) + "\n" for item in mapping))
        prepare_source(raw_path, map_path, self.data, expected_count=len(raw))
        stage1 = self.root / "stage1"
        generate(runtime_manifest=str(self.data / "runtime_manifest.jsonl"), output_dir=str(stage1), stage=1,
                 config_path=str(ROOT / "configs/claim_bank_mock_v11.yaml"), cache_dir=str(self.root / "stage1_cache"),
                 protocol_version="v1.1")
        bank, replay = self.root / "claim_run", self.root / "claim_replay"
        kw = dict(data_dir=self.data, stage1_bank=stage1, config_path=ROOT / "configs/stage2_v41_mock.yaml",
                  cache_dir=self.root / "claim_cache", progress_every=0)
        generated = generate_templates(**kw, output_dir=bank)
        self.assertEqual(generated["claim_predicate_counts"], {"TARGET_VISIBLE": 3, "SAME_TARGET_INSTANCE": 1})
        generate_templates(**kw, output_dir=replay, replay_from=bank)
        raw_path.unlink()
        map_path.unlink()
        self.prepared = self.root / "prepared"
        self.prep_args = dict(data_dir=self.data, claim_run_dir=bank, claim_replay_dir=replay,
                              frame_root=media, output_dir=self.prepared)
        self.summary = prepare(**self.prep_args)
        self.config = self.root / "mock.json"
        self.config.write_text(json.dumps({
            "backend": {"kind": "mock", "model": "stg-spatial-test", "max_retries": 0},
            "spatial": {"intervention": {"operator": "opaque_gray", "operator_version": "relive-opaque-gray-hard-mask-v1",
                                         "parameters": {"fill_rgb": [127, 127, 127]}}},
        }))
        self.fresh = self.root / "spatial_run"
        self.run_args = dict(prepared_dir=self.prepared, config_path=self.config,
                             cache_dir=self.root / "spatial_cache", output_dir=self.fresh, progress_every=0)

    def test_prepare_uses_exact_clip_local_time_and_public_projection_only(self):
        self.assertEqual(self.summary["question_count"], 3)
        self.assertEqual(self.summary["excluded_temporal_template_count"], 1)
        self.assertEqual(self.summary["binding_status_counts"],
                         {"READY": 8, "MISSING_FRAME": 1, "QUERY_TIME_NOT_EXACT": 3})
        query_path = self.prepared / "query_manifest.jsonl"
        self.assertNotIn("GT_SENTINEL", query_path.read_text())
        queries = rows(query_path)
        self.assertTrue(all((r["claim_type"], r["predicate"]) == ("OBJECT", "TARGET_VISIBLE") for r in queries))
        self.assertEqual(queries[1]["nearest_frame_reference"], 100)
        self.assertIsNone(queries[1]["frame_path"])
        hand = next(row for row in queries if row["dataset_name"] == "EgoSurgery" and row["query_time_seconds"] == 4)
        self.assertEqual(hand["nearest_frame_reference"], 307)
        self.assertEqual(hand["frame_sha256"], sha256_path(hand["frame_path"]))
        with self.assertRaisesRegex(ValueError, "NEW_OUTPUT"):
            prepare(**self.prep_args)

    def test_both_adapt_routes_and_exact_zero_write_replay(self):
        with patch("relive.stg_spatial_evidence.runner.make_backend", side_effect=_SpatialFixture):
            fresh = run(**self.run_args, questions_per_dataset=1)
        self.assertEqual(fresh["question_count"], 2)
        self.assertEqual(fresh["query_count"], 10)
        self.assertEqual(fresh["spatial_status_counts"], {"DEPENDENCY_VERIFIED": 3, "EVIDENCE_SET_VERIFIED": 3,
                                                          "QUERY_TIME_NOT_EXACT": 3, "MISSING_FRAME": 1})
        self.assertEqual(fresh["sufficiency_repair_attempted"], 3)
        self.assertEqual(fresh["residual_search_attempted"], 3)
        self.assertEqual(fresh["new_verified_count"], 0)
        self.assertEqual(fresh["certificate_writes"], 0)
        evidence = rows(self.fresh / "evidence.jsonl")
        self.assertEqual(evidence[0]["regions"][0]["stage"], "R1")
        self.assertEqual(evidence[0]["evidence_grade"], "MATCHED_CONTROL_DEPENDENCY")
        self.assertEqual(evidence[-1]["evidence_grade"], "UNION_SUPPORTED_WITHOUT_MATCHED_CONTROL")
        self.assertEqual([r["stage"] for r in evidence[-1]["regions"]], ["R0", "R2"])
        cache = self.run_args["cache_dir"]
        before = {p: sha256_path(p) for p in cache.rglob("*") if p.is_file()}
        replay_dir = self.root / "spatial_replay"
        with patch("relive.stg_spatial_evidence.runner.make_backend", side_effect=AssertionError("MODEL_LOAD")):
            replay = run(**{**self.run_args, "output_dir": replay_dir}, questions_per_dataset=1, replay_from=self.fresh)
        self.assertEqual(replay["new_model_calls"], 0)
        self.assertEqual(replay["cache_hits"], fresh["new_model_calls"])
        self.assertEqual(before, {p: sha256_path(p) for p in cache.rglob("*") if p.is_file()})
        for name in ("query_results.jsonl", "evidence.jsonl"):
            self.assertEqual((self.fresh / name).read_bytes(), (replay_dir / name).read_bytes())
        with patch("relive.stg_spatial_evidence.runner.make_backend", side_effect=_SpatialFixture):
            full = run(**{**self.run_args, "output_dir": self.root / "full"})
        self.assertEqual(full["cache_hits"], fresh["new_model_calls"])
        self.assertTrue(full["complete_query_selection"])

    def test_parse_failure_in_drop_union_cannot_admit_an_evidence_set(self):
        class BrokenDrop(_SpatialFixture):
            bad_union = True

        with patch("relive.stg_spatial_evidence.runner.make_backend", side_effect=BrokenDrop):
            summary = run(**self.run_args)
        self.assertEqual(summary["spatial_status_counts"]["TECHNICAL_FAILURE"], 3)
        hand = [r for r in rows(self.fresh / "evidence.jsonl") if r["dataset_name"] == "EgoSurgery"]
        self.assertTrue(all(r["evidence_grade"] == "NO_ADMITTED_EVIDENCE" and not r["regions"] for r in hand))

    def test_replay_missing_raw_record_fails_without_cache_or_model_writes(self):
        with patch("relive.stg_spatial_evidence.runner.make_backend", side_effect=_SpatialFixture):
            run(**self.run_args)
        cache = self.run_args["cache_dir"]
        raw_ref = rows(self.fresh / "query_results.jsonl")[0]["proposal_call"]["raw_response_ref"]
        Path(raw_ref).unlink()
        paths = set(cache.rglob("*"))
        with patch("relive.stg_spatial_evidence.runner.make_backend", side_effect=AssertionError("MODEL_LOAD")):
            with self.assertRaisesRegex(ValueError, "EXACT_REPLAY_CACHE_MISS"):
                run(**{**self.run_args, "output_dir": self.root / "cache_miss"}, replay_from=self.fresh)
        self.assertEqual(paths, set(cache.rglob("*")))

    def test_budget_pause_preserves_completed_queries_and_resumes(self):
        with patch("relive.stg_spatial_evidence.runner.make_backend", side_effect=_SpatialFixture):
            with self.assertRaisesRegex(BudgetExceeded, "NEW_CALL_BUDGET"):
                run(**self.run_args, max_new_calls=11)
            self.assertFalse((self.fresh / "manifest.json").exists())
            summary = run(**self.run_args, resume=True)
        self.assertGreater(summary["resumed_checkpoints"], 0)
        self.assertEqual(summary["cache_hits"], 1)
        self.assertEqual(summary["query_count"], self.summary["query_count"])

    def test_modified_frame_is_rejected_before_backend_initialization(self):
        first = rows(self.prepared / "query_manifest.jsonl")[0]
        Path(first["frame_path"]).write_bytes(b"unexpected")
        with patch("relive.stg_spatial_evidence.runner.make_backend", side_effect=AssertionError("MODEL_LOAD")):
            with self.assertRaisesRegex(ValueError, "SOURCE_FRAME_MISSING_OR_CHANGED"):
                run(**self.run_args)
