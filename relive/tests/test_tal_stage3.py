from pathlib import Path
import json
import tempfile
import unittest

from PIL import Image
from relive.backends.base import Backend
from relive.claim_revalidation.offline import digest, write
from relive.hypothesis_graph.sources import rows
from relive.stage2_single_pass_v41.storage import seal
from relive.storage.artifacts import canonical_json, stable_hash
from relive.tal_stage3.acquisition import COARSE, PACKAGES, parsed, run
from relive.tal_stage3.adapter import as_v2_hypothesis
from relive.tal_stage3.evaluate import evaluate
from relive.tal_stage3.freeze import VERSION
from relive.tal_stage3.media import mapped_pts, media, native_map

CONFIG = Path(__file__).resolve().parents[1] / "configs/hypothesis_graph_stage2_v3_mock.yaml"
DATASET = "b"*64


class Fixture(Backend):
    synthetic = True

    def infer(self, request):
        raise AssertionError("This fixture uses measured visual inference")

    def infer_with_generation_metadata(self, request):
        if "GT_SENTINEL" in canonical_json(request) or len(request["image_paths"])<2:
            raise AssertionError("Fixture expects ordered, GT-free frame inputs")
        data = json.loads(request["prompt"].split("Public input data:\n")[-1])
        candidates = [{"query_id":q["query_id"],"score":.6,"observation":"The synthetic marker moved.",
                       "uncertainty":"Fixture only.","frame_range":[1,len(data["ordered_frames"])]} for q in data["queries"]]
        return {"raw_response":canonical_json({"candidates":candidates}),
                "generation_metadata":{"visual_token_count":32*len(request["frame_ids"]),
                                       "text_input_token_count":100,"generated_token_count":80}}


class Stage3Tests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def _fixtures(self, forbid=False):
        frozen, frames_root = self.root/"freeze",self.root/"frames"
        frozen.mkdir()
        input_rows,media_rows,claims,picks = [],[],[],[]
        for idx in (266,829):
            key = f"medvidu-{DATASET}-{idx:06d}"
            q = "When does the synthetic marker move?"
            src = {"sample_key":key,"source_record_index":idx,"question":q,"question_sha256":stable_hash(q),
                   "target_id":"E1","target_action":"move","qa_type":"tal"}
            input_rows.append(src)
            picks.append({k:src[k] for k in ("sample_key","source_record_index","target_id","target_action")})
            for arm in ("MC0","MC2","SG1"):
                empty = idx==829 and arm=="SG1"
                claims.append({**src,"arm":arm,"status":"MODEL_ABSTAINED" if empty else "STRUCTURALLY_VALID",
                               "claims":[] if empty else [{"claim_id":"E1_C01","status":"UNVERIFIED",
                                                         "target_id":"E1","predicate":"A synthetic marker moves."}]})
            base = f"CoPESD/high_light_images/{idx}"
            images = []
            for order in range(86):
                relative = f"{base}/{order:04d}.jpg"
                path = frames_root/relative
                path.parent.mkdir(parents=True,exist_ok=True)
                Image.new("RGB",(8,8),(idx%255,order,0)).save(path)
                images.append("/root/data/"+relative)
            media_row = {"format":"relive-claimgen-runtime-v1","sample_key":key,"dataset_sha256":DATASET,
                         "source_record_index":idx,"original_sample_id":str(idx),"qa_type":"tal","question":q,
                         "data_source":"CoPESD","dataset_name":"CoPESD","input_issues":[],
                         "metadata":{"video_id":str(idx),"fps":"1.0"},
                         "video":images,"sampled_video_frames":list(range(len(images)))}
            if forbid:
                media_row["metadata"]["ground_truth"] = "GT_SENTINEL"
            media_rows.append({**media_row,"public_record_sha256":stable_hash(media_row)})
        write(frozen/"frozen_tal_inputs.jsonl",input_rows,jsonl=True)
        write(frozen/"frozen_stage2_claim_sets.jsonl",claims,jsonl=True)
        write(frozen/"pilot_membership.jsonl",picks,jsonl=True)
        write(frozen/"stage2_freeze_manifest.json",{"dataset_sha256":DATASET})
        seal(frozen,format=VERSION+"-stage2-freeze")
        runtime = self.root/"runtime.jsonl"
        write(runtime,media_rows,jsonl=True)
        write(runtime.with_suffix(".provenance.json"),{"runtime_sha256":digest(runtime),
              "dataset_sha256":DATASET,"row_count":len(media_rows)})
        return frozen,frames_root,runtime

    def test_bound_irregular_pts_are_never_invented_from_sampler_fps(self):
        d = {"dataset_name":"EgoSurgery","data_source":"EgoSurgery","video":["/root/data/a.jpg","/root/data/b.jpg"],
             "public_record_sha256":"record","sample_key":"sample"}
        with self.assertRaisesRegex(ValueError,"PTS"):
            native_map(d)
        p = {"sample_key":"sample","public_record_sha256":"record","original_video_sha256":"1"*64,
             "original_video_duration_sec":9.5,"frames":[
                {"source_frame_reference":r,"source_frame_index":i,"presentation_timestamp_sec":s}
                for r,i,s in zip(d["video"],(42,65),(4.025,6.777))]}
        self.assertEqual(mapped_pts(d,p)["frames"],[(42,4.025,4.025),(65,6.777,6.777)])
        p["frames"][1]["source_frame_reference"] = "/root/data/other.jpg"
        with self.assertRaisesRegex(ValueError,"BINDING"):
            mapped_pts(d,p)

    def test_reject_gt_sentinel_in_runtime_metadata_before_inference(self):
        frozen, data, runtime = self._fixtures(forbid=True)
        with self.assertRaisesRegex(ValueError,"ALLOWLIST"):
            media(freeze_dir=frozen,runtime=runtime,scope="smoke",frame_root=data,output_dir=self.root/"media")

    def test_prior_candidate_remains_unverified_with_bound_frames(self):
        frozen,data,runtime = self._fixtures()
        media_dir = self.root/"media"
        media(freeze_dir=frozen,runtime=runtime,scope="smoke",frame_root=data,output_dir=media_dir)
        live,replay = self.root/"run",self.root/"replay"
        args = {"freeze_dir":frozen,"media_dir":media_dir,"config":CONFIG,"cache_dir":self.root/"cache"}
        result = run(**args,output_dir=live,_backend=Fixture({"max_retries":0}))
        self.assertTrue(result["synthetic_test"])
        self.assertGreater(result["by_arm"]["EA0"]["tokens"]["visual_token_count"],0)
        self.assertEqual(result["by_arm"]["EA0"]["coarse_requests"],result["by_arm"]["EA2"]["coarse_requests"])
        repeated = run(**args,output_dir=replay,replay_of=live)
        self.assertEqual(repeated["exact_replay"],"PASS")
        self.assertEqual(repeated["model_calls_made"],0)
        self.assertEqual((live/PACKAGES).read_bytes(),(replay/PACKAGES).read_bytes())
        packages = rows(live/PACKAGES)
        self.assertTrue(all(r["claim_id"] is None for r in packages if r["arm"]=="EA0"))
        self.assertEqual([r["search_status"] for r in packages if r["arm"]=="EA3" and r["source_record_index"]==829],
                         ["NO_FROZEN_CLAIMS"])
        self.assertFalse(any(r["arm"]=="EA3" and r["source_record_index"]==829 for r in rows(live/COARSE)))
        pkg = next(r for r in packages if len(r["evidence_candidates"])>1)
        self.assertTrue(all(c["status"]=="UNVERIFIED" for c in pkg["evidence_candidates"]))
        h = as_v2_hypothesis(pkg,pkg["evidence_candidates"][0],requirement_id="R1",clip_origin_sec=0)
        self.assertEqual(h["status"],"CANDIDATE_UNVERIFIED")
        study = evaluate(freeze_dir=frozen,media_dir=media_dir,run_dir=live,replay_dir=replay,output_dir=self.root/"evaluation")
        self.assertEqual(study["engineering_gate"],"PASS")
        self.assertEqual(study["blind_review_status"],"PENDING")
        self.assertEqual(study["loc_accuracy"],"NOT_EVALUATED")
        self.assertTrue((self.root/"evaluation"/"stage3_case_comparison.html").is_file())

    def test_reject_out_of_window_model_index_and_alien_claim(self):
        item = {"query_id":"C1","score":.7,"observation":"A test cue.","uncertainty":"Synthetic.",
                "frame_range":[1,11]}
        c = {"execution_status":"OK","generation_metadata":{},"raw_response":json.dumps({"candidates":[item]})}
        self.assertIn("RANGE",parsed(c,{"C1"},10)[1])
        self.assertIn("UNKNOWN_QUERY_ID",parsed(c,{"C2"},12)[1])
