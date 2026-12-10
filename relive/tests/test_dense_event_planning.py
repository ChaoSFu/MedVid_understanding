from pathlib import Path
import csv
import json
import tempfile
import unittest

from relive.backends.base import Backend
from relive.claim_revalidation.offline import write
from relive.hypothesis_graph.sources import rows
from relive.stage2_single_pass_v41.storage import seal
from relive.storage.artifacts import canonical_json, stable_hash
from relive.tal_v43.contract import BOUNDARY
from relive.dense_event_planning.inputs import VERSION, _legal_events, associate, public_event_set
from relive.dense_event_planning.runner import EVENTS, RAW, event_input, request, run
from relive.dense_event_planning.review import EVENT_FORM, evaluate


CONFIG = Path(__file__).resolve().parents[1] / "configs/hypothesis_graph_stage2_v3_mock.yaml"


class Fixture(Backend):
    synthetic = True

    def infer(self, request):
        if request["image_paths"] or request["frame_ids"] or "GT_SENTINEL" in canonical_json(request):
            raise AssertionError("Only public text should be presented")
        event = json.loads(request["prompt"].split(BOUNDARY)[-1])["target_action"]
        return canonical_json({"claims":[{"predicate":f"A visible marker moves during {event}."}]})


class DenseTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def _question(self, index=1):
        q = "Find all occurrences of ['grasp', 'grasp with forceps']. Return start/end times and a caption."
        kind, result = public_event_set(q, "dense_captioning_gpt")
        req = {"description":"Locate grasp with forceps in the visible clip.","requirement_id":"R1",
               "importance":"REQUIRED","type":"ACTION","evidence_type":"TEMPORAL"}
        return {"sample_key":f"public-{index}","source_record_index":index,"qa_type":"dense_captioning_gpt",
                "question":q,"question_sha256":stable_hash(q),"events":result["event_targets"],"task_type":kind,
                "mapping":[associate(req,result["event_targets"])]}

    def test_extraction_types_repeated_legal_events_and_requirement_isolation(self):
        q = self._question()
        self.assertEqual(q["task_type"],"B")
        self.assertEqual(public_event_set("Find all occurrences of ['moving arm']. For each, output the timestamps.",
                                          "dense_captioning_gpt")[0],"A")
        self.assertEqual(public_event_set("Find and describe the main events.", "dense_captioning_gemini")[0],"C")
        self.assertEqual(q["mapping"][0]["target_ids"],["E2"])
        self.assertEqual(associate({"description":"Compare grasp and grasp with forceps.","requirement_id":"R2"},q["events"])["status"],
                         "MULTIPLE_EXPLICIT_TARGETS")
        repeated = "Find all occurrences of ['grasp', 'grasp']. For each, output timestamps."
        _, marks = public_event_set(repeated,"dense_captioning_gpt")
        base = marks["event_targets"][0]
        extra = {**base,"event_id":"E2","source_span":base["duplicate_source_spans"][0],"duplicate_source_spans":[]}
        self.assertEqual(len(_legal_events(repeated,[base,extra],marks["event_targets"])),2)
        first = event_input({**q,"answer":"GT_SENTINEL","gt_box":"GT_SENTINEL"},q["events"][0])
        second = event_input(q,q["events"][1])
        for arm in ("DC1","DC2","DC3"):
            model = request(first,arm,{})
            self.assertNotIn("GT_SENTINEL",canonical_json(model))
            self.assertEqual(model["image_paths"],[])
            model_payload = json.loads(model["prompt"].split(BOUNDARY)[1])
            self.assertNotIn("requirements",model_payload)
            second_payload = json.loads(request(second,arm,{})["prompt"].split(BOUNDARY)[1])
            self.assertEqual("requirements" in second_payload,arm!="DC1")

    def test_one_event_one_binding_and_exact_replay(self):
        q = self._question()
        exp = self.root/"experiment"
        exp.mkdir()
        write(exp/"questions.jsonl",[q],jsonl=True)
        seal(exp,format=VERSION+"-experiment",
             binding={"scope":"smoke","question_count":1,"event_count":2,"planned_call_ceiling":6,"audit_seal":"fixture"})
        kwargs = {"experiment_dir":exp,"config":CONFIG,"cache_dir":self.root/"cache"}
        first = run(**kwargs,output_dir=self.root/"run",_backend=Fixture({"max_retries":0}))
        replay = run(**kwargs,output_dir=self.root/"replay",replay_of=self.root/"run")
        self.assertTrue(first["synthetic_test"])
        self.assertEqual(replay["exact_replay"],"PASS")
        self.assertEqual(replay["model_calls_made"],0)
        actual = rows(self.root/"run"/EVENTS)
        self.assertEqual(len(actual),6)
        self.assertTrue(all(c["target_id"]==r["target_id"] and c["status"]=="UNVERIFIED"
                            for r in actual for c in r["claims"]))
        self.assertEqual((self.root/"run"/RAW).read_bytes(),(self.root/"replay"/RAW).read_bytes())
        result = evaluate(experiment_dir=exp,run_dir=self.root/"run",replay_dir=self.root/"replay",output_dir=self.root/"evaluation")
        self.assertEqual(result["engineering_gate"],"PASS")
        self.assertEqual(result["semantic_review"],"PENDING")
        with (self.root/"evaluation"/EVENT_FORM).open() as f:
            grades=list(csv.DictReader(f))
        self.assertEqual(len(grades),6)
        self.assertNotIn("arm",grades[0])
        self.assertFalse(result["gt_used"])

    def test_asserting_video_fact_and_model_owned_target_are_rejected(self):
        from relive.dense_event_planning.runner import parsed
        q = self._question()
        e = event_input(q,q["events"][0])
        c = {"execution_status":"OK","failure_reason":None,"generation_metadata":{},
             "prompt_sha256":"opaque","raw_response_sha256":"opaque"}
        response = parsed(e,"DC3",{**c,"raw_response":'{"claims":[{"predicate":"This video shows grasp."}]}'})
        self.assertTrue(response["observed_video_assertion_detected"])
        self.assertEqual(response["claims"],[])
        response = parsed(e,"DC3",{**c,"raw_response":'{"claims":[{"predicate":"A marker moves.", "target_id":"E2"}]}'})
        self.assertEqual(response["claims"],[])
        self.assertEqual(response["target_id"],"E1")
