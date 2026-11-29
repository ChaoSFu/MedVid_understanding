"""TEST_ONLY transport for question-bound STG generation."""
import json

from relive.backends.base import Backend

from .contract import PUBLIC_INPUT_MARKER, SAME_INSTANCE, VISIBLE


class MockAdapter(Backend):
    synthetic = True

    def infer(self, request):
        if request["stage"] != "stage2_stg_query_templates" or request["image_paths"] or request["frame_ids"]:
            raise AssertionError("ONLY_SINGLE_TEXT_GENERATION_ALLOWED")
        self.calls += 1
        public = json.loads(request["prompt"].split(PUBLIC_INPUT_MARKER, 1)[1])
        links = [public["requirements"][0]["requirement_id"]] if public["requirements"] else []
        claims = [{"claim_id": "H1", "predicate": VISIBLE, "requirement_ids": links}]
        if public["same_instance_allowed"]:
            claims.append({"claim_id": "H2", "predicate": SAME_INSTANCE, "requirement_ids": []})
        return json.dumps({"plan_status": "PLANNED", "claims": claims, "unresolved_slots": []})
