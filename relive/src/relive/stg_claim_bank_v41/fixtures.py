"""TEST_ONLY transport for question-bound STG generation."""
from hashlib import sha256
import json

from relive.backends.base import Backend

from .contract import PUBLIC_INPUT_MARKER, SAME_INSTANCE, VISIBLE


class MockAdapter(Backend):
    synthetic = True

    def infer(self, request):
        raise AssertionError("UNCONSTRAINED_STG_INFERENCE_FORBIDDEN")

    def infer_with_token_constraint(self, request, constraint):
        if request["stage"] != "stage2_stg_query_templates" or request["image_paths"] or request["frame_ids"]:
            raise AssertionError("ONLY_SINGLE_TEXT_GENERATION_ALLOWED")
        self.calls += 1
        public = json.loads(request["prompt"].split(PUBLIC_INPUT_MARKER, 1)[1])
        links = [public["requirements"][0]["requirement_id"]] if public["requirements"] else []
        claims = [{"claim_id": "H1", "predicate": VISIBLE, "requirement_ids": links}]
        if public["same_instance_allowed"]:
            claims.append({"claim_id": "H2", "predicate": SAME_INSTANCE, "requirement_ids": []})
        raw = json.dumps({"plan_status": "PLANNED", "claims": claims, "unresolved_slots": []},
                         separators=(",", ":"))
        grammar = constraint.grammar
        return {
            "raw_response": raw,
            "generation_metadata": {"finish_reason": "EOS_TOKEN", "reached_max_new_tokens": False},
            "constraint_metadata": {
                "binding": {"grammar_spec_sha256": grammar.spec_sha256},
                "execution": {
                    "grammar_spec_sha256": grammar.spec_sha256,
                    "constraint_failure": None,
                    "final_prefix_status": grammar.prefix_state(raw).status,
                    "generated_text_sha256": sha256(raw.encode("utf-8")).hexdigest(),
                },
                "synthetic_test": True,
            },
        }
