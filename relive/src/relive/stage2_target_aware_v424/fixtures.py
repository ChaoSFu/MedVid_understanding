"""Synthetic transport used to test the constrained run and replay path."""

from hashlib import sha256
import json

from relive.stage2_target_aware_v422.runner import SmokeBackend
from relive.storage.artifacts import canonical_json


class MockAdapter(SmokeBackend):
    def infer(self, request):
        raise AssertionError("UNCONSTRAINED_STAGE2_INFERENCE_FORBIDDEN")

    def infer_with_token_constraint(self, request, constraint):
        payload = json.loads(super().infer(request))
        for group in payload["claims"].values():
            for claim in group:
                del claim["requires"], claim["alternative_to"]
        raw = canonical_json(payload)
        grammar = constraint.grammar
        return {"raw_response": raw,
                "generation_metadata": {"finish_reason": "EOS_TOKEN", "reached_max_new_tokens": False},
                "constraint_metadata": {"binding": {"grammar_spec_sha256": grammar.spec_sha256},
                    "execution": {"grammar_spec_sha256": grammar.spec_sha256, "constraint_failure": None,
                                  "final_prefix_status": grammar.prefix_state(raw).status,
                                  "generated_text_sha256": sha256(raw.encode("utf-8")).hexdigest()},
                    "synthetic_test": True}}
