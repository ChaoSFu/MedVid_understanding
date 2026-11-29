"""Regression checks for STG JSON syntax, bounded output and actual token filtering."""
from hashlib import sha256
import json
import string
import unittest

from relive.stg_claim_bank_v41.constraint import STGClaimJsonGrammar, completion_errors
from relive.stg_claim_bank_v41.contract import SAME_INSTANCE, VISIBLE
from relive.v2.token_json_constraint import TokenLevelGroundingConstraint


def claim(claim_id, predicate, *links):
    return {"claim_id": claim_id, "predicate": predicate, "requirement_ids": list(links)}


def response(*claims, status="PLANNED", slots=()):
    return json.dumps({"plan_status": status, "claims": claims, "unresolved_slots": slots},
                      separators=(",", ":"))


H1 = claim("H1", VISIBLE, "R1", "R4")
H2 = claim("H2", SAME_INSTANCE, "R4")
VISIBLE_ONLY = response(H1)
TRACKING = response(H1, H2)
BARE_SLOT = VISIBLE_ONLY.replace('"unresolved_slots"', "unresolved_slots")
CLAIMS_START = '{"plan_status":"PLANNED","claims":['
H1_TEXT = json.dumps(H1, separators=(",", ":"))
TAIL = '],"unresolved_slots":[]}'


class _Tokenizer:
    pieces = [*string.printable, CLAIMS_START, H1_TEXT, TAIL, '],unresolved_slots:[]}',
              ',' + H1_TEXT, "<EOS>"]
    vocab_size = len(pieces)
    eos = vocab_size - 1

    def decode(self, ids, **_):
        return "".join(self.pieces[token] for token in ids)


class STGTokenConstraintTests(unittest.TestCase):
    def setUp(self):
        self.tracking = STGClaimJsonGrammar(["R4", "R1"], True)
        self.localize = STGClaimJsonGrammar(["R1", "R4"], False)

    def test_compact_json_has_legal_prefixes_and_eos_only_at_completion(self):
        for raw in (VISIBLE_ONLY, TRACKING, response(status="UNABLE_TO_PLAN"),
                    response(H1, status="INCOMPLETE_PLAN", slots=[
                        {"slot_id": "S1", "purpose": "INSTANCE_ASSOCIATION_PENDING", "status": "UNBOUND"}
                    ])):
            with self.subTest(raw=raw):
                for i, ch in enumerate(raw):
                    self.assertEqual(self.tracking.prefix_state(raw[:i]).status, "PREFIX")
                    self.assertIn(ch, self.tracking.next_characters(raw[:i]))
                self.assertEqual(self.tracking.prefix_state(raw).status, "COMPLETE")
                self.assertEqual(self.tracking.next_characters(raw), set())
        self.assertEqual(self.localize.prefix_state(TRACKING).status, "INVALID")
        self.assertEqual(STGClaimJsonGrammar([], False).prefix_state(response(claim("H1", VISIBLE))).status,
                         "COMPLETE")

    def test_unquoted_field_duplicate_third_claim_and_bad_links_are_impossible(self):
        for raw in (
            BARE_SLOT, TRACKING + "\n", response(H1, H2, claim("H3", VISIBLE)),
            response(H1, claim("H2", VISIBLE)), response(H2), response(status="PLANNED"),
            response(H1, status="UNABLE_TO_PLAN"), response(claim("H1", VISIBLE, "R3")),
            response(claim("H1", VISIBLE, "R1", "R1")), response(claim("H1", VISIBLE, "R4", "R1")),
        ):
            with self.subTest(raw=raw):
                self.assertEqual(self.tracking.prefix_state(raw).status, "INVALID")

    def test_grammar_identity_is_canonical_and_binds_per_sample_choices(self):
        self.assertEqual(self.tracking.identity(), STGClaimJsonGrammar(["R1", "R4"], True).identity())
        self.assertNotEqual(self.tracking.spec_sha256, self.localize.spec_sha256)
        self.assertNotEqual(self.tracking.spec_sha256, STGClaimJsonGrammar(["R2", "R4"], True).spec_sha256)
        for ids in (["R1", "R1"], ["R7"], ["R1\n"]):
            with self.subTest(ids=ids), self.assertRaisesRegex(ValueError, "STG_TOKEN_GRAMMAR_INPUT_INVALID"):
                STGClaimJsonGrammar(ids, False)

    def test_shared_decoder_masks_bad_multichar_tokens_and_forces_eos(self):
        tokenizer = _Tokenizer()
        constraint = TokenLevelGroundingConstraint(self.localize)
        prompt = [tokenizer.pieces.index("x")]
        constraint.prepare(tokenizer, len(prompt), {tokenizer.eos})
        ids = list(prompt)
        for piece in (CLAIMS_START, H1_TEXT, TAIL):
            allowed = constraint.allowed_token_ids(ids)
            self.assertIn(tokenizer.pieces.index(piece), allowed)
            self.assertNotIn(tokenizer.eos, allowed)
            self.assertNotIn(tokenizer.pieces.index('],unresolved_slots:[]}'), allowed)
            self.assertNotIn(tokenizer.pieces.index(',' + H1_TEXT), allowed)
            ids.append(tokenizer.pieces.index(piece))
        self.assertEqual(constraint.allowed_token_ids(ids), [tokenizer.eos])
        metadata = constraint.final_metadata(ids[len(prompt):] + [tokenizer.eos])
        self.assertEqual(metadata["final_prefix_status"], "COMPLETE")
        self.assertIsNone(metadata["constraint_failure"])

    def test_completion_evidence_and_exact_text_are_both_required(self):
        grammar = self.localize
        execution = {
            "grammar_spec_sha256": grammar.spec_sha256,
            "constraint_failure": None,
            "final_prefix_status": "COMPLETE",
            "generated_text_sha256": sha256(VISIBLE_ONLY.encode()).hexdigest(),
        }
        metadata = {"binding": {"grammar_spec_sha256": grammar.spec_sha256}, "execution": execution}
        eos = {"finish_reason": "EOS_TOKEN", "reached_max_new_tokens": False}
        self.assertEqual(completion_errors(grammar, VISIBLE_ONLY, eos, metadata), [])
        self.assertIn("STG_TOKEN_CONSTRAINT_INCOMPLETE_OR_INVALID",
                      completion_errors(grammar, BARE_SLOT, eos, metadata))
        changed = response(H1, status="INCOMPLETE_PLAN")
        self.assertEqual(completion_errors(grammar, changed, eos, metadata),
                         ["STG_TOKEN_CONSTRAINT_TEXT_HASH_MISMATCH"])
        self.assertIn("STG_TOKEN_CONSTRAINT_EOS_NOT_CONFIRMED",
                      completion_errors(grammar, VISIBLE_ONLY, {**eos, "finish_reason": "OTHER_STOP"}, metadata))
        self.assertIn("STG_TOKEN_CONSTRAINT_BINDING_MISMATCH",
                      completion_errors(self.tracking, VISIBLE_ONLY, eos, metadata))
        self.assertEqual(completion_errors(grammar, VISIBLE_ONLY, eos, {"execution": "bad"}),
                         ["STG_TOKEN_CONSTRAINT_METADATA_MISSING"])


if __name__ == "__main__":
    unittest.main()
