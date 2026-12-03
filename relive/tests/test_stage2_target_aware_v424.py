"""Regression tests for Stage 2 format enforcement and exact replay."""

from copy import deepcopy
from hashlib import sha256
import string
import unittest
from unittest.mock import patch

from relive.claim_revalidation.offline import digest
from relive.hypothesis_graph.sources import rows
from relive.stage2_target_aware_v42.sources import TASKS
from relive.stage2_target_aware_v422.contract import EXAMPLE
from relive.stage2_target_aware_v423.batch import freeze_batch
from relive.stage2_target_aware_v424 import batch
from relive.stage2_target_aware_v424.constraint import Stage2TokenConstraint, TokenVocabulary
from relive.stage2_target_aware_v424.contract import completion_errors, prompt_for
from relive.stage2_target_aware_v424.grammar import Stage2Grammar
from relive.storage.artifacts import canonical_json
from tests import test_stage2_target_aware_v42 as v42
from tests import test_stage2_target_aware_v423_batch as v423


def make_call(grammar, raw):
    return {"execution_status": "OK", "raw_response": raw, "raw_response_sha256": sha256(raw.encode()).hexdigest(),
            "generation_metadata": {"finish_reason": "EOS_TOKEN", "reached_max_new_tokens": False},
            "constraint_metadata": {"binding": {"grammar_spec_sha256": grammar.spec_sha256},
                "execution": {"grammar_spec_sha256": grammar.spec_sha256, "constraint_failure": None,
                              "final_prefix_status": "COMPLETE", "generated_text_sha256": sha256(raw.encode()).hexdigest()}}}


class GrammarTests(unittest.TestCase):
    def setUp(self):
        self.grammar = Stage2Grammar()

    def test_regressions_from_all_eight_stage2_responses(self):
        bad = deepcopy(EXAMPLE)
        bad["claims"]["RELATION"] = []
        bad["claims"]["ACTION"] = []
        failures = {1370: canonical_json(bad)}
        keys = {2923: ["TEMPORAL_EVENT"], 3120: ["TEMPORAL_EVENT"], 3486: ["TEMPORAL_EVENT", "OBJECT"],
                3721: ["OBJECT", "STATIC_RELATION"], 3959: ["TEMPORAL_EVENT"]}
        for index, types in keys.items():
            failures[index] = canonical_json({"claims": {**dict.fromkeys(types, []), "unresolved_targets": []}})
        for index, bad_target in {3433: {"target_id": "E1", "role": "DISAMBIGUATOR", "text": "A marker moves.",
                                        "target_ids": ["E1"], "requirement_ids": []},
                                  3608: {"target_id": "E2", "role": "TARGET", "reason": "INSUFFICIENT_INPUT",
                                         "detail": "The cue is underspecified."}}.items():
            bad = {**EXAMPLE, "unresolved_targets": [bad_target]}
            nested = canonical_json(bad["claims"])
            # A closing brace alone cannot resolve the invalid metadata item.
            failures[index] = canonical_json(bad).replace('"claims":' + nested, '"claims":' + nested[:-1], 1)
            self.assertEqual(self.grammar.prefix_state(canonical_json(bad)).status, "INVALID")
        self.assertEqual(sorted(failures), list(batch.FAILURE8))
        for index, raw in failures.items():
            with self.subTest(index=index):
                self.assertNotEqual(self.grammar.prefix_state(raw).status, "COMPLETE")
                self.assertIn("STAGE2_TOKEN_CONSTRAINT_WIRE_FORMAT_INVALID", completion_errors(self.grammar, make_call(self.grammar, raw)))

    def test_valid_metadata_typed_buckets_and_unicode(self):
        plan = deepcopy(EXAMPLE)
        plan["claims"]["ATTRIBUTE"] = [{"claim_id": "H2", "target_ids": ["E1", "E2"],
                    "text": 'A blue 标记 next to "the clamp".\nThe path includes a backslash \\.',
                    "role": "PREREQUISITE", "requirement_ids": ["R1"]}]
        plan["claims"]["STATIC_RELATION"] = []
        plan["unresolved_targets"] = [{"target_id": "E2", "reason": "INSUFFICIENT_INPUT", "detail": "A cue is needed."}]
        plan["requirement_issues"] = [{"requirement_id": "R1", "issue": "The cue is vague."}]
        raw = canonical_json(plan)
        self.assertEqual(self.grammar.prefix_state(raw).status, "COMPLETE")
        self.assertTrue(all(self.grammar.prefix_state(raw[:i]).status == "PREFIX" for i in range(len(raw))))
        self.assertEqual(completion_errors(self.grammar, make_call(self.grammar, raw)), [])
        escaped = raw.replace("标记", r"\u6807\u8bb0")
        self.assertEqual(self.grammar.prefix_state(escaped).status, "COMPLETE")
        for bad in (raw + "\n", escaped.replace(r"\u6807", r"\q"), raw[:-1] + ',"claims":{}}'):
            self.assertEqual(self.grammar.prefix_state(bad).status, "INVALID")

    def test_targets_root_shape_and_type_enums_are_closed(self):
        for modification in (
            lambda raw: raw.replace('["E1"]', '["E1","E2"]'),
            lambda raw: raw.replace('TEMPORAL_EVENT', 'ACTION'),
            lambda raw: raw.replace('"claim_id":"H1"', '"claim_id":"H1","type":"TEMPORAL_EVENT"'),
            lambda raw: raw.replace('"requirement_issues":[],', ''),
            lambda raw: raw.replace('"unresolved_targets":[]', '"unresolved_targets":[{"detail":"Clear.","reason":"OTHER","target_id":"E1"}]'),
            lambda raw: raw.replace('"unresolved_targets":[]', '"unresolved_targets":[{"reason":"INSUFFICIENT_INPUT","target_id":"E1"}]'),
        ):
            self.assertEqual(self.grammar.prefix_state(modification(canonical_json(EXAMPLE))).status, "INVALID")

    def test_independent_postvalidation_rejects_tampering_and_token_limit(self):
        raw = canonical_json(EXAMPLE)
        call = make_call(self.grammar, raw)
        call["constraint_metadata"]["execution"]["generated_text_sha256"] = "0" * 64
        call["generation_metadata"].update(finish_reason="MAX_NEW_TOKENS", reached_max_new_tokens=True)
        self.assertEqual(completion_errors(self.grammar, call), ["STAGE2_TOKEN_CONSTRAINT_TEXT_HASH_MISMATCH",
                                                                 "STAGE2_TOKEN_CONSTRAINT_TOKEN_LIMIT"])
        escaped = canonical_json({**EXAMPLE, "requirement_issues": [{"issue": "space", "requirement_id": "R1"}]}).replace(
            '"issue":"space"', r'"issue":"\u0020"')
        self.assertEqual(self.grammar.prefix_state(escaped).status, "COMPLETE")
        self.assertIn("STAGE2_CONSTRAINED_SCHEMA:$.requirement_issues[0].issue:STRING",
                      completion_errors(self.grammar, make_call(self.grammar, escaped)))

    def test_semantic_gate_still_withholds_compound_primary_and_gt_stays_out(self):
        row = v42.graph_row()
        self.assertNotIn(v42.SENTINEL, prompt_for({**row, "reference_answer": v42.SENTINEL}))
        plan = deepcopy(EXAMPLE)
        plan["claims"]["TEMPORAL_EVENT"][0]["text"] = "The sheet shifts, followed immediately by the handle lifting."
        _, result = batch._evaluate(row | {k: "fixture" for k in batch.BINDING_FIELDS if k not in row},
                                    make_call(self.grammar, canonical_json(plan)), self.grammar)
        gate = result["gate"]
        self.assertEqual(gate["claims"][0]["status"], "UNVERIFIED")
        self.assertEqual(gate["structural_target_count"], 0)
        self.assertIn("SEQUENTIAL_PREDICATES_REVIEW", gate["target_mappings"][0]["primary_claims_for_review"]["H1"])


class ByteLevelDecoder:
    def __getstate__(self):
        return b'{"type":"ByteLevel"}'


class TinyTokenizer:
    def __init__(self):
        self.pieces = list(string.printable) + ['{"claims":', '"ACTION"', '"OBJECT"', "标记", "<eos>", "<image>"]
        self.vocab_size = len(self.pieces)
        self.all_special_ids = [self.pieces.index("<eos>"), self.pieces.index("<image>")]
        self.backend_tokenizer, self.decoder = self, ByteLevelDecoder()
        self.batch_calls = 0

    def decode(self, ids, **_):
        return "".join(self.pieces[token_id] for token_id in ids)

    def decode_batch(self, groups, **kwargs):
        self.batch_calls += 1
        return [self.decode(ids, **kwargs) for ids in groups]


class DecoderTests(unittest.TestCase):
    def test_whole_tokens_are_checked_and_eos_waits_for_the_closed_root(self):
        grammar, vocabulary, tokenizer = Stage2Grammar(), TokenVocabulary(), TinyTokenizer()
        eos, image = tokenizer.all_special_ids
        decoder = Stage2TokenConstraint(grammar, vocabulary)
        decoder.prepare(tokenizer, 1, {eos})
        raw = canonical_json(EXAMPLE).replace('"TEMPORAL_EVENT"', '"OBJECT"').replace('The edge', '标记')
        head = tokenizer.pieces.index('{"claims":')
        ids = [0, head]
        self.assertIn(head, decoder.allowed_token_ids([0]))
        rest = raw[len(tokenizer.pieces[head]):]
        for char in rest.split("标记")[0]:
            options = decoder.allowed_token_ids(ids)
            if decoder._text.endswith('"claims":{'):
                self.assertNotIn(tokenizer.pieces.index('"ACTION"'), options)
                self.assertIn(tokenizer.pieces.index('"OBJECT"'), options)
            self.assertNotIn(eos, options)
            self.assertNotIn(image, options)
            token = tokenizer.pieces.index(char)
            self.assertIn(token, options)
            ids.append(token)
        marker = tokenizer.pieces.index("标记")
        self.assertIn(marker, decoder.allowed_token_ids(ids))
        ids.append(marker)
        for char in rest.split("标记")[1]:
            self.assertIn(tokenizer.pieces.index(char), decoder.allowed_token_ids(ids))
            ids.append(tokenizer.pieces.index(char))
        self.assertEqual(decoder.allowed_token_ids(ids), (eos,))
        meta = decoder.final_metadata(ids[1:] + [eos])
        self.assertEqual(meta["generated_text_sha256"], sha256(raw.encode()).hexdigest())
        self.assertIsNone(meta["constraint_failure"])
        Stage2TokenConstraint(grammar, vocabulary).prepare(tokenizer, 0, {eos})
        self.assertEqual(tokenizer.batch_calls, 1)

    def test_no_legal_token_is_a_constraint_failure(self):
        vocabulary, tokenizer = TokenVocabulary(), TinyTokenizer()
        tokenizer.pieces = ["!", "<eos>"]
        tokenizer.vocab_size, tokenizer.all_special_ids = 2, [1]
        decoder = Stage2TokenConstraint(Stage2Grammar(), vocabulary)
        decoder.prepare(tokenizer, 0, {1})
        self.assertEqual(decoder.allowed_token_ids([]), (1,))
        self.assertEqual(decoder.final_metadata([1])["constraint_failure"], "NO_LEGAL_SUCCESSOR_TOKEN")


class BatchTests(unittest.TestCase):
    def test_smoke_replay_and_dev90_share_cache_for_equal_frozen_requests(self):
        root, inputs = v423.BatchTests.make_sources(self, dict.fromkeys(TASKS, 32))
        frozen = root / "frozen"
        freeze_batch(**inputs, cohort="dev90", output_dir=frozen)
        cache, smoke = root / "v424_cache", root / "smoke"
        args = {"cohort_dir": frozen, "config_path": v42.MOCK_CONFIG, "cache_dir": cache}
        regression = (4, 5, 2792, 2793, 2794, 2795, 3542, 3544)
        with patch.object(batch, "FAILURE8", regression):
            planned = batch.plan(cohort_dir=frozen, subset="failure8")
            self.assertEqual(planned["max_new_model_calls"], 8)
            result = batch.execute(**args, subset="failure8", output_dir=smoke)
            self.assertEqual((result["engineering_gate"], result["synthetic_backend_calls"]), ("PASS", 8))
            before = {p: digest(p) for path in (cache, smoke, frozen) for p in path.rglob("*") if p.is_file()}
            with patch.object(batch, "make_backend", side_effect=AssertionError("no real calls in replay")):
                replay = batch.execute(**args, subset="failure8", output_dir=root / "replay", replay_of=smoke)
            self.assertEqual((replay["exact_replay"], replay["cache_hits"], replay["cache_writes"],
                              replay["model_calls_made"], replay["synthetic_backend_calls"]), ("PASS", 8, 0, 0, 0))
            self.assertEqual({p: digest(p) for p in before}, before)
            with self.assertRaisesRegex(ValueError, "CONSTRAINED_REPLAY_IDENTITY_MISMATCH"):
                batch.execute(**args, output_dir=root / "invalid_replay", replay_of=smoke)
            dev = batch.execute(**args, output_dir=root / "dev90")
            self.assertEqual((dev["engineering_gate"], dev["sample_count"], dev["cache_hits"],
                              dev["synthetic_backend_calls"], dev["logical_generation_calls"]), ("PASS", 90, 8, 80, 88))
            self.assertEqual({r["source_record_index"] for r in rows(smoke / batch.FILES["B"])}, set(regression))
