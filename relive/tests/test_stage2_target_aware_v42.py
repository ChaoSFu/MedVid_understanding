"""Text-only TAL/Dense target extraction, paired contracts and immutable replay."""

import csv
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from relive.claim_revalidation.offline import digest, read_json, write
from relive.hypothesis_graph.sources import rows
from relive.stage2_single_pass_v41 import contract as v41
from relive.stage2_single_pass_v41.gate import validate as legacy_validate
from relive.stage2_target_aware_v42 import VERSION
from relive.stage2_target_aware_v42.contract import claim_limit
from relive.stage2_target_aware_v42.gate import basic_gate, coverage_gate
from relive.stage2_target_aware_v42.runner import MeasuredLocalHF, SmokeBackend, run
from relive.stage2_target_aware_v42.sources import SMOKE6, extract, freeze, load_frozen, select_cohort
from relive.stage2_target_aware_v42.targets import COMPLETE, OPEN, REVIEW, TASKS, extract_targets
from relive.storage.artifacts import stable_hash

DENSE = "dense_captioning_gpt"
SENTINEL = "FORBIDDEN_REFERENCE_SENTINEL_K80"
REQUIREMENT = {"requirement_id": "R1", "description": "Locate the requested visible movement.",
               "type": "ACTION", "evidence_type": "TEMPORAL", "importance": "REQUIRED"}
MOCK_CONFIG = Path(__file__).resolve().parents[1] / "configs/stage2_v41_mock.yaml"


def labeled(question, task=DENSE):
    result = extract_targets(question, task)
    labels = [e["label"] for e in result["event_targets"]]
    return result, labels


def graph_row(question="Find all occurrences of [cutting, tying].", task=DENSE):
    return {"question": question, "qa_type": task, "requirements": [REQUIREMENT],
            "target_set": extract_targets(question, task)}


def node(claim_id="H1", text="The instrument separates tissue.", target_ids=("E1",), **fields):
    return {"claim_id": claim_id, "text": text, "target_ids": list(target_ids), "type": "TEMPORAL_EVENT",
            "role": "TARGET", "requirement_ids": ["R1"], "requires": [], "alternative_to": [], **fields}


def response(*claims, unresolved=()):
    return {"claims": list(claims), "unresolved_targets": list(unresolved), "requirement_issues": []}


class ExtractionTests(unittest.TestCase):
    def test_simple_tal(self):
        q = "What is the time span of rotating the handle?"
        result, labels = labeled(q, "tal")
        self.assertEqual(labels, ["rotating the handle"])
        event = result["event_targets"][0]
        a, b = event["source_span"]
        self.assertEqual((event["event_id"], q[a:b]), ("E1", event["source_quote"]))

    def test_tal_selects_question_target_over_candidate_inventory(self):
        q = "Possible actions include Position the clamp, Release the clamp. When does Release the clamp happen?"
        result, labels = labeled(q, "tal")
        self.assertEqual(labels, ["Release the clamp"])
        self.assertEqual([a["label"] for a in result["non_target_candidates"]], ["Position the clamp"])

    def test_tal_multiple_ambiguous_targets(self):
        for q in ("When does cutting or tying happen?", "When does clipping and tying happen?",
                  "When does lifting happen? When does rotating happen?"):
            with self.subTest(q=q):
                result, labels = labeled(q, "tal")
                self.assertEqual((result["target_extraction_status"], labels), (REVIEW, []))

    def test_tal_coordinated_arguments_in_named_candidate(self):
        q = ("Possible actions in the video include grasp material with pins and jaws, lower the blade. "
             "Find the segment where grasping material with pins and jaws happens.")
        self.assertEqual(labeled(q, "tal")[1], ["grasping material with pins and jaws"])

    def test_dense_quoted_and_bare_bracket_lists(self):
        for expression in ("['cutting','tying','suturing']", '["cutting", "tying", "suturing"]',
                           "[cutting, tying, suturing]", "cutting, tying, suturing", "cutting; tying; suturing",
                           "cutting, tying, and suturing", "1. cutting\n2. tying\n3. suturing"):
            with self.subTest(expression=expression):
                question = "Detect actions from " + expression + ". For each, report start/end."
                self.assertEqual(labeled(question)[1], ["cutting", "tying", "suturing"])

    def test_dense_disjunction_and_order(self):
        a, earlier = labeled("Find all occurrences of passing, cutting or tying.")
        b, later = labeled("Find all occurrences of cutting, passing or tying.")
        self.assertEqual(a["list_semantics"], "DISJUNCTIVE")
        self.assertEqual(a["event_targets"][0]["event_id"], b["event_targets"][0]["event_id"])
        self.assertEqual((earlier, later), (["passing", "cutting", "tying"], ["cutting", "passing", "tying"]))

    def test_outputs_and_background_are_distinct(self):
        q = ("The setup uses tape, clips, and rulers. Construct a summary of all occurrences of tying. "
             "For each, report [start, end, description].")
        self.assertEqual(labeled(q)[1], ["tying"])
        self.assertEqual(labeled("This procedure uses the following steps: tying, cutting. Summarize visible events.")[0]
                         ["target_extraction_status"], OPEN)
        self.assertEqual(labeled("For each detected event give [start, end, description].")[0]["target_extraction_status"], OPEN)
        self.assertEqual(labeled("Detect events matching [start, end, description].")[0]["target_extraction_status"], REVIEW)

    def test_semicolon_output_suffix(self):
        self.assertEqual(labeled("Find all occurrences of cutting; tying; return start and end.")[1], ["cutting", "tying"])

    def test_dense_ambiguous_list_is_not_open(self):
        for q in ("Find all occurrences of [cutting, tying.", "Find all occurrences of [cutting] or [tying].",
                  "Find all occurrences of [cutting]. Find all occurrences of [suturing]."):
            with self.subTest(q=q):
                result, labels = labeled(q)
                self.assertEqual((result["target_extraction_status"], labels), (REVIEW, []))

    def test_exact_repeat_preserves_offsets_and_near_synonyms_are_distinct(self):
        result, labels = labeled("Find all occurrences of [cutting, cutting, excision, cut-tissue, cut tissue].")
        self.assertEqual(labels, ["cutting", "excision", "cut-tissue", "cut tissue"])
        self.assertEqual(len(result["event_targets"][0]["duplicate_source_spans"]), 1)
        self.assertEqual([e["event_id"] for e in result["event_targets"]], ["E1", "E2", "E3", "E4"])

    def test_eight_targets_no_truncation(self):
        names = "lifting, holding, clearing, aligning, rotating, cutting, closing, lowering"
        result, labels = labeled(f"Filter the video for events matching {names}. Return time ranges.")
        self.assertEqual(result["target_extraction_status"], COMPLETE)
        self.assertEqual(len(labels), 8)
        self.assertEqual(claim_limit(result["event_targets"]), 12)


class GateTests(unittest.TestCase):
    def check(self, value, row=None):
        row = row or graph_row()
        basic = basic_gate(value, row)
        return basic, coverage_gate(basic, row)

    def test_multiple_targets_share_a_claim_and_c_does_not_edit_b(self):
        b, c = self.check(response(node(target_ids=("E1", "E2"))))
        self.assertEqual((b["plan_status"], c["plan_status"]), ("CANDIDATES_GENERATED", "PLANNED"))
        self.assertEqual(b["claims"], c["claims"])
        self.assertEqual(c["structural_target_count"], 2)
        self.assertIsNone(c["executable_target_count"])
        for mapping in c["target_mappings"]:
            self.assertEqual(mapping["structural_claim_ids"], ["H1"])
            self.assertEqual(mapping["executability"], "EXECUTABILITY_REVIEW_REQUIRED")
        self.assertEqual(len(c["output_slots"]), 2)
        self.assertTrue(all(s["status"] == "UNBOUND" and s["cardinality"] == "ZERO_OR_MORE_EVENT_INSTANCES"
                            for s in c["output_slots"]))

    def test_invalid_event_id_only_passes_b_shape(self):
        b, c = self.check(response(node(target_ids=("E99",))))
        self.assertEqual(len(b["claims"]), 1)
        self.assertEqual(c["claims"], [])
        self.assertIn("INVALID_EVENT_TARGET_REFERENCE", c["claim_audit"][0]["errors"])
        self.assertEqual(b["claim_audit"][0]["errors"], [])

    def test_missing_target_ids_and_model_truth_status_are_refused(self):
        candidate = node()
        del candidate["target_ids"]
        for value in (candidate, node(status="VERIFIED"), node(target_ids=())):
            with self.subTest(value=value):
                b, c = self.check(response(value))
                self.assertEqual((b["claims"], c["claims"]), ([], []))

    def test_bound_output_slots_do_not_satisfy_a_missing_target(self):
        _, c = self.check(response(node()))
        self.assertEqual(c["plan_status"], "INCOMPLETE_TARGET_COVERAGE")
        self.assertEqual(c["output_slots"][1]["target_id"], "E2")
        self.assertEqual(c["target_mappings"][1]["unresolved_reason"], "NO_STRUCTURALLY_ELIGIBLE_CLAIM")

    def test_missing_coverage_reason_is_not_budget_by_default(self):
        e2 = {"target_id": "E2", "reason": "INSUFFICIENT_INPUT", "detail": "The visible interface is unspecified."}
        _, valid = self.check(response(node(), unresolved=[e2]))
        _, invalid = self.check(response(node(), unresolved=[{**e2, "reason": "BUDGET_EXHAUSTED"}]))
        self.assertEqual(valid["target_mappings"][1]["unresolved_reason"], "INSUFFICIENT_INPUT")
        self.assertIn("UNSUBSTANTIATED_BUDGET_EXHAUSTION:E2", invalid["target_binding_errors"])

    def test_budget_saturation_does_not_drop_event_targets(self):
        row = graph_row("Find all occurrences of [cutting, tying, suturing, holding].")
        candidates = [node(f"H{i}", f"The marker with label {chr(64 + i)} shifts.") for i in range(1, 9)]
        _, result = self.check(response(*candidates), row)
        self.assertEqual(result["generation_limit"], 8)
        self.assertEqual(len(result["event_targets"]), 4)
        self.assertEqual([m["unresolved_reason"] for m in result["target_mappings"]],
                         [None, "BUDGET_EXHAUSTED", "BUDGET_EXHAUSTED", "BUDGET_EXHAUSTED"])

    def test_cycles_and_rejected_prerequisites_propagate(self):
        b, c = self.check(response(node(requires=["H2"]), node("H2", "The suture retracts.", requires=["H1"]),
                                   node("H3", "The clamp closes.", requires=["H2"])))
        self.assertEqual(c["claims"], [])
        self.assertIn("DEPENDENCY_CYCLE", b["claim_audit"][0]["errors"])
        self.assertIn("DANGLING_RETAINED_EDGE", c["claim_audit"][2]["errors"])

    def test_cross_target_alternative_fails_c(self):
        b, c = self.check(response(node(alternative_to=["H2"]), node("H2", "The thread moves.", ("E2",))))
        self.assertEqual(len(b["claims"]), 2)
        self.assertIn("ALTERNATIVE_TARGET_SCOPE_MISMATCH", c["claim_audit"][0]["errors"])
        self.assertEqual([cl["claim_id"] for cl in c["claims"]], ["H2"])

    def test_same_target_alternative_remains_semantic_review(self):
        _, c = self.check(response(node(alternative_to=["H2"]), node("H2", "The thread moves.")))
        self.assertIn("ALTERNATIVE_EXCLUSIVITY_REVIEW", c["claim_audit"][0]["risks"])
        self.assertEqual(c["target_mappings"][0]["executability"], "EXECUTABILITY_REVIEW_REQUIRED")

    def test_duplicate_claim_is_not_a_new_observation(self):
        b, c = self.check(response(node(), node("H2")))
        self.assertIn("EXACT_DUPLICATE_TEXT", b["claim_audit"][1]["errors"])
        self.assertEqual(len(c["claims"]), 1)

    def test_c_blocks_time_placeholder_and_composites(self):
        for text, error in (("The event has a start and an end.", "OUTPUT_SLOT_OR_EVENT_RESTATEMENT"),
                            ("Cutting occurs.", "OUTPUT_SLOT_OR_EVENT_RESTATEMENT"),
                            ("The needle passes through tissue or forms a knot.", "CLEAR_COMPOSITE_PREDICATE"),
                            ("The instrument grasps while dissecting.", "CLEAR_COMPOSITE_PREDICATE")):
            with self.subTest(text=text):
                b, c = self.check(response(node(text=text)))
                self.assertEqual(len(b["claims"]), 1)
                self.assertIn(error, c["claim_audit"][0]["errors"])
                self.assertEqual(c["structural_target_count"], 0)

    def test_missing_evidence_arguments_and_high_level_are_not_executable(self):
        for c in (node(text="It moves."), node(text="The queried object moves."),
                  node(text="The correct operative phase is reached.", type="HIGH_LEVEL"),
                  node(text="A tool is visible.", type="OBJECT")):
            with self.subTest(claim=c):
                _, result = self.check(response(c))
                self.assertEqual(result["structural_target_count"], 0)

    def test_schema_echo_type_conflict_and_numeric_binding(self):
        b, _ = self.check('{"properties":{}}')
        self.assertIn("MODEL_SCHEMA_ECHO", b["root_errors"])
        for text, error in (("The tool is visible.", "TYPE_PREDICATE_CONFLICT"),
                            ("The tool moves at 3 seconds.", "NUMERIC_EXECUTION_BINDING_FORBIDDEN")):
            b, _ = self.check(response(node(text=text)))
            self.assertIn(error, b["claim_audit"][0]["errors"])

    def test_raw_normalization_is_lossless(self):
        raw = node(type="ACTION")
        del raw["requires"]
        b, c = self.check(response(raw))
        self.assertEqual(c["claims"][0]["type"], "TEMPORAL_EVENT")
        self.assertEqual(c["claims"][0]["requires"], [])
        self.assertEqual(c["claims"][0]["status"], "UNVERIFIED")
        self.assertEqual(c["claims"][0]["evidence_status"], "NOT_SEARCHED")
        self.assertEqual(b["claim_audit"][0]["raw_claim"], raw)
        self.assertNotIn("requires", raw)

    def test_model_cannot_redefine_frozen_target_order(self):
        row = graph_row()
        row["target_set"]["event_targets"].reverse()
        with self.assertRaisesRegex(ValueError, "EVENT_TARGET_SET_IS_NOT_QUESTION_DERIVED"):
            self.check(response(node()), row)

    def test_existing_v31_and_v41_results_remain_readable(self):
        claim = node()
        del claim["target_ids"]
        row = graph_row()
        for layout, extra in (("V31", {"unresolved_references": [], "uncovered_requirements": []}),
                              ("V41", {"unresolved_slots": []})):
            with self.subTest(layout=layout):
                old = {"plan_status": "PLANNED", "claims": [claim], "requirement_issues": [], **extra}
                gate = legacy_validate(old, row, layout=layout)
                self.assertEqual(gate["claims"][0]["status"], "UNVERIFIED")
                self.assertNotIn("target_ids", gate["claims"][0])


class RecordingBackend(SmokeBackend):
    def __init__(self):
        super().__init__({"max_retries": 0, "model": "fixture"})
        self.requests = []

    def infer(self, request):
        self.requests.append(deepcopy(request))
        return super().infer(request)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        source = self.root / "source"
        source.mkdir()
        self.q = source / "questions.jsonl"
        self.plain = source / "plain.jsonl"
        self.rag = source / "rag.jsonl"
        dataset_sha = stable_hash("fixture")
        question_rows, plain, rag = [], [], []
        for i, (idx, task) in enumerate(zip(SMOKE6, (task for task in TASKS for _ in range(2)))):
            q = (f"When does rotating marker {i} happen?" if task == "tal" else
                 f"Fixture {i}. Find all occurrences of [cutting, tying].")
            item = {"sample_key": f"medvidu-{dataset_sha}-{idx:06d}", "source_record_index": idx, "question": q,
                    "qa_type": task}
            question_rows.append({**item, "format": "stage1-rag-question-v1", "dataset_sha256": dataset_sha,
                                  "question_sha256": stable_hash(q)})
            reqs = {"planning_status": "PLANNED", "planning_reason": None, "requirements": [REQUIREMENT]}
            plain.append({**item, **(reqs if i < 5 else {**reqs, "planning_status": "UNABLE_TO_PLAN"}),
                          "stage": 1, "dataset_sha256": dataset_sha, "data_source": "fixture",
                          "reference_answer": SENTINEL, "struc_info": {"event": SENTINEL}})
            rag.append({**item, "status": "PLANNED" if i < 5 else "UNABLE_TO_PLAN", "arm": "rag", "result": {
                **reqs, "gt_bbox": SENTINEL,
                "requirements": [{**REQUIREMENT, "gt_span": SENTINEL}] if i == 4 else [REQUIREMENT]},
                "RC_info": SENTINEL, "conversations": [{"from": "gpt", "value": SENTINEL}]})
        write(self.q, question_rows, jsonl=True)
        write(self.plain, plain, jsonl=True)
        write(self.rag, rag, jsonl=True)
        self.expected = dict.fromkeys(TASKS, 2)
        self.extraction = self.root / "extraction"
        self.cohort = self.root / "cohort"

    def prepare(self):
        extract(questions=self.q, output_dir=self.extraction, expected_counts=self.expected)
        return freeze(extraction_dir=self.extraction, plain_bank=self.plain, rag_plans=self.rag,
                      cohort="smoke6", output_dir=self.cohort)

    def test_public_question_manifest_rejects_gt_key(self):
        public = rows(self.q)
        public[0]["struc_info"] = SENTINEL
        injected = self.q.with_name("injected.jsonl")
        write(injected, public, jsonl=True)
        with self.assertRaisesRegex(ValueError, "PUBLIC_QUESTION_FIELD_ALLOWLIST_REQUIRED"):
            extract(questions=injected, output_dir=self.extraction, expected_counts=self.expected)

    def test_model_requests_and_artifacts_are_text_only_and_gt_free(self):
        before = [digest(p) for p in (self.q, self.plain, self.rag)]
        report = self.prepare()
        self.assertEqual(report["requirement_source_counts"], {"RAG": 4, "PLAIN_FALLBACK": 1,
                                                               "REQUIREMENTS_UNAVAILABLE": 1})
        backend = RecordingBackend()
        run_dir = self.root / "run"
        cache = self.root / "cache"
        with patch("relive.backends.local_hf.Image.open", side_effect=AssertionError("media opened")):
            result = run(cohort_dir=self.cohort, config_path=MOCK_CONFIG, cache_dir=cache,
                         output_dir=run_dir, _backend=backend)
        self.assertEqual(result["model_execution"], "REAL_MODEL_NOT_RUN")
        self.assertEqual((result["new_model_calls"], result["additional_llm_calls_C_vs_B"]), (0, 0))
        self.assertEqual(len(backend.requests), 10)
        self.assertEqual(backend.calls, 10)
        _, frozen = load_frozen(self.cohort)
        for i, request in enumerate(backend.requests):
            self.assertEqual((request["image_paths"], request["frame_ids"]), ([], []))
            if i % 2 == 0:
                self.assertEqual(request["prompt"], v41.prompt_for(frozen[i // 2]))
            self.assertNotIn(SENTINEL, json.dumps(request))
        for parent in (run_dir, cache, self.cohort):
            for path in parent.rglob("*"):
                if path.is_file():
                    self.assertNotIn(SENTINEL.encode(), path.read_bytes(), path)
        self.assertEqual([digest(p) for p in (self.q, self.plain, self.rag)], before)
        with (run_dir / "review/blind_event_target_review.csv").open() as stream:
            reviews = list(csv.DictReader(stream))
        self.assertTrue(all("arm" not in r and r["semantic_decision"] == "NOT_REVIEWED" for r in reviews))
        for b, c in zip(rows(run_dir / "B_v42.jsonl"), rows(run_dir / "C_v42_gate.jsonl")):
            self.assertEqual((b["call"] or {}).get("raw_response_sha256"), c["reused_raw_response_sha256"])
            self.assertIsNone(c["call"])
        with patch("relive.stage2_target_aware_v42.runner.SmokeBackend.infer", side_effect=AssertionError("ran model")):
            replay_dir = self.root / "replay"
            run(cohort_dir=self.cohort, config_path=MOCK_CONFIG, cache_dir=cache,
                output_dir=replay_dir, replay_run=run_dir)
        audit = read_json(replay_dir / "audit/cache_replay.json")
        self.assertEqual((audit["status"], audit["cache_hits"], audit["new_model_calls"], audit["cache_writes"]),
                         ("PASS", 10, 0, 0))
        for name in ("A_v41.jsonl", "B_v42.jsonl", "C_v42_gate.jsonl"):
            self.assertEqual(digest(run_dir / name), digest(replay_dir / name))
        first_attempt = next((cache / VERSION / "synthetic/raw").glob("*/*.json"))
        first_attempt.unlink()
        with self.assertRaisesRegex(ValueError, "REPLAY_REQUIRES_ONE_VALID_RAW_ATTEMPT"):
            run(cohort_dir=self.cohort, config_path=MOCK_CONFIG, cache_dir=cache,
                output_dir=self.root / "failed_replay", replay_run=run_dir)

    def test_stage1_changes_invalidate_frozen_cohort(self):
        self.prepare()
        with self.plain.open("a") as stream:
            stream.write("\n")
        with self.assertRaisesRegex(ValueError, "FROZEN_STAGE1_SOURCE_CHANGED"):
            load_frozen(self.cohort)

    def test_stable_dev_sample_disjoint_from_smoke_and_by_task(self):
        population = []
        smoke = list(zip(SMOKE6, (task for task in TASKS for _ in range(2))))
        for idx, task in [*smoke, *((5000 + 100*j+i, task) for j, task in enumerate(TASKS) for i in range(44))]:
            population.append({"source_record_index": idx, "qa_type": task, "question": f"Question {idx}",
                               "sample_key": str(idx), "public_source": "a" if idx % 2 else "b"})
        selected = select_cohort(population, "dev90", "fixture_seed")
        self.assertEqual(len(selected), 90)
        for task in TASKS:
            self.assertEqual(sum(r["qa_type"] == task for r in selected), 30)
        self.assertFalse({r["source_record_index"] for r in selected} & set(SMOKE6))
        self.assertEqual(selected, select_cohort(list(reversed(population)), "dev90", "fixture_seed"))

    def test_local_adapter_measures_single_existing_tokenization(self):
        class InputIDs:
            shape = (1, 19)

        adapter = object.__new__(MeasuredLocalHF)
        with patch("relive.backends.local_hf.LocalHFBackend._model_inputs", return_value={"input_ids": InputIDs()}) as encode:
            self.assertIsInstance(adapter._model_inputs([], [])["input_ids"], InputIDs)
        encode.assert_called_once_with([], [])
        with patch("relive.backends.local_hf.LocalHFBackend.infer_with_generation_metadata", return_value={
                "raw_response": "{}", "generation_metadata": {"generated_token_count": 7}}) as infer:
            self.assertEqual(adapter.infer_with_generation_metadata({})["generation_metadata"],
                             {"generated_token_count": 7, "input_token_count": 19})
        infer.assert_called_once_with({})
