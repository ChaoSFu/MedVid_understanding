from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from jsonschema import Draft202012Validator
from relive.config import load_config
from relive.storage.artifacts import ArtifactStore,ArtifactError
from relive.storage.cache import CachedInference,Budget
from relive.backends.mock import MockBackend
from RAG.stage1_rag.common import canonical,read_json,write_json,jsonl,file_hash
from RAG.stage1_rag import protocol as v1
from RAG.stage1_rag.runner import preflight as old_preflight,_cache_snapshot
from RAG.stage1_rag.corpus import freeze,index
from RAG.stage1_rag.smoke import fixture_library,mock_dataset
from RAG.stage1_rag_v11 import contracts as c,runner as r
from RAG.stage1_rag_v11.inference import AuditedBackend,generation_audit
from RAG.stage1_rag_v11.smoke import mock_config,mock_smoke
from RAG.stage1_rag_v11.__main__ import main

FIXTURES=Path(__file__).parent/'fixtures'
GOOD=mock_config()['backend']['rules'][1]['response']


class Contracts(unittest.TestCase):
    def test_flat_schema_both_contexts_validates_and_is_closed(self):
        for cards in ([],[{'chunk_id':'card'}]):
            Draft202012Validator.check_schema(c.schema(cards))
            value,errors=c.parse(canonical(GOOD),cards)
            self.assertFalse(errors);self.assertEqual(set(value),set(c.ROOT_FIELDS))

    def test_original_type_matrix_preserved(self):
        for typ in c.TYPES:
            for evidence in c.EVIDENCE:
                obj=deepcopy(GOOD);obj['requirements'][0].update(type=typ,evidence_type=evidence)
                before,_=v1.legacy.parse(canonical({k:v for k,v in obj.items() if k!='knowledge_citations'}),1)
                after,_=c.parse(canonical(obj),[])
                self.assertEqual(before is not None,after is not None,(typ,evidence))

    def test_field_diagnostic_has_actual_and_allowed_values(self):
        obj=deepcopy(GOOD);obj['requirements'][0].update(type='ACTION',evidence_type='SPATIAL')
        _,errors=c.parse(canonical(obj),[])
        d=next(d for d in errors if d['code']=='TYPE_EVIDENCE_MISMATCH')
        self.assertEqual(d['path'],'$.requirements[0].evidence_type');self.assertEqual(d['actual'],'SPATIAL')
        self.assertEqual(d['expected'],['TEMPORAL','COMPOSITIONAL'])

    def test_action_is_not_evidence_enum(self):
        obj=deepcopy(GOOD);obj['requirements'][0]['evidence_type']='ACTION'
        self.assertIn('EVIDENCE_ENUM_INVALID',[d['code'] for d in c.parse(canonical(obj),[])[1]])

    def test_citation_count_and_existing_requirement_enforced(self):
        obj=deepcopy(GOOD);obj['knowledge_citations']=[{'requirement_id':'R1','chunk_ids':['card']}]*7
        self.assertIsNone(c.parse(canonical(obj),[{'chunk_id':'card'}])[0])
        obj['knowledge_citations']=[{'requirement_id':'R2','chunk_ids':['card']}]
        self.assertEqual(c.parse(canonical(obj),[{'chunk_id':'card'}])[1][0]['code'],'CITATION_REQUIREMENT_INVALID')

    def test_citations_must_be_provided_unique_and_not_empty(self):
        for ids in (['missing'],['card','card'],[]):
            obj=deepcopy(GOOD);obj['knowledge_citations']=[{'requirement_id':'R1','chunk_ids':ids}]
            self.assertIsNone(c.parse(canonical(obj),[{'chunk_id':'card'}])[0])

    def test_empty_context_cannot_have_any_citations(self):
        obj=deepcopy(GOOD);obj['knowledge_citations']=[{'requirement_id':'R1','chunk_ids':['card']}]
        self.assertIsNone(c.parse(canonical(obj),[])[0])

    def test_strict_json_no_fence_duplicate_keys_brace_repair_or_trailing_text(self):
        for raw in ('```json\n'+canonical(GOOD)+'\n```',canonical(GOOD)[:-1],canonical(GOOD)+' tail','{"requirements":[],"requirements":[]}'):
            self.assertIsNone(c.parse(raw,[])[0])

    def test_legacy_wrapper_and_extra_answer_rejected(self):
        self.assertIsNone(c.parse(canonical({'plan':GOOD}),[])[0])
        self.assertIsNone(c.parse(canonical({**GOOD,'answer':'yes'}),[])[0])

    def test_max_six_requirements_and_r7_rejected(self):
        obj=deepcopy(GOOD);obj['requirements']*=7
        self.assertIsNone(c.parse(canonical(obj),[])[0])
        obj=deepcopy(GOOD);obj['requirements'][0]['requirement_id']='R7'
        self.assertIsNone(c.parse(canonical(obj),[])[0])

    def test_duplicate_id_and_proposition_rejected(self):
        obj=deepcopy(GOOD);obj['requirements']*=2
        self.assertIsNone(c.parse(canonical(obj),[])[0])
        obj['requirements'][1]=deepcopy(obj['requirements'][1]);obj['requirements'][1]['requirement_id']='R2'
        self.assertIsNone(c.parse(canonical(obj),[])[0])

    def test_invalid_field_types_fail_closed(self):
        for value in (None,[],{},True,2):
            obj=deepcopy(GOOD);obj['requirements'][0]['type']=value
            self.assertIsNone(c.parse(canonical(obj),[])[0]);c.protection(canonical(obj),[])

    def test_complete_array_can_be_inspected_without_admitting_broken_json(self):
        raw=canonical(GOOD)[:-1];ledger=c.protection(raw,[])
        self.assertTrue(ledger['allowed']);self.assertTrue(ledger['inspection_only_not_acceptance'])
        self.assertIsNone(c.parse(raw,[])[0]);self.assertFalse(c.check_protection(GOOD,ledger))

    def test_truncated_requirement_and_duplicate_keys_no_semantic_regeneration(self):
        self.assertFalse(c.protection('{"requirements":[{"description":"unfinished',[])['allowed'])
        self.assertFalse(c.protection('{"requirements":[],"requirements":[]}',[])['allowed'])

    def test_repair_preserves_wording_ids_order_importance_and_valid_types(self):
        raw=canonical(GOOD)[:-1];ledger=c.protection(raw,[])
        for key,value in [('description','Different medical meaning.'),('requirement_id','R2'),('importance','OPTIONAL'),('type','ATTRIBUTE')]:
            changed=deepcopy(GOOD);changed['requirements'][0][key]=value
            self.assertTrue(c.check_protection(changed,ledger),key)
        changed=deepcopy(GOOD);changed['requirements'].append(deepcopy(changed['requirements'][0]))
        self.assertTrue(c.check_protection(changed,ledger))

    def test_only_invalid_type_evidence_fields_are_unlocked(self):
        broken=deepcopy(GOOD);broken['requirements'][0].update(type='ACTION',evidence_type='SPATIAL')
        ledger=c.protection(canonical(broken),[]);self.assertNotIn('evidence_type',ledger['requirements'][0])
        fixed=deepcopy(broken);fixed['requirements'][0]['evidence_type']='TEMPORAL'
        self.assertFalse(c.parse(canonical(fixed),[])[1]);self.assertFalse(c.check_protection(fixed,ledger))
        fixed['requirements'][0]['type']='OBJECT'
        self.assertTrue(c.check_protection(fixed,ledger))

    def test_repair_cannot_invent_citations(self):
        ledger=c.protection(canonical(GOOD),[{'chunk_id':'card'}]);changed=deepcopy(GOOD)
        changed['knowledge_citations']=[{'requirement_id':'R1','chunk_ids':['card']}]
        self.assertTrue(c.check_protection(changed,ledger))

    def test_valid_citations_preserved_invalid_ones_removed(self):
        obj=deepcopy(GOOD);obj['knowledge_citations']=[{'requirement_id':'R1','chunk_ids':['card']},{'requirement_id':'R6','chunk_ids':['invented']}]
        ledger=c.protection(canonical(obj),[{'chunk_id':'card'}])
        self.assertEqual(ledger['knowledge_citations'],obj['knowledge_citations'][:1])

    def test_abstention_reason_not_invented_and_valid_abstention_accepted(self):
        obj={'planning_status':'UNABLE_TO_PLAN','planning_reason':'Question-level blocker.','requirements':[],'knowledge_citations':[]}
        self.assertFalse(c.parse(canonical(obj),[])[1]);obj['planning_reason']=None
        self.assertFalse(c.protection(canonical(obj),[])['allowed'])

    def test_repair_prompt_contains_field_path_and_frozen_wording(self):
        obj=deepcopy(GOOD);obj['requirements'][0].update(type='ACTION',evidence_type='SPATIAL')
        raw=canonical(obj);_,errors=c.parse(raw,[]);text=c.repair_prompt('original',raw,errors,c.protection(raw,[]))
        self.assertIn('$.requirements[0].evidence_type',text);self.assertIn('TEMPORAL',text)
        self.assertIn(obj['requirements'][0]['description'],text)


class RealResponseRegression(unittest.TestCase):
    def test_all_36_archived_attempts_remain_rejected_without_automatic_conversion(self):
        fixtures=jsonl(FIXTURES/'failed_v1_responses.jsonl');self.assertEqual(len(fixtures),36)
        for f in fixtures:
            with self.subTest(fixture=f['fixture_id']):
                self.assertIsNone(c.parse(f['raw_text'],f['cards'])[0])
                ledger=c.protection(f['raw_text'],f['cards'])
                if ledger['allowed']:
                    for req in ledger['requirements']:
                        self.assertIn(req['description'],f['raw_text'])

    def test_real_missing_brace_protects_description(self):
        f=next(f for f in jsonl(FIXTURES/'failed_v1_responses.jsonl') if f['fixture_id']=='baseline-1-0')
        ledger=c.protection(f['raw_text'],[]);self.assertTrue(ledger['allowed']);self.assertEqual(len(ledger['requirements']),3)

    def test_real_citation_loop_is_not_repaired_into_a_new_plan(self):
        f=next(f for f in jsonl(FIXTURES/'failed_v1_responses.jsonl') if f['fixture_id']=='rag-6120-1')
        self.assertIn('R55',f['raw_text']);self.assertFalse(c.protection(f['raw_text'],f['cards'])['allowed'])

    def test_real_item_and_type_errors_are_located_after_test_only_flat_projection(self):
        for name,code in [('baseline-3540-0','EVIDENCE_ENUM_INVALID'),('baseline-2651-0','TYPE_EVIDENCE_MISMATCH')]:
            f=next(f for f in jsonl(FIXTURES/'failed_v1_responses.jsonl') if f['fixture_id']==name)
            obj=json.loads(f['raw_text']);flat={**obj['plan'],'knowledge_citations':obj['knowledge_citations']}
            errors=c.parse(canonical(flat),[])[1]
            self.assertIn(code,[d['code'] for d in errors]);self.assertTrue(any('.evidence_type' in d['path'] for d in errors))

    def test_frozen_v1_files_protocol_and_fixture_bytes_unchanged(self):
        snapshot=read_json(FIXTURES/'v1_frozen_snapshot.json');root=Path(__file__).resolve().parents[3]
        for relative,sha in snapshot['files'].items():self.assertEqual(file_hash(root/relative),sha,relative)
        self.assertEqual(v1.protocol()['protocol_sha256'],snapshot['protocol_sha256'])
        self.assertEqual(file_hash(FIXTURES/'failed_v1_responses.jsonl'),snapshot['failure_fixture_sha256'])


class CLIExitStatus(unittest.TestCase):
    def test_faithful_failed_replay_does_not_suppress_followup_reports(self):
        args=['stage1_rag_v11','--mode','replay','--preflight-dir','input','--index-dir','index',
              '--cache-dir','cache','--run-dir','run','--output-dir','new_output']
        with patch('sys.argv',args),patch.object(r,'run',return_value={'status':'COMPLETE','engineering_gate':'FAIL'}),redirect_stdout(io.StringIO()):
            self.assertEqual(main(),0)

    def test_fresh_engineering_failure_keeps_nonzero_exit(self):
        args=['stage1_rag_v11','--mode','run','--preflight-dir','input','--index-dir','index','--cache-dir','cache','--output-dir','new_output']
        with patch('sys.argv',args),patch.object(r,'run',return_value={'status':'COMPLETE','engineering_gate':'FAIL'}),redirect_stdout(io.StringIO()):
            self.assertEqual(main(),2)


class Integration(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.output=io.StringIO();self.redirect=redirect_stdout(self.output);self.redirect.__enter__();self.addCleanup(self.redirect.__exit__,None,None,None)

    def setup_experiment(self,config=None):
        root=self.root
        write_json(root/'lib.json',fixture_library());write_json(root/'data.json',mock_dataset())
        write_json(root/'config.json',config or mock_config())
        freeze(root/'lib.json',root/'corpus',allow_pending=True,synthetic_fixture=True);index(root/'corpus',root/'index')
        v1.prepare(root/'data.json',root/'questions',22)
        old_preflight(root/'questions/question_runtime_manifest.jsonl',root/'index',root/'config.json',root/'old')
        self.oldsha=file_hash(root/'old/manifest.json');r.preflight(root/'old',root/'index',root/'preflight')

    def execute(self,**kwargs):return r.run(self.root/'preflight',self.root/'index',self.root/'cache',self.root/'run',**kwargs)

    def test_mock_smoke_22_pairs_44_calls_exact_replay(self):
        result=mock_smoke(self.root/'smoke');self.assertEqual(result['fresh_synthetic_calls'],44)
        self.assertEqual(result['replay_synthetic_calls'],0);self.assertEqual(result['real_model_calls'],0)
        self.assertTrue(result['parent_v1_unchanged'])

    def test_parent_cohort_config_retrieval_copied_byte_for_byte(self):
        self.setup_experiment()
        for name in ('selected_questions.jsonl','retrieval.jsonl','frozen_config.json'):
            self.assertEqual(file_hash(self.root/'old'/name),file_hash(self.root/'preflight'/name))
        self.assertEqual(self.oldsha,file_hash(self.root/'old/manifest.json'))

    def test_gt_sentinel_and_frame_paths_absent_no_images_opened(self):
        with patch('PIL.Image.open',side_effect=AssertionError('IMAGE_READ')):
            self.setup_experiment();self.execute()
        for dirname in ('preflight','run','cache'):
            for p in (self.root/dirname).rglob('*.json*'):
                if p.is_file():self.assertNotIn('FORBIDDEN_GT_SENTINEL',p.read_text());self.assertNotIn('MUST_NOT_OPEN.jpg',p.read_text())

    def test_replay_no_backend_load_or_cache_mutation(self):
        self.setup_experiment();self.execute();before=_cache_snapshot(self.root/'cache')
        with patch('relive.backends.make_backend',side_effect=AssertionError('MODEL_LOAD')):
            result=r.run(self.root/'preflight',self.root/'index',self.root/'cache',self.root/'replay',replay_source=self.root/'run')
        self.assertEqual(result['usage']['cache_hits'],44);self.assertEqual(before,_cache_snapshot(self.root/'cache'))

    def test_replay_missing_raw_chain_cannot_make_new_model_calls(self):
        self.setup_experiment();self.execute()
        cache=self.root/'empty_cache';cache.mkdir()
        write_json(cache/'stage1_rag_v11_owner.json',read_json(self.root/'cache/stage1_rag_v11_owner.json'))
        before=_cache_snapshot(cache)
        with patch('relive.backends.make_backend',side_effect=AssertionError('MODEL_LOAD')):
            with self.assertRaisesRegex(ArtifactError,'REPLAY_CACHE_MISS'):
                r.run(self.root/'preflight',self.root/'index',cache,self.root/'replay',replay_source=self.root/'run')
        self.assertEqual(before,_cache_snapshot(cache))

    def test_format_repair_cannot_repeat_invalid_schema_indefinitely(self):
        config=mock_config();bad=deepcopy(GOOD);bad['requirements'][0]['evidence_type']='ACTION'
        config['backend']['rules'][1]['response']=bad
        self.setup_experiment(config);result=self.execute()
        self.assertEqual(result['synthetic_backend_calls'],88);self.assertEqual(result['engineering_gate'],'FAIL')
        self.assertEqual(result['format_repair_count'],44)

    def test_cache_owner_cannot_be_reused_for_another_experiment(self):
        self.setup_experiment();(self.root/'cache').mkdir()
        write_json(self.root/'cache/stage1_rag_v11_owner.json',{'format':c.VERSION,'experiment_sha256':'different'})
        with patch('relive.backends.make_backend',side_effect=AssertionError('MODEL_LOAD')):
            with self.assertRaisesRegex(ValueError,'CACHE_EXPERIMENT'):self.execute()

    def test_cache_miss_and_historical_cache_fail_closed_before_model(self):
        self.setup_experiment();(self.root/'cache').mkdir();(self.root/'cache/historical.json').write_text('{}')
        before=_cache_snapshot(self.root/'cache')
        with patch('relive.backends.make_backend',side_effect=AssertionError('MODEL_LOAD')):
            with self.assertRaisesRegex(ValueError,'HISTORICAL_CACHE'):self.execute()
        self.assertEqual(before,_cache_snapshot(self.root/'cache'))

    def test_resume_and_complete_resume_preserve_results(self):
        self.setup_experiment();original=r.plan_one;n=0
        def interrupted(*args,**kwargs):
            nonlocal n
            n+=1
            if n==5:raise KeyboardInterrupt()
            return original(*args,**kwargs)
        with patch.object(r,'plan_one',side_effect=interrupted):
            with self.assertRaises(KeyboardInterrupt):self.execute()
        result=self.execute(resume=True);self.assertEqual(result['resumed_checkpoint_count'],4)
        self.assertEqual(result['synthetic_backend_calls'],40)
        with patch('relive.backends.make_backend',side_effect=AssertionError('MODEL_LOAD')):
            self.assertEqual(self.execute(resume=True),result)

    def test_one_field_repair_succeeds_without_rewriting_description(self):
        config=mock_config();bad=deepcopy(GOOD);bad['requirements'][0].update(type='ACTION',evidence_type='SPATIAL')
        good=deepcopy(bad);good['requirements'][0]['evidence_type']='TEMPORAL'
        config['backend']['rules']=[{'match':{'format_attempt':0},'response':bad},{'match':{'format_attempt':1},'response':good}]
        self.setup_experiment(config);result=self.execute()
        self.assertEqual(result['format_repair_count'],44);self.assertEqual(result['synthetic_backend_calls'],88)
        self.assertEqual(result['engineering_gate'],'PASS')

    def test_real_missing_brace_response_repaired_by_mock_without_semantic_rewrite(self):
        fixture=next(f for f in jsonl(FIXTURES/'failed_v1_responses.jsonl') if f['fixture_id']=='baseline-1-0')
        ledger=c.protection(fixture['raw_text'],[])
        response={k:deepcopy(ledger[k]) for k in c.ROOT_FIELDS}
        config=mock_config();config['backend']['rules']=[
            {'match':{'format_attempt':0},'response':fixture['raw_text']},
            {'match':{'format_attempt':1},'response':response}]
        self.setup_experiment(config);summary=self.execute()
        self.assertEqual(summary['engineering_gate'],'PASS');self.assertEqual(summary['synthetic_backend_calls'],88)
        for row in jsonl(self.root/'run/plans.jsonl'):
            self.assertEqual(row['result']['requirements'],ledger['requirements'])

    def test_missing_generation_sidecar_fails_exact_replay(self):
        self.setup_experiment();self.execute()
        next((self.root/'cache/stage1_rag_v11_generation').rglob('*.json')).unlink()
        before=_cache_snapshot(self.root/'cache')
        with patch('relive.backends.make_backend',side_effect=AssertionError('MODEL_LOAD')):
            with self.assertRaisesRegex(ValueError,'TRACE_OR_GENERATION_AUDIT'):
                r.run(self.root/'preflight',self.root/'index',self.root/'cache',self.root/'replay',replay_source=self.root/'run')
        self.assertEqual(before,_cache_snapshot(self.root/'cache'))

    def test_repair_paraphrase_rejected_and_never_retried_again(self):
        config=mock_config();bad={**deepcopy(GOOD),'extra':'remove'};changed=deepcopy(GOOD)
        changed['requirements'][0]['description']='A different medical requirement.'
        config['backend']['rules']=[{'match':{'format_attempt':0},'response':bad},{'match':{'format_attempt':1},'response':changed}]
        self.setup_experiment(config);result=self.execute()
        self.assertEqual(result['synthetic_backend_calls'],88);self.assertEqual(result['engineering_gate'],'FAIL')
        self.assertEqual(result['failure_reason_counts'],{'FORMAT_REPAIR_CHANGED_PROTECTED_FIELD':44})

    def test_truncated_output_no_complete_requirements_stops_after_first_call(self):
        config=mock_config();config['backend']['rules'][1]['response']='{"requirements":[{"description":"unfinished'
        self.setup_experiment(config);result=self.execute()
        self.assertEqual(result['format_repair_count'],0);self.assertEqual(result['synthetic_backend_calls'],44)
        self.assertEqual(result['engineering_gate'],'FAIL')

    def test_valid_abstention_not_retried(self):
        config=mock_config();config['backend']['rules'][1]['response']={'planning_status':'UNABLE_TO_PLAN','planning_reason':'Question-level blocker.','requirements':[],'knowledge_citations':[]}
        self.setup_experiment(config);result=self.execute();self.assertEqual(result['format_repair_count'],0)
        self.assertEqual(result['planning_status_counts']['rag'],{'UNABLE_TO_PLAN':22})

    def test_comparison_and_validation_available_for_failed_engineering_gate(self):
        config=mock_config();config['backend']['rules'][1]['response']='malformed'
        self.setup_experiment(config);self.execute()
        result=r.compare(self.root/'run',self.root/'preflight',self.root/'index',self.root/'comparison')
        self.assertEqual(result['engineering_gate'],'FAIL');self.assertEqual(result['status'],'PASS')
        self.assertTrue((self.root/'comparison/comparison.html').is_file())

    def test_new_preflight_and_run_formats_reject_v1_inputs(self):
        self.setup_experiment()
        with self.assertRaisesRegex(ValueError,'KIND_MISMATCH'):r.load_experiment(self.root/'old',self.root/'index')

    def test_index_or_protocol_tamper_rejected(self):
        self.setup_experiment();path=self.root/'index/index.sqlite';path.write_bytes(path.read_bytes()+b'changed')
        with patch('relive.backends.make_backend',side_effect=AssertionError('MODEL_LOAD')):
            with self.assertRaisesRegex(ValueError,'HASH'):self.execute()

    def test_native_generation_metadata_and_unchanged_raw_cache(self):
        config=load_config(self.root/'config.json')['backend'] if (self.root/'config.json').exists() else mock_config()['backend']
        delegate=MockBackend(config)
        delegate.infer_with_generation_metadata=lambda request:{'raw_response':canonical(GOOD),'generation_metadata':
            {'finish_reason':'MAX_NEW_TOKENS','generated_token_count':100,'max_new_tokens':100,'reached_max_new_tokens':True}}
        store=ArtifactStore(self.root/'cache');backend=AuditedBackend(delegate,store);infer=CachedInference(backend,store)
        req={'stage':'stage1_rag_v11','prompt':'synthetic','prompt_version':'test','image_paths':[],'frame_ids':[]}
        call=infer.call(req,Budget(2));self.assertEqual(call['raw_text'],canonical(GOOD))
        audit=generation_audit(infer,req,call);self.assertEqual(audit['generation_metadata']['finish_reason'],'MAX_NEW_TOKENS')
        self.assertFalse(audit['schema_constrained_decoding']);before=_cache_snapshot(self.root/'cache')
        replay=infer.replay_readonly(req,Budget(2));self.assertEqual(generation_audit(infer,req,replay),audit)
        self.assertEqual(before,_cache_snapshot(self.root/'cache'))

    def test_unavailable_metadata_is_explicit_and_does_not_invent_finish_reason(self):
        backend=AuditedBackend(MockBackend(mock_config()['backend']),ArtifactStore(self.root/'cache'))
        inference=CachedInference(backend,backend.store)
        req={'stage':'stage1_rag_v11','prompt':'test','prompt_version':'test','image_paths':[],'frame_ids':[]}
        call=inference.call(req,Budget(2));audit=generation_audit(inference,req,call)
        self.assertEqual(audit['metadata_status'],'UNAVAILABLE');self.assertIsNone(audit['generation_metadata'])
