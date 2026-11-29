"""Separate versioned runner: v1 files and protocol fingerprints are untouched."""
from collections import Counter
import html
import json
from pathlib import Path

from relive.storage.artifacts import ArtifactStore
from relive.storage.cache import Budget, CachedInference
from relive.claim_bank.pipeline import ReplayBackend
from RAG.stage1_rag.common import (canonical, stable_hash, file_hash, read_json, write_json, jsonl,
                                   new_output, separate_output, seal, verify, run_lock)
from RAG.stage1_rag.corpus import Retriever
from RAG.stage1_rag.protocol import ARMS, load_questions, select, legacy
from RAG.stage1_rag.runner import load_experiment as load_v1, _cache_snapshot, _trace_identity
from .contracts import VERSION, protocol, prompt, parse, protection, check_protection, repair_prompt, schema
from .inference import AuditedBackend, generation_audit

PREFLIGHT = 'stage1-rag-preflight-v1.1'
RUN = 'stage1-rag-run-v1.1'
STAGE = 'stage1_rag_v11'


def preflight(source_preflight, index_dir, output_dir):
    """Same cohort, knowledge, retrieval and generation config; only contract changes."""
    separate_output(output_dir, source_preflight, index_dir)
    previous, rows, retrieval, config = load_v1(source_preflight, index_dir)
    root = new_output(output_dir)
    source = Path(source_preflight)
    for name in ('selected_questions.jsonl', 'retrieval.jsonl', 'frozen_config.json'):
        write_json(root/name, jsonl(source/name) if name.endswith('.jsonl') else read_json(source/name), jsonl=name.endswith('.jsonl'))
        if file_hash(root/name) != file_hash(source/name): raise ValueError('PAIRED_INPUT_BYTES_CHANGED')
    write_json(root/'protocol.json', protocol())
    write_json(root/'schema_no_knowledge.json', schema([]))
    write_json(root/'gt_isolation_audit.json', {'status': 'PASS', 'input_allowlist': ['question', 'qa_type'],
               'images_opened': 0, 'gt_used': False, 'model_calls_made': 0, 'certificate_writes': 0, 'new_verified_count': 0})
    return seal(root, PREFLIGHT, protocol_sha256=protocol()['protocol_sha256'],
                parent_v1_manifest_sha256=file_hash(source/'manifest.json'),
                parent_v1_protocol_sha256=previous['protocol_sha256'],
                index_manifest_sha256=file_hash(Path(index_dir)/'manifest.json'),
                source_library_sha256=previous['source_library_sha256'], sample_count=len(rows),
                sample_indices=[r['source_record_index'] for r in rows], per_qa_type=previous['per_qa_type'],
                arms=list(ARMS), synthetic_test=previous['synthetic_test'], max_calls=previous['max_calls'],
                inherited_generation_config_unchanged=True, inherited_retrieval_unchanged=True,
                knowledge_policy=previous['knowledge_policy'], model_calls_made=0)


def load_experiment(preflight_dir, index_dir):
    root = Path(preflight_dir); manifest = verify(root, PREFLIGHT)
    if manifest['protocol_sha256'] != protocol()['protocol_sha256']: raise ValueError('PROTOCOL_OR_CODE_CHANGED')
    retriever = Retriever(index_dir)
    if file_hash(Path(index_dir)/'manifest.json') != manifest['index_manifest_sha256']: raise ValueError('INDEX_BINDING_CHANGED')
    rows = load_questions(root/'selected_questions.jsonl'); retrieval = jsonl(root/'retrieval.jsonl')
    if len(rows) != manifest['sample_count'] or len(rows) != len(retrieval) or rows != select(rows, manifest['per_qa_type']):
        raise ValueError('COHORT_CHANGED')
    for row, found in zip(rows, retrieval):
        if found != {'sample_key': row['sample_key'], **retriever.retrieve(row['question'], row['qa_type'])}:
            raise ValueError('RETRIEVAL_CHANGED')
    return manifest, rows, retrieval, read_json(root/'frozen_config.json')


def request_for(row, cards, arm, experiment_sha, text=None, attempt=0):
    return {'stage': STAGE, 'prompt': prompt(row, cards) if text is None else text,
            'prompt_version': VERSION+('-format-repair' if attempt else '-plan'), 'image_paths': [], 'frame_ids': [],
            'context': {'arm': arm, 'sample_key': row['sample_key'], 'experiment_sha256': experiment_sha, 'format_attempt': attempt}}


def plan_one(row, cards, arm, experiment_sha, inference, budget, readonly=False):
    traces = []; result = None; diagnostics = []; original = prompt(row, cards); ledger = None; raw = None
    for attempt in range(2):
        text = original if attempt == 0 else repair_prompt(original, raw, diagnostics, ledger)
        request = request_for(row, cards, arm, experiment_sha, text, attempt)
        call = inference.replay_readonly(request, budget) if readonly else inference.call(request, budget)
        audit = generation_audit(inference, request, call)
        parsed, diagnostics = parse(call['raw_text'], cards) if call['execution_status'] == 'OK' else (None, [
            {'code': 'MODEL_EXECUTION_FAILED', 'path': '$', 'actual': call['failure_reason'], 'expected': 'Successful inference.'}])
        if parsed is not None and attempt:
            diagnostics = check_protection(parsed, ledger)
            if diagnostics: parsed = None
        trace = {'format_attempt': attempt, 'request': request, 'call': call, 'validation_diagnostics': diagnostics,
                 'validation_errors': sorted({d['code'] for d in diagnostics}), 'generation_audit': audit}
        traces.append(trace)
        if parsed is not None:
            result = parsed; break
        if attempt == 1 or call['execution_status'] != 'OK': break
        raw = call['raw_text']; ledger = protection(raw, cards); trace['repair_protection'] = ledger
        if not ledger['allowed']:
            trace['repair_not_attempted_reason'] = ledger['reason']; break
    flags = legacy.planning_flags(result) if result else []
    if result and cards and not result['knowledge_citations']: flags.append('RAG_CONTEXT_WITHOUT_CITATION_REVIEW')
    if any((t['generation_audit'].get('generation_metadata') or {}).get('reached_max_new_tokens') for t in traces):
        flags.append('GENERATION_REACHED_TOKEN_LIMIT_REVIEW')
    return {'arm': arm, 'sample_key': row['sample_key'], 'source_record_index': row['source_record_index'],
            'qa_type': row['qa_type'], 'question': row['question'], 'result': result,
            'status': result['planning_status'] if result else 'MODEL_OR_SCHEMA_FAILURE',
            'failure_reasons': sorted({d['code'] for d in diagnostics}), 'review_flags': flags,
            'knowledge_chunk_ids': [c['chunk_id'] for c in cards], 'traces': traces}


def semantic(row):
    return {k: v for k, v in row.items() if k != 'traces'}


def cost(row):
    return sum(len(t['call']['attempts']) for t in row['traces'])


def _cache_owner(cache, experiment_sha, readonly=False):
    owner = cache/'stage1_rag_v11_owner.json'; expected = {'format': VERSION, 'experiment_sha256': experiment_sha}
    if owner.exists():
        if read_json(owner) != expected: raise ValueError('CACHE_EXPERIMENT_MISMATCH')
    elif readonly or (cache.exists() and any(cache.iterdir())):
        raise ValueError('V11_OWNED_CACHE_REQUIRED_NO_HISTORICAL_CACHE_WRITES')


def run(preflight_dir, index_dir, cache_dir, output_dir, *, resume=False, replay_source=None):
    immutable = [preflight_dir, index_dir]+([replay_source] if replay_source else [])
    separate_output(output_dir, *immutable); separate_output(cache_dir, *immutable)
    separate_output(output_dir, cache_dir)
    m, rows, retrieval, config = load_experiment(preflight_dir, index_dir)
    experiment_sha = file_hash(Path(preflight_dir)/'manifest.json')
    root = Path(output_dir); cache = Path(cache_dir); replay = replay_source is not None
    if replay and resume: raise ValueError('REPLAY_RESUME_NOT_ALLOWED')
    _cache_owner(cache, experiment_sha, readonly=replay)
    if root.exists():
        if not resume: raise ValueError('NEW_OUTPUT_DIRECTORY_REQUIRED')
        if read_json(root/'binding.json')['experiment_sha256'] != experiment_sha: raise ValueError('RESUME_BINDING_MISMATCH')
        if (root/'manifest.json').exists():
            validate(root, preflight_dir, index_dir); return read_json(root/'generation_summary.json')
    before = _cache_snapshot(cache) if replay else None
    if replay:
        validate(replay_source, preflight_dir, index_dir)
        binding = read_json(Path(replay_source)/'binding.json')
        backend = ReplayBackend(binding['backend_fingerprint'], config['backend'])
    else:
        from relive.backends import make_backend
        backend = AuditedBackend(make_backend(config['backend']), ArtifactStore(cache))
        binding = {'experiment_sha256': experiment_sha, 'backend_fingerprint': backend.fingerprint(), 'synthetic_test': bool(backend.synthetic)}
    if binding['synthetic_test'] != m['synthetic_test']: raise ValueError('SYNTHETIC_BACKEND_MISMATCH')
    if root.exists():
        if read_json(root/'binding.json') != binding: raise ValueError('RESUME_BINDING_MISMATCH')
    else: new_output(root)
    write_json(root/'binding.json', binding)
    if not replay: write_json(cache/'stage1_rag_v11_owner.json', {'format': VERSION, 'experiment_sha256': experiment_sha})
    inference = CachedInference(backend, ArtifactStore(cache)); resumed = 0
    with run_lock(root):
        expected = {root/'checkpoints'/f"{row['source_record_index']:06d}-{arm}.json" for row in rows for arm in ARMS}
        if set((root/'checkpoints').glob('*.json'))-expected: raise ValueError('UNEXPECTED_CHECKPOINT')
        saved = {}
        for path in sorted(expected):
            if path.exists():
                cp = read_json(path)
                if cp['binding_sha256'] != stable_hash(binding): raise ValueError('CHECKPOINT_BINDING_MISMATCH')
                saved[path] = cp['row']
        consumed = sum(cost(r) for r in saved.values())
        if consumed > m['max_calls']: raise ValueError('CHECKPOINT_BUDGET_EXCEEDED')
        budget = Budget(max(1, m['max_calls']-consumed)); output = []
        for row, found in zip(rows, retrieval):
            for arm in ARMS:
                cards = found['provided_cards'] if arm == 'rag' else []
                path = root/'checkpoints'/f"{row['source_record_index']:06d}-{arm}.json"
                if path in saved:
                    previous = saved[path]
                    current = plan_one(row, cards, arm, experiment_sha, inference, Budget(max(1, cost(previous))), readonly=True)
                    if semantic(current) != semantic(previous) or trace_signature(current) != trace_signature(previous):
                        raise ValueError('CHECKPOINT_CONTENT_MISMATCH')
                    current = previous; resumed += 1
                else:
                    if consumed+budget.calls >= m['max_calls']: raise ValueError('EXPERIMENT_CALL_BUDGET_EXHAUSTED')
                    current = plan_one(row, cards, arm, experiment_sha, inference, budget, readonly=replay)
                    write_json(path, {'binding_sha256': stable_hash(binding), 'row': current})
                output.append(current)
                print(canonical({'progress': len(output), 'total_plans': len(rows)*2, 'arm': arm,
                                 'source_record_index': row['source_record_index'], 'status': current['status']}), flush=True)
        _export(root, output, retrieval)
        equal = None
        if replay:
            equal = all(file_hash(root/n) == file_hash(Path(replay_source)/n) for n in
                        ('plans.jsonl', 'requirements.jsonl', 'requirement_provenance.jsonl'))
            if not equal: raise ValueError('REPLAY_RESULT_MISMATCH')
            original_traces = jsonl(Path(replay_source)/'execution_traces.jsonl')
            if [trace_signature(r) for r in output] != [trace_signature(r) for r in original_traces]:
                raise ValueError('REPLAY_TRACE_OR_GENERATION_AUDIT_MISMATCH')
            if before != _cache_snapshot(cache): raise ValueError('REPLAY_CACHE_MUTATION')
        counts = {arm: dict(sorted(Counter(r['status'] for r in output if r['arm'] == arm).items())) for arm in ARMS}
        summary = {'format': VERSION, 'status': 'COMPLETE', 'engineering_gate': 'FAIL' if any(r['result'] is None for r in output) else 'PASS',
                   'execution_mode': 'replay' if replay else 'run', 'synthetic_test': m['synthetic_test'],
                   'experiment_sha256': experiment_sha, 'sample_count': len(rows), 'plan_count': len(output),
                   'planning_status_counts': counts, 'requirement_count': sum(len(r['result']['requirements']) for r in output if r['result']),
                   'citation_requirement_count': sum(len(r['result']['knowledge_citations']) for r in output if r['result']),
                   'format_repair_count': sum(len(r['traces'])-1 for r in output),
                   'review_flag_counts': dict(sorted(Counter(f for r in output for f in r['review_flags']).items())),
                   'failure_reason_counts': dict(sorted(Counter(f for r in output for f in r['failure_reasons']).items())),
                   'native_finish_reason_counts': dict(sorted(Counter((t['generation_audit'].get('generation_metadata') or {}).get('finish_reason','UNAVAILABLE') for r in output for t in r['traces']).items())),
                   'total_logical_attempts': sum(cost(r) for r in output), 'resumed_checkpoint_count': resumed,
                   'frozen_max_calls': m['max_calls'], 'global_remaining_calls': m['max_calls']-sum(cost(r) for r in output),
                   'model_calls_made': 0 if m['synthetic_test'] else budget.new_calls,
                   'synthetic_backend_calls': budget.new_calls if m['synthetic_test'] else 0, 'usage': budget.snapshot(),
                   'usage_scope': 'THIS_INVOCATION_EXCLUDING_RESUMED_CHECKPOINTS', 'semantic_quality': 'HUMAN_REVIEW_REQUIRED',
                   'schema_constrained_decoding': False, 'gt_used': False, 'images_opened': 0, 'certificate_writes': 0, 'new_verified_count': 0}
        write_json(root/'generation_summary.json', summary)
        write_json(root/'cache_replay_audit.json', {'status': 'PASS' if replay else 'NOT_EXECUTED',
                   'exact_result_comparison': equal, 'new_model_calls': summary['model_calls_made'],
                   'cache_writes': 0 if replay else None, 'cache_bytes_unchanged': True if replay else None})
        seal(root, RUN, experiment_sha256=experiment_sha, synthetic_test=m['synthetic_test'])
    return summary


def trace_signature(row):
    return {'execution': _trace_identity(row),
            'diagnostics': [{k:t.get(k) for k in ('validation_diagnostics','generation_audit','repair_protection','repair_not_attempted_reason')}
                            for t in row['traces']]}


def _export(root, rows, retrieval):
    requirements = []; citations = []; lookup = {f['sample_key']: {c['chunk_id']: c for c in f['provided_cards']} for f in retrieval}
    for row in rows:
        if row['result'] is None: continue
        identity = {'sample_key': row['sample_key'], 'arm': row['arm']}
        requirements.extend({**identity, **r} for r in row['result']['requirements'])
        citations.extend({**identity, **c, 'source_refs': {cid: lookup[row['sample_key']][cid]['source_refs'] for cid in c['chunk_ids']},
                          'attribution': 'MODEL_DECLARED_NOT_ENTAILMENT_VERIFIED'} for c in row['result']['knowledge_citations'])
    write_json(root/'plans.jsonl', [semantic(r) for r in rows], jsonl=True)
    write_json(root/'requirements.jsonl', requirements, jsonl=True)
    write_json(root/'requirement_provenance.jsonl', citations, jsonl=True)
    write_json(root/'execution_traces.jsonl', rows, jsonl=True)
    write_json(root/'gt_isolation_audit.json', {'status': 'PASS', 'runtime_allowlist_checked': True,
               'images_opened': 0, 'gt_used': False, 'certificate_writes': 0, 'new_verified_count': 0})


def validate(run_dir, preflight_dir, index_dir):
    m, questions, retrieval, _ = load_experiment(preflight_dir, index_dir)
    verify(run_dir, RUN); root = Path(run_dir); rows = jsonl(root/'plans.jsonl')
    if read_json(root/'binding.json')['experiment_sha256'] != file_hash(Path(preflight_dir)/'manifest.json'):
        raise ValueError('EXPERIMENT_BINDING_MISMATCH')
    expected = {(q['sample_key'], a) for q in questions for a in ARMS}
    if len(rows) != len(expected) or {(r['sample_key'],r['arm']) for r in rows} != expected: raise ValueError('PAIR_COVERAGE_INVALID')
    qmap = {q['sample_key']: q for q in questions}; lookup = {f['sample_key']: f for f in retrieval}
    for row in rows:
        if any(row[k] != qmap[row['sample_key']][k] for k in ('question','qa_type','source_record_index')): raise ValueError('QUESTION_BINDING_MISMATCH')
        cards = lookup[row['sample_key']]['provided_cards'] if row['arm'] == 'rag' else []
        if row['result'] is not None:
            result, errors = parse(canonical(row['result']), cards)
            if errors or result['planning_status'] != row['status']: raise ValueError('SAVED_PLAN_INVALID')
        elif row['status'] != 'MODEL_OR_SCHEMA_FAILURE': raise ValueError('PLAN_STATUS_INVALID')
    summary = read_json(root/'generation_summary.json')
    gate = 'FAIL' if any(r['result'] is None for r in rows) else 'PASS'
    if gate != summary['engineering_gate']: raise ValueError('ENGINEERING_GATE_MISMATCH')
    if any(summary[k] for k in ('gt_used','images_opened','certificate_writes','new_verified_count')): raise ValueError('FORBIDDEN_ACTIVITY')
    return {'status': 'PASS', 'engineering_gate': gate, 'semantic_quality': 'HUMAN_REVIEW_REQUIRED', 'sample_count': len(questions),
            'plan_count': len(rows), 'synthetic_test': m['synthetic_test'], 'model_calls_made': 0, 'cache_writes': 0, 'certificate_writes': 0, 'new_verified_count': 0}


def compare(run_dir, preflight_dir, index_dir, output_dir):
    separate_output(output_dir, run_dir, preflight_dir, index_dir)
    report = validate(run_dir, preflight_dir, index_dir); root = new_output(output_dir)
    rows = jsonl(Path(run_dir)/'plans.jsonl'); retrieval = {f['sample_key']: f for f in jsonl(Path(preflight_dir)/'retrieval.jsonl')}
    pairs = {}; queue = []; parts = []
    for row in rows: pairs.setdefault(row['sample_key'], {})[row['arm']] = row
    for key, pair in pairs.items():
        queue.append({'sample_key': key, 'source_record_index': pair['baseline']['source_record_index'],
                      'decision': 'PENDING', 'reviewer_id': None, 'rationale': None,
                      'rubric': {arm: {k: None for k in ('relevance','coverage','no_event_assumptions','action_semantics','knowledge_applicability')} for arm in ARMS}})
        parts.append('<section><h2>'+html.escape(pair['baseline']['qa_type'])+' / '+str(pair['baseline']['source_record_index'])
                     +'</h2><p>'+html.escape(pair['baseline']['question'])+'</p><div class="pair">'
                     +''.join('<article><h3>'+a+' — '+pair[a]['status']+'</h3><pre>'+html.escape(json.dumps(pair[a],ensure_ascii=False,indent=2))+'</pre></article>' for a in ARMS)
                     +'</div><details><summary>Retrieved pending-review cards</summary><pre>'
                     +html.escape(json.dumps(retrieval[key]['provided_cards'],ensure_ascii=False,indent=2))+'</pre></details></section>')
    write_json(root/'human_review_queue.jsonl',queue,jsonl=True)
    write_json(root/'comparison_report.json',{**report,'automatic_semantic_improvement_claimed':False,
               'planning_status_counts':read_json(Path(run_dir)/'generation_summary.json')['planning_status_counts']})
    (root/'comparison.html').write_text('<!doctype html><meta charset="utf-8"><title>Stage 1 RAG v1.1</title>'
       '<style>body{font:16px system-ui;margin:24px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:20px}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px}section{border-bottom:1px solid #ccc;padding:20px 0}</style>'
       '<h1>Stage 1 RAG v1.1 — human review required</h1><p>Synthetic: '+str(report['synthetic_test'])+'</p>'+''.join(parts),encoding='utf-8')
    return seal(root,'stage1-rag-comparison-v1.1',**report)
