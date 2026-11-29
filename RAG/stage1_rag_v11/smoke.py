"""Synthetic 22-pair smoke, never mixed into a real claim/knowledge bank."""
from pathlib import Path
from RAG.stage1_rag.common import new_output, write_json, read_json, file_hash
from RAG.stage1_rag.corpus import freeze, index
from RAG.stage1_rag.protocol import prepare
from RAG.stage1_rag.smoke import fixture_library, mock_dataset, mock_config as old_config
from RAG.stage1_rag.runner import preflight as old_preflight
from .runner import preflight, run, validate, compare


def mock_config():
    config = old_config()
    plan = config['backend']['rules'][0]['response']['plan']
    config['backend']['rules'].append({'match': {'stage': 'stage1_rag_v11'},
                                      'response': {**plan, 'knowledge_citations': []}})
    return config


def mock_smoke(output_dir):
    root = new_output(output_dir)
    write_json(root/'synthetic_library.json', fixture_library())
    write_json(root/'synthetic_dataset.json', mock_dataset())
    write_json(root/'synthetic_config.json', mock_config())
    freeze(root/'synthetic_library.json', root/'corpus', allow_pending=True, synthetic_fixture=True)
    index(root/'corpus', root/'index'); prepare(root/'synthetic_dataset.json', root/'questions', 22)
    old_preflight(root/'questions/question_runtime_manifest.jsonl', root/'index', root/'synthetic_config.json', root/'parent_v1')
    parent_sha = file_hash(root/'parent_v1/manifest.json')
    preflight(root/'parent_v1', root/'index', root/'preflight_v11')
    fresh = run(root/'preflight_v11', root/'index', root/'cache_v11', root/'run_v11')
    cache_file_count = sum(p.is_file() for p in (root/'cache_v11').rglob('*'))
    replay = run(root/'preflight_v11', root/'index', root/'cache_v11', root/'replay_v11', replay_source=root/'run_v11')
    check = validate(root/'run_v11', root/'preflight_v11', root/'index')
    compare(root/'run_v11', root/'preflight_v11', root/'index', root/'comparison_v11')
    if parent_sha != file_hash(root/'parent_v1/manifest.json'): raise ValueError('PARENT_V1_CHANGED')
    if not read_json(root/'replay_v11/cache_replay_audit.json')['exact_result_comparison']: raise ValueError('REPLAY_FAILED')
    report = {**check, 'fresh_synthetic_calls': fresh['synthetic_backend_calls'], 'replay_synthetic_calls': replay['synthetic_backend_calls'],
              'real_model_calls': 0, 'parent_v1_unchanged': True, 'medical_experiment_executed': False,
              'cache_writes_scope': 'REPLAY_AND_VALIDATION_ONLY', 'replay_cache_writes': 0,
              'fresh_synthetic_cache_file_count': cache_file_count}
    write_json(root/'mock_smoke_report.json', report)
    return report
