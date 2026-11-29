"""Native stop metadata sidecars over the unchanged v1 content cache."""
import hashlib
from copy import deepcopy

from relive.backends.base import Backend, BackendError
from RAG.stage1_rag.common import stable_hash

AUDIT_VERSION = 'stage1-rag-v11-generation-audit-v1'


def _raw_hash(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


class AuditedBackend(Backend):
    """No grammar claim, sampling override, extra generation or shared code edit."""
    def __init__(self, delegate, store):
        super().__init__(delegate.config)
        self.delegate = delegate
        self.store = store
        self.synthetic = delegate.synthetic

    def fingerprint(self):
        return {'adapter_version': AUDIT_VERSION, 'synthetic': self.synthetic,
                'wrapped_backend': self.delegate.fingerprint()}

    def infer(self, request):
        self.calls += 1
        native = getattr(self.delegate, 'infer_with_generation_metadata', None)
        metadata = None
        if callable(native):
            output = native(request)
            if not isinstance(output, dict) or not isinstance(output.get('raw_response'), str):
                raise BackendError('INVALID_COMPLETION_ENVELOPE')
            raw = output['raw_response']; metadata = output.get('generation_metadata')
        else:
            raw = self.delegate.infer(request)
        if not isinstance(raw, str): raise BackendError('INVALID_COMPLETION_ENVELOPE')
        clean = {}
        if isinstance(metadata, dict):
            reason = metadata.get('finish_reason')
            if isinstance(reason, str) and len(reason) <= 80: clean['finish_reason'] = reason
            for key in ('generated_token_count', 'max_new_tokens'):
                value = metadata.get(key)
                if type(value) is int and value >= 0: clean[key] = value
            if type(metadata.get('reached_max_new_tokens')) is bool:
                clean['reached_max_new_tokens'] = metadata['reached_max_new_tokens']
        request_sha = stable_hash(request)
        audit = {'format': AUDIT_VERSION, 'request_sha256': request_sha, 'raw_text_sha256': _raw_hash(raw),
                 'backend_fingerprint_sha256': stable_hash(self.fingerprint()),
                 'metadata_status': 'NATIVE' if clean else 'UNAVAILABLE', 'generation_metadata': clean or None,
                 'schema_constrained_decoding': False}
        self.store.put_json('stage1_rag_v11_generation/'+request_sha, stable_hash(audit), audit)
        return raw


def generation_audit(inference, request, call):
    """Only read sidecars. Cache misses/ambiguities are explicit, never guessed."""
    raw = call.get('raw_text')
    unavailable = {'metadata_status': 'UNAVAILABLE', 'generation_metadata': None, 'schema_constrained_decoding': False}
    if not isinstance(raw, str): return unavailable
    request_sha = stable_hash(request); matches = []
    for path in sorted(inference.store.path('stage1_rag_v11_generation/'+request_sha, 'unused').parent.glob('*.json')):
        obj = inference.store.get_json(str(path))
        if stable_hash(obj) != path.stem: raise ValueError('GENERATION_AUDIT_HASH_MISMATCH')
        if (obj.get('request_sha256') == request_sha and obj.get('raw_text_sha256') == _raw_hash(raw)
                and obj.get('backend_fingerprint_sha256') == stable_hash(inference.backend.fingerprint())):
            matches.append(obj)
    if len(matches) == 1: return deepcopy(matches[0])
    if len(matches) > 1: return {**unavailable, 'metadata_status': 'AMBIGUOUS_MULTIPLE_NATIVE_METADATA'}
    return unavailable
