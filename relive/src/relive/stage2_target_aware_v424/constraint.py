"""Cache grammar-state token masks for the local ByteLevel decoder."""

import json
import re

from relive.v2.token_json_constraint import TokenConstraintError, TokenLevelGroundingConstraint

from .grammar import _COMPLETE, advance

_STRING_TEXT = re.compile(r'[^\x00-\x1f"\\]+')


class TokenVocabulary:
    """Share decoded token pieces and masks across questions in a single run."""

    def __init__(self):
        self.tokenizer = None
        self.eos = ()
        self.by_initial = {}
        self.string_tokens = ()
        self.other_tokens = []
        self.state_tokens = {}
        self.score_indices = {}

    def prepare(self, tokenizer, eos_token_ids):
        eos = tuple(sorted(eos_token_ids))
        if tokenizer is self.tokenizer and eos == self.eos:
            return
        native = getattr(tokenizer, "backend_tokenizer", None)
        decoder = getattr(native, "decoder", None)
        try:
            style = json.loads(decoder.__getstate__())["type"]
        except (AttributeError, TypeError, ValueError, KeyError) as exc:
            raise TokenConstraintError("STAGE2_BYTELEVEL_TOKENIZER_REQUIRED") from exc
        size = getattr(tokenizer, "vocab_size", None)
        if style != "ByteLevel" or type(size) is not int or size <= 0 or not eos:
            raise TokenConstraintError("STAGE2_BYTELEVEL_TOKENIZER_REQUIRED")

        # ByteLevel joins byte pieces. A token that decodes on its own without
        # a replacement character can be concatenated safely with other pieces.
        special = set(tokenizer.all_special_ids).union(eos)
        by_initial, plain, other = {}, [], []
        for offset in range(0, size, 4096):
            ids = [i for i in range(offset, min(size, offset + 4096)) if i not in special]
            pieces = native.decode_batch([[i] for i in ids], skip_special_tokens=False)
            if len(pieces) != len(ids):
                raise TokenConstraintError("STAGE2_TOKENIZER_DECODE_MISMATCH")
            for token_id, piece in zip(ids, pieces):
                if not piece or "\ufffd" in piece:
                    continue
                by_initial.setdefault(piece[0], []).append((token_id, piece))
                if _STRING_TEXT.fullmatch(piece):
                    plain.append(token_id)
                else:
                    other.append((token_id, piece))
        self.tokenizer, self.eos = tokenizer, eos
        self.by_initial, self.string_tokens, self.other_tokens = by_initial, tuple(plain), other
        self.state_tokens.clear()
        self.score_indices.clear()

    def allowed(self, state):
        if state in self.state_tokens:
            return self.state_tokens[state], 0
        allowed, checked = [], 0
        if state.string_content is not None:
            allowed.extend(self.string_tokens)
            candidates = iter(self.other_tokens)
        else:
            candidates = (piece for initial in state.edges for piece in self.by_initial.get(initial, ()))
        for token_id, piece in candidates:
            checked += 1
            if advance(state, piece) is not None:
                allowed.append(token_id)
        result = tuple(sorted(allowed))
        self.state_tokens[state] = result
        return result, checked

    def indices(self, scores, allowed):
        import torch

        key = (id(allowed), scores.device)
        if key not in self.score_indices:
            self.score_indices[key] = scores.new_tensor(allowed, dtype=torch.long)
        return self.score_indices[key]


class Stage2TokenConstraint(TokenLevelGroundingConstraint):
    """Mask EOS before completion and validate the actual decoded prefix."""

    def __init__(self, grammar, vocabulary):
        super().__init__(grammar)
        self.vocabulary = vocabulary
        self._text = ""
        self._state = grammar.start

    def prepare(self, tokenizer, prompt_token_count, eos_token_ids):
        from time import perf_counter

        if type(prompt_token_count) is not int or prompt_token_count < 0 or not eos_token_ids:
            raise TokenConstraintError("CONSTRAINT_BINDING_INVALID")
        started = perf_counter()
        self.vocabulary.prepare(tokenizer, eos_token_ids)
        self.tokenizer = tokenizer
        self.prompt_token_count = prompt_token_count
        self.eos_token_ids = set(eos_token_ids)
        self._pieces_by_initial = self.vocabulary.by_initial
        self._prepared_at = perf_counter() - started
        return self.metadata()

    def _fail(self, reason, length):
        if self._constraint_failure is None:
            self._constraint_failure, self._failure_step = reason, length
        return self.vocabulary.eos

    def allowed_token_ids(self, full_input_ids):
        if self.prompt_token_count is None:
            raise TokenConstraintError("CONSTRAINT_NOT_PREPARED")
        generated = full_input_ids[self.prompt_token_count:]
        if any(token in self.eos_token_ids for token in generated):
            return self._fail("EOS_IN_GENERATION_PREFIX", len(generated))
        text = self._decode(generated)
        self._callback_count += 1
        if not text.startswith(self._text) or self._state is None:
            return self._fail("TOKENIZER_CHANGED_GENERATED_PREFIX", len(generated))
        self._state = advance(self._state, text[len(self._text):])
        self._text = text
        if self._state is _COMPLETE:
            return self.vocabulary.eos
        if self._state is None:
            return self._fail("GENERATED_TOKEN_PREFIX_INVALID", len(generated))
        allowed, checked = self.vocabulary.allowed(self._state)
        self._candidate_evaluations += checked
        return allowed or self._fail("NO_LEGAL_SUCCESSOR_TOKEN", len(generated))

    def apply_logits(self, input_ids, scores):
        if getattr(input_ids, "shape", None) is None or int(input_ids.shape[0]) != 1:
            raise TokenConstraintError("CONSTRAINT_BATCH_UNSUPPORTED")
        allowed = self.allowed_token_ids(input_ids[0].detach().to("cpu").tolist())
        indices = self.vocabulary.indices(scores, allowed)
        masked = scores.new_full(scores.shape, float("-inf"))
        masked[0, indices] = scores[0, indices]
        return masked
