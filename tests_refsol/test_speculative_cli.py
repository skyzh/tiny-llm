from types import MethodType

import pytest

from tiny_llm_ref import _speculative_cli as cli


@pytest.fixture
def stock_pair():
    if cli._QWEN_BACKEND is None:
        pytest.skip("requires the frozen CLI tokenizer dependencies")

    from mlx_lm.tokenizer_utils import NaiveStreamingDetokenizer, TokenizerWrapper

    vocab = {"<|endoftext|>": 0, "a": 1, "b": 2}
    target = cli._QWEN_BACKEND(vocab=vocab)
    draft = cli._QWEN_BACKEND(vocab=dict(reversed(tuple(vocab.items()))))
    return (
        TokenizerWrapper(target, NaiveStreamingDetokenizer),
        TokenizerWrapper(draft, NaiveStreamingDetokenizer),
    )


def test_cli_guard_selects_exact_pair_and_compares_effective_vocabulary(stock_pair):
    target, draft = stock_pair
    target_owner = cli._native_owner(target, target.get_vocab)
    draft_owner = cli._native_owner(draft, draft.get_vocab)
    assert target_owner is target._tokenizer.backend_tokenizer
    assert draft_owner is draft._tokenizer.backend_tokenizer
    assert target_owner is not draft_owner

    compare = cli._vocabularies_differ
    assert not compare(target, draft, target.get_vocab, draft.get_vocab)
    draft.add_tokens(["extra"])
    assert compare(target, draft, target.get_vocab, draft.get_vocab)
    target.add_tokens(["extra"])
    assert not compare(target, draft, target.get_vocab, draft.get_vocab)

    from tokenizers.models import BPE

    draft_owner.model = BPE({"<|endoftext|>": 0, "a": 2, "b": 1}, [])
    assert len(target.get_vocab()) == len(draft.get_vocab())
    assert compare(target, draft, target.get_vocab, draft.get_vocab)


def test_overridden_vocabulary_uses_original_public_calls_in_order(stock_pair):
    target, draft = stock_pair
    calls = []

    def target_vocab(self):
        calls.append("target")
        return {"a": 1}

    def draft_vocab(self):
        calls.append("draft")
        return {"a": 2}

    target_get_vocab = MethodType(target_vocab, target._tokenizer)
    draft_get_vocab = MethodType(draft_vocab, draft._tokenizer)
    assert cli._native_owner(target, target_get_vocab) is None
    assert cli._vocabularies_differ(target, draft, target_get_vocab, draft_get_vocab)
    assert calls == ["target", "draft"]


def test_cli_falls_back_for_unrecognized_caller_and_preserves_validation():
    calls = []

    class CustomTokenizer:
        eos_token_ids = {0}

        def __init__(self, name, vocab):
            self.name = name
            self.vocab = vocab

        def encode(self, text, *, add_special_tokens):
            calls.append(f"encode {self.name}")
            assert add_special_tokens is False
            return [1]

        def get_vocab(self):
            calls.append(f"vocab {self.name}")
            return self.vocab

    target = CustomTokenizer("target", {"a": 1})
    draft = CustomTokenizer("draft", {"a": 2})
    with pytest.raises(ValueError, match="different token ids"):
        cli._speculative_generate_for_cli(None, None, draft, target, "a")
    assert calls == ["encode target", "encode draft", "vocab target", "vocab draft"]
