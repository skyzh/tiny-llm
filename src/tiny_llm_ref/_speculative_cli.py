"""Private Week 2 reference CLI options for speculative generation."""

from functools import partial
from types import MethodType

import mlx_lm
import tokenizers
import transformers
from mlx_lm.tokenizer_utils import TokenizerWrapper

from .generate import _speculative_generate


_QWEN_BACKEND = None
_GET_VOCAB = None
if (
    mlx_lm.__version__ == "0.32.2"
    and transformers.__version__ == "5.23.0"
    and tokenizers.__version__ == "0.23.3"
):
    from transformers.models.qwen2.tokenization_qwen2 import Qwen2Tokenizer
    from transformers.tokenization_utils_tokenizers import TokenizersBackend

    _QWEN_BACKEND = Qwen2Tokenizer
    _GET_VOCAB = TokenizersBackend.get_vocab


def _native_owner(wrapper, get_vocab):
    if _QWEN_BACKEND is None or type(wrapper) is not TokenizerWrapper:
        return None

    backend = vars(wrapper).get("_tokenizer")
    if (
        type(backend) is not _QWEN_BACKEND
        or type(get_vocab) is not MethodType
        or get_vocab.__self__ is not backend
        or get_vocab.__func__ is not _GET_VOCAB
    ):
        return None

    native = vars(backend).get("_tokenizer")
    if type(native) is tokenizers.Tokenizer:
        return native
    return None


def _vocabularies_differ(target, draft, target_get_vocab, draft_get_vocab):
    target_owner = _native_owner(target, target_get_vocab)
    draft_owner = _native_owner(draft, draft_get_vocab)
    if target_owner is None or draft_owner is None or target_owner is draft_owner:
        return target_get_vocab() != draft_get_vocab()

    # The CLI owns both tokenizers throughout the comparison. Count and query
    # the draft's effective map, including added tokens, without materializing it.
    vocab = target_get_vocab()
    if len(vocab) != draft_owner.get_vocab_size(with_added_tokens=True):
        return True
    lookup = draft_owner.token_to_id
    for token, token_id in vocab.items():
        if lookup(token) != token_id:
            return True
    return False


_speculative_generate_for_cli = partial(
    _speculative_generate,
    vocabularies_differ=_vocabularies_differ,
    allow_disposable_prefill=True,
)
