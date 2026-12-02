from itertools import product
from types import SimpleNamespace

import mlx.core as mx
import pytest

from tiny_llm_ref import batch
from tiny_llm_ref.kv_cache import BatchingKvCache
from tiny_llm_ref.paged_kv_cache import TinyKvPagedCache, TinyKvPagedPool
from tiny_llm_ref.qwen3_week3 import Qwen3TransformerBlock


def test_singleton_slot_requires_matching_occupancy_and_ownership():
    pools = [TinyKvPagedPool() for _ in range(36)]
    model = SimpleNamespace(page_pools=pools)
    holders = [BatchingKvCache(5) for _ in pools]
    for occupancy in product((False, True), repeat=5):
        offsets = [128 if live else 0 for live in occupancy]
        for holder, pool in zip(holders, pools, strict=True):
            holder.kv_caches = [
                TinyKvPagedCache(pool) if live else None for live in occupancy
            ]
            for owner in holder.kv_caches:
                if owner is not None:
                    owner.offset = 128
        expected = occupancy.index(True) if sum(occupancy) == 1 else None
        assert batch._pick_singleton_mlp_slot(model, offsets, holders) == expected

    for holder, pool in zip(holders, pools, strict=True):
        owner = TinyKvPagedCache(pool)
        owner.offset = 128
        holder.kv_caches = [None, None, owner, None, None]
    offsets = [0, 0, 128, 0, 0]
    assert batch._pick_singleton_mlp_slot(model, offsets, holders) == 2
    owner = holders[-1].kv_caches[2]
    owner.offset = 129
    assert batch._pick_singleton_mlp_slot(model, offsets, holders) is None
    owner.offset = 128
    owner.pool = TinyKvPagedPool()
    assert batch._pick_singleton_mlp_slot(model, offsets, holders) is None


@pytest.mark.parametrize("slot", range(5))
def test_two_row_mlp_preserves_the_live_residual(slot):
    block = object.__new__(Qwen3TransformerBlock)
    shapes = []
    block.input_layernorm = lambda x: x
    block.self_attn = lambda x, *args: mx.zeros_like(x)
    block.post_attention_layernorm = lambda h: h * 2

    def mlp(x):
        shapes.append(x.shape)
        return x + 1

    block.mlp = mlp
    with mx.stream(mx.cpu):
        x = mx.broadcast_to(
            mx.arange(5).reshape(5, 1, 1).astype(mx.bfloat16), (5, 1, 2560)
        )
        stock = block(x, None, None)
        actual = block._forward(x, None, None, None, singleton_slot=slot)
        assert mx.array_equal(actual[slot], stock[slot]).item()
        assert shapes == [(5, 1, 2560), (2, 1, 2560)]

        shapes.clear()
        block._forward(x.astype(mx.float32), None, None, None, singleton_slot=slot)
        assert shapes == [(5, 1, 2560)]


class _Detokenizer:
    def __init__(self, tokenizer):
        self.text = ""

    def add_token(self, token):
        self.text += str(token)


class _Tokenizer:
    eos_token_id = 3
    _tokenizer = object()
    detokenizer = _Detokenizer(_tokenizer)

    def encode(self, prompt, add_special_tokens=False):
        assert not add_special_tokens
        return [int(prompt)]


class _Model:
    num_hidden_layers = 1

    def __init__(self, fail=False):
        self.page_pools = [TinyKvPagedPool()]
        self.routes = []
        self.holders = None
        self.fail = fail

    def _supports_singleton_mlp(self):
        return True

    def create_kv_cache(self):
        return [TinyKvPagedCache(self.page_pools[0])]

    def __call__(self, inputs, offsets, caches, logits_to_keep=None):
        return self._forward(inputs, offsets, caches, logits_to_keep)

    def _forward(self, inputs, offsets, caches, logits_to_keep, *, singleton_slot=None):
        assert logits_to_keep == 1
        if type(offsets) is list and isinstance(caches[0], BatchingKvCache):
            self.routes.append(singleton_slot)
            self.holders = caches[0]
            if self.fail and singleton_slot is not None:
                raise RuntimeError("injected decode failure")
            for cache in caches[0].kv_caches:
                if cache is not None:
                    cache.offset += 1
        else:
            assert singleton_slot is None
            caches[0].offset += 1
        token = mx.minimum(inputs + 1, 3)
        return (mx.arange(4) == token[..., None]).astype(mx.float32)


@pytest.mark.parametrize(
    "private,enabled,width",
    [(False, False, 5), (True, False, 5), (True, True, 4), (True, True, 5)],
)
def test_cli_opt_in_keeps_eos_and_reuse(monkeypatch, private, enabled, width):
    monkeypatch.setattr(batch, "_Qwen3ModelWeek3", _Model)
    model = _Model()
    options = dict(max_seq_len=8, batch_size=width, prefill_step=128)
    with mx.stream(mx.cpu):
        if private:
            result = batch._batch_generate_with_cli_tokenizer(
                model,
                _Tokenizer(),
                ["1", "1"],
                **options,
                _reuse_first_page=False,
                _use_singleton_mlp=enabled,
            )
        else:
            result = batch.batch_generate(model, _Tokenizer(), ["1", "1"], **options)
    assert result == [(0, "2"), (1, "2")]
    assert model.holders.kv_caches == [None] * width
    assert model.routes == (
        [0, 0] if private and enabled and width == 5 else [None, None]
    )


def test_private_decode_failure_releases_slot(monkeypatch):
    monkeypatch.setattr(batch, "_Qwen3ModelWeek3", _Model)
    model = _Model(fail=True)
    with (
        mx.stream(mx.cpu),
        pytest.raises(RuntimeError, match="injected decode failure"),
    ):
        batch._batch_generate_with_cli_tokenizer(
            model,
            _Tokenizer(),
            ["1"],
            max_seq_len=8,
            batch_size=5,
            prefill_step=128,
            _reuse_first_page=False,
            _use_singleton_mlp=True,
        )
    assert model.routes == [0]
    assert model.holders.kv_caches == [None] * 5
