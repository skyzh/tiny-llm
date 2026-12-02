from itertools import product
from types import SimpleNamespace

import mlx.core as mx
import pytest

from tiny_llm_ref import batch
from tiny_llm_ref.kv_cache import BatchingKvCache
from tiny_llm_ref.paged_kv_cache import TinyKvPagedCache, TinyKvPagedPool
from tiny_llm_ref.qwen3_week3 import Qwen3TransformerBlock


def _owners():
    model = SimpleNamespace(page_pools=[TinyKvPagedPool() for _ in range(36)])
    return model, [BatchingKvCache(5) for _ in model.page_pools]


def _set_owners(model, holders, offsets):
    for holder, pool in zip(holders, model.page_pools, strict=True):
        holder.kv_caches = [TinyKvPagedCache(pool) if n else None for n in offsets]
        for entry, offset in zip(holder.kv_caches, offsets, strict=True):
            if entry is not None:
                entry.offset = offset


def test_leading_four_requires_exact_ownership_in_every_layer():
    model, holders = _owners()
    for occupancy in product((False, True), repeat=5):
        offsets = [127 + slot if live else 0 for slot, live in enumerate(occupancy)]
        _set_owners(model, holders, offsets)
        assert batch._has_leading_four_mlp_owners(model, offsets, holders) == (
            occupancy == (True, True, True, True, False)
        )

    offsets = [127, 128, 129, 130, 0]
    _set_owners(model, holders, offsets)
    assert batch._has_leading_four_mlp_owners(model, offsets, holders)
    for offset in (128, 129):
        offsets[0] = offset
        assert not batch._has_leading_four_mlp_owners(model, offsets, holders)
        for holder in holders:
            holder.kv_caches[0].offset = offset
        assert batch._has_leading_four_mlp_owners(model, offsets, holders)
    entry = holders[-1].kv_caches[3]
    entry.offset += 1
    assert not batch._has_leading_four_mlp_owners(model, offsets, holders)
    entry.offset -= 1
    entry.pool = model.page_pools[0]
    assert not batch._has_leading_four_mlp_owners(model, offsets, holders)
    entry.pool = model.page_pools[-1]
    holders[-1].kv_caches[4] = TinyKvPagedCache(entry.pool)
    assert not batch._has_leading_four_mlp_owners(model, offsets, holders)


def test_leading_four_reconstructs_the_full_width_residual():
    block = object.__new__(Qwen3TransformerBlock)
    shapes = []
    block.input_layernorm = lambda x: x
    block.self_attn = lambda x, *args: mx.ones_like(x)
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
        actual = block._forward(x, None, None, None, leading_four=True)
        assert mx.array_equal(actual[:4], stock[:4]).item()
        assert mx.array_equal(actual[4], x[4] + 1).item()
        assert shapes == [(5, 1, 2560), (4, 1, 2560)]
        shapes.clear()
        block._forward(x.astype(mx.float32), None, None, None, leading_four=True)
        block._forward(x[:, :, :128], None, None, None, leading_four=True)
        assert shapes == [(5, 1, 2560), (5, 1, 128)]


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
        return [0]


class _Model:
    num_hidden_layers = 36

    def __init__(self, fail=False):
        self.page_pools = [TinyKvPagedPool() for _ in range(self.num_hidden_layers)]
        self.routes = []
        self.holders = None
        self.fail = fail

    def _supports_singleton_mlp(self):
        return True

    def create_kv_cache(self):
        return [TinyKvPagedCache(pool) for pool in self.page_pools]

    def __call__(self, inputs, offsets, caches, logits_to_keep=None):
        return self._forward(inputs, offsets, caches, logits_to_keep)

    def _forward(
        self,
        inputs,
        offsets,
        caches,
        logits_to_keep,
        *,
        singleton_slot=None,
        leading_four=False,
    ):
        assert logits_to_keep == 1
        if type(caches[0]) is BatchingKvCache:
            self.holders = caches
            self.routes.append((singleton_slot, leading_four))
            if leading_four and self.fail:
                raise RuntimeError("injected leading-four failure")
            for cache in caches:
                for entry in cache.kv_caches:
                    if entry is not None:
                        entry.offset += 1
        else:
            assert singleton_slot is None and not leading_four
            for entry in caches:
                entry.offset += 1
        return (mx.arange(4) == mx.ones_like(inputs)[..., None]).astype(mx.float32)


@pytest.mark.parametrize("fail", [False, True])
def test_private_queue_keeps_singleton_and_cleans_up_leading_four(monkeypatch, fail):
    monkeypatch.setattr(batch, "_Qwen3ModelWeek3", _Model)
    model = _Model(fail=fail)
    options = dict(max_seq_len=9, batch_size=5, prefill_step=128)
    prompts = ["prompt"] * 6
    with mx.stream(mx.cpu):
        if fail:
            with pytest.raises(RuntimeError, match="injected leading-four failure"):
                batch._batch_generate_with_cli_tokenizer(
                    model,
                    _Tokenizer(),
                    prompts,
                    **options,
                    _reuse_first_page=False,
                    _use_singleton_mlp=True,
                    _use_leading_four_mlp=True,
                )
        else:
            actual = batch._batch_generate_with_cli_tokenizer(
                model,
                _Tokenizer(),
                prompts,
                **options,
                _reuse_first_page=False,
                _use_singleton_mlp=True,
                _use_leading_four_mlp=True,
            )
            stock = _Model()
            assert actual == batch.batch_generate(
                stock, _Tokenizer(), prompts, **options
            )
            assert stock.routes and set(stock.routes) == {(None, False)}
            assert (None, False) in model.routes  # Full occupancy takes the stock path.
    assert model.routes[0] == (0, False)
    assert (None, True) in model.routes
    assert all(holder.kv_caches == [None] * 5 for holder in model.holders)
