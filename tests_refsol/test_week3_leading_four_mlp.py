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


def test_four_row_mlp_accepts_only_the_two_supported_occupancies():
    model, holders = _owners()
    for occupancy in product((False, True), repeat=5):
        offsets = [127 + slot if live else 0 for slot, live in enumerate(occupancy)]
        _set_owners(model, holders, offsets)
        assert batch._can_use_four_row_mlp(model, offsets, holders) == (
            occupancy
            in ((True, True, True, True, False), (True, False, True, True, False))
        )


@pytest.mark.parametrize("interior_offset", [0, 128])
def test_four_row_mlp_rejects_stale_owners_in_the_last_layer(interior_offset):
    model, holders = _owners()
    offsets = [127, interior_offset, 129, 130, 0]
    _set_owners(model, holders, offsets)
    assert batch._can_use_four_row_mlp(model, offsets, holders)
    for offset in (128, 129):
        offsets[0] = offset
        assert not batch._can_use_four_row_mlp(model, offsets, holders)
        for holder in holders:
            holder.kv_caches[0].offset = offset
        assert batch._can_use_four_row_mlp(model, offsets, holders)
    entry = holders[-1].kv_caches[3]
    entry.offset += 1
    assert not batch._can_use_four_row_mlp(model, offsets, holders)
    entry.offset -= 1
    entry.pool = model.page_pools[0]
    assert not batch._can_use_four_row_mlp(model, offsets, holders)
    entry.pool = model.page_pools[-1]
    for absent_slot in (1, 4) if interior_offset == 0 else (4,):
        holders[-1].kv_caches[absent_slot] = TinyKvPagedCache(entry.pool)
        assert not batch._can_use_four_row_mlp(model, offsets, holders)
        holders[-1].kv_caches[absent_slot] = None
    holders[-1].kv_caches[3] = object()
    assert not batch._can_use_four_row_mlp(model, offsets, holders)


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
        return [int(prompt)]


class _Model:
    num_hidden_layers = 36

    def __init__(self, fail=False, fail_on_hole=False):
        self.page_pools = [TinyKvPagedPool() for _ in range(self.num_hidden_layers)]
        self.routes = []
        self.holders = None
        self.fail = fail
        self.fail_on_hole = fail_on_hole
        self.decode_offsets = []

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
        tokens = mx.where(inputs == 2, 2, 1)
        if type(caches[0]) is BatchingKvCache:
            self.holders = caches
            self.routes.append((singleton_slot, leading_four))
            self.decode_offsets.append(tuple(offsets))
            if leading_four and (self.fail or (self.fail_on_hole and offsets[1] == 0)):
                raise RuntimeError("injected leading-four failure")
            # Let the marked second request leave after the fourth request joins.
            finished = (inputs == 2) & (mx.array(offsets)[:, None] >= 3)
            tokens = mx.where(finished, 3, tokens)
            for cache in caches:
                for entry in cache.kv_caches:
                    if entry is not None:
                        entry.offset += 1
        else:
            assert singleton_slot is None and not leading_four
            for entry in caches:
                entry.offset += 1
        return (mx.arange(4) == tokens[..., None]).astype(mx.float32)


@pytest.mark.parametrize("fail", [False, True])
def test_private_queue_keeps_singleton_and_cleans_up_leading_four(monkeypatch, fail):
    monkeypatch.setattr(batch, "_Qwen3ModelWeek3", _Model)
    model = _Model(fail=fail)
    options = dict(max_seq_len=9, batch_size=5, prefill_step=128)
    prompts = ["0"] * 6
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


@pytest.mark.parametrize("fail", [False, True])
def test_private_queue_dispatches_and_cleans_up_the_interior_hole(monkeypatch, fail):
    monkeypatch.setattr(batch, "_Qwen3ModelWeek3", _Model)
    model = _Model(fail_on_hole=fail)
    options = dict(max_seq_len=9, batch_size=5, prefill_step=128)
    prompts = ["0", "2", "0", "0"]

    def generate():
        return batch._batch_generate_with_cli_tokenizer(
            model,
            _Tokenizer(),
            prompts,
            **options,
            _reuse_first_page=False,
            _use_singleton_mlp=True,
            _use_leading_four_mlp=True,
        )

    with mx.stream(mx.cpu):
        if fail:
            with pytest.raises(RuntimeError, match="injected leading-four failure"):
                generate()
        else:
            stock = _Model()
            assert generate() == batch.batch_generate(
                stock, _Tokenizer(), prompts, **options
            )

    hole_routes = [
        route
        for offsets, route in zip(model.decode_offsets, model.routes, strict=True)
        if tuple(offset > 0 for offset in offsets) == (True, False, True, True, False)
    ]
    assert hole_routes and all(route == (None, True) for route in hole_routes)
    assert model.routes[0] == (0, False)
    assert all(holder.kv_caches == [None] * 5 for holder in model.holders)
