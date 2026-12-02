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


def test_four_row_mlp_selects_only_the_three_supported_occupancies():
    model, holders = _owners()
    for occupancy in product((False, True), repeat=5):
        offsets = [127 + slot if live else 0 for slot, live in enumerate(occupancy)]
        _set_owners(model, holders, offsets)
        expected_idle_slot = {
            (True, True, True, True, False): 4,
            (True, False, True, True, False): 4,
            (True, False, True, True, True): 1,
        }.get(occupancy)
        assert (
            batch._pick_four_row_mlp_restore_slot(model, offsets, holders)
            == expected_idle_slot
        )


@pytest.mark.parametrize(
    "offsets, idle_slot",
    [
        ([127, 128, 129, 130, 0], 4),
        ([127, 0, 129, 130, 0], 4),
        ([127, 0, 129, 130, 131], 1),
    ],
)
def test_four_row_mlp_rejects_stale_owners_in_the_last_layer(offsets, idle_slot):
    model, holders = _owners()
    offsets = list(offsets)
    _set_owners(model, holders, offsets)
    assert batch._pick_four_row_mlp_restore_slot(model, offsets, holders) == idle_slot
    for offset in (128, 129):
        offsets[0] = offset
        assert batch._pick_four_row_mlp_restore_slot(model, offsets, holders) is None
        for holder in holders:
            holder.kv_caches[0].offset = offset
        assert batch._pick_four_row_mlp_restore_slot(model, offsets, holders) == idle_slot

    for slot, offset in enumerate(offsets):
        entries = holders[-1].kv_caches
        if offset == 0:
            entries[slot] = TinyKvPagedCache(model.page_pools[-1])
            assert batch._pick_four_row_mlp_restore_slot(model, offsets, holders) is None
            entries[slot] = None
            continue
        entry = entries[slot]
        entry.offset += 1
        assert batch._pick_four_row_mlp_restore_slot(model, offsets, holders) is None
        entry.offset -= 1
        entry.pool = model.page_pools[0]
        assert batch._pick_four_row_mlp_restore_slot(model, offsets, holders) is None
        entry.pool = model.page_pools[-1]
        entries[slot] = object()
        assert batch._pick_four_row_mlp_restore_slot(model, offsets, holders) is None
        entries[slot] = entry


@pytest.mark.parametrize(
    "route, idle_slot", [({"leading_four": True}, 4), ({"packed_four": True}, 1)]
)
def test_four_row_mlp_reconstructs_the_full_width_residual(route, idle_slot):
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
        actual = block._forward(x, None, None, None, **route)
        for slot in range(5):
            expected = x[slot] + 1 if slot == idle_slot else stock[slot]
            assert mx.array_equal(actual[slot], expected).item()
        assert shapes == [(5, 1, 2560), (4, 1, 2560)]
        shapes.clear()
        block._forward(x.astype(mx.float32), None, None, None, **route)
        block._forward(x[:, :, :128], None, None, None, **route)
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

    def __init__(self, fail=False, fail_on_hole=False, finish_marked_at=3):
        self.page_pools = [TinyKvPagedPool() for _ in range(self.num_hidden_layers)]
        self.routes = []
        self.holders = None
        self.fail = fail
        self.fail_on_hole = fail_on_hole
        self.finish_marked_at = finish_marked_at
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
        packed_four=False,
    ):
        assert logits_to_keep == 1
        tokens = mx.where(inputs == 2, 2, 1)
        if type(caches[0]) is BatchingKvCache:
            self.holders = caches
            self.routes.append((singleton_slot, leading_four, packed_four))
            self.decode_offsets.append(tuple(offsets))
            if (leading_four and self.fail) or (
                self.fail_on_hole
                and (packed_four or (leading_four and offsets[1] == 0))
            ):
                raise RuntimeError("injected four-row failure")
            # Let the marked second request leave after the final request joins.
            finished = (inputs == 2) & (
                mx.array(offsets)[:, None] >= self.finish_marked_at
            )
            tokens = mx.where(finished, 3, tokens)
            for cache in caches:
                for entry in cache.kv_caches:
                    if entry is not None:
                        entry.offset += 1
        else:
            assert singleton_slot is None and not leading_four and not packed_four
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
            with pytest.raises(RuntimeError, match="injected four-row failure"):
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
            assert stock.routes and set(stock.routes) == {(None, False, False)}
            assert (
                None,
                False,
                False,
            ) in model.routes  # Full occupancy takes the stock path.
    assert model.routes[0] == (0, False, False)
    assert (None, True, False) in model.routes
    assert all(holder.kv_caches == [None] * 5 for holder in model.holders)


@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("packed", [False, True])
def test_private_queue_dispatches_and_cleans_up_the_interior_hole(
    monkeypatch, fail, packed
):
    monkeypatch.setattr(batch, "_Qwen3ModelWeek3", _Model)
    finish_marked_at = 4 if packed else 3
    model = _Model(fail_on_hole=fail, finish_marked_at=finish_marked_at)
    options = dict(max_seq_len=9, batch_size=5, prefill_step=128)
    prompts = ["0", "2", "0", "0", "0"] if packed else ["0", "2", "0", "0"]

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
            with pytest.raises(RuntimeError, match="injected four-row failure"):
                generate()
        else:
            stock = _Model(finish_marked_at=finish_marked_at)
            assert generate() == batch.batch_generate(
                stock, _Tokenizer(), prompts, **options
            )

    hole_routes = [
        route
        for offsets, route in zip(model.decode_offsets, model.routes, strict=True)
        if tuple(offset > 0 for offset in offsets) == (True, False, True, True, packed)
    ]
    assert hole_routes and all(
        route == (None, not packed, packed) for route in hole_routes
    )
    assert model.routes[0] == (0, False, False)
    assert all(holder.kv_caches == [None] * 5 for holder in model.holders)


def test_cli_readback_failure_retires_decode_pack_with_traceback_held(monkeypatch):
    from tiny_llm_ref._decode_packs import _decode_pack_turn

    class Pack:
        retired = False

        def _retire(self):
            assert not self.retired
            self.retired = True

    class FailingReadback:
        def __getitem__(self, index):
            return self

        def item(self):
            raise RuntimeError("injected token readback failure")

    monkeypatch.setattr(batch, "_Qwen3ModelWeek3", _Model)
    monkeypatch.setattr(batch, "_supports_decode_packs", lambda: True)
    model = _Model()
    model.precision = mx.bfloat16
    model.page_size = 128
    original_step = batch._step
    failed_pack = Pack()
    fail = True

    def step(model, inputs, offsets, caches, **kwargs):
        result = original_step(model, inputs, offsets, caches, **kwargs)
        turn = _decode_pack_turn.get()
        if type(caches[0]) is BatchingKvCache:
            assert turn is not None
            assert all(holder.max_active_requests == 5 for holder in caches)
            if fail:
                turn._native = failed_pack
                return FailingReadback()
        else:
            assert turn is None
        return result

    def generate():
        return batch._batch_generate_with_cli_tokenizer(
            model,
            _Tokenizer(),
            ["0", "2", "0"],
            max_seq_len=9,
            batch_size=5,
            prefill_step=128,
            _reuse_first_page=False,
            _reuse_decode_packs=True,
        )

    with mx.stream(mx.cpu):
        expected = batch.batch_generate(
            _Model(),
            _Tokenizer(),
            ["0", "2", "0"],
            max_seq_len=9,
            batch_size=5,
            prefill_step=128,
        )
        monkeypatch.setattr(batch, "_step", step)
        with pytest.raises(
            RuntimeError, match="injected token readback failure"
        ) as error:
            generate()
        assert error.value.__traceback__ is not None
        assert failed_pack.retired and _decode_pack_turn.get() is None
        assert all(holder.kv_caches == [None] * 5 for holder in model.holders)
        fail = False
        assert generate() == expected
        assert error.value.__traceback__ is not None
    assert _decode_pack_turn.get() is None
    assert all(holder.kv_caches == [None] * 5 for holder in model.holders)


def test_submitted_pack_fault_with_traceback_and_held_output(monkeypatch):
    from traceback import extract_tb

    from extensions_ref.tiny_llm_ext_ref import _ext
    from tiny_llm_ref._decode_packs import _decode_pack_turn, _supports_decode_packs

    if not _supports_decode_packs():
        pytest.skip("requires the packaged decode pack on MLX 0.32.4 and M4 Pro")

    monkeypatch.setattr(batch, "_Qwen3ModelWeek3", _Model)
    model = _Model()
    model.precision = mx.bfloat16
    model.page_size = 128
    original_step = batch._step
    options = dict(max_seq_len=9, batch_size=5, prefill_step=128)
    prompts = ["0", "2", "0"]
    held = None
    failed_owner = None
    fail = True

    with mx.stream(mx.gpu):
        query = mx.ones((160, 1, 128), dtype=mx.bfloat16)
        key = mx.ones((4, 8, 128, 128), dtype=mx.bfloat16)
        value = key * 2
        table = mx.array([[0], [1], [2], [-1], [-1]], dtype=mx.int32)
        lengths = mx.array([11, 39, 128, 0, 0], dtype=mx.int32)
        scale = 128**-0.5
        expected_output = _ext.paged_attention(
            query,
            mx.contiguous(key[:3]),
            mx.contiguous(value[:3]),
            table,
            lengths,
            scale,
            True,
            8,
            32,
        )
        mx.eval(expected_output)
        expected = batch.batch_generate(_Model(), _Tokenizer(), prompts, **options)

        def pack(q, owner):
            return _ext._paged_attention_with_decode_pack(
                q, key, value, table, lengths, scale, True, 3, 0, owner
            )

        def step(model, inputs, offsets, caches, **flags):
            nonlocal held, failed_owner
            tokens = original_step(model, inputs, offsets, caches, **flags)
            if type(caches[0]) is not BatchingKvCache:
                for cache in caches:
                    cache.page_ids.append(cache.pool.allocate_page())
                    cache.page_lens.append(1)
                return tokens
            turn = _decode_pack_turn.get()
            owner = _ext._new_decode_pack_turn()
            turn._native = owner
            output = pack(query, owner)
            if fail:
                assert all(pool.used_page_ids for pool in model.page_pools)
                held, failed_owner = output, owner
                # A dependent reader with a duplicate layer fails during lazy
                # scalar evaluation after the first pack and reader are encoded.
                return mx.argmax(pack(held, owner).reshape(5, -1), axis=1)
            return mx.where(mx.all(mx.isfinite(output)), tokens, mx.zeros_like(tokens))

        def generate():
            return batch._batch_generate_with_cli_tokenizer(
                model,
                _Tokenizer(),
                prompts,
                **options,
                _reuse_first_page=False,
                _reuse_decode_packs=True,
            )

        monkeypatch.setattr(batch, "_step", step)
        with pytest.raises(RuntimeError, match="stale or out-of-order") as error:
            generate()
        traceback = error.value.__traceback__
        assert any(
            frame.name == "_batch_generate" and "next_tokens[i].item()" in frame.line
            for frame in extract_tb(traceback)
        )
        assert _decode_pack_turn.get() is None
        assert all(holder.kv_caches == [None] * 5 for holder in model.holders)
        assert all(not pool.used_page_ids for pool in model.page_pools)
        with pytest.raises(RuntimeError, match="retired decode pack turn"):
            pack(query, failed_owner)

        fail = False
        assert generate() == expected
        assert error.value.__traceback__ is traceback
        assert mx.array_equal(
            held.view(mx.uint16), expected_output.view(mx.uint16)
        ).item()
        assert _decode_pack_turn.get() is None
        assert all(holder.kv_caches == [None] * 5 for holder in model.holders)
        assert all(not pool.used_page_ids for pool in model.page_pools)
