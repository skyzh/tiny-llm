"""Focused regressions for Week 3 KV caches, batching, and detokenizer flushing."""

from types import SimpleNamespace

import mlx.core as mx
import pytest

from tiny_llm_ref import batch
from tiny_llm_ref.generate import simple_generate_with_kv_cache
from tiny_llm_ref.kv_cache import BatchingKvCache, TinyKvFullCache
from tiny_llm_ref.paged_kv_cache import TinyKvPagedCache, TinyKvPagedPool
from .utils import assert_allclose


def test_paged_pool_preallocated_growth_and_read_page_bounds():
    with mx.stream(mx.gpu):
        pool = TinyKvPagedPool(page_size=4)
        k = mx.ones((1, 2, 4, 4), dtype=mx.float32)
        v = mx.ones((1, 2, 4, 4), dtype=mx.float32) * 2.0

        for i in range(4):
            page = pool.allocate_page()
            pool.write_page_slice(page, 0, k * (i + 1), v * (i + 1))

        assert pool.capacity == 4
        assert pool.num_pages == 4

        p4 = pool.allocate_page()
        p5 = pool.allocate_page()
        assert (p4, p5) == (4, 5)

        with pytest.raises(ValueError, match="out of range"):
            pool.read_page(-1)
        with pytest.raises(ValueError, match="out of range"):
            pool.read_page(-2)
        with pytest.raises(ValueError, match="out of range"):
            pool.read_page(p4)

        pool.write_page_slice(p4, 0, k * 5, v * 5)
        assert pool.capacity >= 6
        assert pool.copied_pages_on_growth == 4
        rk0, rv0 = pool.read_page(0)
        rk4, rv4 = pool.read_page(p4)
        assert_allclose(rk0, k, mx.float32)
        assert_allclose(rv0, v, mx.float32)
        assert_allclose(rk4, k * 5, mx.float32)
        assert_allclose(rv4, v * 5, mx.float32)


def test_batching_kv_cache_slot_bounds_overwrite_and_dense_guards():
    with mx.stream(mx.gpu):
        pool = TinyKvPagedPool(page_size=4)
        c1 = TinyKvPagedCache(pool)
        c2 = TinyKvPagedCache(pool)
        chunk = mx.ones((1, 1, 2, 4), dtype=mx.float32)
        c1.update_and_fetch_paged(chunk, chunk)

        cache = BatchingKvCache(max_active_requests=2, max_seq_len=3)
        with pytest.raises(ValueError, match="without active requests"):
            cache.update_and_fetch(
                mx.zeros((2, 1, 1, 4), dtype=mx.float32),
                mx.zeros((2, 1, 1, 4), dtype=mx.float32),
                mask_length=1,
            )

        with pytest.raises(ValueError, match="out of range"):
            cache.add_request(c1, -1)
        with pytest.raises(ValueError, match="out of range"):
            cache.add_request(c1, 2)
        with pytest.raises(ValueError, match="out of range"):
            cache.remove_request(-1)
        with pytest.raises(ValueError, match="out of range"):
            cache.remove_request(2)

        cache.add_request(c1, 0)
        with pytest.raises(ValueError, match="already occupied"):
            cache.add_request(c2, 0)
        cache.remove_request(0)
        assert pool.used_page_ids == set()

        dense = BatchingKvCache(max_active_requests=1, max_seq_len=2)
        slot = TinyKvFullCache()
        slot.update_and_fetch(
            mx.ones((1, 1, 2, 4), dtype=mx.float32),
            mx.ones((1, 1, 2, 4), dtype=mx.float32),
        )
        dense.add_request(slot, 0)
        with pytest.raises(ValueError, match="max_seq_len"):
            dense.update_and_fetch(
                mx.ones((1, 1, 1, 4), dtype=mx.float32),
                mx.ones((1, 1, 1, 4), dtype=mx.float32),
                mask_length=1,
            )
        assert slot.offset == 2

        custom_batch = BatchingKvCache(max_active_requests=1, max_seq_len=4)
        custom_batch.add_request(TinyKvFullCache(), 0)
        explicit_mask = mx.array([[-1.5, 0.0]], dtype=mx.float32)
        _, _, _, out_mask = custom_batch.update_and_fetch(
            mx.ones((1, 1, 2, 4), dtype=mx.float32),
            mx.ones((1, 1, 2, 4), dtype=mx.float32),
            mask_length=1,
            mask=explicit_mask,
        )
        assert_allclose(out_mask, explicit_mask.reshape(1, 1, 1, 2), mx.float32)


class _BufferedDetokenizer:
    """Buffers the newest token until a subsequent token or finalize() arrives."""

    def __init__(self, _tokenizer=None):
        self.reset()

    def reset(self):
        self._pending = ""
        self._text = ""
        self.last_segment = ""

    def add_token(self, token):
        piece = {1: "A", 2: "B"}[int(token)]
        self.last_segment = self._pending
        self._text += self._pending
        self._pending = piece

    def finalize(self):
        self.last_segment = self._pending
        self._text += self._pending
        self._pending = ""

    @property
    def text(self):
        return self._text


def test_simple_generate_with_kv_cache_finalizes_tail_and_rejects_empty_prompt(capsys):
    class Tokenizer:
        eos_token_id = 99
        detokenizer = _BufferedDetokenizer()

        def encode(self, prompt, add_special_tokens=False):
            return [] if prompt == "" else [4, 5]

    class Model:
        def __init__(self):
            self.cache_created = False
            self.step = 0

        def create_kv_cache(self):
            self.cache_created = True
            return [TinyKvFullCache()]

        def __call__(self, inputs, offset, cache, logits_to_keep=1):
            values = mx.ones((1, 1, inputs.shape[1], 1), dtype=mx.float32)
            cache[0].update_and_fetch(values, values)
            next_id = [1, 2, 99][self.step]
            self.step += 1
            logits = mx.full((1, 1, 100), -10.0, dtype=mx.float32)
            logits[0, 0, next_id] = 10.0
            return logits

    empty_model = Model()
    with pytest.raises(ValueError, match="at least one token"):
        simple_generate_with_kv_cache(empty_model, Tokenizer(), "", max_tokens=2)
    assert not empty_model.cache_created

    model = Model()
    returned = simple_generate_with_kv_cache(model, Tokenizer(), "hi", max_tokens=4)
    assert capsys.readouterr().out == "AB"
    assert returned == "AB"


def test_batch_generate_finalizes_buffered_detokenizer_and_rejects_empty_prompt(
    monkeypatch,
):
    class Tokenizer:
        eos_token_id = 0
        _tokenizer = None
        detokenizer = _BufferedDetokenizer()

        def encode(self, prompt, add_special_tokens=False):
            return [] if prompt == "" else [1]

    class FailCacheModel:
        num_hidden_layers = 0

        def create_kv_cache(self):
            pytest.fail("cache created before empty prompt rejection")

    with pytest.raises(ValueError, match="at least one token"):
        batch.Request(FailCacheModel(), Tokenizer(), "")

    monkeypatch.setattr(batch, "_print_progress", lambda *args: None)
    model = SimpleNamespace(num_hidden_layers=0, create_kv_cache=list)

    # Completion immediately after prefill (max_seq_len=2 -> 1 prompt + 1 emitted token)
    monkeypatch.setattr(batch, "_step", lambda *args, **kwargs: mx.array([1]))
    assert batch.batch_generate(
        model, Tokenizer(), ["p"], max_seq_len=2, batch_size=1, prefill_step=1
    ) == [(0, "A")]

    # Completion during decode on EOS while second token is still buffered
    emitted = iter([mx.array([1]), mx.array([2]), mx.array([0])])
    monkeypatch.setattr(batch, "_step", lambda *args, **kwargs: next(emitted))
    assert batch.batch_generate(
        model, Tokenizer(), ["p"], max_seq_len=5, batch_size=1, prefill_step=1
    ) == [(0, "AB")]
