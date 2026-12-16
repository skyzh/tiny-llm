"""Focused GPU safety and numerical regressions for Metal attention kernels."""

from math import prod

import mlx.core as mx
import pytest

from extensions_ref import tiny_llm_ext_ref
from tiny_llm_ref.attention import (
    paged_attention,
    scaled_dot_product_attention_grouped,
)
from tiny_llm_ref.week2_kernels import (
    decode_attention_custom,
    scaled_dot_product_attention,
)
from .utils import assert_allclose


def _fixture(shape: tuple[int, ...], phase: float, dtype=mx.bfloat16) -> mx.array:
    values = mx.sin(mx.arange(prod(shape), dtype=mx.float32) * 0.017 + phase)
    return values.reshape(shape).astype(dtype)


def test_paged_attention_mma_negative_single_page_tile_entry_is_safe():
    with mx.stream(mx.gpu):
        query = _fixture((1, 16, 128), 0.1, mx.bfloat16)
        key_pages = _fixture((2, 1, 32, 128), 0.7, mx.bfloat16)
        value_pages = _fixture((2, 1, 32, 128), 1.3, mx.bfloat16)
        scale = 128**-0.5

        all_missing = tiny_llm_ext_ref.paged_attention(
            mx.contiguous(query),
            mx.contiguous(key_pages),
            mx.contiguous(value_pages),
            mx.array([[-1]], dtype=mx.int32),
            mx.array([32], dtype=mx.int32),
            scale,
            False,
            1,
            1,
        )
        mx.eval(all_missing)
        assert bool(mx.all(mx.isfinite(all_missing)).item())
        assert float(mx.max(mx.abs(all_missing)).item()) == 0.0

        second_tile_missing = tiny_llm_ext_ref.paged_attention(
            mx.contiguous(query),
            mx.contiguous(key_pages),
            mx.contiguous(value_pages),
            mx.array([[0, -1]], dtype=mx.int32),
            mx.array([64], dtype=mx.int32),
            scale,
            False,
            1,
            1,
        )
        expected = scaled_dot_product_attention_grouped(
            query[None],
            key_pages[:1],
            value_pages[:1],
            scale=scale,
            mask=None,
        )[0]
        mx.eval(second_tile_missing, expected)
        assert bool(mx.all(mx.isfinite(second_tile_missing)).item())
        assert_allclose(
            second_tile_missing, expected, mx.bfloat16, rtol=2e-2, atol=2e-2
        )


@pytest.mark.parametrize("poison", (float("nan"), float("inf")))
def test_paged_attention_scalar_ignores_nonfinite_recycled_page_tail(poison: float):
    with mx.stream(mx.gpu):
        query = _fixture((1, 4, 10, 64), 0.1, mx.float32)
        dense_key = _fixture((1, 2, 10, 64), 0.7, mx.float32)
        dense_value = _fixture((1, 2, 10, 64), 1.3, mx.float32)

        key_pages = mx.full((1, 2, 32, 64), poison, dtype=mx.float32)
        value_pages = mx.full((1, 2, 32, 64), poison, dtype=mx.float32)
        key_pages[0, :, :10, :] = dense_key[0]
        value_pages[0, :, :10, :] = dense_value[0]

        actual = paged_attention(
            query,
            key_pages,
            value_pages,
            mx.array([[0]], dtype=mx.int32),
            mx.array([10], dtype=mx.int32),
            page_size=32,
            mask="causal",
        )
        expected = scaled_dot_product_attention_grouped(
            query,
            dense_key,
            dense_value,
            mask="causal",
        )
        mx.eval(actual, expected)
        assert bool(mx.all(mx.isfinite(actual)).item())
        assert_allclose(actual, expected, mx.float32, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("head_dim", (254, 255, 256))
def test_week2_decode_attention_handles_head_dim_up_to_256(head_dim: int):
    with mx.stream(mx.gpu):
        query = _fixture((1, 4, 1, head_dim), 0.1, mx.float32)
        key = _fixture((1, 2, 19, head_dim), 0.7, mx.float32)
        value = _fixture((1, 2, 19, head_dim), 1.3, mx.float32)
        scale = head_dim**-0.5

        actual = decode_attention_custom(query, key, value, scale)
        expected = scaled_dot_product_attention(query, key, value, scale)
        mx.eval(actual, expected)
        assert bool(mx.all(mx.isfinite(actual)).item())
        assert_allclose(actual, expected, mx.float32, rtol=1e-4, atol=1e-4)


def test_week2_decode_attention_fully_masked_and_short_causal_are_finite_zero():
    with mx.stream(mx.gpu):
        query = _fixture((1, 4, 1, 64), 0.1, mx.float32)
        key = _fixture((1, 2, 8, 64), 0.7, mx.float32)
        value = _fixture((1, 2, 8, 64), 1.3, mx.float32)
        mask = mx.full((1, 4, 1, 8), -mx.inf, dtype=mx.float32)

        masked = decode_attention_custom(query, key, value, 64**-0.5, mask=mask)
        mx.eval(masked)
        assert bool(mx.all(mx.isfinite(masked)).item())
        assert float(mx.max(mx.abs(masked)).item()) == 0.0

        causal_q = _fixture((1, 4, 4, 64), 0.2, mx.float32)
        causal_k = _fixture((1, 2, 2, 64), 0.5, mx.float32)
        causal_v = _fixture((1, 2, 2, 64), 0.9, mx.float32)
        causal_out = decode_attention_custom(
            causal_q, causal_k, causal_v, 64**-0.5, mask="causal"
        )
        mx.eval(causal_out)
        assert bool(mx.all(mx.isfinite(causal_out)).item())
        assert float(mx.max(mx.abs(causal_out[:, :, :2, :])).item()) == 0.0
        expected_tail = scaled_dot_product_attention(
            causal_q[:, :, 2:, :],
            causal_k,
            causal_v,
            64**-0.5,
            mask="causal",
        )
        mx.eval(expected_tail)
        assert_allclose(
            causal_out[:, :, 2:, :], expected_tail, mx.float32, rtol=1e-4, atol=1e-4
        )
