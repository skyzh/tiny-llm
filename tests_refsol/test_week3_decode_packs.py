from math import prod

import mlx.core as mx
import pytest
from extensions_ref.tiny_llm_ext_ref import _ext

from tiny_llm_ref._decode_packs import _supports_decode_packs


def test_private_decode_pack_preserves_held_output_and_rejects_retired_owner():
    if not _supports_decode_packs():
        pytest.skip("requires the packaged decode pack on MLX 0.32.4 and M4 Pro")

    def data(shape, shift):
        return (
            ((mx.arange(shift, shift + prod(shape)) % 97) / 97)
            .astype(mx.bfloat16)
            .reshape(shape)
        )

    with mx.stream(mx.gpu):
        query = data((160, 1, 128), 1)
        roots = [
            (data((4, 8, 128, 128), shift), data((4, 8, 128, 128), shift + 1))
            for shift in (3, 13, 23)
        ]
        table = mx.array([[0], [1], [2], [-1], [-1]], dtype=mx.int32)
        lengths = mx.array([11, 39, 128, 0, 0], dtype=mx.int32)
        scale = 128**-0.5
        owner = _ext._new_decode_pack_turn()
        outputs = []
        expected = []
        for layer, (key, value) in enumerate(roots):
            actual = _ext._paged_attention_with_decode_pack(
                query, key, value, table, lengths, scale, True, 3, layer, owner
            )
            assert actual is not None
            stock = _ext.paged_attention(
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
            mx.eval(actual, stock)
            outputs.append(actual)
            expected.append(stock)
        owner._retire()
        for actual, stock in zip(outputs, expected, strict=True):
            assert mx.array_equal(actual.view(mx.uint16), stock.view(mx.uint16)).item()

        key, value = roots[-1]
        with pytest.raises(RuntimeError, match="retired decode pack turn"):
            _ext._paged_attention_with_decode_pack(
                query, key, value, table, lengths, scale, True, 3, 4, owner
            )
        assert (
            _ext._paged_attention_with_decode_pack(
                query, key, value, table, lengths, scale, True, 4, 4, owner
            )
            is None
        )
