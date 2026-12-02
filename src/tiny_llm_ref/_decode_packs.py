"""Turn-owned K/V packing for the private Week 3 decode scheduler."""

from contextvars import ContextVar

import mlx.core as mx
from extensions_ref.tiny_llm_ext_ref import _ext

from .kv_cache import BatchingKvCache
from .paged_kv_cache import TinyKvPagedCache, TinyKvPagedPool


_decode_pack_turn = ContextVar("_decode_pack_turn", default=None)


def _supports_decode_packs():
    return (
        hasattr(_ext, "_new_decode_pack_turn")
        and hasattr(_ext, "_paged_attention_with_decode_pack")
        and mx.__version__ == "0.32.4"
        and mx.default_device().type == mx.gpu
        and mx.device_info()["architecture"] == "applegpu_g16s"
    )


class _DecodePackTurn:
    def __init__(self, caches, pools):
        self._layers = {
            id(cache): (layer, pool)
            for layer, (cache, pool) in enumerate(zip(caches, pools, strict=True))
        }
        self._native = None
        self._token = None

    def __enter__(self):
        self._token = _decode_pack_turn.set(self)
        return self

    def __exit__(self, *exc):
        try:
            if self._native is not None:
                # Retire even if the caller keeps the traceback and all its locals.
                self._native._retire()
                self._native = None
        finally:
            _decode_pack_turn.reset(self._token)
            self._token = None

    def _select(self, cache, query, metadata):
        if (
            type(cache) is not BatchingKvCache
            or query.shape != (5, 32, 1, 128)
            or query.dtype != mx.bfloat16
            or metadata.page_size != 128
        ):
            return None
        entry = self._layers.get(id(cache))
        if entry is None:
            return None
        layer, pool = entry
        if type(pool) is not TinyKvPagedPool:
            return None
        pages = metadata.key_pages.shape[0]
        if (
            pages != pool.num_pages
            or not 0 < pages < pool.capacity
            or pages > 64
            or any(
                owner is not None
                and (type(owner) is not TinyKvPagedCache or owner.pool is not pool)
                for owner in cache.kv_caches
            )
        ):
            return None
        if self._native is None:
            self._native = _ext._new_decode_pack_turn()
        return (pool._key_pages, pool._value_pages, layer, self._native)


def _select_decode_pack(cache, query, metadata):
    turn = _decode_pack_turn.get()
    return None if turn is None else turn._select(cache, query, metadata)
