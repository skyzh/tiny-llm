from contextlib import nullcontext as _nullcontext
import mlx.core as mx
from mlx_lm.tokenizer_utils import BPEStreamingDetokenizer, TokenizerWrapper
from datetime import datetime

from ._decode_packs import _DecodePackTurn, _supports_decode_packs
from ._prefix_page import _FirstPageCopy
from .kv_cache import BatchingKvCache
from .paged_kv_cache import TinyKvPagedCache as _TinyKvPagedCache
from .qwen3_week3 import Qwen3ModelWeek3 as _Qwen3ModelWeek3


def _step(
    model,
    y,
    offsets,
    kv_cache,
    *,
    singleton_slot=None,
    leading_four=False,
    packed_four=False,
):
    if packed_four:
        logits = model._forward(
            y, offsets, kv_cache, logits_to_keep=1, packed_four=True
        )
    elif leading_four:
        logits = model._forward(
            y, offsets, kv_cache, logits_to_keep=1, leading_four=True
        )
    elif singleton_slot is None:
        logits = model(y, offsets, kv_cache, logits_to_keep=1)
    else:
        logits = model._forward(
            y, offsets, kv_cache, logits_to_keep=1, singleton_slot=singleton_slot
        )
    logits = logits[:, -1, :]
    logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    y = mx.argmax(logprobs, axis=-1)
    return y


def _pick_singleton_mlp_slot(model, offsets, caches):
    live = [slot for slot, offset in enumerate(offsets) if offset > 0]
    if len(live) != 1:
        return None
    slot = live[0]
    if any(offset != 0 for i, offset in enumerate(offsets) if i != slot):
        return None

    for cache, pool in zip(caches, model.page_pools, strict=True):
        if type(cache) is not BatchingKvCache or cache.max_active_requests != 5:
            return None
        entries = cache.kv_caches
        entry = entries[slot]
        if (
            type(entry) is not _TinyKvPagedCache
            or entry.pool is not pool
            or entry.offset != offsets[slot]
            or any(owner is not None for i, owner in enumerate(entries) if i != slot)
        ):
            return None
    return slot


def _pick_four_row_mlp_restore_slot(model, offsets, caches):
    if (
        len(offsets) != 5
        or any(type(offset) is not int for offset in offsets)
        or offsets[0] <= 0
        or offsets[2] <= 0
        or offsets[3] <= 0
        or len(caches) != 36
        or len(model.page_pools) != 36
    ):
        return None

    slot_one_idle = offsets[1] == 0
    if offsets[4] == 0 and offsets[1] >= 0:
        idle_slot = 4
        live_slots = (0, 2, 3) if slot_one_idle else (0, 1, 2, 3)
    elif slot_one_idle and offsets[4] > 0:
        idle_slot = 1
        live_slots = (0, 2, 3, 4)
    else:
        return None

    for cache, pool in zip(caches, model.page_pools, strict=True):
        if type(cache) is not BatchingKvCache or cache.max_active_requests != 5:
            return None
        entries = cache.kv_caches
        if (
            len(entries) != 5
            or entries[idle_slot] is not None
            or (slot_one_idle and entries[1] is not None)
        ):
            return None
        for index in live_slots:
            entry = entries[index]
            if (
                type(entry) is not _TinyKvPagedCache
                or entry.pool is not pool
                or entry.offset != offsets[index]
            ):
                return None
    return idle_slot


class Request:
    def __init__(
        self,
        model: any,
        tokenizer: TokenizerWrapper,
        prompt: str,
        prefill_max_step: int = 128,
        prompt_idx: int = 0,
        max_seq_len: int | None = None,
    ):
        self.prompt = prompt
        self.model = model
        self.detokenizer = self._make_detokenizer(tokenizer)
        self.prefill_tokens = mx.array(
            tokenizer.encode(prompt, add_special_tokens=False), dtype=mx.int32
        )
        if self.prefill_tokens.size == 0:
            raise ValueError("prompt must encode to at least one token")
        if max_seq_len is not None and self.prefill_tokens.size > max_seq_len:
            raise ValueError(
                f"Prompt has {self.prefill_tokens.size} tokens, which exceeds "
                f"max_seq_len={max_seq_len}"
            )
        self.kv_cache = model.create_kv_cache()
        self.prefill_max_step = prefill_max_step
        self.max_seq_len = max_seq_len
        self.is_done = False
        self.is_prefill_done = False
        self.finish_reason = None
        self.eos_token_id = tokenizer.eos_token_id
        self.next_token = None
        self.offset = 0
        self.prompt_idx = prompt_idx

    @staticmethod
    def _make_detokenizer(tokenizer):
        return tokenizer.detokenizer.__class__(tokenizer._tokenizer)

    def try_prefill(self):
        """
        Prefill this request up to max_step size, returns None if prefill is not done
        """
        if self.is_prefill_done:
            raise ValueError("prefill called after done")
        tokens_to_prefill = min(
            self.prefill_max_step, self.prefill_tokens.size - self.offset
        )
        token = _step(
            self.model,
            self.prefill_tokens[self.offset : self.offset + tokens_to_prefill][None],
            [self.offset],
            self.kv_cache,
        )
        self.offset += tokens_to_prefill

        # Materialize KV cache after each prefill chunk to truncate the lazy
        # computation graph and prevent memory from growing unboundedly.
        for layer_cache in self.kv_cache:
            layer_cache.materialize()
        if self.offset == self.prefill_tokens.size:
            self.is_prefill_done = True
            mx.eval(token)
            if self.max_seq_len is not None and self.offset >= self.max_seq_len:
                self.is_done = True
                self.finish_reason = "max seq len"
            else:
                self.decode_done(token.item(), False)

    def decode_done(self, token, update_offset=True):
        if self.is_done:
            raise ValueError("decode called after done")
        if token == self.eos_token_id:
            self.is_done = True
            self.finish_reason = "EOS"
            return
        self.detokenizer.add_token(token)
        self.next_token = token
        if update_offset:
            self.offset += 1

    def text(self):
        return self.detokenizer.text

    def reaches_max_seq_len(self, max_seq_len: int) -> bool:
        # next_token has been emitted to the detokenizer but is not in the KV
        # cache yet, so it occupies the position immediately after offset.
        return self.next_token is not None and self.offset + 1 >= max_seq_len


def _print_progress(
    requests: list[Request | None],
    pending_prefill_request: Request | None,
    queue_size: int,
    progress_cnt: int,
    start_time: datetime,
):
    print(f"  --- {datetime.now() - start_time}")
    animation_frames = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
    animation_frame = animation_frames[progress_cnt % len(animation_frames)]
    for i, request in enumerate(requests):
        if request is None:
            print(f"  Decode #{i}: idle", flush=True)
        else:
            text_preview = request.text()[-80:].replace("\n", " ")
            print(
                f"{animation_frame} Decode [req {request.prompt_idx}, {request.offset}]: {text_preview}",
                flush=True,
            )
    if pending_prefill_request is not None:
        if pending_prefill_request.is_prefill_done:
            print(
                f"  Prefill [req {pending_prefill_request.prompt_idx}]: done, waiting for slot, {queue_size} requests in queue",
                flush=True,
            )
            return
        percentage = (
            pending_prefill_request.offset / pending_prefill_request.prefill_tokens.size
        ) * 100
        print(
            f"{animation_frame} Prefill [req {pending_prefill_request.prompt_idx}]: {percentage:.2f}% ({pending_prefill_request.prefill_tokens.size - pending_prefill_request.offset} remaining tokens)",
            flush=True,
        )
    else:
        print(f"  Prefill: idle, {queue_size} requests in queue", flush=True)


def batch_generate(
    model: any,
    tokenizer: TokenizerWrapper,
    prompts: list[str],
    max_seq_len=512,
    batch_size=5,
    prefill_step=128,
):
    return _batch_generate(
        model, tokenizer, prompts, max_seq_len, batch_size, prefill_step, Request
    )


class _CliRequest(Request):
    @staticmethod
    def _make_detokenizer(tokenizer):
        instance = tokenizer.detokenizer
        if (
            type(tokenizer) is TokenizerWrapper
            and type(instance) is BPEStreamingDetokenizer
            and len(instance.tokenmap) == len(tokenizer._tokenizer)
        ):
            return instance
        return instance.__class__(tokenizer._tokenizer)


def _batch_generate_with_cli_tokenizer(
    model,
    tokenizer,
    prompts,
    *,
    max_seq_len,
    batch_size,
    prefill_step,
    _reuse_first_page=True,
    _release_snapshot_after_last_lookup=False,
    _use_singleton_mlp=False,
    _use_leading_four_mlp=False,
    _reuse_decode_packs=False,
):
    """Run the reference CLI queue with its freshly loaded tokenizer.

    The CLI owns the tokenizer for the queue and keeps its vocabulary stable.
    Each stock BPE detokenizer still has request-local mutable state.
    """
    prefix_copy = (
        _FirstPageCopy.for_queue(model, prefill_step) if _reuse_first_page else None
    )
    try:
        supports_narrow_mlp = (
            (_use_singleton_mlp or _use_leading_four_mlp)
            and batch_size == 5
            and type(model) is _Qwen3ModelWeek3
            and model._supports_singleton_mlp()
        )
        return _batch_generate(
            model,
            tokenizer,
            prompts,
            max_seq_len,
            batch_size,
            prefill_step,
            _CliRequest,
            prefix_copy=prefix_copy,
            release_snapshot_after_last_lookup=_release_snapshot_after_last_lookup,
            use_singleton_mlp=_use_singleton_mlp and supports_narrow_mlp,
            use_leading_four_mlp=_use_leading_four_mlp and supports_narrow_mlp,
            reuse_decode_packs=(
                _reuse_decode_packs
                and batch_size == 5
                and type(model) is _Qwen3ModelWeek3
                and model.precision == mx.bfloat16
                and model.page_size == 128
                and len(model.page_pools) == model.num_hidden_layers == 36
                and _supports_decode_packs()
            ),
        )
    finally:
        if prefix_copy is not None:
            prefix_copy.close()


def _batch_generate(
    model,
    tokenizer,
    prompts,
    max_seq_len,
    batch_size,
    prefill_step,
    request_type,
    *,
    prefix_copy=None,
    release_snapshot_after_last_lookup=False,
    use_singleton_mlp=False,
    use_leading_four_mlp=False,
    reuse_decode_packs=False,
):
    if max_seq_len <= 0:
        raise ValueError("max_seq_len must be positive")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if prefill_step <= 0:
        raise ValueError("prefill_step must be positive")

    prompts = list(prompts)
    decode_requests: list[Request | None] = [None] * batch_size
    kv_cache = [
        BatchingKvCache(max_active_requests=batch_size, max_seq_len=max_seq_len)
        for _ in range(model.num_hidden_layers)
    ]
    result = []
    pending_prefill_request = None
    next_request_idx = 0
    progress_cnt = 0
    start_time = datetime.now()

    try:
        while True:
            if (
                len(prompts) == 0
                and pending_prefill_request is None
                and all(req is None for req in decode_requests)
            ):
                break
            # prefill until no idle slots
            if len(prompts) > 0 and pending_prefill_request is None:
                prompt = prompts.pop(0)
                pending_prefill_request = request_type(
                    model,
                    tokenizer,
                    prompt,
                    prefill_step,
                    next_request_idx,
                    max_seq_len=max_seq_len,
                )
                next_request_idx += 1

            # In every iteration, we do a prefill first
            if pending_prefill_request is not None:
                made_progress = False
                if not pending_prefill_request.is_prefill_done:
                    if prefix_copy is not None and pending_prefill_request.offset == 0:
                        # A copied page consumes this round's prefill step.
                        prefix_copy.prefill(pending_prefill_request)
                        if (
                            release_snapshot_after_last_lookup
                            and not prompts
                            and type(prefix_copy) is _FirstPageCopy
                            and request_type is _CliRequest
                            and prefix_copy.snapshot is not None
                            and (
                                pending_prefill_request.offset > 0
                                or pending_prefill_request.is_prefill_done
                            )
                        ):
                            # The final request has completed its lookup and any copy.
                            prefix_copy.snapshot = None
                    else:
                        pending_prefill_request.try_prefill()
                    made_progress = True
                if pending_prefill_request.is_prefill_done:
                    request_finished = (
                        pending_prefill_request.is_done
                        or pending_prefill_request.reaches_max_seq_len(max_seq_len)
                    )
                    if request_finished:
                        finalize = getattr(
                            pending_prefill_request.detokenizer, "finalize", None
                        )
                        if callable(finalize):
                            finalize()
                        text = pending_prefill_request.text()
                        for request_cache in pending_prefill_request.kv_cache:
                            request_cache.release()
                        result.append((pending_prefill_request.prompt_idx, text))
                        pending_prefill_request = None
                        made_progress = True
                    else:
                        prefill_kv_cache = pending_prefill_request.kv_cache
                        found_slot = False
                        for i in range(batch_size):
                            if decode_requests[i] is None:
                                # Add this request to the decode requests
                                for prefill_cache, batch_cache in zip(
                                    prefill_kv_cache, kv_cache
                                ):
                                    batch_cache.add_request(prefill_cache, i)
                                decode_requests[i] = pending_prefill_request
                                found_slot = True
                                made_progress = True
                                break
                        if found_slot:
                            pending_prefill_request = None
                if made_progress:
                    _print_progress(
                        decode_requests,
                        pending_prefill_request,
                        len(prompts),
                        progress_cnt,
                        start_time,
                    )
                    progress_cnt += 1

            # After the prefill request moves forward one step, we do the decode
            if any(req is not None for req in decode_requests):
                turn = (
                    _DecodePackTurn(kv_cache, model.page_pools)
                    if reuse_decode_packs
                    else _nullcontext()
                )
                with turn:
                    next_tokens = []
                    offsets = []
                    for req in decode_requests:
                        if req is not None:
                            next_tokens.append(req.next_token)
                            offsets.append(req.offset)
                        else:
                            next_tokens.append(0)
                            offsets.append(0)
                    next_tokens = mx.array(next_tokens)
                    # decode
                    inputs = next_tokens.reshape(-1, 1)
                    singleton_slot = (
                        _pick_singleton_mlp_slot(model, offsets, kv_cache)
                        if use_singleton_mlp
                        else None
                    )
                    four_row_restore_slot = (
                        _pick_four_row_mlp_restore_slot(model, offsets, kv_cache)
                        if use_leading_four_mlp and singleton_slot is None
                        else None
                    )
                    if singleton_slot is not None:
                        next_tokens = _step(
                            model,
                            inputs,
                            offsets,
                            kv_cache,
                            singleton_slot=singleton_slot,
                        )
                    elif four_row_restore_slot == 1:
                        next_tokens = _step(
                            model, inputs, offsets, kv_cache, packed_four=True
                        )
                    elif four_row_restore_slot == 4:
                        next_tokens = _step(
                            model, inputs, offsets, kv_cache, leading_four=True
                        )
                    else:
                        next_tokens = _step(model, inputs, offsets, kv_cache)
                    for i in range(batch_size):
                        req = decode_requests[i]
                        if req is not None:
                            req.decode_done(next_tokens[i].item())
                            remove_reason = None
                            if req.is_done:
                                remove_reason = req.finish_reason
                            elif req.reaches_max_seq_len(max_seq_len):
                                remove_reason = "max seq len"
                            if remove_reason is not None:
                                print(
                                    f"Removing request {i} due to {remove_reason}",
                                    flush=True,
                                )
                                finalize = getattr(req.detokenizer, "finalize", None)
                                if callable(finalize):
                                    finalize()
                                text = req.text()
                                for layer_cache in kv_cache:
                                    layer_cache.remove_request(i)
                                result.append((req.prompt_idx, text))
                                decode_requests[i] = None
                _print_progress(
                    decode_requests,
                    pending_prefill_request,
                    len(prompts),
                    progress_cnt,
                    start_time,
                )
                progress_cnt += 1
    finally:
        # A request cache may be present both in pending_prefill_request and in
        # a partially populated batch slot. Release each live cache object once.
        live_caches = {}
        if pending_prefill_request is not None:
            for request_cache in pending_prefill_request.kv_cache:
                live_caches[id(request_cache)] = request_cache
        for batch_cache in kv_cache:
            for request_cache in batch_cache.kv_caches:
                if request_cache is not None:
                    live_caches[id(request_cache)] = request_cache
            batch_cache.kv_caches = [None] * batch_cache.max_active_requests
        for request_cache in live_caches.values():
            request_cache.release()
    return result
