# Adapted from Qwen3-TTS 0.1.1, modeling_qwen3_tts.py.
# Copyright 2026 The Qwen team, Alibaba Group and the HuggingFace Inc. team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified to skip redundant mask synchronization in unpadded decoding.

"""Scoped removal of redundant synchronization in the local Qwen talker.

Use around one serialized SDK ``generate_voice_clone`` call. The pinned SDK
grows a batch-one attention mask only by appending ones. Verify its initial
mask/cache once, retain Qwen's exact RoPE arithmetic, then omit the known
unpadded mask without reading a CUDA scalar at every audio frame.
"""
from __future__ import annotations

from contextlib import contextmanager
from functools import wraps
from importlib.metadata import version

import torch
from transformers.cache_utils import DynamicCache

from fast_decode import SUPPORTED_VERSIONS

_ATTRIBUTE = "_local_tts_unpadded_talker"
_MISSING = object()
_FORWARD_KWARGS = {
    "input_ids", "attention_mask", "position_ids", "past_key_values", "inputs_embeds",
    "labels", "use_cache", "output_attentions", "output_hidden_states", "cache_position",
    "past_hidden", "trailing_text_hidden", "tts_pad_embed", "generation_step",
    "subtalker_dosample", "subtalker_top_p", "subtalker_top_k", "subtalker_temperature",
    "return_dict",
}


@contextmanager
def unpadded_talker_forward(wrapper):
    """Yield usage counters and restore the exact instance forward on every exit.

    Unsupported models, execution modes or inputs retain their original forward.
    This is an application-scoped SDK adapter, not a general padded/cache API.
    """
    stats = {"enabled": False, "reason": None, "prefill_calls": 0,
             "decode_calls": 0, "fallback_calls": 0}
    from qwen_tts.core.models.modeling_qwen3_tts import Qwen3TTSTalkerForConditionalGeneration

    model = getattr(wrapper, "model", wrapper)
    talker = getattr(model, "talker", None)
    if type(talker) is not Qwen3TTSTalkerForConditionalGeneration:
        stats["reason"] = "unsupported talker class"
    elif {name: version(name).split("+")[0] for name in SUPPORTED_VERSIONS} != SUPPORTED_VERSIONS:
        stats["reason"] = "unsupported package versions"
    elif talker.training or torch.is_grad_enabled():
        stats["reason"] = "requires evaluation without gradients"
    elif talker.config._attn_implementation != "sdpa" or talker.config.sliding_window is not None:
        stats["reason"] = "requires SDPA without sliding attention"
    elif hasattr(talker, _ATTRIBUTE):
        stats["reason"] = "talker adapter already active"
    if stats["reason"] is not None:
        yield stats
        return

    stats["enabled"] = True
    original = talker.forward
    previous = talker.__dict__.get("forward", _MISSING)
    cache = None
    next_length = None
    mask_dtype = None
    rope_deltas = None
    active = True

    @wraps(original)
    def forward(*args, **kwargs):
        nonlocal cache, next_length, mask_dtype, rope_deltas, active
        embeds = kwargs.get("inputs_embeds")
        ids = kwargs.get("input_ids")
        mask = kwargs.get("attention_mask")
        current_cache = kwargs.get("past_key_values")
        positions = kwargs.get("cache_position")
        prefill = type(embeds) is torch.Tensor and embeds.ndim == 3 and embeds.shape[1] > 1
        supported = (
            active and not args and set(kwargs).issubset(_FORWARD_KWARGS)
            and not talker.training and not torch.is_grad_enabled()
            and talker.config._attn_implementation == "sdpa" and talker.config.sliding_window is None
            and kwargs.get("use_cache") is True and kwargs.get("labels") is None
            and not kwargs.get("output_attentions", talker.config.output_attentions)
            and type(current_cache) is DynamicCache and not current_cache.offloading
            and type(mask) is torch.Tensor and mask.ndim == 2 and mask.shape[0] == 1
            and type(positions) is torch.Tensor and positions.ndim == 1
            and positions.dtype == torch.long and positions.device == mask.device
        )
        if supported and prefill:
            supported = (
                cache is None and embeds.shape[0] == 1 and embeds.device == mask.device
                and mask.shape[1] == embeds.shape[1] and positions.shape[0] == embeds.shape[1]
                and current_cache.get_seq_length() == 0
                and torch.equal(positions, torch.arange(embeds.shape[1], device=positions.device))
                and bool((mask == 1).all())
            )
        elif supported:
            supported = (
                cache is not None and current_cache is cache
                and current_cache.get_seq_length() == next_length
                and type(ids) is torch.Tensor and ids.shape == (1, 1) and ids.device == mask.device
                and embeds is None and positions.shape == (1,)
                and mask.shape[1] == next_length + 1 and mask.dtype == mask_dtype
                and type(kwargs.get("generation_step")) is int
                and kwargs["generation_step"] == stats["decode_calls"]
                and talker.rope_deltas is rope_deltas
            )
        if not supported:
            # Once the SDK invariant breaks, keep the original path for this call.
            active = False
            stats["fallback_calls"] += 1
            stats["reason"] = "unsupported forward inputs or execution mode"
            return original(*args, **kwargs)

        if prefill:
            # Exactly the original prefill operations, including float32 positions.
            delta0 = (1 - mask).sum(dim=-1).unsqueeze(1)
            position_ids, deltas = talker.get_rope_index(mask)
            talker.rope_deltas = rope_deltas = deltas - delta0
            cache, mask_dtype = current_cache, mask.dtype
        else:
            # The empty-cache prefill was checked once; the SDK now advances both
            # cache positions and its all-ones mask one token at a time.
            batch_size, seq_length = ids.shape
            delta = positions[0] + talker.rope_deltas
            position_ids = torch.arange(seq_length, device=ids.device)
            position_ids = position_ids.view(1, -1).expand(batch_size, -1)
            position_ids = position_ids.add(delta)
            position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)
        kwargs["position_ids"] = position_ids
        kwargs["attention_mask"] = None
        result = original(**kwargs)
        next_length = current_cache.get_seq_length()
        stats["prefill_calls" if prefill else "decode_calls"] += 1
        return result

    setattr(talker, _ATTRIBUTE, True)
    talker.forward = forward
    try:
        yield stats
    finally:
        if previous is _MISSING:
            del talker.forward
        else:
            talker.forward = previous
        delattr(talker, _ATTRIBUTE)
