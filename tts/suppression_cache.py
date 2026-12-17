# Adapted from Transformers 4.57.3, generation/logits_process.py.
# Copyright 2024 The HuggingFace Inc. team and Google DeepMind.
# SPDX-License-Identifier: Apache-2.0
# Modified to cache the suppression mask during generation.

"""Cache the stock main-talker vocabulary suppression mask for one generation.

Only fresh internal processors from Python-integer defaults are wrapped. Their
private token tensor stays read-only during that generation; caller-owned
processors keep their original implementation. Every result still uses the
stock torch.where operation, including an empty suppression policy.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import wraps
from importlib.metadata import version
import inspect

import torch
from transformers.generation.logits_process import SuppressTokensLogitsProcessor
from transformers.generation.utils import GenerationMixin
from transformers.pytorch_utils import isin_mps_friendly

from fast_decode import SUPPORTED_VERSIONS

_ATTRIBUTE = "_local_tts_suppression_cache"
_MISSING = object()


@dataclass
class _State:
    talker: object
    previous: object
    enabled: bool = True
    factory_calls: int = 0
    calls: int = 0
    builds: int = 0
    hits: int = 0
    fallbacks: int = 0
    disabled_calls: int = 0


class _CachedSuppress:
    def __init__(self, original, state):
        self._original, self._state = original, state
        self._tokens = original.suppress_tokens
        self._cached = None

    def __call__(self, input_ids, scores):
        state = self._state
        if not state.enabled:
            state.disabled_calls += 1
            return self._original(input_ids, scores)
        state.calls += 1
        supported = (
            not state.talker.training and not torch.is_grad_enabled()
            and not torch.is_autocast_enabled("cuda") and not torch.is_autocast_enabled("cpu")
            and type(scores) is torch.Tensor and scores.ndim >= 1
            and scores.device.type in {"cpu", "cuda"} and scores.layout == torch.strided
            and scores.is_floating_point() and scores.device == self._tokens.device
        )
        if not supported:
            state.fallbacks += 1
            return self._original(input_ids, scores)
        key = (scores.shape[-1], scores.device)
        if self._cached is None or self._cached[0] != key:
            vocabulary = torch.arange(scores.shape[-1], device=scores.device)
            mask = isin_mps_friendly(vocabulary, self._tokens)
            self._cached = key, mask
            state.builds += 1
        else:
            state.hits += 1
        return torch.where(self._cached[1], -float("inf"), scores)


def _talker(wrapper):
    return getattr(getattr(wrapper, "model", wrapper), "talker", None)


def suppression_cache_status(wrapper):
    state = getattr(_talker(wrapper), _ATTRIBUTE, None)
    names = ("factory_calls", "calls", "builds", "hits", "fallbacks", "disabled_calls")
    if not isinstance(state, _State):
        return {"enabled": False, "reason": "not installed", **dict.fromkeys(names, 0)}
    return {"enabled": state.enabled, "reason": None, **{name: getattr(state, name) for name in names}}


def install_suppression_cache(wrapper):
    """Patch one main talker's processor factory; inference/toggling serialize."""
    from qwen_tts.core.models.modeling_qwen3_tts import Qwen3TTSTalkerForConditionalGeneration
    talker = _talker(wrapper)
    if type(talker) is not Qwen3TTSTalkerForConditionalGeneration:
        return {**suppression_cache_status(wrapper), "reason": "unsupported talker class"}
    if {name: version(name).split("+")[0] for name in SUPPORTED_VERSIONS} != SUPPORTED_VERSIONS:
        return {**suppression_cache_status(wrapper), "reason": "unsupported package versions"}
    if hasattr(talker, _ATTRIBUTE):
        return suppression_cache_status(wrapper)
    original = talker._get_logits_processor
    if getattr(original, "__func__", None) is not GenerationMixin._get_logits_processor:
        return {**suppression_cache_status(wrapper), "reason": "unsupported processor factory"}
    state = _State(talker, talker.__dict__.get("_get_logits_processor", _MISSING))
    signature = inspect.signature(original)

    @wraps(original)
    def factory(*args, **kwargs):
        processors = original(*args, **kwargs)
        state.factory_calls += 1
        if not state.enabled:
            state.disabled_calls += 1
            return processors
        arguments = signature.bind(*args, **kwargs).arguments
        policy = arguments["generation_config"].suppress_tokens
        if policy is None:
            return processors
        if (arguments.get("logits_processor") or type(policy) not in (list, tuple)
                or any(type(token) is not int for token in policy)):
            state.fallbacks += 1
            return processors
        for index, processor in enumerate(processors):
            if type(processor) is SuppressTokensLogitsProcessor:
                processors[index] = _CachedSuppress(processor, state)
        return processors

    talker._get_logits_processor = factory
    setattr(talker, _ATTRIBUTE, state)
    return suppression_cache_status(wrapper)


def set_suppression_cache_enabled(wrapper, enabled):
    if type(enabled) is not bool:
        raise ValueError("enabled must be a boolean")
    state = getattr(_talker(wrapper), _ATTRIBUTE, None)
    if not isinstance(state, _State):
        raise ValueError("suppression cache is not installed")
    state.enabled = enabled
    return suppression_cache_status(wrapper)


def uninstall_suppression_cache(wrapper):
    talker = _talker(wrapper)
    state = getattr(talker, _ATTRIBUTE, None)
    if isinstance(state, _State):
        if state.previous is _MISSING:
            del talker._get_logits_processor
        else:
            talker._get_logits_processor = state.previous
        delattr(talker, _ATTRIBUTE)
