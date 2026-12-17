# Copyright 2026 The Qwen team, Alibaba Group and the HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.
# Modified to share rotary embeddings across attention layers.
"""Reuse exact multimodal RoPE preparation across the main talker's layers.

The attention math below follows the pinned Qwen3-TTS implementation. Only the
identical cos/sin preprocessing is shared, including for unequal modality planes.
The cache holds one pair and exists only during a serialized inner-model forward.
As in that SDK forward, its rotary tensors must remain read-only across layers;
arbitrary hooks that mutate them in place are outside this adapter's interface.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import wraps
from importlib.metadata import version

import torch
from transformers.cache_utils import DynamicCache

from fast_decode import SUPPORTED_VERSIONS

_ATTRIBUTE = "_local_tts_rope_cache"
_MISSING = object()


def _prepare(cos, sin, section, interleaved, unsqueeze_dim=1):
    """Exactly Qwen's preparation, before its unchanged q/k rotation arithmetic."""
    if interleaved:
        def one(x):
            x = x[..., :x.shape[-1] // 2]
            result = x[0].clone()
            for i, n in enumerate(section[1:], 1):
                result[..., i:n * len(section):len(section)] = x[i, ..., i:n * len(section):len(section)]
            return torch.cat([result] * 2, dim=-1).unsqueeze(unsqueeze_dim)
        return one(cos), one(sin)
    section = list(section) * 2
    return tuple(torch.cat([part[i % 3] for i, part in enumerate(x.split(section, dim=-1))],
                           dim=-1).unsqueeze(unsqueeze_dim) for x in (cos, sin))


@dataclass
class _State:
    model: object
    originals: list = field(default_factory=list)
    enabled: bool = True
    active: bool = False
    cached: object = None
    prepares: int = 0
    hits: int = 0
    fallbacks: int = 0
    disabled_calls: int = 0

    def prepare(self, cos, sin, section, interleaved):
        signature = (tuple(section), interleaved, 1)
        if (self.cached is not None and self.cached[0] is cos and self.cached[1] is sin
                and self.cached[2] == signature):
            self.hits += 1
            return self.cached[3]
        prepared = _prepare(cos, sin, section, interleaved)
        self.cached = (cos, sin, signature, prepared)
        self.prepares += 1
        return prepared


def _execution_supported(module):
    return (not module.training and not torch.is_grad_enabled()
            and not torch.is_autocast_enabled("cuda") and not torch.is_autocast_enabled("cpu")
            and module.config._attn_implementation == "sdpa")


def _model_forward(original, state):
    @wraps(original)
    def forward(*args, **kwargs):
        active, cached = state.active, state.cached
        state.active = state.enabled and not active and _execution_supported(state.model)
        state.cached = None
        try:
            return original(*args, **kwargs)
        finally:
            state.active, state.cached = active, cached
    return forward


def _attention_forward(module, original, state):
    from qwen_tts.core.models.modeling_qwen3_tts import ALL_ATTENTION_FUNCTIONS, rotate_half

    @wraps(original)
    def forward(hidden_states, position_embeddings, attention_mask,
                past_key_values=None, cache_position=None, **kwargs):
        if not state.enabled:
            state.disabled_calls += 1
            return original(hidden_states, position_embeddings, attention_mask,
                            past_key_values=past_key_values, cache_position=cache_position, **kwargs)
        section = module.rope_scaling.get("mrope_section")
        interleaved = module.rope_scaling.get("interleaved")
        supported = (
            state.active and _execution_supported(module)
            and type(hidden_states) is torch.Tensor and hidden_states.ndim == 3
            and type(position_embeddings) is tuple and len(position_embeddings) == 2
            and all(type(x) is torch.Tensor and x.ndim == 4 and x.shape[0] == 3 for x in position_embeddings)
            and isinstance(section, (list, tuple)) and len(section) == 3
            and all(type(n) is int and n > 0 for n in section) and type(interleaved) is bool
            and all(x.shape[-1] == 2 * sum(section) == module.head_dim for x in position_embeddings)
            and (past_key_values is None or (type(past_key_values) is DynamicCache and not past_key_values.offloading))
        )
        if not supported:
            state.fallbacks += 1
            return original(hidden_states, position_embeddings, attention_mask,
                            past_key_values=past_key_values, cache_position=cache_position, **kwargs)

        # Qwen3TTSTalkerAttention.forward, with only RoPE preparation shared.
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, module.head_dim)
        query_states = module.q_norm(module.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        key_states = module.k_norm(module.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = module.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        cos, sin = position_embeddings
        prepared_cos, prepared_sin = state.prepare(cos, sin, section, interleaved)
        query_states = (query_states * prepared_cos) + (rotate_half(query_states) * prepared_sin)
        key_states = (key_states * prepared_cos) + (rotate_half(key_states) * prepared_sin)
        if past_key_values is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_values.update(key_states, value_states, module.layer_idx, cache_kwargs)
        attention_interface = ALL_ATTENTION_FUNCTIONS[module.config._attn_implementation]
        attn_output, attn_weights = attention_interface(
            module, query_states, key_states, value_states, attention_mask,
            dropout=0.0 if not module.training else module.attention_dropout,
            scaling=module.scaling, sliding_window=module.sliding_window, **kwargs,
        )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        return module.o_proj(attn_output), attn_weights
    return forward


def _model(wrapper):
    talker = getattr(getattr(wrapper, "model", wrapper), "talker", None)
    return getattr(talker, "model", None)


def rope_cache_status(wrapper):
    state = getattr(_model(wrapper), _ATTRIBUTE, None)
    if not isinstance(state, _State):
        return {"enabled": False, "reason": "not installed", "prepares": 0, "hits": 0,
                "fallbacks": 0, "disabled_calls": 0}
    return {"enabled": state.enabled, "reason": None, "prepares": state.prepares, "hits": state.hits,
            "fallbacks": state.fallbacks, "disabled_calls": state.disabled_calls}


def install_rope_cache(wrapper):
    """Install on one pinned main model; inference and toggling must serialize."""
    from qwen_tts.core.models.modeling_qwen3_tts import (
        Qwen3TTSTalkerModel, Qwen3TTSTalkerAttention, Qwen3TTSTalkerDecoderLayer,
    )
    model = _model(wrapper)
    if type(model) is not Qwen3TTSTalkerModel:
        return {**rope_cache_status(wrapper), "reason": "unsupported main model class"}
    if {name: version(name).split("+")[0] for name in SUPPORTED_VERSIONS} != SUPPORTED_VERSIONS:
        return {**rope_cache_status(wrapper), "reason": "unsupported package versions"}
    if hasattr(model, _ATTRIBUTE):
        return rope_cache_status(wrapper)
    layers = list(model.layers)
    if not layers or any(type(layer) is not Qwen3TTSTalkerDecoderLayer
                         or type(layer.self_attn) is not Qwen3TTSTalkerAttention for layer in layers):
        return {**rope_cache_status(wrapper), "reason": "unsupported attention class"}
    modules = [(model, Qwen3TTSTalkerModel.forward)] + [(layer.self_attn, Qwen3TTSTalkerAttention.forward) for layer in layers]
    if any(getattr(module.forward, "__func__", None) is not expected for module, expected in modules):
        return {**rope_cache_status(wrapper), "reason": "unsupported forward override"}
    state = _State(model)
    for module, _ in modules:
        original, previous = module.forward, module.__dict__.get("forward", _MISSING)
        state.originals.append((module, previous))
        module.forward = (_model_forward(original, state) if module is model
                          else _attention_forward(module, original, state))
    setattr(model, _ATTRIBUTE, state)
    return rope_cache_status(wrapper)


def set_rope_cache_enabled(wrapper, enabled):
    if type(enabled) is not bool:
        raise ValueError("enabled must be a boolean")
    state = getattr(_model(wrapper), _ATTRIBUTE, None)
    if not isinstance(state, _State):
        raise ValueError("RoPE cache is not installed")
    state.enabled = enabled
    return rope_cache_status(wrapper)


def uninstall_rope_cache(wrapper):
    model = _model(wrapper)
    state = getattr(model, _ATTRIBUTE, None)
    if isinstance(state, _State):
        for module, previous in state.originals:
            if previous is _MISSING:
                del module.forward
            else:
                module.forward = previous
        delattr(model, _ATTRIBUTE)
