# Adapted from Qwen3-TTS 0.1.1, modeling_qwen3_tts.py.
# Copyright 2026 The Qwen team, Alibaba Group and the HuggingFace Inc. team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified to reuse fixed-shape CUDA graphs for RMSNorm.

"""Instance-only exact-math CUDA graphs for fixed main-talker RMSNorm shapes.

The math below follows Qwen3-TTS's Apache-2.0 RMSNorm implementation. Each
shared graph copies both current input and current module weight, so no weight
snapshot can become stale. Sampling and the residual predictor are untouched.
Calls must serialize; input copies and replay use the caller's current stream.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import wraps
from importlib.metadata import version

import torch

from fast_decode import SUPPORTED_VERSIONS

_ATTRIBUTE = "_local_tts_norm_graph"
_MISSING = object()


def _exact_norm(hidden_states, weight, epsilon):
    input_dtype = hidden_states.dtype
    hidden_states = hidden_states.to(torch.float32)
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    hidden_states = hidden_states * torch.rsqrt(variance + epsilon)
    return weight * hidden_states.to(input_dtype)


@dataclass
class _Graph:
    graph: object = None
    hidden: object = None
    weight: object = None
    output: object = None
    error: str | None = None

    def run(self, hidden, weight, epsilon):
        if self.graph is None:
            self.hidden, self.weight = hidden.detach().clone(), weight.detach().clone()
            stream = torch.cuda.Stream(device=hidden.device)
            stream.wait_stream(torch.cuda.current_stream(hidden.device))
            with torch.cuda.stream(stream):
                for _ in range(2):
                    _exact_norm(self.hidden, self.weight, epsilon)
            torch.cuda.current_stream(hidden.device).wait_stream(stream)
            torch.cuda.synchronize(hidden.device)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.output = _exact_norm(self.hidden, self.weight, epsilon)
        self.hidden.copy_(hidden)
        self.weight.copy_(weight)
        self.graph.replay()
        return self.output.clone()


@dataclass
class _State:
    talker: object
    shapes: set
    epsilon: float
    originals: list = field(default_factory=list)
    graphs: dict = field(default_factory=dict)
    context: object = None
    enabled: bool = True
    captures: int = 0
    replays: int = 0
    fallbacks: int = 0
    disabled_calls: int = 0

    def call(self, module, original, args, kwargs):
        if not self.enabled:
            self.disabled_calls += 1
            return original(*args, **kwargs)
        hidden = args[0] if len(args) == 1 and not kwargs else kwargs.get("hidden_states") if not args and set(kwargs) == {"hidden_states"} else None
        weight = module.weight
        context = (str(weight.device), torch.is_inference_mode_enabled())
        supported = (
            type(hidden) is torch.Tensor and tuple(hidden.shape) in self.shapes
            and hidden.is_cuda and hidden.dtype == weight.dtype == torch.bfloat16
            and hidden.is_contiguous() and weight.is_contiguous()
            and hidden.device == weight.device and weight.shape == (hidden.shape[-1],)
            and not self.talker.training and not module.training and not torch.is_grad_enabled()
            and not torch.is_autocast_enabled("cuda") and module.variance_epsilon == self.epsilon
            and (self.context is None or context == self.context)
        )
        if supported:
            shape = tuple(hidden.shape)
            graph = self.graphs.setdefault(shape, _Graph())
            if graph.error is None:
                self.context = context
                try:
                    uncaptured = graph.graph is None
                    output = graph.run(hidden, weight, self.epsilon)
                    self.captures += int(uncaptured)
                    self.replays += 1
                    return output
                except Exception as exc:
                    graph.error = f"{type(exc).__name__}: {exc}"
                    graph.graph = None
        self.fallbacks += 1
        return original(*args, **kwargs)


def _talker(wrapper):
    return getattr(getattr(wrapper, "model", wrapper), "talker", None)


def _forward_wrapper(module, original, state):
    @wraps(original)
    def forward(*args, **kwargs):
        return state.call(module, original, args, kwargs)
    return forward


def norm_graph_status(wrapper):
    state = getattr(_talker(wrapper), _ATTRIBUTE, None)
    if not isinstance(state, _State):
        return {"enabled": False, "reason": "not installed", "captures": 0, "replays": 0,
                "fallbacks": 0, "disabled_calls": 0, "errors": 0, "error": None}
    errors = [graph.error for graph in state.graphs.values() if graph.error is not None]
    return {"enabled": state.enabled, "reason": None, "captures": state.captures,
            "replays": state.replays, "fallbacks": state.fallbacks, "disabled_calls": state.disabled_calls,
            "errors": len(errors), "error": errors[0] if errors else None,
            "graph_count": len(state.graphs), "expected_shapes": sorted(map(list, state.shapes))}


def install_norm_graph(wrapper):
    """Patch only main-talker norms. Inference and enable/disable must serialize."""
    from qwen_tts.core.models.modeling_qwen3_tts import Qwen3TTSTalkerForConditionalGeneration, Qwen3TTSRMSNorm
    talker = _talker(wrapper)
    if type(talker) is not Qwen3TTSTalkerForConditionalGeneration:
        return {**norm_graph_status(wrapper), "reason": "unsupported talker class"}
    if {name: version(name).split("+")[0] for name in SUPPORTED_VERSIONS} != SUPPORTED_VERSIONS:
        return {**norm_graph_status(wrapper), "reason": "unsupported package versions"}
    if hasattr(talker, _ATTRIBUTE):
        return norm_graph_status(wrapper)
    modules = [module for module in talker.model.modules() if isinstance(module, Qwen3TTSRMSNorm)]
    if not modules or any(type(module) is not Qwen3TTSRMSNorm for module in modules):
        return {**norm_graph_status(wrapper), "reason": "unsupported norm class"}
    if any(getattr(module.forward, "__func__", None) is not Qwen3TTSRMSNorm.forward for module in modules):
        return {**norm_graph_status(wrapper), "reason": "unsupported norm forward"}
    config = talker.config
    head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
    shapes = {(1, 1, config.hidden_size), (1, 1, config.num_attention_heads, head_dim),
              (1, 1, config.num_key_value_heads, head_dim)}
    state = _State(talker, shapes, config.rms_norm_eps)
    for module in modules:
        original, previous = module.forward, module.__dict__.get("forward", _MISSING)
        state.originals.append((module, previous))
        module.forward = _forward_wrapper(module, original, state)
    setattr(talker, _ATTRIBUTE, state)
    return norm_graph_status(wrapper)


def set_norm_graph_enabled(wrapper, enabled):
    if type(enabled) is not bool:
        raise ValueError("enabled must be a boolean")
    state = getattr(_talker(wrapper), _ATTRIBUTE, None)
    if not isinstance(state, _State):
        raise ValueError("norm graphs are not installed")
    state.enabled = enabled
    return norm_graph_status(wrapper)


def uninstall_norm_graph(wrapper):
    talker = _talker(wrapper)
    state = getattr(talker, _ATTRIBUTE, None)
    if isinstance(state, _State):
        for module, previous in state.originals:
            if previous is _MISSING:
                del module.forward
            else:
                module.forward = previous
        delattr(talker, _ATTRIBUTE)
