# Sampling loop adapted from Transformers 4.57.3, generation/utils.py.
# Copyright 2020 The Google AI Language Team Authors, Facebook AI Research authors and The HuggingFace Inc. team.
# Copyright (c) 2020, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified for fixed-length decoding with CUDA graph replay.

"""CUDA graph adapter for the local Qwen talker's batch-one residual predictor.

Only use through Qwen's talker, which reads predictor_result.sequences and ignores
its diagnostic hidden states/cache. This adapter intentionally returns sequences
only. It activates after install_residual_graph(); uninstall_residual_graph()
restores the eager fixed-step path. Inference calls must be serialized.

Direct forward inputs reproduce HF's unpadded 2-token prefill and positions2..15.
This removes HF's GPU-dependent input-slicing branches during capture. Sampling
uses the exact prepared HF logits processors and torch.multinomial. PyTorch owns
the default CUDA generator's graph replay offsets. Warmup/capture RNG is restored.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from transformers.cache_utils import DynamicCache
from transformers.generation.logits_process import (
    TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper,
)
from transformers.generation.utils import GenerateDecoderOnlyOutput

from fast_decode import (
    _ATTRIBUTE, _predictor, _run_fixed_sample, install_fast_decode,
)


def _direct_tokens(predictor, embeds, processors, do_sample):
    cache = DynamicCache(config=predictor.config)
    ids = torch.empty((1, 0), device=embeds.device, dtype=torch.long)
    positions = torch.arange(16, device=embeds.device)
    next_ids = None
    for step in range(15):
        pos = positions[:2] if step == 0 else positions[step + 1:step + 2]
        outputs = predictor(
            input_ids=next_ids, inputs_embeds=embeds if step == 0 else None,
            attention_mask=None, position_ids=pos.unsqueeze(0), cache_position=pos,
            past_key_values=cache, generation_steps=step, use_cache=True,
            output_attentions=False, output_hidden_states=False, return_dict=True,
        )
        logits = outputs.logits[:, -1, :].to(copy=True, dtype=torch.float32, device=embeds.device)
        scores = processors(ids, logits)
        if do_sample:
            token = torch.multinomial(torch.nn.functional.softmax(scores, dim=-1), num_samples=1).squeeze(1)
        else:
            token = torch.argmax(scores, dim=-1)
        next_ids = token[:, None]
        ids = torch.cat([ids, next_ids], dim=-1)
    return ids


@dataclass
class _Runner:
    graph: Any = None
    static_embeds: Any = None
    static_tokens: Any = None
    signature: Any = None
    captures: int = 0
    replays: int = 0
    fallbacks: int = 0
    error: str | None = None

    def status(self):
        return {"enabled": True, "scope": "local-Qwen-talker-sequences-only", "captured": self.graph is not None,
                "captures": self.captures, "replays": self.replays,
                "fallbacks": self.fallbacks, "error": self.error}

    def run(self, predictor, input_ids, processors, config, model_kwargs):
        embeds = model_kwargs["inputs_embeds"]
        allowed_processors = (TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper)
        cache = model_kwargs.get("past_key_values")
        supported = (
            embeds.is_cuda and embeds.shape[:2] == (1, 2)
            and all(type(p) in allowed_processors for p in processors)
            and config.return_dict_in_generate
            and config.cache_implementation is None and config.cache_config is None
            and type(cache) is DynamicCache and cache.get_seq_length() == 0
            and not cache.offloading
        )
        signature = (tuple(embeds.shape), str(embeds.dtype), str(embeds.device),
                     config.do_sample, tuple((type(p).__name__, tuple(sorted(vars(p).items()))) for p in processors))
        if not supported or self.error is not None or (self.signature is not None and signature != self.signature):
            self.fallbacks += 1
            return _run_fixed_sample(predictor, input_ids, processors, config, model_kwargs)
        if self.graph is None:
            # No RNG draws from warmup/capture are allowed to leak into the call.
            rng = torch.cuda.get_rng_state(embeds.device)
            self.static_embeds = embeds.detach().clone()
            try:
                stream = torch.cuda.Stream(device=embeds.device)
                stream.wait_stream(torch.cuda.current_stream(embeds.device))
                with torch.cuda.stream(stream):
                    for _ in range(2):
                        _direct_tokens(predictor, self.static_embeds, processors, config.do_sample)
                torch.cuda.current_stream(embeds.device).wait_stream(stream)
                torch.cuda.synchronize(embeds.device)
                torch.cuda.set_rng_state(rng, embeds.device)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    self.static_tokens = _direct_tokens(predictor, self.static_embeds, processors, config.do_sample)
                self.graph, self.signature = graph, signature
                self.captures += 1
            except Exception as exc:
                self.error = f"{type(exc).__name__}: {exc}"
                self.graph = None
            finally:
                torch.cuda.set_rng_state(rng, embeds.device)
            if self.graph is None:
                self.fallbacks += 1
                return _run_fixed_sample(predictor, input_ids, processors, config, model_kwargs)
        self.static_embeds.copy_(embeds)
        self.graph.replay()
        self.replays += 1
        # A new tensor prevents the next replay from mutating a retained result.
        return GenerateDecoderOnlyOutput(sequences=self.static_tokens.clone())


def install_residual_graph(wrapper) -> dict:
    """Opt into sequence-only residual graphs. Caller must serialize inference."""
    status = install_fast_decode(wrapper)
    if not status["enabled"]:
        return status
    predictor = _predictor(wrapper)
    state = getattr(predictor, _ATTRIBUTE)
    if state.graph_runner is None:
        state.graph_runner = _Runner()
    return residual_graph_status(wrapper)


def residual_graph_status(wrapper) -> dict:
    state = getattr(_predictor(wrapper), _ATTRIBUTE, None)
    if state is None or state.graph_runner is None:
        return {"enabled": False}
    return state.graph_runner.status()


def uninstall_residual_graph(wrapper) -> None:
    state = getattr(_predictor(wrapper), _ATTRIBUTE, None)
    if state is not None:
        state.graph_runner = None
