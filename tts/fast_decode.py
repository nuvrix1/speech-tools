# Copyright 2020 The Google AI Language Team Authors, Facebook AI Research authors and The HuggingFace Inc. team.
# Copyright (c) 2020, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Modified for this local backend: fixed-count, version-guarded residual decoding.
"""Avoid GPU stopping synchronizations in Qwen's fixed 15-code residual decoder.

This is deliberately an instance-only, version-guarded adapter. Transformers still
prepares the attention mask, cache, generation config and logits processors. Only
its generic token loop is replaced, for the one residual-predictor call shape used
by Qwen3-TTS 0.1.1. The model forwards, processors, softmax and multinomial calls
are unchanged. Unsupported calls use the original implementation.

The token loop below adapts Transformers 4.57.3 ``GenerationMixin._sample``
(Hugging Face, Apache-2.0). It removes the per-step stopping-criteria tensors and
their GPU-to-Python boolean conversion because all 15 steps are always required.
It does not modify the variable-length main talker decoder.
"""
from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import version
from types import MethodType
from typing import Any

import torch
from transformers.generation.stopping_criteria import MaxLengthCriteria
from transformers.generation.utils import GenerateDecoderOnlyOutput

SUPPORTED_VERSIONS = {"qwen-tts": "0.1.1", "transformers": "4.57.3", "torch": "2.10.0"}
_ATTRIBUTE = "_local_tts_fast_decode"
_MISSING = object()
_ALLOWED_KWARGS = {
    "inputs_embeds", "max_new_tokens", "do_sample", "top_p", "top_k", "temperature",
    "output_hidden_states", "return_dict_in_generate",
}


@dataclass
class _State:
    original_generate: Any
    original_sample: Any
    original_instance_generate: Any
    omit_padding_mask: bool = True
    graph_runner: Any = None
    fast_calls: int = 0
    fallback_calls: int = 0


def _predictor(wrapper):
    model = getattr(wrapper, "model", wrapper)
    return model.talker.code_predictor


def _fixed_sample(self, input_ids, logits_processor, stopping_criteria, generation_config,
                  synced_gpus=False, streamer=None, **model_kwargs):
    """HF custom_generate callback; inputs/processors/cache are already prepared."""
    state = getattr(self, _ATTRIBUTE)
    embeds = model_kwargs.get("inputs_embeds")
    supported = (
        not synced_gpus and streamer is None and not self.training
        and input_ids.shape == (1, 0)
        and embeds is not None and embeds.ndim == 3 and embeds.shape[:2] == (1, 2)
        and not self.config.is_encoder_decoder
        and generation_config.num_beams == 1
        and generation_config.num_return_sequences == 1
        and generation_config._eos_token_tensor is None
        and generation_config.prefill_chunk_size is None
        and generation_config.compile_config is None
        and not generation_config.output_attentions
        and not generation_config.output_scores
        and not generation_config.output_logits
        and generation_config.use_cache
        and len(stopping_criteria) == 1
        and type(stopping_criteria[0]) is MaxLengthCriteria
        and stopping_criteria[0].max_length == 15
        and not self._valid_auto_compile_criteria(model_kwargs, generation_config)
    )
    if not supported:
        state.fallback_calls += 1
        return state.original_sample(
            input_ids, logits_processor, stopping_criteria, generation_config,
            synced_gpus=synced_gpus, streamer=streamer, **model_kwargs,
        )

    state.fast_calls += 1
    if state.graph_runner is not None:
        return state.graph_runner.run(self, input_ids, logits_processor, generation_config, model_kwargs)
    return _run_fixed_sample(self, input_ids, logits_processor, generation_config, model_kwargs)


def _run_fixed_sample(self, input_ids, logits_processor, generation_config, model_kwargs):
    state = getattr(self, _ATTRIBUTE)
    return_dict = generation_config.return_dict_in_generate
    collect_hidden = return_dict and generation_config.output_hidden_states
    decoder_hidden_states = () if collect_hidden else None
    model_kwargs = self._get_initial_cache_position(0, input_ids.device, model_kwargs)

    for _ in range(15):
        model_inputs = self.prepare_inputs_for_generation(input_ids, **model_kwargs)
        if state.omit_padding_mask:
            # The intercepted caller supplies only 3D inputs_embeds, so HF creates
            # an all-ones padding mask. Keep HF's derived position_ids unchanged,
            # then express the same unpadded SDPA operation without that mask.
            # This avoids masking_utils' per-forward padding_mask.all() sync.
            model_inputs["attention_mask"] = None
        outputs = self(**model_inputs, return_dict=True)
        model_kwargs = self._update_model_kwargs_for_generation(
            outputs, model_kwargs, is_encoder_decoder=False,
        )
        # Keep the same float conversion, processor order, and RNG operation as HF.
        next_token_logits = outputs.logits[:, -1, :].to(
            copy=True, dtype=torch.float32, device=input_ids.device,
        )
        next_token_scores = logits_processor(input_ids, next_token_logits)
        if collect_hidden:
            decoder_hidden_states += (outputs.hidden_states,)
        if generation_config.do_sample:
            probs = torch.nn.functional.softmax(next_token_scores, dim=-1)
            next_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)
        else:
            next_tokens = torch.argmax(next_token_scores, dim=-1)
        input_ids = torch.cat([input_ids, next_tokens[:, None]], dim=-1)
        del outputs

    if return_dict:
        return GenerateDecoderOnlyOutput(
            sequences=input_ids, hidden_states=decoder_hidden_states,
            past_key_values=model_kwargs.get("past_key_values"),
        )
    return input_ids


def _generate(self, *args, **kwargs):
    state = getattr(self, _ATTRIBUTE)
    embeds = kwargs.get("inputs_embeds")
    config = self.generation_config
    # In particular, do not intercept beam search, custom stopping, streaming,
    # external caches, caller generation configs, or another custom decoder.
    supported = (
        not args and set(kwargs).issubset(_ALLOWED_KWARGS)
        and kwargs.get("max_new_tokens") == 15
        and embeds is not None and embeds.ndim == 3 and embeds.shape[:2] == (1, 2)
        and not self.training
        and config.num_beams == 1 and config.num_beam_groups == 1
        and config.num_return_sequences == 1
        and config.eos_token_id is None
        and config.constraints is None and config.force_words_ids is None
        and config.penalty_alpha is None
        and config.prompt_lookup_num_tokens is None
        and config.assistant_early_exit is None
        and getattr(config, "dola_layers", None) is None
    )
    if not supported:
        state.fallback_calls += 1
        return state.original_generate(*args, **kwargs)
    return state.original_generate(*args, custom_generate=_fixed_sample, **kwargs)


def install_fast_decode(wrapper, *, omit_padding_mask: bool = True) -> dict:
    """Enable the guarded fixed-step decoder on this model instance only."""
    observed = {name: version(name).split("+")[0] for name in SUPPORTED_VERSIONS}
    if observed != SUPPORTED_VERSIONS:
        return {"enabled": False, "reason": "unsupported package versions", "versions": observed}
    from qwen_tts.core.models.modeling_qwen3_tts import Qwen3TTSTalkerCodePredictorModelForConditionalGeneration

    predictor = _predictor(wrapper)
    if type(predictor) is not Qwen3TTSTalkerCodePredictorModelForConditionalGeneration:
        return {"enabled": False, "reason": "unsupported predictor class"}
    if predictor.config.num_code_groups != 16 or predictor.config.is_encoder_decoder:
        return {"enabled": False, "reason": "unsupported residual codebook configuration"}
    if not hasattr(predictor, _ATTRIBUTE):
        setattr(predictor, _ATTRIBUTE, _State(
            original_generate=predictor.generate,
            original_sample=predictor._sample,
            original_instance_generate=predictor.__dict__.get("generate", _MISSING),
            omit_padding_mask=omit_padding_mask,
        ))
        predictor.generate = MethodType(_generate, predictor)
    return fast_decode_status(wrapper)


def fast_decode_status(wrapper) -> dict:
    state = getattr(_predictor(wrapper), _ATTRIBUTE, None)
    return {"enabled": state is not None, "strategy": "fixed-15-residual-steps",
            "omit_padding_mask": state.omit_padding_mask if state else False,
            "fast_calls": state.fast_calls if state else 0,
            "fallback_calls": state.fallback_calls if state else 0,
            "cuda_graph": state.graph_runner.status() if state and state.graph_runner else {"enabled": False}}


def uninstall_fast_decode(wrapper) -> None:
    """Restore this instance's original generate attribute exactly."""
    predictor = _predictor(wrapper)
    state = getattr(predictor, _ATTRIBUTE, None)
    if state is not None:
        if state.original_instance_generate is _MISSING:
            del predictor.generate
        else:
            predictor.generate = state.original_instance_generate
        delattr(predictor, _ATTRIBUTE)
