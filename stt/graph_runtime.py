# Portions adapted from faster-qwen-asr, faster_qwen_asr/torch_backend.py.
# Copyright (c) 2026 Andres Marafioti
# SPDX-License-Identifier: MIT

"""Instance-local correctness and diagnostics adapter for pinned faster-qwen-asr.

Targets revision e8d4a8ac336561e11ee4952ff04bf33142a74678. Importing this
module does not import Torch, initialize CUDA, or alter third-party classes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import inspect
from types import MethodType
from typing import Any
import weakref


class TokenBudgetExceeded(RuntimeError):
    """A recognizer reached its token limit without observing end of speech."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        super().__init__(f"Transcription reached the {limit}-token limit without EOS; "
                         "use a shorter audio chunk or increase max_new_tokens.")


def attach_generation_guard(model: Any, *, max_new_tokens: int | None = None) -> Any:
    """Guard official Transformers generation without changing beam selection."""
    if max_new_tokens is not None and (isinstance(max_new_tokens, bool)
                                     or not isinstance(max_new_tokens, int) or max_new_tokens < 1):
        raise ValueError("max_new_tokens must be a positive integer")
    if hasattr(model, "_stt_generation_guard_state"):
        return model
    original = getattr(model, "generate", None)
    if not callable(original):
        raise RuntimeError("Generation guard requires a Transformers generate method")
    state = {"generated_tokens": 0, "token_budget_exhausted": False}

    def generate(self: Any, *args: Any, **kwargs: Any) -> Any:
        state.update(generated_tokens=0, token_budget_exhausted=False)
        config = kwargs.get("generation_config") or getattr(self, "generation_config", None)
        limit = kwargs.get("max_new_tokens", max_new_tokens or getattr(config, "max_new_tokens", None))
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise RuntimeError("Generation guard requires a positive max_new_tokens limit")
        inputs = kwargs.get("input_ids")
        if inputs is None:
            inputs = kwargs.get("inputs", kwargs.get("inputs_embeds"))
        if inputs is None and args:
            inputs = args[0]
        if inputs is None or len(getattr(inputs, "shape", ())) < 2:
            raise RuntimeError("Generation guard requires batched input_ids or inputs_embeds")
        prompt_length = int(inputs.shape[1])
        result = original(*args, **kwargs)
        sequences = getattr(result, "sequences", result)
        if len(getattr(sequences, "shape", ())) != 2 or sequences.shape[1] < prompt_length:
            raise RuntimeError("Unsupported Transformers generation output shape")
        count = int(sequences.shape[1]) - prompt_length
        state["generated_tokens"] = count
        if count >= limit:
            eos = kwargs.get("eos_token_id", getattr(config, "eos_token_id", None))
            eos_ids = {eos} if isinstance(eos, int) else set(eos or ())
            if not eos_ids:
                raise RuntimeError("Generation guard requires configured EOS token IDs")
            rows = sequences[:, prompt_length:].tolist()
            if any(not any(token in eos_ids for token in row) for row in rows):
                state["token_budget_exhausted"] = True
                raise TokenBudgetExceeded(limit)
        return result

    model.generate = MethodType(generate, model)
    model._stt_generation_guard_state = state
    return model


def generation_guard_status(model: Any) -> dict[str, Any]:
    state = getattr(model, "_stt_generation_guard_state", None)
    return {"generation_guard": state is not None,
            "generated_tokens": state["generated_tokens"] if state is not None else 0,
            "token_budget_exhausted": state["token_budget_exhausted"] if state is not None else False}


@dataclass
class _WindowPlan:
    tensor: Any = None  # Weak reference; does not keep an audio tensor alive.
    version: int | None = None
    sequence_length: int = 0
    lengths: tuple[int, ...] = ()
    patched_layers: int = 0

    def for_tensor(self, cu_seqlens: Any, sequence_length: int) -> tuple[int, ...]:
        if cu_seqlens is None:
            raise RuntimeError("Packed audio attention requires cu_seqlens")
        try:
            version = cu_seqlens._version
        except RuntimeError:
            # The pinned encoder creates one immutable cu_seqlens tensor per
            # request under inference_mode, which has no version counter.
            version = None
        if (self.tensor is not None and self.tensor() is cu_seqlens
                and self.version == version and self.sequence_length == sequence_length):
            return self.lengths
        boundaries = cu_seqlens.tolist()
        if (not isinstance(boundaries, list) or len(boundaries) < 2
                or any(isinstance(value, bool) or not isinstance(value, int) for value in boundaries)
                or boundaries[0] != 0 or boundaries[-1] != sequence_length
                or any(end <= start for start, end in zip(boundaries, boundaries[1:]))):
            raise RuntimeError("Invalid packed audio window boundaries")
        lengths = tuple(end - start for start, end in zip(boundaries, boundaries[1:]))
        self.tensor = weakref.ref(cu_seqlens)
        self.version, self.sequence_length, self.lengths = version, sequence_length, lengths
        return lengths


def _attention_forward(original: Any, plan: _WindowPlan) -> Any:
    def forward(self: Any, hidden_states: Any, cu_seqlens: Any = None,
                attention_mask: Any = None, **kwargs: Any) -> Any:
        implementation = self.config._attn_implementation
        if attention_mask is not None or implementation == "flash_attention_2":
            return original(hidden_states, cu_seqlens, attention_mask, **kwargs)
        if implementation not in {"sdpa", "eager"}:
            raise RuntimeError(f"Unsupported packed audio attention: {implementation}")
        lengths = plan.for_tensor(cu_seqlens, hidden_states.shape[0])
        if len(lengths) == 1:
            return original(hidden_states, cu_seqlens, attention_mask, **kwargs)
        if kwargs:
            raise RuntimeError(f"Unexpected audio attention arguments for pinned adapter: {sorted(kwargs)}")

        import torch
        import torch.nn.functional as functional

        sequence_length = hidden_states.shape[0]
        queries, keys, values = (
            projection(hidden_states).reshape(sequence_length, self.num_heads, -1)
            .transpose(0, 1).unsqueeze(0)
            for projection in (self.q_proj, self.k_proj, self.v_proj)
        )
        windows = zip(*(tensor.split(lengths, dim=2) for tensor in (queries, keys, values)))
        outputs = []
        dropout = self.attention_dropout if self.training else 0.0
        for query, key, value in windows:
            if implementation == "sdpa":
                output = functional.scaled_dot_product_attention(
                    query, key, value, dropout_p=dropout, is_causal=False, scale=self.scaling,
                )
            else:
                weights = (query @ key.transpose(-2, -1) * self.scaling).softmax(dim=-1, dtype=torch.float32)
                weights = functional.dropout(weights.to(query.dtype), p=dropout, training=self.training)
                output = weights @ value
            outputs.append(output)
        output = torch.cat(outputs, dim=2).transpose(1, 2).reshape(sequence_length, -1).contiguous()
        return self.out_proj(output)

    return forward


def audio_attention_status(audio_tower: Any) -> dict[str, Any]:
    plan = getattr(audio_tower, "_stt_window_plan", None)
    return {
        "audio_attention_repaired": bool(plan is not None and plan.patched_layers),
        "audio_attention_layers_patched": plan.patched_layers if plan is not None else 0,
        "audio_attention_window_count": len(plan.lengths) if plan is not None else 0,
        "audio_attention_window_lengths": list(plan.lengths) if plan is not None else [],
    }


def repair_audio_attention(audio_tower: Any) -> dict[str, Any]:
    """Isolate old Qwen's packed windows, as native HF's non-Flash path does.

    The old encoder defines a block mask helper but never passes the mask.
    SDPA/eager ignore FlashAttention's cu_seqlens arguments and consequently
    attend across windows. This adapter splits projected Q/K/V by window.
    Explicit masks and FlashAttention retain their original implementation.
    """
    if getattr(audio_tower, "_stt_window_plan", None) is not None:
        return audio_attention_status(audio_tower)
    layers = getattr(audio_tower, "layers", None)
    if layers is None:
        raise RuntimeError("Unsupported Qwen audio tower: expected encoder layers")
    selected = []
    for layer in layers:
        attention = getattr(layer, "self_attn", None)
        required = ("q_proj", "k_proj", "v_proj", "out_proj", "num_heads", "scaling",
                    "attention_dropout", "training", "config", "forward")
        if attention is None or any(not hasattr(attention, name) for name in required):
            raise RuntimeError("Unsupported Qwen audio attention API; check the pinned qwen-asr version")
        parameters = inspect.signature(attention.forward).parameters
        if not {"hidden_states", "cu_seqlens", "attention_mask"}.issubset(parameters):
            raise RuntimeError("Unsupported Qwen audio forward signature")
        implementation = attention.config._attn_implementation
        if implementation == "flash_attention_2":
            continue
        if implementation not in {"sdpa", "eager"}:
            raise RuntimeError(f"Unsupported Qwen audio attention backend: {implementation}")
        selected.append(attention)
    plan = _WindowPlan(patched_layers=len(selected))
    for attention in selected:
        attention.forward = MethodType(_attention_forward(attention.forward, plan), attention)
    audio_tower._stt_window_plan = plan
    return audio_attention_status(audio_tower)


@dataclass
class _RuntimeState:
    compile_attempted: bool = False
    compile_succeeded: bool = False
    compile_failed: bool = False
    compile_error: str | None = None
    graph_error: str | None = None
    token_budget_exhausted: bool = False
    generated_tokens: int = 0
    decode_path: str | None = None
    graph_budget_fallbacks: int = 0
    capture_count: int = 0
    growth_count: int = 0
    compile_capture_count: int = 0
    min_cache_capacity: int = 0
    last_cache_capacity: int = 0
    audio_tower: Any = field(default=None, repr=False)


def _audited_graph_class(base: type, state: _RuntimeState) -> type:
    class AuditedDecoderGraph(base):
        def capture(self, last_logits: Any, rope_deltas: Any, *, input_len: int) -> None:
            import torch

            state.capture_count += 1
            state.compile_attempted = state.compile_succeeded = state.compile_failed = False
            state.compile_error = None
            if self.compile_decode:
                state.compile_attempted = True
                try:
                    step = torch.compile(self._decode_step, mode="max-autotune-no-cudagraphs")
                    self._capture_step(step, last_logits, rope_deltas, input_len)
                    state.compile_succeeded = True
                    state.compile_capture_count += 1
                    return
                except Exception as exc:
                    state.compile_failed = True
                    state.compile_error = f"{type(exc).__name__}: {exc}"[:1000]
                    self.graph = None
                    self.captured = False
            self._capture_step(self._decode_step, last_logits, rope_deltas, input_len)

    return AuditedDecoderGraph


def attach_graph_runtime(wrapper: Any, *, repair_attention: bool = True, min_cache_capacity: int = 0) -> Any:
    """Attach guards/diagnostics to one freshly loaded pinned Torch wrapper."""
    runtime = getattr(wrapper, "model", None)
    if isinstance(min_cache_capacity, bool) or not isinstance(min_cache_capacity, int) or min_cache_capacity < 0:
        raise ValueError("min_cache_capacity must be a nonnegative integer")
    if runtime is None:
        raise RuntimeError("Unsupported faster-qwen-asr wrapper: expected Torch backend model")
    if getattr(runtime, "_stt_runtime_state", None) is not None:
        return wrapper
    required = ("_decode_one", "_decode_dynamic", "_decode_with_graph", "_prefill",
                "_estimate_graph_max_new_tokens", "max_new_tokens", "cuda_graph_stride",
                "eos_token_ids", "use_torch_compile", "model", "_graph")
    if any(not hasattr(runtime, name) for name in required):
        raise RuntimeError("Unsupported faster-qwen-asr Torch API; install the pinned runtime revision")
    signatures = {
        "_decode_one": {"wav", "context", "language"},
        "_decode_dynamic": {"last_logits", "past_key_values", "attention_mask"},
        "_decode_with_graph": {"inputs", "wav"},
    }
    for name, expected in signatures.items():
        if not expected.issubset(inspect.signature(getattr(runtime, name)).parameters):
            raise RuntimeError(f"Unsupported faster-qwen-asr signature: {name}")
    if runtime._graph is not None:
        raise RuntimeError("Attach the graph adapter before the first transcription")
    from faster_qwen_asr.torch_backend import _DecoderGraph

    state = _RuntimeState(audio_tower=getattr(runtime.model.thinker, "audio_tower", None),
                          min_cache_capacity=min_cache_capacity)
    if repair_attention:
        repair_audio_attention(state.audio_tower)
    graph_type = _audited_graph_class(_DecoderGraph, state)
    original_dynamic = runtime._decode_dynamic
    original_one = runtime._decode_one

    def decode_dynamic(self: Any, last_logits: Any, past_key_values: Any, attention_mask: Any) -> list[int]:
        generated = original_dynamic(last_logits, past_key_values, attention_mask)
        state.decode_path, state.generated_tokens = "dynamic", len(generated)
        if len(generated) >= self.max_new_tokens:
            state.token_budget_exhausted = True
            raise TokenBudgetExceeded(self.max_new_tokens)
        return generated

    def decode_with_graph(self: Any, inputs: Any, wav: Any) -> list[int] | None:
        # The sole changed factory creates an audited subclass per engine.
        # Cache sizing, prefill, and replay follow the pinned upstream method.
        import torch

        try:
            input_len = int(inputs["input_ids"].shape[1])
            budget = self._estimate_graph_max_new_tokens(wav)
            required_length = max(input_len + budget + 4, state.min_cache_capacity)
            graph = self._graph
            if graph is None or graph.max_cache_len < required_length:
                if graph is not None:
                    state.growth_count += 1
                # Release the previous graph's private static cache before
                # allocating its replacement, avoiding a temporary double pool.
                self._graph = None
                graph = None
                stride = self.cuda_graph_stride
                graph = graph_type(
                    thinker=self.model.thinker, max_cache_len=((required_length + stride - 1) // stride) * stride,
                    dtype=self.model.dtype, device=str(self.model.device), eos_token_ids=self.eos_token_ids,
                    compile_decode=self.use_torch_compile,
                )
                self._graph = graph
                state.last_cache_capacity = graph.max_cache_len
            last_logits, _, rope_deltas = self._prefill(
                inputs, past_key_values=graph.static_cache,
                cache_position=torch.arange(input_len, device=self.model.device),
            )
            if not graph.captured:
                graph.capture(last_logits, rope_deltas, input_len=input_len)
            generated = graph.run(last_logits, rope_deltas, input_len=input_len, max_new_tokens=budget)
            if len(generated) >= budget < self.max_new_tokens:
                state.graph_budget_fallbacks += 1
                return None
            state.decode_path, state.generated_tokens = "graph", len(generated)
            state.token_budget_exhausted = len(generated) >= self.max_new_tokens
            return generated
        except Exception as exc:
            state.graph_error = f"{type(exc).__name__}: {exc}"[:1000]
            # Upstream permanently disables graphs after this exception.
            # Its dynamic fallback must not retain an unused static KV pool.
            self._graph = None
            graph = None
            raise

    def decode_one(self: Any, *, wav: Any, context: str, language: str | None) -> str:
        state.token_budget_exhausted = False
        state.generated_tokens = 0
        state.decode_path = None
        raw = original_one(wav=wav, context=context, language=language)
        # Outside upstream's broad graph-error handler: an exhausted graph
        # budget is a transcription failure, rather than a graph fallback.
        if state.token_budget_exhausted:
            raise TokenBudgetExceeded(self.max_new_tokens)
        return raw

    runtime._decode_dynamic = MethodType(decode_dynamic, runtime)
    runtime._decode_with_graph = MethodType(decode_with_graph, runtime)
    runtime._decode_one = MethodType(decode_one, runtime)
    runtime._stt_runtime_state = state
    return wrapper


def graph_runtime_status(wrapper: Any) -> dict[str, Any]:
    runtime = getattr(wrapper, "model", None)
    state = getattr(runtime, "_stt_runtime_state", None)
    if state is None:
        return {"graph_runtime_adapter": False}
    return {
        "graph_runtime_adapter": True,
        "torch_compile_requested": bool(runtime.use_torch_compile),
        "torch_compile_attempted": state.compile_attempted,
        "torch_compile_succeeded": state.compile_succeeded,
        "torch_compile_failed": state.compile_failed,
        "torch_compile_error": state.compile_error,
        "cuda_graph_error": state.graph_error,
        "token_budget_exhausted": state.token_budget_exhausted,
        "generated_tokens": state.generated_tokens,
        "decode_path": state.decode_path,
        "graph_budget_fallbacks": state.graph_budget_fallbacks,
        "graph_cache_min_tokens": state.min_cache_capacity,
        "graph_cache_max_tokens": getattr(getattr(runtime, "_graph", None), "max_cache_len", 0),
        "graph_cache_last_tokens": state.last_cache_capacity,
        "graph_capture_count": state.capture_count,
        "graph_cache_growth_count": state.growth_count,
        "graph_compiled_capture_count": state.compile_capture_count,
        **audio_attention_status(state.audio_tower),
    }
