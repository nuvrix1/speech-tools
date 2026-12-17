# Copyright 2022 The HuggingFace Inc. team.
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
# SPDX-License-Identifier: Apache-2.0
# Adapted from Transformers v4.57.6, feature_extraction_whisper.py.
# Modified to cache the window and filter tensors and keep output on the GPU.

"""Optional, instance-local GPU mel extraction for the pinned Qwen Torch backend.

The upstream Whisper extractor computes its CUDA mel on the GPU, returns it as
NumPy on the CPU, and the backend copies it back to the GPU.  This adapter keeps
the extractor's existing input preparation and returns the mel tensor directly.
Only fixed FP32 Hann/filter tensors are cached; recordings are never cached.

Imports are lazy. Importing this module does not import Torch or query CUDA.
"""

from __future__ import annotations

from copy import copy
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from types import MethodType
from typing import Any


_TRANSFORMERS_VERSION = "4.57.6"
_QWEN_PROCESSOR_MODULE = "qwen_asr.core.transformers_backend.processing_qwen3_asr"


def _backend(wrapper: Any) -> Any:
    if callable(getattr(wrapper, "_prepare_inputs", None)):
        return wrapper
    return getattr(wrapper, "model", None)


def gpu_features_status(wrapper: Any) -> dict[str, Any]:
    """Return serializable status suitable for runtime reports."""
    backend = _backend(wrapper)
    state = getattr(backend, "_stt_gpu_features_status", {})
    return {
        "gpu_features_requested": bool(state.get("requested", False)),
        "gpu_features_supported": bool(state.get("supported", False)),
        "gpu_features_active": bool(state.get("active", False)),
        "gpu_features_fallback_reason": state.get("fallback_reason"),
        "gpu_features_cached_devices": list(state.get("cached_devices", [])),
        "gpu_features_calls": int(state.get("calls", 0)),
        "gpu_features_cpu_delegations": int(state.get("cpu_delegations", 0)),
        "gpu_features_fallback_count": int(state.get("fallback_count", 0)),
    }


class _TorchMel:
    """Whisper's FP32 Torch computation with reusable constants and tensor output."""

    def __init__(self, extractor: Any) -> None:
        self.extractor = extractor
        self.constants: dict[str, tuple[Any, Any]] = {}

    def __call__(self, waveform: Any, device: str = "cpu") -> Any:
        import torch

        device = str(torch.device(device))
        waveform = torch.from_numpy(waveform).to(device=device, dtype=torch.float32)
        if device not in self.constants:
            self.constants[device] = (
                torch.hann_window(self.extractor.n_fft, device=device, dtype=torch.float32),
                torch.from_numpy(self.extractor.mel_filters).to(device=device, dtype=torch.float32),
            )
        window, mel_filters = self.constants[device]

        # Mel arithmetic remains FP32 even inside an enclosing autocast context.
        with torch.autocast(device_type=torch.device(device).type, enabled=False):
            if self.extractor.dither != 0.0:
                waveform += self.extractor.dither * torch.randn(
                    waveform.shape, dtype=waveform.dtype, device=waveform.device
                )
            stft = torch.stft(
                waveform, self.extractor.n_fft, self.extractor.hop_length,
                window=window, center=True, pad_mode="reflect", return_complex=True,
            )
            magnitudes = stft[..., :-1].abs() ** 2
            mel_spec = mel_filters.T @ magnitudes
            log_spec = torch.clamp(mel_spec, min=1e-10).log10()
            if waveform.dim() == 2:
                max_val = log_spec.max(dim=2, keepdim=True)[0].max(dim=1, keepdim=True)[0]
                log_spec = torch.maximum(log_spec, max_val - 8.0)
            else:
                log_spec = torch.maximum(log_spec, log_spec.max() - 8.0)
            return (log_spec + 4.0) / 4.0


def _tensor_extractor(extractor: Any) -> tuple[Any, _TorchMel]:
    """Copy only this extractor; retain its public padding/normalization code."""
    local_extractor = copy(extractor)
    mel = _TorchMel(local_extractor)

    def extract(_instance: Any, waveform: Any, device: str = "cpu") -> Any:
        return mel(waveform, device)

    # Put the override on a private subclass instead of in the instance dict.
    # Whisper's error messages serialize that dict in __repr__, so a bound
    # method there would turn a normal validation error into a JSON TypeError.
    local_extractor.__class__ = type("WhisperFeatureExtractor", (type(extractor),), {
        "__module__": __name__, "_torch_extract_fbank_features": extract,
    })
    return local_extractor, mel


def attach_gpu_features(wrapper: Any, *, enabled: bool = True) -> Any:
    """Attach to a loaded original-Qwen Torch wrapper; unsupported APIs fall back.

    CPU requests retain the original backend path. The optimization supports the
    pinned Transformers extractor and Qwen processor only; incompatibility or a
    non-memory runtime failure delegates to the original path and is observable
    through :func:`gpu_features_status`. CUDA OOM propagates to normal chunk/OOM
    handling. No installed modules, classes, or processor instances are changed.
    """
    backend = _backend(wrapper)
    if backend is None:
        return wrapper
    previous = getattr(backend, "_stt_gpu_features_original", None)
    if previous is not None:
        if enabled:
            return wrapper
        backend._prepare_inputs = previous
        del backend._stt_gpu_features_original

    state: dict[str, Any] = {
        "requested": bool(enabled), "supported": False, "active": False,
        "fallback_reason": None, "cached_devices": [], "calls": 0,
        "cpu_delegations": 0, "fallback_count": 0,
    }
    backend._stt_gpu_features_status = state
    if not enabled:
        return wrapper

    try:
        installed_version = version("transformers")
        if installed_version != _TRANSFORMERS_VERSION:
            raise ValueError(f"requires Transformers {_TRANSFORMERS_VERSION}; found {installed_version}")
        from transformers.models.whisper.feature_extraction_whisper import WhisperFeatureExtractor

        processor = backend.processor
        extractor = processor.feature_extractor
        if type(extractor) is not WhisperFeatureExtractor:
            raise ValueError("requires the unmodified WhisperFeatureExtractor class")
        if (
            type(processor).__name__ != "Qwen3ASRProcessor"
            or type(processor).__module__ != _QWEN_PROCESSOR_MODULE
            or not callable(getattr(processor, "replace_multimodal_special_tokens", None))
            or not callable(getattr(processor, "tokenizer", None))
            or not callable(getattr(backend, "_prepare_inputs", None))
            or getattr(extractor, "sampling_rate", None) != 16000
        ):
            raise ValueError("unsupported original-Qwen processor or Torch backend API")
        if "_torch_extract_fbank_features" in vars(extractor):
            raise ValueError("feature extractor already has a custom mel implementation")
        local_extractor, mel = _tensor_extractor(extractor)
        original = backend._prepare_inputs
    except (AttributeError, ImportError, PackageNotFoundError, TypeError, ValueError) as exc:
        state["fallback_reason"] = f"{type(exc).__name__}: {exc}"
        return wrapper

    state["supported"] = True
    disabled = False

    def prepare(instance: Any, prompt: str, wav: Any) -> Any:
        nonlocal disabled
        device = str(instance.model.device)
        if not device.startswith("cuda"):
            state["active"] = False
            state["cpu_delegations"] += 1
            return original(prompt, wav)
        if disabled:
            state["active"] = False
            state["fallback_count"] += 1
            return original(prompt, wav)

        import numpy as np
        import torch
        from transformers import BatchFeature

        # _prepare_inputs consumes one already-normalized mono recording.
        if np.asarray(wav).ndim != 1:
            raise ValueError("GPU feature extraction requires one mono waveform")
        try:
            lengths_fn = getattr(import_module(_QWEN_PROCESSOR_MODULE), "_get_feat_extract_output_lengths")
            audio_inputs = local_extractor(
                [wav], sampling_rate=16000, padding=True, truncation=False,
                return_attention_mask=True, return_tensors="pt", device=device,
            )
            feature_mask = audio_inputs["attention_mask"]
            input_features = audio_inputs["input_features"]
            # Masks stay on CPU until the backend's normal inputs.to() call;
            # placeholder construction needs only this tiny CPU length value.
            audio_lengths = iter(lengths_fn(feature_mask.sum(-1)))
            text = processor.replace_multimodal_special_tokens([prompt], audio_lengths)
            text_inputs = processor.tokenizer(text, return_tensors="pt", padding=True)
            result = BatchFeature(data={
                **text_inputs, "input_features": input_features,
                "feature_attention_mask": feature_mask,
            })
        except Exception as exc:
            state["active"] = False
            state["fallback_reason"] = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, (MemoryError, torch.OutOfMemoryError)):
                raise
            disabled = True
            state["fallback_count"] += 1
            return original(prompt, wav)
        state["active"] = True
        state["calls"] += 1
        state["fallback_reason"] = None
        state["cached_devices"] = sorted(mel.constants)
        return result

    backend._stt_gpu_features_original = original
    backend._prepare_inputs = MethodType(prepare, backend)
    return wrapper
