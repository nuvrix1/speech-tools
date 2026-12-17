from __future__ import annotations

import gc
import math
import os
from language import language_hint, separator
import threading
import time
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Iterable


MODEL_IDS = {
    "Qwen3-ASR-1.7B": "Qwen/Qwen3-ASR-1.7B",
    "Qwen3-ASR-0.6B": "Qwen/Qwen3-ASR-0.6B",
    "Whisper large-v3": "Systran/faster-whisper-large-v3",
    "Qwen3-ASR-0.6B ONNX": "csukuangfj2/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25",
}
DEFAULT_MODEL = next(iter(MODEL_IDS))
ALIGNER_ID = "Qwen/Qwen3-ForcedAligner-0.6B"


def resolve_model(model: str, model_ids: dict[str, str]) -> str:
    if model in model_ids:
        return model
    for label, model_id in model_ids.items():
        if model == model_id:
            return label
    raise ValueError(f"Unknown model '{model}'. Choose a supported label or ID: {list(model_ids.values())}")


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class Transcription:
    language: str
    text: str
    segments: tuple[Segment, ...]
    duration_seconds: float = 0.0
    elapsed_seconds: float = 0.0
    processed_audio_seconds: float = 0.0
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class ASRConfig:
    backend: str = "graph"
    device: str = "auto"
    cpu_threads: int = 4
    attn_implementation: str = "sdpa"
    chunk_seconds: float = 30.0
    max_new_tokens: int = 2048
    local_files_only: bool = False
    compile_mode: str | None = None
    compute_type: str = "int8_float16"
    repair_audio_attention: bool = True
    speech_filter: str = "off"
    vad_threshold: float = 0.35
    gpu_features: bool = True
    graph_cache_tokens: int = 0
    beam_size: int = 1
    audio_decoder: str = "auto"
    onnx_max_total_len: int = 1024
    onnx_max_new_tokens: int = 256
    cpu_memory_profile: str = "standard"
    boundary_overlap_seconds: float = 0.0

    def __post_init__(self) -> None:
        if self.backend not in {"qwen", "native", "graph", "onnx", "faster-whisper"}:
            raise ValueError("backend must be qwen, native, graph, onnx, or faster-whisper")
        if self.device not in {"auto", "cpu", "cuda", "cuda:0"}:
            raise ValueError("device must be auto, cpu, or cuda")
        if self.cpu_threads < 1 or not math.isfinite(self.chunk_seconds) or not 5 <= self.chunk_seconds <= 60:
            raise ValueError("cpu_threads must be positive; chunk_seconds must be 5-60")
        if self.max_new_tokens < 128:
            raise ValueError("max_new_tokens must be at least 128")
        if self.attn_implementation not in {"sdpa", "eager", "flash_attention_2"}:
            raise ValueError("Unsupported attention implementation")
        if self.compile_mode not in {None, "default", "reduce-overhead", "max-autotune"}:
            raise ValueError("Unsupported torch.compile mode")
        if self.speech_filter not in {"off", "silero"}:
            raise ValueError("speech_filter must be off or silero")
        if not math.isfinite(self.vad_threshold) or not 0 < self.vad_threshold < 1:
            raise ValueError("vad_threshold must be between 0 and 1")
        if isinstance(self.graph_cache_tokens, bool) or not isinstance(self.graph_cache_tokens, int) or not 0 <= self.graph_cache_tokens <= 8192:
            raise ValueError("graph_cache_tokens must be an integer from 0 to 8192")
        if isinstance(self.beam_size, bool) or not isinstance(self.beam_size, int) or not 1 <= self.beam_size <= 5:
            raise ValueError("beam_size must be an integer from 1 to 5")
        if self.backend == "graph" and self.beam_size != 1:
            raise ValueError("CUDA graphs support greedy decoding; choose STT_BACKEND=qwen or native for beam search")
        if self.audio_decoder not in {"auto", "ffmpeg"}:
            raise ValueError("audio_decoder must be auto or ffmpeg")
        if isinstance(self.onnx_max_total_len, bool) or not isinstance(self.onnx_max_total_len, int) or not 512 <= self.onnx_max_total_len <= 1024:
            raise ValueError("onnx_max_total_len must be an integer from 512 to 1024")
        if isinstance(self.onnx_max_new_tokens, bool) or not isinstance(self.onnx_max_new_tokens, int) or not 32 <= self.onnx_max_new_tokens <= 384:
            raise ValueError("onnx_max_new_tokens must be an integer from 32 to 384")
        if self.cpu_memory_profile not in {"standard", "release-arena"}:
            raise ValueError("cpu_memory_profile must be standard or release-arena")
        if isinstance(self.boundary_overlap_seconds, bool) or not isinstance(self.boundary_overlap_seconds, (int, float)) or not math.isfinite(self.boundary_overlap_seconds) or not 0 <= self.boundary_overlap_seconds <= 2:
            raise ValueError("boundary_overlap_seconds must be between 0 and 2")
        if self.boundary_overlap_seconds and self.speech_filter != "off":
            raise ValueError("Boundary context requires speech_filter=off")

    @classmethod
    def from_env(cls) -> ASRConfig:
        return cls(
            backend=os.getenv("STT_BACKEND", "graph"),
            device=os.getenv("STT_DEVICE", "auto"),
            cpu_threads=int(os.getenv("STT_CPU_THREADS", "4")),
            chunk_seconds=float(os.getenv("STT_CHUNK_SECONDS", "30")),
            local_files_only=os.getenv("STT_OFFLINE", "0") == "1",
            compile_mode=os.getenv("STT_COMPILE") or None,
            repair_audio_attention=os.getenv("STT_REPAIR_ATTENTION", "1") == "1",
            speech_filter=os.getenv("STT_SPEECH_FILTER", "off"),
            vad_threshold=float(os.getenv("STT_VAD_THRESHOLD", "0.35")),
            gpu_features=os.getenv("STT_GPU_FEATURES", "1") == "1",
            graph_cache_tokens=int(os.getenv("STT_GRAPH_CACHE_TOKENS", "0")),
            beam_size=int(os.getenv("STT_BEAM_SIZE", "1")),
            audio_decoder=os.getenv("STT_AUDIO_DECODER", "auto"),
            onnx_max_total_len=int(os.getenv("STT_ONNX_CACHE_TOKENS", "1024")),
            onnx_max_new_tokens=int(os.getenv("STT_ONNX_NEW_TOKENS", "256")),
            cpu_memory_profile=os.getenv("STT_CPU_MEMORY_PROFILE", "standard"),
            boundary_overlap_seconds=float(os.getenv("STT_BOUNDARY_OVERLAP", "0")),
        )


def _find_token(text: str, token: str, start: int) -> tuple[int, int] | None:
    from subtitle_alignment import find_token
    return find_token(text, token, start)


def _timed_text_units(text: str, timestamps: Iterable[object]) -> list[tuple[float, float, str]]:
    from subtitle_alignment import timed_text_units
    return timed_text_units(text, timestamps)


def build_segments(text: str, timestamps: Iterable[object]) -> tuple[Segment, ...]:
    from subtitle_alignment import build_segments as group_segments
    return group_segments(text, timestamps, segment_factory=Segment)


class ASREngine:
    """One serialized, lazily loaded recognizer; alignment is optional and lazy."""

    def __init__(self, config: ASRConfig | None = None) -> None:
        self.config = config or ASRConfig.from_env()
        self._model = None
        self._processor = None
        self._aligner = None
        self._aligner_processor = None
        self._model_label: str | None = None
        self._lock = threading.RLock()
        self._device = "cpu"
        self._backend = self.config.backend
        self._warnings: list[str] = []
        self._last_aligned_units: tuple = ()
        self._coarse_alignment = False
        self._context_fallbacks = 0
        self._extra_processed_seconds = 0.0

    @property
    def loaded_model(self) -> str | None:
        with self._lock:
            return self._model_label

    def status(self) -> dict:
        # Health checks must remain responsive during long transcription jobs.
        model = self._model
        backend = self._backend
        graph_runtime = getattr(model, "model", None) if backend == "graph" else None
        graph = getattr(graph_runtime, "_graph", None)
        status = {
            "loaded_model": self._model_label,
            "backend": backend,
            "device": self._device if model is not None else self.config.device,
            "aligner_loaded": self._aligner is not None,
            "chunk_seconds": self.config.chunk_seconds,
            "cuda_graph_captured": bool(getattr(graph, "captured", False)),
            "cuda_graph_failed": bool(getattr(graph_runtime, "_graph_failed", False)),
            "speech_filter": self.config.speech_filter,
            "beam_size": self.config.beam_size,
            "boundary_overlap_seconds": self.config.boundary_overlap_seconds,
            "boundary_core_fallbacks": self._context_fallbacks,
        }
        if backend == "graph" and model is not None:
            from graph_runtime import graph_runtime_status
            status.update(graph_runtime_status(model))
            from gpu_features import gpu_features_status
            status.update(gpu_features_status(model))
        elif backend in {"qwen", "native"} and model is not None:
            from graph_runtime import generation_guard_status
            generation_model = model.model if backend == "qwen" else model
            status.update(generation_guard_status(generation_model))
            if backend == "qwen":
                status["effective_num_beams"] = generation_model.thinker.generation_config.num_beams
            else:
                status["effective_num_beams"] = generation_model.generation_config.num_beams
        elif backend == "onnx" and model is not None:
            status.update(model.status())
        return status

    def close(self) -> None:
        with self._lock:
            used_cuda = self._model is not None and self._device.startswith("cuda")
            if self._model is not None and self._backend == "onnx":
                self._model.close()
            self._model = self._processor = self._aligner = self._aligner_processor = None
            self._model_label = None
            self._last_aligned_units = ()
            gc.collect()
            # Keep importing this module and building UIs free of torch initialization.
            import sys
            torch = sys.modules.get("torch")
            if used_cuda and torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()

    unload = close

    def _release_aligner(self) -> None:
        if self._aligner is None:
            return
        if self._backend == "qwen" and self._model is not None:
            self._model.forced_aligner = None
        self._aligner = self._aligner_processor = None
        gc.collect()
        import sys
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def load(self, model_label: str = DEFAULT_MODEL) -> None:
        if model_label not in MODEL_IDS:
            raise ValueError(f"Unknown model: {model_label}")
        with self._lock:
            if self._model is not None and self._model_label == model_label:
                return
            self.close()
            try:
                model_id = MODEL_IDS[model_label]
                if model_id.startswith("csukuangfj2/"):
                    if self.config.device.startswith("cuda"):
                        raise ValueError("The ONNX fallback runs on CPU; use STT_DEVICE=cpu or auto")
                    if self.config.compile_mode or self.config.beam_size != 1:
                        raise ValueError("The CPU ONNX profile supports greedy decoding without Torch compilation")
                    from onnx_backend import QwenOnnxBackend
                    self._backend, self._device = "onnx", "cpu"
                    self._model = QwenOnnxBackend.from_pretrained(
                        model_id=model_id, cpu_threads=self.config.cpu_threads,
                        max_new_tokens=self.config.onnx_max_new_tokens,
                        max_total_len=self.config.onnx_max_total_len,
                        cpu_memory_profile=self.config.cpu_memory_profile,
                        local_files_only=self.config.local_files_only,
                    )
                    self._model_label = model_label
                    return
                if self.config.backend == "onnx":
                    raise ValueError("Select the Qwen ONNX CPU model for the onnx backend")
                if self.config.compile_mode:
                    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
                import torch
                torch.set_num_threads(self.config.cpu_threads)
                self._device = (
                    "cuda:0" if torch.cuda.is_available() else "cpu"
                ) if self.config.device == "auto" else self.config.device
                if self._device == "cuda":
                    self._device = "cuda:0"
                if self._device.startswith("cuda") and not torch.cuda.is_available():
                    raise RuntimeError("CUDA is unavailable. Check the driver or set STT_DEVICE=cpu.")
                dtype = torch.bfloat16 if self._device.startswith("cuda") else torch.float32
                model_id = MODEL_IDS[model_label]
                self._backend = "faster-whisper" if model_id.startswith("Systran/") else self.config.backend
                if self.config.compile_mode:
                    if self._backend not in {"native", "graph"} or self._device == "cpu":
                        raise ValueError("torch.compile requires the native or graph CUDA backend")
                    if self._backend == "graph" and self.config.compile_mode != "default":
                        raise ValueError("The graph backend accepts only compile_mode=default")
                if self._backend == "faster-whisper":
                    if not model_id.startswith("Systran/"):
                        raise ValueError("faster-whisper backend requires a Whisper model selection")
                    from faster_whisper import WhisperModel
                    self._model = WhisperModel(
                        model_id, device="cuda" if self._device.startswith("cuda") else "cpu",
                        compute_type=self.config.compute_type if self._device.startswith("cuda") else "int8",
                        cpu_threads=self.config.cpu_threads, num_workers=1,
                        local_files_only=self.config.local_files_only,
                    )
                elif self._backend == "graph":
                    from faster_qwen_asr import from_pretrained
                    self._model = from_pretrained(
                        model=model_id, backend="torch", device=self._device, dtype=dtype,
                        max_batch_size=1, max_new_tokens=self.config.max_new_tokens,
                        use_cuda_graph=self._device.startswith("cuda"),
                        use_torch_compile=self.config.compile_mode is not None,
                        attn_implementation=self.config.attn_implementation,
                        local_files_only=self.config.local_files_only,
                    )
                elif self._backend == "native":
                    try:
                        from transformers import AutoModelForMultimodalLM, AutoProcessor
                    except ImportError as exc:
                        raise RuntimeError("Native Qwen requires transformers>=5.13; install requirements-native.txt.") from exc
                    self._model = AutoModelForMultimodalLM.from_pretrained(
                        model_id + "-hf", dtype=dtype, device_map=self._device,
                        attn_implementation=self.config.attn_implementation,
                        local_files_only=self.config.local_files_only,
                    ).eval()
                    self._processor = AutoProcessor.from_pretrained(
                        model_id + "-hf", local_files_only=self.config.local_files_only,
                    )
                else:
                    from qwen_asr import Qwen3ASRModel
                    self._model = Qwen3ASRModel.from_pretrained(
                        model_id, dtype=dtype, device_map=self._device,
                        attn_implementation=self.config.attn_implementation,
                        max_inference_batch_size=1, max_new_tokens=self.config.max_new_tokens,
                        local_files_only=self.config.local_files_only,
                    )
                    self._model.model.eval()
                if self.config.compile_mode and self._backend == "native":
                    # Opt-in: compilation has significant startup and RAM costs.
                    self._model.forward = torch.compile(self._model.forward, mode=self.config.compile_mode)
                self._model_label = model_label
                if self._backend in {"qwen", "native"}:
                    generation_model = self._model.model if self._backend == "qwen" else self._model
                    generation_model.generation_config.num_beams = self.config.beam_size
                    # The original outer model forwards generation to its thinker.
                    if self._backend == "qwen":
                        generation_model.thinker.generation_config.num_beams = self.config.beam_size
                    from graph_runtime import attach_generation_guard
                    attach_generation_guard(generation_model)
                if self._backend == "graph":
                    from graph_runtime import attach_graph_runtime
                    attach_graph_runtime(self._model, repair_attention=self.config.repair_audio_attention,
                                         min_cache_capacity=self.config.graph_cache_tokens)
                    if self.config.gpu_features:
                        from gpu_features import attach_gpu_features
                        attach_gpu_features(self._model)
                elif self._backend == "qwen" and self.config.repair_audio_attention:
                    from graph_runtime import repair_audio_attention
                    repair_audio_attention(self._model.model.thinker.audio_tower)
            except BaseException:
                # Processor/eval/compile failures must not leave GPU weights resident.
                self.close()
                raise

    def _ensure_aligner(self) -> None:
        if self._aligner is not None or self._backend == "faster-whisper":
            return
        import torch
        kwargs = dict(
            dtype=torch.bfloat16 if self._device.startswith("cuda") else torch.float32,
            device_map=self._device, attn_implementation=self.config.attn_implementation,
            local_files_only=self.config.local_files_only,
        )
        aligner = processor = None
        try:
            if self._backend == "native":
                from transformers import AutoModelForTokenClassification, AutoProcessor
                aligner = AutoModelForTokenClassification.from_pretrained(ALIGNER_ID + "-hf", **kwargs).eval()
                processor = AutoProcessor.from_pretrained(
                    ALIGNER_ID + "-hf", local_files_only=self.config.local_files_only,
                )
            else:
                from qwen_asr.inference.qwen3_forced_aligner import Qwen3ForcedAligner
                aligner = Qwen3ForcedAligner.from_pretrained(ALIGNER_ID, **kwargs)
                if self.config.repair_audio_attention:
                    from graph_runtime import repair_audio_attention
                    repair_audio_attention(aligner.model.thinker.audio_tower)
                if self._backend == "qwen":
                    self._model.forced_aligner = aligner
        except BaseException:
            if self._backend == "qwen" and self._model is not None:
                self._model.forced_aligner = None
            # Publish only a complete aligner, so a later transcription can retry.
            aligner = processor = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            raise
        self._aligner, self._aligner_processor = aligner, processor

    def _align_chunk(self, audio, detected: str, text: str):
        self._ensure_aligner()
        languages = getattr(self._aligner, "get_supported_languages", lambda: None)()
        if not detected or (languages and detected.casefold() not in {name.casefold() for name in languages}):
            warning = "Forced alignment is unavailable for the detected language."
            if warning not in self._warnings:
                self._warnings.append(warning)
            return ()
        if self._backend != "native":
            items = list(self._aligner.align(audio=(audio, 16000), text=text, language=detected)[0])
        else:
            align_inputs, words = self._aligner_processor.prepare_forced_aligner_inputs(
                audio=audio, transcript=text, language=detected,
            )
            align_inputs = align_inputs.to(self._aligner.device, self._aligner.dtype)
            aligned = self._aligner(**align_inputs)
            items = [SimpleNamespace(**item) for item in self._aligner_processor.decode_forced_alignment(
                logits=aligned.logits, input_ids=align_inputs["input_ids"], word_lists=words,
                timestamp_token_id=self._aligner.config.timestamp_token_id,
            )[0]]
        self._last_aligned_units = tuple(_timed_text_units(text, items))
        # Overlap ownership requires every spoken character to map to an
        # actual aligner item. Unaligned words must not inherit another word's time.
        import unicodedata
        def spoken(value: str) -> str:
            value = unicodedata.normalize("NFKC", value).casefold()
            return "".join(character for character in value if character.isalnum())
        content_items = [item for item in items if spoken(str(getattr(item, "text", "")))]
        self._coarse_alignment = (
            len(content_items) != len(self._last_aligned_units)
            or any(spoken(unit[2]) != spoken(str(getattr(item, "text", "")))
                   for unit, item in zip(self._last_aligned_units, content_items))
        )
        return build_segments(text, items)

    def _infer_chunk(self, audio, language: str | None, timestamps: bool, context: str):
        self._last_aligned_units = ()
        self._coarse_alignment = False
        if self._backend == "onnx":
            result = self._model.transcribe((audio, 16000), language=language, context=context,
                                            return_time_stamps=timestamps)
            for warning in result.warnings:
                if warning not in self._warnings:
                    self._warnings.append(warning)
            return result.language, result.text, ()
        # AAC/resampling can leave a tiny final chunk. Qwen's reflected STFT
        # requires a minimum input length; pad silence without dropping speech.
        if self._backend in {"graph", "qwen", "native"} and len(audio) < 8000:
            import numpy as np
            audio = np.pad(audio, (0, 8000 - len(audio)), mode="constant")
        import torch
        with torch.inference_mode():
            if self._backend in {"graph", "qwen"}:
                kwargs = dict(language=language, context=context, return_time_stamps=False)
                if self._backend == "graph":
                    kwargs["return_result"] = True
                    result = self._model.transcribe((audio, 16000), **kwargs)
                else:
                    result = self._model.transcribe(audio=(audio, 16000), **kwargs)[0]
                detected = result.language or language or ""
                segments = self._align_chunk(audio, detected, result.text) if timestamps and result.text.strip() else ()
                return detected, result.text, segments
            if self._backend == "faster-whisper":
                chunks, info = self._model.transcribe(
                    audio, language=language,
                    beam_size=5, initial_prompt=context or None,
                    condition_on_previous_text=False, vad_filter=False,
                )
                chunks = list(chunks)
                text = "".join(c.text for c in chunks).strip()
                segments = tuple(Segment(c.start, c.end, c.text.strip()) for c in chunks) if timestamps else ()
                return info.language, text, segments
            inputs = self._processor.apply_transcription_request(
                audio=audio, language=language, prompt=context or None,
            ).to(self._model.device, self._model.dtype)
            output = self._model.generate(
                **inputs, max_new_tokens=self.config.max_new_tokens, do_sample=False,
                use_cache=True,
            )
            generated = output[:, inputs["input_ids"].shape[1]:]
            eos_ids = self._model.generation_config.eos_token_id
            eos_ids = [eos_ids] if isinstance(eos_ids, int) else (eos_ids or [])
            reached_eos = generated.shape[1] > 0 and int(generated[0, -1]) in eos_ids
            if generated.shape[1] >= self.config.max_new_tokens and not reached_eos:
                raise RuntimeError("Token limit reached. Lower STT_CHUNK_SECONDS or increase max_new_tokens.")
            parsed = self._processor.decode(generated, return_format="parsed")[0]
            text = parsed["transcription"]
            detected = parsed.get("language") or language or ""
            del inputs, output, generated
            segments = self._align_chunk(audio, detected, text) if timestamps and text.strip() else ()
            return detected, text, segments

    def _infer_context_window(self, window, language: str | None, context: str):
        from long_audio import TimedUnit, select_owned_units
        import torch
        try:
            detected, raw_text, _ = self._infer_chunk(window.audio, language, True, context)
            if raw_text.strip() and (not self._last_aligned_units or self._coarse_alignment):
                raise ValueError("Boundary context has no reliable word alignment")
            duration = len(window.audio) / 16000
            units = []
            for start, end, text in self._last_aligned_units:
                if not math.isfinite(start) or not math.isfinite(end) or start < -0.002 or end > duration + 0.002:
                    raise ValueError("Boundary alignment falls outside its recognition window")
                units.append(TimedUnit(window.offset + max(0.0, start),
                                       window.offset + min(duration, end), text))
            owned = select_owned_units(units, window.owned_start, window.owned_end, last=window.is_last)
            text = "".join(unit.text for unit in owned).strip()
            timestamps = [SimpleNamespace(start_time=unit.start, end_time=unit.end, text=unit.text.strip())
                          for unit in owned]
            return [(detected, text, build_segments(text, timestamps))]
        except (torch.cuda.OutOfMemoryError, ValueError):
            # Core-only inference preserves text when context cannot be used safely.
            warning = "Chunk retried without overlap due to alignment or memory limits."
            if warning not in self._warnings:
                self._warnings.append(warning)
            self._context_fallbacks += 1
            self._extra_processed_seconds += len(window.owned_audio) / 16000
        gc.collect()
        if self._device.startswith("cuda"):
            torch.cuda.empty_cache()
        return self._infer_with_retry(window.owned_audio, language, True, context, window.owned_start)

    def _infer_with_retry(self, audio, language, timestamps, context, offset=0.0):
        if self._backend == "onnx":
            return [self._infer_chunk(audio, language, timestamps, context)]
        import torch
        try:
            detected, text, segments = self._infer_chunk(audio, language, timestamps, context)
            duration = len(audio) / 16000
            normalized = []
            # Keep cue text order while repairing anomalous aligner intervals.
            # Reserve two milliseconds for each later cue within this chunk.
            minimum = min(0.002, duration / max(1, len(segments)))
            previous_end = 0.0
            for index, segment in enumerate(segments):
                if not math.isfinite(segment.start) or not math.isfinite(segment.end):
                    raise ValueError("Aligner returned a nonfinite timestamp")
                if minimum < 0.001:
                    continue
                latest_end = duration - (len(segments) - index - 1) * minimum
                start = max(previous_end, min(max(0.0, segment.start), latest_end - minimum))
                end = min(latest_end, max(segment.end, start + minimum))
                normalized.append(Segment(offset + start, offset + end, segment.text))
                previous_end = end
            return [(detected, text, tuple(normalized))]
        except torch.cuda.OutOfMemoryError:
            if len(audio) < 10 * 16000:
                raise RuntimeError("Insufficient GPU memory. Free memory or choose a smaller model.") from None
        # Leave the exception handler so its traceback releases temporary tensors.
        gc.collect()
        torch.cuda.empty_cache()
        from audio_pipeline import find_quiet_boundary
        cut = find_quiet_boundary(audio[:len(audio) // 2], 16000)
        return (
            self._infer_with_retry(audio[:cut], language, timestamps, context, offset)
            + self._infer_with_retry(audio[cut:], language, timestamps, context, offset + cut / 16000)
        )

    def transcribe(
        self, audio_path: str, model_label: str = DEFAULT_MODEL,
        language_choice: str = "auto", *, timestamps: bool = True, context: str = "",
        speech_filter: str | None = None,
    ) -> Transcription:
        language = language_hint(language_choice)
        if model_label not in MODEL_IDS:
            raise ValueError(f"Unknown model: {model_label}")
        filter_mode = self.config.speech_filter if speech_filter is None else speech_filter
        if filter_mode not in {"off", "silero"}:
            raise ValueError("speech_filter must be off or silero")
        overlap = self.config.boundary_overlap_seconds
        if overlap and (not timestamps or filter_mode != "off"
                        or MODEL_IDS[model_label].startswith(("csukuangfj2/", "Systran/"))):
            raise ValueError("Boundary context requires Qwen timestamps with speech filtering off")
        from audio_pipeline import iter_audio_chunks
        started = time.perf_counter()
        texts, languages, segments = [], [], []
        duration = 0.0
        processed = 0.0
        with self._lock:
            self._warnings = []
            self._context_fallbacks = 0
            self._extra_processed_seconds = 0.0
            if not timestamps:
                self._release_aligner()
            chunk_limit = self.config.chunk_seconds
            if MODEL_IDS[model_label].startswith("csukuangfj2/"):
                from onnx_backend import QwenOnnxBackend
                context_bytes = len((context or "").encode("utf-8"))
                chunk_limit = min(chunk_limit, QwenOnnxBackend.chunk_limit(
                    max_total_len=self.config.onnx_max_total_len,
                    max_new_tokens=self.config.onnx_max_new_tokens, context_bytes=context_bytes,
                ))
            if overlap:
                from long_audio import core_chunk_seconds
                chunk_limit = core_chunk_seconds(chunk_limit, overlap)
            stream = iter_audio_chunks(audio_path, chunk_limit,
                                       decoder=self.config.audio_decoder)
            if overlap:
                from long_audio import iter_context_windows
                stream = iter_context_windows(stream, overlap)
            try:
                for item in stream:
                    window = item if overlap else None
                    audio, offset = (window.audio, window.offset) if window is not None else item
                    duration = window.owned_end if window is not None else offset + len(audio) / 16000
                    if window is not None:
                        if not window.owned_audio.any():
                            continue
                        self.load(model_label)
                        processed += len(audio) / 16000
                        for detected, text, timed in self._infer_context_window(window, language, context):
                            if detected and detected not in languages:
                                languages.append(detected)
                            if text.strip():
                                texts.append(text.strip())
                            segments.extend(timed)
                        continue
                    # Only exact digital silence is skipped; quiet speech is preserved.
                    if not audio.any():
                        continue
                    if filter_mode == "silero":
                        from speech_activity import iter_speech_chunks
                        candidates = iter_speech_chunks(
                            audio, offset, min(30.0, self.config.chunk_seconds),
                            threshold=self.config.vad_threshold,
                        )
                    else:
                        candidates = [(audio, offset)]
                    for speech, speech_offset in candidates:
                        if not speech.any():
                            continue
                        self.load(model_label)
                        processed += len(speech) / 16000
                        for detected, text, timed in self._infer_with_retry(
                            speech, language, timestamps, context, speech_offset,
                        ):
                            if detected and detected not in languages:
                                languages.append(detected)
                            if text.strip():
                                texts.append(text.strip())
                            segments.extend(timed)
            finally:
                stream.close()
            warnings = tuple(self._warnings)
            processed += self._extra_processed_seconds
        text = ""
        for part in texts:
            text += separator(text, part) + part
        from review_flags import review_transcript
        warnings = tuple(dict.fromkeys((*warnings, *review_transcript(text, language_choice, ",".join(languages)))))
        if overlap:
            # Word ownership can retain a word crossing the core boundary.
            # Keep original text order and make exported cues nonoverlapping.
            previous_end = 0.0
            fixed = []
            minimum = min(0.002, duration / max(1, len(segments)))
            if minimum < 0.001 and segments:
                warnings = tuple(dict.fromkeys((*warnings, "Audio too short for millisecond subtitle cues.")))
            for index, segment in enumerate(segments):
                if minimum < 0.001:
                    continue
                if not math.isfinite(segment.start) or not math.isfinite(segment.end):
                    raise ValueError("Aligner returned a nonfinite timestamp")
                latest_end = duration - (len(segments) - index - 1) * minimum
                start = max(previous_end, min(max(0.0, segment.start), latest_end - minimum))
                end = min(latest_end, max(segment.end, start + minimum))
                fixed.append(Segment(start, end, segment.text))
                previous_end = end
            segments = fixed
        return Transcription(
            language=",".join(languages), text=text, segments=tuple(segments),
            duration_seconds=duration, elapsed_seconds=time.perf_counter() - started,
            processed_audio_seconds=processed, warnings=warnings,
        )


engine = ASREngine()
