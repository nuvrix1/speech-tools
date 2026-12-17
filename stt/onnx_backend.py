"""Explicit CPU-only Qwen ONNX recognizer; importing it loads no ML runtime.

The community export quantizes the encoder and decoder. It is an optional
availability profile, not the BF16 quality recognizer or a forced aligner.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile
import threading
from typing import Any


ONNX_MODEL_ID = "csukuangfj2/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25"
ONNX_REVISION = "68818b2313fe77bd06f6a7c5068ff3ef59d02b8a"
MODEL_REVISION = ONNX_REVISION
MODEL_FILES = {
    "conv_frontend.onnx": 44_148_281,
    "encoder.int8.onnx": 182_491_662,
    "decoder.int8.onnx": 755_914_231,
    "tokenizer/vocab.json": 2_776_833,
    "tokenizer/merges.txt": 1_671_853,
    "tokenizer/tokenizer_config.json": 12_487,
}
MAX_CONTEXT_BYTES = 128
_PROMPT_TOKEN_MARGIN = 64
_AUDIO_TOKENS_PER_SECOND = 14.0
_KV_BYTES_PER_TOKEN = 28 * 2 * 8 * 128 * 4


@dataclass(frozen=True)
class OnnxResult:
    text: str
    language: str = ""
    time_stamps: None = None
    warnings: tuple[str, ...] = ()
    output_token_count: int = 0


def resolve_snapshot(*, local_files_only: bool = False, cache_dir: str | None = None) -> Path:
    """Resolve/download only pinned model assets, without executing remote code."""
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(
        repo_id=ONNX_MODEL_ID, revision=ONNX_REVISION,
        allow_patterns=list(MODEL_FILES), local_files_only=local_files_only,
        cache_dir=cache_dir, max_workers=2,
    ))


def validate_snapshot(model_path: str | Path) -> Path:
    path = Path(model_path).expanduser().resolve()
    missing = [name for name in MODEL_FILES if not (path / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Incomplete CPU ONNX snapshot: {', '.join(missing)}")
    invalid = [name for name, size in MODEL_FILES.items() if (path / name).stat().st_size != size]
    if invalid:
        raise ValueError(f"CPU ONNX artifact size does not match the pinned revision: {', '.join(invalid)}")
    return path


class QwenOnnxBackend:
    """Serialized sherpa-onnx recognizer with bounded CPU KV/input budgets.

    The pinned decoder's cache sequence dimension is dynamic. A 1024-token
    cache uses approximately 224MiB of FP32 KV for its 28 layers, 8 KV heads
    and head dimension 128. ONNX sessions/workspaces add to the model footprint;
    this estimate is not a process RSS guarantee.
    """

    def __init__(
        self, recognizer: Any, *, model_path: str | Path,
        cpu_threads: int = 4, max_new_tokens: int = 256,
        max_total_len: int = 1024,
        cpu_memory_profile: str = "standard",
    ) -> None:
        if isinstance(cpu_threads, bool) or not isinstance(cpu_threads, int) or not 1 <= cpu_threads <= 32:
            raise ValueError("cpu_threads must be an integer between 1 and 32")
        self.safe_chunk_seconds = self.chunk_limit(max_total_len, max_new_tokens)
        if cpu_memory_profile not in {"standard", "release-arena"}:
            raise ValueError("cpu_memory_profile must be standard or release-arena")
        self._recognizer = recognizer
        self._lock = threading.RLock()
        self.model_path = str(model_path)
        self.cpu_threads = cpu_threads
        self.max_new_tokens = max_new_tokens
        self.max_total_len = max_total_len
        self.cpu_memory_profile = cpu_memory_profile
        self._session_config_dir: tempfile.TemporaryDirectory | None = None
        self._last_tokens = 0
        self._budget_near_limit = False
        self._warnings: tuple[str, ...] = ()

    @staticmethod
    def chunk_limit(
        max_total_len: int = 1024,
        max_new_tokens: int = 256,
        context_bytes: int = MAX_CONTEXT_BYTES,
    ) -> float:
        """Return a conservative audio cap without importing an ML runtime.

        Reserve generation, 64 prompt tokens, and at most one fallback token
        per UTF-8 context byte. The encoder contributes about 13 tokens/s;
        use 14 plus the prompt margin. The default reserves all supported
        context so an engine can choose its decoder cap before model loading.
        Callers with an actual context can pass its encoded length. The cap
        does not establish the transcript's EOS status or a process RSS limit.
        """
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or not 32 <= max_new_tokens <= 384:
            raise ValueError("CPU ONNX max_new_tokens must be between 32 and 384; use bounded audio chunks")
        if isinstance(max_total_len, bool) or not isinstance(max_total_len, int) or not 512 <= max_total_len <= 1024:
            raise ValueError("CPU ONNX max_total_len must be between 512 and 1024")
        if isinstance(context_bytes, bool) or not isinstance(context_bytes, int) or not 0 <= context_bytes <= MAX_CONTEXT_BYTES:
            raise ValueError(f"CPU ONNX context_bytes must be between 0 and {MAX_CONTEXT_BYTES}")
        remaining = max_total_len - max_new_tokens - context_bytes - _PROMPT_TOKEN_MARGIN
        seconds = min(30.0, max(0.0, remaining / _AUDIO_TOKENS_PER_SECOND))
        if seconds < 2:
            raise ValueError("CPU ONNX KV capacity leaves insufficient room for audio")
        return seconds

    @classmethod
    def from_pretrained(
        cls, model_id: str = ONNX_MODEL_ID, *, cpu_threads: int = 4,
        max_new_tokens: int = 256, max_total_len: int = 1024,
        cpu_memory_profile: str = "standard",
        local_files_only: bool = False, cache_dir: str | None = None,
        model_path: str | Path | None = None,
    ) -> "QwenOnnxBackend":
        if model_id != ONNX_MODEL_ID:
            raise ValueError("Only the pinned CPU Qwen ONNX model is supported")
        # Validate budgets before importing native sessions or downloading.
        backend = cls(None, model_path=model_path or "", cpu_threads=cpu_threads,
                      max_new_tokens=max_new_tokens, max_total_len=max_total_len,
                      cpu_memory_profile=cpu_memory_profile)
        snapshot = validate_snapshot(model_path or resolve_snapshot(local_files_only=local_files_only, cache_dir=cache_dir))
        try:
            import sherpa_onnx
        except ImportError as error:
            raise RuntimeError("CPU ONNX requires sherpa-onnx==1.13.8 in the selected environment") from error
        try:
            provider = "cpu"
            if cpu_memory_profile == "release-arena":
                backend._session_config_dir = tempfile.TemporaryDirectory(prefix="stt-onnx-session-")
                config_path = Path(backend._session_config_dir.name) / "session.conf"
                config_path.write_text("EnableCpuMemArena=0\nEnableMemPattern=0\n", encoding="utf-8")
                config_path.chmod(0o600)
                # Sherpa's documented provider[:config_path] syntax keeps
                # these options local to its three ONNX sessions. No global
                # environment variables or other ORT runtimes are changed.
                provider = f"cpu:{config_path}"
            backend._recognizer = sherpa_onnx.OfflineRecognizer.from_qwen3_asr(
                conv_frontend=str(snapshot / "conv_frontend.onnx"),
                encoder=str(snapshot / "encoder.int8.onnx"),
                decoder=str(snapshot / "decoder.int8.onnx"),
                tokenizer=str(snapshot / "tokenizer"),
                provider=provider, num_threads=cpu_threads,
                sample_rate=16000, feature_dim=128, decoding_method="greedy_search",
                max_total_len=max_total_len, max_new_tokens=max_new_tokens,
                temperature=1e-6, top_p=0.8, seed=42, debug=False,
            )
        except BaseException:
            backend.close()
            raise
        backend.model_path = str(snapshot)
        return backend

    def transcribe(
        self, audio: Any, *, language: str | None = None, context: str = "",
        return_time_stamps: bool = False,
    ) -> OnnxResult:
        from language import valid_language
        if language and not valid_language(language):
            raise ValueError("Expected a model-supported language name")
        if not isinstance(context, str) or "\x00" in context or len(context.encode("utf-8")) > MAX_CONTEXT_BYTES:
            raise ValueError(f"CPU ONNX context must be UTF-8 text of at most {MAX_CONTEXT_BYTES} bytes")
        import numpy as np

        if isinstance(audio, tuple):
            if len(audio) != 2 or audio[1] != 16000:
                raise ValueError("CPU ONNX audio tuple must contain 16000 Hz samples")
            audio = audio[0]
        samples = np.asarray(audio)
        if samples.ndim != 1 or samples.dtype != np.float32:
            raise ValueError("CPU ONNX expects mono float32 PCM at 16000 Hz")
        if not np.isfinite(samples).all() or np.abs(samples).max(initial=0) > 1:
            raise ValueError("CPU ONNX PCM must be finite within [-1, 1]; no automatic gain changes")
        actual_chunk_limit = self.chunk_limit(self.max_total_len, self.max_new_tokens, len(context.encode("utf-8")))
        if len(samples) / 16000 > actual_chunk_limit + 1e-6:
            raise ValueError(f"CPU ONNX audio exceeds the {actual_chunk_limit:.2f}s bounded chunk limit")
        warnings = []
        if return_time_stamps:
            warnings.append("CPU ONNX recognition does not provide forced-aligned subtitle timestamps; text is preserved.")
        with self._lock:
            if self._recognizer is None:
                raise RuntimeError("CPU ONNX recognizer is not loaded")
            self._last_tokens = 0
            self._budget_near_limit = False
            if samples.size == 0 or not np.any(samples):
                self._warnings = tuple(warnings)
                return OnnxResult("", language or "", warnings=self._warnings)
            stream = self._recognizer.create_stream()
            if language:
                stream.set_option("language", language)
            if context:
                # sherpa formats comma-separated phrases into its system role.
                # Use only the vocabulary hints supplied with this job.
                stream.set_option("hotwords", context)
            stream.set_option("max_new_tokens", str(self.max_new_tokens))
            stream.set_option("max_total_len", str(self.max_total_len))
            stream.accept_waveform(16000, np.ascontiguousarray(samples))
            self._recognizer.decode_stream(stream)
            result = stream.result
            self._last_tokens = len(getattr(result, "tokens", []) or [])
            # Upstream strips at most 16 scaffold tokens and exposes no EOS
            # reason. This conservative near-limit flag is not proof of truncation.
            self._budget_near_limit = self._last_tokens >= self.max_new_tokens - 16
            if self._budget_near_limit:
                warnings.append("CPU ONNX output is near its token budget; review for truncation or use a shorter audio chunk.")
            self._warnings = tuple(warnings)
            return OnnxResult(str(result.text), language or str(getattr(result, "lang", "") or ""),
                              warnings=self._warnings, output_token_count=self._last_tokens)

    def status(self) -> dict[str, Any]:
        # Monitoring must stay responsive while a CPU decode holds _lock.
        # These are lightweight scalar snapshots, not a synchronized per-call
        # transaction; termination/token fields describe the latest update.
        return {
            "backend": "qwen-onnx", "provider": "cpu", "device": "cpu",
            "model_id": ONNX_MODEL_ID, "model_revision": ONNX_REVISION,
            "loaded": self._recognizer is not None, "cpu_threads": self.cpu_threads,
            "cpu_memory_profile": self.cpu_memory_profile,
            "ort_cpu_memory_arena": self.cpu_memory_profile == "standard",
            "ort_memory_pattern": self.cpu_memory_profile == "standard",
            "precision": "INT8 encoder/decoder community export",
            "max_new_tokens": self.max_new_tokens, "max_total_len": self.max_total_len,
            "safe_chunk_seconds": self.safe_chunk_seconds,
            "max_context_bytes": MAX_CONTEXT_BYTES,
            "theoretical_kv_cache_mib": self.max_total_len * _KV_BYTES_PER_TOKEN / (1024 * 1024),
            "output_token_count": self._last_tokens,
            "token_budget_near_limit": self._budget_near_limit,
            "eos_termination_observable": False, "forced_alignment_available": False,
            "warnings": list(self._warnings),
        }

    @property
    def model_revision(self) -> str:
        return ONNX_REVISION

    def close(self) -> None:
        with self._lock:
            self._recognizer = None
            if self._session_config_dir is not None:
                self._session_config_dir.cleanup()
                self._session_config_dir = None
