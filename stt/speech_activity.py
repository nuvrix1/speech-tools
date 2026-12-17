"""Optional CPU speech filtering while preserving the original media timeline.

Filtering can discard false-negative speech, so callers should keep this mode
opt-in. PCM is never amplified or normalized. Separate retained spans remain
separate arrays: removing a pause must not compress subtitle timestamps.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Mapping

import numpy as np


def _nonnegative_integer(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


def _chunk_limit(sample_rate: int, max_duration: float) -> int:
    _nonnegative_integer("sample_rate", sample_rate)
    if sample_rate == 0:
        raise ValueError("sample_rate must be greater than zero")
    if not math.isfinite(max_duration) or not 0 < max_duration <= 30:
        raise ValueError("max_duration must be finite and between 0 and 30 seconds")
    max_samples = math.floor(sample_rate * max_duration)
    if max_samples == 0:
        raise ValueError("max_duration must allow at least one audio sample")
    return max_samples


def build_speech_spans(
    timestamps: Iterable[Mapping[str, int]],
    sample_count: int,
    *,
    sample_rate: int = 16000,
    max_duration: float = 30.0,
    min_silence_ms: int = 500,
    speech_pad_ms: int = 300,
) -> tuple[tuple[int, int], ...]:
    """Pad/merge raw sample intervals, then split them without duplication.

    Short pauses remain inside an utterance. Padding is clipped to the input,
    overlapping padded spans are united, and every final span is at most
    ``max_duration`` seconds. Inputs are sample indices without VAD padding.
    Gaps between the returned spans represent intentionally filtered audio.
    """
    _nonnegative_integer("sample_count", sample_count)
    _nonnegative_integer("min_silence_ms", min_silence_ms)
    _nonnegative_integer("speech_pad_ms", speech_pad_ms)
    max_samples = _chunk_limit(sample_rate, max_duration)
    min_gap = round(sample_rate * min_silence_ms / 1000)
    padding = round(sample_rate * speech_pad_ms / 1000)

    raw: list[tuple[int, int]] = []
    for timestamp in timestamps:
        try:
            start, end = timestamp["start"], timestamp["end"]
        except (KeyError, TypeError) as exc:
            raise ValueError("Each VAD timestamp must contain start and end sample indices") from exc
        _nonnegative_integer("timestamp start", start)
        _nonnegative_integer("timestamp end", end)
        if start > end or end > sample_count:
            raise ValueError("VAD timestamps must be ordered within the original audio")
        if start != end:
            raw.append((int(start), int(end)))

    # Sorting handles detector outputs and externally supplied spans uniformly.
    # Unite raw intervals before padding so short pauses receive full context.
    utterances: list[tuple[int, int]] = []
    for start, end in sorted(raw):
        if utterances and start - utterances[-1][1] <= min_gap:
            previous_start, previous_end = utterances[-1]
            utterances[-1] = (previous_start, max(previous_end, end))
        else:
            utterances.append((start, end))

    padded: list[tuple[int, int]] = []
    for start, end in utterances:
        start, end = max(0, start - padding), min(sample_count, end + padding)
        if padded and start <= padded[-1][1]:
            padded[-1] = (padded[-1][0], max(padded[-1][1], end))
        else:
            padded.append((start, end))

    spans: list[tuple[int, int]] = []
    for start, end in padded:
        while start < end:
            cut = min(start + max_samples, end)
            spans.append((start, cut))
            start = cut
    return tuple(spans)


def _detect_speech(
    audio: np.ndarray,
    *,
    threshold: float,
    min_silence_ms: int,
    max_duration: float,
) -> list[dict[str, int]]:
    # faster-whisper ships this small ONNX asset and explicitly uses the CPU
    # provider. Importing its VAD API loads no Whisper weights or CUDA model.
    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps
    except ImportError as exc:
        raise RuntimeError("Silero speech filtering requires faster-whisper and onnxruntime") from exc

    options = VadOptions(
        threshold=threshold,
        min_speech_duration_ms=0,
        max_speech_duration_s=max_duration,
        min_silence_duration_ms=min_silence_ms,
        speech_pad_ms=0,  # Our pure helper applies context exactly once.
    )
    return get_speech_timestamps(audio, vad_options=options, sampling_rate=16000)


def iter_speech_chunks(
    audio: np.ndarray,
    offset: float = 0.0,
    max_duration: float = 30.0,
    *,
    sample_rate: int = 16000,
    threshold: float = 0.35,
    min_silence_ms: int = 500,
    speech_pad_ms: int = 300,
    quiet_fallback_dbfs: float | None = -50.0,
) -> Iterator[tuple[np.ndarray, float]]:
    """Yield opt-in VAD slices and absolute seconds from a decoded PCM chunk.

    No gain changes, concatenation, duplicated padding, or CUDA calls occur.
    Silence/non-speech may yield no arrays. Nonzero chunks with RMS at or below
    ``quiet_fallback_dbfs`` bypass the detector and retain every sample to
    protect soft speech, including partially detected utterances. Set that
    option to ``None`` for strict VAD filtering. This guard cannot guarantee
    speech recall in louder chunks; filtering should remain opt-in.
    """
    _chunk_limit(sample_rate, max_duration)
    _nonnegative_integer("min_silence_ms", min_silence_ms)
    _nonnegative_integer("speech_pad_ms", speech_pad_ms)
    if sample_rate != 16000:
        raise ValueError("Silero speech filtering requires 16000 Hz decoded audio")
    if not math.isfinite(offset) or offset < 0:
        raise ValueError("offset must be finite and nonnegative")
    if not math.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError("threshold must be between 0 and 1")
    if quiet_fallback_dbfs is not None and (
        not math.isfinite(quiet_fallback_dbfs) or quiet_fallback_dbfs > 0
    ):
        raise ValueError("quiet_fallback_dbfs must be finite and at most 0, or None")

    samples = np.asarray(audio)
    if samples.ndim != 1 or samples.dtype != np.float32:
        raise ValueError("audio must be a mono float32 PCM array")
    if not np.isfinite(samples).all():
        raise ValueError("audio must contain only finite PCM samples")
    if samples.size == 0 or not np.any(samples):
        return

    retain_quiet = False
    if quiet_fallback_dbfs is not None:
        squared = np.square(samples, dtype=np.float64)
        rms = math.sqrt(float(np.mean(squared)))
        retain_quiet = rms <= 10 ** (quiet_fallback_dbfs / 20)
    if retain_quiet:
        timestamps = [{"start": 0, "end": samples.size}]
    else:
        timestamps = _detect_speech(
            samples,
            threshold=threshold,
            min_silence_ms=min_silence_ms,
            max_duration=max_duration,
        )

    spans = build_speech_spans(
        timestamps,
        samples.size,
        sample_rate=sample_rate,
        max_duration=max_duration,
        min_silence_ms=min_silence_ms,
        speech_pad_ms=speech_pad_ms,
    )
    for start, end in spans:
        yield samples[start:end].copy(), offset + start / sample_rate
