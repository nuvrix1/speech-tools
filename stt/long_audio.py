"""Experimental context windows with exact ownership on an audio timeline.

Window overlap supplies recognition context. Only aligned units owned by the
core interval enter the transcript. Independent ASR/alignment can still drift
at boundaries, so this helper does not guarantee duplicate-free recognition.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Any, Iterable, Iterator

import numpy as np


@dataclass(frozen=True)
class TimedUnit:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class ContextWindow:
    audio: np.ndarray
    offset: float
    owned_start: float
    owned_end: float
    is_last: bool
    sample_rate: int = 16000

    @property
    def owned_audio(self) -> np.ndarray:
        first = round((self.owned_start - self.offset) * self.sample_rate)
        last = round((self.owned_end - self.offset) * self.sample_rate)
        return self.audio[first:last]


def _sample_rate(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError("sample_rate must be a positive integer")
    return int(value)


def _seconds(value: Any, name: str, *, zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite number")
    number = float(value)
    if not math.isfinite(number) or (number < 0 if zero else number <= 0):
        raise ValueError(f"{name} must be finite and {'nonnegative' if zero else 'positive'}")
    return number


def core_chunk_seconds(window_seconds: float, overlap_seconds: float = 0.5, sample_rate: int = 16000) -> float:
    """Reserve context on both sides while retaining the configured window cap."""
    rate = _sample_rate(sample_rate)
    maximum = math.floor(_seconds(window_seconds, "window_seconds") * rate)
    context = math.floor(_seconds(overlap_seconds, "overlap_seconds", zero=True) * rate)
    core = maximum - 2 * context
    if core < 1:
        raise ValueError("window_seconds must leave at least one core audio sample after overlap")
    return core / rate


def iter_context_windows(
    source_chunks: Iterable[tuple[np.ndarray, float]], overlap_seconds: float = 0.5,
    sample_rate: int = 16000,
) -> Iterator[ContextWindow]:
    """Pad contiguous core chunks with unchanged neighbouring PCM samples.

    Lookahead covers only the requested right context plus at most one source
    chunk. A source may start at a nonzero absolute sample offset, but its
    chunks must be contiguous, nonempty mono arrays of one dtype. Close this
    iterator after early termination; it closes the source decoder in finally.
    """
    stream = iter(source_chunks)
    try:
        rate = _sample_rate(sample_rate)
        overlap = math.floor(_seconds(overlap_seconds, "overlap_seconds", zero=True) * rate)
        waiting: deque[tuple[np.ndarray, int]] = deque()
        expected_start = None
        dtype = None
        exhausted = False
        buffered_samples = 0

        def read_chunk() -> bool:
            nonlocal expected_start, dtype, exhausted, buffered_samples
            try:
                item = next(stream)
            except StopIteration:
                exhausted = True
                return False
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise ValueError("source chunks must contain (mono audio, absolute offset)")
            audio, raw_offset = item
            samples = np.asarray(audio)
            if (samples.ndim != 1 or samples.size == 0 or not np.issubdtype(samples.dtype, np.number)
                    or np.issubdtype(samples.dtype, np.complexfloating) or not np.isfinite(samples).all()):
                raise ValueError("source chunks must contain finite nonempty mono PCM")
            offset = _seconds(raw_offset, "chunk offset", zero=True)
            start = round(offset * rate)
            if not math.isclose(offset, start / rate, rel_tol=0.0, abs_tol=1e-9):
                raise ValueError("chunk offsets must lie on the sample timeline")
            if expected_start is not None and start != expected_start:
                raise ValueError("context windows require contiguous source chunks; disable speech filtering")
            if dtype is not None and samples.dtype != dtype:
                raise ValueError("source chunks must use one PCM dtype")
            dtype = samples.dtype
            expected_start = start + samples.size
            # The next read may reuse and overwrite the decoder's buffer.
            # Retain only owned PCM while lookahead is pending.
            waiting.append((samples.copy(), start))
            buffered_samples += samples.size
            return True

        if not read_chunk():
            raise ValueError("source chunks contain no audio samples")
        left_context = np.empty(0, dtype=dtype)
        while waiting:
            # Always peek once to determine EOF, even with zero overlap.
            while not exhausted and (len(waiting) == 1 or buffered_samples - len(waiting[0][0]) < overlap):
                read_chunk()
            current, start = waiting[0]
            pieces = []
            remaining = overlap
            for future, _ in list(waiting)[1:]:
                if remaining <= 0:
                    break
                piece = future[:remaining]
                pieces.append(piece)
                remaining -= len(piece)
            padded = np.concatenate([left_context, current, *pieces])
            yield ContextWindow(
                audio=padded, offset=(start - len(left_context)) / rate,
                owned_start=start / rate, owned_end=(start + len(current)) / rate,
                is_last=exhausted and len(waiting) == 1, sample_rate=rate,
            )
            # Own the history: it must survive mutable/reused source buffers.
            if overlap:
                left_context = np.concatenate([left_context, current])[-overlap:].copy()
            waiting.popleft()
            buffered_samples -= len(current)
    finally:
        close = getattr(stream, "close", None)
        if callable(close):
            close()
        if stream is not source_chunks:
            close_source = getattr(source_chunks, "close", None)
            if callable(close_source):
                close_source()


def select_owned_units(
    units: Iterable[Any], start: float, end: float, *, last: bool = False,
) -> tuple[TimedUnit, ...]:
    """Keep complete aligned units by midpoint in the half-open core interval.

    Units are absolute spans in transcript order. Zero-duration aligner records
    are retained when owned; downstream subtitle grouping repairs cue duration.
    Spans are not clipped and text is preserved exactly. The final interval may
    own an aligned zero-duration unit exactly at the recording's end.
    """
    start = _seconds(start, "ownership start", zero=True)
    end = _seconds(end, "ownership end", zero=True)
    if end <= start:
        raise ValueError("ownership end must be later than its start")
    selected = []
    previous_midpoint = -math.inf
    for unit in units:
        try:
            if isinstance(unit.start, bool) or isinstance(unit.end, bool):
                raise ValueError("Boolean values are not aligned timestamps")
            first, last_time = float(unit.start), float(unit.end)
            text = unit.text
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError("aligned units require numeric start/end and string text") from exc
        if (not math.isfinite(first) or not math.isfinite(last_time) or first < 0
                or last_time < first or not isinstance(text, str)):
            raise ValueError("aligned units require finite nonnegative ordered intervals and string text")
        midpoint = first + (last_time - first) / 2
        if midpoint < previous_midpoint:
            raise ValueError("aligned unit midpoints must follow transcript order")
        previous_midpoint = midpoint
        if start <= midpoint < end or (last and midpoint == end):
            selected.append(TimedUnit(first, last_time, text))
    return tuple(selected)
