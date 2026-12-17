"""Shared UTF-8 transcript and subtitle exports, without model dependencies."""

from __future__ import annotations

import math
import os
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Iterable, Protocol


MEDIA_EXTENSIONS = frozenset({
    ".aac", ".aif", ".aiff", ".avi", ".flac", ".m4a", ".m4v", ".mka",
    ".mkv", ".mov", ".mp3", ".mp4", ".mpeg", ".mpg", ".ogg", ".opus",
    ".wav", ".webm", ".wma", ".wmv",
})


class SegmentLike(Protocol):
    start: float
    end: float
    text: str


class TranscriptionLike(Protocol):
    language: str
    text: str
    segments: Iterable[SegmentLike]


def _milliseconds(seconds: float) -> int:
    value = float(seconds)
    if not math.isfinite(value):
        raise ValueError("Subtitle timestamps must be finite.")
    return int((Decimal(str(max(0.0, value))) * 1000).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def format_timestamp(seconds: float) -> str:
    """Round to milliseconds before carrying into seconds, minutes and hours."""
    hours, remainder = divmod(_milliseconds(seconds), 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def render_srt(segments: Iterable[SegmentLike]) -> str | None:
    """Return usable subtitles, or None when there are no nonempty cues."""
    cues = []
    for segment in segments:
        # A blank line inside a cue terminates it in the SRT format.
        text = "\n".join(line.strip() for line in str(segment.text).splitlines() if line.strip())
        if not text:
            continue
        start = _milliseconds(segment.start)
        end = _milliseconds(segment.end)
        if float(segment.start) < 0 or end <= start:
            raise ValueError("Subtitle intervals require a nonnegative start and a later end.")
        cues.append(f"{len(cues) + 1}\n{format_timestamp(segment.start)} --> {format_timestamp(segment.end)}\n{text}\n")
    return "\n".join(cues) + "\n" if cues else None


def render_transcript(
    result: TranscriptionLike,
    *,
    source_name: str | None = None,
    timestamps: bool = True,
    elapsed_seconds: float | None = None,
) -> str:
    lines = []
    if source_name:
        lines.append(f"Source: {source_name}")
    lines.append(f"Language: {result.language}")
    duration = getattr(result, "duration_seconds", None)
    if duration is not None:
        lines.append(f"Duration: {duration:.2f} s")
    lines.extend(["-" * 50, "Transcript", str(result.text).strip()])
    lines.extend(f"Review: {warning}" for warning in getattr(result, "warnings", ()))
    segments = [segment for segment in result.segments if str(segment.text).strip()] if timestamps else []
    if segments:
        lines.extend(["-" * 50, "Timed transcript"])
        lines.extend(f"[{segment.start:.2f}s -> {segment.end:.2f}s] {segment.text.strip()}" for segment in segments)
    elif timestamps:
        lines.append("No subtitle timestamps available.")
    return "\n".join(lines) + "\n"


def write_transcription_outputs(
    result: TranscriptionLike,
    directory: str | Path,
    stem: str,
    *,
    source_name: str | None = None,
    timestamps: bool = True,
    elapsed_seconds: float | None = None,
) -> tuple[Path, Path | None]:
    """Create an unused TXT/SRT name pair, reserving files exclusively.

    If either extension already exists, append _2, _3, etc. An absent subtitle
    never produces an empty SRT file. Exclusive creation protects concurrent
    requests from overwriting files between the existence check and the write.
    """
    directory = Path(directory)
    if not stem or Path(stem).name != stem or stem in {".", ".."}:
        raise ValueError("Invalid output filename.")
    txt_content = render_transcript(result, source_name=source_name, timestamps=timestamps, elapsed_seconds=elapsed_seconds)
    srt_content = render_srt(result.segments) if timestamps else None
    suffix = 1
    while True:
        name = stem if suffix == 1 else f"{stem}_{suffix}"
        txt_path, srt_path = directory / f"{name}.txt", directory / f"{name}.srt"
        if txt_path.exists() or srt_path.exists():
            suffix += 1
            continue
        created = []
        try:
            for path, content in ((txt_path, txt_content), (srt_path, srt_content)):
                if content is None:
                    continue
                descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                created.append(path)
                with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as output:
                    output.write(content)
            return txt_path, srt_path if srt_content is not None else None
        except FileExistsError:
            for path in created:
                path.unlink(missing_ok=True)
            suffix += 1
        except BaseException:
            for path in created:
                path.unlink(missing_ok=True)
            raise
