"""Map aligned tokens to original transcript characters with bounded indexing.

Each transcription builds at most two normalized views. Matching keeps original
character coordinates, including Unicode expansions, and never normalizes the
text that appears in subtitles. No inference dependencies are imported.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
import re
from typing import Callable, Iterable, TypeVar
import unicodedata


_SENTENCE_END_RE = re.compile(r"[\u3002\uff01\uff1f\u061f\u0964.!?][\"'\u201d\u2019\uff09)]*\s*$")


def _canonical_piece(character: str) -> str:
    folded = unicodedata.normalize("NFKC", character).casefold()
    return "".join(c for c in folded if unicodedata.category(c)[0] in {"L", "N"})


class TranscriptIndex:
    """Reusable original-coordinate maps for one immutable transcript."""

    def __init__(self, text: str) -> None:
        self.text = text
        self._folded: tuple[str, list[int]] | None = None
        self._canonical: tuple[str, list[int]] | None = None

    def _view(self, canonical: bool) -> tuple[str, list[int]]:
        cached = self._canonical if canonical else self._folded
        if cached is None:
            normalize = _canonical_piece if canonical else str.casefold
            pieces, positions = [], []
            for position, character in enumerate(self.text):
                piece = normalize(character)
                pieces.append(piece)
                positions.extend([position] * len(piece))
            cached = "".join(pieces), positions
            if canonical:
                self._canonical = cached
            else:
                self._folded = cached
        return cached

    def _search(self, token: str, start: int, canonical: bool) -> tuple[int, int] | None:
        needle = "".join(_canonical_piece(character) for character in token) if canonical else token.casefold()
        if not needle:
            return None
        value, positions = self._view(canonical)
        index = value.find(needle, bisect_left(positions, start))
        if index < 0:
            return None
        return positions[index], positions[index + len(needle) - 1] + 1

    def find_token(self, token: str, start: int = 0) -> tuple[int, int] | None:
        """Choose the first equivalent occurrence at/after an original offset.

        Keep the established exact-first tie policy and punctuation-insensitive
        fallback. Tokens inside larger words are deliberately still permitted;
        changing linguistic boundary policy would require separate validation.
        """
        if not token:
            return None
        start = max(0, start)
        index = self.text.find(token, start)
        match = (index, index + len(token)) if index >= 0 else None
        # An exact match at the cursor cannot have an earlier equivalent match.
        if match is not None and match[0] == start:
            return match
        for canonical in (False, True):
            candidate = self._search(token, start, canonical)
            if candidate is not None and (match is None or candidate[0] < match[0]):
                match = candidate
            if match is not None and match[0] == start:
                break
        return match


def find_token(text: str, token: str, start: int) -> tuple[int, int] | None:
    """One-off compatible lookup; use TranscriptIndex for repeated lookups."""
    return TranscriptIndex(text).find_token(token, start)


def timed_text_units(text: str, timestamps: Iterable[object]) -> list[tuple[float, float, str]]:
    items = [item for item in timestamps if any(c.isalnum() for c in str(getattr(item, "text", "")))]
    if not items:
        return []
    index = TranscriptIndex(text)
    matches: list[tuple[object, int, int]] = []
    cursor = 0
    for item in items:
        token = str(getattr(item, "text", ""))
        match = index.find_token(token, cursor)
        if match is None:
            # A coarser cue retains punctuation and unaligned words accurately.
            return [(
                float(getattr(items[0], "start_time", 0.0)),
                float(getattr(items[-1], "end_time", 0.0)),
                text,
            )] if text.strip() else []
        start, end = match
        matches.append((item, start, end))
        cursor = end

    units = []
    cursor = 0
    for position, (item, _start, _end) in enumerate(matches):
        next_start = matches[position + 1][1] if position + 1 < len(matches) else len(text)
        units.append((float(getattr(item, "start_time", 0.0)),
                      float(getattr(item, "end_time", 0.0)), text[cursor:next_start]))
        cursor = next_start
    return units


@dataclass(frozen=True)
class AlignedSegment:
    start: float
    end: float
    text: str


_SegmentT = TypeVar("_SegmentT")


def build_segments(
    text: str, timestamps: Iterable[object], *,
    segment_factory: Callable[[float, float, str], _SegmentT] = AlignedSegment,
) -> tuple[_SegmentT, ...]:
    """Group complete alignment units using the established subtitle limits."""
    units = timed_text_units(text, timestamps)
    segments, group = [], []
    group_text = ""

    def flush() -> None:
        nonlocal group_text
        if group:
            segment_text = group_text.strip()
            if segment_text:
                segments.append(segment_factory(group[0][0], group[-1][1], segment_text))
            group.clear()
            group_text = ""

    for unit in units:
        if group and unit[0] - group[-1][1] >= 1.2:
            flush()
        # A single oversized word keeps its real timing; do not invent splits.
        if group and (unit[1] - group[0][0] > 6.0 or len((group_text + unit[2]).strip()) > 42):
            flush()
        group.append(unit)
        group_text += unit[2]
        duration = group[-1][1] - group[0][0]
        current = group_text.strip()
        if ((duration >= 1.0 and _SENTENCE_END_RE.search(current))
                or duration >= 6.0 or len(current) >= 42):
            flush()
    flush()
    return tuple(segments)
