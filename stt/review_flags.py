"""Conservative transcript review notices that preserve recognized speech."""

from __future__ import annotations


import unicodedata
from language import uses_character_units

_APOSTROPHES = frozenset("'\u2019\u2018\u02bc\uff07")
_NUMERIC_CONNECTORS = frozenset(".,:/-")


def _metric(language: str, reference: str) -> str:
    return "cer" if uses_character_units(reference) else "wer"


def normalize_spoken_text(text: str, language: str = "auto") -> str:
    """Limited lexical equivalences, retaining numeric distinctions.

    This deliberately does not expand contractions or convert numbers, remove
    fillers, merge compounds, or interpret ambiguous abbreviations such as St.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    value = unicodedata.normalize("NFKC", text).casefold()
    characters = []
    for index, character in enumerate(value):
        previous = value[index - 1] if index else ""
        following = value[index + 1] if index + 1 < len(value) else ""
        numeric_connector = character in _NUMERIC_CONNECTORS and previous.isdecimal() and following.isdecimal()
        numeric_sign = character in {"-", "+"} and following.isdecimal()
        numeric_percent = character == "%" and previous.isdecimal()
        if character in _APOSTROPHES:
            continue
        if unicodedata.category(character).startswith("P") and not (numeric_connector or numeric_sign or numeric_percent):
            characters.append(" ")
        else:
            characters.append(character)
    words = "".join(characters).split()
    return " ".join(words)


def detect_repetitions(
    text: str, language: str = "auto", *, max_ngram: int = 6,
    min_repeats: int = 3, max_findings: int = 20,
) -> list[dict]:
    """Find bounded, nonoverlapping adjacent repeats; do not delete any text."""
    if max_ngram < 1 or min_repeats < 2 or max_findings < 1:
        raise ValueError("max_ngram/max_findings must be positive; min_repeats must be >= 2")
    metric = _metric(language, text)
    normalized = normalize_spoken_text(text, language)
    units = normalized.split() if metric == "wer" else list("".join(normalized.split()))
    findings, index = [], 0
    while index < len(units) and len(findings) < max_findings:
        best = None
        for size in range(1, min(max_ngram, (len(units) - index) // min_repeats) + 1):
            phrase = units[index:index + size]
            repeats = 1
            while units[index + repeats * size:index + (repeats + 1) * size] == phrase:
                repeats += 1
            if repeats >= min_repeats and (best is None or size * repeats > best[0] * best[1]):
                best = size, repeats, phrase
        if best is None:
            index += 1
            continue
        size, repeats, phrase = best
        end = index + size * repeats
        findings.append({"text": " ".join(phrase) if metric == "wer" else "".join(phrase),
                         "ngram_size": size, "repeats": repeats, "start_unit": index, "end_unit": end,
                         "unit": "word" if metric == "wer" else "character"})
        index = end
    return findings


def review_transcript(text: str, language_choice: str = "auto", detected_language: str = "") -> tuple[str, ...]:
    if not all(isinstance(value, str) for value in (text, language_choice, detected_language)):
        raise TypeError("text and language names must be strings")
    if text.strip():
        if detect_repetitions(text, language_choice, min_repeats=3, max_findings=1):
            return ("Check repeated phrases against the recording.",)
    return ()
