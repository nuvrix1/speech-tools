"""Shared validation and Unicode handling for recognition and scoring."""

from __future__ import annotations

import re
import unicodedata


def valid_language(value: object) -> bool:
    """Use the vocabulary of the selected recognition model."""
    return isinstance(value, str) and re.fullmatch(r"[a-zA-Z]{2,32}(?:[ -][a-zA-Z]{1,32})*", value) is not None


def language_hint(choice: str) -> str | None:
    if not valid_language(choice):
        raise ValueError("Use auto or a language supported by the selected model.")
    return None if choice.casefold() == "auto" else choice


def is_wide(character: str) -> bool:
    return unicodedata.east_asian_width(character) in {"W", "F"}


def uses_character_units(text: str) -> bool:
    return any(character.isalpha() and is_wide(character) for character in text)


def separator(left: str, right: str) -> str:
    if not left or not right or is_wide(left[-1]) or is_wide(right[0]):
        return ""
    return " "
