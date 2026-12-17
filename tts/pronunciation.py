"""Match literal pronunciation aliases by language and resolve overlaps by length."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import unicodedata

POLICY_VERSION = 1


def _text(value, label, *, nonempty=False, prose=False):
    if not isinstance(value, str) or (nonempty and not value.strip()):
        raise ValueError(f"{label} must be {'a nonempty' if nonempty else 'a'} Unicode string")
    if any(unicodedata.category(c) in {"Cc", "Cf", "Cs"}
           and not (prose and c in "\n\r\t") for c in value):
        raise ValueError(f"{label} contains unsupported control characters")
    return value


def _word(char):
    return char == "_" or char.isalnum() or unicodedata.category(char).startswith("M")


@dataclass(frozen=True)
class _Rule:
    id: str
    language: str
    source: str
    replacement: str
    reason: str
    enabled: bool
    ignore_case: bool
    whole_words: bool


@dataclass(frozen=True)
class PronunciationPolicy:
    """Immutable parsed rules and the SHA-256 of the exact loaded JSON bytes."""
    rules: tuple[_Rule, ...]
    lexicon_sha256: str | None

    def apply(self, text: str, language: str) -> dict:
        _text(language, "language", nonempty=True)
        _text(text, "text", prose=True)
        candidates = []
        for rule in self.rules:
            if not rule.enabled or rule.language != language:
                continue
            flags = re.IGNORECASE if rule.ignore_case else 0
            for match in re.finditer(f"(?=({re.escape(rule.source)}))", text, flags):
                start, end = match.span(1)
                if rule.whole_words and (
                    start and _word(text[start - 1]) and _word(text[start])
                    or end < len(text) and _word(text[end - 1]) and _word(text[end])
                ):
                    continue
                candidates.append((start, end, rule))
        accepted = []
        for start, end, rule in sorted(candidates, key=lambda c: (-(c[1] - c[0]), c[0], c[2].id)):
            if not any(start < other_end and other_start < end for other_start, other_end, _ in accepted):
                accepted.append((start, end, rule))
        changes, pieces, cursor = [], [], 0
        for start, end, rule in sorted(accepted, key=lambda c: c[0]):
            pieces.extend((text[cursor:start], rule.replacement))
            changes.append({"source": text[start:end], "replacement": rule.replacement,
                            "start": start, "end": end, "reason": rule.reason})
            cursor = end
        pieces.append(text[cursor:])
        return {"source_text": text, "spoken_text": "".join(pieces), "changes": changes,
                "lexicon_sha256": self.lexicon_sha256, "policy_version": POLICY_VERSION}


def _unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field: {key}")
        result[key] = value
    return result


def load_pronunciation_policy(lexicon_path: str | Path | None = None) -> PronunciationPolicy:
    """Load the supplied policy or disable alias matching."""
    if lexicon_path is None:
        return PronunciationPolicy((), None)
    payload = Path(lexicon_path).read_bytes()
    document = json.loads(payload.decode("utf-8"), object_pairs_hook=_unique_fields)
    if (not isinstance(document, dict) or type(document.get("version")) is not int
            or document["version"] != POLICY_VERSION or not isinstance(document.get("rules"), list)):
        raise ValueError("Expected a version 1 pronunciation lexicon with a rules array")
    rules, ids, sources = [], set(), set()
    required = {"id", "language", "source", "replacement", "reason", "enabled"}
    for item in document["rules"]:
        if not isinstance(item, dict) or not required.issubset(item):
            raise ValueError("Pronunciation rules require id, language, source, replacement, reason and enabled")
        for field in ("id", "source", "replacement", "reason"):
            _text(item[field], f"rule {field}", nonempty=True)
        _text(item["language"], "language", nonempty=True)
        ignore_case = item.get("ignore_case", False)
        whole_words = item.get("whole_words", False)
        if any(type(v) is not bool for v in (item["enabled"], ignore_case, whole_words)):
            raise ValueError("Invalid pronunciation rule flags")
        source_key = (item["language"], item["source"].casefold() if ignore_case else item["source"])
        if item["id"] in ids or source_key in sources:
            raise ValueError("Duplicate or conflicting pronunciation rules")
        ids.add(item["id"])
        sources.add(source_key)
        rules.append(_Rule(**{field: item[field] for field in required},
                           ignore_case=ignore_case, whole_words=whole_words))
    return PronunciationPolicy(tuple(rules), hashlib.sha256(payload).hexdigest())


def apply_pronunciations(text: str, language: str, lexicon_path: str | Path | None = None) -> dict:
    """Apply a freshly loaded lexicon once; use a frozen policy for multi-step jobs."""
    return load_pronunciation_policy(lexicon_path).apply(text, language)
