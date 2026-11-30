"""Deterministic text normalization shared by training and inference."""

from __future__ import annotations

import html
import re
import unicodedata


_WHITESPACE_RE = re.compile(r"\s+")
_NON_WORD_RE = re.compile(r"[\W_]+", flags=re.UNICODE)


def normalize_email_text(value: object) -> str:
    """Normalize text without removing meaningful email vocabulary.

    The function is deliberately conservative: it decodes HTML character
    references, applies Unicode compatibility normalization, removes invisible
    formatting controls, and collapses whitespace. It does not strip HTML tags,
    URLs, punctuation, or headers because those can carry phishing signal.
    """
    text = "" if value is None else str(value)
    text = html.unescape(text)
    text = unicodedata.normalize("NFKC", text)
    text = "".join(
        character
        for character in text
        if unicodedata.category(character) != "Cf"
    )
    return _WHITESPACE_RE.sub(" ", text).strip()


def preprocess_for_tfidf(value: object) -> str:
    """Apply normalization plus the baseline's lowercase/accent behavior."""
    normalized = normalize_email_text(value).lower()
    decomposed = unicodedata.normalize("NFKD", normalized)
    return "".join(
        character
        for character in decomposed
        if unicodedata.category(character) != "Mn"
    )


def near_duplicate_key(value: object) -> str:
    """Return a conservative key for grouping formatting-only variants."""
    normalized = normalize_email_text(value).casefold()
    compact = _NON_WORD_RE.sub("", normalized)
    return compact or normalized
