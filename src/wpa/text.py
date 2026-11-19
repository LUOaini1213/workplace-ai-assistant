"""Small text utilities shared by retrieval, memory and evaluation."""
from __future__ import annotations

import math
import re

# Words, and dotted version numbers kept whole ("2.8.3rc1", "1.13.0").
TOKEN = re.compile(r"[a-z0-9]+(?:\.[a-z0-9]+)*")
STOPWORDS = frozenset(
    "a an and are as at be been but by can could did do does for from had has have he her his how i if in into "
    "is it its me my of on or our she so than that the their them then there these they this to us was we were "
    "what when where which who whom why will with would you your".split())
# Numbers and versions ("2.9.0rc3"); an ordinal suffix is dropped ("21st" -> "21").
NUMBER = re.compile(r"(?<![\w.])(\d+(?:\.\d+)*(?:rc\d+|b\d+)?)(?:st|nd|rd|th)?(?![\w])")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[(\"'])")


def tokenize(text: str) -> list[str]:
    """Lower-case word tokens without stop words; dotted versions stay one token."""
    return [t for t in TOKEN.findall(text.lower()) if t not in STOPWORDS]


def words(text: str) -> list[str]:
    return text.split()


def word_count(text: str) -> int:
    return len(text.split())


def truncate_words(text: str, n: int) -> str:
    parts = text.split()
    return " ".join(parts[:n]) + (" ..." if len(parts) > n else "")


def sentences(text: str) -> list[str]:
    return [s.strip() for s in SENTENCE_END.split(text.strip()) if s.strip()]


def numbers(text: str) -> set[str]:
    """Numeric literals and version strings, with a trailing '.0' run kept as written."""
    return set(NUMBER.findall(text))


def approx_tokens(text: str) -> int:
    """Rough token estimate used only for context budgeting: one token per 4 characters, rounded up."""
    return math.ceil(len(text) / 4)
