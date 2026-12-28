"""Text normalisation, tokenisation and hashing helpers."""
from __future__ import annotations

import hashlib
import re
from collections import Counter

_WS_RE = re.compile(r"[ \t\u00a0]+")
_MULTI_NL_RE = re.compile(r"\n{3,}")
_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+(?:[.\-_/][a-zA-Z0-9]+)*")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")

STOPWORDS: frozenset[str] = frozenset(
    """
    a an and are as at be been being between both but by can could did do does
    doing for from had has have having how if in into is it its itself may might
    more most no nor not of off on once only or other our out over own same shall
    should so some such than that the their them then there these they this those
    through to too under until up very was we were what when where which while who
    whom why will with would you your
    """.split()
)


def normalize_whitespace(text: str) -> str:
    # Drop lone UTF-16 surrogates and other unencodable code points produced by
    # some malformed PDFs; otherwise they break SQLite's UTF-8 binding.
    text = text.encode("utf-8", "ignore").decode("utf-8", "ignore")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _WS_RE.sub(" ", text)
    text = _MULTI_NL_RE.sub("\n\n", text)
    return text.strip()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def word_count(text: str) -> int:
    return len(text.split())


def estimate_tokens(text: str) -> int:
    """Rough token estimate ~1.3 tokens per whitespace-delimited word."""
    if not text:
        return 0
    return int(len(text.split()) * 1.3) + 1


def tokenize(text: str, *, remove_stopwords: bool = True) -> list[str]:
    tokens = [m.group(0).lower() for m in _TOKEN_RE.finditer(text)]
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 1]
    return tokens


def token_counter(text: str, *, remove_stopwords: bool = True) -> Counter[str]:
    return Counter(tokenize(text, remove_stopwords=remove_stopwords))


def split_sentences(text: str) -> list[str]:
    text = normalize_whitespace(text)
    if not text:
        return []
    parts = _SENTENCE_RE.split(text)
    return [p.strip() for p in parts if p.strip()]


def truncate_words(text: str, max_words: int) -> str:
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words]) + " …"
