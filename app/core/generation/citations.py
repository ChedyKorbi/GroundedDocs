"""Citation parsing from grounded answer text.

Supports `[1]`, `[2, 3]`, and `[1,3]` bracket forms, plus the `【1】` style that
gpt-oss models fall back to. Pure functions for unit testing.
"""

from __future__ import annotations

import re

_CITATION_RE = re.compile(r"\[(\d{1,3}(?:\s*,\s*\d{1,3})*)\]")
_ALT_BRACKETS_RE = re.compile(r"【\s*(\d{1,3}(?:\s*,\s*\d{1,3})*)[^】]*】")
_TRAILING_CITATION_RE = re.compile(r"([.!?])((?:[ \t]*\[\d{1,3}(?:\s*,\s*\d{1,3})*\])+)")
_SENTENCE_BREAK_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9À-ÖØ-Þ\"'(])|\s*\n+\s*")
_BULLET_RE = re.compile(r"^(?:[-*•]|\d{1,2}[.)])\s+")
_IMAGE_RE = re.compile(r"!\[|<img\b", re.IGNORECASE)
_URL_RE = re.compile(r"(?:https?://|www\.)[^\s)>\]\"']+", re.IGNORECASE)


def normalize_answer(text: str) -> str:
    """Bring model output to plain spaces, hyphens and `[n]` markers."""
    text = _ALT_BRACKETS_RE.sub(r"[\1]", text)
    text = re.sub("[\u00a0\u2009\u202f]", " ", text).replace("\u2011", "-")
    return text.strip()


def extract_citations(text: str) -> list[int]:
    """Return the distinct cited indices in the order they first appear."""
    indices: list[int] = []
    seen: set[int] = set()
    for match in _CITATION_RE.finditer(text):
        for token in match.group(1).split(","):
            index = int(token.strip())
            if index not in seen:
                seen.add(index)
                indices.append(index)
    return indices


def split_sentences(text: str) -> list[str]:
    """Split answer text into sentences, each keeping its own citation markers.

    `Fact. [1] Next.` is read as `Fact [1]. Next.`, so a marker written after the
    full stop stays with the sentence it belongs to.
    """
    text = _TRAILING_CITATION_RE.sub(lambda m: f" {m.group(2).strip()}{m.group(1)}", text.strip())
    parts = (_BULLET_RE.sub("", part.strip()) for part in _SENTENCE_BREAK_RE.split(text))
    return [part for part in parts if part]


def sentence_citations(sentence: str) -> list[int]:
    """Citations referenced within a single sentence."""
    return extract_citations(sentence)


def strip_citation_markers(sentence: str) -> str:
    """Remove `[n]` markers, used when feeding a sentence to a judge."""
    return re.sub(r"\s+([.!?,;:])", r"\1", _CITATION_RE.sub("", sentence)).strip()


def has_unsafe_link(sentence: str, cited_texts: list[str]) -> bool:
    """True for an image, or a URL that is not written in a cited passage.

    A URL the model built itself can carry the user's question to someone else's
    server, and an image would load without a click.
    """
    if _IMAGE_RE.search(sentence):
        return True
    urls = [url.rstrip(".,;:") for url in _URL_RE.findall(sentence)]
    return any(not any(url in text for text in cited_texts) for url in urls)
