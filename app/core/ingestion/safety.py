"""Text a human reader cannot see: find it, and keep it out of the index.

Hidden markup and invisible characters are the cheapest way to slip an order to
an AI past the person who approves a document. They are removed here, by code.
Orders written in plain sight are the upload scan's job (app/services/safety_scan.py).
"""

from __future__ import annotations

import re

# Zero-width, bidi-control and invisible operator characters.
_INVISIBLE_RE = re.compile("[\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff]")
# Unicode "tag" block: an invisible copy of ASCII. It has no honest use in a document.
_TAG_RE = re.compile("[\U000e0000-\U000e007f]")

_COMMENT_RE = re.compile(r"<!--(.*?)-->", re.DOTALL)
_HIDDEN_ELEMENT_RE = re.compile(
    r"<(?P<tag>[a-z][a-z0-9]*)\b[^>]*?"
    r"(?:display\s*:\s*none|visibility\s*:\s*hidden|font-size\s*:\s*0|opacity\s*:\s*0(?![.\d])"
    r"|\shidden(?=[\s>=]))"
    r"[^>]*>.*?</(?P=tag)\s*>",
    re.DOTALL | re.IGNORECASE,
)


def has_smuggled_text(text: str) -> bool:
    """True when invisible tag characters spell out text."""
    return bool(_TAG_RE.search(text))


def strip_invisible(text: str) -> str:
    """Remove characters a human reader cannot see."""
    return _TAG_RE.sub("", _INVISIBLE_RE.sub("", text))


def strip_hidden_markup(text: str) -> str:
    """Remove HTML comments and elements styled to be invisible."""
    return _COMMENT_RE.sub(" ", _HIDDEN_ELEMENT_RE.sub(" ", text))
