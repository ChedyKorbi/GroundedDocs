"""Document loaders (LangChain 1.x) with a uniform normalized output.

Returns `LoadedSegment` objects: normalized text plus page metadata where the
format is page-oriented (PDF). Everything downstream chunks a segment and tags
chunks with its metadata.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.access import parse_access
from app.core.ingestion.normalizer import normalize_text
from app.core.ingestion.safety import strip_hidden_markup

SUPPORTED_EXTENSIONS = {".md", ".markdown", ".txt", ".html", ".htm", ".pdf"}


@dataclass
class LoadedSegment:
    text: str
    page: int | None = None
    title: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    access: list[str] = field(default_factory=list)


class UnsupportedFormatError(ValueError):
    pass


def load_document(path: Path) -> list[LoadedSegment]:
    """Load a supported document into normalized text segments."""
    extension = path.suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFormatError(f"unsupported format: {extension}")

    if extension in {".md", ".markdown", ".txt"}:
        raw = path.read_text(encoding="utf-8")
        body, access = _split_front_matter(raw)
        return [
            LoadedSegment(
                text=normalize_text(strip_hidden_markup(body)),
                title=path.stem,
                access=access,
            )
        ]

    if extension in {".html", ".htm"}:
        return [_load_html(path)]

    if extension == ".pdf":
        return _load_pdf(path)

    raise UnsupportedFormatError(f"no loader for: {extension}")


_FRONT_MATTER_RE = re.compile(r"\A\ufeff?---\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.DOTALL)
_ACCESS_RE = re.compile(r"(?mi)^access[ \t]*:[ \t]*(.*)$")


def _split_front_matter(raw: str) -> tuple[str, list[str]]:
    """Read an optional `access: hr, legal` label from a leading `---` block."""
    block = _FRONT_MATTER_RE.match(raw)
    label = _ACCESS_RE.search(block.group(1)) if block else None
    if block is None or label is None:
        return raw, []
    return raw[block.end() :], parse_access(label.group(1).strip().strip("[]\"'"))


def _load_html(path: Path) -> LoadedSegment:
    from bs4 import BeautifulSoup

    raw = path.read_text(encoding="utf-8")
    soup = BeautifulSoup(strip_hidden_markup(raw), "html.parser")
    for tag in soup(["script", "style", "template", "noscript"]):
        tag.decompose()
    title = soup.title.get_text(strip=True) if soup.title else None
    return LoadedSegment(text=normalize_text(soup.get_text()), title=title)


def _load_pdf(path: Path) -> list[LoadedSegment]:
    from langchain_community.document_loaders import PyPDFLoader

    loader = PyPDFLoader(str(path))
    docs = loader.load()
    segments: list[LoadedSegment] = []
    for doc in docs:
        page = doc.metadata.get("page")
        text = normalize_text(doc.page_content)
        if text:
            segments.append(LoadedSegment(text=text, page=page, title=path.stem))
    return segments


def detect_format(path: Path) -> str:
    extension = path.suffix.lower().lstrip(".")
    return {"markdown": "md"}.get(extension, extension)
