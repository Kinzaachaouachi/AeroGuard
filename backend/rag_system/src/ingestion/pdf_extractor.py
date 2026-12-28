"""PDF text extraction.

Uses pypdf because it is a pure-Python dependency already available. It does NOT
perform OCR: scanned PDFs yield little or no text, and the document is flagged
with ``needs_ocr=True`` rather than fabricating content. Equation, table and
figure *structure* is also not reliably recoverable with this backend; see
docs/AUDIT.md for the documented limitation.
"""
from __future__ import annotations

import os
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

from ..logging_config import get_logger
from ..text_utils import normalize_whitespace

logger = get_logger(__name__)

_MIN_TEXT_CHARS = 200


@dataclass
class ExtractedPage:
    number: int  # 1-based
    text: str

    @property
    def char_count(self) -> int:
        return len(self.text)


@dataclass
class ExtractedDocument:
    path: Path
    pages: list[ExtractedPage] = field(default_factory=list)
    pdf_title: str | None = None
    pdf_author: str | None = None
    page_count: int = 0
    needs_ocr: bool = False

    @property
    def text_chars(self) -> int:
        return sum(p.char_count for p in self.pages)

    @property
    def full_text(self) -> str:
        return "\n\n".join(p.text for p in self.pages if p.text)

    @property
    def nonempty_pages(self) -> int:
        return sum(1 for p in self.pages if p.text.strip())


def _clean_title(value: str | None) -> str | None:
    if not value:
        return None
    value = normalize_whitespace(value)
    return value or None


def extract_pdf(path: str | Path, max_pages: int = 0) -> ExtractedDocument:
    path = Path(path)
    try:
        from pypdf import PdfReader
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("pypdf is required for PDF ingestion") from exc

    doc = ExtractedDocument(path=path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            reader = PdfReader(str(path), strict=False)
        except Exception as exc:
            raise RuntimeError(f"cannot open PDF {path.name}: {exc}") from exc

        try:
            info = reader.metadata or {}
            doc.pdf_title = _clean_title(getattr(info, "title", None) or info.get("/Title"))
            doc.pdf_author = _clean_title(getattr(info, "author", None) or info.get("/Author"))
        except Exception:  # pragma: no cover - malformed metadata
            pass

        num_pages = len(reader.pages)
        doc.page_count = num_pages
        limit = num_pages if max_pages <= 0 else min(num_pages, max_pages)
        for index in range(limit):
            try:
                raw = reader.pages[index].extract_text() or ""
            except Exception as exc:  # pragma: no cover - corrupt page
                logger.warning("page extraction failed for %s p%d: %s", path.name, index + 1, exc)
                raw = ""
            doc.pages.append(ExtractedPage(number=index + 1, text=normalize_whitespace(raw)))

    total = doc.text_chars
    avg = total / max(1, doc.page_count)
    doc.needs_ocr = total < _MIN_TEXT_CHARS or (doc.page_count >= 3 and avg < 20)
    if doc.needs_ocr:
        logger.info("document %s appears to be scanned (chars=%d)", path.name, total)
    return doc


def guess_title(doc: ExtractedDocument) -> str | None:
    """Best-effort title: PDF metadata, then first substantial page-1 line."""
    if doc.pdf_title and len(doc.pdf_title) >= 4:
        return doc.pdf_title
    if not doc.pages:
        return None
    for line in doc.pages[0].text.split("\n"):
        candidate = line.strip()
        if 8 <= len(candidate) <= 200 and re.search(r"[A-Za-z]{3}", candidate):
            if candidate.isupper() or candidate[0].isupper():
                return candidate
    return None


SUPPORTED_SUFFIXES = {".pdf", ".txt", ".md"}


def extract_text_document(path: str | Path) -> ExtractedDocument:
    """Plain-text / markdown source. Form-feed (``\\f``) separates pages."""
    path = Path(path)
    raw = path.read_text(encoding="utf-8", errors="ignore")
    doc = ExtractedDocument(path=path)
    parts = raw.split("\f") if "\f" in raw else [raw]
    for index, part in enumerate(parts, start=1):
        doc.pages.append(ExtractedPage(number=index, text=normalize_whitespace(part)))
    doc.page_count = len(doc.pages)
    doc.needs_ocr = False
    return doc


def extract_document(path: str | Path, max_pages: int = 0) -> ExtractedDocument:
    path = Path(path)
    if path.suffix.lower() in {".txt", ".md"}:
        return extract_text_document(path)
    return extract_pdf(path, max_pages=max_pages)


def iter_pdf_files(folder: str | Path, *, recursive: bool = True) -> list[Path]:
    return iter_document_files(folder, recursive=recursive, suffixes={".pdf"})


def iter_document_files(
    folder: str | Path,
    *,
    recursive: bool = True,
    suffixes: set[str] | None = None,
) -> list[Path]:
    folder = Path(folder)
    if not folder.exists():
        return []
    allowed = suffixes or SUPPORTED_SUFFIXES
    pattern = "**/*" if recursive else "*"
    return sorted(
        p for p in folder.glob(pattern) if p.is_file() and p.suffix.lower() in allowed
    )


def cleanup_stem(stem: str) -> str:
    """Turn a normalized filename stem into readable text (best-effort only)."""
    return os.path.splitext(stem)[0]
