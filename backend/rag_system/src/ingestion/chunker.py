"""Section detection and hierarchical (parent/child) chunking.

Each section is split into parent chunks sized for context, and each parent is
split into overlapping child chunks sized for precise retrieval. Retrieval runs
over children and can expand to the parent to recover surrounding context.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..text_utils import normalize_whitespace, sha256_text, word_count
from .pdf_extractor import ExtractedPage

_NUMBERED_HEADING = re.compile(r"^(\d+(?:\.\d+){0,3})\.?\s+([A-Z][^\n]{1,80})$")
_APPENDIX_HEADING = re.compile(r"^(appendix(?:\s+[A-Z0-9]+)?)\b[.:\s-]*(.*)$", re.IGNORECASE)
_KNOWN_HEADINGS = {
    "abstract": 1,
    "introduction": 1,
    "background": 1,
    "nomenclature": 1,
    "methodology": 1,
    "methods": 1,
    "method": 1,
    "materials and methods": 1,
    "results": 1,
    "results and discussion": 1,
    "discussion": 1,
    "conclusion": 1,
    "conclusions": 1,
    "concluding remarks": 1,
    "summary": 1,
    "references": 1,
    "bibliography": 1,
    "acknowledgements": 1,
    "acknowledgments": 1,
    "appendix": 1,
    "funding": 1,
}

_SKIP_HEADING_TOKENS = ("reference", "bibliograph", "acknowledg")


def _section_type(heading: str | None) -> str:
    """Classify a section for provenance. Appendices are retained, not dropped."""
    low = (heading or "").strip().lower()
    if low.startswith("appendix") or " appendix" in low:
        return "appendix"
    return "body"


@dataclass
class SectionDraft:
    heading: str
    level: int
    page_start: int
    page_end: int
    segments: list[tuple[int, str]] = field(default_factory=list)
    ordinal: int = 0

    @property
    def text(self) -> str:
        return normalize_whitespace(" ".join(t for _, t in self.segments))

    @property
    def skipped(self) -> bool:
        low = self.heading.lower()
        return any(token in low for token in _SKIP_HEADING_TOKENS)

    @property
    def section_type(self) -> str:
        return _section_type(self.heading)


@dataclass
class ChunkDraft:
    level: str
    text: str
    page_start: int
    page_end: int
    heading: str | None
    ordinal: int
    parent_index: int | None = None
    section_ordinal: int = 0
    metadata: dict = field(default_factory=dict)

    @property
    def content_hash(self) -> str:
        return sha256_text(self.text)


def _heading_level(line: str) -> tuple[str, int] | None:
    stripped = line.strip().rstrip(":")
    if not stripped or len(stripped) > 90:
        return None
    match = _NUMBERED_HEADING.match(line.strip())
    if match:
        numbering = match.group(1)
        # Reject equation-like lines ("2.5 = ...") that survive the regex.
        if "=" in line or "≈" in line:
            return None
        return line.strip(), numbering.count(".") + 1
    appendix = _APPENDIX_HEADING.match(stripped)
    if appendix:
        label = appendix.group(1).strip().title()
        rest = appendix.group(2).strip()
        return (f"{label}: {rest}" if rest else label), 1
    if stripped.lower() in _KNOWN_HEADINGS:
        return stripped, _KNOWN_HEADINGS[stripped.lower()]
    words = stripped.split()
    if (
        stripped.isupper()
        and 2 <= len(words) <= 9
        and re.search(r"[A-Z]{3}", stripped)
        and not stripped.startswith(("NACA", "CFD", "DNS", "LES", "RANS"))
    ):
        return stripped, 1
    return None


def detect_sections(pages: list[ExtractedPage]) -> list[SectionDraft]:
    sections: list[SectionDraft] = []
    current = SectionDraft(
        heading="Document body",
        level=1,
        page_start=pages[0].number if pages else 1,
        page_end=pages[0].number if pages else 1,
        ordinal=0,
    )
    page_buffers: dict[int, list[str]] = {}

    def flush_page() -> None:
        for page_no in sorted(page_buffers):
            text = normalize_whitespace(" ".join(page_buffers[page_no]))
            if text:
                current.segments.append((page_no, text))
                current.page_end = max(current.page_end, page_no)
        page_buffers.clear()

    def close_current() -> None:
        flush_page()
        if current.segments:
            sections.append(current)

    for page in pages:
        for line in page.text.split("\n"):
            heading = _heading_level(line)
            if heading is not None:
                close_current()
                current = SectionDraft(
                    heading=heading[0],
                    level=heading[1],
                    page_start=page.number,
                    page_end=page.number,
                    ordinal=len(sections),
                )
                continue
            if line.strip():
                page_buffers.setdefault(page.number, []).append(line.strip())

    close_current()
    if not sections:
        text = normalize_whitespace(" ".join(p.text for p in pages))
        if text:
            sections.append(
                SectionDraft(
                    heading="Document body",
                    level=1,
                    page_start=pages[0].number if pages else 1,
                    page_end=pages[-1].number if pages else 1,
                    segments=[(pages[0].number if pages else 1, text)],
                )
            )
    return sections


def _word_pages(segments: list[tuple[int, str]]) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    for page, text in segments:
        for word in text.split():
            out.append((word, page))
    return out


def _window_pages(words: list[tuple[str, int]]) -> tuple[int, int]:
    pages = [p for _, p in words]
    return (min(pages), max(pages)) if pages else (0, 0)


def _evidence_hints(text: str) -> dict:
    lowered = text.lower()
    return {
        "has_equation": bool(
            re.search(r"[=≈≤≥±∫∑∂√]", text)
            or re.search(r"\b[A-Za-z]\s*=", text)
            or re.search(r"\b(?:eq(?:uation)?s?\.?)\s*\(?\d+[a-z]?\)?", lowered)
        ),
        "has_table": bool(re.search(r"\btable\s*\d", lowered)),
        "has_figure": bool(re.search(r"\bfig(?:ure)?\.?\s*\d", lowered)),
        "has_numeric": bool(re.search(r"\d+(?:\.\d+)?\s*(?:%|m/s|pa|kpa|n\b|deg|°|khz|hz|mm|m\b)", lowered)),
        "has_assumption": bool(re.search(r"\b(?:assum|suppose|premise|hypothes)\w*", lowered)),
        "has_limitation": any(
            w in lowered for w in ("limitation", "uncertainty", "drawback", "challenge", "caveat", "however")
        ),
        "has_result": any(
            w in lowered
            for w in ("result", "we find", "shows that", "demonstrat", "achiev", "reduction", "improvement")
        ),
        "has_method": any(
            w in lowered
            for w in ("method", "approach", "technique", "procedure", "scheme", "we use", "using", "simulation")
        ),
    }


def build_hierarchy(
    pages: list[ExtractedPage],
    *,
    parent_words: int = 350,
    child_words: int = 120,
    child_overlap: int = 30,
    min_words: int = 18,
) -> list[ChunkDraft]:
    sections = detect_sections(pages)
    drafts: list[ChunkDraft] = []
    parent_registry: list[ChunkDraft] = []
    child_ordinal = 0
    section_ordinal = 0

    for section in sections:
        if section.skipped:
            continue
        words = _word_pages(section.segments)
        if len(words) < max(8, min_words // 2):
            continue
        section_ordinal = section.ordinal

        # Build parent windows.
        parent_windows: list[list[tuple[str, int]]] = []
        start = 0
        while start < len(words):
            end = min(start + parent_words, len(words))
            window = words[start:end]
            if len(window) < parent_words * 0.3 and parent_windows:
                parent_windows[-1].extend(window)
            else:
                parent_windows.append(window)
            start = end

        for window in parent_windows:
            parent_text = " ".join(w for w, _ in window)
            p_start, p_end = _window_pages(window)
            parent = ChunkDraft(
                level="parent",
                text=parent_text,
                page_start=p_start,
                page_end=p_end,
                heading=section.heading,
                ordinal=len(parent_registry),
                parent_index=None,
                section_ordinal=section_ordinal,
                metadata={**_evidence_hints(parent_text), "section_type": section.section_type},
            )
            parent_registry.append(parent)
            drafts.append(parent)

            # Build child windows inside the parent.
            step = max(1, child_words - child_overlap)
            c_start = 0
            made_child = False
            while c_start < len(window):
                c_end = min(c_start + child_words, len(window))
                child_window = window[c_start:c_end]
                if len(child_window) < 10 and made_child:
                    break
                child_text = " ".join(w for w, _ in child_window)
                c_page_start, c_page_end = _window_pages(child_window)
                drafts.append(
                    ChunkDraft(
                        level="child",
                        text=child_text,
                        page_start=c_page_start,
                        page_end=c_page_end,
                        heading=section.heading,
                        ordinal=child_ordinal,
                        parent_index=len(parent_registry) - 1,
                        section_ordinal=section_ordinal,
                        metadata={**_evidence_hints(child_text), "section_type": section.section_type},
                    )
                )
                child_ordinal += 1
                made_child = True
                if c_end >= len(window):
                    break
                c_start += step

    return drafts


def word_count_of(drafts: list[ChunkDraft]) -> int:
    return sum(word_count(d.text) for d in drafts)
