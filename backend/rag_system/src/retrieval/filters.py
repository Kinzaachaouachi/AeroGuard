"""Metadata filtering.

Filters are soft by default: a document whose metadata is missing is *not*
excluded. ``strict=True`` changes that behaviour. Filters never invent values.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..schemas.retrieval import MetadataFilters
from .candidates import DocumentRecord

_LIST_FIELDS = (
    "domain",
    "subdomain",
    "doc_type",
    "methodology",
    "geometry",
    "flow_regime",
    "solver",
    "validation_type",
)


@dataclass
class FilterResult:
    allowed_document_ids: set[int] | None = None
    summary: dict = field(default_factory=dict)
    applied: bool = False


def _matches_list(value: str | None, allowed: list[str], strict: bool) -> bool:
    if value is None:
        return not strict
    lowered = value.lower()
    return any(item.lower() in lowered or lowered in item.lower() for item in allowed)


def _range_overlap(
    doc_low: float | None,
    doc_high: float | None,
    req_low: float | None,
    req_high: float | None,
    strict: bool,
) -> bool:
    if doc_low is None and doc_high is None:
        return not strict
    low = doc_low if doc_low is not None else float("-inf")
    high = doc_high if doc_high is not None else float("inf")
    if req_low is not None and high < req_low:
        return False
    if req_high is not None and low > req_high:
        return False
    return True


class MetadataFilterBuilder:
    def build(
        self,
        filters: MetadataFilters | None,
        documents: dict[int, DocumentRecord],
    ) -> FilterResult:
        if filters is None or filters.is_empty():
            return FilterResult()

        strict = filters.strict
        summary: dict = {}
        allowed: set[int] = set()

        for doc_id, doc in documents.items():
            if filters.document_ids and doc_id not in filters.document_ids:
                continue
            ok = True
            for field_name in _LIST_FIELDS:
                allowed_values = getattr(filters, field_name)
                if not allowed_values:
                    continue
                if not _matches_list(getattr(doc, field_name), allowed_values, strict):
                    ok = False
                    break
            if not ok:
                continue
            if filters.author:
                authors = " ".join(doc.authors or [])
                if not authors:
                    if strict:
                        continue
                elif filters.author.lower() not in authors.lower():
                    continue
            if filters.year_min is not None or filters.year_max is not None:
                if doc.year is None:
                    if strict:
                        continue
                else:
                    if filters.year_min is not None and doc.year < filters.year_min:
                        continue
                    if filters.year_max is not None and doc.year > filters.year_max:
                        continue
            if not _range_overlap(
                doc.reynolds_min, doc.reynolds_max, filters.reynolds_min, filters.reynolds_max, strict
            ):
                continue
            if not _range_overlap(
                doc.mach_min, doc.mach_max, filters.mach_min, filters.mach_max, strict
            ):
                continue
            allowed.add(doc_id)

        summary = filters.model_dump(exclude_none=True)
        summary.pop("strict", None)
        return FilterResult(allowed_document_ids=allowed, summary=summary, applied=True)
