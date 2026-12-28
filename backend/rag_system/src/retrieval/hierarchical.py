"""Parent/child context resolution."""
from __future__ import annotations

from .candidates import Candidate, DocumentRecord
from .repository import IndexSnapshot


class HierarchicalContextResolver:
    def __init__(self, snapshot: IndexSnapshot, enabled: bool = True) -> None:
        self.snapshot = snapshot
        self.enabled = enabled

    def parent_chunk(self, candidate: Candidate) -> ChunkRecord | None:
        if not self.enabled or candidate.parent_id is None:
            return None
        return self.snapshot.parents.get(candidate.parent_id)

    def parent_text(self, candidate: Candidate) -> str | None:
        parent = self.parent_chunk(candidate)
        return parent.text if parent else None

    def document(self, candidate: Candidate) -> DocumentRecord | None:
        return self.snapshot.documents.get(candidate.document_id)

    def section_heading(self, candidate: Candidate) -> str | None:
        return candidate.heading
