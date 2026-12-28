"""Document and section models."""
from __future__ import annotations

from datetime import datetime

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.types import JSON

from .base import Base, TimestampMixin, utcnow


class Document(Base, TimestampMixin):
    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    external_id: Mapped[str] = mapped_column(String(36), unique=True, index=True)
    content_hash: Mapped[str] = mapped_column(String(64), index=True)

    source_type: Mapped[str] = mapped_column(String(32), default="local_folder")
    source_path: Mapped[str] = mapped_column(Text)
    filename: Mapped[str] = mapped_column(String(512), index=True)
    title: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    authors: Mapped[list | None] = mapped_column(JSON, nullable=True)
    year: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)

    # Engineering metadata (best-effort, never fabricated).
    doc_type: Mapped[str | None] = mapped_column(String(64), nullable=True)
    domain: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    subdomain: Mapped[str | None] = mapped_column(String(128), nullable=True)
    methodology: Mapped[str | None] = mapped_column(String(256), nullable=True)
    geometry: Mapped[str | None] = mapped_column(String(256), nullable=True)
    flow_regime: Mapped[str | None] = mapped_column(String(128), nullable=True)
    solver: Mapped[str | None] = mapped_column(String(256), nullable=True)
    validation_type: Mapped[str | None] = mapped_column(String(128), nullable=True)

    reynolds_min: Mapped[float | None] = mapped_column(Float, nullable=True)
    reynolds_max: Mapped[float | None] = mapped_column(Float, nullable=True)
    mach_min: Mapped[float | None] = mapped_column(Float, nullable=True)
    mach_max: Mapped[float | None] = mapped_column(Float, nullable=True)

    keywords: Mapped[list | None] = mapped_column(JSON, nullable=True)
    metadata_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)

    page_count: Mapped[int] = mapped_column(Integer, default=0)
    text_chars: Mapped[int] = mapped_column(Integer, default=0)
    needs_ocr: Mapped[bool] = mapped_column(default=False)

    ingested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )

    sections: Mapped[list["Section"]] = relationship(
        back_populates="document", cascade="all, delete-orphan"
    )
    chunks: Mapped[list["Chunk"]] = relationship(  # noqa: F821
        back_populates="document", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<Document {self.id} {self.filename!r}>"


class Section(Base, TimestampMixin):
    __tablename__ = "sections"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    document_id: Mapped[int] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), index=True
    )
    ordinal: Mapped[int] = mapped_column(Integer, default=0)
    heading: Mapped[str] = mapped_column(String(1024))
    level: Mapped[int] = mapped_column(Integer, default=1)
    page_start: Mapped[int | None] = mapped_column(Integer, nullable=True)
    page_end: Mapped[int | None] = mapped_column(Integer, nullable=True)
    parent_section_id: Mapped[int | None] = mapped_column(
        ForeignKey("sections.id", ondelete="SET NULL"), nullable=True
    )

    document: Mapped["Document"] = relationship(back_populates="sections")

    def __repr__(self) -> str:  # pragma: no cover
        return f"<Section {self.id} {self.heading!r}>"
