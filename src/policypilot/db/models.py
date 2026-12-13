"""Tables: documents and chunks.

`acl` is a text array on both, and the row-level security policy on `chunks`
compares it against a session variable. Keeping the ACL on the chunk, not only
on the document, is what lets the permission check live inside the retrieval
query: the index scan itself is filtered, so a restricted chunk is never a
candidate and never reaches Python.
"""

from __future__ import annotations

from datetime import date, datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    ARRAY,
    BigInteger,
    Date,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import TSVECTOR
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from policypilot.config import settings


class Base(DeclarativeBase):
    pass


class Document(Base):
    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    path: Mapped[str] = mapped_column(String(500), unique=True, index=True)
    title: Mapped[str] = mapped_column(String(300))
    department: Mapped[str] = mapped_column(String(50), index=True)
    acl: Mapped[list[str]] = mapped_column(ARRAY(Text), server_default="{all}")
    updated_at: Mapped[date | None] = mapped_column(Date, nullable=True)
    # sha256 of the file. Re-ingest skips a document whose checksum is unchanged.
    checksum: Mapped[str] = mapped_column(String(64), index=True)
    ingested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    chunks: Mapped[list[Chunk]] = relationship(
        back_populates="document", cascade="all, delete-orphan"
    )


class Chunk(Base):
    __tablename__ = "chunks"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    document_id: Mapped[int] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), index=True
    )
    ord: Mapped[int] = mapped_column(Integer)
    # The heading path, e.g. "Travel and Expenses > Flights > Booking class".
    heading: Mapped[str] = mapped_column(String(500), server_default="")
    content: Mapped[str] = mapped_column(Text)
    tokens: Mapped[int] = mapped_column(Integer, server_default="0")
    embedding: Mapped[list[float] | None] = mapped_column(
        Vector(settings.embedding_dimensions), nullable=True
    )
    tsv: Mapped[str | None] = mapped_column(TSVECTOR, nullable=True)
    # Denormalised from the document so the RLS policy and the index scan need
    # no join. Kept in step by the ingest, which rewrites a document's chunks
    # whenever its checksum changes.
    acl: Mapped[list[str]] = mapped_column(ARRAY(Text), server_default="{all}")

    document: Mapped[Document] = relationship(back_populates="chunks")

    __table_args__ = (
        Index("ix_chunks_document_ord", "document_id", "ord", unique=True),
        Index("ix_chunks_acl", "acl", postgresql_using="gin"),
        Index("ix_chunks_tsv", "tsv", postgresql_using="gin"),
    )
