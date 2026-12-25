"""SQL storage for Verity sources and chunk embeddings (SQLite or PostgreSQL)."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any, Sequence

from sqlalchemy import (
    JSON,
    Column,
    DateTime,
    ForeignKey,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    delete,
    func,
    select,
    update,
)
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.pool import StaticPool

metadata = MetaData()

sources = Table(
    "sources",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("workspace", String(128), nullable=False, index=True),
    Column("title", String(512), nullable=False),
    Column("source", String(1024), nullable=False, index=True),
    Column("kind", String(32), nullable=False, default="web"),
    Column("chunk_count", Integer, nullable=False, default=0),
    Column("embedding_signature", String(256), nullable=False),
    Column(
        "created_at",
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    ),
)

chunks = Table(
    "chunks",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column(
        "source_id",
        Integer,
        ForeignKey("sources.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    ),
    Column("workspace", String(128), nullable=False, index=True),
    Column("chunk_index", Integer, nullable=False),
    Column("page", Integer, nullable=True),
    Column("text", Text, nullable=False),
    Column("embedding", JSON, nullable=False),
    Column("embedding_signature", String(256), nullable=False, index=True),
)


@lru_cache(maxsize=8)
def get_engine(db_url: str) -> Engine:
    """Create (and cache) an engine, and make sure the tables exist."""
    url = (db_url or "").strip()
    if not url:
        raise ValueError("Database URL is required.")
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://") :]

    parsed = make_url(url)
    kwargs: dict[str, Any] = {"pool_pre_ping": True}
    if parsed.get_backend_name() == "sqlite":
        if parsed.database and parsed.database != ":memory:":
            parent = os.path.dirname(os.path.abspath(parsed.database))
            if parent:
                os.makedirs(parent, exist_ok=True)
        kwargs["connect_args"] = {"check_same_thread": False}
        if not parsed.database or parsed.database == ":memory:":
            kwargs["poolclass"] = StaticPool

    engine = create_engine(url, **kwargs)
    metadata.create_all(engine)
    return engine


def add_source(
    engine: Engine,
    workspace: str,
    title: str,
    source: str,
    kind: str,
    chunks_list: Sequence[Any],
    vectors: Sequence[Sequence[float]],
    signature: str,
    replace: bool = True,
) -> int:
    """Store a source, its chunks and embeddings. Returns the source id.

    With replace=True, an existing source with the same URL or filename in the
    same workspace is replaced (re-indexing the same source).
    """
    if len(chunks_list) != len(vectors):
        raise ValueError("Each chunk must have exactly one embedding vector.")
    with engine.begin() as conn:
        if replace:
            existing_ids = [
                int(row[0])
                for row in conn.execute(
                    select(sources.c.id).where(
                        sources.c.workspace == workspace, sources.c.source == source
                    )
                ).all()
            ]
            if existing_ids:
                conn.execute(delete(chunks).where(chunks.c.source_id.in_(existing_ids)))
                conn.execute(delete(sources).where(sources.c.id.in_(existing_ids)))
        result = conn.execute(
            sources.insert().values(
                workspace=workspace,
                title=(title or source or "Untitled source")[:512],
                source=(source or "")[:1024],
                kind=(kind or "web")[:32],
                chunk_count=len(chunks_list),
                embedding_signature=signature,
            )
        )
        source_id = int(result.inserted_primary_key[0])
        rows = [
            {
                "source_id": source_id,
                "workspace": workspace,
                "chunk_index": int(chunk.index),
                "page": int(chunk.page) if getattr(chunk, "page", None) else None,
                "text": chunk.text,
                "embedding": [float(x) for x in vector],
                "embedding_signature": signature,
            }
            for chunk, vector in zip(chunks_list, vectors)
        ]
        if rows:
            conn.execute(chunks.insert(), rows)
    return source_id


def list_sources(engine: Engine, workspace: str) -> list[dict[str, Any]]:
    stmt = (
        select(sources)
        .where(sources.c.workspace == workspace)
        .order_by(sources.c.created_at.desc(), sources.c.id.desc())
    )
    with engine.connect() as conn:
        rows = conn.execute(stmt).mappings().all()
    return [dict(row) for row in rows]


def delete_source(engine: Engine, workspace: str, source_id: int) -> bool:
    with engine.begin() as conn:
        conn.execute(
            delete(chunks).where(
                chunks.c.source_id == source_id, chunks.c.workspace == workspace
            )
        )
        result = conn.execute(
            delete(sources).where(
                sources.c.id == source_id, sources.c.workspace == workspace
            )
        )
        return result.rowcount > 0


def delete_all_sources(engine: Engine, workspace: str) -> int:
    with engine.begin() as conn:
        conn.execute(delete(chunks).where(chunks.c.workspace == workspace))
        result = conn.execute(delete(sources).where(sources.c.workspace == workspace))
        return int(result.rowcount or 0)


def fetch_chunks(
    engine: Engine, workspace: str, signature: str | None = None
) -> list[dict[str, Any]]:
    stmt = (
        select(
            chunks.c.id,
            chunks.c.source_id,
            chunks.c.chunk_index,
            chunks.c.page,
            chunks.c.text,
            chunks.c.embedding,
            chunks.c.embedding_signature,
            sources.c.title,
            sources.c.source,
            sources.c.kind,
        )
        .select_from(chunks.join(sources, chunks.c.source_id == sources.c.id))
        .where(chunks.c.workspace == workspace)
    )
    if signature is not None:
        stmt = stmt.where(chunks.c.embedding_signature == signature)
    stmt = stmt.order_by(chunks.c.id)
    with engine.connect() as conn:
        rows = conn.execute(stmt).mappings().all()
    return [dict(row) for row in rows]


def signature_counts(engine: Engine, workspace: str) -> dict[str, int]:
    stmt = (
        select(sources.c.embedding_signature, func.count(sources.c.id))
        .where(sources.c.workspace == workspace)
        .group_by(sources.c.embedding_signature)
    )
    with engine.connect() as conn:
        rows = conn.execute(stmt).all()
    return {str(sig): int(count) for sig, count in rows}


def sources_needing_reindex(
    engine: Engine, workspace: str, signature: str
) -> list[dict[str, Any]]:
    return [
        source
        for source in list_sources(engine, workspace)
        if source.get("embedding_signature") != signature
    ]


def source_chunks(
    engine: Engine, workspace: str, source_id: int
) -> list[dict[str, Any]]:
    stmt = (
        select(chunks.c.id, chunks.c.chunk_index, chunks.c.page, chunks.c.text)
        .where(chunks.c.source_id == source_id, chunks.c.workspace == workspace)
        .order_by(chunks.c.chunk_index, chunks.c.id)
    )
    with engine.connect() as conn:
        rows = conn.execute(stmt).mappings().all()
    return [dict(row) for row in rows]


def update_source_embeddings(
    engine: Engine,
    workspace: str,
    source_id: int,
    vectors: Sequence[Sequence[float]],
    signature: str,
) -> bool:
    """Replace the embeddings of one source (used after changing embedder)."""
    with engine.begin() as conn:
        rows = conn.execute(
            select(chunks.c.id)
            .where(chunks.c.source_id == source_id, chunks.c.workspace == workspace)
            .order_by(chunks.c.chunk_index, chunks.c.id)
        ).all()
        if len(rows) != len(vectors):
            raise ValueError("Vector count does not match the stored chunks.")
        for (chunk_id,), vector in zip(rows, vectors):
            conn.execute(
                update(chunks)
                .where(chunks.c.id == int(chunk_id))
                .values(
                    embedding=[float(x) for x in vector],
                    embedding_signature=signature,
                )
            )
        result = conn.execute(
            update(sources)
            .where(sources.c.id == source_id, sources.c.workspace == workspace)
            .values(embedding_signature=signature)
        )
        return result.rowcount > 0
