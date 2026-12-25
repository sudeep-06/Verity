"""Vector retrieval over indexed sources."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sqlalchemy.engine import Engine

from . import providers, store
from .settings import Settings


def cosine_scores(query_vec: Sequence[float], matrix: np.ndarray) -> np.ndarray:
    """Cosine similarity between one query vector and a matrix of vectors."""
    if matrix.size == 0:
        return np.zeros(0, dtype=float)
    query_array = np.asarray(query_vec, dtype=float)
    norms = np.linalg.norm(matrix, axis=1)
    query_norm = float(np.linalg.norm(query_array))
    if query_norm == 0.0:
        return np.zeros(matrix.shape[0], dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        sims = (matrix @ query_array) / (norms * query_norm)
    sims[~np.isfinite(sims)] = 0.0
    return sims


def retrieve(
    engine: Engine,
    workspace: str,
    question: str,
    settings: Settings,
    top_k: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Retrieve the closest passages for a question.

    Returns (documents, diagnostics). Each document has title, source, kind,
    page, text, source_id, chunk_id and score.
    """
    diagnostics: dict[str, Any] = {
        "warnings": [],
        "chunks_searched": 0,
        "matches": 0,
        "best_score": 0.0,
    }
    question = (question or "").strip()
    if not question:
        return [], diagnostics

    missing = settings.missing_settings(("embed",))
    if missing:
        diagnostics["warnings"].append(" ".join(missing))
        return [], diagnostics

    signature = settings.embedding_signature
    try:
        rows = store.fetch_chunks(engine, workspace, signature)
    except Exception as exc:  # noqa: BLE001
        diagnostics["warnings"].append(f"Could not read the knowledge base: {exc}")
        return [], diagnostics

    if not rows:
        try:
            signatures = store.signature_counts(engine, workspace)
        except Exception:  # noqa: BLE001
            signatures = {}
        if signatures:
            diagnostics["warnings"].append(
                "Stored sources were indexed with a different embedding model. "
                "Re-index them on the Sources page."
            )
        else:
            diagnostics["warnings"].append(
                "No sources are indexed yet. Ask Verity to search the web or add a source."
            )
        return [], diagnostics

    diagnostics["chunks_searched"] = len(rows)

    try:
        query_vector = providers.embed_texts(settings, [question])[0]
    except Exception as exc:  # noqa: BLE001
        diagnostics["warnings"].append(
            f"Semantic retrieval unavailable: {exc} Continuing with query rewrite and web search."
        )
        return [], diagnostics

    dims = len(query_vector)
    valid_indices = [i for i, row in enumerate(rows) if len(row.get("embedding") or []) == dims]
    if not valid_indices:
        diagnostics["warnings"].append(
            "Stored embeddings have a different size than the query embedding. "
            "Re-index your sources."
        )
        return [], diagnostics

    matrix = np.asarray([rows[i]["embedding"] for i in valid_indices], dtype=float)
    sims = cosine_scores(query_vector, matrix)
    best = float(np.max(sims)) if len(sims) else 0.0
    diagnostics["best_score"] = round(best, 4)
    if best <= 0.0:
        diagnostics["warnings"].append(
            "No semantically similar passages were found in the indexed sources."
        )
        return [], diagnostics

    order = [int(i) for i in np.argsort(-sims) if sims[i] > 0]
    limit = max(1, int(top_k or settings.top_k or 4))
    documents: list[dict[str, Any]] = []
    for index in order[:limit]:
        row = rows[valid_indices[index]]
        documents.append(
            {
                "source_id": int(row["source_id"]),
                "chunk_id": int(row["id"]),
                "title": str(row.get("title") or "Untitled source"),
                "source": str(row.get("source") or ""),
                "kind": str(row.get("kind") or "web"),
                "page": row.get("page"),
                "text": str(row.get("text") or ""),
                "score": round(float(sims[index]), 4),
            }
        )
    diagnostics["matches"] = len(documents)
    return documents, diagnostics
