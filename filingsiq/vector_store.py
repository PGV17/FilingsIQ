"""ChromaDB persistence helpers for annual-report chunks."""

from __future__ import annotations

import logging

from filingsiq.config import Settings

logger = logging.getLogger(__name__)

COLLECTION_NAME = "report_chunks"


def get_report_collection(settings: Settings):
    """Open the persistent Chroma collection used by annual reports."""
    import chromadb

    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(settings.chroma_dir))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def report_chunk_id(symbol: str, fiscal_year: str, chunk_index: int) -> str:
    return f"{symbol.strip().upper()}:{fiscal_year}:{chunk_index}"


def delete_report_vectors(collection, symbol: str, fiscal_year: str) -> None:
    where = {
        "$and": [
            {"symbol": symbol.strip().upper()},
            {"fiscal_year": fiscal_year},
        ]
    }
    try:
        collection.delete(where=where)
    except Exception as exc:  # pragma: no cover - empty collection/client version
        logger.warning("Could not delete old report vectors: %s", exc)
