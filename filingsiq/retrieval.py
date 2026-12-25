"""Hybrid annual-report retrieval using local vectors, FTS5, and RRF."""

from __future__ import annotations

import logging
from typing import Any

from filingsiq.config import Settings
from filingsiq.db import Database
from filingsiq.embeddings import Embedder, FastEmbedder
from filingsiq.vector_store import get_report_collection, report_chunk_id

logger = logging.getLogger(__name__)


class HybridReportRetriever:
    """Combine Chroma vector search and SQLite FTS5 with reciprocal rank fusion."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        database: Database | None = None,
        embedder: Embedder | None = None,
        collection: Any | None = None,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self.database = database or Database(self.settings)
        self.embedder = embedder or FastEmbedder(self.settings)
        self._collection = collection

    @property
    def collection(self):
        if self._collection is None:
            self._collection = get_report_collection(self.settings)
        return self._collection

    @staticmethod
    def _where(symbol: str | None, fiscal_year: str | None) -> dict[str, Any] | None:
        conditions: list[dict[str, str]] = []
        if symbol:
            conditions.append({"symbol": symbol.strip().upper()})
        if fiscal_year:
            conditions.append({"fiscal_year": fiscal_year.strip()})
        if not conditions:
            return None
        if len(conditions) == 1:
            return conditions[0]
        return {"$and": conditions}

    def _vector_candidates(
        self,
        query: str,
        *,
        limit: int,
        symbol: str | None,
        fiscal_year: str | None,
    ) -> list[dict[str, Any]]:
        try:
            query_vector = self.embedder.embed_texts([query])[0]
            collection = self.collection
            count = int(collection.count())
            if count <= 0:
                return []
            n_results = min(limit, count)
            result = collection.query(
                query_embeddings=[query_vector],
                n_results=n_results,
                where=self._where(symbol, fiscal_year),
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            logger.warning("Vector report retrieval unavailable (%s); using FTS only", exc)
            return []
        ids = (result.get("ids") or [[]])[0]
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        candidates: list[dict[str, Any]] = []
        for index, chunk_id in enumerate(ids):
            metadata = dict(metadatas[index] or {}) if index < len(metadatas) else {}
            text = str(documents[index] or "") if index < len(documents) else ""
            candidates.append(
                {
                    "id": chunk_id,
                    "symbol": metadata.get("symbol"),
                    "fiscal_year": metadata.get("fiscal_year"),
                    "chunk_index": metadata.get("chunk_index"),
                    "page_start": metadata.get("page_start"),
                    "page_end": metadata.get("page_end"),
                    "text": text,
                    "excerpt": " ".join(text[:400].split()),
                    "distance": distances[index] if index < len(distances) else None,
                }
            )
        return candidates

    def search(
        self,
        query: str,
        *,
        symbol: str | None = None,
        fiscal_year: str | None = None,
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        if not query.strip():
            raise ValueError("Query must not be empty")
        top_k = top_k or self.settings.retrieval_top_k
        fts_candidates = self.database.search_report_fts(
            query,
            limit=self.settings.retrieval_fts_candidates,
            symbol=symbol,
            fiscal_year=fiscal_year,
        )
        vector_candidates = self._vector_candidates(
            query,
            limit=self.settings.retrieval_vector_candidates,
            symbol=symbol,
            fiscal_year=fiscal_year,
        )
        k = self.settings.rrf_k
        combined: dict[str, dict[str, Any]] = {}
        scores: dict[str, float] = {}
        for rank, candidate in enumerate(fts_candidates, start=1):
            key = report_chunk_id(
                str(candidate["symbol"]),
                str(candidate["fiscal_year"]),
                int(candidate["chunk_index"]),
            )
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
            current = combined.setdefault(key, {})
            current.update(
                {
                    "id": key,
                    "symbol": candidate["symbol"],
                    "fiscal_year": candidate["fiscal_year"],
                    "chunk_index": candidate["chunk_index"],
                    "page_start": candidate.get("page_start"),
                    "page_end": candidate.get("page_end"),
                    "text": candidate.get("text", ""),
                    "excerpt": candidate.get("excerpt", ""),
                    "fts_rank": rank,
                }
            )
        for rank, candidate in enumerate(vector_candidates, start=1):
            key = report_chunk_id(
                str(candidate["symbol"]),
                str(candidate["fiscal_year"]),
                int(candidate["chunk_index"]),
            )
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
            current = combined.setdefault(key, {})
            current.update(
                {
                    "id": key,
                    "symbol": candidate["symbol"],
                    "fiscal_year": candidate["fiscal_year"],
                    "chunk_index": candidate["chunk_index"],
                    "page_start": candidate.get("page_start"),
                    "page_end": candidate.get("page_end"),
                    "text": candidate.get("text", ""),
                    "excerpt": candidate.get("excerpt", ""),
                    "vector_rank": rank,
                    "distance": candidate.get("distance"),
                }
            )
        ranked = sorted(
            combined.items(), key=lambda item: (-scores[item[0]], item[0])
        )
        results: list[dict[str, Any]] = []
        for key, candidate in ranked[:top_k]:
            row = dict(candidate)
            row["score"] = scores[key]
            row.setdefault("fts_rank", None)
            row.setdefault("vector_rank", None)
            results.append(row)
        return results
