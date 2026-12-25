from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from typing import Any

from filingsiq.config import Settings
from filingsiq.db import Database
from filingsiq.reports import chunk_pages, extract_report_pages, ingest_report_pdf
from filingsiq.retrieval import HybridReportRetriever
from filingsiq.vector_store import delete_report_vectors, get_report_collection


class FakeEmbedder:
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            lower = text.lower()
            vectors.append(
                [
                    float(lower.count("export")),
                    float(lower.count("order")),
                    float(lower.count("revenue")),
                    1.0,
                ]
            )
        return vectors


class FakeCollection:
    def __init__(self) -> None:
        self.rows: dict[str, dict[str, Any]] = {}

    def _matches(self, metadata: dict[str, Any], where: dict[str, Any] | None) -> bool:
        if not where:
            return True
        if "$and" in where:
            return all(self._matches(metadata, item) for item in where["$and"])
        return all(metadata.get(key) == value for key, value in where.items())

    def delete(self, *, where: dict[str, Any] | None = None, ids=None) -> None:
        if ids is not None:
            for item in ids:
                self.rows.pop(item, None)
            return
        for key in list(self.rows):
            if self._matches(self.rows[key]["metadata"], where):
                self.rows.pop(key)

    def upsert(
        self,
        *,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict[str, Any]],
    ) -> None:
        for index, item_id in enumerate(ids):
            self.rows[item_id] = {
                "embedding": embeddings[index],
                "document": documents[index],
                "metadata": metadatas[index],
            }

    def count(self) -> int:
        return len(self.rows)

    def query(
        self,
        *,
        query_embeddings: list[list[float]],
        n_results: int,
        where: dict[str, Any] | None = None,
        include=None,
    ) -> dict[str, Any]:
        query = query_embeddings[0]
        qnorm = math.sqrt(sum(value * value for value in query)) or 1.0
        scored: list[tuple[float, str]] = []
        for key, row in self.rows.items():
            if not self._matches(row["metadata"], where):
                continue
            vector = row["embedding"]
            vnorm = math.sqrt(sum(value * value for value in vector)) or 1.0
            cosine = sum(a * b for a, b in zip(query, vector)) / (qnorm * vnorm)
            scored.append((1.0 - cosine, key))
        scored.sort()
        chosen = [key for _, key in scored[:n_results]]
        return {
            "ids": [chosen],
            "documents": [[self.rows[key]["document"] for key in chosen]],
            "metadatas": [[self.rows[key]["metadata"] for key in chosen]],
            "distances": [[score for score, _ in scored[:n_results]]],
        }


def test_chunk_pages_preserves_page_bounds_and_overlap() -> None:
    pages = ["alpha " * 50, "beta " * 50, "gamma " * 50]
    chunks = chunk_pages(pages, chunk_size=200, overlap=40)
    assert len(chunks) >= 3
    assert chunks[0]["chunk_index"] == 0
    assert chunks[0]["page_start"] == 1
    assert chunks[-1]["page_end"] == 3
    # Consecutive chunks overlap by construction.
    first = chunks[0]["text"]
    second = chunks[1]["text"]
    assert first[-40:] == second[:40]


def test_extract_report_pages_from_real_pdf(tmp_path: Path) -> None:
    import pymupdf

    path = tmp_path / "report.pdf"
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "Annual report revenue and order book details")
    document.save(path)
    document.close()

    pages, method = extract_report_pages(path)
    assert method == "pymupdf"
    assert len(pages) == 1
    assert "revenue" in pages[0].lower()


def test_report_ingest_and_hybrid_rrf_retrieval(
    settings: Settings, database: Database, monkeypatch
) -> None:
    pdf_path = settings.reports_dir / "ACME_FY2026.pdf"
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_path.write_bytes(b"%PDF-1.4\n% placeholder\n")
    pages = [
        "Revenue grew strongly on export demand. Management expects steady margins.",
        "Order book increased with new contracts and a larger order pipeline.",
        "Risk factors include raw material prices and working capital cycles.",
    ]
    monkeypatch.setattr(
        "filingsiq.reports.extract_report_pages",
        lambda _path: (pages, "test"),
    )
    collection = FakeCollection()
    small = replace(settings, report_chunk_size=150, report_chunk_overlap=30)
    result = ingest_report_pdf(
        small,
        symbol="ACME",
        fiscal_year="FY2026",
        pdf_path=pdf_path,
        title="Annual Report",
        database=database,
        embedder=FakeEmbedder(),
        collection=collection,
    )
    assert result.chunks >= 2
    assert result.embedded == result.chunks
    assert collection.count() == result.chunks
    report = database.get_report("ACME", "FY2026")
    assert report is not None
    assert report["status"] == "done"
    assert report["chunk_count"] == result.chunks

    retriever = HybridReportRetriever(
        small,
        database=database,
        embedder=FakeEmbedder(),
        collection=collection,
    )
    results = retriever.search("export demand revenue", symbol="ACME", fiscal_year="FY2026")
    assert results
    top = results[0]
    assert "export" in top["text"].lower()
    assert top["fts_rank"] is not None
    assert top["vector_rank"] is not None
    assert top["score"] == (
        1.0 / (small.rrf_k + top["fts_rank"])
        + 1.0 / (small.rrf_k + top["vector_rank"])
    )
    # Only chunks from the selected report are returned.
    assert all(row["symbol"] == "ACME" for row in results)


def test_real_chroma_collection_roundtrip(settings: Settings) -> None:
    collection = get_report_collection(settings)
    delete_report_vectors(collection, "ACME", "FY2026")
    collection.upsert(
        ids=["ACME:FY2026:0", "ACME:FY2026:1"],
        embeddings=[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
        documents=["export demand revenue", "order book contracts"],
        metadatas=[
            {
                "symbol": "ACME",
                "fiscal_year": "FY2026",
                "chunk_index": 0,
                "page_start": 1,
                "page_end": 2,
            },
            {
                "symbol": "ACME",
                "fiscal_year": "FY2026",
                "chunk_index": 1,
                "page_start": 3,
                "page_end": 4,
            },
        ],
    )
    assert collection.count() == 2
    result = collection.query(
        query_embeddings=[[1.0, 0.0, 0.0, 0.0]],
        n_results=2,
        where={"symbol": "ACME"},
        include=["documents", "metadatas", "distances"],
    )
    assert result["ids"][0][0] == "ACME:FY2026:0"
    assert result["metadatas"][0][0]["fiscal_year"] == "FY2026"
    delete_report_vectors(collection, "ACME", "FY2026")
    assert collection.count() == 0
