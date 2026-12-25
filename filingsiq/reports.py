"""Annual-report PDF ingestion, chunking, and Chroma indexing."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

from filingsiq.config import Settings
from filingsiq.db import Database
from filingsiq.embeddings import Embedder, FastEmbedder
from filingsiq.pdf_store import PDFExtractionError, extract_pdf_text
from filingsiq.vector_store import (
    delete_report_vectors,
    get_report_collection,
    report_chunk_id,
)

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ReportIngestResult:
    symbol: str
    fiscal_year: str
    pages: int
    chunks: int
    embedded: int
    pdf_path: str
    text_path: str


def _extract_pages_with_pymupdf(path: Path) -> list[str]:
    import pymupdf

    with pymupdf.open(path) as document:
        if document.page_count <= 0:
            raise PDFExtractionError("PDF has no pages")
        return [page.get_text("text") or "" for page in document]


def extract_report_pages(path: Path) -> tuple[list[str], str]:
    """Return page texts and extraction method for a report PDF."""
    try:
        return _extract_pages_with_pymupdf(path), "pymupdf"
    except Exception as pymupdf_error:
        logger.warning(
            "PyMuPDF report extraction failed for %s (%s); trying pdfplumber",
            path.name,
            pymupdf_error,
        )
        try:
            text, pages, method = extract_pdf_text(path)
            return [text] * max(1, pages), method
        except Exception as exc:
            raise PDFExtractionError(
                f"Could not extract report PDF {path}: {exc}"
            ) from exc


def chunk_pages(
    pages: list[str],
    *,
    chunk_size: int = 1200,
    overlap: int = 200,
) -> list[dict[str, Any]]:
    """Build overlapping character chunks while preserving page bounds."""
    if chunk_size < 100:
        raise ValueError("chunk_size must be at least 100")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between 0 and chunk_size")

    parts: list[str] = []
    page_ranges: list[tuple[int, int, int]] = []
    offset = 0
    for page_number, text in enumerate(pages, start=1):
        cleaned = re.sub(r"[ \t]+", " ", text or "").strip()
        if not cleaned:
            continue
        if parts:
            parts.append("\n\n")
            offset += 2
        start = offset
        parts.append(cleaned)
        offset += len(cleaned)
        page_ranges.append((start, offset, page_number))
    flat = "".join(parts)
    if not flat.strip():
        return []

    step = chunk_size - overlap
    chunks: list[dict[str, Any]] = []
    start = 0
    while start < len(flat):
        end = min(start + chunk_size, len(flat))
        text = flat[start:end].strip()
        if text:
            overlapping = [
                page
                for page_start, page_end, page in page_ranges
                if page_end > start and page_start < end
            ]
            if not overlapping:
                overlapping = [1]
            chunks.append(
                {
                    "chunk_index": len(chunks),
                    "page_start": min(overlapping),
                    "page_end": max(overlapping),
                    "text": text,
                }
            )
        if end >= len(flat):
            break
        start += step
    return chunks


def download_report_pdf(
    url: str,
    destination: Path,
    *,
    timeout_seconds: float = 60.0,
    max_bytes: int = 100 * 1024 * 1024,
) -> Path:
    """Download a public report PDF to a local path."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    temporary.unlink(missing_ok=True)
    try:
        with requests.get(
            url,
            timeout=timeout_seconds,
            stream=True,
            headers={"User-Agent": "Mozilla/5.0 FilingsIQ/0.1"},
        ) as response:
            response.raise_for_status()
            total = 0
            with temporary.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=65536):
                    if not chunk:
                        continue
                    total += len(chunk)
                    if total > max_bytes:
                        raise ValueError(
                            f"Report download exceeded {max_bytes} bytes"
                        )
                    handle.write(chunk)
        with temporary.open("rb") as handle:
            if handle.read(4) != b"%PDF":
                raise ValueError("Downloaded report does not start with %PDF")
        temporary.replace(destination)
        return destination
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def ingest_report_pdf(
    settings: Settings,
    *,
    symbol: str,
    fiscal_year: str,
    pdf_path: Path,
    title: str | None = None,
    source_url: str | None = None,
    database: Database | None = None,
    embedder: Embedder | None = None,
    collection: Any | None = None,
) -> ReportIngestResult:
    """Parse, chunk, embed, and key a report for hybrid retrieval."""
    symbol = symbol.strip().upper()
    fiscal_year = fiscal_year.strip()
    if not symbol:
        raise ValueError("symbol must not be blank")
    if not fiscal_year:
        raise ValueError("fiscal_year must not be blank")
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(pdf_path)
    database = database or Database(settings)
    database.upsert_report(
        symbol=symbol,
        fiscal_year=fiscal_year,
        title=title,
        source_url=source_url,
        pdf_path=pdf_path,
        status="processing",
    )
    try:
        pages, method = extract_report_pages(pdf_path)
        chunks = chunk_pages(
            pages,
            chunk_size=settings.report_chunk_size,
            overlap=settings.report_chunk_overlap,
        )
        if not chunks:
            raise ValueError("No extractable text found in report PDF")
        settings.reports_dir.mkdir(parents=True, exist_ok=True)
        text_path = settings.reports_dir / f"{symbol}_{fiscal_year}.txt"
        text_path.write_text(
            "\n\n".join(f"--- Page {i} ---\n{text}" for i, text in enumerate(pages, 1)),
            encoding="utf-8",
        )
        embedder = embedder or FastEmbedder(settings)
        vectors = embedder.embed_texts([chunk["text"] for chunk in chunks])
        if len(vectors) != len(chunks):
            raise RuntimeError("Embedding count does not match chunk count")
        collection = collection or get_report_collection(settings)
        delete_report_vectors(collection, symbol, fiscal_year)
        ids = [
            report_chunk_id(symbol, fiscal_year, int(chunk["chunk_index"]))
            for chunk in chunks
        ]
        metadatas = [
            {
                "symbol": symbol,
                "fiscal_year": fiscal_year,
                "chunk_index": int(chunk["chunk_index"]),
                "page_start": chunk.get("page_start"),
                "page_end": chunk.get("page_end"),
                "method": method,
            }
            for chunk in chunks
        ]
        collection.upsert(
            ids=ids,
            embeddings=vectors,
            documents=[chunk["text"] for chunk in chunks],
            metadatas=metadatas,
        )
        database.upsert_report(
            symbol=symbol,
            fiscal_year=fiscal_year,
            title=title,
            source_url=source_url,
            pdf_path=pdf_path,
            text_path=text_path,
            pages=len(pages),
            status="indexing",
        )
        database.replace_report_chunks(
            symbol=symbol,
            fiscal_year=fiscal_year,
            chunks=chunks,
        )
        logger.info(
            "Ingested report %s %s: pages=%d chunks=%d method=%s",
            symbol,
            fiscal_year,
            len(pages),
            len(chunks),
            method,
        )
        return ReportIngestResult(
            symbol=symbol,
            fiscal_year=fiscal_year,
            pages=len(pages),
            chunks=len(chunks),
            embedded=len(vectors),
            pdf_path=str(pdf_path),
            text_path=str(text_path),
        )
    except Exception as exc:
        database.upsert_report(
            symbol=symbol,
            fiscal_year=fiscal_year,
            title=title,
            source_url=source_url,
            pdf_path=pdf_path,
            status="failed",
            error=str(exc),
        )
        raise
