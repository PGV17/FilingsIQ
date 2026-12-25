"""On-demand general analysis for any ingested filing."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from filingsiq.config import Settings
from filingsiq.db import Database
from filingsiq.extractor import (
    ExtractJsonCallable,
    analyze_filing_document,
)
from filingsiq.llm import extract_json
from filingsiq.nse_client import Announcement
from filingsiq.pdf_store import FilingDocument


def analyze_filing(
    settings: Settings,
    seq_id: str,
    *,
    database: Database | None = None,
    extractor: ExtractJsonCallable = extract_json,
) -> dict:
    database = database or Database(settings)
    detail = database.get_filing_detail(seq_id)
    if detail is None:
        raise ValueError(f"Unknown filing seq_id: {seq_id}")
    text_row = detail.get("text")
    if not text_row:
        raise ValueError(
            f"Filing {seq_id} has no extracted text yet. Ingest and index it first."
        )
    text_path = Path(detail["text_path"]) if detail.get("text_path") else None
    if text_path is None or not text_path.exists():
        raise ValueError(f"Extracted text file is missing for filing {seq_id}")
    char_count = int(text_row.get("char_count") or 0)
    is_scanned = char_count < settings.pdf_min_text_chars
    filed_at = datetime.fromisoformat(str(detail["filed_at"]))
    filing = Announcement(
        seq_id=str(detail["seq_id"]),
        symbol=str(detail["symbol"]),
        company=str(detail["company"]),
        isin=detail.get("isin"),
        desc=str(detail.get("description") or ""),
        attachment_text=str(detail.get("attachment_text") or ""),
        pdf_url=str(detail.get("pdf_url") or ""),
        filed_at=filed_at,
        has_xbrl=bool(detail.get("has_xbrl")),
    )
    document = FilingDocument(
        filing=filing,
        download_status="cached",
        text_status="scanned" if is_scanned else "extracted",
        pdf_path=Path(detail["pdf_path"]) if detail.get("pdf_path") else None,
        text_path=text_path,
        content_type=None,
        size_bytes=0,
        pages=None,
        text_chars=char_count,
        extraction_method=str(text_row.get("source") or "pymupdf"),
        is_scanned=is_scanned,
        error=None,
    )
    analysis = analyze_filing_document(document, extractor=extractor)
    database.save_filing_analysis(
        seq_id,
        summary=analysis.summary,
        key_points=list(analysis.key_points),
        model=settings.extraction_model,
    )
    return {
        "seq_id": seq_id,
        "symbol": filing.symbol,
        "company": filing.company,
        "filing_type": analysis.filing_type,
        "summary": analysis.summary,
        "key_points": analysis.key_points,
    }
