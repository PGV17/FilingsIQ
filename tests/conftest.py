from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from filingsiq.config import Settings
from filingsiq.db import Database
from filingsiq.nse_client import Announcement


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    base = Settings.from_env()
    data_dir = tmp_path / "data"
    return replace(
        base,
        data_dir=data_dir,
        filings_dir=data_dir / "filings",
        reports_dir=data_dir / "reports",
        llm_cache_dir=data_dir / "llm_cache",
        database_path=data_dir / "filingsiq.sqlite3",
        chroma_dir=data_dir / "chroma",
        gemini_api_key="test-key",
        kafka_bootstrap_servers=None,
        redis_url=None,
        report_chunk_size=300,
        report_chunk_overlap=50,
    )


@pytest.fixture
def database(settings: Settings) -> Database:
    return Database(settings)


def make_filing(
    *,
    seq_id: str = "SEQ-1",
    symbol: str = "ACME",
    company: str = "Acme Industries Limited",
    desc: str = "Award of Order / Receipt of Order",
    attachment_text: str = "Received a work order for supply of equipment",
    filed_at: datetime | None = None,
    pdf_url: str = "https://example.test/announcement.pdf",
    has_xbrl: bool = False,
) -> Announcement:
    return Announcement(
        seq_id=seq_id,
        symbol=symbol,
        company=company,
        isin="INE000A01001",
        desc=desc,
        attachment_text=attachment_text,
        pdf_url=pdf_url,
        filed_at=filed_at
        or datetime(2026, 12, 11, 10, 30, tzinfo=ZoneInfo("Asia/Kolkata")),
        has_xbrl=has_xbrl,
    )


@pytest.fixture
def filing_factory():
    return make_filing
