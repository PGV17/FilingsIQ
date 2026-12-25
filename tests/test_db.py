from __future__ import annotations

import sqlite3
from pathlib import Path

from filingsiq.config import Settings
from filingsiq.db import Database, build_fts_query
from filingsiq.filtering import classify_filing


def test_migrates_old_filings_schema(settings: Settings) -> None:
    settings.database_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(settings.database_path)
    connection.executescript(
        """
        CREATE TABLE filings (
            seq_id TEXT PRIMARY KEY,
            symbol TEXT NOT NULL,
            company TEXT NOT NULL,
            isin TEXT,
            description TEXT NOT NULL DEFAULT '',
            filed_at TEXT NOT NULL,
            pdf_url TEXT NOT NULL DEFAULT '',
            pdf_path TEXT,
            text_path TEXT,
            status TEXT NOT NULL DEFAULT 'new',
            error TEXT
        );
        CREATE TABLE reports (
            symbol TEXT NOT NULL,
            fiscal_year TEXT NOT NULL,
            pdf_path TEXT,
            pages INTEGER,
            status TEXT NOT NULL DEFAULT 'new',
            PRIMARY KEY (symbol, fiscal_year)
        );
        INSERT INTO filings (seq_id, symbol, company, filed_at, status)
        VALUES ('OLD-1', 'OLD', 'Old Co', '2026-12-01T10:00:00+05:30', 'done');
        """
    )
    connection.commit()
    connection.close()

    database = Database(settings)
    with database.connect() as conn:
        filing_columns = {
            row["name"] for row in conn.execute("PRAGMA table_info(filings)")
        }
        report_columns = {
            row["name"] for row in conn.execute("PRAGMA table_info(reports)")
        }
    assert {"attachment_text", "has_xbrl", "is_order_candidate", "tags"} <= filing_columns
    assert {"title", "source_url", "text_path", "chunk_count"} <= report_columns
    assert database.get_filing("OLD-1") is not None


def test_all_announcements_fts_and_order_dedup(
    database: Database, settings: Settings, filing_factory
) -> None:
    filing = filing_factory()
    candidate, tags = classify_filing(filing, settings)
    assert candidate is True
    assert "order" in tags
    assert "order_category" in tags

    database.record_discovered(
        filing, is_order_candidate=candidate, tags=tags
    )
    assert database.get_status(filing.seq_id) == "discovered"
    text = (
        "ACME Industries received a work order from NHAI for supply of "
        "highway tolling equipment worth INR 100 crore."
    )
    database.record_pdf_ready(
        filing,
        pdf_path=Path("data/filings/acme.pdf"),
        text_path=Path("data/filings/acme.txt"),
        text=text,
        source="pymupdf",
        is_scanned=False,
        is_order_candidate=True,
        tags=tags,
    )
    assert database.get_status(filing.seq_id) == "downloaded"
    hits = database.search_filings("highway equipment", symbol="ACME")
    assert [row["seq_id"] for row in hits] == [filing.seq_id]
    assert "highway" in hits[0]["excerpt"].lower()

    order = {
        "is_order": True,
        "order_value": 100.0,
        "unit": "crore",
        "currency": "INR",
        "customer": "NHAI",
        "customer_type": "government",
        "geography": "domestic",
        "order_type": "new_order",
        "product_or_service": "Highway tolling equipment",
        "execution_period": "12 months",
        "evidence_quote": "work order worth INR 100 crore",
        "confidence": "high",
    }
    needs_review, duplicate_of = database.record_extracted(
        filing,
        order=order,
        order_value_inr_cr=100.0,
        review_reasons=[],
        text_path=Path("data/filings/acme.txt"),
        pdf_path=Path("data/filings/acme.pdf"),
        tags=tags,
    )
    assert needs_review is False
    assert duplicate_of is None
    assert database.get_status(filing.seq_id) == "done"
    assert database.get_order(filing.seq_id)["is_order"] == 1

    # A second filing with the same company, day, and value is flagged duplicate.
    second = filing_factory(seq_id="SEQ-2", attachment_text="Repeat order intimation")
    database.record_discovered(second, is_order_candidate=True, tags=tags)
    database.record_extracted(
        second,
        order=order,
        order_value_inr_cr=100.0,
        review_reasons=[],
        tags=tags,
    )
    needs_review_2, duplicate_of_2 = database.record_extracted(
        second,
        order=order,
        order_value_inr_cr=100.0,
        review_reasons=[],
        tags=tags,
    )
    assert needs_review_2 is True
    assert duplicate_of_2 == filing.seq_id

    # Non-order announcements are also indexed and searchable.
    other = filing_factory(
        seq_id="SEQ-3",
        symbol="NONORD",
        desc="Board Meeting",
        attachment_text="Board meeting to consider quarterly results",
    )
    non_candidate, non_tags = classify_filing(other, settings)
    assert non_candidate is False
    database.record_discovered(
        other, is_order_candidate=False, tags=non_tags
    )
    database.record_pdf_ready(
        other,
        pdf_path=None,
        text_path=None,
        text="Notice of board meeting to approve audited financial results.",
        source="pymupdf",
        is_scanned=False,
        is_order_candidate=False,
        tags=non_tags,
    )
    assert database.get_status(other.seq_id) == "indexed"
    assert database.search_filings("audited financial results")[0]["seq_id"] == "SEQ-3"


def test_report_chunks_fts_and_watchlist_alerts(database: Database) -> None:
    database.upsert_report(
        symbol="acme",
        fiscal_year="FY2026",
        title="Annual Report 2026",
        status="indexing",
        pages=2,
    )
    database.replace_report_chunks(
        symbol="ACME",
        fiscal_year="FY2026",
        chunks=[
            {"chunk_index": 0, "page_start": 1, "page_end": 1, "text": "Revenue grew strongly on export demand."},
            {"chunk_index": 1, "page_start": 2, "page_end": 2, "text": "Order book increased with new contracts."},
        ],
    )
    report = database.get_report("ACME", "FY2026")
    assert report["status"] == "done"
    assert report["chunk_count"] == 2
    hits = database.search_report_fts("export demand", symbol="ACME")
    assert len(hits) == 1
    assert hits[0]["chunk_index"] == 0

    watchlist_id = database.create_watchlist("Large orders")
    item_id = database.add_watchlist_item(
        watchlist_id=watchlist_id,
        symbol="ACME",
        min_value_inr_cr=50.0,
    )
    first = database.create_alert(
        watchlist_id=watchlist_id,
        watchlist_item_id=item_id,
        seq_id="SEQ-1",
        symbol="ACME",
        message="ACME order",
        order_value_inr_cr=100.0,
    )
    second = database.create_alert(
        watchlist_id=watchlist_id,
        watchlist_item_id=item_id,
        seq_id="SEQ-1",
        symbol="ACME",
        message="ACME order duplicate",
        order_value_inr_cr=100.0,
    )
    assert first is not None
    assert second is None
    assert len(database.list_alerts()) == 1


def test_build_fts_query_is_safe() -> None:
    assert build_fts_query("order / contract?") == '"order" OR "contract"'
    assert build_fts_query("  ??? ") == ""


def test_legal_order_description_is_not_tagged_as_commercial_candidate(
    settings: Settings, filing_factory
) -> None:
    legal = filing_factory(
        seq_id="LEGAL-1",
        desc="Action(s) initiated or orders passed",
        attachment_text="GST order passed by authority for penalty payment",
    )
    candidate, tags = classify_filing(legal, settings)
    assert candidate is False
    assert "order" not in tags
    assert "regulatory" in tags

    genuine = filing_factory(
        seq_id="ORDER-1",
        desc="Bagging/Receiving of orders/contracts",
        attachment_text="Company received a purchase order worth INR 50 crore",
    )
    candidate_2, tags_2 = classify_filing(genuine, settings)
    assert candidate_2 is True
    assert "order_category" in tags_2
