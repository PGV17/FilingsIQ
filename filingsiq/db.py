"""SQLite source of truth for filings, filing text, orders, and reports."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterator

from filingsiq.config import Settings
from filingsiq.nse_client import Announcement

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS filings (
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

CREATE TABLE IF NOT EXISTS filing_texts (
    seq_id TEXT PRIMARY KEY REFERENCES filings(seq_id) ON DELETE CASCADE,
    text TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'pymupdf',
    char_count INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS orders (
    seq_id TEXT PRIMARY KEY REFERENCES filings(seq_id) ON DELETE CASCADE,
    is_order INTEGER NOT NULL CHECK (is_order IN (0, 1)),
    order_value REAL,
    unit TEXT,
    currency TEXT,
    customer TEXT,
    customer_type TEXT NOT NULL,
    geography TEXT NOT NULL,
    order_type TEXT NOT NULL,
    product_or_service TEXT,
    execution_period TEXT,
    evidence_quote TEXT,
    confidence TEXT NOT NULL,
    order_value_inr_cr REAL,
    needs_review INTEGER NOT NULL DEFAULT 0 CHECK (needs_review IN (0, 1)),
    duplicate_of TEXT REFERENCES orders(seq_id) ON DELETE SET NULL,
    extracted_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS reports (
    symbol TEXT NOT NULL,
    fiscal_year TEXT NOT NULL,
    pdf_url TEXT,
    pdf_path TEXT,
    pages INTEGER,
    status TEXT NOT NULL DEFAULT 'new',
    PRIMARY KEY (symbol, fiscal_year)
);

CREATE INDEX IF NOT EXISTS idx_filings_symbol_filed_at
    ON filings(symbol, filed_at);
CREATE INDEX IF NOT EXISTS idx_filings_filed_at
    ON filings(filed_at);
CREATE INDEX IF NOT EXISTS idx_orders_needs_review
    ON orders(needs_review);

CREATE VIRTUAL TABLE IF NOT EXISTS filing_fts USING fts5(
    seq_id UNINDEXED,
    symbol,
    company,
    description,
    body,
    tokenize = 'unicode61 remove_diacritics 2'
);

PRAGMA user_version = 1;
"""


class Database:
    """Small data-access layer with idempotent writes."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings.from_env()
        self.path = self.settings.database_path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=30.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 30000")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialize(self) -> None:
        with self.connect() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(SCHEMA_SQL)

    def healthcheck(self) -> bool:
        with self.connect() as connection:
            row = connection.execute("SELECT 1 AS ok").fetchone()
        return bool(row and row["ok"] == 1)

    def upsert_filing(
        self,
        filing: Announcement,
        *,
        pdf_path: Path | None = None,
        text_path: Path | None = None,
        status: str = "new",
        error: str | None = None,
    ) -> None:
        with self.connect() as connection:
            connection.execute(
                """
                INSERT INTO filings (
                    seq_id, symbol, company, isin, description, filed_at,
                    pdf_url, pdf_path, text_path, status, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(seq_id) DO UPDATE SET
                    symbol = excluded.symbol,
                    company = excluded.company,
                    isin = excluded.isin,
                    description = excluded.description,
                    filed_at = excluded.filed_at,
                    pdf_url = excluded.pdf_url,
                    pdf_path = COALESCE(excluded.pdf_path, filings.pdf_path),
                    text_path = COALESCE(excluded.text_path, filings.text_path),
                    status = CASE
                        WHEN filings.status = 'done' THEN filings.status
                        ELSE excluded.status
                    END,
                    error = CASE
                        WHEN filings.status = 'done' THEN filings.error
                        ELSE excluded.error
                    END
                """,
                (
                    filing.seq_id,
                    filing.symbol,
                    filing.company,
                    filing.isin,
                    filing.desc,
                    filing.filed_at.isoformat(),
                    filing.pdf_url,
                    str(pdf_path) if pdf_path else None,
                    str(text_path) if text_path else None,
                    status,
                    error,
                ),
            )

    def get_filing(self, seq_id: str) -> dict[str, Any] | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT * FROM filings WHERE seq_id = ?", (seq_id,)
            ).fetchone()
        return dict(row) if row else None

    def get_status(self, seq_id: str) -> str | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT status FROM filings WHERE seq_id = ?", (seq_id,)
            ).fetchone()
        return str(row["status"]) if row else None

    def is_done(self, seq_id: str) -> bool:
        return self.get_status(seq_id) == "done"

    def save_filing_text(
        self, seq_id: str, text: str, *, source: str = "pymupdf"
    ) -> None:
        with self.connect() as connection:
            filing = connection.execute(
                "SELECT seq_id FROM filings WHERE seq_id = ?", (seq_id,)
            ).fetchone()
            if filing is None:
                raise ValueError(f"Unknown filing seq_id: {seq_id}")
            connection.execute(
                """
                INSERT INTO filing_texts (seq_id, text, source, char_count)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(seq_id) DO UPDATE SET
                    text = excluded.text,
                    source = excluded.source,
                    char_count = excluded.char_count
                """,
                (seq_id, text, source, len(text.strip())),
            )
            self._reindex_fts(connection, seq_id)

    def _reindex_fts(
        self, connection: sqlite3.Connection, seq_id: str
    ) -> None:
        row = connection.execute(
            """
            SELECT f.seq_id, f.symbol, f.company, f.description,
                   COALESCE(t.text, '') AS body
            FROM filings f
            LEFT JOIN filing_texts t ON t.seq_id = f.seq_id
            WHERE f.seq_id = ?
            """,
            (seq_id,),
        ).fetchone()
        connection.execute(
            "DELETE FROM filing_fts WHERE seq_id = ?", (seq_id,)
        )
        if row is not None:
            connection.execute(
                """
                INSERT INTO filing_fts (seq_id, symbol, company, description, body)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    row["seq_id"],
                    row["symbol"],
                    row["company"],
                    row["description"],
                    row["body"],
                ),
            )

    def get_filing_text(self, seq_id: str) -> str | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT text FROM filing_texts WHERE seq_id = ?", (seq_id,)
            ).fetchone()
        return str(row["text"]) if row else None

    def search_filings(self, query: str, *, limit: int = 10) -> list[dict[str, Any]]:
        """Keyword search over cached filing text for Stage 3 verification."""
        if not query.strip():
            raise ValueError("Search query must not be empty")
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT f.seq_id, f.symbol, f.company, f.filed_at, f.pdf_url,
                       snippet(filing_fts, 4, '[', ']', '...', 24) AS excerpt,
                       bm25(filing_fts) AS score
                FROM filing_fts
                JOIN filings f ON f.seq_id = filing_fts.seq_id
                WHERE filing_fts MATCH ?
                ORDER BY bm25(filing_fts), f.filed_at DESC
                LIMIT ?
                """,
                (query, limit),
            ).fetchall()
        return [dict(row) for row in rows]

    def mark_done(self, seq_id: str) -> None:
        with self.connect() as connection:
            connection.execute(
                "UPDATE filings SET status = 'done', error = NULL WHERE seq_id = ?",
                (seq_id,),
            )

    def mark_failed(self, seq_id: str, error: str) -> None:
        with self.connect() as connection:
            connection.execute(
                "UPDATE filings SET status = 'failed', error = ? WHERE seq_id = ?",
                (error[:2000], seq_id),
            )

    def find_duplicate_order(
        self,
        *,
        symbol: str,
        filed_on: date,
        order_value: float,
        unit: str | None,
        currency: str | None,
        exclude_seq_id: str,
    ) -> str | None:
        """Find an earlier order with the same company, day, value, and unit."""
        with self.connect() as connection:
            row = connection.execute(
                """
                SELECT o.seq_id
                FROM orders o
                JOIN filings f ON f.seq_id = o.seq_id
                WHERE f.symbol = ?
                  AND date(f.filed_at) = ?
                  AND o.is_order = 1
                  AND o.order_value IS NOT NULL
                  AND ABS(o.order_value - ?) < 0.0000001
                  AND COALESCE(o.unit, '') = COALESCE(?, '')
                  AND COALESCE(o.currency, '') = COALESCE(?, '')
                  AND o.seq_id <> ?
                ORDER BY f.filed_at, o.seq_id
                LIMIT 1
                """,
                (
                    symbol,
                    filed_on.isoformat(),
                    order_value,
                    unit,
                    currency,
                    exclude_seq_id,
                ),
            ).fetchone()
        return str(row["seq_id"]) if row else None

    def save_order(
        self,
        *,
        seq_id: str,
        is_order: bool,
        order_value: float | None,
        unit: str | None,
        currency: str | None,
        customer: str | None,
        customer_type: str,
        geography: str,
        order_type: str,
        product_or_service: str | None,
        execution_period: str | None,
        evidence_quote: str | None,
        confidence: str,
        order_value_inr_cr: float | None,
        needs_review: bool,
        duplicate_of: str | None,
        extracted_at: datetime,
    ) -> None:
        with self.connect() as connection:
            connection.execute(
                """
                INSERT INTO orders (
                    seq_id, is_order, order_value, unit, currency, customer,
                    customer_type, geography, order_type, product_or_service,
                    execution_period, evidence_quote, confidence,
                    order_value_inr_cr, needs_review, duplicate_of, extracted_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(seq_id) DO UPDATE SET
                    is_order = excluded.is_order,
                    order_value = excluded.order_value,
                    unit = excluded.unit,
                    currency = excluded.currency,
                    customer = excluded.customer,
                    customer_type = excluded.customer_type,
                    geography = excluded.geography,
                    order_type = excluded.order_type,
                    product_or_service = excluded.product_or_service,
                    execution_period = excluded.execution_period,
                    evidence_quote = excluded.evidence_quote,
                    confidence = excluded.confidence,
                    order_value_inr_cr = excluded.order_value_inr_cr,
                    needs_review = excluded.needs_review,
                    duplicate_of = excluded.duplicate_of,
                    extracted_at = excluded.extracted_at
                """,
                (
                    seq_id,
                    int(is_order),
                    order_value,
                    unit,
                    currency,
                    customer,
                    customer_type,
                    geography,
                    order_type,
                    product_or_service,
                    execution_period,
                    evidence_quote,
                    confidence,
                    order_value_inr_cr,
                    int(needs_review),
                    duplicate_of,
                    extracted_at.isoformat(),
                ),
            )

    def get_order(self, seq_id: str) -> dict[str, Any] | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT * FROM orders WHERE seq_id = ?", (seq_id,)
            ).fetchone()
        return dict(row) if row else None

    def list_orders_for_date(self, day: date) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT f.seq_id, f.symbol, f.company, f.filed_at, f.pdf_url,
                       o.*
                FROM orders o
                JOIN filings f ON f.seq_id = o.seq_id
                WHERE date(f.filed_at) = ?
                ORDER BY f.filed_at, f.seq_id
                """,
                (day.isoformat(),),
            ).fetchall()
        return [dict(row) for row in rows]

    def counts(self) -> dict[str, int]:
        with self.connect() as connection:
            return {
                "filings": int(
                    connection.execute("SELECT COUNT(*) FROM filings").fetchone()[0]
                ),
                "done": int(
                    connection.execute(
                        "SELECT COUNT(*) FROM filings WHERE status = 'done'"
                    ).fetchone()[0]
                ),
                "failed": int(
                    connection.execute(
                        "SELECT COUNT(*) FROM filings WHERE status = 'failed'"
                    ).fetchone()[0]
                ),
                "orders": int(
                    connection.execute(
                        "SELECT COUNT(*) FROM orders WHERE is_order = 1"
                    ).fetchone()[0]
                ),
                "needs_review": int(
                    connection.execute(
                        "SELECT COUNT(*) FROM orders WHERE needs_review = 1"
                    ).fetchone()[0]
                ),
                "fts_rows": int(
                    connection.execute("SELECT COUNT(*) FROM filing_fts").fetchone()[0]
                ),
            }

    def reset_for_reprocessing(self, seq_id: str) -> None:
        """Allow explicit reprocessing after extraction instructions change."""
        with self.connect() as connection:
            connection.execute(
                """
                UPDATE filings
                SET status = 'new', error = NULL
                WHERE seq_id = ?
                """,
                (seq_id,),
            )
            connection.execute("DELETE FROM orders WHERE seq_id = ?", (seq_id,))
            connection.execute("DELETE FROM filing_texts WHERE seq_id = ?", (seq_id,))
            connection.execute("DELETE FROM filing_fts WHERE seq_id = ?", (seq_id,))
