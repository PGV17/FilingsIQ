"""SQLite source of truth for filings, text, orders, reports, and alerts."""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import contextmanager
from datetime import UTC, date, datetime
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
    attachment_text TEXT NOT NULL DEFAULT '',
    has_xbrl INTEGER NOT NULL DEFAULT 0,
    is_order_candidate INTEGER NOT NULL DEFAULT 0,
    tags TEXT NOT NULL DEFAULT '[]',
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

CREATE TABLE IF NOT EXISTS filing_analyses (
    seq_id TEXT PRIMARY KEY REFERENCES filings(seq_id) ON DELETE CASCADE,
    summary TEXT NOT NULL,
    key_points TEXT NOT NULL DEFAULT '[]',
    model TEXT,
    analyzed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS reports (
    symbol TEXT NOT NULL,
    fiscal_year TEXT NOT NULL,
    title TEXT,
    source_url TEXT,
    pdf_path TEXT,
    text_path TEXT,
    pages INTEGER,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    ingested_at TEXT,
    status TEXT NOT NULL DEFAULT 'new',
    PRIMARY KEY (symbol, fiscal_year)
);

CREATE TABLE IF NOT EXISTS report_chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    fiscal_year TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    page_start INTEGER,
    page_end INTEGER,
    text TEXT NOT NULL,
    char_count INTEGER NOT NULL DEFAULT 0,
    UNIQUE(symbol, fiscal_year, chunk_index)
);

CREATE TABLE IF NOT EXISTS watchlists (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS watchlist_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    watchlist_id INTEGER NOT NULL REFERENCES watchlists(id) ON DELETE CASCADE,
    symbol TEXT,
    min_value_inr_cr REAL,
    keyword TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    watchlist_id INTEGER,
    watchlist_item_id INTEGER,
    seq_id TEXT NOT NULL,
    symbol TEXT,
    message TEXT NOT NULL,
    order_value_inr_cr REAL,
    created_at TEXT NOT NULL,
    read_at TEXT,
    UNIQUE(watchlist_item_id, seq_id)
);
"""

_INDEX_AND_FTS_SQL = """
CREATE INDEX IF NOT EXISTS idx_filings_symbol_filed_at
    ON filings(symbol, filed_at);
CREATE INDEX IF NOT EXISTS idx_filings_filed_at
    ON filings(filed_at);
CREATE INDEX IF NOT EXISTS idx_filings_status
    ON filings(status);
CREATE INDEX IF NOT EXISTS idx_filings_order_candidate
    ON filings(is_order_candidate);
CREATE INDEX IF NOT EXISTS idx_orders_needs_review
    ON orders(needs_review);
CREATE INDEX IF NOT EXISTS idx_orders_symbol_value
    ON orders(is_order, order_value_inr_cr);
CREATE INDEX IF NOT EXISTS idx_report_chunks_report
    ON report_chunks(symbol, fiscal_year);
CREATE INDEX IF NOT EXISTS idx_alerts_created
    ON alerts(created_at, id);

CREATE VIRTUAL TABLE IF NOT EXISTS filing_fts USING fts5(
    seq_id UNINDEXED,
    symbol,
    company,
    description,
    body,
    tokenize = 'unicode61 remove_diacritics 2'
);

CREATE VIRTUAL TABLE IF NOT EXISTS report_fts USING fts5(
    symbol,
    fiscal_year,
    chunk_index UNINDEXED,
    text,
    tokenize = 'unicode61 remove_diacritics 2'
);
"""

_FILINGS_MIGRATIONS: tuple[tuple[str, str], ...] = (
    ("attachment_text", "TEXT NOT NULL DEFAULT ''"),
    ("has_xbrl", "INTEGER NOT NULL DEFAULT 0"),
    ("is_order_candidate", "INTEGER NOT NULL DEFAULT 0"),
    ("tags", "TEXT NOT NULL DEFAULT '[]'"),
)

_REPORTS_MIGRATIONS: tuple[tuple[str, str], ...] = (
    ("title", "TEXT"),
    ("source_url", "TEXT"),
    ("text_path", "TEXT"),
    ("chunk_count", "INTEGER NOT NULL DEFAULT 0"),
    ("error", "TEXT"),
    ("ingested_at", "TEXT"),
)


def build_fts_query(query: str) -> str:
    """Turn free text into a safe OR query for SQLite FTS5."""
    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9._-]*", query)
    if not tokens:
        return ""
    clean = [token.replace('"', "") for token in tokens if token.strip()]
    if not clean:
        return ""
    return " OR ".join(f'"{token}"' for token in clean[:20])


def _filing_params(
    filing: Announcement,
    *,
    is_order_candidate: bool,
    tags: tuple[str, ...] | list[str],
) -> tuple[Any, ...]:
    return (
        filing.seq_id,
        filing.symbol,
        filing.company,
        filing.isin,
        filing.desc,
        filing.attachment_text,
        int(filing.has_xbrl),
        int(is_order_candidate),
        json.dumps(list(dict.fromkeys(tags)), ensure_ascii=False),
        filing.filed_at.isoformat(),
        filing.pdf_url,
    )


class Database:
    """Small data-access layer with idempotent writes and schema upgrades."""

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
            self._ensure_columns(connection, "filings", _FILINGS_MIGRATIONS)
            self._ensure_columns(connection, "reports", _REPORTS_MIGRATIONS)
            connection.executescript(_INDEX_AND_FTS_SQL)
            connection.execute("PRAGMA user_version = 2")

    @staticmethod
    def _ensure_columns(
        connection: sqlite3.Connection,
        table: str,
        columns: tuple[tuple[str, str], ...],
    ) -> None:
        existing = {
            str(row["name"])
            for row in connection.execute(f"PRAGMA table_info({table})")
        }
        for name, definition in columns:
            if name not in existing:
                connection.execute(
                    f"ALTER TABLE {table} ADD COLUMN {name} {definition}"
                )

    def healthcheck(self) -> bool:
        with self.connect() as connection:
            row = connection.execute("SELECT 1 AS ok").fetchone()
        return bool(row and row["ok"] == 1)

    # ------------------------------------------------------------------
    # Filings and text
    # ------------------------------------------------------------------

    def upsert_filing(
        self,
        filing: Announcement,
        *,
        pdf_path: Path | None = None,
        text_path: Path | None = None,
        status: str = "new",
        error: str | None = None,
        is_order_candidate: bool = False,
        tags: tuple[str, ...] | list[str] = (),
    ) -> None:
        with self.connect() as connection:
            connection.execute(
                """
                INSERT INTO filings (
                    seq_id, symbol, company, isin, description, attachment_text,
                    has_xbrl, is_order_candidate, tags, filed_at, pdf_url,
                    pdf_path, text_path, status, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(seq_id) DO UPDATE SET
                    symbol = excluded.symbol,
                    company = excluded.company,
                    isin = excluded.isin,
                    description = excluded.description,
                    attachment_text = excluded.attachment_text,
                    has_xbrl = excluded.has_xbrl,
                    is_order_candidate = excluded.is_order_candidate,
                    tags = excluded.tags,
                    filed_at = excluded.filed_at,
                    pdf_url = excluded.pdf_url,
                    pdf_path = COALESCE(excluded.pdf_path, filings.pdf_path),
                    text_path = COALESCE(excluded.text_path, filings.text_path),
                    status = CASE
                        WHEN filings.status IN ('done', 'skipped', 'indexed')
                            THEN filings.status
                        ELSE excluded.status
                    END,
                    error = CASE
                        WHEN filings.status IN ('done', 'skipped', 'indexed')
                            THEN filings.error
                        ELSE excluded.error
                    END
                """,
                (
                    *_filing_params(
                        filing,
                        is_order_candidate=is_order_candidate,
                        tags=tags,
                    ),
                    str(pdf_path) if pdf_path else None,
                    str(text_path) if text_path else None,
                    status,
                    error,
                ),
            )
            self._reindex_fts(connection, filing.seq_id)

    def record_discovered(
        self,
        filing: Announcement,
        *,
        is_order_candidate: bool,
        tags: tuple[str, ...] | list[str] = (),
    ) -> None:
        """Persist metadata for a new announcement without regressing progress."""
        with self.connect() as connection:
            connection.execute(
                """
                INSERT INTO filings (
                    seq_id, symbol, company, isin, description, attachment_text,
                    has_xbrl, is_order_candidate, tags, filed_at, pdf_url,
                    status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'discovered')
                ON CONFLICT(seq_id) DO UPDATE SET
                    symbol = excluded.symbol,
                    company = excluded.company,
                    isin = excluded.isin,
                    description = excluded.description,
                    attachment_text = excluded.attachment_text,
                    has_xbrl = excluded.has_xbrl,
                    is_order_candidate = excluded.is_order_candidate,
                    tags = excluded.tags,
                    filed_at = excluded.filed_at,
                    pdf_url = excluded.pdf_url,
                    status = CASE
                        WHEN filings.status = 'new' THEN 'discovered'
                        ELSE filings.status
                    END
                """,
                _filing_params(
                    filing,
                    is_order_candidate=is_order_candidate,
                    tags=tags,
                ),
            )
            self._reindex_fts(connection, filing.seq_id)

    def record_pdf_ready(
        self,
        filing: Announcement,
        *,
        pdf_path: Path | None,
        text_path: Path | None,
        text: str,
        source: str,
        is_scanned: bool,
        is_order_candidate: bool,
        tags: tuple[str, ...] | list[str] = (),
    ) -> None:
        """Save PDF paths and extracted text, then advance the filing state."""
        with self.connect() as connection:
            connection.execute(
                """
                INSERT INTO filings (
                    seq_id, symbol, company, isin, description, attachment_text,
                    has_xbrl, is_order_candidate, tags, filed_at, pdf_url,
                    pdf_path, text_path, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'downloaded')
                ON CONFLICT(seq_id) DO UPDATE SET
                    symbol = excluded.symbol,
                    company = excluded.company,
                    isin = excluded.isin,
                    description = excluded.description,
                    attachment_text = excluded.attachment_text,
                    has_xbrl = excluded.has_xbrl,
                    is_order_candidate = excluded.is_order_candidate,
                    tags = excluded.tags,
                    filed_at = excluded.filed_at,
                    pdf_url = excluded.pdf_url,
                    pdf_path = COALESCE(excluded.pdf_path, filings.pdf_path),
                    text_path = COALESCE(excluded.text_path, filings.text_path)
                """,
                (
                    *_filing_params(
                        filing,
                        is_order_candidate=is_order_candidate,
                        tags=tags,
                    ),
                    str(pdf_path) if pdf_path else None,
                    str(text_path) if text_path else None,
                ),
            )
            self._save_text_conn(
                connection,
                filing.seq_id,
                text,
                source=source,
            )
            if is_order_candidate:
                new_status = "downloaded"
            else:
                new_status = "indexed"
            connection.execute(
                """
                UPDATE filings
                SET status = CASE
                        WHEN status IN ('done', 'skipped', 'indexed') THEN status
                        ELSE ?
                    END,
                    error = NULL
                WHERE seq_id = ?
                """,
                (new_status, filing.seq_id),
            )
            self._reindex_fts(connection, filing.seq_id)

    def get_filing(self, seq_id: str) -> dict[str, Any] | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT * FROM filings WHERE seq_id = ?", (seq_id,)
            ).fetchone()
        return dict(row) if row else None

    def get_filing_detail(self, seq_id: str) -> dict[str, Any] | None:
        with self.connect() as connection:
            filing = connection.execute(
                "SELECT * FROM filings WHERE seq_id = ?", (seq_id,)
            ).fetchone()
            if filing is None:
                return None
            text = connection.execute(
                "SELECT text, source, char_count FROM filing_texts WHERE seq_id = ?",
                (seq_id,),
            ).fetchone()
            order = connection.execute(
                "SELECT * FROM orders WHERE seq_id = ?", (seq_id,)
            ).fetchone()
            analysis = connection.execute(
                "SELECT * FROM filing_analyses WHERE seq_id = ?", (seq_id,)
            ).fetchone()
        result = dict(filing)
        result["text"] = dict(text) if text else None
        result["order"] = dict(order) if order else None
        result["analysis"] = dict(analysis) if analysis else None
        return result

    def get_status(self, seq_id: str) -> str | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT status FROM filings WHERE seq_id = ?", (seq_id,)
            ).fetchone()
        return str(row["status"]) if row else None

    def is_done(self, seq_id: str) -> bool:
        return self.get_status(seq_id) == "done"

    def is_skipped(self, seq_id: str) -> bool:
        return self.get_status(seq_id) == "skipped"

    def is_indexed(self, seq_id: str) -> bool:
        return self.get_status(seq_id) == "indexed"

    def is_terminal(self, seq_id: str) -> bool:
        return self.get_status(seq_id) in {"done", "skipped", "indexed"}

    def _save_text_conn(
        self,
        connection: sqlite3.Connection,
        seq_id: str,
        text: str,
        *,
        source: str,
    ) -> None:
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

    def save_filing_text(
        self, seq_id: str, text: str, *, source: str = "pymupdf"
    ) -> None:
        with self.connect() as connection:
            self._save_text_conn(connection, seq_id, text, source=source)
            self._reindex_fts(connection, seq_id)

    def _reindex_fts(
        self, connection: sqlite3.Connection, seq_id: str
    ) -> None:
        row = connection.execute(
            """
            SELECT f.seq_id, f.symbol, f.company, f.description,
                   COALESCE(t.text, '') AS body,
                   f.attachment_text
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
            body = "\n".join(
                part
                for part in (row["attachment_text"] or "", row["body"] or "")
                if part
            )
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
                    body,
                ),
            )

    def get_filing_text(self, seq_id: str) -> str | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT text FROM filing_texts WHERE seq_id = ?", (seq_id,)
            ).fetchone()
        return str(row["text"]) if row else None

    def search_filings(
        self,
        query: str,
        *,
        limit: int = 10,
        symbol: str | None = None,
        from_date: date | None = None,
        to_date: date | None = None,
    ) -> list[dict[str, Any]]:
        """Search all cached filing text using SQLite FTS5."""
        if not query.strip():
            raise ValueError("Search query must not be empty")
        fts_query = build_fts_query(query)
        if not fts_query:
            return []
        clauses = ["filing_fts MATCH ?"]
        params: list[Any] = [fts_query]
        if symbol:
            clauses.append("f.symbol = ?")
            params.append(symbol.strip().upper())
        if from_date is not None:
            clauses.append("date(f.filed_at) >= ?")
            params.append(from_date.isoformat())
        if to_date is not None:
            clauses.append("date(f.filed_at) <= ?")
            params.append(to_date.isoformat())
        params.append(limit)
        sql = f"""
            SELECT f.seq_id, f.symbol, f.company, f.description, f.filed_at,
                   f.status, f.is_order_candidate, f.pdf_url,
                   snippet(filing_fts, 4, '[', ']', '...', 24) AS excerpt,
                   bm25(filing_fts) AS score
            FROM filing_fts
            JOIN filings f ON f.seq_id = filing_fts.seq_id
            WHERE {' AND '.join(clauses)}
            ORDER BY bm25(filing_fts), f.filed_at DESC
            LIMIT ?
        """
        with self.connect() as connection:
            rows = connection.execute(sql, params).fetchall()
        return [dict(row) for row in rows]

    def list_filings_for_date(self, day: date) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM filings
                WHERE date(filed_at) = ?
                ORDER BY filed_at, seq_id
                """,
                (day.isoformat(),),
            ).fetchall()
        return [dict(row) for row in rows]

    def list_filing_seq_ids(self) -> dict[str, str]:
        with self.connect() as connection:
            rows = connection.execute("SELECT seq_id, status FROM filings").fetchall()
        return {str(row["seq_id"]): str(row["status"]) for row in rows}

    def record_failure(
        self,
        filing: Announcement,
        error: str,
        *,
        terminal: bool = False,
    ) -> None:
        """Persist a PDF/extraction failure without overwriting a completed filing."""
        status = "skipped" if terminal else "failed"
        with self.connect() as connection:
            connection.execute(
                """
                INSERT INTO filings (
                    seq_id, symbol, company, isin, description, attachment_text,
                    has_xbrl, filed_at, pdf_url, status, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(seq_id) DO UPDATE SET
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
                    filing.attachment_text,
                    int(filing.has_xbrl),
                    filing.filed_at.isoformat(),
                    filing.pdf_url,
                    status,
                    error[:2000],
                ),
            )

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
            connection.execute(
                "DELETE FROM filing_analyses WHERE seq_id = ?", (seq_id,)
            )

    # ------------------------------------------------------------------
    # Orders
    # ------------------------------------------------------------------

    def _find_duplicate_conn(
        self,
        connection: sqlite3.Connection,
        *,
        symbol: str,
        filed_on: date,
        order_value: float,
        unit: str | None,
        currency: str | None,
        exclude_seq_id: str,
    ) -> str | None:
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
            return self._find_duplicate_conn(
                connection,
                symbol=symbol,
                filed_on=filed_on,
                order_value=order_value,
                unit=unit,
                currency=currency,
                exclude_seq_id=exclude_seq_id,
            )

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
            self._save_order_conn(
                connection,
                seq_id=seq_id,
                is_order=is_order,
                order_value=order_value,
                unit=unit,
                currency=currency,
                customer=customer,
                customer_type=customer_type,
                geography=geography,
                order_type=order_type,
                product_or_service=product_or_service,
                execution_period=execution_period,
                evidence_quote=evidence_quote,
                confidence=confidence,
                order_value_inr_cr=order_value_inr_cr,
                needs_review=needs_review,
                duplicate_of=duplicate_of,
                extracted_at=extracted_at,
            )

    @staticmethod
    def _save_order_conn(
        connection: sqlite3.Connection,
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

    def record_extracted(
        self,
        filing: Announcement,
        *,
        order: dict[str, Any],
        order_value_inr_cr: float | None,
        review_reasons: list[str] | tuple[str, ...],
        extracted_at: datetime | None = None,
        text_path: Path | None = None,
        pdf_path: Path | None = None,
        source: str = "pymupdf",
        is_order_candidate: bool = True,
        tags: tuple[str, ...] | list[str] = (),
    ) -> tuple[bool, str | None]:
        """Persist an extraction event atomically and return (needs_review, duplicate_of)."""
        currency = order.get("currency")
        duplicate_of: str | None = None
        reasons = list(review_reasons)
        if order["is_order"] and order.get("order_value") is not None:
            with self.connect() as connection:
                duplicate_of = self._find_duplicate_conn(
                    connection,
                    symbol=filing.symbol,
                    filed_on=filing.filed_at.date(),
                    order_value=float(order["order_value"]),
                    unit=order.get("unit"),
                    currency=currency,
                    exclude_seq_id=filing.seq_id,
                )
        if duplicate_of is not None:
            reasons.append(f"Likely duplicate of filing {duplicate_of}")

        with self.connect() as connection:
            # Ensure the parent filing exists even if events arrive out of order.
            connection.execute(
                """
                INSERT INTO filings (
                    seq_id, symbol, company, isin, description, attachment_text,
                    has_xbrl, is_order_candidate, tags, filed_at, pdf_url,
                    pdf_path, text_path, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'downloaded')
                ON CONFLICT(seq_id) DO UPDATE SET
                    pdf_path = COALESCE(?, filings.pdf_path),
                    text_path = COALESCE(?, filings.text_path)
                """,
                (
                    *_filing_params(
                        filing,
                        is_order_candidate=is_order_candidate,
                        tags=tags,
                    ),
                    str(pdf_path) if pdf_path else None,
                    str(text_path) if text_path else None,
                    str(pdf_path) if pdf_path else None,
                    str(text_path) if text_path else None,
                ),
            )
            has_text = connection.execute(
                "SELECT 1 FROM filing_texts WHERE seq_id = ?", (filing.seq_id,)
            ).fetchone()
            if has_text is None and text_path is not None:
                try:
                    text = text_path.read_text(encoding="utf-8")
                except OSError:
                    text = ""
                if text:
                    self._save_text_conn(
                        connection, filing.seq_id, text, source=source
                    )
            self._save_order_conn(
                connection,
                seq_id=filing.seq_id,
                is_order=bool(order["is_order"]),
                order_value=order.get("order_value"),
                unit=order.get("unit"),
                currency=currency,
                customer=order.get("customer"),
                customer_type=order["customer_type"],
                geography=order["geography"],
                order_type=order["order_type"],
                product_or_service=order.get("product_or_service"),
                execution_period=order.get("execution_period"),
                evidence_quote=order.get("evidence_quote"),
                confidence=order["confidence"],
                order_value_inr_cr=order_value_inr_cr,
                needs_review=bool(reasons),
                duplicate_of=duplicate_of,
                extracted_at=extracted_at or datetime.now(UTC),
            )
            connection.execute(
                "UPDATE filings SET status = 'done', error = NULL WHERE seq_id = ?",
                (filing.seq_id,),
            )
            self._reindex_fts(connection, filing.seq_id)
        return bool(reasons), duplicate_of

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

    def list_orders(
        self,
        *,
        symbol: str | None = None,
        from_date: date | None = None,
        to_date: date | None = None,
        min_value_inr_cr: float | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        clauses = ["o.is_order = 1"]
        params: list[Any] = []
        if symbol:
            clauses.append("f.symbol = ?")
            params.append(symbol.strip().upper())
        if from_date is not None:
            clauses.append("date(f.filed_at) >= ?")
            params.append(from_date.isoformat())
        if to_date is not None:
            clauses.append("date(f.filed_at) <= ?")
            params.append(to_date.isoformat())
        if min_value_inr_cr is not None:
            clauses.append("o.order_value_inr_cr >= ?")
            params.append(min_value_inr_cr)
        params.append(limit)
        with self.connect() as connection:
            rows = connection.execute(
                f"""
                SELECT f.seq_id, f.symbol, f.company, f.filed_at, f.description,
                       o.*
                FROM orders o
                JOIN filings f ON f.seq_id = o.seq_id
                WHERE {' AND '.join(clauses)}
                ORDER BY f.filed_at DESC, f.seq_id
                LIMIT ?
                """,
                params,
            ).fetchall()
        return [dict(row) for row in rows]

    def save_filing_analysis(
        self,
        seq_id: str,
        *,
        summary: str,
        key_points: list[str],
        model: str | None,
    ) -> None:
        with self.connect() as connection:
            connection.execute(
                """
                INSERT INTO filing_analyses (seq_id, summary, key_points, model, analyzed_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(seq_id) DO UPDATE SET
                    summary = excluded.summary,
                    key_points = excluded.key_points,
                    model = excluded.model,
                    analyzed_at = excluded.analyzed_at
                """,
                (
                    seq_id,
                    summary,
                    json.dumps(key_points, ensure_ascii=False),
                    model,
                    datetime.now(UTC).isoformat(),
                ),
            )

    def get_filing_analysis(self, seq_id: str) -> dict[str, Any] | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT * FROM filing_analyses WHERE seq_id = ?", (seq_id,)
            ).fetchone()
        if row is None:
            return None
        result = dict(row)
        try:
            result["key_points"] = json.loads(result.get("key_points") or "[]")
        except ValueError:
            result["key_points"] = []
        return result

    # ------------------------------------------------------------------
    # Reports
    # ------------------------------------------------------------------

    def upsert_report(
        self,
        *,
        symbol: str,
        fiscal_year: str,
        title: str | None = None,
        source_url: str | None = None,
        pdf_path: Path | None = None,
        text_path: Path | None = None,
        pages: int | None = None,
        status: str = "new",
        error: str | None = None,
    ) -> None:
        with self.connect() as connection:
            connection.execute(
                """
                INSERT INTO reports (
                    symbol, fiscal_year, title, source_url, pdf_path, text_path,
                    pages, status, error, ingested_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(symbol, fiscal_year) DO UPDATE SET
                    title = COALESCE(excluded.title, reports.title),
                    source_url = COALESCE(excluded.source_url, reports.source_url),
                    pdf_path = COALESCE(excluded.pdf_path, reports.pdf_path),
                    text_path = COALESCE(excluded.text_path, reports.text_path),
                    pages = COALESCE(excluded.pages, reports.pages),
                    status = excluded.status,
                    error = excluded.error,
                    ingested_at = excluded.ingested_at
                """,
                (
                    symbol.strip().upper(),
                    fiscal_year,
                    title,
                    source_url,
                    str(pdf_path) if pdf_path else None,
                    str(text_path) if text_path else None,
                    pages,
                    status,
                    error[:2000] if error else None,
                    datetime.now(UTC).isoformat(),
                ),
            )

    def replace_report_chunks(
        self,
        *,
        symbol: str,
        fiscal_year: str,
        chunks: list[dict[str, Any]],
    ) -> None:
        symbol = symbol.strip().upper()
        with self.connect() as connection:
            existing = connection.execute(
                "SELECT id FROM report_chunks WHERE symbol = ? AND fiscal_year = ?",
                (symbol, fiscal_year),
            ).fetchall()
            for row in existing:
                connection.execute(
                    "DELETE FROM report_fts WHERE rowid = ?", (int(row["id"]),)
                )
            connection.execute(
                "DELETE FROM report_chunks WHERE symbol = ? AND fiscal_year = ?",
                (symbol, fiscal_year),
            )
            for chunk in chunks:
                cursor = connection.execute(
                    """
                    INSERT INTO report_chunks (
                        symbol, fiscal_year, chunk_index, page_start, page_end,
                        text, char_count
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        symbol,
                        fiscal_year,
                        int(chunk["chunk_index"]),
                        chunk.get("page_start"),
                        chunk.get("page_end"),
                        chunk["text"],
                        len(chunk["text"].strip()),
                    ),
                )
                chunk_id = int(cursor.lastrowid)
                connection.execute(
                    """
                    INSERT INTO report_fts (rowid, symbol, fiscal_year, chunk_index, text)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        chunk_id,
                        symbol,
                        fiscal_year,
                        int(chunk["chunk_index"]),
                        chunk["text"],
                    ),
                )
            connection.execute(
                """
                UPDATE reports
                SET chunk_count = ?, status = 'done', error = NULL
                WHERE symbol = ? AND fiscal_year = ?
                """,
                (len(chunks), symbol, fiscal_year),
            )

    def get_report(self, symbol: str, fiscal_year: str) -> dict[str, Any] | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT * FROM reports WHERE symbol = ? AND fiscal_year = ?",
                (symbol.strip().upper(), fiscal_year),
            ).fetchone()
        return dict(row) if row else None

    def list_reports(self) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM reports ORDER BY symbol, fiscal_year"
            ).fetchall()
        return [dict(row) for row in rows]

    def get_report_chunks(
        self, symbol: str | None = None, fiscal_year: str | None = None
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if symbol:
            clauses.append("symbol = ?")
            params.append(symbol.strip().upper())
        if fiscal_year:
            clauses.append("fiscal_year = ?")
            params.append(fiscal_year)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self.connect() as connection:
            rows = connection.execute(
                f"""
                SELECT * FROM report_chunks {where}
                ORDER BY symbol, fiscal_year, chunk_index
                """,
                params,
            ).fetchall()
        return [dict(row) for row in rows]

    def search_report_fts(
        self,
        query: str,
        *,
        limit: int = 20,
        symbol: str | None = None,
        fiscal_year: str | None = None,
    ) -> list[dict[str, Any]]:
        fts_query = build_fts_query(query)
        if not fts_query:
            return []
        clauses = ["report_fts MATCH ?"]
        params: list[Any] = [fts_query]
        if symbol:
            clauses.append("c.symbol = ?")
            params.append(symbol.strip().upper())
        if fiscal_year:
            clauses.append("c.fiscal_year = ?")
            params.append(fiscal_year)
        params.append(limit)
        with self.connect() as connection:
            rows = connection.execute(
                f"""
                SELECT c.id, c.symbol, c.fiscal_year, c.chunk_index,
                       c.page_start, c.page_end, c.text,
                       snippet(report_fts, 3, '[', ']', '...', 24) AS excerpt,
                       bm25(report_fts) AS score
                FROM report_fts
                JOIN report_chunks c ON c.id = report_fts.rowid
                WHERE {' AND '.join(clauses)}
                ORDER BY bm25(report_fts)
                LIMIT ?
                """,
                params,
            ).fetchall()
        return [dict(row) for row in rows]

    # ------------------------------------------------------------------
    # Watchlists and alerts
    # ------------------------------------------------------------------

    def create_watchlist(self, name: str) -> int:
        now = datetime.now(UTC).isoformat()
        with self.connect() as connection:
            cursor = connection.execute(
                "INSERT INTO watchlists (name, created_at) VALUES (?, ?)",
                (name.strip() or "Watchlist", now),
            )
            return int(cursor.lastrowid)

    def add_watchlist_item(
        self,
        *,
        watchlist_id: int,
        symbol: str | None = None,
        min_value_inr_cr: float | None = None,
        keyword: str | None = None,
    ) -> int:
        symbol = symbol.strip().upper() if symbol and symbol.strip() else None
        keyword = keyword.strip() if keyword and keyword.strip() else None
        if symbol is None and min_value_inr_cr is None and keyword is None:
            raise ValueError("A watchlist item needs a symbol, minimum value, or keyword")
        now = datetime.now(UTC).isoformat()
        with self.connect() as connection:
            exists = connection.execute(
                "SELECT 1 FROM watchlists WHERE id = ?", (watchlist_id,)
            ).fetchone()
            if exists is None:
                raise ValueError(f"Unknown watchlist: {watchlist_id}")
            cursor = connection.execute(
                """
                INSERT INTO watchlist_items (
                    watchlist_id, symbol, min_value_inr_cr, keyword, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (watchlist_id, symbol, min_value_inr_cr, keyword, now),
            )
            return int(cursor.lastrowid)

    def list_watchlists(self) -> list[dict[str, Any]]:
        with self.connect() as connection:
            lists = connection.execute(
                "SELECT * FROM watchlists ORDER BY id"
            ).fetchall()
            items = connection.execute(
                "SELECT * FROM watchlist_items ORDER BY id"
            ).fetchall()
        by_list: dict[int, list[dict[str, Any]]] = {}
        for item in items:
            row = dict(item)
            by_list.setdefault(int(row["watchlist_id"]), []).append(row)
        result: list[dict[str, Any]] = []
        for watchlist in lists:
            row = dict(watchlist)
            row["items"] = by_list.get(int(row["id"]), [])
            result.append(row)
        return result

    def delete_watchlist(self, watchlist_id: int) -> bool:
        with self.connect() as connection:
            cursor = connection.execute(
                "DELETE FROM watchlists WHERE id = ?", (watchlist_id,)
            )
        return cursor.rowcount > 0

    def list_watchlist_items(self) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT i.*, w.name AS watchlist_name
                FROM watchlist_items i
                JOIN watchlists w ON w.id = i.watchlist_id
                ORDER BY i.id
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def create_alert(
        self,
        *,
        watchlist_id: int,
        watchlist_item_id: int,
        seq_id: str,
        symbol: str | None,
        message: str,
        order_value_inr_cr: float | None,
    ) -> int | None:
        now = datetime.now(UTC).isoformat()
        with self.connect() as connection:
            cursor = connection.execute(
                """
                INSERT OR IGNORE INTO alerts (
                    watchlist_id, watchlist_item_id, seq_id, symbol, message,
                    order_value_inr_cr, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    watchlist_id,
                    watchlist_item_id,
                    seq_id,
                    symbol,
                    message,
                    order_value_inr_cr,
                    now,
                ),
            )
            if cursor.rowcount == 0:
                return None
            return int(cursor.lastrowid)

    def list_alerts(
        self, *, limit: int = 50, since_id: int | None = None
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if since_id is not None:
            clauses.append("id > ?")
            params.append(since_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with self.connect() as connection:
            rows = connection.execute(
                f"SELECT * FROM alerts {where} ORDER BY id DESC LIMIT ?", params
            ).fetchall()
        return [dict(row) for row in rows]

    # ------------------------------------------------------------------
    # Counts
    # ------------------------------------------------------------------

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
                "indexed": int(
                    connection.execute(
                        "SELECT COUNT(*) FROM filings WHERE status = 'indexed'"
                    ).fetchone()[0]
                ),
                "failed": int(
                    connection.execute(
                        "SELECT COUNT(*) FROM filings WHERE status = 'failed'"
                    ).fetchone()[0]
                ),
                "skipped": int(
                    connection.execute(
                        "SELECT COUNT(*) FROM filings WHERE status = 'skipped'"
                    ).fetchone()[0]
                ),
                "discovered": int(
                    connection.execute(
                        "SELECT COUNT(*) FROM filings WHERE status = 'discovered'"
                    ).fetchone()[0]
                ),
                "downloaded": int(
                    connection.execute(
                        "SELECT COUNT(*) FROM filings WHERE status = 'downloaded'"
                    ).fetchone()[0]
                ),
                "order_candidates": int(
                    connection.execute(
                        "SELECT COUNT(*) FROM filings WHERE is_order_candidate = 1"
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
                "reports": int(
                    connection.execute("SELECT COUNT(*) FROM reports").fetchone()[0]
                ),
                "report_chunks": int(
                    connection.execute("SELECT COUNT(*) FROM report_chunks").fetchone()[0]
                ),
                "alerts": int(
                    connection.execute("SELECT COUNT(*) FROM alerts").fetchone()[0]
                ),
            }
