"""NSE watcher and historical backfill producers for Kafka."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from filingsiq.config import Settings
from filingsiq.db import Database
from filingsiq.events import DISCOVERED, Event, KafkaBus, announcement_to_dict, new_event
from filingsiq.filtering import classify_filing
from filingsiq.nse_client import Announcement, NSEClient

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class IngestSummary:
    from_date: date
    to_date: date
    days: int = 0
    fetched: int = 0
    order_candidates: int = 0
    selected: int = 0
    published: int = 0
    skipped_terminal: int = 0
    skipped_inflight: int = 0
    failed_days: int = 0
    dry_run: bool = False

    @property
    def exit_code(self) -> int:
        return 0 if self.failed_days == 0 else 2


def discover_range(
    settings: Settings | None = None,
    *,
    from_date: date,
    to_date: date,
    force: bool = False,
    dry_run: bool = False,
    limit: int | None = None,
    bus: KafkaBus | None = None,
    database: Database | None = None,
    client: NSEClient | None = None,
    symbol: str | None = None,
) -> IngestSummary:
    """Fetch NSE announcements for a date range and publish unseen filings.

    All announcements are ingested. Local tags and an order-candidate flag are
    attached so downstream workers can prioritise Gemini extraction.
    """
    settings = settings or Settings.from_env()
    database = database or Database(settings)
    summary = IngestSummary(
        from_date=from_date,
        to_date=to_date,
        dry_run=dry_run,
    )
    if from_date > to_date:
        raise ValueError("from_date must not be after to_date")

    active_bus = bus
    if not dry_run:
        active_bus = active_bus or KafkaBus(settings)
        active_bus.ensure_topics()

    owned_client = client is None
    active_client = client or NSEClient(settings)
    current = from_date
    try:
        while current <= to_date:
            summary.days += 1
            day_text = current.strftime("%d-%m-%Y")
            try:
                filings = active_client.get_announcements(
                    day_text, day_text, symbol=symbol
                )
            except Exception:
                summary.failed_days += 1
                logger.exception("Failed to fetch NSE announcements for %s", day_text)
                current += timedelta(days=1)
                continue
            summary.fetched += len(filings)
            existing = database.list_filing_seq_ids()
            for filing in filings:
                candidate, tags = classify_filing(filing, settings)
                summary.order_candidates += int(candidate)
                status = existing.get(filing.seq_id)
                if status in {"done", "skipped", "indexed"} and not force:
                    summary.skipped_terminal += 1
                    continue
                if status in {"discovered", "downloaded", "failed"} and not force:
                    summary.skipped_inflight += 1
                    continue
                if limit is not None and summary.selected >= limit:
                    continue
                summary.selected += 1
                if dry_run:
                    continue
                if force:
                    database.reset_for_reprocessing(filing.seq_id)
                payload = {
                    "filing": announcement_to_dict(filing),
                    "is_order_candidate": candidate,
                    "tags": list(tags),
                }
                event = new_event("filing.discovered", filing.symbol, payload)
                assert active_bus is not None
                active_bus.publish(DISCOVERED, event)
                summary.published += 1
            current += timedelta(days=1)
    finally:
        if owned_client:
            active_client.close()
    return summary


def discover_day(
    settings: Settings | None = None,
    *,
    day: date,
    force: bool = False,
    dry_run: bool = False,
    limit: int | None = None,
    bus: KafkaBus | None = None,
    database: Database | None = None,
    client: NSEClient | None = None,
) -> IngestSummary:
    return discover_range(
        settings,
        from_date=day,
        to_date=day,
        force=force,
        dry_run=dry_run,
        limit=limit,
        bus=bus,
        database=database,
        client=client,
    )


def watch_forever(
    settings: Settings | None = None,
    *,
    interval_seconds: int | None = None,
    max_iterations: int | None = None,
    bus: KafkaBus | None = None,
    database: Database | None = None,
) -> None:
    """Poll today's announcements and publish unseen rows every interval."""
    settings = settings or Settings.from_env()
    interval = interval_seconds or settings.watch_interval_seconds
    bus = bus or KafkaBus(settings)
    bus.ensure_topics()
    database = database or Database(settings)
    iterations = 0
    while max_iterations is None or iterations < max_iterations:
        today = datetime.now(ZoneInfo(settings.nse_timezone)).date()
        try:
            summary = discover_day(
                settings,
                day=today,
                bus=bus,
                database=database,
            )
            logger.info(
                "Watcher %s: fetched=%d published=%d existing=%d failed_days=%d",
                today.isoformat(),
                summary.fetched,
                summary.published,
                summary.skipped_terminal + summary.skipped_inflight,
                summary.failed_days,
            )
        except Exception:
            logger.exception("Watcher iteration failed")
        iterations += 1
        if max_iterations is not None and iterations >= max_iterations:
            break
        time.sleep(interval)
