"""Kafka consumer workers and Redis-coordinated event handlers."""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from confluent_kafka import Consumer, KafkaError

from filingsiq.config import Settings
from filingsiq.coordination import RedisCoordinator
from filingsiq.db import Database
from filingsiq.events import (
    DISCOVERED,
    DLQ,
    EXTRACTED,
    FAILED,
    ORDERS_COMMITTED,
    PDF_READY,
    RETRY,
    Event,
    KafkaBus,
    announcement_from_dict,
    announcement_to_dict,
    document_from_dict,
    document_to_dict,
    event_from_payload,
    publish_retry_or_dlq,
    retried_payload,
)
from filingsiq.extractor import (
    extract_order_document,
    normalize_currency,
)
from filingsiq.nse_client import Announcement, NSEClient
from filingsiq.pdf_store import FilingDocument, PDFStore

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class WorkerContext:
    settings: Settings
    bus: KafkaBus
    coordinator: RedisCoordinator
    database: Database
    pdf_store: PDFStore = field(init=False)

    def __post_init__(self) -> None:
        self.pdf_store = PDFStore(self.settings)


def _filing_from_payload(payload: dict[str, Any]) -> Announcement:
    return announcement_from_dict(dict(payload["filing"]))


def _candidate(payload: dict[str, Any]) -> bool:
    return bool(payload.get("is_order_candidate", False))


def _tags(payload: dict[str, Any]) -> tuple[str, ...]:
    return tuple(str(tag) for tag in payload.get("tags") or [])


def _defer_locked(
    ctx: WorkerContext,
    *,
    source_topic: str,
    event: Event,
    name: str,
) -> None:
    retried = event.retry(f"Another worker holds lock {name}")
    delay = min(30.0, max(2.0, ctx.settings.retry_base_seconds))
    ctx.coordinator.retries.schedule(source_topic, retried_payload(retried), delay)


def _publish_failed(
    ctx: WorkerContext,
    filing: Announcement,
    *,
    error: str,
    terminal: bool,
) -> None:
    event = Event(
        event_type="filing.failed",
        key=filing.symbol,
        payload={
            "filing": announcement_to_dict(filing),
            "error": error,
            "terminal": terminal,
        },
        event_id="",
        occurred_at="",
    )
    # Build with a proper event id through new_event-like values.
    from filingsiq.events import new_event

    ctx.bus.publish(
        FAILED,
        new_event("filing.failed", filing.symbol, event.payload),
    )


def handle_pdf_event(event: Event, ctx: WorkerContext) -> None:
    """Download/extract one filing PDF and emit the next event."""
    payload = event.payload
    filing = _filing_from_payload(payload)
    seq_id = filing.seq_id
    if ctx.database.is_terminal(seq_id):
        logger.debug("Skipping already terminal filing %s in PDF worker", seq_id)
        return

    lock_name = f"pdf:{seq_id}"
    lock_token = ctx.coordinator.acquire_lock(
        lock_name, ttl_seconds=ctx.settings.extraction_lock_ttl_seconds
    )
    if lock_token is None:
        _defer_locked(ctx, source_topic=DISCOVERED, event=event, name=lock_name)
        return

    try:
        ctx.coordinator.limiter(
            "nse", ctx.settings.nse_requests_per_minute
        ).wait()
        with NSEClient(ctx.settings) as client:
            document = ctx.pdf_store.process(filing, client)
        if document.failed:
            reason = document.error or "PDF processing failed"
            if document.terminal:
                _publish_failed(ctx, filing, error=reason, terminal=True)
                ctx.coordinator.increment("pdf_terminal_failed")
            else:
                exhausted = publish_retry_or_dlq(
                    bus=ctx.bus,
                    coordinator=ctx.coordinator,
                    source_topic=DISCOVERED,
                    event=event,
                    error=reason,
                    max_attempts=ctx.settings.retry_max_attempts,
                    base_delay_seconds=ctx.settings.retry_base_seconds,
                )
                if exhausted:
                    _publish_failed(ctx, filing, error=reason, terminal=False)
            return

        ctx.bus.publish(
            PDF_READY,
            new_event_from_payload(
                event,
                "filing.pdf.ready",
                {
                    "filing": announcement_to_dict(filing),
                    "is_order_candidate": _candidate(payload),
                    "tags": list(_tags(payload)),
                    "document": document_to_dict(document),
                },
                key=filing.symbol,
            ),
        )
        ctx.coordinator.increment("pdf_ready")
        ctx.coordinator.set_status(
            "last_pdf_ready", f"{seq_id}:{filing.symbol}"
        )
    finally:
        ctx.coordinator.release_lock(lock_name, lock_token)


def new_event_from_payload(
    parent: Event,
    event_type: str,
    payload: dict[str, Any],
    *,
    key: str,
) -> Event:
    """Create a child event carrying a bounded parent trace id."""
    from filingsiq.events import new_event

    child = new_event(event_type, key, payload)
    # Keep traceability in the event payload without changing the schema.
    child.payload["trace_event_id"] = parent.event_id
    return child


def handle_extract_event(event: Event, ctx: WorkerContext) -> None:
    """Extract structured order data for candidate filings."""
    payload = event.payload
    filing = _filing_from_payload(payload)
    seq_id = filing.seq_id
    if not _candidate(payload):
        return
    if ctx.database.is_done(seq_id) or ctx.database.is_skipped(seq_id):
        logger.debug("Skipping completed filing %s in extraction worker", seq_id)
        return

    lock_name = f"extract:{seq_id}"
    lock_token = ctx.coordinator.acquire_lock(
        lock_name, ttl_seconds=ctx.settings.extraction_lock_ttl_seconds
    )
    if lock_token is None:
        _defer_locked(ctx, source_topic=PDF_READY, event=event, name=lock_name)
        return

    try:
        document = document_from_dict(filing, dict(payload["document"]))
        try:
            outcome = extract_order_document(document)
        except Exception as exc:
            logger.warning(
                "Extraction failed for %s: %s", seq_id, exc
            )
            exhausted = publish_retry_or_dlq(
                bus=ctx.bus,
                coordinator=ctx.coordinator,
                source_topic=PDF_READY,
                event=event,
                error=str(exc),
                max_attempts=ctx.settings.retry_max_attempts,
                base_delay_seconds=ctx.settings.retry_base_seconds,
            )
            if exhausted:
                _publish_failed(ctx, filing, error=str(exc), terminal=False)
            return

        order = outcome.order.model_dump(mode="json")
        order["currency"] = normalize_currency(outcome.order.currency)
        ctx.bus.publish(
            EXTRACTED,
            new_event_from_payload(
                event,
                "filing.extracted",
                {
                    "filing": announcement_to_dict(filing),
                    "is_order_candidate": True,
                    "tags": list(_tags(payload)),
                    "order": order,
                    "order_value_inr_cr": outcome.order_value_inr_cr,
                    "review_reasons": list(outcome.review_reasons),
                    "document": payload["document"],
                },
                key=filing.symbol,
            ),
        )
        ctx.coordinator.increment("extracted")
        ctx.coordinator.set_status(
            "last_extracted", f"{seq_id}:{filing.symbol}"
        )
    finally:
        ctx.coordinator.release_lock(lock_name, lock_token)


def handle_store_event(event: Event, ctx: WorkerContext) -> None:
    """Single-writer persistence handler for all pipeline state transitions."""
    payload = event.payload
    filing = _filing_from_payload(payload)
    seq_id = filing.seq_id
    candidate = _candidate(payload)
    tags = _tags(payload)

    if event.event_type == "filing.discovered":
        ctx.database.record_discovered(
            filing,
            is_order_candidate=candidate,
            tags=tags,
        )
        ctx.coordinator.increment("discovered")
        return

    if event.event_type == "filing.pdf.ready":
        document = document_from_dict(filing, dict(payload["document"]))
        text = ""
        if document.text_path is not None:
            try:
                text = document.text_path.read_text(encoding="utf-8")
            except OSError as exc:
                raise RuntimeError(
                    f"Could not read extracted text for {seq_id}: {exc}"
                ) from exc
        ctx.database.record_pdf_ready(
            filing,
            pdf_path=document.pdf_path,
            text_path=document.text_path,
            text=text,
            source=document.extraction_method or "pymupdf",
            is_scanned=document.is_scanned,
            is_order_candidate=candidate,
            tags=tags,
        )
        ctx.coordinator.increment("indexed")
        return

    if event.event_type == "filing.extracted":
        document = document_from_dict(filing, dict(payload["document"]))
        order = dict(payload["order"])
        needs_review, duplicate_of = ctx.database.record_extracted(
            filing,
            order=order,
            order_value_inr_cr=payload.get("order_value_inr_cr"),
            review_reasons=list(payload.get("review_reasons") or []),
            text_path=document.text_path,
            pdf_path=document.pdf_path,
            source=document.extraction_method or "pymupdf",
            is_order_candidate=True,
            tags=tags,
        )
        ctx.coordinator.increment("stored_extractions")
        if order.get("is_order"):
            ctx.bus.publish(
                ORDERS_COMMITTED,
                new_event_from_payload(
                    event,
                    "order.committed",
                    {
                        "filing": announcement_to_dict(filing),
                        "order": order,
                        "order_value_inr_cr": payload.get("order_value_inr_cr"),
                        "needs_review": needs_review,
                        "duplicate_of": duplicate_of,
                    },
                    key=filing.symbol,
                ),
            )
            ctx.coordinator.increment("orders_committed")
            ctx.coordinator.set_status("last_order", f"{seq_id}:{filing.symbol}")
        return

    if event.event_type == "filing.failed":
        ctx.database.record_failure(
            filing,
            str(payload.get("error") or "Unknown pipeline failure"),
            terminal=bool(payload.get("terminal", False)),
        )
        ctx.coordinator.increment("failures")
        return

    logger.warning("Ignoring unknown store event type %s", event.event_type)


def _order_text(payload: dict[str, Any]) -> str:
    filing = dict(payload.get("filing") or {})
    order = dict(payload.get("order") or {})
    fields = [
        filing.get("symbol"),
        filing.get("company"),
        filing.get("description"),
        filing.get("attachment_text"),
        order.get("customer"),
        order.get("product_or_service"),
        order.get("evidence_quote"),
    ]
    return " ".join(str(value) for value in fields if value).casefold()


def handle_alert_event(event: Event, ctx: WorkerContext) -> None:
    """Match committed orders against watchlists and store alerts."""
    payload = event.payload
    filing = _filing_from_payload(payload)
    order = dict(payload.get("order") or {})
    value = payload.get("order_value_inr_cr")
    value = float(value) if value is not None else None
    symbol = filing.symbol.upper()
    text = _order_text(payload)
    items = ctx.database.list_watchlist_items()
    if not items:
        return

    for item in items:
        item_symbol = (item.get("symbol") or "").upper() or None
        if item_symbol and item_symbol != symbol:
            continue
        min_value = item.get("min_value_inr_cr")
        if min_value is not None and (value is None or value < float(min_value)):
            continue
        keyword = (item.get("keyword") or "").casefold().strip() or None
        if keyword and keyword not in text:
            continue
        dedupe_key = (
            f"{ctx.settings.redis_key_prefix}:dedupe:alert:"
            f"{item['id']}:{filing.seq_id}"
        )
        if not ctx.coordinator.client.set(dedupe_key, "1", nx=True, ex=7 * 86400):
            continue
        value_label = f"INR {value:g} crore" if value is not None else "value not stated"
        message = f"{symbol}: order detected ({value_label})"
        if order.get("product_or_service"):
            message += f" - {order['product_or_service']}"
        alert_id = ctx.database.create_alert(
            watchlist_id=int(item["watchlist_id"]),
            watchlist_item_id=int(item["id"]),
            seq_id=filing.seq_id,
            symbol=symbol,
            message=message,
            order_value_inr_cr=value,
        )
        if alert_id is None:
            continue
        alert_payload = {
            "id": alert_id,
            "seq_id": filing.seq_id,
            "symbol": symbol,
            "message": message,
            "order_value_inr_cr": value,
            "watchlist_id": item["watchlist_id"],
        }
        ctx.coordinator.record_alert(alert_payload)
        ctx.coordinator.increment("alerts_created")


def drain_retries_once(ctx: WorkerContext, *, limit: int = 20) -> int:
    """Move due Redis-scheduled retries back onto Kafka."""
    moved = 0
    for member, parsed in ctx.coordinator.retries.due(limit=limit):
        topic = str(parsed.get("topic") or "")
        event_data = parsed.get("event")
        if not topic or not isinstance(event_data, dict):
            ctx.coordinator.retries.remove(member)
            continue
        event = event_from_payload(event_data)
        ctx.bus.publish(topic, event)
        ctx.coordinator.retries.remove(member)
        ctx.coordinator.increment("retries_published")
        moved += 1
    return moved


def _consume_loop(
    ctx: WorkerContext,
    *,
    group_id: str,
    topics: tuple[str, ...],
    handler: Callable[[Event, WorkerContext], None],
    max_messages: int | None = None,
    poll_timeout: float = 1.0,
) -> None:
    consumer: Consumer = ctx.bus.consumer(group_id, list(topics))
    processed = 0
    try:
        while max_messages is None or processed < max_messages:
            message = consumer.poll(poll_timeout)
            if message is None:
                continue
            error = message.error()
            if error is not None:
                if error.code() == KafkaError._PARTITION_EOF:
                    continue
                raise RuntimeError(f"Kafka consumer error: {error}")
            event = Event.from_bytes(message.value())
            try:
                handler(event, ctx)
            except Exception as exc:
                logger.exception(
                    "Unhandled %s while processing %s from %s",
                    type(exc).__name__,
                    event.event_type,
                    message.topic(),
                )
                exhausted = publish_retry_or_dlq(
                    bus=ctx.bus,
                    coordinator=ctx.coordinator,
                    source_topic=message.topic(),
                    event=event,
                    error=str(exc),
                    max_attempts=ctx.settings.retry_max_attempts,
                    base_delay_seconds=ctx.settings.retry_base_seconds,
                )
                if exhausted:
                    logger.error(
                        "Event %s moved to DLQ after exhausting attempts",
                        event.event_id,
                    )
            consumer.commit(message=message, asynchronous=False)
            processed += 1
    finally:
        consumer.close()


def run_worker(
    role: str,
    settings: Settings | None = None,
    *,
    max_messages: int | None = None,
    context: WorkerContext | None = None,
) -> None:
    """Run one named worker role until stopped or max_messages is reached."""
    settings = settings or Settings.from_env()
    ctx = context or WorkerContext(
        settings=settings,
        bus=KafkaBus(settings),
        coordinator=RedisCoordinator(settings),
        database=Database(settings),
    )
    ctx.bus.ensure_topics()
    if role == "pdf":
        _consume_loop(
            ctx,
            group_id="filingsiq-pdf-workers",
            topics=(DISCOVERED,),
            handler=handle_pdf_event,
            max_messages=max_messages,
        )
    elif role == "extract":
        _consume_loop(
            ctx,
            group_id="filingsiq-extract-workers",
            topics=(PDF_READY,),
            handler=handle_extract_event,
            max_messages=max_messages,
        )
    elif role == "store":
        _consume_loop(
            ctx,
            group_id="filingsiq-storage-writer",
            topics=(DISCOVERED, PDF_READY, EXTRACTED, FAILED),
            handler=handle_store_event,
            max_messages=max_messages,
        )
    elif role == "alerts":
        _consume_loop(
            ctx,
            group_id="filingsiq-alert-worker",
            topics=(ORDERS_COMMITTED,),
            handler=handle_alert_event,
            max_messages=max_messages,
        )
    elif role == "retry":
        processed = 0
        while max_messages is None or processed < max_messages:
            moved = drain_retries_once(ctx)
            processed += moved
            if moved == 0:
                time.sleep(1.0)
    else:
        raise ValueError(f"Unknown worker role: {role}")


def process_due_retries(
    settings: Settings | None = None,
    *,
    context: WorkerContext | None = None,
) -> int:
    settings = settings or Settings.from_env()
    ctx = context or WorkerContext(
        settings=settings,
        bus=KafkaBus(settings),
        coordinator=RedisCoordinator(settings),
        database=Database(settings),
    )
    return drain_retries_once(ctx)


_DLQ_TARGETS = {
    "filing.discovered": DISCOVERED,
    "filing.pdf.ready": PDF_READY,
    "filing.extracted": EXTRACTED,
    "filing.failed": FAILED,
    "order.committed": ORDERS_COMMITTED,
}


def replay_dlq(
    settings: Settings | None = None,
    *,
    limit: int = 100,
    idle_timeout_seconds: float = 3.0,
    bus: KafkaBus | None = None,
) -> int:
    """Republish dead-letter events to their original pipeline topics."""
    from filingsiq.events import new_event

    settings = settings or Settings.from_env()
    bus = bus or KafkaBus(settings)
    bus.ensure_topics()
    consumer = bus.consumer(
        f"filingsiq-dlq-replay-{uuid.uuid4().hex}",
        [DLQ],
        auto_offset_reset="earliest",
    )
    replayed = 0
    last_message_at: float | None = None
    started = time.monotonic()
    try:
        while replayed < limit:
            message = consumer.poll(0.5)
            if message is None:
                now = time.monotonic()
                if last_message_at is None:
                    if now - started >= idle_timeout_seconds:
                        break
                elif now - last_message_at >= idle_timeout_seconds:
                    break
                continue
            if message.error():
                if message.error().code() == KafkaError._PARTITION_EOF:
                    continue
                raise RuntimeError(f"Kafka DLQ consumer error: {message.error()}")
            last_message_at = time.monotonic()
            event = Event.from_bytes(message.value())
            target = _DLQ_TARGETS.get(event.event_type)
            if target is not None:
                fresh = new_event(event.event_type, event.key, event.payload)
                bus.publish(target, fresh)
                replayed += 1
            consumer.commit(message=message, asynchronous=False)
        return replayed
    finally:
        consumer.close()
