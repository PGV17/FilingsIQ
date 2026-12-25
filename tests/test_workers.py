from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import fakeredis

from filingsiq.config import Settings
from filingsiq.coordination import RedisCoordinator
from filingsiq.db import Database
from filingsiq.events import (
    DISCOVERED,
    EXTRACTED,
    ORDERS_COMMITTED,
    PDF_READY,
    Event,
    announcement_to_dict,
    document_to_dict,
    new_event,
)
from filingsiq.extractor import ExtractionOutcome, OrderExtraction
from filingsiq.filtering import classify_filing
from filingsiq.ingestion import discover_range
from filingsiq.pdf_store import FilingDocument
from filingsiq import workers
from filingsiq.workers import (
    WorkerContext,
    handle_alert_event,
    handle_extract_event,
    handle_pdf_event,
    handle_store_event,
)


class FakeBus:
    def __init__(self) -> None:
        self.published: list[tuple[str, Event]] = []

    def ensure_topics(self, topics=None) -> None:
        return None

    def publish(self, topic: str, event: Event, *, key: str | None = None) -> None:
        self.published.append((topic, event))


def make_context(settings: Settings, database: Database) -> tuple[WorkerContext, FakeBus]:
    bus = FakeBus()
    coordinator = RedisCoordinator(
        settings, client=fakeredis.FakeRedis(decode_responses=True)
    )
    ctx = WorkerContext(
        settings=settings,
        bus=bus,  # type: ignore[arg-type]
        coordinator=coordinator,
        database=database,
    )
    return ctx, bus


def make_document(settings: Settings, filing, text: str) -> FilingDocument:
    folder = settings.filings_dir / filing.symbol
    folder.mkdir(parents=True, exist_ok=True)
    pdf_path = folder / f"{filing.seq_id}.pdf"
    text_path = folder / f"{filing.seq_id}.txt"
    pdf_path.write_bytes(b"%PDF-1.4\n% test\n")
    text_path.write_text(text, encoding="utf-8")
    return FilingDocument(
        filing=filing,
        download_status="downloaded",
        text_status="scanned" if len(text) < settings.pdf_min_text_chars else "extracted",
        pdf_path=pdf_path,
        text_path=text_path,
        content_type="application/pdf",
        size_bytes=18,
        pages=1,
        text_chars=len(text),
        extraction_method="pymupdf",
        is_scanned=False,
        error=None,
    )


def test_pdf_extract_store_and_alert_flow(
    settings: Settings, database: Database, filing_factory, monkeypatch
) -> None:
    ctx, bus = make_context(settings, database)
    filing = filing_factory(seq_id="FLOW-1", symbol="FLOW")
    candidate, tags = classify_filing(filing, settings)
    text = (
        "FLOW Limited received a work order from NHAI for INR 250 crore "
        "for highway tolling equipment."
    )
    document = make_document(settings, filing, text)
    payload = {
        "filing": announcement_to_dict(filing),
        "is_order_candidate": candidate,
        "tags": list(tags),
    }
    discovered = new_event("filing.discovered", filing.symbol, payload)
    handle_store_event(discovered, ctx)
    assert database.get_status("FLOW-1") == "discovered"

    # PDF worker with a fake NSE client and a prebuilt document.
    class FakeNSEClient:
        def __init__(self, _settings):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(workers, "NSEClient", FakeNSEClient)
    ctx.pdf_store = SimpleNamespace(process=lambda _filing, _client: document)
    handle_pdf_event(discovered, ctx)
    assert bus.published[-1][0] == PDF_READY
    pdf_ready = bus.published[-1][1]
    assert pdf_ready.payload["document"]["text_path"] == str(document.text_path)

    handle_store_event(pdf_ready, ctx)
    assert database.get_status("FLOW-1") == "downloaded"
    assert database.search_filings("tolling equipment")[0]["seq_id"] == "FLOW-1"

    order = OrderExtraction(
        is_order=True,
        order_value=250.0,
        unit="crore",
        currency="INR",
        customer="NHAI",
        customer_type="government",
        geography="domestic",
        order_type="firm_order",
        product_or_service="Highway tolling equipment",
        execution_period="12 months",
        evidence_quote="work order from NHAI for INR 250 crore",
        confidence="high",
    )
    outcome = ExtractionOutcome(
        filing=filing,
        document=document,
        order=order,
        order_value_inr_cr=250.0,
        needs_review=False,
        duplicate_of=None,
        review_reasons=(),
    )
    monkeypatch.setattr(
        workers, "extract_order_document", lambda _doc: outcome
    )
    handle_extract_event(pdf_ready, ctx)
    assert bus.published[-1][0] == EXTRACTED
    extracted = bus.published[-1][1]
    assert extracted.payload["order"]["customer"] == "NHAI"

    handle_store_event(extracted, ctx)
    assert database.get_status("FLOW-1") == "done"
    assert database.get_order("FLOW-1")["order_value_inr_cr"] == 250.0
    assert bus.published[-1][0] == ORDERS_COMMITTED
    committed = bus.published[-1][1]

    watchlist_id = database.create_watchlist("Flow watch")
    database.add_watchlist_item(
        watchlist_id=watchlist_id, symbol="FLOW", min_value_inr_cr=100.0
    )
    handle_alert_event(committed, ctx)
    alerts = database.list_alerts()
    assert len(alerts) == 1
    assert "FLOW" in alerts[0]["message"]
    assert ctx.coordinator.recent_alerts()[0]["symbol"] == "FLOW"

    # Duplicate delivery does not create a second alert.
    handle_alert_event(committed, ctx)
    assert len(database.list_alerts()) == 1


def test_extraction_lock_defers_duplicate_worker(
    settings: Settings, database: Database, filing_factory
) -> None:
    ctx, bus = make_context(settings, database)
    filing = filing_factory(seq_id="LOCK-1")
    document = make_document(settings, filing, "work order worth INR 5 crore")
    payload = {
        "filing": announcement_to_dict(filing),
        "is_order_candidate": True,
        "tags": ["order"],
        "document": document_to_dict(document),
    }
    event = new_event("filing.pdf.ready", filing.symbol, payload)
    token = ctx.coordinator.acquire_lock("extract:LOCK-1", ttl_seconds=60)
    assert token is not None
    handle_extract_event(event, ctx)
    assert bus.published == []
    assert ctx.coordinator.retries.pending() == 1


def test_ingestion_publishes_every_announcement_and_tags(
    settings: Settings, database: Database, filing_factory
) -> None:
    first = filing_factory(seq_id="ING-1", symbol="AAA")
    second = filing_factory(
        seq_id="ING-2",
        symbol="BBB",
        desc="Board Meeting",
        attachment_text="Board meeting for results",
    )
    done = filing_factory(seq_id="ING-3", symbol="CCC")
    database.record_discovered(done, is_order_candidate=True, tags=("order",))
    database.record_pdf_ready(
        done,
        pdf_path=None,
        text_path=None,
        text="already complete",
        source="pymupdf",
        is_scanned=False,
        is_order_candidate=True,
        tags=("order",),
    )
    database.record_extracted(
        done,
        order={
            "is_order": False,
            "order_value": None,
            "unit": None,
            "currency": None,
            "customer": None,
            "customer_type": "unknown",
            "geography": "unknown",
            "order_type": "unknown",
            "product_or_service": None,
            "execution_period": None,
            "evidence_quote": None,
            "confidence": "low",
        },
        order_value_inr_cr=None,
        review_reasons=[],
        tags=("order",),
    )

    class FakeClient:
        def get_announcements(self, start, end, symbol=None):
            assert start == end == "11-12-2026"
            assert symbol is None
            return [first, second, done]

        def close(self):
            return None

    bus = FakeBus()
    summary = discover_range(
        settings,
        from_date=date(2026, 12, 11),
        to_date=date(2026, 12, 11),
        bus=bus,  # type: ignore[arg-type]
        database=database,
        client=FakeClient(),  # type: ignore[arg-type]
    )
    assert summary.fetched == 3
    assert summary.order_candidates == 2
    assert summary.published == 2
    assert summary.skipped_terminal == 1
    topics = [topic for topic, _ in bus.published]
    assert topics == [DISCOVERED, DISCOVERED]
    payloads = [event.payload for _, event in bus.published]
    assert payloads[0]["is_order_candidate"] is True
    assert payloads[1]["is_order_candidate"] is False
    assert "board_meeting" in payloads[1]["tags"]


def test_retry_then_dlq(settings: Settings, database: Database, filing_factory) -> None:
    from filingsiq.events import DLQ, publish_retry_or_dlq

    ctx, bus = make_context(settings, database)
    event = new_event(
        "filing.discovered",
        "ACME",
        {"filing": announcement_to_dict(filing_factory())},
    )
    exhausted = publish_retry_or_dlq(
        bus=ctx.bus,
        coordinator=ctx.coordinator,
        source_topic=DISCOVERED,
        event=event,
        error="temporary",
        max_attempts=2,
        base_delay_seconds=1.0,
    )
    assert exhausted is False
    assert ctx.coordinator.retries.pending() == 1
    retry_event = Event.from_bytes(
        json.dumps(
            {
                "event_id": "x",
                "event_type": event.event_type,
                "key": event.key,
                "payload": event.payload,
                "occurred_at": "now",
                "attempt": 2,
            }
        ).encode()
    )
    exhausted = publish_retry_or_dlq(
        bus=ctx.bus,
        coordinator=ctx.coordinator,
        source_topic=DISCOVERED,
        event=retry_event,
        error="still failing",
        max_attempts=2,
        base_delay_seconds=1.0,
    )
    assert exhausted is True
    assert bus.published[-1][0] == DLQ
