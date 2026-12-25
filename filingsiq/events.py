"""Kafka event contracts and thin producer/consumer helpers."""

from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

from confluent_kafka import Consumer, KafkaError, Producer
from confluent_kafka.admin import AdminClient, NewTopic

from filingsiq.config import Settings
from filingsiq.nse_client import Announcement, NSEResponseShapeError, parse_nse_timestamp
from filingsiq.pdf_store import FilingDocument

logger = logging.getLogger(__name__)

DISCOVERED = "filings.discovered"
PDF_READY = "filings.pdf.ready"
EXTRACTED = "filings.extracted"
FAILED = "filings.failed"
ORDERS_COMMITTED = "orders.committed"
RETRY = "filings.retry"
DLQ = "filings.dlq"

ALL_TOPICS = (
    DISCOVERED,
    PDF_READY,
    EXTRACTED,
    FAILED,
    ORDERS_COMMITTED,
    RETRY,
    DLQ,
)


def announcement_to_dict(filing: Announcement) -> dict[str, Any]:
    return {
        "seq_id": filing.seq_id,
        "symbol": filing.symbol,
        "company": filing.company,
        "isin": filing.isin,
        "description": filing.desc,
        "attachment_text": filing.attachment_text,
        "pdf_url": filing.pdf_url,
        "filed_at": filing.filed_at.isoformat(),
        "has_xbrl": filing.has_xbrl,
    }


def announcement_from_dict(data: dict[str, Any]) -> Announcement:
    return Announcement(
        seq_id=str(data["seq_id"]),
        symbol=str(data["symbol"]),
        company=str(data["company"]),
        isin=data.get("isin"),
        desc=str(data.get("description") or ""),
        attachment_text=str(data.get("attachment_text") or ""),
        pdf_url=str(data.get("pdf_url") or ""),
        filed_at=parse_nse_timestamp(data["filed_at"], "Asia/Kolkata")
        if isinstance(data["filed_at"], str)
        and "T" not in str(data["filed_at"])
        else datetime.fromisoformat(str(data["filed_at"])),
        has_xbrl=bool(data.get("has_xbrl", False)),
    )


def document_to_dict(document: FilingDocument) -> dict[str, Any]:
    return {
        "download_status": document.download_status,
        "text_status": document.text_status,
        "pdf_path": str(document.pdf_path) if document.pdf_path else None,
        "text_path": str(document.text_path) if document.text_path else None,
        "content_type": document.content_type,
        "size_bytes": document.size_bytes,
        "pages": document.pages,
        "text_chars": document.text_chars,
        "extraction_method": document.extraction_method,
        "is_scanned": document.is_scanned,
        "error": document.error,
        "terminal": document.terminal,
    }


def document_from_dict(
    filing: Announcement, data: dict[str, Any]
) -> FilingDocument:
    pdf_path = Path(data["pdf_path"]) if data.get("pdf_path") else None
    text_path = Path(data["text_path"]) if data.get("text_path") else None
    return FilingDocument(
        filing=filing,
        download_status=data.get("download_status", "cached"),
        text_status=data.get("text_status", "extracted"),
        pdf_path=pdf_path,
        text_path=text_path,
        content_type=data.get("content_type"),
        size_bytes=int(data.get("size_bytes") or 0),
        pages=data.get("pages"),
        text_chars=int(data.get("text_chars") or 0),
        extraction_method=data.get("extraction_method"),
        is_scanned=bool(data.get("is_scanned", False)),
        error=data.get("error"),
        terminal=bool(data.get("terminal", False)),
    )


@dataclass(frozen=True, slots=True)
class Event:
    event_type: str
    key: str
    payload: dict[str, Any]
    event_id: str
    occurred_at: str
    attempt: int = 0
    error: str | None = None

    def to_json(self) -> str:
        return json.dumps(
            {
                "event_id": self.event_id,
                "event_type": self.event_type,
                "key": self.key,
                "payload": self.payload,
                "occurred_at": self.occurred_at,
                "attempt": self.attempt,
                "error": self.error,
            },
            ensure_ascii=False,
            separators=(",", ":"),
            default=str,
        )

    def to_bytes(self) -> bytes:
        return self.to_json().encode("utf-8")

    @classmethod
    def from_bytes(cls, raw: bytes) -> "Event":
        data = json.loads(raw.decode("utf-8"))
        return cls(
            event_type=str(data["event_type"]),
            key=str(data["key"]),
            payload=dict(data.get("payload") or {}),
            event_id=str(data["event_id"]),
            occurred_at=str(data["occurred_at"]),
            attempt=int(data.get("attempt", 0)),
            error=data.get("error"),
        )

    def retry(self, error: str) -> "Event":
        return replace(
            self,
            event_id=uuid.uuid4().hex,
            occurred_at=datetime.now().astimezone().isoformat(),
            attempt=self.attempt + 1,
            error=error[:2000],
        )


def new_event(event_type: str, key: str, payload: dict[str, Any]) -> Event:
    return Event(
        event_type=event_type,
        key=key,
        payload=payload,
        event_id=uuid.uuid4().hex,
        occurred_at=datetime.now().astimezone().isoformat(),
    )


class KafkaBus:
    """Small synchronous Kafka adapter used by producers and workers."""

    def __init__(
        self,
        settings: Settings,
        *,
        producer: Producer | None = None,
        bootstrap_servers: str | None = None,
    ) -> None:
        self.settings = settings
        self.bootstrap_servers = bootstrap_servers or settings.require_kafka()
        self.producer = producer or Producer(
            {
                "bootstrap.servers": self.bootstrap_servers,
                "client.id": settings.kafka_client_id,
                "acks": "all",
                "enable.idempotence": True,
                "linger.ms": 5,
                "message.max.bytes": 4 * 1024 * 1024,
            }
        )

    def ensure_topics(self, topics: tuple[str, ...] = ALL_TOPICS) -> None:
        admin = AdminClient({"bootstrap.servers": self.bootstrap_servers})
        metadata = admin.list_topics(timeout=15)
        existing = set(metadata.topics)
        missing = [
            NewTopic(
                topic,
                num_partitions=self.settings.kafka_partitions,
                replication_factor=1,
            )
            for topic in topics
            if topic not in existing
        ]
        if not missing:
            return
        futures = admin.create_topics(missing)
        for topic, future in futures.items():
            try:
                future.result()
                logger.info("Created Kafka topic %s", topic)
            except Exception as exc:  # pragma: no cover - broker dependent
                if "TOPIC_ALREADY_EXISTS" in str(exc).upper():
                    continue
                raise

    def publish(self, topic: str, event: Event, *, key: str | None = None) -> None:
        errors: list[Any] = []

        def delivery_report(err: Any, _msg: Any) -> None:
            if err is not None:
                errors.append(err)

        try:
            self.producer.produce(
                topic,
                key=(key or event.key).encode("utf-8"),
                value=event.to_bytes(),
                callback=delivery_report,
            )
            remaining = self.producer.flush(15.0)
        except (BufferError, KafkaError) as exc:
            raise RuntimeError(f"Kafka publish failed for {topic}: {exc}") from exc
        if remaining:
            raise RuntimeError(
                f"Kafka did not acknowledge event {event.event_id} for {topic}"
            )
        if errors:
            raise RuntimeError(f"Kafka delivery failed for {topic}: {errors[0]}")

    def consumer(
        self,
        group_id: str,
        topics: list[str] | tuple[str, ...],
        *,
        auto_offset_reset: str = "earliest",
    ) -> Consumer:
        consumer = Consumer(
            {
                "bootstrap.servers": self.bootstrap_servers,
                "group.id": group_id,
                "client.id": f"{self.settings.kafka_client_id}-{group_id}",
                "auto.offset.reset": auto_offset_reset,
                "enable.auto.commit": False,
                "max.poll.interval.ms": 600000,
                "session.timeout.ms": 30000,
                "allow.auto.create.topics": True,
            }
        )
        consumer.subscribe(list(topics))
        return consumer

    @staticmethod
    def poll(consumer: Consumer, *, timeout: float = 1.0) -> Event | None:
        message = consumer.poll(timeout)
        if message is None:
            return None
        if message.error():
            error = message.error()
            if error.code() == KafkaError._PARTITION_EOF:
                return None
            raise RuntimeError(f"Kafka consumer error: {error}")
        return Event.from_bytes(message.value())


def publish_retry_or_dlq(
    *,
    bus: KafkaBus,
    coordinator: Any,
    source_topic: str,
    event: Event,
    error: str,
    max_attempts: int,
    base_delay_seconds: float,
) -> bool:
    """Schedule a retry in Redis or move an exhausted event to the DLQ.

    Returns True when the event was exhausted and sent to the DLQ.
    """
    if event.attempt + 1 > max_attempts:
        dead = event.retry(error)
        bus.publish(DLQ, dead)
        coordinator.set_status(f"last_dlq:{event.key}", dead.event_id)
        return True
    retried = event.retry(error)
    delay = base_delay_seconds * (2**event.attempt)
    coordinator.retries.schedule(source_topic, retried_payload(retried), delay)
    coordinator.increment("retries_scheduled")
    return False


def retried_payload(event: Event) -> dict[str, Any]:
    return {
        "event_id": event.event_id,
        "event_type": event.event_type,
        "key": event.key,
        "payload": event.payload,
        "occurred_at": event.occurred_at,
        "attempt": event.attempt,
        "error": event.error,
    }


def event_from_payload(data: dict[str, Any]) -> Event:
    return Event(
        event_type=str(data["event_type"]),
        key=str(data["key"]),
        payload=dict(data.get("payload") or {}),
        event_id=str(data["event_id"]),
        occurred_at=str(data.get("occurred_at") or ""),
        attempt=int(data.get("attempt", 0)),
        error=data.get("error"),
    )
