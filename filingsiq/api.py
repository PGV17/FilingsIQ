"""FastAPI application: filing search, reports, unified chat, and watchlists."""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from redis import Redis
from redis.exceptions import RedisError

from filingsiq.analysis import analyze_filing
from filingsiq.chat import ChatService, VALID_SCOPES
from filingsiq.config import Settings
from filingsiq.coordination import RedisCoordinator
from filingsiq.db import Database
from filingsiq.nse_client import parse_nse_date
from filingsiq.reports import download_report_pdf, ingest_report_pdf
from filingsiq.retrieval import HybridReportRetriever

logger = logging.getLogger(__name__)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1)
    scope: str = "combined"


class OrderSummaryRequest(BaseModel):
    symbol: str | None = None
    from_date: str | None = None
    to_date: str | None = None
    min_value_inr_cr: float | None = None


class ReportSearchRequest(BaseModel):
    query: str = Field(min_length=1)
    symbol: str | None = None
    fiscal_year: str | None = None
    top_k: int = Field(default=5, ge=1, le=20)


class ReportIngestRequest(BaseModel):
    symbol: str = Field(min_length=1)
    fiscal_year: str = Field(min_length=1)
    pdf_path: str | None = None
    url: str | None = None
    title: str | None = None


class WatchlistItemRequest(BaseModel):
    symbol: str | None = None
    min_value_inr_cr: float | None = Field(default=None, ge=0)
    keyword: str | None = None


class WatchlistCreateRequest(BaseModel):
    name: str = Field(min_length=1)
    items: list[WatchlistItemRequest] = Field(default_factory=list)


def _parse_optional_date(value: str | None, field: str) -> date | None:
    if value is None or not value.strip():
        return None
    text = value.strip()
    try:
        return date.fromisoformat(text)
    except ValueError:
        return parse_nse_date(text, field)


def create_app(
    settings: Settings | None = None,
    *,
    database: Database | None = None,
    retriever: HybridReportRetriever | None = None,
    chat_service: ChatService | None = None,
) -> FastAPI:
    settings = settings or Settings.from_env()
    database = database or Database(settings)
    retriever = retriever or HybridReportRetriever(settings, database=database)
    chat_service = chat_service or ChatService(
        settings, database, retriever=retriever
    )

    app = FastAPI(
        title="FilingsIQ",
        version="0.2.0",
        description=(
            "NSE announcement intelligence, annual-report hybrid retrieval, "
            "and grounded financial chat. Informational only; not investment advice."
        ),
    )

    app.state.settings = settings
    app.state.database = database
    app.state.retriever = retriever
    app.state.chat_service = chat_service

    def _status_payload() -> dict[str, Any]:
        payload: dict[str, Any] = {
            "database": database.counts(),
            "kafka_configured": bool(settings.kafka_bootstrap_servers),
            "redis_configured": bool(settings.redis_url),
            "redis_connected": False,
            "retry_pending": None,
            "redis_status": {},
        }
        if settings.redis_url:
            try:
                redis_client = Redis.from_url(
                    settings.redis_url,
                    decode_responses=True,
                    socket_connect_timeout=2,
                    socket_timeout=2,
                )
                redis_client.ping()
                coordinator = RedisCoordinator(settings, client=redis_client)
                payload["redis_connected"] = True
                payload["retry_pending"] = coordinator.retries.pending()
                payload["redis_status"] = coordinator.read_status()
            except (RedisError, OSError, RuntimeError) as exc:
                payload["redis_error"] = str(exc)
        return payload

    @app.get("/")
    def root() -> dict[str, str]:
        return {
            "name": "FilingsIQ",
            "version": "0.2.0",
            "disclaimer": "Informational only; not investment advice.",
        }

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "database": database.healthcheck()}

    @app.get("/pipeline/status")
    def pipeline_status() -> dict[str, Any]:
        return _status_payload()

    @app.get("/filings/search")
    def search_filings(
        q: str = Query(min_length=1),
        symbol: str | None = None,
        from_date: str | None = None,
        to_date: str | None = None,
        limit: int = Query(default=10, ge=1, le=50),
    ) -> dict[str, Any]:
        try:
            rows = database.search_filings(
                q,
                limit=limit,
                symbol=symbol,
                from_date=_parse_optional_date(from_date, "from_date"),
                to_date=_parse_optional_date(to_date, "to_date"),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"results": rows, "count": len(rows)}

    @app.get("/filings/{seq_id}")
    def get_filing(seq_id: str) -> dict[str, Any]:
        detail = database.get_filing_detail(seq_id)
        if detail is None:
            raise HTTPException(status_code=404, detail="Filing not found")
        return detail

    @app.post("/filings/{seq_id}/analyze")
    def analyze(seq_id: str) -> dict[str, Any]:
        try:
            return analyze_filing(settings, seq_id, database=database)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/orders")
    def orders(
        symbol: str | None = None,
        from_date: str | None = None,
        to_date: str | None = None,
        min_value_inr_cr: float | None = None,
        limit: int = Query(default=50, ge=1, le=500),
    ) -> dict[str, Any]:
        try:
            rows = database.list_orders(
                symbol=symbol,
                from_date=_parse_optional_date(from_date, "from_date"),
                to_date=_parse_optional_date(to_date, "to_date"),
                min_value_inr_cr=min_value_inr_cr,
                limit=limit,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"orders": rows, "count": len(rows)}

    @app.post("/orders/summary")
    def order_summary(request: OrderSummaryRequest) -> dict[str, Any]:
        try:
            rows = database.list_orders(
                symbol=request.symbol,
                from_date=_parse_optional_date(request.from_date, "from_date"),
                to_date=_parse_optional_date(request.to_date, "to_date"),
                min_value_inr_cr=request.min_value_inr_cr,
                limit=5000,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        values = [
            float(row["order_value_inr_cr"])
            for row in rows
            if row.get("order_value_inr_cr") is not None
        ]
        by_symbol: dict[str, int] = {}
        for row in rows:
            symbol = str(row.get("symbol"))
            by_symbol[symbol] = by_symbol.get(symbol, 0) + 1
        return {
            "count": len(rows),
            "orders_with_inr_cr_value": len(values),
            "total_value_inr_cr": round(sum(values), 4) if values else None,
            "average_value_inr_cr": (
                round(sum(values) / len(values), 4) if values else None
            ),
            "max_value_inr_cr": max(values) if values else None,
            "min_value_inr_cr": min(values) if values else None,
            "by_symbol": by_symbol,
            "note": "Missing values are not estimated; only stated values are used.",
        }

    @app.post("/chat")
    def chat(request: ChatRequest) -> dict[str, Any]:
        if request.scope not in VALID_SCOPES:
            raise HTTPException(
                status_code=400,
                detail=f"scope must be one of {sorted(VALID_SCOPES)}",
            )
        try:
            return chat_service.ask(request.question, request.scope).to_dict()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/reports")
    def reports() -> dict[str, Any]:
        rows = database.list_reports()
        return {"reports": rows, "count": len(rows)}

    @app.post("/reports/search")
    def search_reports(request: ReportSearchRequest) -> dict[str, Any]:
        try:
            rows = retriever.search(
                request.query,
                symbol=request.symbol,
                fiscal_year=request.fiscal_year,
                top_k=request.top_k,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Report search failed")
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {"results": rows, "count": len(rows)}

    @app.post("/reports/ingest")
    def ingest_report(request: ReportIngestRequest) -> dict[str, Any]:
        if not request.pdf_path and not request.url:
            raise HTTPException(
                status_code=400, detail="Provide pdf_path or url"
            )
        source_url = request.url
        if request.url:
            safe_symbol = "".join(
                ch for ch in request.symbol.upper() if ch.isalnum() or ch in "._-"
            ) or "REPORT"
            safe_year = "".join(
                ch for ch in request.fiscal_year if ch.isalnum() or ch in "._-"
            ) or "FY"
            settings.reports_dir.mkdir(parents=True, exist_ok=True)
            destination = settings.reports_dir / f"{safe_symbol}_{safe_year}.pdf"
            try:
                pdf_path = download_report_pdf(
                    request.url,
                    destination,
                    timeout_seconds=settings.nse_timeout_seconds,
                    max_bytes=settings.max_download_bytes,
                )
            except Exception as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        else:
            pdf_path = Path(str(request.pdf_path))
        try:
            result = ingest_report_pdf(
                settings,
                symbol=request.symbol,
                fiscal_year=request.fiscal_year,
                pdf_path=pdf_path,
                title=request.title,
                source_url=source_url,
                database=database,
                collection=retriever.collection,
                embedder=getattr(retriever, "embedder", None),
            )
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Report ingestion failed")
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {"status": "ok", "result": asdict(result)}

    @app.get("/watchlists")
    def watchlists() -> dict[str, Any]:
        rows = database.list_watchlists()
        return {"watchlists": rows, "count": len(rows)}

    @app.post("/watchlists")
    def create_watchlist(request: WatchlistCreateRequest) -> dict[str, Any]:
        watchlist_id = database.create_watchlist(request.name)
        try:
            for item in request.items:
                database.add_watchlist_item(
                    watchlist_id=watchlist_id,
                    symbol=item.symbol,
                    min_value_inr_cr=item.min_value_inr_cr,
                    keyword=item.keyword,
                )
        except ValueError as exc:
            database.delete_watchlist(watchlist_id)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"id": watchlist_id, "name": request.name}

    @app.post("/watchlists/{watchlist_id}/items")
    def add_watchlist_item(
        watchlist_id: int, request: WatchlistItemRequest
    ) -> dict[str, Any]:
        try:
            item_id = database.add_watchlist_item(
                watchlist_id=watchlist_id,
                symbol=request.symbol,
                min_value_inr_cr=request.min_value_inr_cr,
                keyword=request.keyword,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"id": item_id, "watchlist_id": watchlist_id}

    @app.delete("/watchlists/{watchlist_id}")
    def delete_watchlist(watchlist_id: int) -> dict[str, Any]:
        deleted = database.delete_watchlist(watchlist_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Watchlist not found")
        return {"deleted": True, "id": watchlist_id}

    @app.get("/alerts")
    def alerts(
        limit: int = Query(default=50, ge=1, le=200),
        since_id: int | None = None,
    ) -> dict[str, Any]:
        rows = database.list_alerts(limit=limit, since_id=since_id)
        return {"alerts": rows, "count": len(rows)}

    @app.get("/alerts/stream")
    async def alerts_stream() -> StreamingResponse:
        async def event_generator():
            last_id = 0
            while True:
                rows = database.list_alerts(limit=50, since_id=last_id)
                for row in reversed(rows):
                    last_id = max(last_id, int(row["id"]))
                    payload = json.dumps(row, ensure_ascii=False, default=str)
                    yield f"event: alert\ndata: {payload}\n\n"
                await asyncio.sleep(2.0)

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache"},
        )

    return app


app = create_app()
