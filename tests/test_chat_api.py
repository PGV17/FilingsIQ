from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from filingsiq import api as api_module
from filingsiq.api import create_app
from filingsiq.chat import DISCLAIMER, ChatService
from filingsiq.config import Settings
from filingsiq.db import Database


def seed_database(database: Database, filing_factory, settings: Settings) -> None:
    filing = filing_factory(seq_id="CHAT-1", symbol="ACME")
    text = (
        "ACME Industries received a highway tolling equipment work order from "
        "NHAI worth INR 100 crore on 11 December 2026."
    )
    database.record_discovered(
        filing, is_order_candidate=True, tags=("order", "order_keyword")
    )
    database.record_pdf_ready(
        filing,
        pdf_path=Path("data/filings/acme.pdf"),
        text_path=None,
        text=text,
        source="pymupdf",
        is_scanned=False,
        is_order_candidate=True,
        tags=("order",),
    )
    database.record_extracted(
        filing,
        order={
            "is_order": True,
            "order_value": 100.0,
            "unit": "crore",
            "currency": "INR",
            "customer": "NHAI",
            "customer_type": "government",
            "geography": "domestic",
            "order_type": "firm_order",
            "product_or_service": "Highway tolling equipment",
            "execution_period": "12 months",
            "evidence_quote": "work order from NHAI worth INR 100 crore",
            "confidence": "high",
        },
        order_value_inr_cr=100.0,
        review_reasons=[],
        tags=("order",),
    )
    other = filing_factory(
        seq_id="CHAT-2",
        symbol="BETA",
        desc="Board Meeting",
        attachment_text="Board meeting to approve audited results",
    )
    database.record_discovered(
        other, is_order_candidate=False, tags=("board_meeting",)
    )
    database.record_pdf_ready(
        other,
        pdf_path=None,
        text_path=None,
        text="Notice of board meeting to approve audited financial results.",
        source="pymupdf",
        is_scanned=False,
        is_order_candidate=False,
        tags=("board_meeting",),
    )


class FakeRetriever:
    collection = object()

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def search(self, query, *, symbol=None, fiscal_year=None, top_k=None):
        self.calls.append(
            {
                "query": query,
                "symbol": symbol,
                "fiscal_year": fiscal_year,
                "top_k": top_k,
            }
        )
        return [
            {
                "id": "ACME:FY2026:0",
                "symbol": "ACME",
                "fiscal_year": "FY2026",
                "chunk_index": 0,
                "page_start": 10,
                "page_end": 12,
                "text": "Revenue grew on export demand.",
                "excerpt": "Revenue grew on export demand.",
                "score": 0.03,
                "fts_rank": 1,
                "vector_rank": 1,
            }
        ]


def test_chat_tool_loop_uses_python_sql_and_adds_disclaimer(
    settings: Settings, database: Database, filing_factory
) -> None:
    seed_database(database, filing_factory, settings)
    responses = iter(
        [
            json.dumps(
                {
                    "type": "tool_calls",
                    "tool_calls": [
                        {"name": "search_filings", "args": {"query": "highway"}}
                    ],
                }
            ),
            json.dumps(
                {
                    "type": "tool_calls",
                    "tool_calls": [
                        {
                            "name": "order_summary",
                            "args": {"symbol": "ACME"},
                        }
                    ],
                }
            ),
            "ACME reported a highway tolling equipment order worth INR 100 crore.",
        ]
    )
    calls: list[tuple[str, str, list | None]] = []

    def fake_answer(system: str, user: str, tools=None) -> str:
        calls.append((system, user, tools))
        return next(responses)

    service = ChatService(
        settings,
        database,
        retriever=FakeRetriever(),  # type: ignore[arg-type]
        answer_fn=fake_answer,
    )
    result = service.ask("What orders did ACME report?", scope="filings")
    assert result.tool_calls[0]["name"] == "search_filings"
    assert result.tool_calls[1]["name"] == "order_summary"
    assert DISCLAIMER in result.answer
    assert any(
        item.get("type") == "filing" and item.get("seq_id") == "CHAT-1"
        for item in result.citations
    )
    # The final Gemini prompt includes Python-calculated summary facts.
    final_prompt = calls[-1][1]
    assert '"total_value_inr_cr": 100.0' in final_prompt
    assert all(tool["name"] != "search_reports" for tool in calls[0][2])
    assert result.disclaimer == DISCLAIMER


def test_report_scope_tool_and_scope_enforcement(
    settings: Settings, database: Database, filing_factory
) -> None:
    seed_database(database, filing_factory, settings)
    retriever = FakeRetriever()
    responses = iter(
        [
            json.dumps(
                {
                    "type": "tool_calls",
                    "tool_calls": [
                        {
                            "name": "search_reports",
                            "args": {"query": "export demand", "symbol": "ACME"},
                        }
                    ],
                }
            ),
            "Annual report says revenue grew on export demand [ACME FY2026 chunk 0].",
        ]
    )

    def fake_answer(system, user, tools=None):
        return next(responses)

    service = ChatService(
        settings,
        database,
        retriever=retriever,  # type: ignore[arg-type]
        answer_fn=fake_answer,
    )
    result = service.ask("What drove revenue?", scope="reports")
    assert result.tool_calls == [
        {"name": "search_reports", "args": {"query": "export demand", "symbol": "ACME"}}
    ]
    assert retriever.calls[0]["symbol"] == "ACME"
    assert result.citations[0]["type"] == "report"
    assert result.citations[0]["fiscal_year"] == "FY2026"

    # A report tool is rejected in filings-only scope.
    service.answer_fn = lambda system, user, tools=None: json.dumps(
        {
            "type": "tool_calls",
            "tool_calls": [
                {"name": "search_reports", "args": {"query": "anything"}}
            ],
        }
    ) if "Tool results so far" not in user else "No report tool allowed."
    rejected = service.ask("What reports exist?", scope="filings")
    assert rejected.citations == []
    assert rejected.answer.startswith("No report tool allowed.")


def test_api_health_search_orders_chat_and_watchlists(
    settings: Settings, database: Database, filing_factory, monkeypatch
) -> None:
    seed_database(database, filing_factory, settings)
    retriever = FakeRetriever()

    def fake_answer(system, user, tools=None):
        return "ACME reported an INR 100 crore order. " + DISCLAIMER

    chat_service = ChatService(
        settings,
        database,
        retriever=retriever,  # type: ignore[arg-type]
        answer_fn=fake_answer,
    )

    def fake_analyze(_settings, seq_id, *, database=None, extractor=None):
        return {
            "seq_id": seq_id,
            "symbol": "ACME",
            "company": "Acme Industries Limited",
            "filing_type": "order",
            "summary": "Order worth INR 100 crore.",
            "key_points": ["Customer NHAI"],
        }

    monkeypatch.setattr(api_module, "analyze_filing", fake_analyze)
    app = create_app(
        settings,
        database=database,
        retriever=retriever,  # type: ignore[arg-type]
        chat_service=chat_service,
    )
    client = TestClient(app)

    assert client.get("/health").json()["status"] == "ok"
    status = client.get("/pipeline/status").json()
    assert status["database"]["filings"] == 2

    search = client.get("/filings/search", params={"q": "highway"}).json()
    assert search["count"] == 1
    assert search["results"][0]["seq_id"] == "CHAT-1"

    detail = client.get("/filings/CHAT-1").json()
    assert detail["order"]["order_value_inr_cr"] == 100.0

    orders = client.get("/orders", params={"symbol": "ACME"}).json()
    assert orders["count"] == 1
    summary = client.post("/orders/summary", json={"symbol": "ACME"}).json()
    assert summary["total_value_inr_cr"] == 100.0

    analyzed = client.post("/filings/CHAT-1/analyze").json()
    assert analyzed["filing_type"] == "order"

    chat_response = client.post(
        "/chat", json={"question": "What did ACME report?", "scope": "filings"}
    )
    assert chat_response.status_code == 200
    chat_json = chat_response.json()
    assert "not investment advice" in chat_json["answer"]
    assert chat_json["disclaimer"] == DISCLAIMER

    report_search = client.post(
        "/reports/search", json={"query": "export demand", "symbol": "ACME"}
    ).json()
    assert report_search["count"] == 1
    assert retriever.calls

    created = client.post(
        "/watchlists",
        json={
            "name": "Large orders",
            "items": [{"symbol": "ACME", "min_value_inr_cr": 50.0}],
        },
    )
    assert created.status_code == 200
    watchlist_id = created.json()["id"]
    watchlists = client.get("/watchlists").json()
    assert watchlists["count"] == 1
    assert watchlists["watchlists"][0]["items"][0]["symbol"] == "ACME"

    added = client.post(
        f"/watchlists/{watchlist_id}/items",
        json={"keyword": "tolling"},
    )
    assert added.status_code == 200
    alerts = client.get("/alerts").json()
    assert alerts["count"] == 0

    bad_chat = client.post("/chat", json={"question": "x", "scope": "invalid"})
    assert bad_chat.status_code == 400

    deleted = client.delete(f"/watchlists/{watchlist_id}")
    assert deleted.status_code == 200
    assert client.get("/watchlists").json()["count"] == 0
