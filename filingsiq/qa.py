"""Daily QA summary over all ingested NSE announcements."""

from __future__ import annotations

import json
from collections import Counter
from datetime import date
from typing import Any

from filingsiq.config import Settings
from filingsiq.db import Database

DISCLAIMER = "This is informational only and not investment advice."


def daily_qa(
    settings: Settings | None = None,
    *,
    day: date,
    database: Database | None = None,
) -> dict[str, Any]:
    settings = settings or Settings.from_env()
    database = database or Database(settings)
    filings = database.list_filings_for_date(day)
    order_rows = database.list_orders_for_date(day)
    by_status = Counter(str(row.get("status") or "unknown") for row in filings)
    by_tag: Counter[str] = Counter()
    for row in filings:
        try:
            tags = json.loads(row.get("tags") or "[]")
        except (TypeError, ValueError):
            tags = []
        for tag in tags if isinstance(tags, list) else []:
            by_tag[str(tag)] += 1
    actual_orders = [row for row in order_rows if bool(row.get("is_order"))]
    valued = [
        row
        for row in actual_orders
        if row.get("order_value_inr_cr") is not None
    ]
    valued.sort(
        key=lambda row: float(row["order_value_inr_cr"]),
        reverse=True,
    )
    top_orders = [
        {
            "seq_id": row.get("seq_id"),
            "symbol": row.get("symbol"),
            "company": row.get("company"),
            "filed_at": row.get("filed_at"),
            "order_value_inr_cr": row.get("order_value_inr_cr"),
            "customer": row.get("customer"),
            "product_or_service": row.get("product_or_service"),
            "confidence": row.get("confidence"),
            "needs_review": bool(row.get("needs_review")),
        }
        for row in valued[:5]
    ]
    return {
        "day": day.isoformat(),
        "total_filings": len(filings),
        "by_status": dict(sorted(by_status.items())),
        "by_tag": dict(by_tag.most_common()),
        "order_candidates": sum(
            1 for row in filings if bool(row.get("is_order_candidate"))
        ),
        "orders_extracted": len(actual_orders),
        "orders_with_value": len(valued),
        "orders_value_inr_cr_total": (
            round(sum(float(row["order_value_inr_cr"]) for row in valued), 4)
            if valued
            else None
        ),
        "orders_needs_review": sum(
            1 for row in actual_orders if bool(row.get("needs_review"))
        ),
        "orders_duplicates": sum(
            1 for row in actual_orders if row.get("duplicate_of")
        ),
        "top_orders": top_orders,
        "failed_or_skipped": [
            {
                "seq_id": row.get("seq_id"),
                "symbol": row.get("symbol"),
                "status": row.get("status"),
                "error": row.get("error"),
            }
            for row in filings
            if row.get("status") in {"failed", "skipped"}
        ],
        "disclaimer": DISCLAIMER,
    }


def format_daily_qa(report: dict[str, Any]) -> str:
    lines = [
        f"FilingsIQ daily QA: {report['day']}",
        f"Total announcements: {report['total_filings']}",
        f"By status: {report['by_status']}",
        f"By tag: {report['by_tag']}",
        f"Order candidates: {report['order_candidates']}",
        (
            f"Orders extracted: {report['orders_extracted']} "
            f"(with explicit value: {report['orders_with_value']}, "
            f"review: {report['orders_needs_review']}, "
            f"duplicates: {report['orders_duplicates']})"
        ),
    ]
    if report["orders_value_inr_cr_total"] is not None:
        lines.append(
            "Sum of explicitly stated order values: "
            f"INR {report['orders_value_inr_cr_total']:,.4f} crore"
        )
    else:
        lines.append("Sum of explicitly stated order values: <not available>")
    if report["top_orders"]:
        lines.append("Top orders by stated INR crore value:")
        for order in report["top_orders"]:
            lines.append(
                f"  - [{order['symbol']}] {order['order_value_inr_cr']} crore "
                f"seq_id={order['seq_id']} customer={order['customer']} "
                f"product={order['product_or_service']} "
                f"review={order['needs_review']}"
            )
    if report["failed_or_skipped"]:
        lines.append("Failed/skipped filings:")
        for row in report["failed_or_skipped"]:
            lines.append(
                f"  - [{row['symbol']}] {row['seq_id']} {row['status']}: "
                f"{row['error']}"
            )
    lines.append(f"\n{report['disclaimer']}")
    return "\n".join(lines)
