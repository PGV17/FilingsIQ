"""Live Stage 3 verification: extract orders with Gemini and store in SQLite."""

from __future__ import annotations

import argparse
import logging
import sys

from filingsiq.config import Settings
from filingsiq.db import Database
from filingsiq.extractor import ExtractionOutcome, OrderExtractor
from filingsiq.filtering import filter_order_filings
from filingsiq.llm import LLMDailyQuotaExceeded, LLMError
from filingsiq.nse_client import NSEClient, NSEError, parse_nse_date
from filingsiq.pdf_store import PDFStore


def _value_label(outcome: ExtractionOutcome) -> str:
    order = outcome.order
    if order.order_value is None:
        return "<not stated>"
    label = f"{order.order_value:g} {order.unit or ''} {order.currency or ''}"
    if outcome.order_value_inr_cr is not None:
        label += f" -> INR {outcome.order_value_inr_cr:g} crore"
    return " ".join(label.split())


def _print_outcome(outcome: ExtractionOutcome) -> None:
    order = outcome.order
    filing = outcome.filing
    print(f"\n  [{filing.symbol}] {filing.company} ({filing.seq_id})")
    print(f"    desc:       {filing.desc}")
    print(f"    is_order:   {order.is_order}")
    print(f"    order_type: {order.order_type}")
    print(f"    value:      {_value_label(outcome)}")
    print(f"    customer:   {order.customer or '<not stated>'}")
    print(
        f"    classify:   {order.customer_type} / {order.geography} / "
        f"{order.product_or_service or '<not stated>'}"
    )
    print(f"    execution:  {order.execution_period or '<not stated>'}")
    print(f"    confidence: {order.confidence}")
    print(f"    needs_review: {outcome.needs_review}")
    if outcome.duplicate_of:
        print(f"    duplicate_of: {outcome.duplicate_of}")
    if outcome.review_reasons:
        print(f"    review:     {'; '.join(outcome.review_reasons)}")
    print(f"    quote:      {order.evidence_quote or '<none>'}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--date",
        required=True,
        help="NSE date in DD-MM-YYYY format (both from_date and to_date)",
    )
    parser.add_argument(
        "--seq-id",
        action="append",
        default=[],
        help="Only process this seq_id; repeat for multiple filings",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Maximum filtered filings when --seq-id is not supplied (default: 5)",
    )
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be at least 1")

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("google_genai").setLevel(logging.WARNING)

    try:
        day = parse_nse_date(args.date)
        settings = Settings.from_env()
        database = Database(settings)
        with NSEClient(settings) as client:
            filings = client.get_announcements(args.date, args.date)
            matches = filter_order_filings(filings, settings)
            if args.seq_id:
                wanted = set(args.seq_id)
                selected = [match for match in matches if match.filing.seq_id in wanted]
                missing = wanted - {match.filing.seq_id for match in selected}
                if missing:
                    raise ValueError(
                        "Requested seq_id(s) were not in the order-filtered set: "
                        + ", ".join(sorted(missing))
                    )
            else:
                selected = matches[: args.limit]

            done = [
                match
                for match in selected
                if database.is_done(match.filing.seq_id)
            ]
            pending = [
                match
                for match in selected
                if not database.is_done(match.filing.seq_id)
            ]

            store = PDFStore(settings)
            documents = store.process_many(
                [match.filing for match in pending], client
            )

        extractor = OrderExtractor(settings, database)
        outcomes: list[ExtractionOutcome] = []
        pdf_failed = 0
        extraction_failed = 0
        quota_exhausted = False

        for document in documents:
            if document.failed:
                pdf_failed += 1
                database.upsert_filing(
                    document.filing,
                    pdf_path=document.pdf_path,
                    text_path=document.text_path,
                    status="failed",
                    error=document.error or "PDF processing failed",
                )
                print(
                    f"PDF FAILED [{document.filing.symbol} "
                    f"{document.filing.seq_id}]: {document.error}"
                )
                continue
            if quota_exhausted:
                break
            try:
                outcomes.append(extractor.process(document))
            except LLMDailyQuotaExceeded as exc:
                quota_exhausted = True
                print(f"\nDAILY QUOTA: {exc}", file=sys.stderr)
            except (LLMError, ValueError, OSError) as exc:
                extraction_failed += 1
                print(
                    f"EXTRACTION FAILED [{document.filing.symbol} "
                    f"{document.filing.seq_id}]: {exc}",
                    file=sys.stderr,
                )

        needs_review = sum(outcome.needs_review for outcome in outcomes)
        true_orders = sum(outcome.order.is_order for outcome in outcomes)
        print(f"\nStage 3 verification for {day:%d-%m-%Y}")
        print(
            f"NSE: fetched={len(filings)} order_filtered={len(matches)} "
            f"selected={len(selected)}"
        )
        print(f"Idempotency: skipped_done={len(done)} processed={len(pending)}")
        print(
            f"Extraction: structured={len(outcomes)} "
            f"is_order_true={true_orders} needs_review={needs_review} "
            f"pdf_failed={pdf_failed} extraction_failed={extraction_failed}"
        )

        print("\nExtracted results:")
        if not outcomes:
            print("  <none>")
        for outcome in outcomes:
            _print_outcome(outcome)

        counts = database.counts()
        print("\nSQLite:")
        print(
            f"  db={database.path}\n"
            f"  filings={counts['filings']} done={counts['done']} "
            f"failed={counts['failed']} orders={counts['orders']} "
            f"needs_review={counts['needs_review']} fts_rows={counts['fts_rows']}"
        )
        if outcomes:
            sample = outcomes[0]
            query = sample.filing.symbol
            results = database.search_filings(query, limit=3)
            print(f"  FTS query {query!r}: {len(results)} result(s)")
            for row in results:
                print(
                    f"    {row['seq_id']} {row['symbol']} "
                    f"score={row['score']:.4f}"
                )
        if quota_exhausted:
            return 2
        return 0
    except (NSEError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
