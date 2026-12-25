"""Command-line interface for the event-driven FilingsIQ system."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from filingsiq.config import Settings
from filingsiq.extractor import ExtractionOutcome
from filingsiq.nse_client import NSEError, parse_nse_date
from filingsiq.pipeline import DailyPipeline, PipelineSummary


def _configure_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(levelname)s %(name)s: %(message)s",
    )
    for name in ("urllib3", "httpx", "google_genai", "pdfminer", "chromadb"):
        logging.getLogger(name).setLevel(logging.WARNING)


def _today(settings: Settings) -> date:
    return datetime.now(ZoneInfo(settings.nse_timezone)).date()


def _parse_day(value: str) -> date:
    text = value.strip()
    if len(text) == 10 and text[4] == "-" and text[7] == "-":
        try:
            return date.fromisoformat(text)
        except ValueError:
            pass
    return parse_nse_date(text)


def _print_json(value: object) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, default=str))


# ---------------------------------------------------------------------------
# Legacy sequential order pipeline (kept for comparison and local debugging)
# ---------------------------------------------------------------------------


def _format_number(value: float) -> str:
    return f"{value:,.4f}".rstrip("0").rstrip(".")


def _value_label(outcome: ExtractionOutcome) -> str:
    order = outcome.order
    if order.order_value is None:
        return "<not stated>"
    label = (
        f"{_format_number(order.order_value)} "
        f"{order.unit or ''} {order.currency or ''}"
    ).strip()
    if outcome.order_value_inr_cr is not None:
        label += f" -> INR {_format_number(outcome.order_value_inr_cr)} crore"
    return label


def _print_outcome(outcome: ExtractionOutcome) -> None:
    filing = outcome.filing
    order = outcome.order
    status = "order=yes" if order.is_order else "order=no"
    print(
        f"  [{filing.symbol}] {status} type={order.order_type} "
        f"value={_value_label(outcome)} confidence={order.confidence}"
    )
    if outcome.needs_review:
        reasons = "; ".join(outcome.review_reasons)
        print(f"    review=yes: {reasons}")
    if outcome.duplicate_of:
        print(f"    duplicate_of={outcome.duplicate_of}")


def _print_legacy_summary(summary: PipelineSummary) -> None:
    to_process = (
        summary.selected
        - summary.skipped_done
        - summary.skipped_unprocessable
    )
    print(f"\nFilingsIQ legacy pipeline: {summary.day:%a %d %b %Y}")
    print(
        f"NSE: fetched={summary.fetched} "
        f"order_filtered={summary.filtered} selected={summary.selected}"
    )
    print(
        f"State: skipped_done={summary.skipped_done} "
        f"skipped_unprocessable={summary.skipped_unprocessable} "
        f"reprocessed={summary.reset} to_process={to_process}"
    )
    print(
        "PDF: "
        f"downloaded={summary.pdf_downloaded} "
        f"cached={summary.pdf_cached} "
        f"failed={summary.pdf_failed} "
        f"skipped={summary.skipped_unprocessable} "
        f"scanned={summary.scanned}"
    )
    print(
        "Extraction: "
        f"structured={summary.structured} "
        f"is_order_true={summary.is_order_true} "
        f"needs_review={summary.needs_review} "
        f"duplicates={summary.duplicates} "
        f"failed={summary.extraction_failed}"
    )
    if summary.quota_exhausted:
        print(
            "Quota: Gemini daily quota exhausted; remaining filings stay "
            "retryable."
        )
    if summary.not_done and not summary.dry_run:
        print(f"Database: not_done={summary.not_done}")
    if summary.outcomes:
        print("\nResults:")
        for outcome in summary.outcomes:
            _print_outcome(outcome)
    status = (
        "dry-run"
        if summary.dry_run
        else ("ok" if summary.succeeded else "partial")
    )
    print(
        "\nSummary: "
        f"fetched={summary.fetched} filtered={summary.filtered} "
        f"structured={summary.structured} review={summary.needs_review} "
        f"skipped={summary.skipped_unprocessable} "
        f"not_done={summary.not_done} status={status} "
        f"elapsed={summary.elapsed_seconds:.1f}s"
    )
    print("This is informational only and not investment advice.")


def _build_legacy_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m filingsiq --date ...",
        description=(
            "Legacy synchronous order-only pipeline. Prefer the event-driven "
            "subcommands (ingest, watch, worker, qa, api)."
        ),
    )
    parser.add_argument("--date", help="NSE date in DD-MM-YYYY; defaults to today")
    parser.add_argument("--limit", type=int, help="Process only first N order candidates")
    parser.add_argument("--seq-id", action="append", default=[])
    parser.add_argument("--reprocess", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _run_legacy(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    day = parse_nse_date(args.date) if args.date else _today(settings)
    if not args.dry_run:
        settings.require_gemini_api_key()
    summary = DailyPipeline(settings).run(
        day,
        limit=args.limit,
        seq_ids=args.seq_id,
        reprocess=args.reprocess,
        dry_run=args.dry_run,
    )
    if summary.dry_run:
        print(f"Dry run for {day:%d-%m-%Y}: no PDFs or Gemini calls made.")
    _print_legacy_summary(summary)
    return summary.exit_code


# ---------------------------------------------------------------------------
# Event-driven pipeline commands
# ---------------------------------------------------------------------------


def _print_ingest_summary(summary) -> None:
    mode = "dry-run" if summary.dry_run else "published"
    print(
        f"FilingsIQ ingest {summary.from_date.isoformat()}.."
        f"{summary.to_date.isoformat()} ({mode})"
    )
    print(
        f"days={summary.days} fetched={summary.fetched} "
        f"order_candidates={summary.order_candidates} "
        f"selected={summary.selected} published={summary.published}"
    )
    print(
        f"skipped_terminal={summary.skipped_terminal} "
        f"skipped_inflight={summary.skipped_inflight} "
        f"failed_days={summary.failed_days}"
    )


def _cmd_ingest(args: argparse.Namespace) -> int:
    from filingsiq.ingestion import discover_range

    settings = Settings.from_env()
    day = _parse_day(args.date) if args.date else _today(settings)
    summary = discover_range(
        settings,
        from_date=day,
        to_date=day,
        force=args.force,
        dry_run=args.dry_run,
        limit=args.limit,
        symbol=args.symbol,
    )
    _print_ingest_summary(summary)
    return summary.exit_code


def _cmd_backfill(args: argparse.Namespace) -> int:
    from filingsiq.ingestion import discover_range

    settings = Settings.from_env()
    start = _parse_day(args.start_date)
    end = _parse_day(args.end_date)
    summary = discover_range(
        settings,
        from_date=start,
        to_date=end,
        force=args.force,
        dry_run=args.dry_run,
        limit=args.limit,
        symbol=args.symbol,
    )
    _print_ingest_summary(summary)
    return summary.exit_code


def _cmd_watch(args: argparse.Namespace) -> int:
    from filingsiq.ingestion import watch_forever

    settings = Settings.from_env()
    settings.require_kafka()
    watch_forever(
        settings,
        interval_seconds=args.interval,
        max_iterations=args.iterations,
    )
    return 0


def _cmd_worker(args: argparse.Namespace) -> int:
    from filingsiq.workers import run_worker

    settings = Settings.from_env()
    settings.require_kafka()
    settings.require_redis()
    print(f"Starting worker role={args.role}", flush=True)
    run_worker(args.role, settings, max_messages=args.max_messages)
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    from filingsiq.coordination import RedisCoordinator
    from filingsiq.db import Database

    settings = Settings.from_env()
    database = Database(settings)
    payload: dict[str, object] = {
        "database": database.counts(),
        "kafka_bootstrap_servers": settings.kafka_bootstrap_servers,
        "redis_url_configured": bool(settings.redis_url),
        "redis_connected": False,
        "redis_status": {},
        "retry_pending": None,
    }
    if settings.redis_url:
        try:
            coordinator = RedisCoordinator(settings)
            payload["redis_connected"] = coordinator.ping()
            payload["redis_status"] = coordinator.read_status()
            payload["retry_pending"] = coordinator.retries.pending()
            payload["recent_alerts"] = coordinator.recent_alerts(10)
        except Exception as exc:
            payload["redis_error"] = str(exc)
    if args.json:
        _print_json(payload)
        return 0
    print("FilingsIQ status")
    print(f"Database: {payload['database']}")
    print(f"Kafka: {settings.kafka_bootstrap_servers or '<not configured>'}")
    print(f"Redis connected: {payload['redis_connected']}")
    if payload.get("redis_error"):
        print(f"Redis error: {payload['redis_error']}")
    if payload.get("redis_status"):
        print(f"Redis status: {payload['redis_status']}")
    if payload.get("retry_pending") is not None:
        print(f"Pending retries: {payload['retry_pending']}")
    return 0


def _cmd_replay(args: argparse.Namespace) -> int:
    from filingsiq.workers import replay_dlq

    settings = Settings.from_env()
    settings.require_kafka()
    count = replay_dlq(settings, limit=args.limit, idle_timeout_seconds=args.idle_timeout)
    print(f"Replayed {count} DLQ event(s) to original topics.")
    return 0


def _cmd_qa(args: argparse.Namespace) -> int:
    from filingsiq.qa import daily_qa, format_daily_qa

    settings = Settings.from_env()
    day = _parse_day(args.date) if args.date else _today(settings)
    report = daily_qa(settings, day=day)
    if args.json:
        _print_json(report)
    else:
        print(format_daily_qa(report))
    return 0


def _cmd_api(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run(
        "filingsiq.api:app",
        host=args.host,
        port=args.port,
        log_level=args.uvicorn_log_level,
        access_log=not args.no_access_log,
    )
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    from filingsiq.chat import ChatService
    from filingsiq.db import Database

    settings = Settings.from_env()
    service = ChatService(settings, Database(settings))
    result = service.ask(args.question, args.scope)
    if args.json:
        _print_json(result.to_dict())
    else:
        print(result.answer)
        if result.citations:
            print("\nCitations:")
            for item in result.citations:
                if item.get("type") == "filing":
                    print(
                        f"  - filing {item.get('seq_id')} "
                        f"{item.get('symbol')} {item.get('filed_at')}"
                    )
                else:
                    print(
                        f"  - report {item.get('symbol')} "
                        f"{item.get('fiscal_year')} chunk {item.get('chunk_index')} "
                        f"pages {item.get('page_start')}-{item.get('page_end')}"
                    )
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    from filingsiq.db import Database

    settings = Settings.from_env()
    database = Database(settings)
    rows = database.search_filings(
        args.query,
        limit=args.limit,
        symbol=args.symbol,
        from_date=_parse_day(args.from_date) if args.from_date else None,
        to_date=_parse_day(args.to_date) if args.to_date else None,
    )
    if args.json:
        _print_json({"results": rows, "count": len(rows)})
    else:
        print(f"Found {len(rows)} filing(s)")
        for row in rows:
            print(
                f"- [{row['symbol']}] {row['seq_id']} {row['filed_at']} "
                f"{row['description']}\n  {row.get('excerpt', '')}"
            )
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    from filingsiq.analysis import analyze_filing

    settings = Settings.from_env()
    settings.require_gemini_api_key()
    result = analyze_filing(settings, args.seq_id)
    _print_json(result)
    print("\nThis is informational only and not investment advice.")
    return 0


# ---------------------------------------------------------------------------
# Reports and watchlists
# ---------------------------------------------------------------------------


def _cmd_report_ingest(args: argparse.Namespace) -> int:
    from filingsiq.db import Database
    from filingsiq.reports import download_report_pdf, ingest_report_pdf

    settings = Settings.from_env()
    if not args.pdf and not args.url:
        raise ValueError("Provide --pdf PATH or --url URL")
    source_url = args.url
    if args.url:
        safe_symbol = "".join(
            ch for ch in args.symbol.upper() if ch.isalnum() or ch in "._-"
        ) or "REPORT"
        safe_year = "".join(
            ch for ch in args.fiscal_year if ch.isalnum() or ch in "._-"
        ) or "FY"
        settings.reports_dir.mkdir(parents=True, exist_ok=True)
        destination = settings.reports_dir / f"{safe_symbol}_{safe_year}.pdf"
        pdf_path = download_report_pdf(
            args.url,
            destination,
            timeout_seconds=settings.nse_timeout_seconds,
            max_bytes=settings.max_download_bytes,
        )
    else:
        pdf_path = Path(args.pdf)
    result = ingest_report_pdf(
        settings,
        symbol=args.symbol,
        fiscal_year=args.fiscal_year,
        pdf_path=pdf_path,
        title=args.title,
        source_url=source_url,
        database=Database(settings),
    )
    _print_json(asdict(result))
    return 0


def _cmd_report_search(args: argparse.Namespace) -> int:
    from filingsiq.retrieval import HybridReportRetriever

    settings = Settings.from_env()
    retriever = HybridReportRetriever(settings)
    rows = retriever.search(
        args.query,
        symbol=args.symbol,
        fiscal_year=args.fiscal_year,
        top_k=args.top_k,
    )
    if args.json:
        _print_json({"results": rows, "count": len(rows)})
    else:
        print(f"Found {len(rows)} report chunk(s)")
        for row in rows:
            print(
                f"- [{row['symbol']} {row['fiscal_year']}] "
                f"chunk={row['chunk_index']} pages={row.get('page_start')}-"
                f"{row.get('page_end')} score={row['score']:.4f}\n"
                f"  {row.get('excerpt', '')}"
            )
    return 0


def _cmd_report_list(args: argparse.Namespace) -> int:
    from filingsiq.db import Database

    settings = Settings.from_env()
    rows = Database(settings).list_reports()
    _print_json({"reports": rows, "count": len(rows)})
    return 0


def _cmd_watchlist_list(args: argparse.Namespace) -> int:
    from filingsiq.db import Database

    settings = Settings.from_env()
    rows = Database(settings).list_watchlists()
    _print_json({"watchlists": rows, "count": len(rows)})
    return 0


def _cmd_watchlist_add(args: argparse.Namespace) -> int:
    from filingsiq.db import Database

    settings = Settings.from_env()
    database = Database(settings)
    watchlist_id = args.watchlist_id
    if watchlist_id is None:
        if not args.name:
            raise ValueError("Provide --watchlist-id ID or --name NAME")
        watchlist_id = database.create_watchlist(args.name)
    item_id = database.add_watchlist_item(
        watchlist_id=watchlist_id,
        symbol=args.symbol,
        min_value_inr_cr=args.min_value,
        keyword=args.keyword,
    )
    _print_json({"watchlist_id": watchlist_id, "item_id": item_id})
    return 0


def _cmd_watchlist_delete(args: argparse.Namespace) -> int:
    from filingsiq.db import Database

    settings = Settings.from_env()
    deleted = Database(settings).delete_watchlist(args.id)
    if not deleted:
        raise ValueError(f"Unknown watchlist id: {args.id}")
    print(f"Deleted watchlist {args.id}")
    return 0


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m filingsiq",
        description=(
            "FilingsIQ: all-NSE-announcement event pipeline, selective Gemini "
            "analysis, annual-report hybrid RAG, FastAPI chat, and watchlists. "
            "Remember to set .env before starting Kafka/Redis/API workloads."
        ),
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="Logging level (default: INFO)",
    )
    sub = parser.add_subparsers(dest="command")

    ingest = sub.add_parser(
        "ingest", help="Publish one day's announcements to Kafka"
    )
    ingest.add_argument("--date", help="Day in DD-MM-YYYY or YYYY-MM-DD; default today")
    ingest.add_argument("--limit", type=int, help="Publish only first N unseen filings")
    ingest.add_argument("--symbol", help="Optional NSE symbol filter")
    ingest.add_argument("--force", action="store_true", help="Reset and republish")
    ingest.add_argument("--dry-run", action="store_true", help="No Kafka publish or DB change")
    ingest.set_defaults(func=_cmd_ingest)

    backfill = sub.add_parser(
        "backfill", help="Publish a historical NSE date range to Kafka"
    )
    backfill.add_argument("--from-date", required=True, help="Start DD-MM-YYYY")
    backfill.add_argument("--to-date", required=True, help="End DD-MM-YYYY")
    backfill.add_argument("--limit", type=int, help="Limit published filings per run")
    backfill.add_argument("--symbol", help="Optional NSE symbol filter")
    backfill.add_argument("--force", action="store_true", help="Reset and republish")
    backfill.add_argument("--dry-run", action="store_true", help="No Kafka publish or DB change")
    backfill.set_defaults(func=_cmd_backfill)

    watch = sub.add_parser(
        "watch", help="Continuously poll today's NSE announcements and publish new ones"
    )
    watch.add_argument("--interval", type=int, help="Polling interval seconds")
    watch.add_argument("--iterations", type=int, help="Stop after N polls (test mode)")
    watch.set_defaults(func=_cmd_watch)

    worker = sub.add_parser("worker", help="Run one Kafka/Redis worker role")
    worker.add_argument(
        "role", choices=["pdf", "extract", "store", "alerts", "retry"]
    )
    worker.add_argument("--max-messages", type=int, help="Stop after N messages/iterations")
    worker.set_defaults(func=_cmd_worker)

    status = sub.add_parser("status", help="Show database and Redis/Kafka live status")
    status.add_argument("--json", action="store_true")
    status.set_defaults(func=_cmd_status)

    replay = sub.add_parser("replay", help="Replay dead-letter Kafka events")
    replay.add_argument("--dlq", action="store_true", default=True, help="Replay filings.dlq")
    replay.add_argument("--limit", type=int, default=100)
    replay.add_argument("--idle-timeout", type=float, default=3.0)
    replay.set_defaults(func=_cmd_replay)

    qa = sub.add_parser("qa", help="Show daily QA summary for all announcements")
    qa.add_argument("--date", help="Day in DD-MM-YYYY or YYYY-MM-DD; default today")
    qa.add_argument("--json", action="store_true")
    qa.set_defaults(func=_cmd_qa)

    api = sub.add_parser("api", help="Run the FastAPI server")
    api.add_argument("--host", default="127.0.0.1")
    api.add_argument("--port", type=int, default=8000)
    api.add_argument("--uvicorn-log-level", default="info")
    api.add_argument("--no-access-log", action="store_true")
    api.set_defaults(func=_cmd_api)

    ask = sub.add_parser("ask", help="Ask the grounded unified chatbot")
    ask.add_argument("question")
    ask.add_argument("--scope", choices=["filings", "reports", "combined"], default="combined")
    ask.add_argument("--json", action="store_true")
    ask.set_defaults(func=_cmd_ask)

    search = sub.add_parser("search", help="Search all filing text using SQLite FTS5")
    search.add_argument("query")
    search.add_argument("--symbol")
    search.add_argument("--from-date")
    search.add_argument("--to-date")
    search.add_argument("--limit", type=int, default=10)
    search.add_argument("--json", action="store_true")
    search.set_defaults(func=_cmd_search)

    analyze = sub.add_parser("analyze", help="Run on-demand general analysis of one filing")
    analyze.add_argument("--seq-id", required=True)
    analyze.set_defaults(func=_cmd_analyze)

    report = sub.add_parser("report", help="Annual-report ingestion and hybrid search")
    report_sub = report.add_subparsers(dest="report_command", required=True)
    report_ingest = report_sub.add_parser("ingest")
    report_ingest.add_argument("--symbol", required=True)
    report_ingest.add_argument("--year", dest="fiscal_year", required=True)
    report_ingest.add_argument("--pdf")
    report_ingest.add_argument("--url")
    report_ingest.add_argument("--title")
    report_ingest.set_defaults(func=_cmd_report_ingest)
    report_search = report_sub.add_parser("search")
    report_search.add_argument("query")
    report_search.add_argument("--symbol")
    report_search.add_argument("--year", dest="fiscal_year")
    report_search.add_argument("--top-k", type=int)
    report_search.add_argument("--json", action="store_true")
    report_search.set_defaults(func=_cmd_report_search)
    report_list = report_sub.add_parser("list")
    report_list.set_defaults(func=_cmd_report_list)

    watchlist = sub.add_parser("watchlist", help="Manage watchlists")
    watchlist_sub = watchlist.add_subparsers(dest="watchlist_command", required=True)
    wl_list = watchlist_sub.add_parser("list")
    wl_list.set_defaults(func=_cmd_watchlist_list)
    wl_add = watchlist_sub.add_parser("add")
    wl_add.add_argument("--watchlist-id", type=int)
    wl_add.add_argument("--name", help="Create a new watchlist with this name")
    wl_add.add_argument("--symbol")
    wl_add.add_argument("--min-value", type=float)
    wl_add.add_argument("--keyword")
    wl_add.set_defaults(func=_cmd_watchlist_add)
    wl_delete = watchlist_sub.add_parser("delete")
    wl_delete.add_argument("--id", type=int, required=True)
    wl_delete.set_defaults(func=_cmd_watchlist_delete)

    legacy = sub.add_parser(
        "legacy-day", help="Run the old sequential order-only daily pipeline"
    )
    legacy.add_argument("--date")
    legacy.add_argument("--limit", type=int)
    legacy.add_argument("--seq-id", action="append", default=[])
    legacy.add_argument("--reprocess", action="store_true")
    legacy.add_argument("--dry-run", action="store_true")
    legacy.set_defaults(func=_run_legacy)

    return parser


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    # Backward compatibility: old `python -m filingsiq --date ...` invocation.
    legacy_flags = {"--date", "--limit", "--seq-id", "--reprocess", "--dry-run"}
    if argv and argv[0] in legacy_flags:
        legacy_parser = _build_legacy_parser()
        args = legacy_parser.parse_args(argv)
        _configure_logging()
        try:
            return _run_legacy(args)
        except (NSEError, ValueError, OSError, RuntimeError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1

    parser = _build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 0
    _configure_logging(args.log_level)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    except (NSEError, ValueError, OSError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # pragma: no cover - broker/client dependent
        logging.getLogger(__name__).exception("Command failed")
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
