"""Live Stage 2 verification: download PDFs and extract filing text."""

from __future__ import annotations

import argparse
import logging
import sys

from filingsiq.config import Settings
from filingsiq.filtering import filter_order_filings
from filingsiq.nse_client import NSEClient, NSEError, parse_nse_date
from filingsiq.pdf_store import FilingDocument, PDFStore


def _size(bytes_count: int) -> str:
    if bytes_count >= 1024 * 1024:
        return f"{bytes_count / (1024 * 1024):.1f} MB"
    return f"{bytes_count / 1024:.1f} KB"


def _print_result(result: FilingDocument) -> None:
    filing = result.filing
    print(f"\n  [{filing.symbol}] {filing.company} ({filing.seq_id})")
    print(
        "    download: "
        f"{result.download_status}, {_size(result.size_bytes)}, "
        f"Content-Type={result.content_type or '<cached/unknown>'}"
    )
    if result.pdf_path is not None:
        print(f"    pdf:      {result.pdf_path}")
    if result.text_status == "extracted":
        print(
            f"    text:     extracted {result.text_chars:,} chars, "
            f"{result.pages} pages via {result.extraction_method}"
        )
        print(f"    textfile: {result.text_path}")
    elif result.text_status == "scanned":
        print(
            f"    text:     SCANNED - only {result.text_chars:,} chars, "
            f"{result.pages} pages via {result.extraction_method}"
        )
        print(f"    textfile: {result.text_path}")
    else:
        print(f"    text:     FAILED ({result.text_status})")
    if result.error:
        print(f"    error:    {result.error}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--date",
        required=True,
        help="NSE date in DD-MM-YYYY format (both from_date and to_date)",
    )
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("pdfminer").setLevel(logging.WARNING)

    try:
        day = parse_nse_date(args.date)
        settings = Settings.from_env()
        with NSEClient(settings) as client:
            filings = client.get_announcements(args.date, args.date)
            matches = filter_order_filings(filings, settings)
            store = PDFStore(settings)
            results = store.process_many(
                [match.filing for match in matches], client
            )
    except (NSEError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    download_counts = {
        status: sum(result.download_status == status for result in results)
        for status in ("downloaded", "cached", "failed")
    }
    text_results = [result for result in results if result.pdf_path is not None]
    text_counts = {
        status: sum(result.text_status == status for result in text_results)
        for status in ("extracted", "scanned", "failed")
    }
    failed = [result for result in results if result.failed]

    print(f"\nStage 2 verification for {day:%d-%m-%Y}")
    print(
        f"NSE: fetched={len(filings)} order_filtered={len(matches)} "
        f"processed={len(results)}"
    )
    print(
        "PDF: "
        f"downloaded={download_counts['downloaded']} "
        f"cached={download_counts['cached']} "
        f"failed={download_counts['failed']}"
    )
    print(
        "Text: "
        f"extracted={text_counts['extracted']} "
        f"scanned={text_counts['scanned']} "
        f"failed={text_counts['failed']}"
    )
    print(f"Overall: ready={len(results) - len(failed)} failed={len(failed)}")

    print("\nResults:")
    if not results:
        print("  <none>")
    for result in results:
        _print_result(result)

    print(
        "\nSummary: "
        f"order_filtered={len(matches)} "
        f"downloaded={download_counts['downloaded']} "
        f"cached={download_counts['cached']} "
        f"download_failed={download_counts['failed']} "
        f"text_extracted={text_counts['extracted']} "
        f"scanned={text_counts['scanned']} "
        f"text_failed={text_counts['failed']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
