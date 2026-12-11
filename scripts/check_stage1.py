"""Live Stage 1 verification: fetch a day's NSE filings and filter orders."""

from __future__ import annotations

import argparse
import logging
import sys

from filingsiq.config import Settings
from filingsiq.filtering import desc_counts, filter_order_filings
from filingsiq.nse_client import NSEClient, NSEError, parse_nse_date


def _truncate(value: str, length: int) -> str:
    compact = " ".join(value.split())
    return compact if len(compact) <= length else compact[:length].rstrip() + "..."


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

    try:
        day = parse_nse_date(args.date)
        settings = Settings.from_env()
        with NSEClient(settings) as client:
            filings = client.get_announcements(args.date, args.date)
    except (NSEError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"\nNSE announcements for {day:%d-%m-%Y} (Asia/Kolkata)")
    descriptions = desc_counts(filings)
    print(f"Fetched: {len(filings)}")
    print(f"Distinct desc values: {len(descriptions)}")
    print("\nDistinct desc values (count | desc):")
    if not descriptions:
        print("  <none>")
    for desc, count in descriptions:
        print(f"  {count:4d} | {desc}")

    matches = filter_order_filings(filings, settings)
    print(f"\nOrder-related retained: {len(matches)} of {len(filings)}")
    print("\nRetained filings:")
    if not matches:
        print("  <none>")
    for match in matches:
        filing = match.filing
        print(
            f"\n  [{filing.symbol}] {filing.company}\n"
            f"    seq_id: {filing.seq_id}\n"
            f"    filed:  {filing.filed_at.isoformat()}\n"
            f"    desc:   {filing.desc or '<blank>'}\n"
            f"    reason: {'; '.join(match.reasons)}\n"
            f"    text:   {_truncate(filing.attachment_text, 180) or '<blank>'}\n"
            f"    pdf:    {filing.pdf_url or '<missing>'}"
        )

    print(
        "\nSummary: "
        f"fetched={len(filings)} filtered={len(matches)} "
        f"excluded={len(filings) - len(matches)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
