"""Order-related filtering for NSE corporate announcements."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from filingsiq.config import Settings
from filingsiq.nse_client import Announcement


def _normalize(value: str) -> str:
    return " ".join(value.casefold().split())


def _keyword_pattern(keyword: str) -> re.Pattern[str]:
    """Match a keyword as words while allowing simple plural suffixes.

    This keeps short acronyms such as LoA/LoI from matching inside unrelated
    words, while allowing configured stems such as "order" to match "orders".
    """
    normalized = _normalize(keyword)
    return re.compile(
        rf"(?<!\w){re.escape(normalized)}(?:s|es)?(?!\w)",
        re.IGNORECASE,
    )


@dataclass(frozen=True, slots=True)
class OrderMatch:
    """A retained announcement and the rules that retained it."""

    filing: Announcement
    reasons: tuple[str, ...]


_NON_ORDER_DESC_MARKERS: tuple[str, ...] = (
    "orders passed",
    "order passed",
    "action(s) initiated",
    "action(s) taken",
    "litigation",
    "penalty",
    "show cause",
    "sebi",
    "gst",
    "income tax",
    "tax order",
    "regulatory",
    "insolvency",
    "nclt",
    "arbitration",
    "court",
    "credit rating",
)


def is_order_filing(
    filing: Announcement, settings: Settings
) -> tuple[bool, tuple[str, ...]]:
    """Return whether a filing is order-related and the matching reasons."""
    reasons: list[str] = []

    category_lookup = {
        _normalize(category): category
        for category in settings.order_desc_categories
    }
    normalized_desc = _normalize(filing.desc)
    matched_category = category_lookup.get(normalized_desc)
    if matched_category is not None:
        reasons.append(f"category: {matched_category}")

    attachment_text = _normalize(filing.attachment_text)
    if matched_category is None and any(
        marker in normalized_desc for marker in _NON_ORDER_DESC_MARKERS
    ):
        # Regulatory/legal notices often say "order(s) passed" without being
        # commercial orders. Skip keyword routing for those descriptions to
        # avoid spending Gemini quota on obvious false positives.
        return False, tuple(reasons)

    for keyword in settings.order_keywords:
        if not _normalize(keyword):
            continue
        if _keyword_pattern(keyword).search(attachment_text):
            reasons.append(f"keyword: {keyword}")

    return bool(reasons), tuple(reasons)


def filter_order_filings(
    filings: Iterable[Announcement], settings: Settings
) -> list[OrderMatch]:
    """Keep announcements matching a configured category or keyword."""
    matches: list[OrderMatch] = []
    for filing in filings:
        keep, reasons = is_order_filing(filing, settings)
        if keep:
            matches.append(OrderMatch(filing=filing, reasons=reasons))
    return matches


_TAG_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("board_meeting", ("board meeting", "board of directors")),
    ("financial_results", ("financial result", "results", "quarterly")),
    ("dividend", ("dividend", "buyback", "bonus issue", "stock split")),
    ("trading_window", ("trading window", "insider")),
    ("annual_report", ("annual report",)),
    ("investor_meet", ("investor", "analyst", "conference call")),
    ("fund_raise", ("fund raising", "qualified institutional", "qip", "rights issue")),
    ("credit_rating", ("credit rating", "rating action")),
    ("allotment", ("allotment", "esop", "sweat equity")),
    (
        "agm_egm",
        ("annual general meeting", "extraordinary general meeting", "agm", "egm"),
    ),
    (
        "regulatory",
        (
            "penalty",
            "show cause",
            "sebi",
            "income tax",
            "gst",
            "tax order",
            "litigation",
            "orders passed",
            "insolvency",
        ),
    ),
)


def classify_filing(
    filing: Announcement, settings: Settings
) -> tuple[bool, tuple[str, ...]]:
    """Return whether the filing is an order candidate and local topic tags.

    Filtering no longer discards announcements. The order flag is a routing
    hint used to decide which filings receive automatic Gemini extraction.
    """
    is_order, order_reasons = is_order_filing(filing, settings)
    tags: list[str] = []
    if is_order:
        tags.append("order")
    category_text = f"{filing.desc} {filing.attachment_text}".casefold()
    for tag, needles in _TAG_RULES:
        if any(needle in category_text for needle in needles):
            tags.append(tag)
    if not tags:
        tags.append("other")
    for reason in order_reasons:
        if reason.startswith("category:"):
            tags.append("order_category")
        elif reason.startswith("keyword:"):
            tags.append("order_keyword")
    return is_order, tuple(dict.fromkeys(tags))


def desc_counts(filings: Iterable[Announcement]) -> list[tuple[str, int]]:
    """Return distinct announcement descriptions with counts."""
    counts = Counter(filing.desc or "<blank>" for filing in filings)
    return sorted(counts.items(), key=lambda item: (-item[1], item[0].casefold()))
