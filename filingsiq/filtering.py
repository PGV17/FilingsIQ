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


def is_order_filing(
    filing: Announcement, settings: Settings
) -> tuple[bool, tuple[str, ...]]:
    """Return whether a filing is order-related and the matching reasons."""
    reasons: list[str] = []

    category_lookup = {
        _normalize(category): category
        for category in settings.order_desc_categories
    }
    matched_category = category_lookup.get(_normalize(filing.desc))
    if matched_category is not None:
        reasons.append(f"category: {matched_category}")

    attachment_text = _normalize(filing.attachment_text)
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


def desc_counts(filings: Iterable[Announcement]) -> list[tuple[str, int]]:
    """Return distinct announcement descriptions with counts."""
    counts = Counter(filing.desc or "<blank>" for filing in filings)
    return sorted(counts.items(), key=lambda item: (-item[1], item[0].casefold()))
