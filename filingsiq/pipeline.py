"""Daily NSE filing ingestion, extraction, and SQLite persistence pipeline."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import date
from typing import Callable

from filingsiq.config import Settings
from filingsiq.db import Database
from filingsiq.extractor import ExtractionOutcome, OrderExtractor
from filingsiq.filtering import OrderMatch, filter_order_filings
from filingsiq.llm import LLMDailyQuotaExceeded
from filingsiq.nse_client import NSEClient
from filingsiq.pdf_store import PDFStore

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class PipelineSummary:
    """Counts and results from one daily pipeline run."""

    day: date
    fetched: int
    filtered: int
    selected: int
    skipped_done: int
    skipped_unprocessable: int
    reset: int
    pdf_downloaded: int
    pdf_cached: int
    pdf_failed: int
    scanned: int
    structured: int
    is_order_true: int
    needs_review: int
    duplicates: int
    extraction_failed: int
    not_processed: int
    not_done: int
    quota_exhausted: bool
    dry_run: bool
    elapsed_seconds: float
    outcomes: tuple[ExtractionOutcome, ...]

    @property
    def succeeded(self) -> bool:
        return not self.dry_run and self.not_done == 0 and not self.quota_exhausted

    @property
    def exit_code(self) -> int:
        if self.dry_run:
            return 0
        return 0 if self.succeeded else 2


def _select_matches(
    matches: list[OrderMatch],
    seq_ids: list[str],
    limit: int | None,
) -> list[OrderMatch]:
    if seq_ids:
        wanted = {seq_id.strip() for seq_id in seq_ids if seq_id.strip()}
        selected = [
            match for match in matches if match.filing.seq_id in wanted
        ]
        missing = wanted - {match.filing.seq_id for match in selected}
        if missing:
            raise ValueError(
                "Requested seq_id(s) were not in the order-filtered set: "
                + ", ".join(sorted(missing))
            )
        return selected

    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        return matches[:limit]
    return list(matches)


class DailyPipeline:
    """Run the complete daily filing workflow sequentially."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        database: Database | None = None,
        store: PDFStore | None = None,
        extractor: OrderExtractor | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self.database = database or Database(self.settings)
        self.store = store or PDFStore(self.settings)
        self.extractor = extractor or OrderExtractor(
            self.settings, self.database
        )
        self._clock = clock

    def run(
        self,
        day: date,
        *,
        limit: int | None = None,
        seq_ids: list[str] | None = None,
        reprocess: bool = False,
        dry_run: bool = False,
    ) -> PipelineSummary:
        started_at = self._clock()
        date_text = day.strftime("%d-%m-%Y")

        with NSEClient(self.settings) as client:
            filings = client.get_announcements(date_text, date_text)
            matches = filter_order_filings(filings, self.settings)
            selected = _select_matches(matches, seq_ids or [], limit)

            if dry_run:
                return PipelineSummary(
                    day=day,
                    fetched=len(filings),
                    filtered=len(matches),
                    selected=len(selected),
                    skipped_done=0,
                    skipped_unprocessable=0,
                    reset=0,
                    pdf_downloaded=0,
                    pdf_cached=0,
                    pdf_failed=0,
                    scanned=0,
                    structured=0,
                    is_order_true=0,
                    needs_review=0,
                    duplicates=0,
                    extraction_failed=0,
                    not_processed=len(selected),
                    not_done=len(selected),
                    quota_exhausted=False,
                    dry_run=True,
                    elapsed_seconds=self._clock() - started_at,
                    outcomes=(),
                )

            done_before = [
                match
                for match in selected
                if self.database.is_done(match.filing.seq_id)
            ]
            unprocessable_before = [
                match
                for match in selected
                if self.database.is_skipped(match.filing.seq_id)
            ]
            reset_count = 0
            if reprocess:
                for match in selected:
                    was_done = self.database.is_done(match.filing.seq_id)
                    self.database.reset_for_reprocessing(match.filing.seq_id)
                    reset_count += int(was_done)
                skipped_done = 0
                skipped_unprocessable = 0
                pending = selected
            else:
                skipped_done = len(done_before)
                skipped_unprocessable = len(unprocessable_before)
                pending = [
                    match
                    for match in selected
                    if not self.database.is_terminal(match.filing.seq_id)
                ]

            logger.info(
                "Pipeline selected %d filing(s): %d already done, "
                "%d previously skipped, %d to process",
                len(selected),
                skipped_done,
                skipped_unprocessable,
                len(pending),
            )

            pdf_downloaded = 0
            pdf_cached = 0
            pdf_failed = 0
            scanned = 0
            extraction_failed = 0
            quota_exhausted = False
            outcomes: list[ExtractionOutcome] = []
            attempted = 0

            for index, match in enumerate(pending, start=1):
                filing = match.filing
                logger.info(
                    "Processing %d/%d: [%s] %s (%s)",
                    index,
                    len(pending),
                    filing.symbol,
                    filing.company,
                    filing.seq_id,
                )
                try:
                    document = self.store.process(filing, client)
                except Exception as exc:
                    pdf_failed += 1
                    attempted += 1
                    self.database.upsert_filing(
                        filing,
                        status="failed",
                        error=f"PDF pipeline failure: {exc}",
                    )
                    logger.exception(
                        "Unexpected PDF failure for filing %s", filing.seq_id
                    )
                    continue

                if document.failed:
                    attempted += 1
                    reason = document.error or "PDF processing failed"
                    if document.terminal:
                        skipped_unprocessable += 1
                        self.database.upsert_filing(
                            filing,
                            pdf_path=document.pdf_path,
                            text_path=document.text_path,
                            status="skipped",
                            error=reason,
                        )
                        logger.warning(
                            "Skipping unprocessable filing %s: %s",
                            filing.seq_id,
                            reason,
                        )
                    else:
                        pdf_failed += 1
                        self.database.upsert_filing(
                            filing,
                            pdf_path=document.pdf_path,
                            text_path=document.text_path,
                            status="failed",
                            error=reason,
                        )
                        logger.warning(
                            "PDF failed for filing %s: %s",
                            filing.seq_id,
                            reason,
                        )
                    continue

                if document.download_status == "downloaded":
                    pdf_downloaded += 1
                elif document.download_status == "cached":
                    pdf_cached += 1
                scanned += int(document.is_scanned)

                attempted += 1
                try:
                    outcomes.append(self.extractor.process(document))
                except LLMDailyQuotaExceeded as exc:
                    quota_exhausted = True
                    logger.error("Gemini daily quota reached: %s", exc)
                    break
                except Exception as exc:
                    extraction_failed += 1
                    self.database.mark_failed(filing.seq_id, str(exc))
                    logger.exception(
                        "Extraction failed for filing %s", filing.seq_id
                    )

            not_done = sum(
                not self.database.is_terminal(match.filing.seq_id)
                for match in selected
            )
            summary = PipelineSummary(
                day=day,
                fetched=len(filings),
                filtered=len(matches),
                selected=len(selected),
                skipped_done=skipped_done,
                skipped_unprocessable=skipped_unprocessable,
                reset=reset_count,
                pdf_downloaded=pdf_downloaded,
                pdf_cached=pdf_cached,
                pdf_failed=pdf_failed,
                scanned=scanned,
                structured=len(outcomes),
                is_order_true=sum(
                    outcome.order.is_order for outcome in outcomes
                ),
                needs_review=sum(
                    outcome.needs_review for outcome in outcomes
                ),
                duplicates=sum(
                    outcome.duplicate_of is not None for outcome in outcomes
                ),
                extraction_failed=extraction_failed,
                not_processed=len(pending) - attempted,
                not_done=not_done,
                quota_exhausted=quota_exhausted,
                dry_run=False,
                elapsed_seconds=self._clock() - started_at,
                outcomes=tuple(outcomes),
            )

        logger.info(
            "Pipeline finished: selected=%d structured=%d not_done=%d "
            "elapsed=%.1fs",
            summary.selected,
            summary.structured,
            summary.not_done,
            summary.elapsed_seconds,
        )
        return summary
