"""Download, validate, cache, and extract text from NSE filing PDFs."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from filingsiq.config import Settings
from filingsiq.nse_client import Announcement, NSEClient, NSEError

logger = logging.getLogger(__name__)

DownloadStatus = Literal["downloaded", "cached", "failed"]
TextStatus = Literal["extracted", "scanned", "failed"]

_INVALID_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_ALLOWED_PDF_CONTENT_TYPES = {
    "application/pdf",
    "application/x-pdf",
    "application/octet-stream",
    "binary/octet-stream",
    "application/download",
    "application/force-download",
}


class PDFExtractionError(RuntimeError):
    """Both local PDF text extractors failed."""


@dataclass(frozen=True, slots=True)
class FilingDocument:
    """The local result of downloading and reading one filing attachment."""

    filing: Announcement
    download_status: DownloadStatus
    text_status: TextStatus
    pdf_path: Path | None
    text_path: Path | None
    content_type: str | None
    size_bytes: int
    pages: int | None
    text_chars: int
    extraction_method: str | None
    is_scanned: bool
    error: str | None
    terminal: bool = False

    @property
    def failed(self) -> bool:
        return self.download_status == "failed" or self.text_status == "failed"


def _safe_filename_part(value: str) -> str:
    cleaned = _INVALID_FILENAME_CHARS.sub("_", value.strip())
    return cleaned or "unknown"


def _media_type(content_type: str | None) -> str:
    if not content_type:
        return ""
    return content_type.split(";", 1)[0].strip().casefold()


def _check_pdf_file(path: Path) -> str | None:
    """Return a failure reason if a local file is not a non-empty PDF."""
    try:
        size = path.stat().st_size
    except FileNotFoundError:
        return "PDF file does not exist"
    except OSError as exc:
        return f"Could not inspect PDF file: {exc}"
    if size <= 0:
        return "PDF file is empty"
    try:
        with path.open("rb") as handle:
            signature = handle.read(4)
    except OSError as exc:
        return f"Could not read PDF signature: {exc}"
    if signature != b"%PDF":
        return f"File does not start with %PDF (found {signature!r})"
    return None


def _extract_with_pymupdf(path: Path) -> tuple[str, int]:
    import pymupdf

    with pymupdf.open(path) as document:
        pages = document.page_count
        if pages <= 0:
            raise PDFExtractionError("PDF has no pages")
        page_texts = [page.get_text("text") for page in document]
    return "\n\n".join(text.strip("\n") for text in page_texts), pages


def _extract_with_pdfplumber(path: Path) -> tuple[str, int]:
    import pdfplumber

    with pdfplumber.open(str(path)) as document:
        pages = len(document.pages)
        if pages <= 0:
            raise PDFExtractionError("PDF has no pages")
        page_texts = [page.extract_text() or "" for page in document.pages]
    return "\n\n".join(text.strip("\n") for text in page_texts), pages


def extract_pdf_text(path: Path) -> tuple[str, int, str]:
    """Extract text with PyMuPDF, falling back to pdfplumber on failure."""
    try:
        text, pages = _extract_with_pymupdf(path)
        return text, pages, "pymupdf"
    except Exception as pymupdf_error:
        logger.warning(
            "PyMuPDF extraction failed for %s (%s); trying pdfplumber",
            path.name,
            pymupdf_error,
        )

    try:
        text, pages = _extract_with_pdfplumber(path)
        return text, pages, "pdfplumber"
    except Exception as pdfplumber_error:
        raise PDFExtractionError(
            "Both PDF text extractors failed. "
            f"PyMuPDF: {pymupdf_error}; pdfplumber: {pdfplumber_error}"
        ) from pdfplumber_error


class PDFStore:
    """Local cache for filing PDFs and their extracted text."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings.from_env()
        self.settings.filings_dir.mkdir(parents=True, exist_ok=True)

    def pdf_path(self, filing: Announcement) -> Path:
        symbol = _safe_filename_part(filing.symbol)
        seq_id = _safe_filename_part(filing.seq_id)
        return self.settings.filings_dir / f"{symbol}_{seq_id}.pdf"

    def text_path(self, filing: Announcement) -> Path:
        return self.pdf_path(filing).with_suffix(".txt")

    def _failure(
        self,
        filing: Announcement,
        reason: str,
        *,
        download_status: DownloadStatus = "failed",
        pdf_path: Path | None = None,
        content_type: str | None = None,
        size_bytes: int = 0,
        text_status: TextStatus = "failed",
        pages: int | None = None,
        text_chars: int = 0,
        extraction_method: str | None = None,
        terminal: bool = False,
    ) -> FilingDocument:
        logger.warning(
            "Filing %s (%s) failed: %s", filing.seq_id, filing.symbol, reason
        )
        return FilingDocument(
            filing=filing,
            download_status=download_status,
            text_status=text_status,
            pdf_path=pdf_path,
            text_path=None,
            content_type=content_type,
            size_bytes=size_bytes,
            pages=pages,
            text_chars=text_chars,
            extraction_method=extraction_method,
            is_scanned=False,
            error=reason,
            terminal=terminal,
        )

    def process(
        self, filing: Announcement, client: NSEClient
    ) -> FilingDocument:
        """Download (or reuse) a PDF and extract its text."""
        if not filing.pdf_url:
            return self._failure(
                filing,
                "Announcement has no attachment URL",
                terminal=True,
            )

        url_suffix = Path(urlsplit(filing.pdf_url).path).suffix.casefold()
        if url_suffix != ".pdf":
            return self._failure(
                filing,
                "Attachment URL does not have a .pdf extension: "
                f"{filing.pdf_url}",
                terminal=True,
            )

        pdf_path = self.pdf_path(filing)
        text_path = self.text_path(filing)
        text_path.unlink(missing_ok=True)
        content_type: str | None = None
        size_bytes = 0
        download_status: DownloadStatus

        if pdf_path.exists():
            cache_error = _check_pdf_file(pdf_path)
            if cache_error is None:
                download_status = "cached"
                size_bytes = pdf_path.stat().st_size
                logger.info("Using cached PDF %s", pdf_path.name)
            else:
                logger.warning(
                    "Discarding invalid cached PDF %s: %s",
                    pdf_path.name,
                    cache_error,
                )
                pdf_path.unlink(missing_ok=True)
                download_status = "downloaded"
        else:
            download_status = "downloaded"

        if download_status == "downloaded":
            try:
                downloaded = client.download_file(
                    filing.pdf_url,
                    pdf_path,
                    max_bytes=self.settings.max_download_bytes,
                )
            except NSEError as exc:
                return self._failure(filing, f"Download failed: {exc}")
            content_type = downloaded.content_type
            size_bytes = downloaded.size_bytes

            media_type = _media_type(content_type)
            if media_type and media_type not in _ALLOWED_PDF_CONTENT_TYPES:
                pdf_path.unlink(missing_ok=True)
                return self._failure(
                    filing,
                    f"Attachment Content-Type is not PDF: {content_type!r}",
                )

            file_error = _check_pdf_file(pdf_path)
            if file_error is not None:
                pdf_path.unlink(missing_ok=True)
                return self._failure(filing, file_error)

        try:
            text, pages, method = extract_pdf_text(pdf_path)
        except PDFExtractionError as exc:
            text_path.unlink(missing_ok=True)
            return self._failure(
                filing,
                str(exc),
                download_status=download_status,
                pdf_path=pdf_path,
                content_type=content_type,
                size_bytes=size_bytes,
            )

        text_path.parent.mkdir(parents=True, exist_ok=True)
        text_path.write_text(text, encoding="utf-8")
        text_chars = len(text.strip())
        is_scanned = text_chars < self.settings.pdf_min_text_chars
        text_status: TextStatus = "scanned" if is_scanned else "extracted"

        logger.info(
            "Processed %s: %s, %d pages, %d chars, %s",
            pdf_path.name,
            download_status,
            pages,
            text_chars,
            text_status,
        )
        return FilingDocument(
            filing=filing,
            download_status=download_status,
            text_status=text_status,
            pdf_path=pdf_path,
            text_path=text_path,
            content_type=content_type,
            size_bytes=size_bytes,
            pages=pages,
            text_chars=text_chars,
            extraction_method=method,
            is_scanned=is_scanned,
            error=None,
        )

    def process_many(
        self, filings: list[Announcement], client: NSEClient
    ) -> list[FilingDocument]:
        """Process filings sequentially, as required by NSE rate limits."""
        return [self.process(filing, client) for filing in filings]
