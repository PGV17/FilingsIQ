"""NSE India HTTP access and corporate-announcement parsing.

This is the only module that talks to NSE. Other modules should use the
client rather than creating their own requests sessions.
"""

from __future__ import annotations

import logging
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import requests
from pydantic import BaseModel, ConfigDict, Field

from filingsiq.config import Settings

logger = logging.getLogger(__name__)

_NSE_INPUT_DATE_RE = re.compile(r"^\d{2}-\d{2}-\d{4}$")
_NSE_TIMESTAMP_RE = re.compile(
    r"^(?P<day>\d{1,2})-(?P<month>[A-Za-z]{3})-(?P<year>\d{4}) "
    r"(?P<hour>\d{1,2}):(?P<minute>\d{2}):(?P<second>\d{2})$"
)
_MONTHS = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}
_RETRYABLE_STATUSES = {429, 500, 502, 503, 504}
_AUTH_STATUSES = {401, 403}


class NSEError(RuntimeError):
    """Base class for NSE failures."""


class NSEDateFormatError(NSEError, ValueError):
    """An input date is not in the DD-MM-YYYY format required by NSE."""


class NSEResponseShapeError(NSEError):
    """The undocumented NSE response does not match its expected shape."""


class NSENetworkError(NSEError):
    """NSE could not be reached after retries."""


class NSEHTTPError(NSEError):
    """NSE returned an unusable HTTP status."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class NSEAccessError(NSEHTTPError):
    """NSE rejected the request even after refreshing browser cookies."""


class NSEDownloadError(NSEError):
    """An NSE attachment could not be downloaded safely."""


class Announcement(BaseModel):
    """A parsed NSE corporate announcement."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    seq_id: str
    symbol: str
    company: str
    isin: str | None = None
    desc: str = Field(description="NSE announcement category")
    attachment_text: str = Field(
        default="", description="NSE attchmntText summary"
    )
    pdf_url: str = Field(default="", description="NSE attchmntFile URL")
    filed_at: datetime = Field(description="Timezone-aware announcement time")
    has_xbrl: bool = False


@dataclass(frozen=True, slots=True)
class DownloadedFile:
    """A successfully streamed NSE attachment."""

    path: Path
    content_type: str | None
    size_bytes: int
    final_url: str


def parse_nse_date(value: str | date, field_name: str = "date") -> date:
    """Validate a strict DD-MM-YYYY date without silently accepting variants."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if not isinstance(value, str):
        raise NSEDateFormatError(
            f"{field_name} must be a date or a DD-MM-YYYY string, "
            f"got {type(value).__name__}"
        )
    candidate = value.strip()
    if not _NSE_INPUT_DATE_RE.fullmatch(candidate):
        raise NSEDateFormatError(
            f"{field_name} must use DD-MM-YYYY (for example 09-11-2026), "
            f"got {value!r}"
        )
    try:
        return datetime.strptime(candidate, "%d-%m-%Y").date()
    except ValueError as exc:
        raise NSEDateFormatError(
            f"{field_name} is not a valid calendar date: {value!r}"
        ) from exc


def parse_nse_timestamp(value: Any, timezone_name: str = "Asia/Kolkata") -> datetime:
    """Parse NSE's '09-Nov-2026 23:45:59' timestamp in Asia/Kolkata."""
    if not isinstance(value, str):
        raise NSEResponseShapeError(
            f"an_dt must be a string, got {type(value).__name__}"
        )
    match = _NSE_TIMESTAMP_RE.fullmatch(value.strip())
    if not match:
        raise NSEResponseShapeError(
            "an_dt has an unexpected format; expected "
            f"'09-Nov-2026 23:45:59', got {value!r}"
        )
    month = _MONTHS.get(match.group("month").casefold())
    if month is None:
        raise NSEResponseShapeError(f"an_dt contains an unknown month: {value!r}")
    try:
        parsed = datetime(
            year=int(match.group("year")),
            month=month,
            day=int(match.group("day")),
            hour=int(match.group("hour")),
            minute=int(match.group("minute")),
            second=int(match.group("second")),
            tzinfo=ZoneInfo(timezone_name),
        )
    except (ValueError, ZoneInfoNotFoundError) as exc:
        raise NSEResponseShapeError(
            f"an_dt is not a valid timestamp: {value!r}"
        ) from exc
    return parsed


def _string_field(
    item: dict[str, Any],
    key: str,
    *,
    required: bool = True,
    nullable_as_empty: bool = False,
) -> str:
    if key not in item:
        if required:
            raise NSEResponseShapeError(
                f"NSE announcement is missing required field {key!r}; "
                f"received keys: {sorted(item)}"
            )
        return ""
    value = item[key]
    if value is None:
        if nullable_as_empty:
            return ""
        if required:
            raise NSEResponseShapeError(
                f"NSE announcement field {key!r} is null"
            )
        return ""
    if not isinstance(value, str):
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return str(value)
        raise NSEResponseShapeError(
            f"NSE announcement field {key!r} must be a string, "
            f"got {type(value).__name__}"
        )
    return value.strip()


def _bool_field(item: dict[str, Any], key: str, default: bool = False) -> bool:
    if key not in item or item[key] is None:
        return default
    value = item[key]
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().casefold()
        if normalized in {"1", "true", "yes", "y"}:
            return True
        if normalized in {"0", "false", "no", "n", ""}:
            return False
    if isinstance(value, int) and value in {0, 1}:
        return bool(value)
    raise NSEResponseShapeError(
        f"NSE announcement field {key!r} must be a boolean, got {value!r}"
    )


def _parse_announcement(item: dict[str, Any], timezone_name: str) -> Announcement:
    if not isinstance(item, dict):
        raise NSEResponseShapeError(
            "NSE announcement array contains a non-object item "
            f"of type {type(item).__name__}"
        )
    an_dt = item.get("an_dt")
    return Announcement(
        seq_id=_string_field(item, "seq_id"),
        symbol=_string_field(item, "symbol").upper(),
        company=_string_field(item, "sm_name"),
        isin=_string_field(item, "sm_isin", required=False) or None,
        desc=_string_field(
            item, "desc", required=False, nullable_as_empty=True
        ),
        attachment_text=_string_field(
            item, "attchmntText", required=False, nullable_as_empty=True
        ),
        pdf_url=_string_field(
            item, "attchmntFile", required=False, nullable_as_empty=True
        ),
        filed_at=parse_nse_timestamp(an_dt, timezone_name),
        has_xbrl=_bool_field(item, "hasXbrl"),
    )


class NSEClient:
    """Sequential, cookie-aware NSE HTTP client."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self.session = session or requests.Session()
        self._sleep = sleep
        self._monotonic = monotonic
        self._last_request_at: float | None = None

        self.session.headers.update(
            {
                "User-Agent": self.settings.nse_user_agent,
                "Accept": "application/json, text/plain, */*",
                "Accept-Language": "en-US,en;q=0.9",
                "Referer": self.settings.nse_announcements_page_url,
                "Cache-Control": "no-cache",
                "Pragma": "no-cache",
                "Connection": "keep-alive",
            }
        )

    def __enter__(self) -> "NSEClient":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self.session.close()

    def _pace(self) -> None:
        delay = self.settings.nse_request_delay_seconds
        if self._last_request_at is not None:
            remaining = delay - (self._monotonic() - self._last_request_at)
            if remaining > 0:
                self._sleep(remaining)
        self._last_request_at = self._monotonic()

    def _retry_delay(
        self, attempt: int, response: requests.Response | None
    ) -> float:
        delay = self.settings.nse_backoff_seconds * (2**attempt)
        if response is not None:
            retry_after = response.headers.get("Retry-After", "").strip()
            if retry_after:
                try:
                    delay = max(delay, float(retry_after))
                except ValueError:
                    pass
        return min(delay, 60.0)

    @staticmethod
    def _response_excerpt(response: requests.Response) -> str:
        try:
            body = response.text
        except Exception:  # pragma: no cover - defensive for malformed bodies
            return "<unreadable response body>"
        compact = " ".join(body.split())
        return (compact[:300] + "...") if len(compact) > 300 else compact

    def _request(
        self,
        url: str,
        *,
        params: dict[str, str] | None = None,
        allow_cookie_refresh: bool = True,
        stream: bool = False,
    ) -> requests.Response:
        """Perform a paced GET with backoff and at most one cookie refresh."""
        auth_refreshed = False
        attempt = 0

        while True:
            self._pace()
            try:
                response = self.session.get(
                    url,
                    params=params,
                    timeout=self.settings.nse_timeout_seconds,
                    allow_redirects=True,
                    stream=stream,
                )
            except requests.RequestException as exc:
                if attempt >= self.settings.nse_max_retries:
                    raise NSENetworkError(
                        f"Could not reach NSE after {attempt + 1} attempt(s): {exc}"
                    ) from exc
                delay = self._retry_delay(attempt, None)
                logger.warning(
                    "NSE request failed (%s); retrying in %.1fs", exc, delay
                )
                self._sleep(delay)
                attempt += 1
                continue

            status = response.status_code
            if 200 <= status < 300:
                return response

            if status in _AUTH_STATUSES and allow_cookie_refresh and not auth_refreshed:
                logger.info(
                    "NSE returned HTTP %s; refreshing browser cookies using %s",
                    status,
                    self.settings.nse_announcements_page_url,
                )
                auth_refreshed = True
                try:
                    self._refresh_cookies()
                except NSEError as exc:
                    raise NSEAccessError(
                        "NSE rejected the request and the cookie refresh "
                        f"also failed: {exc}",
                        status_code=status,
                    ) from exc
                continue

            if status in _AUTH_STATUSES:
                raise NSEAccessError(
                    "NSE access denied "
                    f"(HTTP {status}) for {url}. Cookie refresh was attempted "
                    "or unavailable. The endpoint may be blocking this network.",
                    status_code=status,
                )

            if status in _RETRYABLE_STATUSES:
                if attempt >= self.settings.nse_max_retries:
                    raise NSEHTTPError(
                        f"NSE returned HTTP {status} after {attempt + 1} "
                        f"attempt(s) for {url}. Body: "
                        f"{self._response_excerpt(response)}",
                        status_code=status,
                    )
                delay = self._retry_delay(attempt, response)
                logger.warning(
                    "NSE returned HTTP %s; retrying in %.1fs", status, delay
                )
                self._sleep(delay)
                attempt += 1
                continue

            raise NSEHTTPError(
                f"NSE returned HTTP {status} for {url}. Body: "
                f"{self._response_excerpt(response)}",
                status_code=status,
            )

    def _refresh_cookies(self) -> None:
        """Load the filings page once to obtain NSE's browser cookies."""
        self._request(
            self.settings.nse_announcements_page_url,
            allow_cookie_refresh=False,
        )

    def get_announcements(
        self,
        from_date: str | date,
        to_date: str | date,
        symbol: str | None = None,
    ) -> list[Announcement]:
        """Fetch corporate announcements for a date range.

        NSE requires DD-MM-YYYY. A malformed range can produce a JSON object
        containing ``{"data": [], "msg": "no data found"}``; that shape is
        treated as an error rather than as an empty result.
        """
        start = parse_nse_date(from_date, "from_date")
        end = parse_nse_date(to_date, "to_date")
        if start > end:
            raise NSEDateFormatError(
                f"from_date ({start:%d-%m-%Y}) is after to_date "
                f"({end:%d-%m-%Y})"
            )

        params = {
            "index": "equities",
            "from_date": start.strftime("%d-%m-%Y"),
            "to_date": end.strftime("%d-%m-%Y"),
        }
        if symbol is not None:
            normalized_symbol = symbol.strip().upper()
            if not normalized_symbol:
                raise ValueError("symbol must not be blank")
            params["symbol"] = normalized_symbol

        logger.info(
            "Fetching NSE announcements for %s to %s%s",
            params["from_date"],
            params["to_date"],
            f" (symbol={params['symbol']})" if symbol else "",
        )
        response = self._request(
            self.settings.nse_announcements_url, params=params
        )

        try:
            payload = response.json()
        except ValueError as exc:
            raise NSEResponseShapeError(
                "NSE announcements endpoint did not return JSON. "
                f"Content-Type={response.headers.get('Content-Type')!r}; "
                f"body starts with {self._response_excerpt(response)!r}"
            ) from exc

        if isinstance(payload, dict):
            message = payload.get("msg") or payload.get("message")
            raise NSEResponseShapeError(
                "NSE returned a JSON object instead of an announcement array "
                f"(msg={message!r}). Check that dates are DD-MM-YYYY and that "
                "index=equities is present; the undocumented endpoint shape "
                "may also have changed."
            )
        if not isinstance(payload, list):
            raise NSEResponseShapeError(
                "NSE announcements response must be a JSON array, "
                f"got {type(payload).__name__}"
            )

        announcements: list[Announcement] = []
        for index, item in enumerate(payload):
            try:
                announcements.append(
                    _parse_announcement(item, self.settings.nse_timezone)
                )
            except NSEResponseShapeError as exc:
                raise NSEResponseShapeError(
                    f"Could not parse NSE announcement at index {index}: {exc}"
                ) from exc
            except (ValueError, TypeError) as exc:
                raise NSEResponseShapeError(
                    f"Could not parse NSE announcement at index {index}: {exc}"
                ) from exc

        logger.info("NSE returned %d announcement(s)", len(announcements))
        return announcements

    def download_file(
        self,
        url: str,
        destination: Path,
        *,
        max_bytes: int | None = None,
    ) -> DownloadedFile:
        """Stream an NSE attachment to disk using the shared browser session.

        Downloads are written to a temporary sibling and only moved into place
        after a complete transfer. HTTP status retries are handled by
        ``_request``; interrupted streams are retried here.
        """
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise NSEDownloadError(
                f"Attachment URL must be an absolute HTTP(S) URL, got {url!r}"
            )

        limit = max_bytes or self.settings.max_download_bytes
        destination = destination.resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_name(f"{destination.name}.part")
        attempt = 0

        while True:
            response: requests.Response | None = None
            partial.unlink(missing_ok=True)
            try:
                response = self._request(url, stream=True)
                content_type = response.headers.get("Content-Type")
                declared_length = response.headers.get("Content-Length", "")
                if declared_length:
                    try:
                        if int(declared_length) > limit:
                            raise NSEDownloadError(
                                "Attachment declares a size larger than "
                                f"{limit} bytes: {declared_length} bytes"
                            )
                    except ValueError:
                        pass

                total = 0
                with partial.open("wb") as handle:
                    for chunk in response.iter_content(chunk_size=64 * 1024):
                        if not chunk:
                            continue
                        total += len(chunk)
                        if total > limit:
                            raise NSEDownloadError(
                                f"Attachment exceeded the {limit}-byte limit"
                            )
                        handle.write(chunk)

                if total == 0:
                    raise NSEDownloadError("Attachment response was empty")

                os.replace(partial, destination)
                logger.info(
                    "Downloaded NSE attachment %s (%d bytes, %s)",
                    destination.name,
                    total,
                    content_type or "unknown Content-Type",
                )
                return DownloadedFile(
                    path=destination,
                    content_type=content_type,
                    size_bytes=total,
                    final_url=response.url,
                )
            except NSEDownloadError:
                partial.unlink(missing_ok=True)
                raise
            except (requests.RequestException, OSError) as exc:
                partial.unlink(missing_ok=True)
                if attempt >= self.settings.nse_max_retries:
                    raise NSEDownloadError(
                        "Attachment download failed after "
                        f"{attempt + 1} attempt(s): {exc}"
                    ) from exc
                delay = self._retry_delay(attempt, None)
                logger.warning(
                    "NSE attachment stream failed (%s); retrying in %.1fs",
                    exc,
                    delay,
                )
                self._sleep(delay)
                attempt += 1
            finally:
                if response is not None:
                    response.close()
