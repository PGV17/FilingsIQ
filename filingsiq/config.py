"""Application configuration loaded from environment variables and .env."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from dotenv import load_dotenv

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)

DEFAULT_NSE_USER_AGENT: Final[str] = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)

DEFAULT_ORDER_DESC_CATEGORIES: Final[tuple[str, ...]] = (
    "Award of Order / Receipt of Order",
    "Bagging/Receiving of orders/contracts",
    "Receipt of Order / Letter of Award",
    "Receiving of Order",
    "Award of Order",
)

DEFAULT_ORDER_KEYWORDS: Final[tuple[str, ...]] = (
    "order",
    "contract",
    "letter of award",
    "LoA",
    "LoI",
    "work order",
    "awarded",
    "bagged",
    "bags",
    "secures",
)


def _env_text(name: str, default: str = "") -> str:
    value = os.getenv(name)
    return default if value is None else value.strip()


def _env_int(name: str, default: int, *, minimum: int) -> int:
    raw = _env_text(name)
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value}")
    return value


def _env_float(name: str, default: float, *, minimum: float) -> float:
    raw = _env_text(name)
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value}")
    return value


def _env_bool(name: str, default: bool) -> bool:
    raw = _env_text(name)
    if not raw:
        return default
    normalized = raw.casefold()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be true/false, got {raw!r}")


def _env_path(name: str, default: Path) -> Path:
    raw = _env_text(name)
    path = Path(raw).expanduser() if raw else default
    return path if path.is_absolute() else PROJECT_ROOT / path


def _env_list(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = _env_text(name)
    if not raw:
        return default
    values = tuple(item.strip() for item in raw.split("|") if item.strip())
    if not values:
        raise ValueError(f"{name} must contain at least one non-empty value")
    return tuple(dict.fromkeys(values))


@dataclass(frozen=True, slots=True)
class Settings:
    project_root: Path
    data_dir: Path
    filings_dir: Path
    reports_dir: Path
    llm_cache_dir: Path
    database_path: Path
    chroma_dir: Path

    gemini_api_key: str | None
    extraction_model: str
    qa_model: str
    llm_requests_per_minute: int
    llm_max_tool_iterations: int
    llm_max_retries: int
    llm_backoff_seconds: float
    llm_timeout_seconds: float

    nse_announcements_url: str
    nse_announcements_page_url: str
    nse_user_agent: str
    nse_request_delay_seconds: float
    nse_timeout_seconds: float
    nse_max_retries: int
    nse_backoff_seconds: float
    nse_timezone: str
    max_download_bytes: int
    pdf_min_text_chars: int

    order_desc_categories: tuple[str, ...]
    order_keywords: tuple[str, ...]

    # Event/coordination settings (Kafka + Redis).
    kafka_bootstrap_servers: str | None
    kafka_client_id: str
    kafka_partitions: int
    redis_url: str | None
    redis_key_prefix: str
    watch_interval_seconds: int
    nse_requests_per_minute: int
    extraction_lock_ttl_seconds: int
    retry_max_attempts: int
    retry_base_seconds: float

    embedding_model: str
    retrieval_vector_candidates: int
    retrieval_fts_candidates: int
    retrieval_top_k: int
    rrf_k: int
    cross_encoder_enabled: bool
    cross_encoder_model: str
    report_chunk_size: int
    report_chunk_overlap: int

    @classmethod
    def from_env(cls) -> "Settings":
        data_dir = _env_path("DATA_DIR", Path("data"))
        filing_categories = _env_list(
            "ORDER_DESC_CATEGORIES", DEFAULT_ORDER_DESC_CATEGORIES
        )
        order_keywords = _env_list("ORDER_KEYWORDS", DEFAULT_ORDER_KEYWORDS)
        api_key = _env_text("GEMINI_API_KEY") or None

        return cls(
            project_root=PROJECT_ROOT,
            data_dir=data_dir,
            filings_dir=data_dir / "filings",
            reports_dir=data_dir / "reports",
            llm_cache_dir=data_dir / "llm_cache",
            database_path=data_dir / "filingsiq.sqlite3",
            chroma_dir=data_dir / "chroma",
            gemini_api_key=api_key,
            extraction_model=_env_text(
                "EXTRACTION_MODEL", "gemini-3.5-flash-lite"
            ),
            qa_model=_env_text("QA_MODEL", "gemini-3.5-flash-lite"),
            llm_requests_per_minute=_env_int(
                "LLM_REQUESTS_PER_MINUTE", 8, minimum=1
            ),
            llm_max_tool_iterations=_env_int(
                "LLM_MAX_TOOL_ITERATIONS", 5, minimum=1
            ),
            llm_max_retries=_env_int("LLM_MAX_RETRIES", 4, minimum=0),
            llm_backoff_seconds=_env_float(
                "LLM_BACKOFF_SECONDS", 2.0, minimum=0.1
            ),
            llm_timeout_seconds=_env_float(
                "LLM_TIMEOUT_SECONDS", 120.0, minimum=1.0
            ),
            nse_announcements_url=_env_text(
                "NSE_ANNOUNCEMENTS_URL",
                "https://www.nseindia.com/api/corporate-announcements",
            ),
            nse_announcements_page_url=_env_text(
                "NSE_ANNOUNCEMENTS_PAGE_URL",
                "https://www.nseindia.com/companies-listing/corporate-filings-announcements",
            ),
            nse_user_agent=(
                _env_text("NSE_USER_AGENT") or DEFAULT_NSE_USER_AGENT
            ),
            nse_request_delay_seconds=_env_float(
                "NSE_REQUEST_DELAY_SECONDS", 0.5, minimum=0.0
            ),
            nse_timeout_seconds=_env_float(
                "NSE_TIMEOUT_SECONDS", 30.0, minimum=1.0
            ),
            nse_max_retries=_env_int("NSE_MAX_RETRIES", 4, minimum=0),
            nse_backoff_seconds=_env_float(
                "NSE_BACKOFF_SECONDS", 1.0, minimum=0.1
            ),
            nse_timezone=_env_text("NSE_TIMEZONE", "Asia/Kolkata"),
            max_download_bytes=_env_int(
                "MAX_DOWNLOAD_BYTES", 100 * 1024 * 1024, minimum=1
            ),
            pdf_min_text_chars=_env_int(
                "PDF_MIN_TEXT_CHARS", 200, minimum=1
            ),
            order_desc_categories=filing_categories,
            order_keywords=order_keywords,
            kafka_bootstrap_servers=_env_text("KAFKA_BOOTSTRAP_SERVERS")
            or None,
            kafka_client_id=_env_text("KAFKA_CLIENT_ID", "filingsiq"),
            kafka_partitions=_env_int("KAFKA_PARTITIONS", 6, minimum=1),
            redis_url=_env_text("REDIS_URL") or None,
            redis_key_prefix=_env_text("REDIS_KEY_PREFIX", "filingsiq"),
            watch_interval_seconds=_env_int(
                "WATCH_INTERVAL_SECONDS", 180, minimum=10
            ),
            nse_requests_per_minute=_env_int(
                "NSE_REQUESTS_PER_MINUTE", 120, minimum=1
            ),
            extraction_lock_ttl_seconds=_env_int(
                "EXTRACTION_LOCK_TTL_SECONDS", 900, minimum=30
            ),
            retry_max_attempts=_env_int("RETRY_MAX_ATTEMPTS", 5, minimum=1),
            retry_base_seconds=_env_float(
                "RETRY_BASE_SECONDS", 5.0, minimum=0.1
            ),
            embedding_model=_env_text(
                "EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"
            ),
            retrieval_vector_candidates=_env_int(
                "RETRIEVAL_VECTOR_CANDIDATES", 20, minimum=1
            ),
            retrieval_fts_candidates=_env_int(
                "RETRIEVAL_FTS_CANDIDATES", 20, minimum=1
            ),
            retrieval_top_k=_env_int("RETRIEVAL_TOP_K", 8, minimum=1),
            rrf_k=_env_int("RRF_K", 60, minimum=1),
            cross_encoder_enabled=_env_bool(
                "CROSS_ENCODER_ENABLED", False
            ),
            cross_encoder_model=_env_text(
                "CROSS_ENCODER_MODEL",
                "cross-encoder/ms-marco-MiniLM-L-6-v2",
            ),
            report_chunk_size=_env_int(
                "REPORT_CHUNK_SIZE", 1200, minimum=200
            ),
            report_chunk_overlap=_env_int(
                "REPORT_CHUNK_OVERLAP", 200, minimum=0
            ),
        )

    def require_gemini_api_key(self) -> str:
        """Return the Gemini key or fail with an actionable configuration error."""
        if not self.gemini_api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Copy .env.example to .env and "
                "add a Gemini API key."
            )
        return self.gemini_api_key

    def require_kafka(self) -> str:
        if not self.kafka_bootstrap_servers:
            raise RuntimeError(
                "KAFKA_BOOTSTRAP_SERVERS is not set. Add it to .env "
                "(for example localhost:29092)."
            )
        return self.kafka_bootstrap_servers

    def require_redis(self) -> str:
        if not self.redis_url:
            raise RuntimeError(
                "REDIS_URL is not set. Add it to .env "
                "(for example redis://localhost:6379/0)."
            )
        return self.redis_url
