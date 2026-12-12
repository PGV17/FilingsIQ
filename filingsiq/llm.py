"""The only module that communicates with a model provider.

The public API intentionally consists of two functions so the provider can be
replaced without changing extraction or question-answering code:

    extract_json(text_or_pdf_bytes, schema, instructions) -> dict
    generate_answer(system, user, tools=None) -> str

Gemini free-tier inputs may be used to improve Google products. Only public
filings should be sent through this module.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import threading
import time
from collections import deque
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar

from google import genai
from google.genai import errors, types
from pydantic import BaseModel, ValidationError

from filingsiq.config import Settings

logger = logging.getLogger(__name__)

SchemaT = TypeVar("SchemaT", bound=BaseModel)


class LLMError(RuntimeError):
    """Base class for model-provider failures."""


class LLMDailyQuotaExceeded(LLMError):
    """The free-tier daily request quota appears to be exhausted."""


class LLMResponseError(LLMError):
    """The model returned content that could not be validated."""


class _RateLimiter:
    """Sliding-window limiter for sequential Gemini requests."""

    def __init__(
        self,
        requests_per_minute: int,
        *,
        sleep: Callable[[float], None],
        monotonic: Callable[[], float],
    ) -> None:
        self.requests_per_minute = requests_per_minute
        self._sleep = sleep
        self._monotonic = monotonic
        self._calls: deque[float] = deque()
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            while True:
                now = self._monotonic()
                while self._calls and now - self._calls[0] >= 60.0:
                    self._calls.popleft()
                if len(self._calls) < self.requests_per_minute:
                    self._calls.append(now)
                    return
                wait_seconds = max(0.01, 60.0 - (now - self._calls[0]))
                logger.info(
                    "Gemini rate limit reached; waiting %.1fs", wait_seconds
                )
                self._sleep(wait_seconds)


def _approx_tokens_text(text: str) -> int:
    return max(0, math.ceil(len(text) / 4))


def _approx_input_tokens(value: str | bytes) -> int:
    if isinstance(value, bytes):
        return max(0, math.ceil(len(value) / 4))
    return _approx_tokens_text(value)


def _json_stable(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _is_daily_quota_error(error: errors.APIError) -> bool:
    details = error.details
    text = " ".join(
        [
            str(getattr(error, "status", "") or ""),
            str(getattr(error, "message", "") or ""),
            _json_stable(details),
        ]
    ).casefold()
    return error.code == 429 and any(
        phrase in text
        for phrase in (
            "per day",
            "perday",
            "daily",
            "generatecontentrequestsperday",
            "freetierrequestsperday",
        )
    )


class _GeminiLLM:
    """Gemini implementation behind the two public adapter functions."""

    def __init__(
        self,
        settings: Settings,
        *,
        client: Any | None = None,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self.settings = settings
        self.settings.llm_cache_dir.mkdir(parents=True, exist_ok=True)
        self._sleep = sleep
        self._limiter = _RateLimiter(
            settings.llm_requests_per_minute,
            sleep=sleep,
            monotonic=monotonic,
        )
        if client is None:
            http_options = types.HttpOptions(
                timeout=int(settings.llm_timeout_seconds * 1000),
                retry_options=types.HttpRetryOptions(attempts=1),
            )
            client = genai.Client(
                api_key=settings.require_gemini_api_key(),
                http_options=http_options,
            )
        self._client = client

    def _cache_path(self, cache_key: str) -> Path:
        return self.settings.llm_cache_dir / f"{cache_key}.json"

    def _read_cache(self, cache_key: str) -> Any | None:
        path = self._cache_path(cache_key)
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            return payload.get("response")
        except (OSError, ValueError, AttributeError) as exc:
            logger.warning("Ignoring unreadable LLM cache file %s: %s", path, exc)
            return None

    def _write_cache(self, cache_key: str, model: str, response: Any) -> None:
        path = self._cache_path(cache_key)
        temporary = path.with_suffix(".tmp")
        payload = {
            "cache_version": 1,
            "cache_key": cache_key,
            "model": model,
            "created_at": datetime.now(UTC).isoformat(),
            "response": response,
        }
        try:
            temporary.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            temporary.replace(path)
        except OSError as exc:
            temporary.unlink(missing_ok=True)
            logger.warning("Could not write LLM cache file %s: %s", path, exc)

    @staticmethod
    def _extract_cache_key(
        model: str,
        source: str | bytes,
        schema: type[BaseModel],
        instructions: str,
    ) -> str:
        digest = hashlib.sha256()
        digest.update(b"extract-json-v1\0")
        digest.update(model.encode("utf-8"))
        digest.update(b"\0")
        digest.update(instructions.encode("utf-8"))
        digest.update(b"\0")
        digest.update(_json_stable(schema.model_json_schema()).encode("utf-8"))
        digest.update(b"\0")
        if isinstance(source, bytes):
            digest.update(b"pdf\0")
            digest.update(source)
        else:
            digest.update(b"text\0")
            digest.update(source.encode("utf-8"))
        return digest.hexdigest()

    @staticmethod
    def _answer_cache_key(
        model: str,
        system: str,
        user: str,
        tools: list[dict[str, Any]] | None,
    ) -> str:
        digest = hashlib.sha256()
        digest.update(b"generate-answer-v1\0")
        digest.update(model.encode("utf-8"))
        digest.update(b"\0")
        digest.update(system.encode("utf-8"))
        digest.update(b"\0")
        digest.update(user.encode("utf-8"))
        if tools is not None:
            digest.update(b"\0")
            digest.update(_json_stable(tools).encode("utf-8"))
        return digest.hexdigest()

    @staticmethod
    def _response_text(response: Any) -> str | None:
        try:
            text = response.text
        except Exception:  # pragma: no cover - defensive SDK compatibility
            return None
        return text if isinstance(text, str) else None

    @staticmethod
    def _tool_envelope(response: Any) -> str | None:
        calls = getattr(response, "function_calls", None)
        if not calls:
            return None
        payload = {
            "type": "tool_calls",
            "tool_calls": [
                {
                    "name": call.name,
                    "args": dict(call.args or {}),
                }
                for call in calls
            ],
        }
        return json.dumps(payload, ensure_ascii=False)

    def _log_usage(
        self,
        *,
        operation: str,
        model: str,
        response: Any,
        approximate_input: int,
        cached: bool = False,
    ) -> None:
        usage = getattr(response, "usage_metadata", None) if response else None
        prompt_tokens = getattr(usage, "prompt_token_count", None)
        output_tokens = getattr(usage, "candidates_token_count", None)
        total_tokens = getattr(usage, "total_token_count", None)
        if prompt_tokens is None:
            logger.info(
                "Gemini %s model=%s cached=%s approximate_input_tokens=%d "
                "approximate_output_tokens=%d",
                operation,
                model,
                cached,
                approximate_input,
                _approx_tokens_text(self._response_text(response) or ""),
            )
        else:
            logger.info(
                "Gemini %s model=%s cached=%s prompt_tokens=%s "
                "output_tokens=%s total_tokens=%s",
                operation,
                model,
                cached,
                prompt_tokens,
                output_tokens,
                total_tokens,
            )

    def _generate_with_retries(
        self,
        *,
        model: str,
        contents: Any,
        config: types.GenerateContentConfig,
        operation: str,
        approximate_input_tokens: int,
    ) -> Any:
        for attempt in range(self.settings.llm_max_retries + 1):
            self._limiter.wait()
            try:
                response = self._client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=config,
                )
            except errors.APIError as exc:
                if _is_daily_quota_error(exc):
                    raise LLMDailyQuotaExceeded(
                        "Gemini free-tier daily quota appears to be exhausted. "
                        "Wait for the quota reset, use another enabled model in "
                        ".env, or enable billing. No further requests were sent."
                    ) from exc
                status = getattr(exc, "code", None)
                if status == 429 or (
                    isinstance(status, int) and 500 <= status < 600
                ):
                    if attempt >= self.settings.llm_max_retries:
                        raise LLMError(
                            "Gemini still returned "
                            f"HTTP {status} after {attempt + 1} attempt(s): "
                            f"{getattr(exc, 'message', None) or exc}"
                        ) from exc
                    delay = self.settings.llm_backoff_seconds * (2**attempt)
                    logger.warning(
                        "Gemini returned HTTP %s (%s); retrying in %.1fs",
                        status,
                        getattr(exc, "status", None),
                        delay,
                    )
                    self._sleep(delay)
                    continue
                raise LLMError(
                    "Gemini API error "
                    f"HTTP {status}: {getattr(exc, 'message', None) or exc}"
                ) from exc
            except Exception as exc:
                raise LLMError(f"Gemini request failed: {exc}") from exc

            self._log_usage(
                operation=operation,
                model=model,
                response=response,
                approximate_input=approximate_input_tokens,
            )
            return response

        raise LLMError("Gemini request exhausted retries without a response")

    def extract_json(
        self,
        text_or_pdf_bytes: str | bytes,
        schema: type[SchemaT],
        instructions: str,
    ) -> dict[str, Any]:
        if isinstance(text_or_pdf_bytes, bytes):
            if not text_or_pdf_bytes:
                raise ValueError("PDF bytes must not be empty")
        elif not isinstance(text_or_pdf_bytes, str):
            raise TypeError("input must be text or PDF bytes")
        elif not text_or_pdf_bytes.strip():
            raise ValueError("Input text must not be empty")
        if not instructions.strip():
            raise ValueError("Extraction instructions must not be empty")

        model = self.settings.extraction_model
        cache_key = self._extract_cache_key(
            model, text_or_pdf_bytes, schema, instructions
        )
        cached = self._read_cache(cache_key)
        if cached is not None:
            try:
                validated = schema.model_validate(cached)
                logger.info(
                    "Gemini extract cache hit model=%s cached=True "
                    "approximate_input_tokens=0 path=%s",
                    model,
                    self._cache_path(cache_key),
                )
                return validated.model_dump(mode="json")
            except ValidationError:
                logger.warning(
                    "Cached extraction does not match schema; regenerating"
                )

        if isinstance(text_or_pdf_bytes, bytes):
            document_part = types.Part.from_bytes(
                data=text_or_pdf_bytes, mime_type="application/pdf"
            )
            approximate_input = _approx_input_tokens(text_or_pdf_bytes)
        else:
            document_part = types.Part.from_text(text=text_or_pdf_bytes)
            approximate_input = _approx_input_tokens(text_or_pdf_bytes)

        contents = [
            types.Content(
                role="user",
                parts=[
                    types.Part.from_text(text=instructions),
                    document_part,
                ],
            )
        ]
        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=schema,
            temperature=0.0,
        )

        last_error: Exception | None = None
        for json_attempt in range(2):
            response = self._generate_with_retries(
                model=model,
                contents=contents,
                config=config,
                operation="extract",
                approximate_input_tokens=approximate_input,
            )
            raw_text = self._response_text(response)
            if raw_text is None:
                last_error = LLMResponseError(
                    "Gemini returned no text for the structured extraction"
                )
            else:
                try:
                    parsed = json.loads(raw_text)
                    validated = schema.model_validate(parsed)
                    result = validated.model_dump(mode="json")
                    self._write_cache(cache_key, model, result)
                    return result
                except (json.JSONDecodeError, ValidationError) as exc:
                    last_error = exc
                    logger.warning(
                        "Invalid structured Gemini response "
                        "(attempt %d/2): %s",
                        json_attempt + 1,
                        exc,
                    )
            if json_attempt == 0:
                logger.info("Retrying Gemini structured extraction once")

        snippet = (raw_text or "<no text>")[:500]
        raise LLMResponseError(
            "Gemini returned invalid structured JSON twice. "
            f"Last error: {last_error}. Response excerpt: {snippet!r}"
        )

    def generate_answer(
        self,
        system: str,
        user: str,
        tools: list[dict[str, Any]] | None = None,
    ) -> str:
        if not user.strip():
            raise ValueError("User prompt must not be empty")
        model = self.settings.qa_model
        cache_key = self._answer_cache_key(model, system, user, tools)
        use_cache = not tools
        if use_cache:
            cached = self._read_cache(cache_key)
            if isinstance(cached, str):
                logger.info(
                    "Gemini answer cache hit model=%s cached=True "
                    "approximate_input_tokens=0",
                    model,
                )
                return cached

        config_kwargs: dict[str, Any] = {"temperature": 0.2}
        if system.strip():
            config_kwargs["system_instruction"] = system
        if tools:
            declarations = [
                types.FunctionDeclaration(**declaration)
                for declaration in tools
            ]
            config_kwargs["tools"] = [
                types.Tool(function_declarations=declarations)
            ]
        config = types.GenerateContentConfig(**config_kwargs)
        contents = [
            types.Content(
                role="user",
                parts=[types.Part.from_text(text=user)],
            )
        ]
        approximate_input = _approx_tokens_text(system) + _approx_tokens_text(user)
        response = self._generate_with_retries(
            model=model,
            contents=contents,
            config=config,
            operation="answer",
            approximate_input_tokens=approximate_input,
        )

        envelope = self._tool_envelope(response)
        if envelope is not None:
            return envelope

        text = self._response_text(response)
        if text is None:
            raise LLMResponseError("Gemini returned no answer text")
        if use_cache:
            self._write_cache(cache_key, model, text)
        return text


_default_lock = threading.Lock()
_default_llm: _GeminiLLM | None = None


def _get_default_llm() -> _GeminiLLM:
    global _default_llm
    with _default_lock:
        if _default_llm is None:
            _default_llm = _GeminiLLM(Settings.from_env())
        return _default_llm


def extract_json(
    text_or_pdf_bytes: str | bytes,
    schema: type[SchemaT],
    instructions: str,
) -> dict[str, Any]:
    """Extract a Pydantic-validated JSON object from text or PDF bytes."""
    return _get_default_llm().extract_json(
        text_or_pdf_bytes, schema, instructions
    )


def generate_answer(
    system: str,
    user: str,
    tools: list[dict[str, Any]] | None = None,
) -> str:
    """Generate an answer, or a JSON tool-call envelope when tools are used."""
    return _get_default_llm().generate_answer(system, user, tools)
