"""Redis-backed shared rate limits, locks, retries, and live status."""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from typing import Any, Protocol

from redis import Redis
from redis.exceptions import RedisError

from filingsiq.config import Settings


class RateLimiter(Protocol):
    def wait(self) -> None: ...


class InMemoryRateLimiter:
    """Single-process sliding-window limiter used only for local debugging/tests."""

    def __init__(
        self,
        requests_per_minute: int,
        *,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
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
                self._sleep(wait_seconds)


_SLIDING_WINDOW_LUA = """
local key = KEYS[1]
local limit = tonumber(ARGV[1])
local now = tonumber(ARGV[2])
local window = tonumber(ARGV[3])
local member = ARGV[4]
redis.call('ZREMRANGEBYSCORE', key, 0, now - window)
local count = redis.call('ZCARD', key)
if count < limit then
    redis.call('ZADD', key, now, member)
    redis.call('PEXPIRE', key, window + 15000)
    return 0
end
local oldest = redis.call('ZRANGE', key, 0, 0, 'WITHSCORES')
if #oldest == 0 then
    return 1
end
local wait = tonumber(oldest[2]) + window - now
if wait < 1 then wait = 1 end
return wait
"""

_RELEASE_LOCK_LUA = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
    return redis.call('DEL', KEYS[1])
end
return 0
"""


class RedisRateLimiter:
    """Global sliding-window limiter shared by all worker processes."""

    def __init__(
        self,
        client: Redis,
        *,
        key: str,
        requests_per_minute: int,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
        logger: Any | None = None,
    ) -> None:
        self.client = client
        self.key = key
        self.requests_per_minute = requests_per_minute
        self._sleep = sleep
        self._monotonic = monotonic
        self._logger = logger
        self._script = client.register_script(_SLIDING_WINDOW_LUA)

    def wait(self) -> None:
        instance = uuid.uuid4().hex[:8]
        while True:
            now_ms = int(self._monotonic() * 1000)
            member = f"{now_ms}:{instance}:{uuid.uuid4().hex[:6]}"
            wait_ms = int(
                self._script(
                    keys=[self.key],
                    args=[
                        self.requests_per_minute,
                        now_ms,
                        60_000,
                        member,
                    ],
                )
            )
            if wait_ms <= 0:
                return
            if self._logger:
                self._logger.info(
                    "Shared rate limit reached for %s; waiting %.2fs",
                    self.key,
                    wait_ms / 1000,
                )
            self._sleep(wait_ms / 1000)


class RetryScheduler:
    """Redis sorted-set based delayed retry bus for Kafka events."""

    def __init__(self, client: Redis, *, key: str) -> None:
        self.client = client
        self.key = key

    def schedule(self, topic: str, event: dict[str, Any], delay_seconds: float) -> None:
        due = time.time() + max(0.0, delay_seconds)
        member = json.dumps(
            {"topic": topic, "event": event},
            ensure_ascii=False,
            separators=(",", ":"),
            default=str,
        )
        self.client.zadd(self.key, {member: due})

    def due(self, *, limit: int = 20) -> list[tuple[str, dict[str, Any]]]:
        raw = self.client.zrangebyscore(
            self.key, "-inf", time.time(), start=0, num=limit
        )
        result: list[tuple[str, dict[str, Any]]] = []
        for item in raw:
            text = item.decode("utf-8") if isinstance(item, bytes) else str(item)
            try:
                parsed = json.loads(text)
            except ValueError:
                self.client.zrem(self.key, item)
                continue
            result.append((text, parsed))
        return result

    def remove(self, member: str) -> None:
        self.client.zrem(self.key, member)

    def pending(self) -> int:
        return int(self.client.zcard(self.key))


class RedisCoordinator:
    """Facade around all Redis-backed shared coordination primitives."""

    def __init__(
        self,
        settings: Settings,
        client: Redis | None = None,
    ) -> None:
        self.settings = settings
        prefix = settings.redis_key_prefix
        self.prefix = prefix
        self.client = client or Redis.from_url(
            settings.require_redis(),
            decode_responses=True,
            socket_connect_timeout=5,
            socket_timeout=10,
        )
        self.retries = RetryScheduler(client=self.client, key=f"{prefix}:retry:schedule")
        self._release_script = self.client.register_script(_RELEASE_LOCK_LUA)

    def limiter(self, name: str, requests_per_minute: int) -> RedisRateLimiter:
        return RedisRateLimiter(
            self.client,
            key=f"{self.prefix}:ratelimit:{name}",
            requests_per_minute=requests_per_minute,
        )

    def acquire_lock(self, name: str, *, ttl_seconds: int) -> str | None:
        token = uuid.uuid4().hex
        acquired = self.client.set(
            f"{self.prefix}:lock:{name}",
            token,
            nx=True,
            ex=max(1, ttl_seconds),
        )
        return token if acquired else None

    def release_lock(self, name: str, token: str) -> bool:
        removed = int(
            self._release_script(
                keys=[f"{self.prefix}:lock:{name}"], args=[token]
            )
        )
        return removed == 1

    def increment(self, field: str, amount: int = 1) -> int:
        return int(self.client.hincrby(f"{self.prefix}:status", field, amount))

    def set_status(self, field: str, value: str) -> None:
        self.client.hset(f"{self.prefix}:status", field, value)

    def read_status(self) -> dict[str, str]:
        data = self.client.hgetall(f"{self.prefix}:status")
        return {str(k): str(v) for k, v in data.items()}

    def record_alert(self, payload: dict[str, Any]) -> None:
        self.client.lpush(
            f"{self.prefix}:alerts:recent",
            json.dumps(payload, ensure_ascii=False, default=str),
        )
        self.client.ltrim(f"{self.prefix}:alerts:recent", 0, 99)

    def recent_alerts(self, limit: int = 20) -> list[dict[str, Any]]:
        raw = self.client.lrange(f"{self.prefix}:alerts:recent", 0, max(0, limit - 1))
        results: list[dict[str, Any]] = []
        for item in raw:
            try:
                results.append(json.loads(item))
            except ValueError:
                continue
        return results

    def ping(self) -> bool:
        try:
            return bool(self.client.ping())
        except RedisError:
            return False


def llm_rate_limiter(settings: Settings) -> RateLimiter:
    """Use shared Redis limiting when configured, otherwise single-process."""
    if settings.redis_url:
        try:
            client = Redis.from_url(
                settings.redis_url,
                decode_responses=True,
                socket_connect_timeout=5,
                socket_timeout=10,
            )
            client.ping()
            return RedisRateLimiter(
                client,
                key=f"{settings.redis_key_prefix}:ratelimit:llm",
                requests_per_minute=settings.llm_requests_per_minute,
            )
        except RedisError:
            raise RuntimeError(
                "REDIS_URL is configured but Redis is unreachable. Start Redis "
                "before running LLM work, or unset REDIS_URL for local-only mode."
            )
    return InMemoryRateLimiter(settings.llm_requests_per_minute)
