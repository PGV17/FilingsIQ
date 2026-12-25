from __future__ import annotations

from dataclasses import replace

import fakeredis

from filingsiq.config import Settings
from filingsiq.coordination import (
    InMemoryRateLimiter,
    RedisCoordinator,
    RedisRateLimiter,
    RetryScheduler,
)


def test_in_memory_rate_limiter_waits_for_window() -> None:
    clock = {"now": 0.0}
    sleeps: list[float] = []

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock["now"] += seconds

    limiter = InMemoryRateLimiter(
        2,
        sleep=sleep,
        monotonic=lambda: clock["now"],
    )
    limiter.wait()
    clock["now"] = 1.0
    limiter.wait()
    clock["now"] = 2.0
    limiter.wait()
    assert sleeps == [58.0]


def test_redis_rate_limiter_is_shared_and_atomic() -> None:
    client = fakeredis.FakeRedis(decode_responses=True)
    clock = {"now": 100.0}
    sleeps: list[float] = []

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock["now"] += seconds

    limiter = RedisRateLimiter(
        client,
        key="test:ratelimit",
        requests_per_minute=2,
        sleep=sleep,
        monotonic=lambda: clock["now"],
    )
    limiter.wait()
    limiter.wait()
    limiter.wait()
    assert len(sleeps) == 1
    assert 59.0 <= sleeps[0] <= 60.0


def test_redis_coordinator_locks_retries_counters_and_alerts(
    settings: Settings,
) -> None:
    client = fakeredis.FakeRedis(decode_responses=True)
    coordinator = RedisCoordinator(settings, client=client)
    token = coordinator.acquire_lock("job-1", ttl_seconds=30)
    assert token is not None
    assert coordinator.acquire_lock("job-1", ttl_seconds=30) is None
    assert coordinator.release_lock("job-1", "wrong-token") is False
    assert coordinator.release_lock("job-1", token) is True
    assert coordinator.acquire_lock("job-1", ttl_seconds=30) is not None

    coordinator.retries.schedule("filings.discovered", {"key": "A"}, 0.0)
    due = coordinator.retries.due()
    assert len(due) == 1
    member, parsed = due[0]
    assert parsed["topic"] == "filings.discovered"
    assert coordinator.retries.pending() == 1
    coordinator.retries.remove(member)
    assert coordinator.retries.pending() == 0

    assert coordinator.increment("published") == 1
    assert coordinator.increment("published", 2) == 3
    coordinator.set_status("last", "ok")
    assert coordinator.read_status() == {"published": "3", "last": "ok"}

    coordinator.record_alert({"id": 1, "message": "hello"})
    assert coordinator.recent_alerts() == [{"id": 1, "message": "hello"}]
    assert coordinator.ping() is True


def test_retry_scheduler_uses_due_score() -> None:
    client = fakeredis.FakeRedis(decode_responses=True)
    scheduler = RetryScheduler(client, key="retries")
    scheduler.schedule("t1", {"a": 1}, 0.0)
    scheduler.schedule("t2", {"b": 2}, 3600.0)
    assert scheduler.pending() == 2
    due = scheduler.due()
    assert len(due) == 1
    assert due[0][1]["topic"] == "t1"
