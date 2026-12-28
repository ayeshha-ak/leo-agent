"""Stale 'processing' event deliveries are reaped instead of being stuck forever (#487).

A durable delivery is claimed ('processing') before its handler runs and marked
afterwards. If the process dies, the task is cancelled or the status write
fails in between, the row used to stay 'processing' for good: never retried,
never dead-lettered, and pinning its event against retention.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

import pytest

from leo import db, maintenance
from leo import events_outbox as outbox_module
from leo.config import Settings
from leo.events import Event, EventBus
from leo.events_outbox import STALE_CLAIM_SECONDS, EventOutbox


@pytest.fixture
async def bus(tmp_path):
    db.set_db_path(tmp_path / "test.db")
    await db.initialize()
    return EventBus()


async def _delivery(event_id: str) -> dict:
    row = await db.fetchone("SELECT * FROM event_deliveries WHERE event_id=?", (event_id,))
    return dict(row)


async def _age_claim(event_id: str, seconds: float = STALE_CLAIM_SECONDS + 60) -> str:
    """Move the claim time back, as if the claim was made that long ago."""
    old = (datetime.now(UTC) - timedelta(seconds=seconds)).isoformat()
    await db.execute("UPDATE event_deliveries SET updated_at=? WHERE event_id=?", (old, event_id))
    return old


async def _stuck_by_a_failed_status_write(bus: EventBus, monkeypatch, seen: list[str]) -> Event:
    """The handler runs, then writing 'delivered' fails: the row stays 'processing'."""
    await bus.subscribe_durable("jobs", "job.done", lambda event: seen.append(event.id), replay=False)
    original = EventOutbox.mark_delivery

    async def broken(self, *args, **kwargs):
        raise RuntimeError("database is locked")

    monkeypatch.setattr(EventOutbox, "mark_delivery", broken)
    event = await bus.emit("job.done", n=1)
    monkeypatch.setattr(EventOutbox, "mark_delivery", original)
    assert (await _delivery(event.id))["status"] == "processing"
    return event


async def test_failed_status_write_is_recovered_by_the_next_drain(bus, monkeypatch):
    seen: list[str] = []
    event = await _stuck_by_a_failed_status_write(bus, monkeypatch, seen)

    # Before the claim is stale, a drain leaves it alone.
    outcome = await bus.drain_deliveries(subscription="jobs")
    assert (outcome["reaped"], outcome["dead_lettered"]) == (0, 0)
    assert (await _delivery(event.id))["status"] == "processing"

    await _age_claim(event.id)
    outcome = await bus.drain_deliveries(subscription="jobs")
    assert outcome["reaped"] == 1
    assert outcome["delivered"] == 1
    row = await _delivery(event.id)
    assert row["status"] == "delivered"
    assert row["attempts"] == 2                     # the stale claim counted as one
    assert seen == [event.id, event.id]             # at-least-once: the handler may run again
    assert (await bus.durable_subscriptions())[0]["cursor_seq"] is not None


async def test_cancelled_handler_is_recovered(bus):
    calls: list[str] = []

    async def handler(event: Event) -> None:
        calls.append(event.id)
        if len(calls) == 1:
            raise asyncio.CancelledError()

    await bus.subscribe_durable("jobs", "job.done", handler, replay=False)
    with pytest.raises(asyncio.CancelledError):
        await bus.emit("job.done", n=1)
    row = await db.fetchone("SELECT event_id, status FROM event_deliveries")
    assert row["status"] == "processing"

    await _age_claim(row["event_id"])
    outcome = await bus.drain_deliveries(subscription="jobs")
    assert (outcome["reaped"], outcome["delivered"]) == (1, 1)
    assert (await _delivery(row["event_id"]))["status"] == "delivered"


async def test_stale_claim_at_the_cap_is_dead_lettered_and_then_pruned(bus, monkeypatch):
    seen: list[str] = []
    event = await _stuck_by_a_failed_status_write(bus, monkeypatch, seen)
    await db.execute("UPDATE event_deliveries SET attempts=2 WHERE event_id=?", (event.id,))
    await _age_claim(event.id)

    outcome = await bus.drain_deliveries(subscription="jobs", max_attempts=3)
    assert (outcome["reaped"], outcome["dead_lettered"]) == (0, 1)
    row = await _delivery(event.id)
    assert row["status"] == "failed"
    assert row["attempts"] == 3
    assert row["last_error"].startswith("stale claim: still processing since ")
    assert seen == [event.id]                       # not delivered again past the cap

    # Now an ordinary failed delivery: retention prunes it and stops keeping its event.
    old = (datetime.now(UTC) - timedelta(days=200)).isoformat()
    await db.execute("UPDATE event_deliveries SET created_at=? WHERE event_id=?", (old, event.id))
    await db.execute("UPDATE events SET created_at=? WHERE id=?", (old, event.id))
    settings = Settings()
    settings.storage.event_days = 30
    settings.storage.delivery_days = 14
    report = await maintenance.run_retention(settings)
    assert report.counts["deliveries"] == 1
    assert await db.fetchone("SELECT 1 FROM event_deliveries WHERE event_id=?", (event.id,)) is None
    assert await db.fetchone("SELECT 1 FROM events WHERE id=?", (event.id,)) is None


async def test_fresh_claim_is_not_reaped_or_delivered_twice(bus, monkeypatch):
    seen: list[str] = []
    event = await _stuck_by_a_failed_status_write(bus, monkeypatch, seen)
    await _age_claim(event.id, seconds=STALE_CLAIM_SECONDS - 60)

    outcome = await bus.drain_deliveries(subscription="jobs")
    assert (outcome["reaped"], outcome["dead_lettered"], outcome["claimed"]) == (0, 0, 0)
    assert (await _delivery(event.id))["status"] == "processing"
    assert seen == [event.id]


async def test_concurrent_reapers_reap_a_stale_claim_once(bus, monkeypatch):
    seen: list[str] = []
    event = await _stuck_by_a_failed_status_write(bus, monkeypatch, seen)
    await _age_claim(event.id)
    first, second = EventOutbox(), EventOutbox()

    # Both read the stale row before either writes: the compare-and-swap lets one win.
    real_fetchall = outbox_module.db.fetchall
    both_read = asyncio.Event()
    readers = 0

    async def fetchall_then_wait(*args, **kwargs):
        nonlocal readers
        rows = await real_fetchall(*args, **kwargs)
        readers += 1
        if readers == 2:
            both_read.set()
        await asyncio.wait_for(both_read.wait(), 1)
        return rows

    monkeypatch.setattr(outbox_module.db, "fetchall", fetchall_then_wait)
    results = await asyncio.gather(first.reap_stale_deliveries(), second.reap_stale_deliveries())
    monkeypatch.setattr(outbox_module.db, "fetchall", real_fetchall)

    assert sum(r["reaped"] for r in results) == 1
    row = await _delivery(event.id)
    assert (row["status"], row["attempts"]) == ("pending", 1)


async def test_a_reap_error_does_not_stop_the_normal_retry(bus, monkeypatch):
    attempts = 0

    async def flaky(event: Event) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("transient")

    await bus.subscribe_durable("retry", "retry.topic", flaky, replay=False)
    await bus.emit("retry.topic", n=1)

    async def broken(self, **kwargs):
        raise RuntimeError("database is locked")

    monkeypatch.setattr(EventOutbox, "reap_stale_deliveries", broken)
    outcome = await bus.drain_deliveries(subscription="retry")
    assert outcome["errors"] == 1
    assert outcome["delivered"] == 1
