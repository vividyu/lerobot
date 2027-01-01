"""Fast preview diagnostics with fake adapters, including the isolated worker."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from studio.backend import fast_preview
from studio.backend.camera_health import UsbCounters
from tests.robots.test_nexarm_fast_camera import read, rig, until  # noqa: F401
from tests.robots.test_nexarm_fast_worker import _simulate

pytestmark = pytest.mark.base
SETUP_STAGES = {"enumerate", "open", "negotiate"}


def test_fast_timings_record_only_completed_stages_and_freeze_on_first_frame(rig: SimpleNamespace) -> None:
    async def run() -> None:
        fast = rig.pool.fast
        assert fast.status()["front"]["timings_ms"] == {}
        rig.fault = "blocked"
        reader = fast.subscribe("front", {"front": 1, "wrist": 2}, fast.epoch)
        try:
            await until(rig.blocked.is_set)
            pending = fast.status()["front"]
            assert pending["state"] == "connecting" and pending["seq"] == 0
            assert set(pending["timings_ms"]) == SETUP_STAGES
            assert pending["width"] == pending["height"] == 0 and not fast.profiles
            rig.fault = ""
            rig.resume.set()
            await until(lambda: reader.seq > 0)
            timings = fast.status()["front"]["timings_ms"]
            assert set(timings) == SETUP_STAGES | {"warmup", "total"}
            assert all(type(v) is int and 0 <= v <= timings["total"] for v in timings.values())
            assert set(pending["timings_ms"]) == SETUP_STAGES
            assert fast.profiles == {"front": 0}
            await until(lambda: reader.seq >= 3)
            assert fast.status()["front"]["timings_ms"] == timings
        finally:
            rig.resume.set()
            fast.unsubscribe(reader)
        await until(lambda: not fast.active())
        assert fast.status()["front"]["timings_ms"] == {}
        assert fast.profiles == {"front": 0}

    asyncio.run(run())


def test_isolated_fast_timings_include_failed_negotiation_and_backoff(
    rig: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    children = _simulate(monkeypatch, fast_preview, "reject", tmp_path / "rejected")
    events: list[tuple[str, str]] = []
    rig.pool.counters["front"] = UsbCounters("全局", lambda message, level: events.append((message, level)))

    async def run() -> None:
        source = rig.open("front")
        try:
            await read(source, "front", timeout=10)
            row = rig.pool.fast_status()["front"]
            assert row["requested"] == "640x480@15 MJPG" and row["retries"] == 1
            assert (row["width"], row["height"]) == (320, 240)  # Actual fake frame size.
            timings = row["timings_ms"]
            assert set(timings) == SETUP_STAGES | {"warmup", "total"}
            # The first attempt failed, followed by a 250 ms retry delay.
            setup = sum(timings[stage] for stage in SETUP_STAGES | {"warmup"})
            assert timings["total"] >= setup + 200
            await until(lambda: len(events) >= 4)
            assert [level for _, level in events] == ["warn", "warn", "ok", "info"]
            assert "启动失败" in events[0][0] and "准备重连" in events[1][0] and "画面恢复" in events[2][0]
            assert "请求 640x480@15 MJPG" in events[3][0] and "实际 320×240 MJPG" in events[3][0]
            assert f"{timings['total']} ms" in events[3][0]
        finally:
            await source.aclose()
        await until(lambda: not rig.pool.fast.active())
        assert len(children) == 2 and all(child.poll() is not None for child in children)

    asyncio.run(run())


def test_profile_reset_blocks_late_frames_from_retired_reader(rig: SimpleNamespace) -> None:
    fast = rig.pool.fast
    fast.profiles.update(front=1, wrist=2)
    rig.pool.rebind_preview("front")
    assert fast.profiles == {"front": 1, "wrist": 2}
    rig.fault = "blocked"
    reader = fast.subscribe("front", {"front": 1, "wrist": 2}, fast.epoch)
    try:
        assert rig.blocked.wait(2)
        rig.pool.rebind({"front": 2, "wrist": 1})
        assert not fast.profiles
    finally:
        rig.resume.set()
        fast.unsubscribe(reader)
    reader.thread.join(timeout=2)
    assert not reader.alive() and not reader.seq and not fast.profiles


def test_diagnostics_keep_native_request_distinct_from_missing_fourcc(rig: SimpleNamespace) -> None:
    events: list[str] = []
    rig.pool.counters["wrist"] = UsbCounters("夹爪", lambda message, level: events.append(message))
    rig.pool.fast.video_format = lambda cap: ""

    async def run() -> None:
        source = rig.open("wrist")
        try:
            await read(source, "wrist")
            row = rig.pool.diagnostics(rig.hw)["wrist"]
            assert row["requested"] == "320x240@10 native" and row["driver_fps"] == 10
            assert row["format"] == "" and row["timings_ms"]["total"] >= 0
            assert rig.pool.fast.profiles["wrist"] == 2
            await until(lambda: bool(events))
            assert len(events) == 1 and "驱动未报告格式" in events[0]
        finally:
            await source.aclose()

    asyncio.run(run())
