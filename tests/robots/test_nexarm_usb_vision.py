"""Exercise the Studio preview protocol and hot-plug supervision using fake USB only."""

import asyncio
import logging
import time
from typing import Any

import pytest

from tests.robots.test_nexarm_fast_camera import read, rig, until  # noqa: F401
from tests.robots.test_nexarm_studio_backend import OLD_PORTS, camera_settings  # noqa: F401

pytestmark = pytest.mark.base


def test_camera_events_reach_timestamped_studio_and_gateway_logs(
    camera_settings: tuple[Any, ...], caplog: pytest.LogCaptureFixture,
) -> None:
    api, _, _ = camera_settings
    sorting = api.app.state.color_sort
    counters = sorting.cameras.counters["wrist"]
    with caplog.at_level(logging.INFO, logger="nexarm.camera"):
        counters.gap("首次取帧超时", startup=True)
        counters.gap("设备忙")
        for _ in range(2):
            counters.event("准备重连", "warn", key="retry")
        counters.good()
        counters.good()
    entries = [row for row in sorting.logs.recent() if row["message"].startswith("夹爪摄像头 · ")]
    assert [row["level"] for row in entries] == ["warn", "warn", "ok"]
    assert all(row["ts"] for row in entries)
    assert [r.message for r in caplog.records if r.name == "nexarm.camera"] == [row["message"] for row in entries]
    assert counters.status() == {"interruptions": 1, "reconnects": 1, "last_error": "设备忙"}


def test_diagnostics_and_rejected_requests_do_not_open_devices(camera_settings):
    api, paths, _ = camera_settings
    original = [p.read_bytes() for p in paths]
    for _ in range(3):
        report = api.get("/api/usb/diagnostics").json()
        assert set(report["serial"]) == {"leader", "follower"}
        assert all(not row["connected"] for row in report["serial"].values())
        assert all(row["state"] == "idle" and row["reconnects"] == 0 for row in report["cameras"].values())
    for query in ("framed=true", "teach_fast=true"):
        assert api.get("/api/cameras/wrist/stream?gateway_id=expired&" + query).status_code == 410
    res = api.post("/api/config/hardware", json={**OLD_PORTS, "front_cam": "01", "wrist_cam": "1"})
    assert res.status_code == 400 and "不同" in res.text
    assert api.post("/api/usb/rebind").status_code == 200
    assert [p.read_bytes() for p in paths] == original


@pytest.mark.parametrize("fault", ["one-black", "black", "replug"])
def test_standard_preview_recovers_only_missing_hardware_and_never_swaps(rig, fault):
    async def run():
        rig.reject = True  # Fake devices return the VGA profile.
        a, b = [rig.stream(role, framed=True).body_iterator for role in ("front", "wrist")]
        try:
            front, wrist = await asyncio.gather(read(a, "front"), read(b, "wrist"))
            diag = lambda: rig.pool.diagnostics(rig.hw)
            assert diag()["front"]["identity"] != diag()["wrist"]["identity"]
            assert all(row["state"] == "online" and row["format"] == "MJPG" for row in diag().values())
            assert all(row["width"] == 640 for row in diag().values())
            if fault == "replug":
                rig.paths = {1: "laptop", 2: "A"}
                rig.fault = "one-black"
            else:
                rig.fault = fault
            await until(lambda: diag()["wrist"]["interruptions"] >= 1)
            if fault == "replug":
                await asyncio.sleep(0.45)
                assert len(rig.opened) == 2  # The old number now belongs to the working camera.
                rig.paths = {1: "laptop", 2: "A", 4: "B"}
            if fault == "black":
                await until(lambda: diag()["front"]["interruptions"] >= 1)
            rig.fault = ""
            new_front, new_wrist = await asyncio.gather(read(a, "front"), read(b, "wrist"))
            assert new_wrist[0] > wrist[0]
            assert (new_front[0] > front[0]) == (fault == "black")
            assert diag()["wrist"]["reconnects"] == 1
            assert diag()["wrist"]["index"] == (4 if fault == "replug" else 2)
            assert not any(camera.identity == "laptop" for camera in rig.opened)
            assert not rig.conflict
        finally:
            await a.aclose()
            await b.aclose()
        await until(lambda: all(camera.released for camera in rig.opened))

    asyncio.run(run())


def test_both_profiles_share_bindings_across_page_change(rig):
    async def run():
        fast = rig.open("front")
        await read(fast, "front")
        await fast.aclose()
        rig.pool.stop_fast()
        await until(lambda: not rig.pool.fast.active())
        rig.paths = {1: "B", 2: "A"}
        rig.reject = True
        standard = rig.stream("front", framed=True).body_iterator
        await read(standard, "front")
        assert rig.opened[-1].index == 2 and rig.opened[-1].identity == "A"
        await standard.aclose()
        await until(lambda: all(c.released for c in rig.opened))

    asyncio.run(run())


def test_dynamic_duplicate_quarantined_before_classification_and_stale_frames_rejected(rig):
    rig.reject = True
    with rig.pool.acquire(1, preview=True) as a, rig.pool.acquire(2, preview=True) as b:
        a.next_frame(0)
        b.next_frame(0)
        rig.fault = "same"
        end = time.perf_counter() + 3
        while not (a.duplicate and b.duplicate):
            assert time.perf_counter() < end
            time.sleep(0.01)
        after = time.perf_counter()
        time.sleep(0.12)
        assert a.timestamp < after and b.timestamp < after
        rig.fault = ""
        assert a.next_frame(after)[1][120, 120, 2] > 140
        assert b.next_frame(after)[1][120, 120, 0] > 140
        assert not rig.conflict


def test_identical_native_buffer_triggers_recovery(rig):
    rig.reject = True
    with rig.pool.acquire(1, preview=True) as front:
        stamp, _ = front.next_frame(0)
        rig.fault = "still"
        end = time.perf_counter() + 4.5
        while not front.counters.status()["interruptions"]:
            assert time.perf_counter() < end
            time.sleep(0.04)
        assert "重复旧帧" in front.counters.status()["last_error"]
        rig.fault = ""
        assert front.next_frame(stamp)[0] > stamp
        assert front.counters.status()["reconnects"] == 1
