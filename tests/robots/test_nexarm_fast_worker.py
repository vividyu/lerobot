"""Exercise real process boundaries with fully simulated DirectShow devices."""

from __future__ import annotations

import asyncio
import subprocess
import sys
import time
from pathlib import Path

import pytest

from studio.backend import fast_preview
from tests.robots.test_nexarm_fast_camera import read, rig, until  # noqa: F401

pytestmark = pytest.mark.base

# No physical device is enumerated or opened, even when running on Windows.
_CHILD = """
import sys, time
from pathlib import Path
import numpy as np
from studio.backend import fast_camera_worker as worker

fault, path = sys.argv[1:]
marker = Path(path)
opened = None
def devices():
    if opened and opened.seq > 0:
        opened.stall("verify")
    return {1: "A", 2: "B"}

worker.video_inputs = devices

class Fake:
    def __init__(self, index, backend):
        global opened
        opened = self
        self.role = index
        self.properties = {}
        self.seq = 0
        self.stall("open")

    def stall(self, stage):
        if self.role == 1 and fault == stage and not marker.exists():
            marker.touch()
            time.sleep(60)

    def isOpened(self):
        return True

    def set(self, key, value):
        self.stall("negotiate")
        if (self.role == 1 and fault == "reject" and key == worker.cv2.CAP_PROP_FRAME_WIDTH
                and value == 320):
            marker.touch()
            raise worker.cv2.error("incompatible format")
        self.properties[key] = value

    def get(self, key):
        return self.properties.get(key, 0)

    def grab(self):
        self.stall("first" if self.seq == 0 else "stream" if self.seq >= 6 else "")
        return True

    def retrieve(self):
        frame = np.full((240, 320, 3), (10,40,200) if self.role == 1 else (200,40,10), np.uint8)
        self.seq += 1
        frame[:50, :50] = self.seq % 256
        return True, frame

    def release(self):
        self.stall("release")

worker.cv2.VideoCapture = Fake
worker.main()
"""


def _simulate(monkeypatch: pytest.MonkeyPatch, preview, fault: str, marker: Path) -> list[subprocess.Popen[bytes]]:
    children: list[subprocess.Popen[bytes]] = []

    def spawn() -> subprocess.Popen[bytes]:
        proc = subprocess.Popen(
            [sys.executable, "-c", _CHILD, fault, str(marker)],
            cwd=Path(__file__).resolve().parents[2],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        children.append(proc)
        return proc

    monkeypatch.setattr(preview, "_native_windows", lambda: True)
    driver = preview.driver
    monkeypatch.setattr(driver, "_spawn", spawn)
    monkeypatch.setattr(driver, "OPEN_TIMEOUT", 2.0)
    monkeypatch.setattr(driver, "FIRST_FRAME_TIMEOUT", 0.9)
    monkeypatch.setattr(driver, "STREAM_TIMEOUT", 0.8)
    return children


@pytest.mark.parametrize(("fault", "reason"), [
    ("open", "打开超时"), ("negotiate", "格式协商超时"),
    ("first", "首帧超时"), ("stream", "读取超时"), ("release", ""),
    ("reject", "驱动错误"), ("verify", "读取超时"),
])
def test_driver_hang_is_contained_per_camera(rig, monkeypatch, tmp_path: Path, fault: str, reason: str):
    marker = tmp_path / "blocked"
    children = _simulate(monkeypatch, fast_preview, fault, marker)
    if fault == "verify":
        # Simulate a duplicate warning after normal startup. Only the worker
        # is allowed to enumerate while checking the suspect source.
        def compare(reader, now, signature):
            rig.pool.fast.duplicate = reader.role == "front" and reader.seq > 4 and not marker.exists()

        monkeypatch.setattr(rig.pool.fast, "compare", compare)
        monkeypatch.setattr(rig.pool.identity, "_enumerate", lambda: pytest.fail("COM in gateway"))

    async def run():
        front, wrist = rig.open("front"), rig.open("wrist")
        front_read = asyncio.create_task(read(front, "front", timeout=10))
        try:
            initial_gen, initial_seq = await read(wrist, "wrist")
            if fault == "release":
                await front_read
                start = time.monotonic()
                await front.aclose()
                await until(lambda: not rig.pool.fast.readers["front"].thread.is_alive(), timeout=2)
                assert time.monotonic() - start < 2
                front = rig.open("front")
                assert (await read(front, "front"))[0] == 2
            else:
                await until(marker.exists)
                await until(lambda: rig.pool.fast_status()["front"]["retries"] == 1, timeout=5)
                assert reason in rig.pool.fast_status()["front"]["last_error"]
                first_gen, _ = await front_read
                if fault in ("stream", "verify"):
                    assert (await read(front, "front"))[0] > first_gen
                if fault == "reject":
                    assert rig.pool.fast_status()["front"]["requested"] == "640x480@15 MJPG"
                assert rig.pool.counters["front"].status()["reconnects"] == 1
            assert marker.exists()
            gen, seq = await read(wrist, "wrist")
            assert gen == initial_gen and seq > initial_seq
            assert rig.pool.counters["wrist"].status()["interruptions"] == 0
            assert len(children) == 3 and sum(c.poll() is None for c in children) == 2
        finally:
            front_read.cancel()
            await asyncio.gather(front_read, return_exceptions=True)
            await front.aclose()
            await wrist.aclose()
        await until(lambda: not rig.pool.fast.active())
        assert all(p.poll() is not None for p in children)

    asyncio.run(run())


@pytest.mark.dataset
def test_stalled_negotiation_recovers_during_simulated_follow(monkeypatch, tmp_path: Path) -> None:
    from tests.robots.test_nexarm_pick_capture import STATUS, paired_studio
    from backend import fast_preview as gateway_preview

    with paired_studio(monkeypatch, tmp_path, fast=True) as p:
        marker = tmp_path / "stalled"
        children = _simulate(monkeypatch, gateway_preview, "negotiate", marker)
        fast = p.api.app.state.color_sort.cameras.fast
        assert p.start().status_code == 200
        p.wait("recording")
        readers = [fast.subscribe(role, {"front": 1, "wrist": 2}, fast.epoch) for role in ("front", "wrist")]
        try:
            during_stall = None
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                p.pulse()
                status = p.api.get(STATUS).json()
                assert status["phase"] == "recording"
                front, wrist = (status["demo_streams"][k] for k in ("front", "wrist"))
                if front["state"] == "live" and front["retries"] == 1:
                    break
                if during_stall is None and marker.exists() and wrist["state"] == "live" and not front["retries"]:
                    during_stall = len(p.cmd97_events)
                time.sleep(0.03)
            else:
                pytest.fail("Blocked camera did not recover")
            assert wrist["generation"] == 1 and wrist["retries"] == 0
            assert during_stall is not None and len(p.cmd97_events) > during_stall + 5
            assert p.stop(False).status_code == 200
            p.wait("discarded")
        finally:
            for reader in readers:
                fast.unsubscribe(reader)
            fast.release()
        assert len(children) == 3 and all(c.poll() is not None for c in children)
