"""Camera outage tests with a virtual clock, images and a private kinematic arm."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
import pytest

from studio.backend import sort_camera
from studio.backend.table_config import fixed_template
from studio.backend.table_sim import TableSimulation

pytestmark = pytest.mark.base


class _Frames:
    def __init__(self) -> None:
        self.stopped = threading.Event()
        self.history: list[tuple[float, np.ndarray]] = []
        self.reopens = 0
        self.timestamp = 98.0

    def add(self, ts: float, frame: np.ndarray) -> None:
        self.timestamp = ts
        self.history.append((ts, frame))

    def snapshot_recent(self) -> tuple[list, bool, str, float]:
        return self.history[-24:], self.stopped.is_set(), "", self.timestamp

    def request_reopen(self) -> bool:
        self.reopens += 1
        self.timestamp = 0.0
        self.history.clear()
        return True


@pytest.mark.parametrize("failed", ["front", "wrist", "both"])
@pytest.mark.parametrize("delay", [0.1, 3.8, 12])
def test_stall_reopens_only_the_missing_stream_and_never_extends_the_deadline(monkeypatch, failed, delay):
    now = [100.0]
    monkeypatch.setattr(sort_camera, "time", SimpleNamespace(perf_counter=lambda: now[0]))
    raw = np.zeros((480, 640, 3), dtype=np.uint8)
    raw[2, 2] = 150
    pair = {"front": _Frames(), "wrist": _Frames()}
    reads = []
    messages = []
    pending = set(pair) if failed == "both" else {failed}
    for name, camera in pair.items():
        if name not in pending:
            camera.add(now[0], raw)
    with pytest.raises(sort_camera.CameraGap):
        sort_camera.check_pair(*pair.values())

    def tick(dt):
        now[0] += dt
        for name, camera in pair.items():
            if name not in pending or now[0] >= 100 + delay:
                camera.add(now[0], raw)

    def wait():
        sort_camera.wait_for_pair(
            *pair.values(), SimpleNamespace(wait=tick), lambda: None,
            lambda: reads.append(now[0]), lambda **kv: messages.append(kv["message"]),
        )

    if delay > 10:
        with pytest.raises(RuntimeError, match="恢复超时"):
            wait()
        assert now[0] == pytest.approx(110.0, abs=0.03)
    else:
        wait()
        assert now[0] >= 100 + delay + 0.049
    assert reads and reads[0] == 100
    for name, camera in pair.items():
        assert camera.reopens == int(name in pending and delay > 1)
    assert len(messages) == sum(camera.reopens for camera in pair.values())


@pytest.mark.parametrize("fault", ["stopped", "cancel", "stale", "flat", "size", "duplicate", "late"])
def test_bad_images_or_cancel_cannot_unlock_a_parked_worker(monkeypatch, fault):
    now = [100.0]
    monkeypatch.setattr(sort_camera, "time", SimpleNamespace(perf_counter=lambda: now[0]))
    front, wrist = _Frames(), _Frames()
    good = np.zeros((480, 640, 3), dtype=np.uint8)
    good[2, 2] = 150
    for ts in (99.95, 99.97, 99.99):
        wrist.add(ts, good)
    black = np.zeros_like(good)

    def check():
        if fault == "cancel" and now[0] > 100.1:
            raise RuntimeError("已取消")

    def tick(dt):
        now[0] += dt
        front.add(now[0], good)
        if fault == "stopped":
            wrist.stopped.set()
        elif fault == "duplicate":
            wrist.add(100.01, good)
        elif fault == "size":
            wrist.add(now[0], good[:240])
        elif fault == "flat":
            wrist.add(now[0], black)
        elif fault == "late":
            wrist.add(now[0] + 20, good)

    with pytest.raises((RuntimeError, ValueError), match="停止|已取消|超时|640"):
        sort_camera.wait_for_pair(front, wrist, SimpleNamespace(wait=tick), check, lambda: [], lambda **_: None)
    if fault in ("cancel", "stopped"):
        assert not wrist.reopens and now[0] < 100.2


@pytest.mark.parametrize(
    ("step", "fault"),
    [
        ("接近玉石", "resume"),
        ("移至预抓高度", "moved"),
        ("搬运至 B 点", "lost"),
        ("合爪", "contact"),
        ("松爪", "release"),
        ("接近玉石", "repeat"),
    ],
)
def test_only_revalidated_phases_can_resume(step, fault):
    arm = TableSimulation(fixed_template("r1"))
    send = arm.sort_segment
    paused_at = []

    def interrupt(frames, guard, feedback):
        if arm.result["step"] != step or (paused_at and fault != "repeat"):
            return send(frames, guard, feedback)
        send(frames[:3], guard, feedback)
        paused_at.append(arm.writes)
        if fault == "moved":
            arm.pick += [15.0, 0.0]
        elif fault == "lost":
            arm.q[5] = arm.cfg["open_tick"]
        raise sort_camera.CameraGap("夹爪摄像头画面已中断")

    arm.sort_segment = interrupt
    result = arm.run()
    assert paused_at, result["message"]
    if fault == "resume":
        assert result["phase"] == "completed", result["message"]
        assert arm.grasp_attempts == arm.release_count == 1
    else:
        assert result["phase"] == "error", result["message"]
        assert arm.writes == paused_at[-1] and not arm.release_count
        assert len(paused_at) == (3 if fault == "repeat" else 1)
        if fault in ("lost", "contact", "release"):
            assert result["possible_load"]
        if fault == "moved":
            assert "玉石" in result["message"]
        elif fault == "lost":
            assert "夹持开度变化" in result["message"]
