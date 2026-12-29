"""Fast teaching under actual MJPEG load, with in-memory USB, simulated UVC and OEM C++ firmware."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from tests.robots.test_nexarm_pick_capture import (
    STATUS,
    SegmentWriter,
    _patterned_bgr,
    paired_studio,
    v1,
    vision,
)

pytestmark = pytest.mark.dataset
ROLES = ("front", "wrist")


class DualFeed:
    """Faults survive device reopens. Two independent time-varying visual watermarks."""

    def __init__(self) -> None:
        self.fault = ""
        self.blocked = threading.Event()
        self.resume = threading.Event()
        self.frames = {
            role: [cv2.resize(_patterned_bgr(role, k), (320, 240)) for k in range(32)]
            for role in ROLES
        }
        self.received: dict[str, list[tuple[float, str]]] = {role: [] for role in ROLES}
        self.handles: list[Device] = []

    def open(self, index: int, _backend: int) -> Device:
        assert index in (1, 2)
        device = Device(self, ROLES[index - 1])
        self.handles.append(device)
        return device

    async def consume(self, endpoint, role: str) -> None:
        # TestClient.get() buffers an endless multipart response. Consume its iterator instead.
        stream = endpoint(cam_name=role, teach_fast=True).body_iterator
        try:
            async for part in stream:
                header, _, jpeg = part.partition(b"\r\n\r\n")
                assert b"image/jpeg" in header
                frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
                assert frame is not None and frame.shape == (240, 320, 3)
                b, _, r = frame[120, 50]
                source = "front" if r > b else "wrist"
                self.received[role].append((time.perf_counter(), source))
        finally:
            await stream.aclose()

    def valid_after(self, role: str, after: float) -> bool:
        frames = self.received[role]
        return len(frames) >= 2 and all(t > after and origin == role for t, origin in frames[-2:])


class Device:
    def __init__(self, feed: DualFeed, role: str) -> None:
        self.feed, self.role = feed, role
        self.released = False
        self.props: dict[int, float] = {}

    def isOpened(self) -> bool:
        return self.feed.fault != "occupied" and not self.released

    def set(self, key: int, value: float) -> bool:
        self.props[key] = value
        return True

    def get(self, key: int) -> float:
        return self.props.get(key, 0.0)

    def grab(self) -> bool:
        time.sleep(1 / 15)
        return not self.released

    def retrieve(self) -> tuple[bool, np.ndarray | None]:
        fault = self.feed.fault
        if fault == "blocked":
            self.feed.blocked.set()
            self.feed.resume.wait(6.0)
        if fault in ("offline", "occupied") or (fault == "wrist_out" and self.role == "wrist"):
            return False, None
        if fault == "black":
            return True, np.zeros((240, 320, 3), dtype=np.uint8)
        source = "front" if fault == "duplicate" else self.role
        return True, self.feed.frames[source][int(time.perf_counter() * 5) % 32]

    def release(self) -> None:
        self.released = True


@contextmanager
def previews(p: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> Iterator[DualFeed]:
    feed = DualFeed()
    monkeypatch.setattr(vision.cv2, "VideoCapture", feed.open)
    sort = p.api.app.state.color_sort
    router = vision.vision_router(sort.cameras, sort.hardware, sort.bus, sort.logs)
    endpoint = next(route.endpoint for route in router.routes if route.name == "stream")
    tasks = [p.api.portal.start_task_soon(feed.consume, endpoint, role) for role in ROLES]
    try:
        deadline = time.perf_counter() + 5
        while not all(feed.valid_after(role, 0) for role in ROLES):
            for task in tasks:
                if task.done():
                    task.result()
                    pytest.fail("preview stopped before delivery")
            assert time.perf_counter() < deadline, p.api.get(STATUS).json()["demo_streams"]
            p.pulse()
            time.sleep(0.03)
        yield feed
        # Ending the session must close both streams without test-driven cancellation.
        for task in tasks:
            task.result(timeout=2)
        assert all(row["state"] == "idle" for row in sort.cameras.fast_status().values())
    finally:
        feed.fault = ""
        feed.resume.set()
        # Exit both subscriptions even if the test itself failed before pressing Stop.
        sort.cameras.stop_fast()
        for task in tasks:
            task.result(timeout=4)
        deadline = time.perf_counter() + 2
        while not all(handle.released for handle in feed.handles) and time.perf_counter() < deadline:
            time.sleep(0.02)
        assert all(handle.released for handle in feed.handles)


def follow_baseline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> float:
    with monkeypatch.context() as patch, paired_studio(patch, tmp_path) as p:
        assert p.start(follow_only=True).status_code == 200
        p.wait("recording")
        start = time.perf_counter()
        while time.perf_counter() - start < 3:
            p.pulse()
            time.sleep(0.03)
        end = time.perf_counter()
        assert p.stop(False).status_code == 200
        p.wait("discarded")
        return sum(start <= t < end for t, _, _ in p.cmd97_events) / (end - start)


def test_fast_gateway_rejects_stale_pages_without_moving(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    with paired_studio(monkeypatch, tmp_path, fast=True) as p:
        for override in (
            {"confirmed": False},
            {"session": 0},
            {"page_id": "b" * 32},
            {"pulse_token": "expired"},
        ):
            p.pulse()
            assert p.start(**override).status_code == 409
        # A cached recording page must not silently start a no-save demonstration.
        old = {**p.identity(), "confirmed": True, "repo_id": "local/old", "task": "旧示教", "fps": 10}
        response = p.api.post("/api/pick/start", json=old, headers=p.headers())
        assert response.status_code == 409 and "模式已变化" in response.json()["detail"]
        assert p.start(repo_id="local/mixed").status_code == 422
        assert p.api.get(STATUS).json()["phase"] == "idle"
        assert not p.cameras and not p.leader.releases and 97 not in p.sim.history


def test_fast_cancel_between_alignment_write_and_feedback(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A skipped read on an explicit cancel is not a failed serial read."""
    with paired_studio(monkeypatch, tmp_path, fast=True) as p:
        wrote, resume = threading.Event(), threading.Event()
        write = p.mgr._safe_write_positions

        def pause_after_write(*args, **kwargs):
            sent = write(*args, **kwargs)
            if sent and not wrote.is_set():
                wrote.set()
                assert resume.wait(2)
            return sent

        monkeypatch.setattr(p.mgr, "_safe_write_positions", pause_after_write)
        assert p.start().status_code == 200
        try:
            deadline = time.perf_counter() + 3
            while not wrote.wait(0.02):
                assert time.perf_counter() < deadline
                p.pulse()
            assert p.stop(False).status_code == 200
        finally:
            resume.set()
        state = p.wait("discarded", "error")
        assert state["phase"] == "discarded", state["error"]
        assert 0xE1 not in p.sim.history and len(p.cmd97_events) == 1


def test_demo_worker_launch_failure_releases_motion_slot(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    with paired_studio(monkeypatch, tmp_path, fast=True) as p:
        start = threading.Thread.start

        def fail_motion(thread):
            if thread.name == "nexarm-teleop_record":
                raise RuntimeError("模拟线程资源不足")
            return start(thread)

        with monkeypatch.context() as patch:
            patch.setattr(threading.Thread, "start", fail_motion)
            response = p.start()
        assert response.status_code == 409 and "模拟线程资源不足" in response.json()["detail"]
        assert p.mgr._active_cancel_event is None and p.mgr.get_snapshot()["state"] == "IDLE_MONITOR"
        assert not p.leader.releases and 97 not in p.sim.history
        p.pulse()
        assert p.start().status_code == 200
        p.wait("recording")
        assert p.stop(False).status_code == 200
        p.wait("discarded")


def test_fast_joint_two_minutes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Compare real elapsed time against ordinary follow-only, without shortening watchdogs."""
    baseline = follow_baseline(monkeypatch, tmp_path / "baseline")
    assert baseline >= 30
    with paired_studio(monkeypatch, tmp_path / "demo", fast=True) as p, previews(p, monkeypatch) as feed:
        align = Mock(wraps=p.mgr._stream_waypoints)
        monkeypatch.setattr(p.mgr, "_stream_waypoints", align)
        assert p.start().status_code == 200
        start = p.wait("recording")
        assert start["fast_mode"] and start["follow_only"]
        fw_session, gen, cancel = v1.session(p.mgr), p.mgr._motion_gen, p.mgr._active_cancel_event
        torque = p.sim.history.count(98)
        disk = Mock(side_effect=OSError("simulated disk unavailable"))
        monkeypatch.setattr(SegmentWriter, "append_pair", disk)
        windows = [
            ("normal", 15),
            ("wrist_out", 10),
            ("wrist_recovered", 15),
            ("duplicate", 10),
            ("black", 15),
            ("both_recovered", 15),
            ("occupied", 20),
            ("final", 20),
        ]
        began = time.perf_counter()
        report = {}
        for fault, duration in windows:
            since = time.perf_counter()
            feed.fault = fault
            recovery = {}
            states = {role: set() for role in ROLES}
            while time.perf_counter() - since < duration:
                p.pulse()
                status = p.api.get(STATUS).json()
                assert status["follow_state"] == "following" and status["recording_id"] == start["recording_id"]
                assert p.mgr._motion_gen == gen and p.mgr._active_cancel_event is cancel
                assert v1.session(p.mgr) == fw_session
                for role in ROLES:
                    state = status["demo_streams"][role]["state"]
                    states[role].add(state)
                    if state == "live" and feed.valid_after(role, since):
                        recovery.setdefault(role, round(time.perf_counter() - since, 3))
                time.sleep(0.04)

            ended = time.perf_counter()
            stamps, goals = zip(*[(t, g) for t, g, _ in p.cmd97_events if since <= t < ended], strict=True)
            gaps = np.diff([since, *stamps, ended]) * 1000
            rate = len(goals) / (ended - since)
            report[fault] = {
                "cmd97": len(goals), "cmd_hz": round(rate, 2),
                "p95_ms": round(float(np.percentile(gaps, 95)), 2), "max_ms": round(float(max(gaps)), 2),
                "live_s": recovery,
            }
            print(f"{fault} {report[fault]} {states}", flush=True)
            assert rate >= max(30, 0.85 * baseline) and len(set(goals)) >= 3, report
            for axis in (2, 5):
                delta = np.diff([goal[axis] for goal in goals])
                assert delta.min() < 0 < delta.max(), (fault, axis)
            if fault == "wrist_out":
                assert states["front"] == {"live"} and "recovering" in states["wrist"]
                assert sum(h.role == "front" for h in feed.handles) == 1
            elif fault == "duplicate":
                assert all("uncertain" in states[role] for role in ROLES), states
            elif fault in ("black", "occupied"):
                assert all("recovering" in states[role] for role in ROLES), states
            else:
                assert all(recovery.get(role, 999) <= 6 for role in ROLES), report
        assert time.perf_counter() - began >= 120
        assert p.stop(False).status_code == 200
        p.wait("discarded")
        assert p.leader.releases == align.call_count == 1
        assert p.sim.history.count(98) == torque and 0xE1 not in p.sim.history
        disk.assert_not_called()
        assert not any(f.is_file() for f in p.base.rglob("*"))
        print(json.dumps({"follow_only_hz": round(baseline, 2), **report}))


@pytest.mark.parametrize("fault", ["estop", "lease", "leader", "feedback", "stop"])
def test_fast_control_while_video_blocked(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fault: str
) -> None:
    with paired_studio(monkeypatch, tmp_path, fast=True) as p, previews(p, monkeypatch) as feed:
        assert p.start().status_code == 200
        p.wait("recording")
        feed.fault = "blocked"
        assert feed.blocked.wait(1)
        # Keep only the control lease alive while the UVC driver is stuck in retrieve().
        deadline = time.perf_counter() + 3
        while not all(row["state"] == "recovering" for row in p.api.get(STATUS).json()["demo_streams"].values()):
            assert time.perf_counter() < deadline
            p.pulse()
            time.sleep(0.03)
        start = time.perf_counter()
        if fault == "estop":
            assert p.api.post(v1.STOP).status_code == 200
        elif fault == "lease":
            late = p.identity()
            with p.mgr._lock:
                p.mgr._v1.pulse_at -= v1.UI_TIMEOUT + 1
            assert p.api.post(v1.PULSE, json=late).json() == {"ok": False}
            v1.service(p.mgr)
        elif fault == "leader":
            monkeypatch.setattr(p.leader, "read_positions", lambda *_: None)
        elif fault == "feedback":
            monkeypatch.setattr(p.mgr._follower_bus, "read_positions", lambda **_: None)
        else:
            assert p.stop(False).status_code == 200
        # The ordinary wait helper renews the page lease. Do not call it while testing expiry.
        expected = "discarded" if fault == "stop" else "error"
        while p.api.get(STATUS).json()["phase"] != expected:
            assert time.perf_counter() - start < 2
            time.sleep(0.02)
        assert time.perf_counter() - start < 2
        command_count = len(p.cmd97_events)
        feed.fault = ""
        feed.resume.set()
        time.sleep(0.25)
        assert len(p.cmd97_events) == command_count and p.leader.releases == 1
        if fault in ("lease", "estop", "feedback"):
            assert p.mgr.get_snapshot()["estop"] and 0xE1 in p.sim.history
            assert 97 not in p.sim.history[p.sim.history.index(0xE1) + 1 :]


def test_fast_repeated_sessions_release_preview(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Repeated start/stop on one firmware session, including stale UI actions and frame loss."""
    with paired_studio(monkeypatch, tmp_path, fast=True) as p:
        previous = None
        for index in range(10):
            with previews(p, monkeypatch) as feed:
                assert p.start().status_code == 200
                session = p.wait("recording")["recording_id"]
                if previous is not None:
                    assert p.stop(False, rid=previous).status_code == 409
                    assert p.api.get(STATUS).json()["recording_id"] == session != previous
                if index % 2:
                    feed.fault = "offline"
                    deadline = time.perf_counter() + 2
                    while not all(
                        row["state"] == "recovering" for row in p.api.get(STATUS).json()["demo_streams"].values()
                    ):
                        assert time.perf_counter() < deadline
                        p.pulse()
                        time.sleep(0.03)
                assert p.stop(False).status_code == 200
                p.wait("discarded")
                previous = session
            assert not p.api.app.state.color_sort.cameras.fast.active()
            assert p.leader.releases == index + 1 and not p.leader.connected
        assert 0xE1 not in p.sim.history
        assert not any(f.is_file() for f in p.base.rglob("*"))
