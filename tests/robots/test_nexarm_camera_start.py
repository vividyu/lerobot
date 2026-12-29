"""Cold dual-camera startup using synthetic frames and the in-memory OEM follower only."""

import threading
import time
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from lerobot.motors.nexarm.nexarm import CMD_WRITE_POS
from studio.backend import color_sort
from tests.robots.test_nexarm_fixed_joint import fixed, reviewed, rig  # noqa: F401

pytestmark = pytest.mark.base


@pytest.mark.parametrize("case", ["front", "wrist", "cancel", "lost_control", "stopped"])
def test_reviewed_cycle_waits_for_both_readers_before_issuing_motion(rig, reviewed, monkeypatch, case):  # noqa: F811
    scene, plan = reviewed
    acquire = rig.acquire
    waiting, ready, stopped = threading.Event(), threading.Event(), threading.Event()

    opened = []

    @contextmanager
    def cold_reader(index):
        opened.append(index)
        with acquire(index) as stream:
            class Reader:
                @property
                def timestamp(self):
                    if index == (91 if case == "wrist" else 90) and not ready.is_set():
                        waiting.set()
                        return 0.0
                    return stream.timestamp

                def next_frame(self, after):
                    if not ready.is_set():
                        raise RuntimeError("抓放在双摄首帧到达前已开始")
                    return stream.next_frame(after)

            reader = Reader()
            reader.stopped = stopped
            yield reader

    monkeypatch.setattr(rig, "acquire", cold_reader)
    assert rig.post("start", plan_id=plan, confirmed=True).status_code == 200
    assert waiting.wait(1)
    assert CMD_WRITE_POS not in rig.sim.history
    assert opened == ([90, 91] if case == "wrist" else [90])
    if case == "cancel":
        assert rig.post("stop").status_code == 200
    elif case == "lost_control":
        monkeypatch.setattr(rig.mgr, "pick_valid", lambda _: False)
    elif case == "stopped":
        stopped.set()
    else:
        ready.set()
    state = rig.wait()
    if case in ("front", "wrist"):
        assert state["phase"] == "completed", state["message"]
        assert scene.grasp_attempts == scene.release_count == 1
    else:
        assert state["phase"] in ("stopped", "error")
        assert opened == [90]
        assert {"cancel": "停止", "lost_control": "控制已失效", "stopped": "画面已中断"}[case] in state["message"]
        assert CMD_WRITE_POS not in rig.sim.history


def test_staggered_start_shares_budget_and_releases_both_readers(monkeypatch):
    now = [1.0]
    events = []
    readers = [SimpleNamespace(timestamp=0.0, first_frame_timeout=n, stopped=threading.Event()) for n in (10, 8)]

    @contextmanager
    def acquire(index):
        events.append(("open", index, round(now[0], 1)))
        try:
            yield readers[index]
        finally:
            events.append(("release", index, round(now[0], 1)))

    def wait(seconds):
        now[0] += seconds
        if now[0] >= 8.99:
            readers[0].timestamp = now[0]

    monkeypatch.setattr(color_sort, "time", SimpleNamespace(perf_counter=lambda: now[0]))
    task = object.__new__(color_sort.ColorSort)
    task.cameras = SimpleNamespace(acquire=acquire)
    task.cancel = SimpleNamespace(wait=wait)
    task._guard_auto = lambda: None
    with (
        pytest.raises(RuntimeError, match="夹爪摄像头首帧等待超时"),
        task._capture_pair({"front": 0, "wrist": 1}, {"fixed_drop": {"xy": [0, 0]}}),
    ):
        pytest.fail("paired startup returned without a wrist frame")
    assert events == [("open", 0, 1.0), ("open", 1, 9.0), ("release", 1, 11.0), ("release", 0, 11.0)]


def test_first_frame_deadline_does_not_extend_when_one_camera_opens(monkeypatch):
    now = [1.0]
    reader = SimpleNamespace(timestamp=0.0, stopped=threading.Event())
    wrist = SimpleNamespace(timestamp=0.0, stopped=threading.Event())

    def wait(seconds):
        now[0] += seconds
        if now[0] > 4.5:
            wrist.timestamp = now[0]

    task = SimpleNamespace(cancel=SimpleNamespace(wait=wait), _guard_auto=lambda: None)
    monkeypatch.setattr(color_sort, "time", SimpleNamespace(perf_counter=lambda: now[0]))
    with pytest.raises(RuntimeError, match="全局摄像头首帧等待超时"):
        color_sort.ColorSort._wait_for_first_frames(task, reader, wrist)
    assert now[0] == pytest.approx(5.0)


@pytest.mark.parametrize("stall", [True, False])
def test_warm_overhead_cold_wrist_must_keep_delivering_after_pairing(monkeypatch, stall):
    now = [1.0]
    # No device is constructed. Only the clock and the production reader's
    # timestamp interface are needed for this test.
    front, wrist = (object.__new__(color_sort.Capture) for _ in range(2))
    front.timestamp, wrist.timestamp = now[0], 0.0
    front.stopped, wrist.stopped = threading.Event(), threading.Event()
    wrist.first_frame_timeout = 8.0

    def wait(seconds):
        now[0] += seconds
        front.timestamp = now[0]
        if now[0] > 6.0 and (not wrist.timestamp or not stall):
            wrist.timestamp = now[0]

    monkeypatch.setattr(color_sort, "time", SimpleNamespace(perf_counter=lambda: now[0]))
    task = SimpleNamespace(cancel=SimpleNamespace(wait=wait), _guard_auto=lambda: None)
    if stall:
        with pytest.raises(RuntimeError, match="夹爪摄像头画面已中断"):
            color_sort.ColorSort._wait_for_first_frames(task, front, wrist)
    else:
        color_sort.ColorSort._wait_for_first_frames(task, front, wrist)
        assert 6.25 <= now[0] < 7.0


def test_already_started_camera_gets_no_extra_frames_or_stall_grace():
    task = SimpleNamespace(cancel=SimpleNamespace(wait=lambda _: pytest.fail("unexpected wait")), _guard_auto=lambda: None)
    front = SimpleNamespace(timestamp=time.perf_counter(), stopped=threading.Event())
    wrist = SimpleNamespace(timestamp=front.timestamp, stopped=threading.Event())
    color_sort.ColorSort._wait_for_first_frames(task, front, wrist)
    wrist.timestamp -= 1.0
    with pytest.raises(RuntimeError, match="夹爪摄像头画面已中断"):
        color_sort.ColorSort._wait_for_first_frames(task, front, wrist)


@pytest.mark.parametrize("case", ["cold", "stalled", "timeout", "cancel"])
def test_yuy2_cold_start_budget_is_bounded_and_never_extends_running_grace(monkeypatch, case):
    now = [1.0]
    front = SimpleNamespace(timestamp=0.0, first_frame_timeout=10.0, stopped=threading.Event())
    wrist = SimpleNamespace(timestamp=1.0, stopped=threading.Event())

    def wait(seconds):
        now[0] += seconds
        if case != "stalled":
            wrist.timestamp = now[0]
        if case == "cold" and now[0] >= 8.55:
            front.timestamp = now[0]

    def guard():
        if case == "cancel" and now[0] >= 2.0:
            raise RuntimeError("取消")

    monkeypatch.setattr(color_sort, "time", SimpleNamespace(perf_counter=lambda: now[0]))
    task = SimpleNamespace(cancel=SimpleNamespace(wait=wait), _guard_auto=guard)
    if case == "cold":
        color_sort.ColorSort._wait_for_first_frames(task, front, wrist)
        assert 8.55 <= now[0] < 8.61
    else:
        label, elapsed = {"stalled": ("画面已中断", 0.65), "timeout": ("首帧等待超时", 10), "cancel": ("取消", 1)}[case]
        with pytest.raises(RuntimeError, match=label):
            color_sort.ColorSort._wait_for_first_frames(task, front, wrist)
        assert now[0] - 1 == pytest.approx(elapsed, abs=0.051)
