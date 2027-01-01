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
        ("垂直撤离", "resume"),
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
        assert result["verification"]["jaw_open"] and not result["possible_load"]
        assert result["verification"]["empty_frames"] == 0 and result["verification"]["tray_frames"] == 2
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


def test_c04_fresh_and_observe_at_rest_classify_recoverable_vs_terminal_errors():
    """Only live 503 stalls become CameraGap; stopped, 409, fatal or cancelled errors never retry."""
    import time
    from fastapi import HTTPException

    from studio.backend import color_task

    good = np.full((480, 640, 3), 120, dtype=np.uint8)
    good[:40, :40] = 200

    # 1) Live 503 -> CameraGap -> observe_at_rest invokes recover and succeeds on retry.
    calls = 0
    recovered = []

    class _LiveStall:
        stopped = threading.Event()
        fatal_error = ""

        def next_frame(self, after: float, *, cancel=None):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise HTTPException(503, "模拟第一帧超时")
            time.sleep(0.002)
            return time.perf_counter(), good

    frame = color_task.observe_at_rest(
        lambda: color_task.fresh(_LiveStall()),
        threading.Event(),
        lambda: None,
        recover=lambda exc: recovered.append(str(exc)),
    )
    assert calls == 2 and len(recovered) == 1 and frame.shape == (480, 640, 3)

    # 2) Explicitly stopped camera with 503 -> terminal RuntimeError (NOT CameraGap), never recovers.
    class _StoppedCam:
        stopped = threading.Event()
        fatal_error = ""

        def next_frame(self, after: float, *, cancel=None):
            self.stopped.set()
            raise HTTPException(503, "相机已停止")

    recovered.clear()
    with pytest.raises(RuntimeError) as stopped_exc:
        color_task.observe_at_rest(
            lambda: color_task.fresh(_StoppedCam()),
            threading.Event(),
            lambda: None,
            recover=lambda exc: recovered.append(str(exc)),
        )
    assert not isinstance(stopped_exc.value, sort_camera.CameraGap) and not recovered

    # 3) HTTP 409 or incompatible format -> terminal RuntimeError (NOT CameraGap), never recovers.
    for status, detail in ((409, "相机正被独占"), (503, "重连后传输格式已改变，请复核相机")):
        class _FatalCam:
            stopped = threading.Event()
            fatal_error = ""

            def next_frame(self, after: float, *, cancel=None):
                raise HTTPException(status, detail)

        recovered.clear()
        with pytest.raises(RuntimeError) as fatal_exc:
            color_task.observe_at_rest(
                lambda: color_task.fresh(_FatalCam()),
                threading.Event(),
                lambda: None,
                recover=lambda exc: recovered.append(str(exc)),
            )
        assert not isinstance(fatal_exc.value, sort_camera.CameraGap) and not recovered


@pytest.mark.parametrize(
    ("stage", "target_step", "cam_name"),
    [
        ("approach_rest", "夹爪视觉纠偏", "wrist"),
        ("hold", "试提核验", "wrist"),
        ("pre_release", "松爪前复核", "wrist"),
        ("post_release_landing", "夹爪复核落点", "wrist"),
    ],
)
def test_c04_first_frame_503_at_rest_recovers_without_replaying_grasp_or_release(
    stage: str, target_step: str, cam_name: str,
):
    """C04: Recoverable first-frame 503 at approach/hold/pre-release/post-release completes with <=1 grasp & release."""
    from fastapi import HTTPException

    arm = TableSimulation(fixed_template("r1"))
    cam = getattr(arm, cam_name)
    orig_next = cam.next_frame
    injected = []

    def flaky_next(after: float, *, cancel=None):
        if arm.result["step"] == target_step and not injected:
            injected.append(arm.writes)
            raise HTTPException(503, f"模拟 {stage} 首帧超时")
        return orig_next(after)

    cam.next_frame = flaky_next
    result = arm.run()
    assert injected, f"did not hit target step {target_step}: {result['message']}"
    assert result["phase"] == "completed", result["message"]
    assert arm.grasp_attempts == 1
    assert arm.release_count == 1
    assert result["possible_load"] is False


@pytest.mark.parametrize("fault", ["camera_stopped", "lease_expired", "estop_cancel", "timeout"])
def test_c04_unrecoverable_fault_at_pre_release_stops_cleanly_and_preserves_load_state(
    fault: str, monkeypatch: pytest.MonkeyPatch,
):
    """C04: Stopped camera, expired lease, cancel/estop or timeout must stop without adding motion or dropping load."""
    from fastapi import HTTPException

    arm = TableSimulation(fixed_template("r1"))
    orig_next = arm.wrist.next_frame
    fault_writes = []
    if fault == "timeout":
        monkeypatch.setattr(sort_camera, "_RECOVERY_S", 0.12)

    def failing_next(after: float, *, cancel=None):
        if arm.result["step"] == "松爪前复核":
            if not fault_writes:
                fault_writes.append(arm.writes)
            if fault == "camera_stopped":
                arm.wrist.stopped.set()
                raise HTTPException(503, "夹爪摄像头已停止")
            if fault == "lease_expired":
                arm.pick_valid = lambda _cancel: False
                raise HTTPException(503, "模拟首帧超时")
            if fault == "estop_cancel":
                arm.cancel.set()
                raise HTTPException(503, "模拟首帧超时")
            if fault == "timeout":
                raise HTTPException(503, "模拟持续断流超时")
        return orig_next(after)

    arm.wrist.next_frame = failing_next
    result = arm.run()
    assert fault_writes, result["message"]
    assert result["phase"] == "error", result["message"]
    assert arm.writes == fault_writes[0], "must not emit any motion writes after unrecoverable fault"
    assert arm.grasp_attempts == 1
    assert arm.release_count == 0
    assert result["possible_load"] is True
    if fault == "estop_cancel":
        assert arm.cancel.is_set()
