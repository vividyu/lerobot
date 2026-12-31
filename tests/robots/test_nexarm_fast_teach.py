"""The competition switch changes recording only, never the motion authority."""

from __future__ import annotations

import sys
import threading
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "studio")]

from backend import pick_capture as pick, server  # noqa: E402

pytestmark = pytest.mark.base
KEY = "NEXARM_TEACH_FAST_MODE"
AUTH = dict(confirmed=True, session=42, page_id="a" * 32, pulse_token="test-pulse")


@pytest.mark.parametrize(
    "file_value,override,enabled,warn",
    [
        (None, None, False, False),
        ("true", None, True, False),
        ("false", " TRUE ", True, False),
        ("true", "false", False, False),
        ("tru", None, False, True),
        ("true", "1", False, True),
    ],
)
def test_switch(tmp_path, monkeypatch, file_value, override, enabled, warn):
    env = tmp_path / ".env"
    monkeypatch.setattr(server, "PROJECT_ENV", env)
    monkeypatch.delenv(KEY, raising=False)
    if file_value is not None:
        env.write_text(f"\ufeff{KEY} = {file_value}  # 比赛演示\n", encoding="utf-8")
    if override is not None:
        monkeypatch.setenv(KEY, override)
    logs = server.LogHub()
    assert server.read_teach_fast_mode(logs) is enabled
    assert len(logs.recent()) == int(warn)


class DemoBus:
    def __init__(self) -> None:
        self.calls = 0
        self.running = threading.Event()
        self.valid = True
        self.worker: Callable[[], None] | None = None

    def launch_pick(self, session, page, token, cancel, worker) -> None:
        assert (session, page, token) == (AUTH["session"], AUTH["page_id"], AUTH["pulse_token"])
        self.worker = worker

    def follow_pick(self, cancel, ready, sample) -> None:
        self.calls += 1
        assert sample is None
        ready()
        self.running.set()
        assert cancel.wait(3)

    def pick_valid(self, cancel) -> bool:
        return self.valid

    def _emit_log(self, *_args) -> None:
        pass


@pytest.fixture
def demo(tmp_path, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Fast mode may not use recording, storage or camera acquisition on the control path")

    for name in (
        "CausalSampler", "ControlRecord", "SegmentWriter", "ExportQueue", "ThreadPoolExecutor",
        "recover_recordings", "inspect_dataset", "dataset_shape",
    ):
        monkeypatch.setattr(pick, name, unexpected)
    stopped = []
    bus = DemoBus()
    pool = SimpleNamespace(stop_fast=lambda: stopped.append(True), acquire=unexpected)
    recorder = pick.PickRecorder(bus, pool, unexpected, tmp_path / "data", fast_mode=True)
    try:
        yield recorder, bus, stopped
    finally:
        recorder.shutdown()
        assert not (tmp_path / "data").exists()


def fast_request() -> pick.FastPickStart:
    return pick.FastPickStart(**AUTH, fast_mode=True)


def test_requests_cannot_silently_switch_modes(demo):
    recorder, bus, _ = demo
    normal = pick.PickStart(**AUTH, task="抓取", fps=10, repo_id="local/test")
    with pytest.raises(RuntimeError, match="模式已变化"):
        recorder.start(normal)
    with pytest.raises(ValueError, match="确认"):
        recorder.start(fast_request().model_copy(update={"confirmed": False}))
    with pytest.raises(ValidationError):
        pick.FastPickStart(**AUTH, fast_mode=True, repo_id="local/mixed")
    with pytest.raises(ValidationError):
        pick.PickStart(**AUTH)
    assert bus.worker is None
    assert recorder.snapshot()["fast_mode"]
    assert recorder.list_recordings() == []
    with pytest.raises(RuntimeError, match="待导出"):
        recorder.export_segments()


def test_normal_mode_rejects_an_old_fast_page(tmp_path):
    bus = DemoBus()
    recorder = pick.PickRecorder(bus, SimpleNamespace(), lambda: None, tmp_path)
    try:
        assert not recorder.snapshot()["fast_mode"]
        with pytest.raises(RuntimeError, match="模式已变化"):
            recorder.start(fast_request())
        assert bus.worker is None
    finally:
        recorder.shutdown()


def test_repeat_demo_without_recorder_threads_or_stale_stops(demo, monkeypatch):
    recorder, bus, stopped = demo
    clock = [100.0]
    monkeypatch.setattr(pick, "time", SimpleNamespace(perf_counter=lambda: clock[0], monotonic=pick.time.monotonic))
    previous = None
    for n in range(10):
        bus.running.clear()
        status = recorder.start(fast_request())
        assert status["fast_mode"] and status["follow_only"] and not status["segment_id"]
        current = status["recording_id"]
        assert current and current != previous
        worker = threading.Thread(target=bus.worker)
        worker.start()
        try:
            assert bus.running.wait(1)
            if previous:
                with pytest.raises(RuntimeError, match="其他回合"):
                    recorder.stop(pick.PickStop(recording_id=previous, save=False))
            with pytest.raises(RuntimeError, match="正在运行"):
                recorder.start(fast_request())
            with pytest.raises(RuntimeError, match="结束跟随"):
                recorder.stop(pick.PickStop(recording_id=current, save=True))
            with pytest.raises(RuntimeError, match="分段"):
                recorder.segment(pick.PickSegment(
                    recording_id=current, segment_id="c" * 32, request_id="d" * 32,
                    page_id=AUTH["page_id"], session=AUTH["session"],
                ))
            clock[0] += 90.0
            state = recorder.snapshot()
            assert state["follow_state"] == "following" and state["elapsed_s"] == 90.0
            assert state["queue_capacity"] == state["frames"] == 0
            assert recorder._sample_queue is recorder._cmd_queue is recorder._capture_thread is None
        finally:
            recorder.stop(pick.PickStop(recording_id=current, save=False))
            worker.join(1)
        assert not worker.is_alive()
        clock[0] += 12.0
        state = recorder.snapshot()
        assert state["phase"] == "discarded" and state["elapsed_s"] == 90.0
        assert len(stopped) == bus.calls == n + 1
        previous = current


def test_stop_while_queued_never_starts_alignment(demo):
    recorder, bus, stopped = demo
    status = recorder.start(fast_request())
    recorder.stop(pick.PickStop(recording_id=status["recording_id"], save=False))
    bus.worker()
    assert recorder.snapshot()["phase"] == "discarded"
    assert bus.calls == 0 and len(stopped) == 1


def test_control_fault_wins_race_with_stop(demo):
    recorder, bus, stopped = demo
    status = recorder.start(fast_request())
    bus.valid = False
    recorder.stop(pick.PickStop(recording_id=status["recording_id"], save=False))
    bus.worker()
    assert recorder.snapshot()["phase"] == "error"
    assert len(stopped) == 1


def test_stop_during_preview_teardown_cannot_mask_leader_loss(demo, monkeypatch):
    recorder, bus, _ = demo
    status = recorder.start(fast_request())

    def lose_leader(cancel, ready, sample):
        ready()
        raise RuntimeError("主臂通信中断")

    def concurrent_stop():
        recorder.stop(pick.PickStop(recording_id=status["recording_id"], save=False))

    monkeypatch.setattr(bus, "follow_pick", lose_leader)
    monkeypatch.setattr(recorder.pool, "stop_fast", concurrent_stop)
    bus.worker()
    final = recorder.snapshot()
    assert final["phase"] == "error" and final["error"] == "主臂通信中断"
