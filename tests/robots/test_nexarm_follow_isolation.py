"""Exercise fast teaching against the OEM simulator under diagnostic and lock faults."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from tests.robots.test_nexarm_pick_capture import STATUS, paired_studio

pytestmark = pytest.mark.dataset


def _fail_read_while_status_locked(
    p: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, *, first_alignment_read: bool = False
) -> None:
    """Block the first invalid reply until the test thread owns the manager's state lock."""
    reply_ready, deliver = threading.Event(), threading.Event()
    failed_reads: list[int] = []
    write = p.sim.write

    def intercept(data: bytes) -> int:
        # Skip initial position checks. Generate a real firmware Invalid reply after a CMD 97.
        if data[4] != 96 or not p.cmd97_events:
            return write(data)
        p.sim.step("BIAS 0 0 -4095 0 0 0")
        written = write(data)
        failed_reads.append(len(p.sim.history) - 1)
        reply_ready.set()
        assert deliver.wait(5)
        return written

    monkeypatch.setattr(p.sim, "write", intercept)
    try:
        if first_alignment_read:
            assert p.start().status_code == 200
        assert reply_ready.wait(3)
        with p.mgr._lock:
            assert not p.mgr._estop_requested.is_set()
            deliver.set()
            # A status snapshot cannot be taken now. The local stop must already latch.
            assert p.mgr._estop_requested.wait(1), "feedback fault waited for the state lock"
    finally:
        deliver.set()

    p.mgr._motion_thread.join(timeout=3)
    assert not p.mgr._motion_thread.is_alive()
    state = p.api.get(STATUS).json()
    assert state["phase"] == "error" and "状态码 6" in state["error"], state["error"]
    assert p.mgr.get_snapshot()["estop"]
    assert len(failed_reads) == 1
    failed = failed_reads[0]
    assert p.sim.history[failed] == 96
    # Include the entire interval between the failed read and E1, as well as after E1.
    after_failure = p.sim.history[failed + 1 :]
    assert 0xE1 in after_failure and 97 not in after_failure


@pytest.mark.parametrize("alignment", [True, False], ids=["alignment", "follow"])
def test_feedback_stop_precedes_status_lock(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, alignment: bool
) -> None:
    with paired_studio(monkeypatch, tmp_path, fast=True) as p:
        if not alignment:
            assert p.start().status_code == 200
            p.wait("recording")
        _fail_read_while_status_locked(p, monkeypatch, first_alignment_read=alignment)


@pytest.mark.parametrize("stage", ["平滑对齐", "正式跟随"], ids=["alignment", "follow"])
@pytest.mark.parametrize("restart", [False, True], ids=["same-round", "next-round"])
def test_broken_trace_isolated_from_motion_and_next_round(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, stage: str, restart: bool
) -> None:
    with paired_studio(monkeypatch, tmp_path, fast=True) as p:
        log = Mock(wraps=p.mgr._log_cb)
        monkeypatch.setattr(p.mgr, "_log_cb", log)
        record = p.mgr._record_feedback_trace
        failed: list[int] = []
        recovered = threading.Event()
        broken = True

        def inject(**frame: Any) -> None:
            if broken and frame["stage"] == stage:
                failed.append(len(p.cmd97_events))
                raise ValueError("injected trace failure")
            record(**frame)
            if not broken and frame["stage"] == "正式跟随":
                recovered.set()

        monkeypatch.setattr(p.mgr, "_record_feedback_trace", inject)
        assert p.start().status_code == 200
        p.wait("recording")
        # Observe multiple distinct, successful following commands after the logging failure.
        start = len(p.cmd97_events)
        deadline = time.monotonic() + 3
        while len(p.cmd97_events) < start + 10:
            assert time.monotonic() < deadline
            p.pulse()
            time.sleep(0.02)
        assert len(failed) == 1
        assert len({goal for _, goal, _ in p.cmd97_events[max(start, failed[0]) :]}) >= 3
        assert not p.mgr.get_snapshot()["estop"] and 0xE1 not in p.sim.history

        if restart:
            assert p.stop(False).status_code == 200
            p.wait("discarded")
            broken = False
            assert p.start().status_code == 200
            p.wait("recording")
            assert recovered.wait(1)

        # Disabling the diagnostic must never swallow a subsequent real feedback fault.
        _fail_read_while_status_locked(p, monkeypatch)
        assert len(failed) == 1
        warnings = [call for call in log.call_args_list if "本轮诊断已停用" in call.args[0]]
        assert len(warnings) == 1 and warnings[0].args[1] == "warn"
