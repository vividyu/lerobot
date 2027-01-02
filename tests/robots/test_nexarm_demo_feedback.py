"""Preserve alignment feedback errors while allowing intentional fast-demo cancellation."""

from __future__ import annotations

import re
import threading
from pathlib import Path

import pytest

from tests.robots.test_nexarm_pick_capture import paired_studio

pytestmark = pytest.mark.dataset


@pytest.mark.parametrize("concurrent_stop", [False, True])
def test_demo_alignment_preserves_oem_invalid_feedback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, concurrent_stop: bool
) -> None:
    """A real read fault wins even if stop arrives while the reply is in flight."""
    with paired_studio(monkeypatch, tmp_path, fast=True) as p:
        write = p.sim.write
        failed_reads: list[int] = []

        def fail_alignment_feedback(data: bytes) -> int:
            if data[4] == 96 and p.cmd97_events and not failed_reads:
                failed_reads.append(len(p.sim.history))
                p.sim.step("BIAS 0 0 -4095 0 0 0")
                if concurrent_stop:
                    p.sim.pause = 96
            return write(data)

        monkeypatch.setattr(p.sim, "write", fail_alignment_feedback)
        try:
            assert p.start().status_code == 200
            if concurrent_stop:
                assert p.sim.paused.wait(2)
                assert p.stop(False).status_code == 200
        finally:
            p.sim.resume.set()

        state = p.wait("error", "discarded", timeout=4)
        assert state["phase"] == "error"
        assert state["message"] == state["error"]
        assert re.search(r"从臂 SIM CMD 96 · \d+\.\d ms · .*状态码 6", state["error"])
        assert len(p.cmd97_events) == 1 and len(failed_reads) == 1
        after_failure = p.sim.history[failed_reads[0] + 1 :]
        assert 0xE1 in after_failure and 97 not in after_failure
        assert p.mgr.get_snapshot()["estop"]


def test_demo_cancel_before_alignment_is_quiet(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A normal stop at the preparation guard may raise an internal cancellation exception."""
    with paired_studio(monkeypatch, tmp_path, fast=True) as p:
        read_leader = p.mgr._read_leader
        sampled, resume = threading.Event(), threading.Event()

        def pause_after_leader_read(device, *, teaching: bool):
            raw = read_leader(device, teaching=teaching)
            if teaching:
                sampled.set()
                assert resume.wait(3)
            return raw

        monkeypatch.setattr(p.mgr, "_read_leader", pause_after_leader_read)
        try:
            assert p.start().status_code == 200
            assert sampled.wait(2)
            assert p.stop(False).status_code == 200
        finally:
            resume.set()
        state = p.wait("discarded", "error", timeout=4)
        assert state["phase"] == "discarded" and not state["error"]
        assert not p.mgr.get_snapshot()["estop"]
        assert 0xE1 not in p.sim.history and not p.cmd97_events
