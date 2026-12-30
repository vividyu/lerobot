"""OEM simulation of R1 return and restart requests while a stone remains in the jaws."""

from __future__ import annotations

from collections import Counter

import pytest

from lerobot.motors.nexarm.nexarm import CMD_WRITE_POS
from studio.backend.table_sim import TableSimulation
from tests.robots.test_nexarm_collision_only_mode import _configure_relaxed_sim
from tests.robots.test_nexarm_color_joint import Scene
from tests.robots.test_nexarm_contest_joint import _wait
from tests.robots.test_nexarm_fixed_joint import fixed, rig  # noqa: F401
from tests.robots.test_nexarm_folded_open import _standby

pytestmark = pytest.mark.base


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
@pytest.mark.parametrize("fault", ["stalled_descent", "one_false_open", "lost_reread"])
def test_held_stone_blocks_return_and_next_round(
    rig: Scene, fixed: TableSimulation, monkeypatch: pytest.MonkeyPatch, fault: str  # noqa: F811
) -> None:
    """A fresh confirmed load must never be treated as a stale, recoverable session marker."""
    _standby(rig, fixed)
    _configure_relaxed_sim(fixed)
    fixed.set_stones([("green", [153, -100]), ("red", [228, -176])])
    saved = rig.post("calibrate", config=fixed.cfg, confirmed=True)
    assert saved.status_code == 200, saved.text
    approval = {"calibration_id": saved.json()["calibration_id"], "confirmed": True, "allow_folded_open": True}

    writes: Counter[str] = Counter()
    release_reads: list[int] = []
    write = rig.sim.write
    feedback = fixed.fixed_feedback
    read = rig.mgr.sort_read

    def record(data: bytes) -> int:
        if data[4] == CMD_WRITE_POS:
            writes[rig.task.state["step"]] += 1
        return write(data)

    def obstruct(step: str, goal: list[int]) -> list[int]:
        if fixed.grasped:
            if fault == "stalled_descent" and step == "下降至释放高度":
                # Keep the true transport pose, including during the corrective descent.
                return fixed.q.copy()
            if fault != "stalled_descent" and step == "松爪":
                # Feed the blocked command to the simulator so no release event is fabricated.
                goal = [*goal[:5], fixed.contact_tick]
        return feedback(step, goal)

    def read_after_release() -> list[int]:
        q = read()
        if rig.task.state["step"] == "松爪" and writes["松爪"]:
            release_reads.append(q[5])
            if fault == "one_false_open" and len(release_reads) == 1:
                return [*q[:5], fixed.cfg["open_tick"]]
            if fault == "lost_reread" and len(release_reads) == 2:
                raise RuntimeError("模拟松爪复读通信中断")
        return q

    monkeypatch.setattr(rig.sim, "write", record)
    monkeypatch.setattr(fixed, "fixed_feedback", obstruct)
    monkeypatch.setattr(rig.mgr, "sort_read", read_after_release)
    start = rig.post("auto", colors=["green"], **approval)
    assert start.status_code == 200, start.text
    result = _wait(rig)
    rig.mgr._motion_thread.join(5)
    assert not rig.mgr._motion_thread.is_alive()
    assert fixed.grasp_attempts == 1 and fixed.grasped and not fixed.release_events
    assert writes["下降至释放高度"] > 0
    if fault == "stalled_descent":
        assert writes["松爪"] == 0
    else:
        assert writes["松爪"] > 0 and release_reads[:2] == [fixed.contact_tick] * 2
    assert writes["垂直撤离"] == 0
    assert result["phase"] in ("error", "stopped") and result["possible_load"], result["message"]
    assert rig.task.load_marker.exists()
    marker = rig.task.load_marker.read_bytes()
    before = writes.copy()
    for verify in (False, True):
        with pytest.raises(ValueError, match="持物|空爪|卡爪"):
            rig.task.return_scene(verify=verify)
    retry = rig.post("auto", colors=["red"], confirmed_empty=False, **approval)
    assert retry.status_code == 409, retry.text
    assert rig.task.status()["possible_load"] and rig.task.load_marker.read_bytes() == marker
    assert writes == before
