"""A→B transport through synthetic cameras, in-memory USB and the C++ OEM follower."""

from __future__ import annotations

import math
import struct
import threading
from copy import deepcopy

import pytest

from studio.backend.table_config import fixed_template
from studio.backend.table_sim import TableSimulation
from tests.robots import test_nexarm_open_table as tabletop
from tests.robots import test_nexarm_v1 as v1
from tests.robots.test_nexarm_color_joint import rig  # noqa: F401

from lerobot.motors.nexarm.nexarm import CMD_WRITE_POS

pytestmark = pytest.mark.base


@pytest.fixture
def reviewed(rig, monkeypatch) -> tuple[TableSimulation, str]:  # noqa: F811
    """A preflight with a user-selected B different from the centre of the drop zone."""
    cfg = fixed_template()
    cfg["table"]["fixed_drop"]["xy"] = [24.0, -188.0]
    rig.sim.step("POSE " + " ".join(map(str, cfg["table"]["start_ticks"])))
    with monkeypatch.context() as patch:
        patch.setattr(tabletop, "template", lambda: deepcopy(cfg))
        scene, scan_id = tabletop._setup_table(rig, monkeypatch, "normal")
    assert rig.post("plan", scan_id=scan_id).status_code == 200
    state = rig.wait()
    assert state["phase"] == "ready", state["message"]
    assert state["scene"]["tray"] is None
    assert state["scene"]["destination"]["xy"] == [24, -188]
    assert CMD_WRITE_POS not in rig.sim.history
    return scene, state["plan_id"]


def test_fixed_drop_full_stroke_and_leader_exclusion(rig, reviewed) -> None:  # noqa: F811
    scene, ticket = reviewed
    assert rig.post("start", plan_id=ticket, confirmed=False).status_code == 409
    assert CMD_WRITE_POS not in rig.sim.history
    result = rig.start(ticket)
    assert result["phase"] == "completed", (result["step"], result["message"])
    assert result["corrections"] and not result["drop_corrections"]
    assert result["verification"]["cleared"] and result["verification"]["empty_frames"] == 2
    assert scene.release_count == 1 and math.dist(scene.drop, [24, -188]) < 7
    assert math.dist(result["verification"]["landed_xy"], scene.drop) < 2
    assert rig.post("start", plan_id=ticket, confirmed=True).status_code == 409

    # Inspect actual six-axis packets sent over the simulated serial transport.
    goals = [struct.unpack("<6h", data) for cmd, data in rig.sim.payloads if cmd == CMD_WRITE_POS]
    grip = [q[5] for q in goals]
    opened, closed = scene.cal["gripper_open_ticks"], scene.cal["gripper_closed_ticks"]
    assert min(grip) == opened and max(grip) == closed
    assert grip.index(opened) < grip.index(closed) and grip[-1] == opened
    held = [q for q in goals if q[5] == closed]
    assert math.dist(scene.planner.tcp(held[-1]), [24, -188, scene.cfg["place_z"]]) < 1
    assert abs(scene.planner.tcp(held[0])[2] - scene.cfg["pick_z"]) < 1

    # Reacquire authority from a simulated leader, then try to use a new PC observation.
    rig.mgr._motion_thread.join(2)
    scene.drop = None
    scan = rig.post("scan", color="green").json()
    assert scan["scan_id"], scan["message"]

    def handover() -> dict:
        return {**rig.identity(), "handover_id": "b" * 32}

    assert v1.control(rig.api, rig.mgr, "listen", **handover()).json()["handover_pending"]
    rig.sim.step(v1.LEADER)
    rig.sim.step("STEP 20")
    v1.service(rig.mgr)
    assert v1.page_power(rig.api, handover()).status_code == 200
    assert v1.control(rig.api, rig.mgr, "follow", **handover()).json()["firmware"]["mode"] == "following"
    rig.sim.step(v1.LEADER.replace("1180", "1300"))
    assert rig.sim.step("STEP 20")["pos"][2] == 1300
    assert rig.post("plan", scan_id=scan["scan_id"]).status_code == 409
    assert rig.sim.history.count(CMD_WRITE_POS) == len(goals)


def test_fixed_drop_estop_interrupts_first_write(rig, reviewed) -> None:  # noqa: F811
    scene, ticket = reviewed
    sim = rig.sim
    sim.pause = CMD_WRITE_POS
    thread = threading.Thread(target=rig.api.post, args=(v1.STOP,))
    try:
        assert rig.post("start", plan_id=ticket, confirmed=True).status_code == 200
        assert sim.paused.wait(5)
        thread.start()
        assert rig.mgr._estop_requested.wait(2)
    finally:
        sim.resume.set()
    thread.join(4)
    rig.mgr._motion_thread.join(4)
    assert not thread.is_alive() and not rig.mgr._motion_thread.is_alive()
    assert rig.mgr.get_snapshot()["estop"] and not scene.release_count
    assert rig.task.status()["phase"] in ("stopped", "error")
    assert rig.post("start", plan_id=ticket, confirmed=True).status_code == 409
    assert sim.history.count(CMD_WRITE_POS) == 1


def test_selecting_a_new_b_revokes_previous_plan(rig, reviewed) -> None:  # noqa: F811
    scene, ticket = reviewed
    revised = deepcopy(scene.cfg)
    revised["table"]["fixed_drop"]["xy"] = [15.0, -185.0]
    response = rig.post("calibrate", config=revised, confirmed=True)
    assert response.status_code == 200
    state = response.json()
    assert not state["plan_id"] and not state["scan_id"] and state["scene"] is None
    assert rig.post("start", plan_id=ticket, confirmed=True).status_code == 409
    assert CMD_WRITE_POS not in rig.sim.history


@pytest.mark.parametrize("scenario", ["occupied", "slip"])
def test_fixed_drop_recheck_before_pick_and_release(rig, reviewed, scenario: str) -> None:  # noqa: F811
    scene, ticket = reviewed
    scene.scenario = scenario
    result = rig.start(ticket)
    assert result["phase"] == "error", result["message"]
    assert not result["plan_id"] and not scene.release_count
    if scenario == "occupied":
        assert "B 点" in result["message"] and CMD_WRITE_POS not in rig.sim.history
    else:
        assert result["step"] == "松爪前复核"
        assert rig.sim.step("STEP 0")["pos"][5] == scene.cfg["close_tick"]
    assert rig.post("start", plan_id=ticket, confirmed=True).status_code == 409
