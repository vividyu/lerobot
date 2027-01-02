"""A→B transport through synthetic cameras, in-memory USB and the C++ OEM follower."""

from __future__ import annotations

import math
import struct
import threading
from copy import deepcopy

import cv2
import pytest

from studio.backend.table_config import fixed_template
from studio.backend.table_sim import TableSimulation
from tests.robots import test_nexarm_v1 as v1
from tests.robots.test_nexarm_color_joint import PREFIX, config, rig  # noqa: F401

from lerobot.motors.nexarm.nexarm import CMD_WRITE_POS

pytestmark = pytest.mark.base


def _approval(rig) -> dict:
    status = rig.task.status()
    return {
        "color": "green", "confirmed": True,
        "calibration_id": status["calibration_id"], "control_version": status["control_version"],
    }


@pytest.fixture
def fixed(rig, monkeypatch, request) -> TableSimulation:  # noqa: F811
    """Save the survey without scanning or authorising a movement."""
    cfg = fixed_template(getattr(request, "param", "corner"))
    cfg["table"]["surveyed"] = True
    if not cfg["table"].get("destinations"):
        cfg["table"]["fixed_drop"]["xy"] = [24.0, -188.0]
    scene = TableSimulation(cfg)
    # Reproduce the real blocked encoder position instead of assuming a linear jaw scale.
    scene.contact_tick = 1781
    rig.sim.step("POSE " + " ".join(map(str, scene.q)))
    write = rig.sim.write

    def actuate(data: bytes) -> int:
        sent = write(data)
        if data[4] == CMD_WRITE_POS:
            # Let the C++ controller process the unmodified USB command, then apply contact
            # to its virtual AT32 before the next read. Its packet history retains the goal.
            actual = rig.sim.step("STEP 0")["pos"]
            measured = scene.fixed_feedback(rig.task.state["step"], actual)
            if measured != actual:
                rig.sim.step("POSE " + " ".join(map(str, measured)))
        return sent

    def render(front: bool):
        scene.result["step"] = rig.task.state["step"]
        if hasattr(rig.task, "planner"):
            scene.planner = rig.task.planner
        return scene.render_front() if front else scene.render_wrist()

    monkeypatch.setattr(rig.sim, "write", actuate)
    monkeypatch.setattr(rig, "render", render)
    monkeypatch.setattr(rig.mgr, "get_lightbox_config", lambda: pytest.fail("unexpected lamp dependency"))
    assert rig.post("calibrate", config=cfg, confirmed=True).status_code == 200
    return scene


@pytest.fixture
def reviewed(rig, fixed) -> tuple[TableSimulation, str]:  # noqa: F811
    """A preflight with a user-selected B different from the centre of the drop zone."""
    scan = rig.post("scan", color="green").json()
    assert scan["scan_id"], scan["message"]
    assert rig.post("plan", scan_id=scan["scan_id"]).status_code == 200
    state = rig.wait()
    assert state["phase"] == "ready", state["message"]
    assert state["scene"]["tray"] is None
    assert state["scene"]["destination"]["xy"] == [24, -188]
    assert CMD_WRITE_POS not in rig.sim.history
    return fixed, state["plan_id"]


@pytest.mark.parametrize("clipped", [False, True])
def test_fixed_wrist_white_board_in_oem_cycle(rig, fixed, monkeypatch, clipped: bool) -> None:  # noqa: F811
    render = fixed.render_wrist

    def on_white_board():
        frame = render()
        frame[(frame == 175).all(axis=2)] = (218, 216, 215)
        if clipped:
            frame[:48] = 255
        return frame

    monkeypatch.setattr(fixed, "render_wrist", on_white_board)
    assert rig.post("auto", **_approval(rig)).status_code == 200
    state = rig.wait()
    if clipped:
        assert state["phase"] == "error" and "过曝" in state["message"]
        assert CMD_WRITE_POS not in rig.sim.history
        assert not fixed.grasp_attempts and not fixed.release_count
    else:
        assert state["phase"] == "completed", state["message"]
        assert state["wrist_quality"]["reference_source"] == "wrist_board"
        assert state["verification"]["cleared"] and fixed.grasp_attempts == fixed.release_count == 1


def test_fixed_drop_contact_hold_and_leader_exclusion(rig, reviewed) -> None:  # noqa: F811
    scene, ticket = reviewed
    assert rig.post("start", plan_id=ticket, confirmed=False).status_code == 409
    assert CMD_WRITE_POS not in rig.sim.history
    result = rig.start(ticket)
    assert result["phase"] == "completed", (result["step"], result["message"])
    assert result["corrections"] and not result["drop_corrections"]
    assert result["verification"]["cleared"] and result["verification"]["jaw_open"]
    assert result["verification"]["empty_frames"] == 0 and result["verification"]["tray_frames"] == 2
    assert scene.release_count == 1 and math.dist(scene.drop, [24, -188]) < 7
    assert math.dist(result["verification"]["landed_xy"], scene.drop) < 2
    assert rig.post("start", plan_id=ticket, confirmed=True).status_code == 409

    # Inspect actual six-axis packets sent over the simulated serial transport.
    goals = [struct.unpack("<6h", data) for cmd, data in rig.sim.payloads if cmd == CMD_WRITE_POS]
    grip = [q[5] for q in goals]
    opened, closed = scene.cal["gripper_open_ticks"], scene.cal["gripper_closed_ticks"]
    contact = result["contact"]
    assert contact["actual"] == scene.contact_tick
    hold = contact["hold"]
    assert hold == contact["target"] == closed > contact["actual"]
    assert min(grip) == opened and max(grip) == hold == closed
    assert grip.index(opened) < grip.index(hold) and grip[-1] == opened
    held = goals[grip.index(hold) : len(goals) - grip[::-1].index(hold)]
    assert all(q[5] == hold for q in held)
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
    assert rig.post("auto", **_approval(rig)).status_code == 409
    assert rig.sim.history.count(CMD_WRITE_POS) == len(goals)


def test_auto_requires_saved_fixed_drop(rig) -> None:  # noqa: F811
    assert rig.post("auto", **_approval(rig)).status_code == 409
    assert rig.post("calibrate", config=config(), confirmed=True).status_code == 200
    assert rig.post("auto", **_approval(rig)).status_code == 409
    assert not rig.captures and CMD_WRITE_POS not in rig.sim.history


@pytest.mark.parametrize("scenario", ["normal", "miss_once"])
def test_auto_scans_plans_and_transfers_once(rig, fixed, scenario: str) -> None:  # noqa: F811
    fixed.scenario = scenario
    request = _approval(rig)
    assert not rig.task.status()["scan_id"] and not rig.task.status()["plan_id"]
    assert rig.api.post(PREFIX + "/auto", json=request).status_code == 409
    assert rig.post("auto", **dict(request, confirmed=False)).status_code == 409
    assert CMD_WRITE_POS not in rig.sim.history
    rig.sim.step(v1.LEADER)  # Radio updates must not displace a PC-controlled follower.
    response = rig.post("auto", **request)
    assert response.status_code == 200, response.text[:300]
    assert rig.post("auto", **request).status_code == 409
    result = rig.wait()
    assert result["phase"] == "completed", (result["step"], result["message"])
    assert result["auto_run"] and not result["scan_id"] and not result["plan_id"]
    assert result["corrections"] and result["verification"]["cleared"]
    assert result["contact"]["actual"] == fixed.contact_tick
    assert result["recovery_count"] == int(scenario == "miss_once")
    assert fixed.grasp_attempts == result["recovery_count"] + 1
    assert fixed.release_count == 1 and math.dist(fixed.drop, fixed.destination) < 7
    assert math.dist(result["verification"]["landed_xy"], fixed.drop) < 2
    goals = [struct.unpack("<6h", data)[5] for cmd, data in rig.sim.payloads if cmd == CMD_WRITE_POS]
    assert max(goals) == result["contact"]["hold"] == fixed.cfg["close_tick"]
    assert sum(a < fixed.cfg["close_tick"] == b for a, b in zip(goals, goals[1:], strict=False)) == fixed.grasp_attempts
    assert goals[-1] == fixed.cfg["open_tick"]
    assert rig.sim.step("STEP 20")["pos"] == fixed.q


@pytest.mark.parametrize("blocked", [False, True])
def test_auto_detours_around_low_stand_but_never_writes_through_full_barrier(rig, fixed, blocked) -> None:  # noqa: F811
    cfg = deepcopy(fixed.cfg)
    x, y = (fixed.pick + fixed.destination) / 2
    # The stone reaches below the fingertips by the nominal pickup height.
    height = cfg["transit_z"] - cfg["pick_z"]
    cfg["table"]["obstacles"] = [[x - 6, y - 6, 0, x + 6, y + 6, height]]
    if blocked:
        cfg["table"]["obstacles"] = [[x - 6, -500, 0, x + 6, 200, 550]]
    assert rig.post("calibrate", config=cfg, confirmed=True).status_code == 200
    assert rig.post("auto", **_approval(rig)).status_code == 200
    state = rig.wait()
    assert "固定障碍物 1" in (state["risk"]["first"], state["risk"]["second"])
    if blocked:
        assert state["phase"] == "error" and not state["risk"].get("resolved")
        assert CMD_WRITE_POS not in rig.sim.history and not fixed.release_count
    else:
        assert state["phase"] == "completed" and state["risk"]["resolved"], state["message"]
        assert fixed.release_count == 1
        poses = [struct.unpack("<6h", data) for cmd, data in rig.sim.payloads if cmd == CMD_WRITE_POS]
        path = [rig.task.planner.tcp(list(q)) for q in poses]
        assert any(abs(p[0] - x) < 6 and p[2] > height + 15 for p in path)


FOLDED = [972, 3044, 1071, 2078, 2052, 1198]


def _folded(rig, scene, *, support=False, verified=True):
    scene.q = FOLDED.copy()
    rig.sim.step("POSE " + " ".join(map(str, scene.q)))
    cfg = deepcopy(scene.cfg)
    if verified:
        cfg["table"]["unfold"] = {"left_mm": 300, "height_mm": 500}
    if support:
        cfg["table"]["obstacles"] = [[-425, -151, -4, -155, 77, 112]]
    response = rig.post("calibrate", config=cfg, confirmed=True)
    assert response.status_code == 200, response.text[:300]


@pytest.mark.parametrize("covered", [False, True])
def test_unfold_rechecks_jade_with_finger_in_overhead_view(rig, fixed, monkeypatch, covered: bool) -> None:  # noqa: F811
    from backend import table_vision

    _folded(rig, fixed)
    prepare = table_vision.prepare_front
    observations = []

    def finger(*args, **kwargs):
        image, cfg, board, quality = prepare(*args, **kwargs)
        if rig.task.state["step"] == "展开 · 预定位":
            x, y = map(round, cfg["pick"][-1][:2])
            end = y + 4 if covered else y - round(board["preview"]["scale"] * fixed.width_mm / 2) - 3
            # A saturated vein remains visible when the pale body is occluded.
            # The partial target must not pass as an absent stone under the tool.
            cv2.ellipse(image, (x + 4, y + 6), (9, 2), 0, 0, 360, (46, 93, 39), -1)
            cv2.rectangle(image, (x - 17, y - 68), (x + 10, end), (44, 45, 45), -1)
            observations.append(end)
        return image, cfg, board, quality

    monkeypatch.setattr(table_vision, "prepare_front", finger)
    assert rig.post("auto", **_approval(rig)).status_code == 200
    result = rig.wait()
    assert observations
    if covered:
        assert result["phase"] == "error" and result["step"] == "展开 · 预定位"
        assert "轮廓形状异常" in result["message"]
        assert fixed.grasp_attempts == fixed.release_count == 0
    else:
        assert result["phase"] == "completed", result["message"]
        assert len(observations) >= 2 and fixed.grasp_attempts == fixed.release_count == 1


@pytest.mark.parametrize("scenario", ["clear", "support", "unverified"])
def test_auto_folded_oem_departure(rig, fixed, scenario: str) -> None:  # noqa: F811
    _folded(rig, fixed, support=scenario == "support", verified=scenario != "unverified")
    rig.sim.step(v1.LEADER)
    assert rig.post("auto", **_approval(rig)).status_code == 200
    result = rig.wait()
    goals = [struct.unpack("<6h", data) for cmd, data in rig.sim.payloads if cmd == CMD_WRITE_POS]
    if scenario == "support":
        assert result["phase"] == "error" and not goals and not fixed.release_count
        assert "固定障碍物" in result["message"]
        return
    assert result["phase"] == "completed", (result["step"], result["message"])
    assert fixed.release_count == 1 and result["verification"]["cleared"]
    assert math.dist(fixed.drop, fixed.destination) < 7
    assert result["steps"][0] == "展开 · 抬肘"
    shoulder = next(i for i, q in enumerate(goals) if q[1] != FOLDED[1])
    assert shoulder > 0 and goals[shoulder - 1][2] >= FOLDED[2] + 150
    assert all(list(q[:2] + q[3:]) == FOLDED[:2] + FOLDED[3:] for q in goals[:shoulder])
    opened = next(i for i, q in enumerate(goals) if q[5] != FOLDED[5])
    assert opened > shoulder and all(q[5] == FOLDED[5] for q in goals[:opened])
    assert rig.sim.step("STEP 0")["pos"] == fixed.q


@pytest.mark.parametrize("automatic, folded", [(False, False), (True, False), (True, True)])
def test_fixed_drop_estop_interrupts_first_write(rig, reviewed, automatic: bool, folded: bool) -> None:  # noqa: F811
    scene, ticket = reviewed
    if folded:
        _folded(rig, scene)
    sim = rig.sim
    sim.pause = CMD_WRITE_POS
    thread = threading.Thread(target=rig.api.post, args=(v1.STOP,))
    try:
        response = (
            rig.post("auto", **_approval(rig))
            if automatic
            else rig.post("start", plan_id=ticket, confirmed=True)
        )
        assert response.status_code == 200
        assert sim.paused.wait(8)
        if folded:
            assert rig.task.status()["step"] == "展开 · 抬肘"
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
    assert rig.post("auto", **_approval(rig)).status_code == 409
    assert sim.history.count(CMD_WRITE_POS) == 1


def test_selecting_a_new_b_revokes_previous_plan(rig, reviewed) -> None:  # noqa: F811
    scene, ticket = reviewed
    previous = _approval(rig)
    revised = deepcopy(scene.cfg)
    revised["table"]["fixed_drop"]["xy"] = [15.0, -185.0]
    response = rig.post("calibrate", config=revised, confirmed=True)
    assert response.status_code == 200
    state = response.json()
    assert not state["plan_id"] and not state["scan_id"] and state["scene"] is None
    assert state["calibration_id"] != previous["calibration_id"]
    assert rig.post("auto", **previous).status_code == 409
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
        assert rig.sim.step("STEP 0")["pos"][5] == result["contact"]["actual"] == scene.contact_tick
    assert rig.post("start", plan_id=ticket, confirmed=True).status_code == 409
