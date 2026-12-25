"""Corner-board sorting through the in-process gateway, synthetic cameras and OEM C++ simulator."""

from __future__ import annotations

import json
import math
from copy import deepcopy

import pytest

from studio.backend.color_sort import PREFIX
from tests.robots import test_nexarm_open_table as tabletop
from tests.robots import test_nexarm_v1 as v1
from tests.robots.test_nexarm_color_joint import INITIAL, rig  # noqa: F401

from lerobot.motors.nexarm.nexarm import CMD_WRITE_POS


@pytest.fixture
def corner(rig):  # noqa: F811
    response = rig.api.get(PREFIX + "/template", params={"layout": "corner"})
    assert response.status_code == 200, response.text[:300]
    cfg = response.json()
    table = cfg["table"]
    assert not table["surveyed"]
    assert table["board_bounds"] == pytest.approx([-139.7, -540, 660.3, 60])
    assert table["corner"] == {"width_mm": 168, "depth_mm": 120, "surface_z_mm": 0}
    return cfg


def _resize(cfg):
    table = cfg["table"]
    table["board_bounds"][2] += 20
    table["board_bounds"][1] -= 10
    table["corner"].update(width_mm=172, depth_mm=124, surface_z_mm=4)
    for key in ("pick_z", "place_z", "transit_z"):
        cfg[key] += 4


def _plan(rig, monkeypatch, cfg, *, pose=None):
    # Start from the measured pose of the simulated encoder, independent of the map's initial pose.
    rig.sim.step("POSE " + " ".join(map(str, pose or cfg["table"]["start_ticks"])))
    with monkeypatch.context() as patch:
        patch.setattr(tabletop, "template", lambda: deepcopy(cfg))
        scene, scan_id = tabletop._setup_table(rig, monkeypatch, "normal")
    assert rig.post("plan", scan_id=scan_id).status_code == 200
    state = rig.wait()
    assert CMD_WRITE_POS not in rig.sim.history
    return scene, state


def test_corner_survey_rejects_unsafe_edits_without_overwriting_saved_geometry(rig, corner):  # noqa: F811
    assert rig.post("calibrate", config=corner, confirmed=True).status_code == 409
    table = corner["table"]
    table["surveyed"] = True
    assert rig.post("calibrate", config=corner, confirmed=False).status_code == 409
    assert not rig.task.path.exists()

    _resize(corner)
    response = rig.post("calibrate", config=corner, confirmed=True)
    assert response.status_code == 200, response.text[:300]
    saved = rig.task.path.read_bytes()
    assert json.loads(saved)["config"]["table"] == table
    for change in ({"width_mm": 167.9}, {"depth_mm": 119.9}, {"depth_mm": 150}):
        # Either side can clip the mount. A deep notch clips the tray search region.
        invalid = deepcopy(corner)
        invalid["table"]["corner"].update(change)
        assert rig.post("calibrate", config=invalid, confirmed=True).status_code in (409, 422)
        assert rig.task.path.read_bytes() == saved
        assert rig.task.status()["config"]["table"] == table
    assert not rig.captures and CMD_WRITE_POS not in rig.sim.history


@pytest.mark.parametrize("raised", [False, True])
def test_corner_cycle_and_leader_exclusion(rig, corner, monkeypatch, raised):  # noqa: F811
    if raised:
        _resize(corner)
    scene, state = _plan(rig, monkeypatch, corner)
    assert state["phase"] == "ready", state["message"]
    token = state["plan_id"]
    assert rig.post("start", plan_id=token, confirmed=False).status_code == 409
    assert CMD_WRITE_POS not in rig.sim.history
    result = rig.start(token)
    assert result["phase"] == "completed", (result["step"], result["message"])
    assert result["corrections"] and result["drop_corrections"]
    assert result["alignment"]["margin_mm"] > 0
    assert math.dist(scene.drop, scene.tray) <= 2.5
    assert rig.sim.step("STEP 0")["pos"][5] == corner["open_tick"]
    assert rig.post("start", plan_id=token, confirmed=True).status_code == 409
    rig.mgr._motion_thread.join(2)

    # Reset the synthetic scene for a second turn and transfer authority to the radio leader.
    scene.drop = None
    scan = rig.post("scan", color="green").json()
    assert scan["scan_id"], scan["message"]
    writes = rig.sim.history.count(CMD_WRITE_POS)
    assert writes > 0

    def handover():
        return {**rig.identity(), "handover_id": "d" * 32}

    assert v1.control(rig.api, rig.mgr, "listen", **handover()).json()["handover_pending"]
    rig.sim.step(v1.LEADER)
    rig.sim.step("STEP 20")
    v1.service(rig.mgr)
    assert v1.page_power(rig.api, handover()).status_code == 200
    assert v1.control(rig.api, rig.mgr, "follow", **handover()).json()["firmware"]["mode"] == "following"
    rig.sim.step(v1.LEADER.replace("1180", "1300"))
    assert rig.sim.step("STEP 20")["pos"][2] == 1300
    assert rig.post("plan", scan_id=scan["scan_id"]).status_code == 409
    assert rig.sim.history.count(CMD_WRITE_POS) == writes


def test_corner_preflight_allows_sweep_beyond_upper_edge(rig, corner, monkeypatch):  # noqa: F811
    _, state = _plan(rig, monkeypatch, corner, pose=[1015, *INITIAL[1:]])
    assert state["phase"] == "ready" and state["plan_id"], state["message"]
    assert CMD_WRITE_POS not in rig.sim.history


def test_corner_obstacle_replans_before_first_position_write(rig, corner, monkeypatch):  # noqa: F811
    # An obstruction halfway between the two nominal TCP positions intersects the carried stone.
    table = corner["table"]
    px, py, x1, y1 = table["pick_bounds"]
    tx, ty, x2, y2 = table["place_bounds"]
    x, y = (px + x1 + tx + x2) / 4, (py + y1 + ty + y2) / 4
    table["obstacles"] = [[x - 6, y - 6, 0, x + 6, y + 6, 63]]
    _, state = _plan(rig, monkeypatch, corner)
    assert state["phase"] == "ready" and state["plan_id"], state["message"]
    risk = state["risk"]
    assert risk["resolved"] and "固定障碍物 1" in (risk["first"], risk["second"])
    assert risk["step"] == "搬运至同色盘"
    assert CMD_WRITE_POS not in rig.sim.history


def test_corner_resize_revokes_execution_ticket(rig, corner, monkeypatch):  # noqa: F811
    _, state = _plan(rig, monkeypatch, corner)
    assert state["phase"] == "ready", state["message"]
    path = rig.task.path
    original = path.read_bytes()
    altered = json.loads(original)
    altered["config"]["table"]["corner"]["width_mm"] += 1
    path.write_text(json.dumps(altered), encoding="utf-8")
    assert rig.post("start", plan_id=state["plan_id"], confirmed=True).status_code == 409
    path.write_bytes(original)
    assert rig.post("start", plan_id=state["plan_id"], confirmed=True).status_code == 409
    assert not rig.task.status()["plan_id"] and CMD_WRITE_POS not in rig.sim.history


@pytest.mark.parametrize("fault", ["occluded", "slip", "stop"])
def test_corner_faults_do_not_release_or_replay(rig, corner, monkeypatch, fault):  # noqa: F811
    scene, state = _plan(rig, monkeypatch, corner)
    assert state["phase"] == "ready", state["message"]
    token = state["plan_id"]
    if fault == "stop":
        sim = rig.sim
        # A pending USB write holds the bus lock. Cache the client session before pausing it.
        headers = {"X-NexArm-Session": str(v1.session(rig.mgr)), "X-NexArm-Page": v1.PAGE}
        sim.pause = CMD_WRITE_POS
        try:
            assert rig.post("start", plan_id=token, confirmed=True).status_code == 200
            assert sim.paused.wait(4)
            body = {"confirmed": True, "config": scene.cfg}
            assert rig.api.post(PREFIX + "/calibrate", headers=headers, json=body).status_code == 409
            assert rig.api.post(PREFIX + "/stop", json={}).status_code == 200
        finally:
            sim.resume.set()
        rig.mgr._motion_thread.join(4)
        assert not rig.mgr._motion_thread.is_alive()
        assert rig.task.status()["phase"] == "stopped"
        assert sim.history.count(CMD_WRITE_POS) == 1
    else:
        scene.scenario = fault
        result = rig.start(token)
        assert result["phase"] == "error", result["message"]
        if fault == "occluded":
            assert "复核码" in result["message"] and CMD_WRITE_POS not in rig.sim.history
        else:
            assert result["step"] == "松爪前复核" and "夹持" in result["message"]
            assert rig.sim.step("STEP 0")["pos"][5] == corner["close_tick"]
    assert scene.drop is None
    assert rig.post("start", plan_id=token, confirmed=True).status_code == 409
