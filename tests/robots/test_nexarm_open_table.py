"""Offline-only firmware and API tests for open tabletop sorting."""

from __future__ import annotations

import math
import time
from copy import deepcopy
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from studio.backend.bus_manager import default_urdf_calibration
from studio.backend.color_sort import PREFIX, ColorSort
from studio.backend.table_config import template, validate_open
from studio.backend.table_release import measure_release
from studio.backend.table_sim import PAINT, TableSimulation
from tests.robots.test_nexarm_color_joint import rig  # noqa: F401


@pytest.fixture
def offline(tmp_path):
    # No serial constructor, OS camera or live Studio instance. Any accidental IO fails.
    bus = SimpleNamespace(
        cal_path=tmp_path / "urdf.json",
        config_path=tmp_path / "config.json",
        get_calibration=default_urdf_calibration,
    )
    sort = ColorSort(bus, object(), lambda: SimpleNamespace(front_cam=0, wrist_cam=1), None)
    app = FastAPI()
    app.include_router(sort.router)
    with TestClient(app, base_url="http://testserver" + PREFIX + "/") as api:
        yield api, sort
    sort.reach.stop()
    if sort.reach.worker:
        sort.reach.worker.join(10)


def test_template_and_camera_independence(offline):
    api, sort = offline
    example = api.get("template").json()
    assert not example["table"]["surveyed"]
    assert api.post("calibrate", json={"confirmed": True, "config": example}).status_code == 409
    assert not sort.path.exists()
    check = {"config": example, "simulate": True}
    proof = api.post("board/check", json=check).json()
    assert len(proof["board"]["ids"]) == 9
    assert proof["board"]["max_error_mm"] <= 3
    for context in example["table"]["profiles"]:
        data = api.post("lighting/check", json=dict(check, context=context)).json()
        assert data["quality"]["ok"] and data["simulated"]
    request = {"confirmed": True, "plan_id": "a" * 32, "control_version": sort.status()["control_version"]}
    assert api.post("start", json=request).status_code == 409
    assert api.post("board/check", json={"config": example}).status_code == 422
    assert sort.state["config"] is None


@pytest.mark.parametrize("color", PAINT)
@pytest.mark.parametrize("scenario", ["normal", "shift"])
def test_end_to_end_simulation(offline, color, scenario):
    api, sort = offline
    original = deepcopy(sort.status())
    response = api.post("simulate", json={"config": template(), "color": color, "scenario": scenario})
    data = response.json()
    assert data["phase"] == "completed", (data.get("step"), data.get("message"))
    assert data["corrections"] and data["drop_corrections"]
    assert data["initial"]["scene"]["stone"] and not data["scene"]["stone"]
    assert data["initial"]["image"] != data["image"]
    assert data["simulation"]["release_count"] == 1
    assert data["simulation"]["release_error_mm"] <= 2.5
    assert data["alignment"]["margin_mm"] > 0 and data["alignment"]["stage"] == "释放高度"
    assert not data["plan_id"] and not data["scan_id"] and data["simulated"]
    assert sort.status() == original
    assert not sort.path.exists()


@pytest.mark.parametrize(("name", "reason"), [("dark", "光照"), ("occluded", "复核码"), ("slip", "夹持")])
def test_no_release_on_rejection(offline, name, reason):
    api, _ = offline
    data = api.post("simulate", json={"config": template(), "color": "green", "scenario": name}).json()
    assert data["phase"] == "error" and reason in data["message"]
    assert not data["simulation"]["release_count"]
    assert bool(data["simulation"]["writes"]) == (name == "slip")


def test_does_not_approve_a_missed_drop():
    sim = TableSimulation(template())
    move = sim.sort_segment

    def bounce(*args):
        move(*args)
        if sim.drop is not None:
            sim.drop = sim.tray + np.array([55.0, 0.0])

    sim.sort_segment = bounce
    status = sim.run()
    assert status["phase"] == "error" and status["step"] == "复核落点"
    assert status["simulation"]["release_error_mm"] == 55


def test_correction_out_of_budget_or_no_convergence():
    for sag in ([16.0, 0.0], [4.0, 3.0]):
        sim = TableSimulation(template())
        if sag[0] > 10:
            sim.sag = lambda: np.array([16.0, 0.0])
        else:
            sim.sag = lambda sim=sim: sim.tray - np.array(sim.planner.tcp(sim.q)[:2]) + np.array([4.0, 3.0])
        data = sim.run()
        assert data["phase"] == "error"
        if sag[0] > 10:
            assert data["step"] == "带载视觉纠偏"
        else:
            # Small residual error no longer blocks a usable drop. This fixture
            # then loses the actual rim at the lower observation plane.
            assert data["step"] == "松爪前复核" and "盘沿" in data["message"]
        assert sim.grasped and not sim.release_count


def test_map_poll_cancel_and_invalidate(offline):
    api, sort = offline
    body = {"config": template(), "step_mm": 0, "simulate": True}
    job = api.post("reachability/build", json=body).json()
    assert job["total"] == 81 and job["simulated"]
    url = "reachability/" + job["id"]
    until = time.monotonic() + 20
    while not api.get(url).json()["results"] and time.monotonic() < until:
        time.sleep(0.05)
    assert api.post("reachability/build", json=body).status_code == 409
    api.post(url + "/cancel")
    sort.reach.worker.join(10)
    data = api.get(url).json()
    assert data["phase"] == "stopped" and data["results"]
    assert data["results"][0]["min_mm"] > 5
    body["config"]["table"]["surveyed"] = True
    assert api.post("calibrate", json={"config": body["config"], "confirmed": True}).status_code == 200
    assert api.get(url).status_code == 404
    assert api.post("reachability/build", json=body | {"simulate": False, "step_mm": 50}).status_code == 200
    sort.bus.get_calibration = lambda: default_urdf_calibration() | {"sign": [1, 1, 1, 1, 1, 1]}
    assert api.get("reachability/" + sort.reach.status["id"]).json()["phase"] == "error"


def _setup_table(harness, monkeypatch, scenario):
    cfg = template()
    cfg["table"]["surveyed"] = True
    sim = TableSimulation(cfg, scenario=scenario)
    send = harness.mgr.sort_segment

    def actuate(*args):
        send(*args)
        # Use the encoder result of the actual opening command once. Later
        # camera frames must not move the landed stone along with the arm.
        if harness.task.state["step"] == "松爪":
            sim.q = harness.mgr.sort_read()
            sim.release()

    def render(front):
        step = harness.task.state["step"]
        sim.result["step"] = step
        if hasattr(harness.task, "planner"):
            sim.planner = harness.task.planner
            sim.q = harness.mgr.get_snapshot()["follower_ticks"]
            if step == "提起核验":
                sim.grasped = True
        return sim.render_front() if front else sim.render_wrist()

    monkeypatch.setattr(harness.mgr, "sort_segment", actuate)
    monkeypatch.setattr(harness, "render", render)
    monkeypatch.setattr(harness.mgr, "get_lightbox_config", lambda: pytest.fail("unexpected lamp dependency"))
    assert harness.post("calibrate", config=cfg, confirmed=True).status_code == 200
    result = harness.post("scan", color="green").json()
    assert result["scan_id"], result.get("message")
    return sim, result["scan_id"]


@pytest.mark.parametrize("scenario", ["normal", "slip", "drift", "occluded_after_plan"])
def test_open_table_joint_simulator(rig, monkeypatch, scenario):  # noqa: F811
    sim, scan_id = _setup_table(rig, monkeypatch, scenario)
    if scenario == "drift":
        sim.shift = 16
    assert rig.post("plan", scan_id=scan_id).status_code == 200
    state = rig.wait()
    assert 97 not in rig.sim.history
    if scenario == "drift":
        assert state["phase"] == "error" and not state["plan_id"]
        return
    assert state["phase"] == "ready" and 0 < state["expires_in_ms"] <= 60000, state["message"]
    if scenario == "occluded_after_plan":
        sim.scenario = "occluded"
    result = rig.start(state["plan_id"])
    if scenario == "normal":
        assert result["phase"] == "completed" and result["drop_corrections"], (
            result["step"],
            result["message"],
        )
        assert math.dist(sim.drop, sim.tray) <= 2.5
    elif scenario == "slip":
        assert result["phase"] == "error" and result["step"] == "松爪前复核", (
            result["step"],
            result["message"],
        )
        assert rig.sim.step("STEP 0")["pos"][5] == sim.cfg["close_tick"]
    else:
        assert result["phase"] == "error" and 97 not in rig.sim.history
    assert rig.post("start", plan_id=state["plan_id"], confirmed=True).status_code == 409


def test_repeat_random_layout(offline):
    api, _ = offline
    req = {"config": template(), "color": "white", "scenario": "random", "seed": 20261122}
    response = api.post("simulate", json=req).json()
    replay = TableSimulation(template(), "white", "random", 20261122)
    result = response["simulation"]
    assert response["phase"] == "completed", response["message"]
    assert result["seed"] == 20261122
    np.testing.assert_array_equal(replay.pick, result["pick_xy"])
    np.testing.assert_array_equal(replay.tray, result["tray_xy"])
    assert not np.allclose(replay.pick, [145, 115])


def test_second_view_uses_separate_tag_heights_and_stone_offset():
    cfg = template()
    sim = TableSimulation(cfg)
    wrist = sim.render_wrist()
    # Tool and plate tags sit above the board at different heights.
    raw = np.full_like(wrist, 185)
    board = {"rvec": [math.pi, 0, 0], "tvec": [-100.0, 0, 650.0]}
    ar = cv2.aruco
    dictionary = ar.getPredefinedDictionary(ar.DICT_4X4_50)

    def stick(mark, x, y, z):
        tile = ar.generateImageMarker(dictionary, mark, 40)
        raw[y : y + 40, x : x + 40] = tile[:, :, None]
        return [100.0, 0.0] + np.array([x + 19.5 - 320, 240 - y - 19.5]) * (650 - z) / 465

    tool = stick(10, 255, 275, 120.0)
    plate = stick(11, 355, 275, 12.0)
    cfg["table"]["release"]["external"] = {
        "tool_id": 10,
        "tray_id": 11,
        "tool_z_hover": 160.0,
        "tool_z_lower": 120.0,
        "tray_z": 12.0,
        "tool_offset": (plate - tool - [3.0, -2.0]).tolist(),
        "tray_offset": [0, 0],
    }
    validate_open(cfg)
    scene = {"stone": {"color": "green", "radius_mm": 9}, "tray": {"xy": plate.tolist(), "radius_mm": 35}}

    def measure(img):
        return measure_release(img, cfg, scene, 0, "lower", raw=raw, board=board)

    assert measure(wrist)["source"] == "front"
    np.testing.assert_allclose(measure(wrist)["delta"], [3, -2], atol=0.001)
    np.testing.assert_allclose(measure(np.roll(wrist, 5, axis=1))["delta"], [2, -2], atol=0.001)
    raw[275:315, 255:295] = 185
    with pytest.raises(ValueError, match="标记缺失"):
        measure(wrist)


def test_wrong_inner_diameter_blocks_release():
    cfg = template()
    sim = TableSimulation(cfg)
    sim.result["step"] = "松爪前复核"
    sim.planner = SimpleNamespace(tcp=lambda q: sim.tray - sim.sag())
    frame = sim.render_wrist()
    scene = {"stone": {"color": "green", "radius_mm": 9}, "tray": {"xy": sim.tray.tolist(), "radius_mm": 35}}
    cfg["table"]["inner_radius_mm"] = 22
    with pytest.raises(ValueError, match="盘沿"):
        measure_release(frame, cfg, scene, 0, "lower")


def test_changed_calibration_cannot_be_restored_to_reuse_ticket(rig, monkeypatch):  # noqa: F811
    _, scan_id = _setup_table(rig, monkeypatch, "normal")
    assert rig.post("plan", scan_id=scan_id).status_code == 200
    state = rig.wait()
    ticket = state["plan_id"]
    assert ticket
    rig.hw.front_cam = 92
    assert rig.post("start", plan_id=ticket, confirmed=True).status_code == 409
    rig.hw.front_cam = 90
    assert rig.post("start", plan_id=ticket, confirmed=True).status_code == 409
    assert not rig.task.status()["plan_id"] and 97 not in rig.sim.history


@pytest.mark.parametrize("fault", ["extra_stone", "edge", "lost_wrist"])
def test_scene_faults_keep_operator_informed(fault):
    sim = TableSimulation(template())
    move = sim.sort_segment

    def change(*args):
        move(*args)
        step = sim.result["step"]
        if step == "提起核验" and fault == "extra_stone":
            sim.grasped = False
        if step == "下降至释放高度" and fault == "lost_wrist":
            sim.wrist.stopped.set()
        if step == "松爪" and fault == "edge":
            sim.drop = sim.tray + np.array([34.0, 0.0])

    sim.sort_segment = change
    data = sim.run()
    assert data["phase"] == "error"
    if fault == "edge":
        assert sim.release_count == 1 and data["step"] == "复核落点"
    else:
        assert sim.release_count == 0
