"""Phase-specific evidence and failure injection. Only virtual cameras and servo transport."""

from __future__ import annotations

import math

import numpy as np
import pytest

from studio.backend.color_task import route
from studio.backend.table_config import template
from studio.backend.table_evidence import check_pick_view, require_clear_view, require_empty_jaws
from studio.backend.table_sim import TableSimulation
from tests.robots.test_nexarm_color_joint import rig  # noqa: F401
from tests.robots.test_nexarm_corner_joint import _plan
from tests.robots.test_nexarm_open_table import offline  # noqa: F401

pytestmark = pytest.mark.base


@pytest.mark.parametrize("scenario", ["loaded", "sticky", "rim", "outside", "covered"])
def test_new_scenarios_in_gateway(offline, scenario):  # noqa: F811
    api, sorter = offline
    body = {"config": template("corner"), "scenario": scenario, "color": "green"}
    before = sorter.status()
    res = api.post("simulate", json=body)
    assert res.status_code == 200
    data = res.json()
    assert sorter.status() == before and not sorter.path.exists()
    assert data["simulation"]["release_count"] == 1
    assert not data["plan_id"] and not data["scan_id"]
    proof = data["verification"]
    assert proof["jaw_open"] and proof["empty_frames"] == 0
    assert not data["possible_load"]
    if scenario == "loaded":
        assert data["phase"] == "completed", data["message"]
        assert proof["cleared"] and proof["tray_frames"] == 2
    else:
        assert data["phase"] == "error" and "人工复核" in data["message"]
        assert proof["tray_frames"] == 0 and data["step"] == "复核落点"


@pytest.mark.parametrize("scenario", ["sticky", "loaded", "covered"])
def test_release_position_is_latched_in_firmware_simulator(rig, monkeypatch, scenario):  # noqa: F811
    sim, plan = _plan(rig, monkeypatch, template("corner"))
    assert plan["phase"] == "ready", plan["message"]
    sim.scenario = scenario
    result = rig.start(plan["plan_id"])
    assert sim.release_count == 1
    assert not result["plan_id"]
    proof = result["verification"]
    assert proof["jaw_open"] and proof["empty_frames"] == 0
    assert not result["possible_load"]
    assert math.dist(sim.planner.tcp(sim.q)[:2], sim.tray) > 90
    if scenario == "sticky":
        assert sim.grasped and sim.drop is None
        # An open command permits withdrawal. A missing tray change still fails delivery.
        assert result["phase"] == "error" and result["step"] == "复核落点"
        assert proof["tray_frames"] == 0
    else:
        assert not sim.grasped and math.dist(sim.drop, sim.tray) < 2.5
        assert result["phase"] == ("completed" if scenario == "loaded" else "error")
    count = rig.sim.history.count(97)
    assert rig.post("start", plan_id=plan["plan_id"], confirmed=True).status_code == 409
    assert rig.sim.history.count(97) == count


@pytest.mark.parametrize("fault", ["sticky_after_lift", "stale_second", "moved", "stop", "source", "wrist"])
def test_late_failures_never_approve_delivery(fault):
    sim = TableSimulation(template(), scenario="loaded")
    move = sim.sort_segment
    sent = []
    observations = []

    def intercept(*args):
        sent.append(sim.result["step"])
        move(*args)
        if sent[-1] == "垂直撤离" and fault == "sticky_after_lift":
            sim.grasped = True
            sim.drop = None
            sim.scenario = "sticky"
        if sent[-1] == "垂直撤离" and fault == "stop":
            sim.cancel.set()

    def front():
        if sim.result["step"] == "复核落点":
            # Each independent delivery observation now takes several exposures.
            completed = sim.result["verification"]["tray_frames"]
            if completed == 1 and completed not in observations:
                if fault == "moved":
                    sim.drop += [7, 0]
                if fault == "stale_second":
                    sim.front.stopped.set()
            if completed not in observations:
                observations.append(completed)
        if sim.result["step"] == "带载视觉纠偏" and fault == "source":
            sim.grasped = False
        return sim.render_front()

    def wrist():
        assert sim.release_count == 0, "The overhead tray check must not take post-release wrist frames."
        if sim.result["step"] == "夹爪视觉纠偏" and fault == "wrist":
            return np.full((480, 640, 3), 100, dtype=np.uint8)
        return sim.render_wrist()

    sim.sort_segment = intercept
    sim.front.render, sim.wrist.render = front, wrist
    data = sim.run()
    assert data["phase"] == "error", data["message"]
    if fault in {"source", "wrist"}:
        assert sim.release_count == 0 and "松爪" not in sent
        assert ("下降抓取" in sent) == (fault == "source")
    else:
        assert sim.release_count == 1 and not data["possible_load"]
        if fault == "stop":
            assert sent[-1] == "垂直撤离" and "移出盘面" not in sent
            assert sim.cancel.is_set() and "停止" in data["message"]
        elif fault == "sticky_after_lift":
            assert sent[-1] == "移出盘面" and data["step"] == "复核落点"
            assert data["verification"]["tray_frames"] == 0 and "人工复核" in data["message"]
        else:
            assert "人工复核" in data["message"]
            assert observations == [0, 1] and data["verification"]["tray_frames"] == 1


def test_overhead_exception_is_local_and_requires_unique_evidence():
    table = template()["table"]
    board = {"camera_mm": [100, 0, 650]}
    original = {"xy": [150, 110], "radius_mm": 9, "color": "green"}
    missing = {"items": [], "stone": None, "reason": "missing", "stone_missing": True}
    check_pick_view(missing, original, [150, 110, 60], board, table, lifted=False)
    with pytest.raises(ValueError, match="投影"):
        check_pick_view(missing, original, [180, 45, 60], board, table, lifted=False)
    with pytest.raises(ValueError, match="遮挡"):
        check_pick_view(
            dict(missing, stone_missing=False, reason="遮挡"), original, [150, 110, 60], board, table, lifted=False
        )
    wrong = dict(original, kind="stone", xy=[80, 113], outer_radius_mm=9)
    with pytest.raises(ValueError, match="夹持位置"):
        check_pick_view(dict(stone=wrong, items=[wrong]), original, [150, 110, 80], board, table, lifted=True)


def test_clearance_checks_camera_projection_as_well_as_tcp():
    cfg = template()
    tray = {"xy": [130, -100], "outer_radius_mm": 45}
    target, grip, vertical = route(cfg, [130, 120], tray["xy"])["移出盘面"]
    assert grip == cfg["open_tick"] and vertical and target[2] == cfg["transit_z"]
    require_clear_view(target, {"camera_mm": [100, 0, 650]}, cfg["table"], tray)
    with pytest.raises(ValueError, match="投影"):
        require_clear_view(target, {"camera_mm": [130, 350, 450]}, cfg["table"], tray)


@pytest.mark.parametrize("value", [0, 255])
def test_dark_or_clipped_wrist_box_is_not_empty_evidence(value):
    sim = TableSimulation(template())
    image = sim.render_wrist()
    x, y, w, h = sim.cfg["wrist"]["hold_box"]
    image[y : y + h, x : x + w] = value
    with pytest.raises(ValueError, match="过暗或过曝"):
        require_empty_jaws(image, sim.cfg, sim.color)
