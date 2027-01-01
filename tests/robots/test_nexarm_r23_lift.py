"""Replay the four R23 encoder samples, then simulate the remaining loaded route."""

from __future__ import annotations

import math

import numpy as np
import pytest

from studio.backend import r1_tray, table_config
from studio.backend.bus_manager import default_urdf_calibration, v1_joint_limits
from studio.backend.color_planner import ColorPlanner
from studio.backend.color_task import ColorCycle, preflight
from studio.backend.photo_planner import mj
from studio.backend.sort_paths import ClearanceError
from studio.backend.sort_round import for_color
from studio.backend.table_sim import TableSimulation

pytestmark = [pytest.mark.base, pytest.mark.skipif(mj is None, reason="MuJoCo not installed")]

# Recorded R23 before_close, closed, clearance_stop and settled. Keep this
# regression runnable in a standalone checkout without the parent review archive.
_OPEN = [1296, 1659, 1623, 2267, 2047, 1199]
_CLOSED = [1295, 1659, 1623, 2267, 2047, 2147]
_STOP = [1296, 1668, 1624, 2288, 2047, 2147]
_SETTLED = [1296, 1675, 1624, 2295, 2046, 2147]


@pytest.fixture
def pickup() -> tuple[ColorPlanner, dict]:
    cfg = for_color(table_config.template("r1"), "red")
    cfg.update(collision_only_mode=True, place_z=34.0)
    cfg["table"].update(
        surveyed=True, contest_stones=True, contest_third="taupe", colored_trays=True, **r1_tray.CURVED_BOWL_PRESET
    )
    center = [130.60507420966073, -81.13312270915826]
    scene = {
        "stone": {
            "kind": "stone", "color": "red", "xy": center, "observed_xy": center, "radius_mm": 19.215500945004642,
        },
        "destination": {"kind": "fixed", "id": 2, "xy": [-63.7, -172.0], "outer_radius_mm": 40.0},
        "items": [], "tray": None, "reason": "",
    }
    planner = ColorPlanner(default_urdf_calibration(), v1_joint_limits({}), None, cfg)
    planner.set_scene(scene)
    for q in (_OPEN, _CLOSED):
        scene = planner.measured_pick(q, scene, require_open=q is _OPEN)
        planner.set_scene(scene)
    planner.contact = {"target": 2177, "actual": 2147, "hold": 2177, "contact_detected": False}
    return planner, scene


def test_r23_lift_feedback_and_simulated_delivery(pickup):
    p, scene = pickup
    cfg = p.cfg
    assert p.tcp(_CLOSED) == [128.8, -81.3, 5.4]
    assert math.dist(p.tcp(_STOP)[:2], p.tcp(_CLOSED)[:2]) == pytest.approx(2.52982, abs=0.00001)
    p.world.carry(True)
    with pytest.raises(ClearanceError, match="夹持物.*底板右侧"):
        p.check(_STOP)
    assert p.risk["distance_mm"] == pytest.approx(0.407, abs=0.001)
    assert p.margin_mm == 5

    # Model a stone fitting the observed gap. The field record showed weak
    # resistance, so only the simulator can establish capture and containment.
    sim = TableSimulation(cfg, "red")
    sim.planner = p
    sim.set_stones([("red", scene["stone"]["observed_xy"])])
    sim.contact_tick = _CLOSED[5]
    sim.width_mm = (cfg["close_tick"] - sim.contact_tick) * 2 * p.jaw_step * 1000
    assert sim.fixed_feedback("合爪", [*_CLOSED[:5], p.contact["hold"]]) == _CLOSED
    assert sim.grasped
    task = ColorCycle(
        sim, p, cfg, scene, "red", sim.cancel, lambda **values: sim.result.update(values),
        lambda: None, sim.front, sim.wrist,
    )
    task._last_contact_detected = p.contact["contact_detected"]
    p.segment(_CLOSED, [*p.tcp(_CLOSED)[:2], cfg["transit_z"]], p.closed, vertical=True, step="提起核验")
    for q in (_STOP, _SETTLED):
        assert p.world.lifting
        p.check(q)
        p._sweep(np.asarray(sim.q), np.asarray(q))
        sim.q = q.copy()

    # Last measured pose. Plan and execute the rest on the virtual bus.
    raised = task.proof_lift(sim.sort_read())
    assert not p.world.lifting and p.tcp(raised)[2] == pytest.approx(80, abs=0.3)
    preflight(p, cfg, raised, task.scene, task.guard, "搬运至 B 点")
    arrival = task.move("搬运至 B 点")
    assert not p.world.lifting
    p.check_release_target(p.tcp(arrival)[:2], task.scene)
    preflight(p, cfg, arrival, task.scene, task.guard, "下降至释放高度")
    place = task._ensure_release_pose(task.move("下降至释放高度"))
    x, y, z = p.tcp(place)
    p.check_release_target([x, y], task.scene, release_z=z)
    task.move("松爪")
    task.verify_fixed_delivery(scene["stone"])
    assert sim.release_count == 1
    event, = sim.release_events
    assert event["detached"] and event["slot_id"] == 2 and event["independent_contained"]
    assert event["independent_rim_clearance_mm"] > 5
    assert event["radial_offset_mm"] == pytest.approx(5.385, abs=0.1)
    assert p.tcp(sim.q)[2] == pytest.approx(80, abs=0.3)


@pytest.mark.parametrize("step,z", [("试提核验", 26), ("提起核验", 80)])
def test_lift_entry_and_feedback_share_the_support_bounds(pickup, step, z):
    p, _ = pickup
    inside = [_CLOSED[0] + 48, *_CLOSED[1:]]
    outside = [_CLOSED[0] + 49, *_CLOSED[1:]]
    target = [*p.tcp(_CLOSED)[:2], z]
    assert math.dist(p.tcp(inside)[:2], target[:2]) < 15 < math.dist(p.tcp(outside)[:2], target[:2])
    path = p.segment(inside, target, p.closed, vertical=True, step=step)
    assert p.world.lifting
    p.check(inside)
    with pytest.raises(ClearanceError, match="夹持物.*底板"):
        p.check(outside)
    # Crossing 15 mm restores the support pair. A clear pose at height is valid.
    p.check([path[-1][0] + 10, *path[-1][1:]])
    low = [_CLOSED[0], _CLOSED[1] - 17, *_CLOSED[2:]]
    assert p.tcp(low)[2] < p.world.grasp_z - 5
    with pytest.raises(ClearanceError, match="夹持物.*底板"):
        p.check(low)
    with pytest.raises(ClearanceError, match="夹持物.*底板"):
        p.segment(outside, target, p.closed, vertical=True, step=step)
    with pytest.raises(ClearanceError, match="夹持物.*底板"):
        p.segment(_STOP, [-63.7, -172.0, 80], p.closed, step="搬运至 B 点")


def test_lift_keeps_limits_fingers_and_rigid_obstacles(pickup):
    p, scene = pickup
    p.step = "提起核验"
    p.world.carry(True, lifting=True)
    with pytest.raises(ValueError, match="J1"):
        p.check([0, *_STOP[1:]])
    with pytest.raises(ClearanceError, match="jaw_link.*底板"):
        p.check([_CLOSED[0], _CLOSED[1] - 14, *_CLOSED[2:]])
    scene["items"].append({
        "kind": "stone", "color": "obstacle", "obstacle": True, "clipped": False, "unverified": True,
        "xy": [170, -81], "radius_mm": 14.15, "outer_radius_mm": 14.15, "observed_radius_mm": 14.15,
        "outline_mm": [[160, -91], [180, -91], [180, -71], [160, -71]], "height_mm": 20,
    })
    p.set_scene(scene)
    p.world.carry(True, lifting=True)
    with pytest.raises(ClearanceError, match="夹持物.*邻近物体"):
        p.check(_STOP)
    assert 0 < p.risk["distance_mm"] < 5
