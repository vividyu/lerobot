"""Order estimates are disposable and do not alter the survey, round, planner or cameras."""

import json
import math
from copy import deepcopy
from itertools import pairwise, permutations

import numpy as np
import pytest

from studio.backend import color_vision, fixed_vision, grasp_angles, table_vision
from studio.backend.color_planner import ColorPlanner
from studio.backend.sort_round import SortRound, plan_order
from studio.backend.table_config import template
from studio.backend.table_sim import TableSimulation

pytestmark = pytest.mark.base


def _scene():
    cfg = template("r1")
    batch = SortRound(cfg, ["brown", "green", "red"])
    scene = {
        "slots": [{**s, "state": "empty"} for s in cfg["table"]["destinations"]],
        "items": [
            {"kind": "stone", "color": color, "xy": xy, "radius_mm": radius, "outer_radius_mm": radius}
            for color, xy, radius in (
                ("green", [140, -80], 10),
                ("red", [199, -80], 18),
                ("brown", [220, -175], 18),
            )
        ],
    }
    return cfg, batch, scene


def test_take_the_blocker_first_and_reassess_after_each_hypothetical_success():
    cfg, batch, scene = _scene()
    before = deepcopy((batch.items, scene, cfg))
    result = plan_order(batch.items, scene, cfg)
    assert {tuple(p["order"]) for p in result["alternatives"]} == set(permutations([1, 2, 3]))
    # Brown has the most space. Only taking red frees a second pickup.
    assert result["order"][0] == 2 and result["steps"][0]["unlocked"] == [1]
    assert result["feasible_count"] == 3
    alternative = next(a for a in result["alternatives"] if a["order"] == [1, 2, 3])
    assert alternative["feasible_count"] == 2 and not alternative["steps"][0]["feasible"]
    assert (batch.items, scene, cfg) == before
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("state", ["unknown", "occupied", "missing", "unverified"])
def test_a_failed_step_never_removes_a_real_obstacle(state):
    cfg, batch, scene = _scene()
    if state == "missing":
        scene["slots"].pop(1)
    elif state == "unverified":
        scene["items"][1]["unverified"] = True
    else:
        scene["slots"][1]["state"] = state
    result = plan_order(batch.items, scene, cfg)
    assert result["order"][0] == 3
    assert all(a["feasible_count"] == 1 for a in result["alternatives"])
    assert not any(step["unlocked"] for step in result["steps"])
    # Newly observed clear space, not a cached list, determines the next recommendation.
    scene["items"].pop(1)
    assert plan_order(batch.items[:2], scene, cfg)["order"] == [1, 2]


def test_path_length_breaks_ties_without_round_or_scene_mutation():
    cfg, batch, scene = _scene()
    scene["items"][1]["xy"] = [230, -80]
    start = [234, -83]
    result = plan_order(batch.items, scene, cfg, start_xy=start)
    assert result["feasible_count"] == 3
    for option in result["alternatives"]:
        path = [start]
        for number in option["order"]:
            pick, drop = scene["items"][number - 1]["xy"], scene["slots"][number - 1]["xy"]
            # The actual R1 open-claw retreat retraces 115 mm of the transport leg.
            exit_xy = drop + np.subtract(pick, drop) * (115 / math.dist(pick, drop))
            path.extend([pick, drop, exit_xy])
        assert option["distance_mm"] == round(sum(math.dist(a, b) for a, b in pairwise(path)), 1)
    assert result["distance_mm"] == min(a["distance_mm"] for a in result["alternatives"])
    assert not plan_order([], scene, cfg)["order"]
    assert plan_order(batch.items, scene, template("corner"))["order"] == [1, 2, 3]


def _arm(cfg):
    sim = TableSimulation(cfg)
    return ColorPlanner(sim.cal, sim.limits, None, cfg)


def _axis(arm, xy):
    q = arm._ik(np.array([*xy, arm.cfg["pick_z"]]), math.pi / 2, arm.roll, arm.cfg["open_tick"], 0)
    direction = grasp_angles.closing_axis(arm, q)
    return direction if direction[1] <= 0 else -direction


def _shape(xy, axis, left, right, depth):
    points = np.array([[-left, -depth], [right, -depth], [right, depth], [-left, depth]])
    outline = points @ np.array([axis, [-axis[1], axis[0]]])
    return {
        "kind": "stone",
        "xy": list(map(float, xy)),
        "outline_mm": (outline + xy).tolist(),
        "radius_mm": min(depth, left, right),
        "outer_radius_mm": math.hypot(max(left, right), depth),
    }


def test_shifted_grasp_or_verified_roll_changes_the_estimate_without_moving():
    cfg, batch, scene = _scene()
    arm = _arm(cfg)
    xy = [185.0, -120.0]
    # At the fixed opening an edge 23 mm off-centre leaves no room for
    # the survey uncertainty. A balanced offset or another roll can fit.
    stone = _shape(xy, _axis(arm, xy), 14, 23, 10)
    scene["items"] = [{**stone, "color": "green"}]
    pending = batch.items[:1]
    assert not plan_order(pending, scene, cfg, planner=arm)["feasible_count"]
    adaptive = {**cfg, "adaptive_pick": True}
    plan = plan_order(pending, scene, adaptive, planner=arm)
    json.dumps(plan, allow_nan=False)
    assert plan["feasible_count"] == 1 and 0 < math.hypot(*plan["steps"][0]["offset_mm"]) <= 3
    profile = {"roll_tick": 1365, "verified": True, "hold_box": cfg["wrist"]["hold_box"]}
    plan = plan_order(pending, scene, {**cfg, "grasp_profiles": [profile]}, planner=arm)
    assert plan["steps"][0]["rolls"] == [1365]
    assert arm.cfg == cfg and arm.roll == cfg["roll_tick"] and arm.world is None


def test_neighbor_silhouette_orientation_changes_jaw_space_at_equal_outer_radius():
    cfg, batch, scene = _scene()
    cfg["adaptive_pick"] = True
    arm = _arm(cfg)
    xy = [185.0, -104.0]
    axis = _axis(arm, xy)
    target = {**_shape(xy, axis, 12, 12, 8), "color": "green"}
    gaps = []
    for span, depth in [(16, 7), (7, 16)]:
        neighbor = _shape(xy + 80 * axis, axis, span, span, depth)
        # A validated R1 outline uses its observed enclosing radius. A
        # conflicting radius must fall back to the same cylinder as MuJoCo.
        neighbor["radius_mm"] = neighbor["outer_radius_mm"]
        scene["items"] = [target, {**neighbor, "color": "red"}]
        plan = plan_order(batch.items[:1], scene, cfg, planner=arm)
        assert plan["feasible_count"] == 1
        gaps.append(plan["steps"][0]["gap_mm"])
    assert gaps[1] - gaps[0] == pytest.approx(9, abs=0.1)


def test_actual_rectified_r1_scene_keeps_its_scan_and_only_ranks_remaining_colors():
    cfg, batch, _ = _scene()
    sim = TableSimulation(cfg)
    sim.set_stones([("green", [140.3, -80]), ("red", [230.3, -80]), ("brown", [185.3, -175])])
    image, runtime, *_ = table_vision.prepare_front(sim.render_front(), cfg)
    scene = color_vision.scan(image, runtime, "green")
    scene["slots"] = fixed_vision.observed_slots(image, runtime)
    original = deepcopy(scene)
    plan = plan_order(batch.items[1:], scene, cfg, planner=_arm(cfg))
    assert len(plan["alternatives"]) == 2 and set(plan["order"]) == {2, 3}
    assert plan["feasible_count"] == 2 and all(s["rolls"] for s in plan["steps"])
    assert scene == original and not sim.writes
    json.dumps(plan, allow_nan=False)


@pytest.mark.parametrize("start", [[0, math.nan], [math.inf, 0], [0]])
def test_invalid_start_never_leaks_a_nonfinite_distance(start):
    cfg, batch, scene = _scene()
    with pytest.raises(ValueError, match="起点"):
        plan_order(batch.items, scene, cfg, start_xy=start)
