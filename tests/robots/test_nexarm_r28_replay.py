"""Replay the R1 encoder samples from report 28, including shoulder settling."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from studio.backend.color_planner import ColorPlanner

pytestmark = pytest.mark.base


@pytest.fixture
def release() -> tuple[ColorPlanner, dict, dict]:
    path = Path(__file__).parents[1] / "fixtures/nexarm/release_28.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    model = data["model"]
    cfg = model["config"]
    arm = ColorPlanner(data["cal"], data["limits"], None, cfg)
    pick = arm.tcp(data["measured"]["合爪"])[:2]
    radius = cfg["table"]["stone_radius_mm"]
    scene = {
        "stone": {
            "kind": "stone",
            "color": "green",
            "xy": pick,
            "source_xy": pick,
            "grasp_z_mm": model["grasp_z_mm"],
            "radius_mm": radius,
            "carry_offset_mm": model["stone_shape_mm"][0] - radius,
        },
        "items": [],
        "destination": {
            "kind": "fixed",
            "xy": cfg["table"]["fixed_drop"]["xy"],
            "outer_radius_mm": model["stone_shape_mm"][1],
        },
    }
    arm.set_scene(scene)
    arm.contact = data["contact"]
    return arm, scene, data


def test_r28_replay_open_and_vertical_exit(release):
    arm, scene, data = release
    actual, start = data["measured"], data["retreat_start"]
    arm.world.carry(True)
    gap, a, b = arm.world.clearance(start, ignore_arm_self=True)
    assert [a, b] == data["prior_pair"]
    assert gap * 1000 == pytest.approx(data["prior_gap_mm"], abs=0.001)
    assert gap * 1000 < data["model"]["margin_mm"]

    arm.segment(actual["下降至释放高度"], None, arm.cfg["open_tick"], step="松爪")
    assert arm.world._mode == 2  # The command alone cannot clear the load.
    arm.check(actual["松爪"])
    arm.check(start)
    arm.opened_at_drop(scene, actual["松爪"])
    assert arm.contact is None and arm.world._mode == 0
    assert scene["released_xy"] == arm.tcp(actual["松爪"])[:2]
    place = scene["destination"]["xy"]
    frames = arm.segment(
        start, [*place, arm.cfg["transit_z"]], arm.cfg["open_tick"], vertical=True, step="垂直撤离",
    )
    assert frames[0] == start and start[1] == actual["松爪"][1] - 2
    assert arm.tcp(frames[-1])[2] == pytest.approx(arm.cfg["transit_z"], abs=0.5)
    assert [leg["kind"] for leg in arm.last_legs] == ["vertical"]
    assert arm.last_legs[0]["from_xyz"] == arm.tcp(start)
    assert arm.world._mode == 0 and arm.world.release_tray == 1
    assert len(arm.world.shape[2]) == 1  # Stationary stone is still a collision object.
    for pose in frames:
        assert arm.world.clearance(pose, ignore_arm_self=True)[0] * 1000 > data["model"]["margin_mm"]


@pytest.mark.parametrize("step,loaded,allowed", [
    ("松爪", True, {"夹持物"}),
    ("垂直撤离", False, {"left_jaw_link", "right_jaw_link"}),
])
def test_r28_rim_exception_is_local_and_reversible(release, step, loaded, allowed):
    arm, _, data = release
    world = arm.world

    def pairs():
        return {(world.names[i], world.names[j]) for i, j in zip(world.a, world.b, strict=True)}

    world.carry(loaded)
    original = pairs()
    arm.select_payload(step, loaded)
    removed = original - pairs()
    assert {moving for _, moving in removed} == allowed
    assert all(fixed.startswith("实体盘 1 盘壁 ") for fixed, _ in removed)
    assert any(fixed.startswith("实体盘 2 盘壁 ") for fixed, _ in pairs())
    assert any(fixed == "实体盘 1 盘底" for fixed, _ in pairs())
    world.clearance(data["retreat_start"], ignore_arm_self=True)
    arm.select_payload("下降至释放高度" if loaded else "移出落点", loaded)
    assert world.release_tray is None and pairs() == original
    if loaded:
        assert world.clearance(data["retreat_start"], ignore_arm_self=True)[0] * 1000 < 5
