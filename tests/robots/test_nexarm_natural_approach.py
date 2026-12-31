"""R1 approach from the measured post-return pose, without a camera or bus."""

from __future__ import annotations

import math

import numpy as np
import pytest

from studio.backend import photo_planner, table_config
from studio.backend.bus_manager import default_urdf_calibration, v1_joint_limits
from studio.backend.color_planner import FPS, ColorPlanner
from studio.backend.photo_pose import MOTION_LIMITS
from studio.backend.sort_paths import ClearanceError

pytestmark = [pytest.mark.base, pytest.mark.skipif(photo_planner.mj is None, reason="MuJoCo not installed")]

HIGH = [972, 3047, 1228, 2084, 2046, 1199]
# Review 13, 2026-12-31. The starting ticks here are the actual post-open
# readback, not the nominal high target. Reproduce without the local logs.
R13_OPEN = [970, 3047, 1196, 2076, 2046, 1198]
R13_PICK = [229.87830113836435, -176.9939577039275]


def _planner(pick: list[float], *, obstacle: bool = False, bracket: list[float] | None = None) -> ColorPlanner:
    cfg = table_config.r1_template()
    cfg["collision_only_mode"] = True
    table = cfg["table"]
    table["surveyed"] = True
    if obstacle:
        # A suspended bracket blocks the air above an otherwise valid footprint.
        table["obstacles"] = [[pick[0] - 5, pick[1] - 5, 50, pick[0] + 5, pick[1] + 5, 220]]
    if bracket:
        table["obstacles"] = [bracket]
    planner = ColorPlanner(default_urdf_calibration(), v1_joint_limits({}), None, cfg)
    planner.set_scene({
        "stone": {"xy": pick, "radius_mm": table["stone_radius_mm"]},
        "destination": {"kind": "fixed", "xy": table["fixed_drop"]["xy"], "outer_radius_mm": 40.0},
        "tray": None, "items": [], "reason": "",
    })
    return planner


@pytest.mark.parametrize("pick", [[162.0, -99.0], [230.0, -177.0]])
def test_high_return_to_stone_turns_in_transit(pick: list[float], monkeypatch: pytest.MonkeyPatch) -> None:
    p = _planner(pick)
    motion = photo_planner.plan_motion
    calls = []

    def plan(world, start, target, *args, **kwargs):
        calls.append((world, start, target, kwargs))
        return motion(world, start, target, *args, **kwargs)

    monkeypatch.setattr(photo_planner, "plan_motion", plan)
    high = p.cfg["transit_z"]
    frames = p.segment(HIGH.copy(), [*pick, high], p.cfg["open_tick"], step="接近玉石")
    turn, level = p.last_legs
    assert (turn["kind"], level["kind"]) == ("orient", "level")
    assert turn["end"] == level["start"]
    (call,) = calls
    assert call[:2] == (p.world, HIGH)
    # The handover now includes the start of the level stroke. It remains on
    # that stroke and must report the actual rounded join, not the old stop.
    assert math.dist(p.tcp(call[2])[:2], pick) >= math.dist(turn["to_xyz"][:2], pick)
    assert turn["to_ticks"] == level["from_ticks"] == frames[turn["end"]]
    assert not call[3]["allow_initial_lift"]
    path = np.array([p.tcp(frame) for frame in frames])
    # A pure base-side turn would not make any progress towards the pick area.
    middle = turn["end"] // 2
    assert math.dist(path[middle, :2], pick) < 0.8 * math.dist(path[0, :2], pick)
    assert not p.can_traverse(frames[middle])
    assert path[:, 2].min() >= high - 1
    xy = path[turn["end"], :2]
    low, top = np.asarray(p.table["pick_bounds"]).reshape(2, 2)
    assert np.all((low <= xy) & (xy <= top))
    assert 1 < math.dist(xy, pick) <= 36
    assert all(frame[5] == HIGH[5] for frame in frames[: turn["end"] + 1])
    assert np.ptp(path[level["start"] :, 2]) < 1
    assert all(abs(math.degrees(sum(p._angles(f)[1:4])) - 90) < 1 for f in frames[level["start"] :])
    assert math.dist(path[-1], [*pick, high]) < 1
    assert np.abs(np.diff(frames, axis=0)).max() <= math.ceil(MOTION_LIMITS["speed"] / FPS) + 1
    assert p.min_mm > MOTION_LIMITS["margin_mm"]


@pytest.mark.parametrize("pick", [R13_PICK, [161.66, -99.51]])
def test_measured_handover_has_no_elbow_arch_or_dwell(pick: list[float]) -> None:
    p = _planner(pick)
    frames = p.segment(R13_OPEN.copy(), [*pick, 80], p.cfg["open_tick"], step="接近玉石")
    path = np.array([p.tcp(q) for q in frames])
    turn, level = p.last_legs
    join = turn["end"]
    assert frames[0] == R13_OPEN
    assert path[:, 2].max() <= path[0, 2] + 1.0
    assert path[:, 2].min() >= 79.0
    assert math.dist(path[-1], [*pick, 80]) < 1
    assert level["start"] == join and level["end"] == len(frames) - 1
    v = np.diff(frames, axis=0)
    assert np.max(np.abs(v)) <= MOTION_LIMITS["speed"] / FPS + 1
    assert np.max(np.abs(np.diff(v, axis=0))) <= MOTION_LIMITS["acceleration"] / FPS**2 + 2
    # A pair of independent stop ramps used to command unchanged joints for
    # about half a second. Even the slowest step now advances in that window.
    assert np.all(np.any(v[join - 10:join + 5, :4], axis=1))
    assert np.all(v[:join, 5] == 0)
    assert abs(v[join, 5]) <= 1
    assert p.min_mm > MOTION_LIMITS["margin_mm"]


def test_new_curve_blocked_uses_original_checked_route() -> None:
    free = _planner(R13_PICK)
    target = [*R13_PICK, 80]
    path = free.segment(R13_OPEN.copy(), target, free.cfg["open_tick"], step="接近玉石")
    # A small bracket in front of the mount blocks just the lower left
    # fingertip arc. No endpoint or old high path touches this bracket.
    p = _planner(R13_PICK, bracket=[16.1, 37.3, 0, 22.1, 43.3, 196.1])
    gap, first, second = min(p.world.clearance(q, ignore_arm_self=True) for q in path)
    assert gap * 1000 < MOTION_LIMITS["margin_mm"]
    assert "固定障碍物" in (first + second)
    clear = p.segment(R13_OPEN.copy(), target, p.cfg["open_tick"], step="接近玉石")
    assert len(clear) > len(path)
    assert clear[-1] == path[-1]
    assert p.last_legs[-1]["end"] == len(clear) - 1
    for a, b in zip(clear, clear[1:], strict=False):
        p.check(a)
        p._sweep(np.asarray(a), np.asarray(b))


def test_guard_loss_during_blend_sweep_never_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    p = _planner(R13_PICK)
    blend = p._blend_approach

    def interrupt() -> None:
        raise RuntimeError("急停")

    def cancel_at_blend(path):
        p.guard = interrupt
        return blend(path)

    monkeypatch.setattr(p, "_blend_approach", cancel_at_blend)
    with pytest.raises(RuntimeError, match="急停"):
        p.segment(R13_OPEN.copy(), [*R13_PICK, 80], p.cfg["open_tick"], step="接近玉石")
    assert not p._searching


def test_low_replan_with_tilt_lifts_before_translating() -> None:
    pick = [162.0, -99.0]
    p = _planner(pick)
    start = p._ik(np.array([192, -123, 53]), math.radians(87), p.roll, p.cfg["open_tick"], 0)
    high = p.cfg["transit_z"]
    frames = p.segment(start, [*pick, high], p.cfg["open_tick"], step="接近玉石", replan=True)
    lift = p.last_legs[0]
    assert frames[0] == start and lift["kind"] == "vertical"
    path = np.array([p.tcp(f) for f in frames])
    assert np.linalg.norm(path[: lift["end"] + 1, :2] - path[0, :2], axis=1).max() < 1
    assert path[lift["end"] :, 2].min() >= high - 1


def test_blocked_pick_never_returns_an_unchecked_approach() -> None:
    pick = [162.0, -99.0]
    p = _planner(pick, obstacle=True)
    with pytest.raises(ClearanceError, match="固定障碍物"):
        p.segment(HIGH.copy(), [*pick, p.cfg["transit_z"]], p.cfg["open_tick"], step="接近玉石")


def test_lost_control_during_turn_aborts_search(monkeypatch: pytest.MonkeyPatch) -> None:
    pick = [162.0, -99.0]
    p = _planner(pick)
    motion = photo_planner.plan_motion
    in_search = False

    def watch(*args, **kwargs):
        nonlocal in_search
        in_search = True
        return motion(*args, **kwargs)

    def guard() -> None:
        if in_search:
            raise RuntimeError("控制已失效")

    monkeypatch.setattr(photo_planner, "plan_motion", watch)
    p.guard = guard
    with pytest.raises(RuntimeError, match="控制已失效"):
        p.segment(HIGH.copy(), [*pick, p.cfg["transit_z"]], p.cfg["open_tick"], step="接近玉石")
    assert not p.last_legs
