"""Offline R1 tests for the actual rounded samples of the Cartesian planner."""

from __future__ import annotations

import math
from threading import Event

import numpy as np
import pytest

from studio.backend import r1_tray, table_config, table_reach, table_unfold
from studio.backend.bus_manager import (
    compute_tcp_pose,
    default_urdf_calibration,
    ticks_to_urdf_joints,
    v1_joint_limits,
)
from studio.backend.color_planner import ColorPlanner
from studio.backend.color_task import route
from studio.backend.photo_planner import mj
from studio.backend.photo_pose import MOTION_LIMITS
from studio.backend.sort_paths import ClearanceError

pytestmark = [pytest.mark.base, pytest.mark.skipif(mj is None, reason="MuJoCo not installed")]
HOME = [968, 3045, 1071, 2073, 2050, 2599]


def _r1(half_width: float = 0, height: float = 0) -> tuple[dict, list[float], list[float]]:
    cfg = table_config.r1_template()
    cfg.update(collision_only_mode=True, place_z=34.0)
    table = cfg["table"]
    table.update(surveyed=True, colored_trays=True, **r1_tray.CURVED_BOWL_PRESET)
    picks, places = table_reach.grid(cfg, 0)
    pick, place = picks[4], places[0]
    if height:
        x, y = [(a + b) / 2 for a, b in zip(pick, place, strict=True)]
        table["obstacles"] = [[x - 5, y - half_width, 0, x + 5, y + half_width, height]]
    return cfg, pick, place


def _loaded(cfg: dict, pick: list[float], place: list[float]) -> tuple[ColorPlanner, list[int]]:
    planner = ColorPlanner(default_urdf_calibration(), v1_joint_limits({}), None, cfg)
    table = cfg["table"]
    planner.set_scene({
        "stone": {"xy": pick, "radius_mm": table["stone_radius_mm"]},
        "destination": {
            "kind": "fixed", "id": 1, "xy": place,
            "radius_mm": table["inner_radius_mm"], "outer_radius_mm": table["tray_radius_mm"],
        },
        "tray": None, "items": [], "reason": "",
    })
    planner.contact = {"actual": 1850, "hold": 1850}
    planner.world.carry(True)
    start, end = (
        planner._ik(np.array([*xy, cfg["transit_z"]]), math.pi / 2, planner.roll, 1850, 0)
        for xy in (pick, place)
    )
    # All obstacle cases have valid endpoints. Only a complete swept path distinguishes them.
    planner.check(start)
    planner.check(end)
    return planner, start


def _checked_xyz(planner: ColorPlanner, frames: list[list[int]]) -> np.ndarray:
    """Verify every encoded frame, including the joins between pure Cartesian legs."""
    poses = [
        compute_tcp_pose(ticks_to_urdf_joints(ticks, planner.cal), tool_offset=planner.tool)
        for ticks in frames
    ]
    path = np.array([[pose[k] for k in ("x_mm", "y_mm", "z_mm")] for pose in poses])
    index = 0
    for leg in planner.last_legs:
        assert leg["start"] == index
        index = leg["end"]
        assert leg["from_ticks"] == frames[leg["start"]] and leg["to_ticks"] == frames[index]
        assert leg["sample_gap_mm"] >= MOTION_LIMITS["margin_mm"] and len(leg["nearest"]) == 2
        part = path[leg["start"] : index + 1]
        if leg["kind"] == "orient":
            assert leg["start"] == 0 and part[:, 2].min() >= planner.cfg["transit_z"] - 1
            assert abs(poses[index]["pitch_deg"] - 90) <= 1
            continue
        assert max(abs(p["pitch_deg"] - 90) for p in poses[leg["start"] : index + 1]) <= 1
        if leg["kind"] == "vertical":
            assert np.linalg.norm(part[:, :2] - part[0, :2], axis=1).max() <= 1.0
        else:
            assert leg["kind"] == "level"
            assert np.abs(part[:, 2] - part[0, 2]).max() <= 1.0
    assert index == len(frames) - 1
    assert planner.min_mm > MOTION_LIMITS["margin_mm"]
    return path


@pytest.mark.parametrize(
    "half_width,height,expected",
    [(0, 0, "direct"), (600, 75, "higher"), (6, 550, "around"), (600, 215, "blocked")],
)
def test_r1_loaded_transfer_constrains_every_sample(half_width: float, height: float, expected: str) -> None:
    cfg, pick, place = _r1(half_width, height)
    planner, start = _loaded(cfg, pick, place)

    def transfer() -> list[list[int]]:
        return planner.segment(start, [*place, cfg["transit_z"]], cfg["close_tick"], step="搬运至 B 点")

    if expected == "blocked":
        with pytest.raises(ClearanceError, match="固定障碍物"):
            transfer()
        return
    frames = transfer()
    assert frames[0] == start and all(q[5] == 1850 for q in frames)
    path = _checked_xyz(planner, frames)
    assert math.dist(path[-1, :2], place) < 1
    if expected == "higher":
        # The held stone hangs below the fingers, so checking the TCP alone is insufficient.
        crossing = np.abs(path[:, 0] - (place[0] + pick[0]) / 2) <= 5
        assert crossing.any() and path[crossing, 2].min() > height + cfg["pick_z"] + MOTION_LIMITS["margin_mm"]
        assert planner.last_legs[0]["kind"] == "vertical"
    else:
        assert np.abs(path[:, 2] - cfg["transit_z"]).max() <= 1.0
        midpoint = (np.array(place) + pick) / 2
        distance = np.linalg.norm(path[:, :2] - midpoint, axis=1).min()
        if expected == "around":
            assert distance > cfg["table"]["stone_radius_mm"]
        else:
            assert distance < 4


def test_map_reports_point_ik_separately_from_blocked_transfer(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg, pick, place = _r1(600, 215)
    monkeypatch.setattr(table_reach, "grid", lambda *_: ([pick], [place]))
    (row,) = table_reach.build_map(cfg, default_urdf_calibration(), v1_joint_limits({}), 0, Event())
    assert row["pick_ik_ok"] and row["release_ik_ok"]
    assert not row["ok"] and "完整路径未通过" in row["reason"] and "固定障碍物" in row["reason"]


def test_folded_map_requires_the_same_saved_home_as_sorting(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg, pick, place = _r1()
    cfg["table"]["start_ticks"] = HOME.copy()
    monkeypatch.setattr(table_reach, "grid", lambda *_: ([pick], [place]))
    cal, limits = default_urdf_calibration(), v1_joint_limits({})
    (missing,) = table_reach.build_map(cfg, cal, limits, 0, Event())
    assert not missing["ok"] and "待命位" in missing["reason"]
    (actual,) = table_reach.build_map(cfg, cal, limits, 0, Event(), home=HOME.copy())
    assert actual["ok"], actual


def test_edge_pick_uses_reachable_height_for_both_approach_and_loaded_lift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg, _, place = _r1()
    cfg["transit_z"] = 110
    pick = table_reach.grid(cfg, 0)[0][6]
    planner = ColorPlanner(default_urdf_calibration(), v1_joint_limits({}), None, cfg)
    with pytest.raises(ValueError, match="不可达"):
        planner._ik(np.array([*pick, 110]), math.pi / 2, planner.roll, cfg["open_tick"], 0)
    monkeypatch.setattr(table_reach, "grid", lambda *_: ([pick], [place]))
    segment = ColorPlanner.segment
    heights = {}

    def observe(self: ColorPlanner, start: list[int], xyz: list | None, grip: int, **kwargs) -> list[list[int]]:
        frames = segment(self, start, xyz, grip, **kwargs)
        step = kwargs.get("step")
        if step in ("接近玉石", "提起核验", "搬运至 B 点"):
            path = _checked_xyz(self, frames)
            heights[step] = path[-1, 2]
        return frames

    monkeypatch.setattr(ColorPlanner, "segment", observe)
    (row,) = table_reach.build_map(cfg, planner.cal, v1_joint_limits({}), 0, Event())
    assert row["ok"], row
    assert cfg["transit_z"] == 110
    assert 79 <= heights["接近玉石"] < 109
    assert 79 <= heights["提起核验"] < 109
    assert 79 <= heights["搬运至 B 点"]


def test_tilted_high_home_stages_before_travelling_to_the_pick() -> None:
    cfg, pick, place = _r1()
    planner, _ = _loaded(cfg, pick, place)
    planner.contact = None
    planner.world.carry(False)
    planner.home = HOME.copy()
    start = table_unfold.high_target(planner, cfg["open_tick"])
    frames = planner.segment(start, [*pick, cfg["transit_z"]], cfg["open_tick"], step="接近玉石")
    path = _checked_xyz(planner, frames)
    kinds = [leg["kind"] for leg in planner.last_legs]
    assert kinds[0] == "orient" and kinds[-1] == "level"
    assert math.dist(path[-1, :2], pick) < 1
    assert all(q[5] == cfg["open_tick"] for q in frames)


def test_map_probes_real_level_corrections_after_descent_and_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = table_config.template("rect")
    cfg["table"]["reserve_mm"] = 2
    pick, place = [145, 115], [135, -110]
    monkeypatch.setattr(table_reach, "grid", lambda *_: ([pick], [place]))
    segment = ColorPlanner.segment
    probes = []

    def observe(self: ColorPlanner, start: list[int], xyz: list | None, grip: int, **kwargs) -> list[list[int]]:
        frames = segment(self, start, xyz, grip, **kwargs)
        step = kwargs.get("step")
        if step in ("夹爪视觉纠偏", "带载视觉纠偏"):
            assert xyz[2] == self.tcp(start)[2]
            path = _checked_xyz(self, frames)
            assert math.dist(path[0, :2], path[-1, :2]) > 1
            probes.append(step)
        return frames

    monkeypatch.setattr(ColorPlanner, "segment", observe)
    (row,) = table_reach.build_map(cfg, default_urdf_calibration(), v1_joint_limits({}), 0, Event())
    assert row["ok"], row
    assert probes == ["夹爪视觉纠偏", "带载视觉纠偏"] * 4


def test_approach_and_repeated_vertical_legs_use_measured_xy() -> None:
    cfg, pick, place = _r1()
    planner, _ = _loaded(cfg, pick, place)
    planner.contact = None
    planner.world.carry(False)
    current = cfg["table"]["start_ticks"]
    for step, (xyz, grip, vertical) in route(cfg, pick, place).items():
        if step == "合爪":
            break
        if step == "下降抓取":
            # The arm moved slightly relative to the old nominal pick XY. A vertical
            # command must descend where it is, leaving horizontal work to the wrist loop.
            current = [current[0] + 10, *current[1:]]
        frames = planner.segment(current, xyz, grip, vertical=vertical, step=step)
        if step != "张开夹爪":
            path = _checked_xyz(planner, frames)
            if vertical:
                assert np.linalg.norm(path[:, :2] - path[0, :2], axis=1).max() <= 1.0
        current = frames[-1]
    # A repeated descent near the board cannot act as a lateral correction,
    # even when the commanded and measured heights differ by less than 1 mm.
    repeated = planner.segment(
        current, [*pick, cfg["pick_z"]], cfg["open_tick"], vertical=True, step="下降抓取",
    )
    path = _checked_xyz(planner, repeated)
    assert np.linalg.norm(path[:, :2] - path[0, :2], axis=1).max() <= 1.0
    assert math.dist(path[-1, :2], pick) > 2
    with pytest.raises(ValueError, match="先竖直抬升"):
        planner.segment(current, [*pick, cfg["pick_z"]], cfg["open_tick"], step="夹爪视觉纠偏")
