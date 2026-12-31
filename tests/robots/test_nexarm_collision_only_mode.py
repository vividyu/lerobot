"""Offline + OEM C++ joint simulation tests for collision-only competition sorting mode.

Verifies that in collision_only_mode=True:
- All non-collision conservative halts (occupied/covered/missing tray, tight neighbor
  stone spacing, local glare/overexposure, wrist blur/alignment failure, empty grip /
  missed pickup, failed hold/source/delivery verification, stale possible_load) are
  converted into non-blocking warnings so the robot keeps executing smoothly;
- All physical mechanical safety boundaries (MuJoCo 3D rigid collision with board,
  mount, fixed obstacles, physical R1 tray walls, floor crash, joint limits, IK
  reachability, roll sweep interference, and large physical stall) STILL hard-stop!

Uses only offline mocks and the local compiled OEM simulator binary. Zero real COM
ports or real USB cameras are ever accessed.
"""

from __future__ import annotations

import json
import math
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import pytest

from lerobot.motors.nexarm.nexarm import CMD_WRITE_POS
from studio.backend import (
    color_sort,
    color_task,
    color_vision,
    grip_contact,
    motion_feedback,
    r1_tray,
    round_order,
    sort_policy,
    table_config,
    table_geometry,
    table_vision,
)
from studio.backend.bus_manager import default_urdf_calibration, qt, v1_joint_limits
from studio.backend.color_planner import ColorPlanner
from studio.backend.sort_paths import ClearanceError
from studio.backend.table_sim import CONTEST_PAINT, TableSimulation
from tests.robots.test_nexarm_color_joint import Scene
from tests.robots.test_nexarm_contest_joint import _wait
from tests.robots.test_nexarm_fixed_joint import fixed, rig  # noqa: F401
from tests.robots.test_nexarm_folded_open import _standby

pytestmark = pytest.mark.base


def _r1_relaxed_cfg() -> dict:
    cfg = table_config.template("r1")
    cfg["collision_only_mode"] = True
    cfg["place_z"] = 34.0
    cfg["table"].update(
        surveyed=True,
        contest_stones=True,
        contest_third="taupe",
        colored_trays=True,
        **r1_tray.CURVED_BOWL_PRESET,
    )
    return cfg


def _configure_relaxed_sim(scene: TableSimulation, *, overrides: dict | None = None) -> None:
    scene.cfg["collision_only_mode"] = True
    scene.cfg["place_z"] = 34.0
    scene.table.update(
        surveyed=True,
        contest_stones=True,
        contest_third="taupe",
        colored_trays=True,
        **r1_tray.CURVED_BOWL_PRESET,
    )
    if overrides:
        scene.table.update(overrides)


# ============================================================================
# Offline unit tests C01–C07
# ============================================================================


def test_c01_live_color_sort_json_enables_collision_only_and_validates() -> None:
    path = Path(__file__).resolve().parents[2] / "studio" / "data" / "color_sort.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    parsed = color_sort.SortConfig.model_validate(saved["config"])
    cfg = color_sort.validate_config(parsed)
    assert sort_policy.collision_only(cfg) is True


def test_c02_close_neighbor_stones_and_occupied_trays_warn_without_halting() -> None:
    cfg = _r1_relaxed_cfg()
    table = cfg["table"]
    stone_a = {
        "kind": "stone", "color": "green", "xy": [185.0, -130.0], "uv": [300.0, 220.0],
        "radius_mm": 16.0, "outer_radius_mm": 16.0, "box": [290, 210, 20, 20],
    }
    # Very close neighbor stone (only 34 mm center-to-center -> 2 mm gap < finger width).
    stone_b = {
        "kind": "stone", "color": "red", "xy": [219.0, -130.0], "uv": [327.0, 220.0],
        "radius_mm": 16.0, "outer_radius_mm": 16.0, "box": [317, 210, 20, 20],
    }
    scene = {
        "stone": stone_a,
        "tray": None,
        "destination": {"kind": "fixed", "xy": list(table["fixed_drop"]["xy"]), "outer_radius_mm": 40.0},
        "items": [stone_a, stone_b],
        "occupied_slots": [
            {"id": 1, "xy": list(table["destinations"][0]["xy"]), "state": "occupied", "color": "red", "radius_mm": 16.0},
            {"id": 2, "xy": list(table["destinations"][1]["xy"]), "state": "occupied", "color": "green", "radius_mm": 16.0},
        ],
        "slots": [
            {"id": 1, "xy": list(table["destinations"][0]["xy"]), "state": "occupied", "color": "red"},
            {"id": 2, "xy": list(table["destinations"][1]["xy"]), "state": "unknown", "present": False},
            {"id": 3, "xy": list(table["destinations"][2]["xy"]), "state": "empty"},
        ],
        "reason": "",
    }

    # Strict mode rejects tight neighbor spacing.
    strict_cfg = {**cfg, "collision_only_mode": False}
    with pytest.raises(ValueError, match="间距不足"):
        color_task.check_scene(scene, cfg=strict_cfg)
    with pytest.raises(ValueError, match="间距不足"):
        table_geometry.scene_geometry(table, scene, use_outlines=True, relaxed=False)

    # Collision-only mode warns and keeps extras=() so neighbors do not trigger MuJoCo stops.
    warnings: list[str] = []
    color_task.check_scene(scene, cfg=cfg, warnings=warnings)
    assert any("邻石间距" in w for w in warnings)

    geom_warnings: list[str] = []
    sr, tr, extras = table_geometry.scene_geometry(table, scene, use_outlines=True, relaxed=True, warnings=geom_warnings)
    assert sr >= 23.0 and tr == 40.0 and extras == ()
    assert geom_warnings

    # round_order stays feasible even with occupied slot 1 and tight neighbor.
    plan = round_order.plan_order(
        [{"color": "green", "number": 1}, {"color": "red", "number": 2}],
        scene,
        cfg,
    )
    assert plan["feasible_count"] == 2
    assert all(step["feasible"] for step in plan["steps"])


def _glare_pick_corner(sim: TableSimulation, raw: np.ndarray) -> np.ndarray:
    """Paint a strong >15% blown-out white glare strip inside pick_bounds without touching markers or stone."""
    board = table_vision.locate(raw, sim.table)
    k, dist = table_vision._camera(sim.table)
    r = np.asarray(board["rvec"], dtype=float)
    t = np.asarray(board["tvec"], dtype=float)
    # Left-top portion of pick_bounds (x in [132, 238], y in [-115, -72]) — clear of marker #7 and stone at (164, -180).
    z = float(sim.table["stone_height_mm"])
    quad = np.array(
        [[132.0, -72.0, z], [238.0, -72.0, z], [238.0, -115.0, z], [132.0, -115.0, z]],
        dtype=np.float64,
    )
    uv = cv2.projectPoints(quad, r, t, k, dist)[0].reshape(-1, 2)
    out = raw.copy()
    cv2.fillConvexPoly(out, np.rint(uv).astype(np.int32), (255, 255, 255))
    return out


def test_c03_local_overexposure_and_wrist_quality_warn_instead_of_blocking() -> None:
    cfg = _r1_relaxed_cfg()
    sim = TableSimulation(deepcopy(cfg), color="green")
    sim.set_stones([("green", [164.0, -180.0])])
    raw = sim.render_front()
    glared = _glare_pick_corner(sim, raw)

    # Strict mode rejects overexposure.
    strict_cfg = {**cfg, "collision_only_mode": False}
    with pytest.raises(ValueError, match="过曝"):
        table_vision.prepare_front(glared, strict_cfg)

    # Collision-only mode warns and returns usable rectified view.
    view, runtime, board, quality = table_vision.prepare_front(glared, cfg)
    assert view.shape == (480, 640, 3)
    assert board["ids"]
    assert runtime.get("_vision_warnings") and any("过曝" in w for w in runtime["_vision_warnings"])
    assert quality.get("warnings")

    # Wrist quality (dark/overexposed/blur) also warns instead of raising.
    dark_wrist = np.full((480, 640, 3), 12, np.uint8)
    with pytest.raises(ValueError):
        table_vision.prepare_wrist(dark_wrist, strict_cfg, "wrist_pick")
    norm, wq = table_vision.prepare_wrist(dark_wrist, cfg, "wrist_pick")
    assert norm.shape == (480, 640, 3)
    assert wq.get("bypassed") is True and wq.get("warnings")


def test_c04_empty_grip_and_uncertain_contact_return_warning_without_raising() -> None:
    class _EmptyBus:
        def __init__(self, start_q: list[int], *, lag: int = 0) -> None:
            self.q = list(start_q)
            self.lag = lag

        def sort_segment(self, block, guard, check) -> None:
            for want in block[1:]:
                self.q = [*want[:5], want[5] - self.lag]
                check(want, list(self.q))

        def sort_read(self) -> list[int]:
            return list(self.q)

    start = [1024, 1730, 2089, 2803, 2048, qt.GRIPPER_MIN]
    frames = [[*start[:5], tick] for tick in range(qt.GRIPPER_MIN, qt.GRIPPER_MAX + 1, 10)]
    if frames[-1][5] != qt.GRIPPER_MAX:
        frames.append([*start[:5], qt.GRIPPER_MAX])

    # Strict mode raises EmptyGrip when nothing resists the jaws.
    with pytest.raises(grip_contact.EmptyGrip):
        grip_contact.close_until_contact(
            _EmptyBus(start, lag=0), frames, lambda: None, lambda _w, _a: None, pause=lambda _s: None, allow_empty=False,
        )

    # Collision-only mode stops safely at probe limit and returns warning payload.
    result = grip_contact.close_until_contact(
        _EmptyBus(start, lag=0), frames, lambda: None, lambda _w, _a: None, pause=lambda _s: None, allow_empty=True,
    )
    assert result["contact_detected"] is False
    assert "空夹" in result["warning"]
    assert result["target"] == result["hold"] <= grip_contact._PROBE_LIMIT

    # Weak/uncertain lag (40 ticks) also warns instead of raising.
    weak = grip_contact.close_until_contact(
        _EmptyBus(start, lag=40), frames, lambda: None, lambda _w, _a: None, pause=lambda _s: None, allow_empty=True,
    )
    assert weak["contact_detected"] is False and weak["warning"]


def test_c05_motion_feedback_relaxed_ignores_drift_and_small_lag_but_stops_on_hard_jam() -> None:
    start = [1000, 2000, 2000, 2000, 2048, 1200]
    fb = motion_feedback.MotionFeedback("搬运", start, relaxed=True)
    # 1) Stationary drift does not stop in relaxed mode; records warning.
    for drift in (1006, 1012, 1018, 1024, 1030):
        fb.sample(start, [drift, *start[1:]])
    assert fb.warnings and any("偏移" in w for w in fb.warnings)

    # 2) Moderate 70-tick travel lag (which would trip strict 56-tick threshold) does NOT stop.
    fb2 = motion_feedback.MotionFeedback("搬运", start, relaxed=True)
    for step in range(1, 7):
        fb2.sample([1000 + step * 12, *start[1:]], start)  # total travel = 72 ticks, 6 samples

    # 3) Sustained physical jam (> 120 ticks across >= 8 samples with zero progress) STILL hard-stops!
    fb3 = motion_feedback.MotionFeedback("搬运", start, relaxed=True)
    with pytest.raises(RuntimeError, match="可能卡住"):
        for step in range(1, 12):
            fb3.sample([1000 + step * 16, *start[1:]], start)


def test_c06_rigid_mechanical_collisions_and_limits_still_hard_stop() -> None:
    cfg = _r1_relaxed_cfg()
    # Place a tall rigid surveyed obstacle directly at the pickup XY.
    cfg["table"]["obstacles"] = [[165.0, -150.0, 0.0, 205.0, -110.0, 120.0]]
    planner = ColorPlanner(default_urdf_calibration(), v1_joint_limits({}), None, cfg)
    stone = {
        "kind": "stone", "color": "green", "xy": [185.0, -130.0], "uv": [300.0, 220.0],
        "radius_mm": 16.0, "outer_radius_mm": 16.0, "box": [290, 210, 20, 20],
    }
    scene = {
        "stone": stone,
        "tray": None,
        "destination": {"kind": "fixed", "xy": list(cfg["table"]["fixed_drop"]["xy"]), "outer_radius_mm": 40.0},
        "items": [stone],
        "reason": "",
    }
    # 1) Fixed rigid obstacle collision STILL hard-stops!
    with pytest.raises(ValueError, match="固定障碍物"):
        planner.set_scene(scene)

    # 2) Physical R1 tray wall is an external rigid solid -> BOTH strict and relaxed modes MUST block!
    cfg2 = _r1_relaxed_cfg()
    planner2 = ColorPlanner(default_urdf_calibration(), v1_joint_limits({}), None, cfg2)
    planner2.set_scene(scene)
    tray1_xy = cfg2["table"]["destinations"][0]["xy"]
    q_rim = planner2._ik(
        np.array([tray1_xy[0] + 36.0, tray1_xy[1], 10.0]), math.pi / 2, cfg2["roll_tick"], cfg2["open_tick"], 0.0
    )
    with pytest.raises(ClearanceError):
        planner2.check(q_rim)

    # 3) Joint limits and unreachable IK STILL hard-stop!
    with pytest.raises(ValueError, match="限位"):
        planner2._check_limits([0, 2000, 2000, 2000, 2048, 1200])
    with pytest.raises(ValueError, match="不可达"):
        planner2._ik(np.array([900.0, 0.0, 50.0]), math.pi / 2, cfg2["roll_tick"], cfg2["open_tick"], 0.0)

    # 4) Floor crash (TCP at or below surface Z=0) STILL hard-stops in measured_pick!
    q_floor = planner2._ik(np.array([185.0, -130.0, -2.0]), math.pi / 2, cfg2["roll_tick"], cfg2["open_tick"], 0.0)
    with pytest.raises((ClearanceError, ValueError)):
        planner2.measured_pick(q_floor, scene)


# ============================================================================
# OEM C++ Joint Simulation Tests CJ01–CJ06
# ============================================================================


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
def test_cj01_occupied_tray_and_close_neighbors_complete_with_warnings(
    rig: Scene, fixed: TableSimulation  # noqa: F811
) -> None:
    """Slot 3 is pre-occupied AND stones are tightly spaced -> both still complete with warnings."""
    _standby(rig, fixed)
    _configure_relaxed_sim(fixed)
    # Pre-occupy slot 3 with an existing red stone AND hide/cover slot 1 tray rim appearance.
    fixed.tray_stones[3] = [{"color": "red", "paint": CONTEST_PAINT["red"], "radius_mm": 16.0}]
    # Two stones only 36 mm apart center-to-center (fails strict 2D finger gap & MuJoCo neighbor check).
    stones = [("green", [170.0, -125.0]), ("brown", [206.0, -125.0])]
    fixed.set_stones(stones)
    saved = rig.post("calibrate", config=fixed.cfg, confirmed=True)
    assert saved.status_code == 200, saved.text[:300]

    accepted = rig.post(
        "auto",
        colors=["green", "brown"],
        calibration_id=saved.json()["calibration_id"],
        confirmed=True,
        allow_folded_open=True,
    )
    assert accepted.status_code == 200, accepted.text[:300]
    result = _wait(rig)
    assert result["phase"] == "completed", (result["step"], result["message"], result["batch"])
    assert [(i["number"], i["state"]) for i in result["batch"]["items"]] == [
        (1, "completed"),
        (3, "completed"),
    ], result["batch"]
    assert fixed.release_cmd_count == 2
    assert not result["possible_load"]
    assert result["warnings"], "Expected non-blocking warnings for occupied tray and tight spacing"


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
def test_cj02_empty_grip_missed_pickup_continues_to_next_stone_without_stopping(
    rig: Scene, fixed: TableSimulation, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """A confirmed empty probe reopens at A. Only the second stone travels to its plate."""
    _standby(rig, fixed)
    _configure_relaxed_sim(fixed)
    stones = [("green", [164.0, -180.0]), ("brown", [219.0, -95.0])]
    fixed.set_stones(stones)
    saved = rig.post("calibrate", config=fixed.cfg, confirmed=True)
    assert saved.status_code == 200, saved.text[:300]

    # Force stone 1 (green) to never engage the jaws while stone 2 (brown) grasps normally!
    orig_feedback = fixed.fixed_feedback
    first_steps: set[str] = set()

    def miss_first_stone(step: str, goal: list[int]) -> list[int]:
        fixed.scenario = "empty" if rig.task.state.get("color") == "green" else "normal"
        if fixed.scenario == "empty":
            first_steps.add(step)
        return orig_feedback(step, goal)

    monkeypatch.setattr(fixed, "fixed_feedback", miss_first_stone)

    accepted = rig.post(
        "auto",
        colors=["green", "brown"],
        calibration_id=saved.json()["calibration_id"],
        confirmed=True,
        allow_folded_open=True,
    )
    assert accepted.status_code == 200, accepted.text[:300]
    result = _wait(rig)
    assert result["phase"] == "completed", (result["step"], result["message"], result["batch"])
    assert [(i["number"], i["state"]) for i in result["batch"]["items"]] == [
        (1, "skipped"),
        (3, "completed"),
    ], result["batch"]
    assert result["batch"]["items"][0]["delivery_status"] == "empty_grip"
    assert "空夹 1" in result["message"]
    assert set(rig.task.round.delivered) == {3}
    assert {"合爪", "空夹张开", "空夹撤离"} <= first_steps
    assert first_steps.isdisjoint({"搬运至 B 点", "下降至释放高度", "松爪"})
    assert fixed.grasp_attempts == 2 and fixed.release_cmd_count == 1
    # Brown (stone 2) was genuinely picked and delivered even after green missed completely!
    assert any(ev["slot_id"] == 3 for ev in fixed.release_events), fixed.release_events
    assert not result["possible_load"]
    codes = {w["code"] for w in result["warnings"]}
    assert "empty_grip" in codes or any("空夹" in w["message"] for w in result["warnings"]), result["warnings"]


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
def test_cj03_wrist_blur_and_sticky_post_release_warn_and_complete(
    rig: Scene, fixed: TableSimulation, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """Wrist blackout during align/hold/post-release AND sticky post-release both warn and finish cleanly."""
    _standby(rig, fixed)
    _configure_relaxed_sim(fixed)
    fixed.set_stones([("green", [164.0, -180.0]), ("brown", [219.0, -95.0])])
    saved = rig.post("calibrate", config=fixed.cfg, confirmed=True)
    assert saved.status_code == 200, saved.text[:300]

    orig_wrist = fixed.render_wrist

    def fault_wrist():
        # Stone 1 (green): total wrist blackout during align/hold/delivery.
        if rig.task.state.get("color") == "green":
            return np.full((480, 640, 3), 24, np.uint8)
        # Stone 2 (brown): normal align/pick, then sticky stone on release.
        fixed.scenario = "sticky"
        return orig_wrist()

    monkeypatch.setattr(fixed, "render_wrist", fault_wrist)

    accepted = rig.post(
        "auto",
        colors=["green", "brown"],
        calibration_id=saved.json()["calibration_id"],
        confirmed=True,
        allow_folded_open=True,
    )
    assert accepted.status_code == 200, accepted.text[:300]
    result = _wait(rig)
    assert result["phase"] == "completed", (result["step"], result["message"], result["batch"])
    assert [(i["number"], i["state"]) for i in result["batch"]["items"]] == [
        (1, "completed"),
        (3, "completed"),
    ], result["batch"]
    assert not result["possible_load"]
    assert fixed.grasp_attempts == 2
    assert any(w["code"] in ("wrist_align", "wrist_servo", "verify_hold") for w in result["warnings"])
    assert [e["slot_id"] for e in fixed.release_events] == [1, 3]
    for item in result["batch"]["items"]:
        assert item["delivery_status"] == "unverified"
        assert item["landed_source"] == "planned"


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
def test_cj04_severe_overhead_glare_completes_with_warning(
    rig: Scene, fixed: TableSimulation, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """20%+ blown-out glare patch on pick zone warns instead of failing '全景取料 · 过曝'."""
    _standby(rig, fixed)
    _configure_relaxed_sim(fixed)
    fixed.set_stones([("green", [164.0, -180.0])])
    saved = rig.post("calibrate", config=fixed.cfg, confirmed=True)
    assert saved.status_code == 200, saved.text[:300]

    orig_front = fixed.render_front

    def glared_front():
        return _glare_pick_corner(fixed, orig_front())

    monkeypatch.setattr(fixed, "render_front", glared_front)

    accepted = rig.post(
        "auto",
        colors=["green"],
        calibration_id=saved.json()["calibration_id"],
        confirmed=True,
        allow_folded_open=True,
    )
    assert accepted.status_code == 200, accepted.text[:300]
    result = _wait(rig)
    assert result["phase"] == "completed", (result["step"], result["message"], result["batch"])
    assert fixed.release_count == 1
    assert any("过曝" in w["message"] for w in result["warnings"]), result["warnings"]


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
def test_cj05_mode_toggle_api_and_stale_possible_load_auto_clear(
    rig: Scene, fixed: TableSimulation  # noqa: F811
) -> None:
    _standby(rig, fixed)
    _configure_relaxed_sim(fixed)
    fixed.set_stones([("green", [164.0, -180.0])])
    saved = rig.post("calibrate", config=fixed.cfg, confirmed=True)
    assert saved.status_code == 200, saved.text[:300]
    assert saved.json()["collision_only_mode"] is True

    # Toggle to strict via API and back to collision-only.
    strict_res = rig.post("mode", collision_only_mode=False)
    assert strict_res.status_code == 200 and strict_res.json()["collision_only_mode"] is False
    relaxed_res = rig.post("mode", collision_only_mode=True)
    assert relaxed_res.status_code == 200 and relaxed_res.json()["collision_only_mode"] is True
    cal_id = relaxed_res.json()["calibration_id"]

    # Simulate stale possible_load marker left from a previous interruption.
    rig.task.publish(possible_load=True)
    assert rig.task.load_marker.exists()

    # In collision_only_mode=True, auto run clears stale load marker with warning without requiring confirm_empty!
    accepted = rig.post(
        "auto",
        colors=["green"],
        calibration_id=cal_id,
        confirmed=True,
        confirmed_empty=False,
        allow_folded_open=True,
    )
    assert accepted.status_code == 200, accepted.text[:300]
    result = _wait(rig)
    assert result["phase"] == "completed", result["message"]
    assert not result["possible_load"] and not rig.task.load_marker.exists()


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
def test_cj06_rigid_collision_still_blocks_colliding_stone_and_runs_safe_stone(
    rig: Scene, fixed: TableSimulation  # noqa: F811
) -> None:
    """When a rigid obstacle physically blocks stone 1, collision_only_mode MUST still block
    stone 1 (zero unsafe writes into obstacle) while continuing safely to stone 2!"""
    _standby(rig, fixed)
    # Place a rigid tall physical obstacle right over stone 1 (164, -180) only.
    _configure_relaxed_sim(fixed, overrides={"obstacles": [[144.0, -198.0, 0.0, 184.0, -162.0, 150.0]]})
    stones = [("green", [164.0, -180.0]), ("brown", [219.0, -95.0])]
    fixed.set_stones(stones)
    saved = rig.post("calibrate", config=fixed.cfg, confirmed=True)
    assert saved.status_code == 200, saved.text[:300]

    accepted = rig.post(
        "auto",
        colors=["green", "brown"],
        calibration_id=saved.json()["calibration_id"],
        confirmed=True,
        allow_folded_open=True,
    )
    assert accepted.status_code == 200, accepted.text[:300]
    result = _wait(rig)
    assert result["phase"] == "completed", (result["step"], result["message"], result["batch"])
    items = {i["number"]: i for i in result["batch"]["items"]}
    # Stone 1 (blocked by rigid obstacle) was safely skipped; stone 2 succeeded!
    assert items[1]["state"] == "skipped" and "障碍物" in items[1]["reason"]
    assert items[3]["state"] == "completed"
    assert [ev["slot_id"] for ev in fixed.release_events] == [3]


# ============================================================================
# Review 08 Remediation Counterexamples (P0-1..P0-4, A1..A4, J6 block stop)
# ============================================================================


def _produce_relaxed_stall_error(mf_mod=motion_feedback):
    fb = mf_mod.MotionFeedback("下降至观察高度", [1100, 2000, 2000, 2000, 2048, 1200], relaxed=True)
    for step in range(1, 12):
        try:
            fb.sample([1100 + step * 16, 2000, 2000, 2000, 2048, 1200], [1100, 2000, 2000, 2000, 2048, 1200])
        except mf_mod.MotionStallError as exc:
            return exc
    raise AssertionError("expected MotionStallError")


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
def test_r08_p01_loaded_collision_halts_without_opening_or_next_color(
    rig: Scene, fixed: TableSimulation, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """P0-1: Mid-transfer ClearanceError while holding green MUST hard-stop with 0 subsequent writes
    and MUST NOT advance to brown or open jaws."""
    import sys

    _standby(rig, fixed)
    _configure_relaxed_sim(fixed)
    fixed.set_stones([("green", [164.0, -180.0]), ("brown", [219.0, -95.0])])
    saved = rig.post("calibrate", config=fixed.cfg, confirmed=True)
    assert saved.status_code == 200, saved.text[:300]

    task_mod = sys.modules[rig.task.__class__.__module__]
    cycle_mod = sys.modules[task_mod.ColorCycle.__module__]
    clearance_cls = cycle_mod.ClearanceError

    orig_segment = rig.mgr.sort_segment
    injected_at: list[int] = []

    def inject_loaded_collision(frames, guard, feedback):
        if rig.task.state.get("step") == "搬运至 B 点" and not injected_at:
            injected_at.append(rig.sim.history.count(CMD_WRITE_POS))
            raise clearance_cls("injected physical obstruction")
        return orig_segment(frames, guard, feedback)

    monkeypatch.setattr(rig.mgr, "sort_segment", inject_loaded_collision)
    accepted = rig.post(
        "auto",
        colors=["green", "brown"],
        calibration_id=saved.json()["calibration_id"],
        confirmed=True,
        allow_folded_open=True,
    )
    assert accepted.status_code == 200, accepted.text[:300]
    result = _wait(rig)
    assert injected_at, "ClearanceError should have fired during transfer"
    assert result["phase"] == "error", result
    assert result["possible_load"] is True and fixed.grasped is True
    assert rig.sim.history.count(CMD_WRITE_POS) == injected_at[0]
    items = {i["number"]: i for i in result["batch"]["items"]}
    assert items[1]["state"] == "interrupted" and items[3]["state"] == "interrupted"
    assert not fixed.release_events


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
@pytest.mark.parametrize("fault_case", ["jam_descent", "exit_block", "jam_exit", "close_gap"])
def test_r08_p02_stall_retreat_collision_and_close_gap_hard_stop(
    rig: Scene, fixed: TableSimulation, monkeypatch: pytest.MonkeyPatch, fault_case: str  # noqa: F811
) -> None:
    """P0-2: Real stall, retreat collision, and mid-close CameraGap MUST hard-stop and never replay close."""
    import sys

    _standby(rig, fixed)
    _configure_relaxed_sim(fixed)
    fixed.set_stones([("green", [164.0, -180.0])])
    saved = rig.post("calibrate", config=fixed.cfg, confirmed=True)
    assert saved.status_code == 200, saved.text[:300]

    task_mod = sys.modules[rig.task.__class__.__module__]
    cycle_mod = sys.modules[task_mod.ColorCycle.__module__]
    mf_mod = sys.modules[cycle_mod.MotionFeedback.__module__]
    cam_mod = cycle_mod.sort_camera
    clearance_cls = cycle_mod.ClearanceError

    orig_segment = rig.mgr.sort_segment
    orig_close = cycle_mod.ColorCycle.contact_close
    injected_at: list[int] = []
    close_calls: list[int] = []

    def track_close(self, frames):
        close_calls.append(rig.sim.history.count(CMD_WRITE_POS))
        return orig_close(self, frames)

    def inject_fault(frames, guard, feedback):
        step = rig.task.state.get("step")
        if fault_case == "jam_descent" and step in ("下降至观察高度", "下降抓取") and not injected_at:
            injected_at.append(rig.sim.history.count(CMD_WRITE_POS))
            raise _produce_relaxed_stall_error(mf_mod)
        if fault_case == "exit_block" and step == "垂直撤离" and not injected_at:
            injected_at.append(rig.sim.history.count(CMD_WRITE_POS))
            raise clearance_cls("injected retreat rim collision")
        if fault_case == "jam_exit" and step == "垂直撤离" and not injected_at:
            injected_at.append(rig.sim.history.count(CMD_WRITE_POS))
            raise _produce_relaxed_stall_error(mf_mod)
        if fault_case == "close_gap" and step == "合爪" and not injected_at:
            # Send only first 2 frames of closure then drop camera link.
            orig_segment(frames[:3], guard, feedback)
            injected_at.append(rig.sim.history.count(CMD_WRITE_POS))
            raise cam_mod.CameraGap("injected close camera dropout")
        return orig_segment(frames, guard, feedback)

    monkeypatch.setattr(rig.mgr, "sort_segment", inject_fault)
    monkeypatch.setattr(cycle_mod.ColorCycle, "contact_close", track_close)

    accepted = rig.post(
        "auto",
        colors=["green"],
        calibration_id=saved.json()["calibration_id"],
        confirmed=True,
        allow_folded_open=True,
    )
    assert accepted.status_code == 200, accepted.text[:300]
    result = _wait(rig)
    assert injected_at, f"{fault_case} should have triggered"
    assert result["phase"] == "error", (fault_case, result["phase"], result["message"])
    assert rig.sim.history.count(CMD_WRITE_POS) == injected_at[0]
    if fault_case == "close_gap":
        assert len(close_calls) == 1, f"contact_close replayed: {close_calls}"
        assert result["possible_load"] is True


def test_r08_p03_explicit_obstacle_still_collides_while_normal_stone_and_glare_pass() -> None:
    """P0-3: Explicit rigid obstacle=True items stay in TableWorld; normal stones & glare stay excluded."""
    cfg = _r1_relaxed_cfg()
    table = cfg["table"]
    stone = {
        "kind": "stone", "color": "green", "xy": [185.0, -130.0], "uv": [300.0, 220.0],
        "radius_mm": 16.0, "outer_radius_mm": 16.0, "box": [290, 210, 20, 20],
    }
    base_scene = {
        "stone": stone,
        "tray": None,
        "destination": {"kind": "fixed", "xy": list(table["fixed_drop"]["xy"]), "outer_radius_mm": 40.0},
        "items": [stone],
        "reason": "",
    }
    obs_hull = [[175.0, -80.0], [195.0, -80.0], [195.0, -60.0], [175.0, -60.0]]
    explicit_obstacle = {
        "kind": "stone",
        "color": "obstacle",
        "obstacle": True,
        "unverified": True,
        "clipped": False,
        "xy": [185.0, -70.0],
        "uv": [300.0, 172.0],
        "radius_mm": 14.15,
        "outer_radius_mm": 14.15,
        "observed_radius_mm": math.hypot(10.0, 10.0),
        "outline_mm": obs_hull,
        "box": [290, 162, 20, 20],
    }
    normal_stone = {
        "kind": "stone",
        "color": "red",
        "xy": [185.0, -70.0],
        "uv": [300.0, 172.0],
        "radius_mm": 14.0,
        "outer_radius_mm": 14.0,
        "box": [290, 162, 20, 20],
    }
    glare_blob = {
        "kind": "stone",
        "color": "white",
        "unverified": True,
        "clipped": True,
        "xy": [185.0, -70.0],
        "uv": [300.0, 172.0],
        "radius_mm": 14.0,
        "outer_radius_mm": 14.0,
        "box": [290, 162, 20, 20],
    }
    q_test = [1209, 1746, 1953, 2683, 2048, 1195]

    for extra_item, should_collide in ((normal_stone, False), (glare_blob, False), (explicit_obstacle, True)):
        relaxed_planner = ColorPlanner(default_urdf_calibration(), v1_joint_limits({}), None, deepcopy(cfg))
        scene = deepcopy(base_scene)
        scene["items"].append(extra_item)
        relaxed_planner.set_scene(scene)
        if should_collide:
            with pytest.raises(ClearanceError):
                relaxed_planner.check(q_test)
        else:
            relaxed_planner.check(q_test)


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
def test_r08_p04_a4_mode_conflict_write_error_bus_busy_and_return_scene_load_safety(
    rig: Scene, fixed: TableSimulation, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """P0-4 & A4: Mode switch checks disk version, atomicity, and bus state; return_scene never clears active load."""
    _standby(rig, fixed)
    _configure_relaxed_sim(fixed)
    saved = rig.post("calibrate", config=fixed.cfg, confirmed=True)
    assert saved.status_code == 200
    orig_cal_id = saved.json()["calibration_id"]

    # 1) Disk obstacle added externally -> POST /mode MUST reject (409) and keep disk obstacle intact!
    on_disk = json.loads(rig.task.path.read_text(encoding="utf-8"))
    on_disk["config"]["table"]["obstacles"] = [[144.0, -198.0, 0.0, 184.0, -162.0, 150.0]]
    rig.task.path.write_text(json.dumps(on_disk), encoding="utf-8")
    conflict = rig.post("mode", collision_only_mode=False)
    assert conflict.status_code == 409
    assert json.loads(rig.task.path.read_text(encoding="utf-8"))["config"]["table"]["obstacles"] == [
        [144.0, -198.0, 0.0, 184.0, -162.0, 150.0]
    ]

    # Restore disk to match memory before testing write failure.
    on_disk["config"]["table"]["obstacles"] = []
    rig.task.path.write_text(json.dumps(on_disk), encoding="utf-8")

    # 2) Simulated disk write failure -> 500 AND memory/calibration_id unchanged!
    import sys

    task_mod = sys.modules[rig.task.__class__.__module__]
    monkeypatch.setattr(task_mod, "store", lambda _p, _d: (_ for _ in ()).throw(OSError("disk full")))
    failed = rig.post("mode", collision_only_mode=False)
    assert failed.status_code == 500
    st = rig.task.status()
    assert st["collision_only_mode"] is True
    assert st["config"]["collision_only_mode"] is True
    assert st["calibration_id"] == orig_cal_id
    monkeypatch.undo()

    # 3) A4: Bus moving (e.g., high-home return in flight) -> POST /mode MUST reject (409)!
    orig_snap = rig.mgr.get_snapshot
    monkeypatch.setattr(rig.mgr, "get_snapshot", lambda *a, **kw: {**orig_snap(*a, **kw), "state": "JOG_CONTROL"})
    busy_res = rig.post("mode", collision_only_mode=False)
    assert busy_res.status_code == 409
    monkeypatch.undo()

    # 4) Active running cycle with possible_load=True -> return_scene rejects AND preserves load_marker!
    rig.task.publish(phase="running", possible_load=True)
    assert rig.task.load_marker.exists()
    with pytest.raises(ValueError, match="进行中"):
        rig.task.return_scene(verify=True)
    assert rig.task.state["possible_load"] is True
    assert rig.task.load_marker.exists()
    rig.task.publish(phase="idle", possible_load=False)


def test_r08_a1_j6_66_and_immediate_block_stop_zero_extra_writes() -> None:
    """A1 & J6 block stop: J6=+66/+100 accepted in allow_empty=True, and abnormal read aborts block immediately."""
    # Part 1: J6 starting at 1195+66=1261 and 1195+100=1295 succeed in allow_empty=True.
    for offset in (66, 80, 100):
        start_tick = qt.GRIPPER_MIN + offset
        start = [1024, 1730, 2089, 2803, 2048, start_tick]
        frames = [[*start[:5], t] for t in range(start_tick, qt.GRIPPER_MAX + 1, 8)]
        if frames[-1][5] != qt.GRIPPER_MAX:
            frames.append([*start[:5], qt.GRIPPER_MAX])

        class _Bus:
            def __init__(self) -> None:
                self.q = list(start)

            def sort_segment(self, block, guard, check) -> None:
                for want in block[1:]:
                    self.q = list(want)
                    check(want, list(self.q))

            def sort_read(self) -> list[int]:
                return list(self.q)

        res = grip_contact.close_until_contact(
            _Bus(), frames, lambda: None, lambda _w, _a: None, pause=lambda _s: None, allow_empty=True,
        )
        assert res["contact_detected"] is False and res["hold"] <= grip_contact._PROBE_LIMIT

    # Part 2: Abnormal J6 read on frame index 0, 2, or 5 of a 6-frame block stops immediately (0 extra sends!).
    start = [1024, 1730, 2089, 2803, 2048, qt.GRIPPER_MIN]
    frames = [[*start[:5], t] for t in range(qt.GRIPPER_MIN, qt.GRIPPER_MAX + 1, 8)]
    if frames[-1][5] != qt.GRIPPER_MAX:
        frames.append([*start[:5], qt.GRIPPER_MAX])

    for bad_idx in (0, 2, 5):
        sent_ticks: list[int] = []

        class _FaultBus:
            def __init__(self) -> None:
                self.q = list(start)

            def sort_segment(self, block, guard, check) -> None:
                for idx, want in enumerate(block[1:]):
                    sent_ticks.append(want[5])
                    # Inject +47 jump above target (> _FREE_LAG=25) at bad_idx.
                    actual_j6 = want[5] + 47 if idx == bad_idx else want[5]
                    self.q = [*want[:5], actual_j6]
                    check(want, list(self.q))

            def sort_read(self) -> list[int]:
                return list(self.q)

        res = grip_contact.close_until_contact(
            _FaultBus(), frames, lambda: None, lambda _w, _a: None, pause=lambda _s: None, allow_empty=True,
        )
        assert len(sent_ticks) == bad_idx + 1, f"Sent extra closing frames after fault at {bad_idx}: {sent_ticks}"
        assert res["hold"] == res["target"] == sent_ticks[-1]
        assert res["warning"]


def test_r08_a2_a3_seg_glare_and_stale_marker_burst() -> None:
    """A2 & A3: seg_perception aligns with local glare policy, and sample_front rejects 39 stale frames."""
    from studio.backend import seg_perception

    cfg = _r1_relaxed_cfg()
    sim = TableSimulation(deepcopy(cfg), color="green")
    sim.set_stones([("green", [164.0, -180.0])])
    raw = sim.render_front()

    # A3: Frame 1 has valid markers, frames 2..40 are blank (lost markers) -> MUST raise, never return frame 1!
    blank = np.full_like(raw, 128)
    reads = [0]

    def one_then_blank():
        reads[0] += 1
        return raw if reads[0] == 1 else blank

    with pytest.raises(ValueError, match="持续失去定位码"):
        table_vision.sample_front(one_then_blank, cfg["table"], relaxed=True)
    assert reads[0] == 40

    # A2: Same local glare frame on seg_perception.apply passes in collision_only_mode=True when YOLO finds target.
    glared = _glare_pick_corner(sim, raw)
    sample = table_vision.sample_front(lambda: glared, cfg["table"], relaxed=True)
    view, runtime, board, quality = table_vision.prepare_front(sample, cfg)
    assert runtime.get("_vision_warnings")

    # Build a deterministic green-stone instance fixture in raw camera pixels.
    k, dist = table_vision._camera(cfg["table"])
    r = np.asarray(board["rvec"], dtype=float)
    t = np.asarray(board["tvec"], dtype=float)
    ang = np.linspace(0, 2 * math.pi, 16, endpoint=False)
    pts3d = np.column_stack(
        (164.0 + 16.0 * np.cos(ang), -180.0 + 16.0 * np.sin(ang), np.full_like(ang, cfg["table"]["stone_height_mm"]))
    )
    poly_uv = cv2.projectPoints(pts3d, r, t, k, dist)[0].reshape(-1, 2).tolist()

    class _StubSeg:
        def active(self) -> str:
            return "a" * 32

        def predict(self, _img, _model_id):
            return [{"color": "green", "points": poly_uv, "score": 0.95}]

    seg_perception.apply(_StubSeg(), sample, view, runtime, board, quality)
    assert "_seg_masks" in runtime and cv2.countNonZero(runtime["_seg_masks"]["green"]) > 20
    assert quality.get("warnings")


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
def test_r08_no_ref_descent_preflight_and_delivery_status_metadata(
    rig: Scene, fixed: TableSimulation, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """No-reference descent still runs preflight('下降抓取'), and empty/unverified delivery reports provenance."""
    import sys

    _standby(rig, fixed)
    _configure_relaxed_sim(fixed)
    fixed.set_stones([("green", [164.0, -180.0])])
    saved = rig.post("calibrate", config=fixed.cfg, confirmed=True)
    assert saved.status_code == 200

    task_mod = sys.modules[rig.task.__class__.__module__]
    cycle_mod = sys.modules[task_mod.ColorCycle.__module__]
    preflight_steps: list[str] = []
    orig_preflight = cycle_mod.preflight

    def spy_preflight(planner, cfg, start, scene, guard, first="张开夹爪", **kw):
        preflight_steps.append(first)
        return orig_preflight(planner, cfg, start, scene, guard, first, **kw)

    monkeypatch.setattr(cycle_mod, "preflight", spy_preflight)
    monkeypatch.setattr(fixed, "render_wrist", lambda: np.full((480, 640, 3), 24, np.uint8))

    accepted = rig.post(
        "auto",
        colors=["green"],
        calibration_id=saved.json()["calibration_id"],
        confirmed=True,
        allow_folded_open=True,
    )
    assert accepted.status_code == 200
    result = _wait(rig)
    assert result["phase"] == "completed", result["message"]
    assert "下降抓取" in preflight_steps, preflight_steps
    item = result["batch"]["items"][0]
    assert item["delivery_status"] in ("empty_grip", "unverified")
    assert item["landed_source"] == "planned"
    assert "确认落盘" in result["message"]


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
def test_r08_a1_oem_j6_66_completes(
    rig: Scene, fixed: TableSimulation, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """OEM joint: J6=1195+66 during descent completes cleanly in collision_only_mode."""
    _standby(rig, fixed)
    _configure_relaxed_sim(fixed)
    fixed.set_stones([("green", [164.0, -180.0])])
    saved = rig.post("calibrate", config=fixed.cfg, confirmed=True)
    assert saved.status_code == 200

    orig_fb = fixed.fixed_feedback

    def offset_j6_66(step: str, goal: list[int]) -> list[int]:
        out = orig_fb(step, goal)
        if step in ("下降至观察高度", "近距复核", "下降抓取"):
            out[5] = qt.GRIPPER_MIN + 66
        return out

    monkeypatch.setattr(fixed, "fixed_feedback", offset_j6_66)
    accepted = rig.post(
        "auto",
        colors=["green"],
        calibration_id=saved.json()["calibration_id"],
        confirmed=True,
        allow_folded_open=True,
    )
    assert accepted.status_code == 200
    result = _wait(rig)
    assert result["phase"] == "completed", (result["step"], result["message"])
    assert fixed.release_count == 1


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
def test_r08_p02_exit_freeze_halts_before_clearing(
    rig: Scene, fixed: TableSimulation, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """OEM joint: Frozen vertical retreat MUST hard-stop and never move sideways into '移出落点'."""
    _standby(rig, fixed)
    _configure_relaxed_sim(fixed)
    fixed.set_stones([("green", [164.0, -180.0])])
    saved = rig.post("calibrate", config=fixed.cfg, confirmed=True)
    assert saved.status_code == 200

    orig_fb = fixed.fixed_feedback
    frozen_pose: list[int] = []
    saw_clear_step: list[str] = []

    def freeze_retreat(step: str, goal: list[int]) -> list[int]:
        if step == "移出落点":
            saw_clear_step.append(step)
        if step == "垂直撤离":
            if not frozen_pose:
                frozen_pose.extend(fixed.q)
            return list(frozen_pose)
        return orig_fb(step, goal)

    monkeypatch.setattr(fixed, "fixed_feedback", freeze_retreat)
    accepted = rig.post(
        "auto",
        colors=["green"],
        calibration_id=saved.json()["calibration_id"],
        confirmed=True,
        allow_folded_open=True,
    )
    assert accepted.status_code == 200
    result = _wait(rig)
    assert result["phase"] == "error", (result["step"], result["message"])
    assert not saw_clear_step, "Must never move sideways into 移出落点 when 垂直撤离 is frozen!"


# ============================================================================
# Phase 2: Fast Direct Competition Pipeline & Residual Non-Collision Blockers
# ============================================================================


def _occlude_markers(sim: TableSimulation, raw: np.ndarray, marker_ids: list[int]) -> np.ndarray:
    """Cover specific ArUco marker IDs on a rendered board frame with neutral gray."""
    board = table_vision.locate(raw, sim.table)
    k, dist = table_vision._camera(sim.table)
    r = np.asarray(board["rvec"], dtype=float)
    t = np.asarray(board["tvec"], dtype=float)
    marks = table_vision._marks(sim.table)
    out = raw.copy()
    for mid in marker_ids:
        pts3d = marks[mid - 1].copy()
        center = pts3d[:, :2].mean(axis=0)
        pts3d[:, :2] = center + (pts3d[:, :2] - center) * 1.35
        uv = cv2.projectPoints(pts3d, r, t, k, dist)[0].reshape(-1, 2)
        cv2.fillConvexPoly(out, np.rint(uv).astype(np.int32), (165, 165, 165))
    return out


def test_p2_c07_missing_witness_markers_789_allowed_with_warning() -> None:
    """C07: Missing witness markers {7} or {7,8,9} fail in strict mode but solve cleanly with warnings in relaxed mode."""
    cfg = _r1_relaxed_cfg()
    strict_cfg = {**cfg, "collision_only_mode": False}
    sim = TableSimulation(deepcopy(cfg), color="green")
    sim.set_stones([("green", [164.0, -180.0])])
    raw = sim.render_front()

    for missing in ([7], [7, 8, 9]):
        occluded = _occlude_markers(sim, raw, missing)
        with pytest.raises(table_vision.MissingMarks, match="缺少独立复核码"):
            table_vision.prepare_front(occluded, strict_cfg)

        sample = table_vision.sample_front(lambda img=occluded: img, cfg["table"], relaxed=True)
        view, runtime, board, _quality = table_vision.prepare_front(sample, cfg)
        assert view.shape == (480, 640, 3)
        assert all(m not in board["ids"] for m in missing)
        assert set(board["fit_ids"]) == {1, 2, 3, 4, 5, 6}
        assert board["max_error_mm"] <= 3.0
        assert any("缺少独立复核码" in w for w in (runtime.get("_vision_warnings") or ()))


def test_p2_c08_edge_clipped_stone_recovered_with_warning() -> None:
    """C08: Stone overlapping pick ROI border fails strict '贴边' but recovers via relaxed_fallbacks with warning."""
    cfg = _r1_relaxed_cfg()
    strict_cfg = {**cfg, "collision_only_mode": False}
    _x_min, y_min, x_max, y_max = cfg["table"]["pick_bounds"]
    pad = cfg["table"]["stone_radius_mm"] + 8.0
    # Place stone center just inside the outer padded pick ROI boundary so its contour touches the 3 px edge band.
    edge_xy = [float(x_max + pad - 10.0), float((y_min + y_max) / 2.0)]

    sim = TableSimulation(deepcopy(cfg), color="green")
    sim.set_stones([("green", edge_xy)])
    raw = sim.render_front()

    view_strict, rt_strict, _, _ = table_vision.prepare_front(raw, strict_cfg)
    strict_scene = color_vision.scan(view_strict, rt_strict, "green")
    assert strict_scene["stone"] is None
    assert "贴边" in strict_scene["reason"]

    view_rel, rt_rel, _, _ = table_vision.prepare_front(raw, cfg)
    relaxed_scene = color_vision.scan(view_rel, rt_rel, "green")
    assert relaxed_scene["stone"] is not None, relaxed_scene
    assert math.dist(relaxed_scene["stone"]["xy"], edge_xy) <= 14.0
    assert any("边界" in w for w in (relaxed_scene.get("warnings") or ())), relaxed_scene


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
def test_p2_cj07_three_color_fast_direct_round_minimizes_camera_reads_and_segments(
    rig: Scene, fixed: TableSimulation, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """CJ07: 3-color fast direct round in OEM C++ sim delivers all 3 inside curved bowls with
    zero redundant mid-cycle stops and sharply reduced camera reads."""
    _standby(rig, fixed)
    _configure_relaxed_sim(fixed)
    fixed.set_stones([("green", [164.0, -180.0]), ("red", [188.0, -140.0]), ("brown", [219.0, -95.0])])
    saved = rig.post("calibrate", config=fixed.cfg, confirmed=True)
    assert saved.status_code == 200, saved.text[:300]
    assert saved.json()["steps"] == color_task.FAST_FIXED_STEPS

    seen_steps: list[str] = []
    orig_segment = rig.mgr.sort_segment

    def spy_segment(frames, guard, feedback):
        step = rig.task.state.get("step", "")
        if step:
            seen_steps.append(step)
        return orig_segment(frames, guard, feedback)

    front_reads = [0]
    wrist_reads = [0]
    orig_front = fixed.render_front
    orig_wrist = fixed.render_wrist

    def count_front():
        front_reads[0] += 1
        return orig_front()

    def count_wrist():
        wrist_reads[0] += 1
        return orig_wrist()

    monkeypatch.setattr(rig.mgr, "sort_segment", spy_segment)
    monkeypatch.setattr(fixed, "render_front", count_front)
    monkeypatch.setattr(fixed, "render_wrist", count_wrist)

    accepted = rig.post(
        "auto",
        colors=["green", "red", "brown"],
        calibration_id=saved.json()["calibration_id"],
        confirmed=True,
        allow_folded_open=True,
    )
    assert accepted.status_code == 200, accepted.text[:300]
    result = _wait(rig)
    assert result["phase"] == "completed", (result["step"], result["message"], result["batch"])
    assert [(i["number"], i["state"]) for i in result["batch"]["items"]] == [
        (1, "completed"),
        (2, "completed"),
        (3, "completed"),
    ], result["batch"]
    assert fixed.grasp_attempts == 3
    assert len(fixed.release_events) == 3
    for ev in fixed.release_events:
        assert ev["detached"] is True, ev
        assert ev["independent_contained"] is True, ev
        assert ev["independent_rim_clearance_mm"] > 0.0, ev

    # One clear observation plane replaces an uninterrupted blind descent.
    assert seen_steps.count("下降至观察高度") == 3
    forbidden = {"近距复核", "试提核验", "释放前缓降", "夹爪复核落点", "移出落点"}
    assert forbidden.isdisjoint(seen_steps), f"Executed non-fast stages: {forbidden & set(seen_steps)}"
    # Two at mid-height and one additional endpoint exposure per stone.
    assert 12 <= wrist_reads[0] <= 21, f"Unexpected wrist reads in fast 3-stone round: {wrist_reads[0]}"
    assert not result["possible_load"]


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
def test_p2_cj08_combined_missing_marker7_black_wrist_and_occupied_tray_completes(
    rig: Scene, fixed: TableSimulation, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """Missing marker, black wrist image and occupied slot must not turn a miss into a delivery."""
    _standby(rig, fixed)
    _configure_relaxed_sim(fixed)
    fixed.tray_stones[3] = [{"color": "red", "paint": CONTEST_PAINT["red"], "radius_mm": 16.0}]
    fixed.set_stones([("green", [164.0, -180.0]), ("brown", [219.0, -95.0])])
    saved = rig.post("calibrate", config=fixed.cfg, confirmed=True)
    assert saved.status_code == 200, saved.text[:300]

    orig_front = fixed.render_front
    monkeypatch.setattr(fixed, "render_front", lambda: _occlude_markers(fixed, orig_front(), [7]))
    monkeypatch.setattr(fixed, "render_wrist", lambda: np.full((480, 640, 3), 24, np.uint8))

    accepted = rig.post(
        "auto",
        colors=["green", "brown"],
        calibration_id=saved.json()["calibration_id"],
        confirmed=True,
        allow_folded_open=True,
    )
    assert accepted.status_code == 200, accepted.text[:300]
    result = _wait(rig)
    assert result["phase"] == "completed", (result["step"], result["message"], result["batch"])
    assert [(i["number"], i["state"]) for i in result["batch"]["items"]] == [
        (1, "completed"),
        (3, "skipped"),
    ], result["batch"]
    assert result["batch"]["items"][1]["delivery_status"] == "empty_grip"
    assert fixed.grasp_attempts == 2 and [e["slot_id"] for e in fixed.release_events] == [1]
    assert result["step"] == "空夹撤离"
    assert not result["possible_load"]
    assert any("缺少独立复核码" in w["message"] for w in result["warnings"]), result["warnings"]
    assert any(w["code"] == "wrist_align" for w in result["warnings"]), result["warnings"]
    assert any(w["code"] == "tray_occupancy" for w in result["warnings"]), result["warnings"]


# ============================================================================
# Direct-Command Mode: No Model-Overlap / 1-Tick / Gravity-Sag Aborts
# ============================================================================


def test_p3_table_return_folded_overlap_and_25tick_confirm_shift_succeeds() -> None:
    """TableReturn in relaxed mode never blocks on folded URDF model overlap, 25-tick shift, or mid-lift sag."""
    import threading
    from studio.backend.table_return import TableReturn

    cfg = _r1_relaxed_cfg()
    cal = default_urdf_calibration()
    limits = v1_joint_limits({})
    env = {"cal": cal, "limits": limits}

    ret = TableReturn(env, cfg)
    # Real R1 tightly folded standby pose that has URDF model overlap (link2/link4 / link1/gripper_link).
    folded_start = [1037, 3146, 1014, 2037, 2083, 2628]
    gap_mm = ret.world.clearance(folded_start)[0] * 1000
    assert gap_mm <= 2.0, f"Expected tight/overlapping folded pose for test, got {gap_mm:.2f} mm"

    high_home = [968, 3045, 1231, 2073, 2050, 2628]
    plan = ret.plan(folded_start, high_home, threading.Event(), high_home=True)
    assert plan["frames"] and plan["elbow_departure"] is True
    assert ret.lift_end is not None and plan["min_clearance_mm"] != 99.0

    # Simulate 25-tick pose drift + J5 1-tick chatter + J6 35-tick offset before confirm().
    shifted_actual = [1043, 3121, 1019, 2032, 2084, 2663]
    frames = list(plan["frames"])
    ret.confirm(shifted_actual, frames)
    assert frames[0] == shifted_actual
    assert frames[-1][:5] == high_home[:5] and frames[-1][5] == shifted_actual[5]

    # Mid-motion 48-tick J2 sag + 1-tick J5 jitter + 40-tick J6 drift in feedback() must NEVER abort
    # as long as the pose stays clear of external obstacles and within hardware limits.
    sag_pose = [shifted_actual[0], shifted_actual[1] - 48, shifted_actual[2] + 30, shifted_actual[3], shifted_actual[4] + 1, shifted_actual[5] + 40]
    assert ret.feedback(frames[1], sag_pose) is None
    # Checkpoint after real upward lift replans suffix from live measured pose cleanly!
    suffix = ret.feedback(frames[ret.lift_end], [shifted_actual[0], shifted_actual[1] - 48, shifted_actual[2] + 70, shifted_actual[3], shifted_actual[4] + 1, shifted_actual[5]], checkpoint=True)
    assert suffix and suffix[-1][:5] == high_home[:5]
    assert ret.feedback(frames[-1], [*high_home[:5], shifted_actual[5]], final=True) is None


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
def test_p3_folded_overlap_48tick_j2_sag_and_1tick_j5_lifts_and_picks_green_red(
    rig: Scene, fixed: TableSimulation, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """Reproduces the exact real-world failure: tightly folded start with URDF model overlap,
    48-tick J2 gravity sag + 1-tick J5 chatter during elbow lift, picking green (1) & red (2)."""
    _standby(rig, fixed)
    _configure_relaxed_sim(fixed)
    # Use the real R1 deeply folded pose (model overlap + closed jaw + slight J5 offset).
    folded_q = [1037, 3146, 1014, 2037, 2083, 2628]
    fixed.q = list(folded_q)
    rig.sim.step("POSE " + " ".join(map(str, folded_q)))

    fixed.set_stones([("green", [164.0, -180.0]), ("red", [188.0, -140.0])])
    saved = rig.post("calibrate", config=fixed.cfg, confirmed=True)
    assert saved.status_code == 200, saved.text[:300]

    # Inject real-world 48-tick J2 gravity sag + 1-tick J5 jitter during elbow lift and moderate lag on moves.
    orig_read = rig.mgr.sort_read
    lift_reads = [0]

    def saggy_read():
        q = orig_read()
        step = rig.task.state.get("step", "")
        if "抬肘" in step:
            lift_reads[0] += 1
            q = list(q)
            q[1] = max(100, q[1] - 48)
            q[4] = q[4] + (1 if lift_reads[0] % 2 else -1)
        return q

    monkeypatch.setattr(rig.mgr, "sort_read", saggy_read)

    accepted = rig.post(
        "auto",
        colors=["green", "red"],
        calibration_id=saved.json()["calibration_id"],
        confirmed=True,
        allow_folded_open=True,
    )
    assert accepted.status_code == 200, accepted.text[:300]
    result = _wait(rig)
    assert result["phase"] == "completed", (result["step"], result["message"], result["batch"])
    assert [(i["number"], i["state"]) for i in result["batch"]["items"]] == [
        (1, "completed"),
        (2, "completed"),
    ], result["batch"]
    assert len(fixed.release_events) == 2
    assert result["motion_feedback"], "Final position reports should still be recorded for every segment"
    assert not result["possible_load"]


# ============================================================================
# Review 10 Remediation Counterexamples (P0-1..P0-4, P1-1..P1-4)
# ============================================================================


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
def test_r10_p01_frozen_elbow_never_opens_jaws_in_fold(
    rig: Scene, fixed: TableSimulation, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """P0-1: Frozen elbow during fold lift MUST stop before High Home and send 0 Open-Jaw writes."""
    import struct
    from studio.backend import table_unfold

    _standby(rig, fixed)
    _configure_relaxed_sim(fixed)
    start_q = [1024, 3141, 1063, 2191, 2064, 2635]
    fixed.q = list(start_q)
    rig.sim.step("POSE " + " ".join(map(str, start_q)))
    fixed.set_stones([("green", [164.0, -180.0])])
    saved = rig.post("calibrate", config=fixed.cfg, confirmed=True)
    assert saved.status_code == 200

    steps_written: list[str] = []
    orig_write = rig.sim.write
    orig_read = rig.mgr.sort_read

    def spy_write(data: bytes) -> int:
        if data[4] == CMD_WRITE_POS:
            steps_written.append(rig.task.state.get("step", ""))
        return orig_write(data)

    def frozen_read():
        if rig.task.state.get("step") in (table_unfold.ESCAPE_STEP, table_unfold.HIGH_STEP):
            return list(start_q)
        return orig_read()

    monkeypatch.setattr(rig.sim, "write", spy_write)
    monkeypatch.setattr(rig.mgr, "sort_read", frozen_read)

    accepted = rig.post(
        "auto",
        colors=["green"],
        calibration_id=saved.json()["calibration_id"],
        confirmed=True,
        allow_folded_open=True,
    )
    assert accepted.status_code == 200
    result = _wait(rig)
    assert result["phase"] == "error", result
    assert table_unfold.HIGH_STEP not in steps_written
    assert "张开夹爪" not in steps_written
    assert "接近玉石" not in steps_written


def test_r10_p02_return_detours_fixed_obstacle_with_real_clearance_and_blocks_lift_obstacle() -> None:
    """P0-2: Return in relaxed mode RRT-detours configured obstacles with real clearance (never 99.0),
    and an obstacle intersecting the elbow lift path is rejected before the first write."""
    import threading
    from studio.backend import table_unfold
    from studio.backend.table_return import TableReturn

    cfg = _r1_relaxed_cfg()
    cfg["table"]["obstacles"] = [[96.0, -53.0, 0.0, 120.0, -38.0, 200.0]]
    env = {"cal": default_urdf_calibration(), "limits": v1_joint_limits({})}
    ret = TableReturn(env, cfg)

    start = [1316, 1791, 1861, 2636, 2048, 1195]
    target = [968, 3045, 1231, 2073, 2050, 1195]
    plan = ret.plan(start, target, threading.Event(), high_home=True)
    assert plan["min_clearance_mm"] is not None and plan["min_clearance_mm"] != 99.0
    assert plan["min_clearance_mm"] > 0.0
    # Verify every frame stays clear of fixed obstacle 1 in external clearance check!
    min_sampled = min(ret.world.clearance(q, env_only=True)[0] * 1000 for q in plan["frames"])
    assert min_sampled > 2.0, f"Return path penetrated obstacle: {min_sampled:.2f} mm"

    # Obstacle blocking elbow lift path must fail escape_segment before any write.
    cfg_lift = _r1_relaxed_cfg()
    cfg_lift["table"]["obstacles"] = [[-37.0, 7.0, 177.0, -31.0, 13.0, 183.0]]
    planner = ColorPlanner(
        default_urdf_calibration(), v1_joint_limits({}), None, cfg_lift,
        home=[968, 3045, 1071, 2073, 2050, 2599],
    )
    stone = {
        "kind": "stone", "color": "green", "xy": [185.0, -130.0], "uv": [300.0, 220.0],
        "radius_mm": 16.0, "outer_radius_mm": 16.0, "box": [290, 210, 20, 20],
    }
    scene = {
        "stone": stone, "tray": None,
        "destination": {"kind": "fixed", "xy": list(cfg_lift["table"]["fixed_drop"]["xy"]), "outer_radius_mm": 40.0},
        "items": [stone], "reason": "",
    }
    planner.set_scene(scene)
    with pytest.raises(ClearanceError, match="固定障碍物"):
        table_unfold.escape_segment(planner, [1037, 3146, 1014, 2037, 2083, 2628])


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
def test_r10_p03_stuck_closed_jaw_after_release_preserves_load_and_blocks_second_stone(
    rig: Scene, fixed: TableSimulation, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """P0-3: If J6 stays stuck at contact tick during 松爪, halt with possible_load=True and 0 writes for stone 2."""
    _standby(rig, fixed)
    _configure_relaxed_sim(fixed)
    fixed.set_stones([("green", [164.0, -180.0]), ("red", [188.0, -140.0])])
    saved = rig.post("calibrate", config=fixed.cfg, confirmed=True)
    assert saved.status_code == 200

    orig_read = rig.mgr.sort_read
    orig_fb = fixed.fixed_feedback
    stuck_j6: list[int] = []

    def stick_release_fb(step: str, goal: list[int]) -> list[int]:
        out = orig_fb(step, goal)
        if step == "合爪" and fixed.grasped:
            stuck_j6[:] = [out[5]]
        if step == "松爪" and stuck_j6:
            # Physically stuck closed at contact tick!
            out[5] = stuck_j6[0]
            fixed.q[5] = stuck_j6[0]
            fixed.grasped = True
            fixed._released_grip = False
        return out

    def stick_read():
        q = orig_read()
        if rig.task.state.get("step") == "松爪" and stuck_j6:
            q = list(q)
            q[5] = stuck_j6[0]
        return q

    monkeypatch.setattr(fixed, "fixed_feedback", stick_release_fb)
    monkeypatch.setattr(rig.mgr, "sort_read", stick_read)

    accepted = rig.post(
        "auto",
        colors=["green", "red"],
        calibration_id=saved.json()["calibration_id"],
        confirmed=True,
        allow_folded_open=True,
    )
    assert accepted.status_code == 200
    result = _wait(rig)
    assert result["phase"] == "error", result
    assert result["possible_load"] is True
    assert "卡爪" in result["message"] or "未释放" in result["message"]
    assert fixed.grasp_attempts == 1, "Must NEVER start stone 2 while stone 1 jaws are stuck closed!"


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
def test_r10_p04_dead_wrist_camera_during_close_halts_immediately(
    rig: Scene, fixed: TableSimulation, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """P0-4: Explicit wrist camera stop on frame 1 of 合爪 MUST halt immediately, never sending 77 closing writes."""
    _standby(rig, fixed)
    _configure_relaxed_sim(fixed)
    fixed.set_stones([("green", [164.0, -180.0])])
    saved = rig.post("calibrate", config=fixed.cfg, confirmed=True)
    assert saved.status_code == 200

    from contextlib import contextmanager

    close_writes = [0]
    active_wrist: list = []
    orig_write = rig.sim.write
    orig_acquire = rig.acquire

    @contextmanager
    def spy_acquire(idx: int):
        with orig_acquire(idx) as cap:
            if idx == 91:
                active_wrist[:] = [cap]
            yield cap

    def stop_wrist_on_close(data: bytes) -> int:
        res = orig_write(data)
        if data[4] == CMD_WRITE_POS and rig.task.state.get("step") == "合爪":
            close_writes[0] += 1
            if close_writes[0] == 1 and active_wrist:
                active_wrist[0].stopped.set()
        return res

    monkeypatch.setattr(rig, "acquire", spy_acquire)
    monkeypatch.setattr(rig.sim, "write", stop_wrist_on_close)

    accepted = rig.post(
        "auto",
        colors=["green"],
        calibration_id=saved.json()["calibration_id"],
        confirmed=True,
        allow_folded_open=True,
    )
    assert accepted.status_code == 200
    result = _wait(rig)
    assert result["phase"] == "error", result
    assert close_writes[0] <= 2, f"Expected immediate stop on dead wrist camera, sent {close_writes[0]} close writes"
    assert not fixed.grasped


def test_r10_p1_grasp_selection_adaptive_and_multi_profile_never_overflows() -> None:
    """P1-1: adaptive_pick and multi grasp_profiles work cleanly in BOTH strict and relaxed modes (no OverflowError)."""
    from studio.backend import grasp_angles

    stone = {
        "kind": "stone", "color": "green", "xy": [185.0, -130.0], "uv": [300.0, 220.0],
        "radius_mm": 15.0, "outer_radius_mm": 15.0,
        "outline_mm": [
            [185.0 + 15.0 * math.cos(a), -130.0 + 15.0 * math.sin(a)]
            for a in np.linspace(0, 2 * math.pi, 12, endpoint=False)
        ],
        "box": [290, 210, 20, 20],
    }
    start = [1252, 1730, 2089, 2803, 2048, qt.GRIPPER_MIN]
    profiles = [{"roll_tick": 1707, "hold_box": [168, 245, 300, 210], "verified": True}]

    for opts in ({}, {"adaptive_pick": True}, {"grasp_profiles": profiles}):
        for relaxed in (False, True):
            cfg = _r1_relaxed_cfg()
            cfg["collision_only_mode"] = relaxed
            cfg.update(opts)
            scene = {
                "stone": deepcopy(stone), "tray": None,
                "destination": {"kind": "fixed", "xy": list(cfg["table"]["fixed_drop"]["xy"]), "outer_radius_mm": 40.0},
                "items": [deepcopy(stone)], "reason": "",
            }
            planner = ColorPlanner(default_urdf_calibration(), v1_joint_limits({}), None, cfg)
            chosen, _ = grasp_angles.choose(planner, start, scene, lambda: None, None, color_task.preflight)
            # Must be cleanly JSON-serializable with no inf/NaN!
            json.dumps(chosen.grasp_plan, allow_nan=False)


def test_r10_p1_duplicate_home_and_high_home_produce_zero_moves_and_no_div_zero() -> None:
    """P1-3: Clicking Home or High Home while already there returns 0 moves (no extra lift, no ZeroDivisionError)."""
    import threading
    from studio.backend import table_unfold
    from studio.backend.table_return import TableReturn

    cfg = _r1_relaxed_cfg()
    env = {"cal": default_urdf_calibration(), "limits": v1_joint_limits({})}
    home = [968, 3045, 1071, 2073, 2050, 2635]
    high = [968, 3045, 1231, 2073, 2050, 2635]

    for pose, is_high in ((home, False), (high, True)):
        ret = TableReturn(env, cfg)
        ret.planner.home = list(home)
        if is_high:
            assert table_unfold.relaxed_folded(ret.planner, pose) is False
        plan = ret.plan(pose, pose, threading.Event(), high_home=is_high)
        assert plan["already_there"] is True
        assert plan["elbow_departure"] is False
        assert len(plan["frames"]) == 1 and plan["duration_s"] == 0.0
        assert plan["min_clearance_mm"] != 99.0
        # Small drift (-4/-5 ticks on J2) keeps already_there no-move without converting to elbow lift!
        for delta in (-3, -4, -5):
            drifted = [pose[0], pose[1] + delta, *pose[2:]]
            frames = list(plan["frames"])
            ret.confirm(drifted, frames)
            assert len(frames) == 1 and ret.lift_end is None
        # Moving far away from an already_there preview requires re-planning instead of silent motion!
        moved_away = [1316, 1791, 1861, 2636, 2048, 1195]
        frames = list(plan["frames"])
        with pytest.raises(RuntimeError, match="重新规划"):
            ret.confirm(moved_away, frames)


# ============================================================================
# Review 11 Remediation Counterexamples (P0-1..P0-4, P1-1..P1-4)
# ============================================================================


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
@pytest.mark.parametrize("lift_gain", [100, 15])
def test_r11_p01_high_leg_frozen_after_lift_blocks_open_jaw(
    rig: Scene, fixed: TableSimulation, monkeypatch: pytest.MonkeyPatch, lift_gain: int  # noqa: F811
) -> None:
    """P0-1: Even if Leg 1 (elbow lift) advances by +15 or +100 ticks, a completely frozen Leg 2 (HIGH_STEP)
    MUST halt before opening jaws (0 open-jaw writes, 0 approach writes)."""
    from studio.backend import table_unfold

    _standby(rig, fixed)
    _configure_relaxed_sim(fixed)
    start_q = [1024, 3141, 1063, 2191, 2064, 2635]
    lifted_q = [1024, 3141, 1063 + lift_gain, 2191, 2064, 2635]
    fixed.q = list(start_q)
    rig.sim.step("POSE " + " ".join(map(str, start_q)))
    fixed.set_stones([("green", [164.0, -180.0])])
    saved = rig.post("calibrate", config=fixed.cfg, confirmed=True)
    assert saved.status_code == 200

    steps_written: list[str] = []
    orig_write = rig.sim.write
    orig_fb = fixed.fixed_feedback
    orig_read = rig.mgr.sort_read

    def spy_write(data: bytes) -> int:
        if data[4] == CMD_WRITE_POS:
            steps_written.append(rig.task.state.get("step", ""))
        return orig_write(data)

    def freeze_high_fb(step: str, goal: list[int]) -> list[int]:
        if step == table_unfold.ESCAPE_STEP:
            capped = list(goal)
            capped[2] = min(goal[2], lifted_q[2])
            return orig_fb(step, capped)
        if step == table_unfold.HIGH_STEP:
            fixed.q = list(lifted_q)
            return list(lifted_q)
        return orig_fb(step, goal)

    def freeze_high_read():
        if rig.task.state.get("step") == table_unfold.HIGH_STEP:
            return list(lifted_q)
        return orig_read()

    monkeypatch.setattr(rig.sim, "write", spy_write)
    monkeypatch.setattr(fixed, "fixed_feedback", freeze_high_fb)
    monkeypatch.setattr(rig.mgr, "sort_read", freeze_high_read)

    accepted = rig.post(
        "auto",
        colors=["green"],
        calibration_id=saved.json()["calibration_id"],
        confirmed=True,
        allow_folded_open=True,
    )
    assert accepted.status_code == 200
    result = _wait(rig)
    assert result["phase"] == "error", result
    assert table_unfold.HIGH_STEP in steps_written
    assert "张开夹爪" not in steps_written
    assert "接近玉石" not in steps_written


def test_r11_p01_return_second_leg_frozen_fails_honestly() -> None:
    """P0-1: TableReturn where Leg 1 lifts cleanly and ONLY Leg 2 freezes MUST fail at final=True."""
    import threading
    from studio.backend.table_return import TableReturn

    cfg = _r1_relaxed_cfg()
    home = [968, 3045, 1071, 2073, 2050, 2635]
    high = [968, 3045, 1231, 2073, 2050, 2635]
    start = [1024, 3141, 1063, 2191, 2064, 2635]
    env = {"cal": default_urdf_calibration(), "limits": v1_joint_limits({}), "home": home}
    ret = TableReturn(env, cfg)
    plan = ret.plan(start, high, threading.Event(), high_home=True)
    frames = list(plan["frames"])
    ret.confirm(start, frames)
    lifted = [1024, 3141, 1163, 2191, 2064, 2635]
    suffix = ret.feedback(frames[ret.lift_end], lifted, checkpoint=True)
    assert suffix
    # Leg 2 freezes at lifted -> final feedback MUST raise instead of reporting passed!
    with pytest.raises(RuntimeError, match="未检测到有效位移"):
        ret.feedback(suffix[-1], lifted, final=True)


def test_r11_p02_resume_leg_merges_new_explicit_obstacle_and_avoids_or_blocks() -> None:
    """P0-2: Camera dropout recovery (_resume_leg) merges newly observed explicit obstacle into planning scene."""
    import threading
    from types import SimpleNamespace

    cfg = _r1_relaxed_cfg()
    paused_q = [1021, 2854, 1327, 2159, 2050, qt.GRIPPER_MIN]
    stone = {
        "kind": "stone", "color": "green", "xy": [153.0, -100.0], "uv": [300.0, 220.0],
        "radius_mm": 15.0, "outer_radius_mm": 15.0, "box": [290, 210, 20, 20],
    }
    init_scene = {
        "stone": deepcopy(stone), "tray": None,
        "destination": {"kind": "fixed", "xy": list(cfg["table"]["fixed_drop"]["xy"]), "outer_radius_mm": 40.0},
        "items": [deepcopy(stone)], "reason": "",
    }
    new_obstacle = {
        "kind": "stone", "color": "obstacle", "obstacle": True, "unverified": True, "clipped": False,
        "xy": [185.0, -70.0], "radius_mm": 14.15, "outer_radius_mm": 14.15, "observed_radius_mm": 14.15,
        "outline_mm": [[175.0, -80.0], [195.0, -80.0], [195.0, -60.0], [175.0, -60.0]],
        "box": [290, 162, 20, 20],
    }

    planner = ColorPlanner(default_urdf_calibration(), v1_joint_limits({}), None, cfg)
    planner.set_scene(init_scene)
    bus = SimpleNamespace(
        sort_read=lambda: list(paused_q),
        pick_valid=lambda _ev: True,
        get_calibration=default_urdf_calibration,
    )
    cam = SimpleNamespace(stopped=threading.Event(), timestamp=1.0)
    cycle = color_task.ColorCycle(
        bus, planner, cfg, deepcopy(init_scene), "green", threading.Event(),
        lambda **_kw: None, lambda: None, cam, cam, None,
    )
    # Simulate _resume_leg receiving a refreshed overhead observation that includes new_obstacle.
    refreshed = deepcopy(init_scene)
    refreshed["items"].append(deepcopy(new_obstacle))
    assert cycle._merge_explicit_obstacles(refreshed) is True
    assert len(cycle.scene["items"]) == 2
    assert len(planner.world.shape[2]) == 1

    # Replanning approach to (153, -100, 80) MUST either detour cleanly (>2 mm) or raise ClearanceError!
    try:
        frames = planner.segment(paused_q, [153.0, -100.0, 80.0], qt.GRIPPER_MIN, vertical=False, step="接近玉石", replan=True)
    except ClearanceError:
        return
    min_gap = min(planner.world.clearance(q, ignore_arm_self=True)[0] * 1000 for q in frames)
    assert min_gap > 2.0, f"Replanned resume path penetrated new obstacle: {min_gap:.2f} mm"


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
@pytest.mark.parametrize("fault_kind", ["release16", "retry_invalid"])
def test_r11_p03_release_16tick_jam_invalid_reread_and_persistent_jam_marker(
    rig: Scene, fixed: TableSimulation, monkeypatch: pytest.MonkeyPatch, fault_kind: str  # noqa: F811
) -> None:
    """P0-3: J6 stuck at contact-16 (1765) or invalid out-of-limits re-read (1194) halts with persistent
    load_jammed marker; subsequent auto with confirmed_empty=False is rejected (409)."""
    _standby(rig, fixed)
    _configure_relaxed_sim(fixed)
    fixed.set_stones([("green", [164.0, -180.0]), ("red", [188.0, -140.0])])
    saved = rig.post("calibrate", config=fixed.cfg, confirmed=True)
    assert saved.status_code == 200
    cal_id = saved.json()["calibration_id"]

    orig_read = rig.mgr.sort_read
    orig_fb = fixed.fixed_feedback
    stuck_j6: list[int] = []
    release_reads = [0]

    def jam_fb(step: str, goal: list[int]) -> list[int]:
        out = orig_fb(step, goal)
        if step == "合爪" and fixed.grasped:
            stuck_j6[:] = [out[5]]
        if step == "松爪" and stuck_j6:
            j6_val = stuck_j6[0] - 16 if fault_kind == "release16" else stuck_j6[0]
            out[5] = j6_val
            fixed.q[5] = j6_val
            fixed.grasped = True
            fixed._released_grip = False
        return out

    def jam_read():
        q = list(orig_read())
        if rig.task.state.get("step") == "松爪" and stuck_j6:
            release_reads[0] += 1
            if fault_kind == "retry_invalid" and release_reads[0] >= 4:
                q[5] = qt.GRIPPER_MIN - 1  # Out-of-limits 1194 on post-release re-read must NEVER be trusted!
            else:
                q[5] = stuck_j6[0] - 16 if fault_kind == "release16" else stuck_j6[0]
        return q

    monkeypatch.setattr(fixed, "fixed_feedback", jam_fb)
    monkeypatch.setattr(rig.mgr, "sort_read", jam_read)

    accepted = rig.post(
        "auto", colors=["green", "red"], calibration_id=cal_id, confirmed=True, allow_folded_open=True,
    )
    assert accepted.status_code == 200
    result = _wait(rig)
    assert result["phase"] == "error", result
    assert result["possible_load"] is True and result["load_jammed"] is True
    assert rig.task.load_marker.exists() and "jammed" in rig.task.load_marker.read_text(encoding="utf-8")
    assert fixed.grasp_attempts == 1, "Must NEVER start stone 2 after jammed release!"

    # Subsequent auto with confirmed_empty=False MUST be rejected (409) and keep jam marker intact!
    retry_no_confirm = rig.post(
        "auto", colors=["red"], calibration_id=cal_id, confirmed=True, confirmed_empty=False, allow_folded_open=True,
    )
    assert retry_no_confirm.status_code == 409, retry_no_confirm.text
    assert rig.task.state["possible_load"] is True and rig.task.state["load_jammed"] is True


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
@pytest.mark.parametrize("fault_mode", ["jam_base", "no_release_descent"])
def test_r11_p04_off_tray_or_high_release_fault_never_opens_jaws(
    rig: Scene, fixed: TableSimulation, monkeypatch: pytest.MonkeyPatch, fault_mode: str  # noqa: F811
) -> None:
    """P0-4: Jammed J1 during transport (123 mm off tray) or frozen descent (Z=80 mm) retries once then halts
    with 0 open-jaw writes and possible_load=True."""
    _standby(rig, fixed)
    _configure_relaxed_sim(fixed)
    fixed.set_stones([("green", [164.0, -180.0])])
    saved = rig.post("calibrate", config=fixed.cfg, confirmed=True)
    assert saved.status_code == 200

    open_writes = [0]
    frozen_j1: list[int] = []
    frozen_descent_q: list[int] = []
    orig_write = rig.sim.write
    orig_fb = fixed.fixed_feedback
    orig_read = rig.mgr.sort_read

    def spy_write(data: bytes) -> int:
        if data[4] == CMD_WRITE_POS and rig.task.state.get("step") == "松爪":
            open_writes[0] += 1
        return orig_write(data)

    def inject_fb(step: str, goal: list[int]) -> list[int]:
        if fault_mode == "jam_base" and step in ("搬运至 B 点", "下降至释放高度", "提起核验") and fixed.grasped:
            if not frozen_j1:
                frozen_j1.append(fixed.q[0])
            mod = list(goal)
            mod[0] = frozen_j1[0]
            return orig_fb(step, mod)
        if fault_mode == "no_release_descent" and step == "下降至释放高度" and fixed.grasped:
            if not frozen_descent_q:
                frozen_descent_q.extend(fixed.q)
            return list(frozen_descent_q)
        return orig_fb(step, goal)

    def inject_read():
        q = list(orig_read())
        step = rig.task.state.get("step", "")
        if fault_mode == "jam_base" and frozen_j1 and step in ("搬运至 B 点", "下降至释放高度", "松爪"):
            q[0] = frozen_j1[0]
        elif fault_mode == "no_release_descent" and frozen_descent_q and step in ("下降至释放高度", "松爪"):
            q = list(frozen_descent_q)
        return q

    monkeypatch.setattr(rig.sim, "write", spy_write)
    monkeypatch.setattr(fixed, "fixed_feedback", inject_fb)
    monkeypatch.setattr(rig.mgr, "sort_read", inject_read)

    accepted = rig.post(
        "auto", colors=["green"], calibration_id=saved.json()["calibration_id"],
        confirmed=True, allow_folded_open=True,
    )
    assert accepted.status_code == 200
    result = _wait(rig)
    assert result["phase"] == "error", result
    assert open_writes[0] == 0, f"Must send 0 松爪 writes when off-tray/high, sent {open_writes[0]}"
    assert result["possible_load"] is True and fixed.grasped is True


def test_r11_p1_resume_21tick_j6_reverse_lift_plan_reject_and_held_link1_collision() -> None:
    """P1-1, P1-3, P1-4: 21-tick J6 drift accepted in relaxed anchored_target; ineffective J3 lift rejected at
    plan time (0 writes); held payload vs link1 (-4.24 mm) NOT masked by arm-self exemption."""
    from studio.backend import table_unfold

    # P1-1: anchored_target in relaxed mode accepts 21-tick J6 drift.
    goal = [968, 3045, 1231, 2073, 2050, 2635]
    drifted = [968, 3045, 1200, 2073, 2050, 2656]
    anchored = table_unfold.anchored_target(table_unfold.HIGH_STEP, drifted, goal, relaxed=True)
    assert anchored[5] == 2656

    # P1-3: synthetic pose where J3 lift yields only 0.9 mm TCP Z gain fails at plan time (0 writes).
    cfg = _r1_relaxed_cfg()
    planner = ColorPlanner(default_urdf_calibration(), v1_joint_limits({}), None, cfg)
    stone = {
        "kind": "stone", "color": "green", "xy": [153.0, -100.0], "uv": [300.0, 220.0],
        "radius_mm": 16.0, "outer_radius_mm": 16.0, "box": [290, 210, 20, 20],
    }
    scene = {
        "stone": stone, "tray": None,
        "destination": {"kind": "fixed", "xy": list(cfg["table"]["fixed_drop"]["xy"]), "outer_radius_mm": 40.0},
        "items": [stone], "reason": "",
    }
    planner.set_scene(scene)
    with pytest.raises(table_unfold.UnsafeStart, match="无法通过单轴抬肘有效抬升"):
        table_unfold.escape_segment(planner, [1024, 3310, 1190, 550, 2064, 2635])

    # P1-4: Held payload colliding with link1 (-4.24 mm) MUST STILL raise ClearanceError even when
    # gripper_link vs link2 (-9.82 mm) is closer!
    planner.world.carry(True)
    q_held_hit = [1024, 3093, 1100, 2366, 2048, 1650]
    with pytest.raises(ClearanceError, match="夹持物.*link1|link1.*夹持物"):
        planner.check(q_held_hit)

