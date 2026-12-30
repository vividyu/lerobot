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

    # 2) Direct MuJoCo 3D collision against a physical R1 tray wall STILL raises ClearanceError!
    cfg2 = _r1_relaxed_cfg()
    planner2 = ColorPlanner(default_urdf_calibration(), v1_joint_limits({}), None, cfg2)
    planner2.set_scene(scene)
    tray1_xy = cfg2["table"]["destinations"][0]["xy"]
    # Try descending straight into the physical bowl rim wall at Z=10 mm (rim height is 20 mm).
    q_rim = planner2._ik(np.array([tray1_xy[0] + 36.0, tray1_xy[1], 10.0]), math.pi / 2, cfg2["roll_tick"], cfg2["open_tick"], 0.0)
    with pytest.raises(ClearanceError):
        planner2.check(q_rim)

    # 3) Joint limits and unreachable IK STILL hard-stop!
    with pytest.raises(ValueError, match="限位"):
        planner2._check_limits([0, 2000, 2000, 2000, 2048, 1200])
    with pytest.raises(ValueError, match="不可达"):
        planner2._ik(np.array([900.0, 0.0, 50.0]), math.pi / 2, cfg2["roll_tick"], cfg2["open_tick"], 0.0)

    # 4) Floor crash (TCP at or below surface Z=0) STILL hard-stops in measured_pick!
    q_floor = planner2._ik(np.array([185.0, -130.0, 0.0]), math.pi / 2, cfg2["roll_tick"], cfg2["open_tick"], 0.0)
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
    """Even if stone 1 completely misses the grip (EmptyGrip + empty wrist + stone stays at A),
    the arm MUST NOT halt — it logs warnings, finishes stone 1 cycle, and picks stone 2 cleanly!"""
    _standby(rig, fixed)
    _configure_relaxed_sim(fixed)
    stones = [("green", [164.0, -180.0]), ("brown", [219.0, -95.0])]
    fixed.set_stones(stones)
    saved = rig.post("calibrate", config=fixed.cfg, confirmed=True)
    assert saved.status_code == 200, saved.text[:300]

    # Force stone 1 (green) to never engage the jaws while stone 2 (brown) grasps normally!
    orig_feedback = fixed.fixed_feedback

    def miss_first_stone(step: str, goal: list[int]) -> list[int]:
        fixed.scenario = "empty" if rig.task.state.get("color") == "green" else "normal"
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
        (1, "completed"),
        (3, "completed"),
    ], result["batch"]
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
    assert any(w["code"] in ("post_release_landing", "post_release_detach") for w in result["warnings"])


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
