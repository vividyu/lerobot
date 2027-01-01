"""Offline acceptance suite O01–O10 for R1 physical curved trays, glare stats and wrist proof.

All core assertions run on self-contained synthetic fixtures independent of local user data.
Real 2026-12-30 captures are additionally replayed when present on disk.
"""

from __future__ import annotations

import json
import math
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import pytest

from studio.backend import (
    color_sort,
    color_task,
    color_vision,
    fixed_vision,
    r1_tray,
    seg_light,
    sort_camera,
    table_config,
    table_evidence,
    table_geometry,
    table_return,
    table_sim,
    table_vision,
)
from studio.backend.bus_manager import default_urdf_calibration, v1_joint_limits
from studio.backend.color_planner import ColorPlanner

pytestmark = pytest.mark.base


def _r1_curved_tray_cfg(*, overrides: dict | None = None, slot_overrides: dict[int, dict] | None = None) -> dict:
    """Build a self-contained R1 physical curved-bowl configuration (outer Ø80, bottom Ø45, height 20 mm)."""
    cfg = table_config.r1_template()
    table = cfg["table"]
    table.update(
        surveyed=True,
        contest_stones=True,
        contest_third="taupe",
        colored_trays=True,
        **r1_tray.CURVED_BOWL_PRESET,
    )
    if overrides:
        table.update(overrides)
    if slot_overrides:
        for slot in table["destinations"]:
            if slot["id"] in slot_overrides:
                slot.update(slot_overrides[slot["id"]])
    cfg["place_z"] = 34.0
    return cfg


def _make_scene(cfg: dict, stone_xy: list[float], slot_idx: int = 0, *, grasp_z: float | None = None,
                pick_offset: list[float] | None = None, carry_offset: float = 0.0,
                stone_radius: float | None = None, occupied_slots: list[dict] | None = None) -> dict:
    table = cfg["table"]
    slot = table["destinations"][slot_idx]
    tray = r1_tray.resolve_tray(table, slot_id=slot["id"], require_confirmed=True)
    r = table["stone_radius_mm"] if stone_radius is None else stone_radius
    stone = {
        "kind": "stone",
        "color": slot["color"],
        "xy": list(stone_xy),
        "radius_mm": r,
        "outer_radius_mm": r,
    }
    if grasp_z is not None:
        stone["grasp_z_mm"] = grasp_z
    if pick_offset is not None:
        stone["pick_offset_mm"] = list(pick_offset)
    if carry_offset:
        stone["carry_offset_mm"] = carry_offset
    return {
        "stone": stone,
        "tray": None,
        "destination": {
            "kind": "fixed",
            "id": tray.id,
            "xy": list(tray.xy),
            "radius_mm": tray.inner_radius_mm,
            "outer_radius_mm": tray.outer_radius_mm,
        },
        "items": [stone],
        "occupied_slots": list(occupied_slots or []),
        "reason": "",
    }


# ============================================================================
# O01: Configuration compatibility, strict validation & cache invalidation
# ============================================================================


def test_o01_config_compat_validation_roundtrip_and_cache_invalidation() -> None:
    # 1) Legacy bare-board R1 and dynamic tray templates remain valid & unchanged.
    bare = table_config.r1_template()
    assert not r1_tray.enabled(bare["table"])
    validated_bare = color_sort.validate_config(color_sort.SortConfig.model_validate(bare))
    assert "floor_height_mm" not in validated_bare["table"]

    dynamic = table_config.template("rect", fixed=False)
    assert not r1_tray.enabled(dynamic["table"])
    color_sort.validate_config(color_sort.SortConfig.model_validate(dynamic))

    # 2) Valid curved-bowl config with per-slot overrides roundtrips cleanly.
    cfg = _r1_curved_tray_cfg(
        slot_overrides={
            2: {"tray_radius_mm": 42.0, "inner_radius_mm": 36.0, "rim_height_mm": 18.0, "floor_height_mm": 4.0},
            3: {"rim_height_mm": 16.0, "floor_height_mm": 2.0, "max_drop_mm": 35.0},
        }
    )
    dumped = color_sort.validate_config(color_sort.SortConfig.model_validate(cfg))
    reloaded = color_sort.validate_config(color_sort.SortConfig.model_validate(dumped))
    assert reloaded == dumped
    trays = r1_tray.resolve_trays(reloaded["table"], require_confirmed=True)
    assert [t.rim_height_mm for t in trays] == [20.0, 18.0, 16.0]
    assert [t.floor_height_mm for t in trays] == [3.0, 4.0, 2.0]

    # 3) Missing floor_height_mm / max_drop_mm can load for preview but MUST reject planning with tray ID & field.
    unconfirmed = _r1_curved_tray_cfg()
    del unconfirmed["table"]["floor_height_mm"]
    del unconfirmed["table"]["max_drop_mm"]
    loaded, notice = color_sort._read_survey({"config": unconfirmed})
    assert "floor_height_mm" in notice and "max_drop_mm" in notice
    cal, limits = default_urdf_calibration(), v1_joint_limits({})
    with pytest.raises(ValueError, match=r"1 号实体盘.*floor_height_mm.*max_drop_mm"):
        ColorPlanner(cal, limits, None, loaded)

    # 4) Invalid dimensions must report specific tray ID and field (never silently degrade to bare board).
    bad_cases = [
        ({"floor_height_mm": 20.0, "rim_height_mm": 20.0}, None, "floor_height_mm"),
        ({"floor_height_mm": -1.0}, None, "floor_height_mm"),
        ({"inner_radius_mm": 40.0, "tray_radius_mm": 40.0}, None, "inner_radius_mm"),
        ({"bottom_radius_mm": 36.0, "inner_radius_mm": 35.0}, None, "bottom_radius_mm"),
        ({"max_drop_mm": float("nan")}, None, "max_drop_mm"),
        (None, {2: {"floor_height_mm": 22.0}}, "2 号实体盘"),
        (None, {1: {"tray_radius_mm": 70.0}, 2: {"tray_radius_mm": 70.0}}, "相交"),
    ]
    for tbl_ovr, slot_ovr, expected in bad_cases:
        bad = _r1_curved_tray_cfg(overrides=tbl_ovr, slot_overrides=slot_ovr)
        with pytest.raises(ValueError, match=expected):
            r1_tray.resolve_trays(bad["table"], require_confirmed=True)

    # 5) Mutating tray geometry invalidates TableWorld cache automatically.
    planner = ColorPlanner(cal, limits, None, dumped)
    scene = _make_scene(dumped, [185.0, -130.0])
    planner.set_scene(scene)
    first_world = planner.world
    dumped["table"]["destinations"][2]["rim_height_mm"] = 19.0
    planner.set_scene(scene)
    assert planner.world is not first_world


# ============================================================================
# O02: MuJoCo 3-bowl hollow modeling, seam safety, occupied S+F, return safety
# ============================================================================


def test_o02_mujoco_three_hollow_bowls_occupied_floor_and_return_world() -> None:
    cal, limits = default_urdf_calibration(), v1_joint_limits({})
    cfg = _r1_curved_tray_cfg(slot_overrides={3: {"rim_height_mm": 22.0, "floor_height_mm": 4.0}})
    table = cfg["table"]
    occ_slot3 = {
        "id": 3,
        "xy": list(table["destinations"][2]["xy"]),
        "observed_xy": list(table["destinations"][2]["xy"]),
        "color": "red",
        "state": "occupied",
        "radius_mm": 20.0,
    }
    scene = _make_scene(cfg, [185.0, -130.0], slot_idx=0, occupied_slots=[occ_slot3])
    geom = table_geometry.scene_geometry(table, scene, use_outlines=True)
    world = table_geometry.TableWorld(cal, cfg, geom, 0.0)

    # All 3 bowls exist with separate base and 16-segment wall geoms.
    geom_names = {world.model.geom(i).name for i in range(world.model.ngeom)}
    for sid in (1, 2, 3):
        assert f"实体盘 {sid} 盘底" in geom_names
        assert all(f"实体盘 {sid} 盘壁 {k}" in geom_names for k in range(1, r1_tray.WALL_SEGMENTS + 1))

    # Occupied stone in slot 3 sits on S + F (F = 4 mm), not S = 0.
    occ_id = world.model.geom("邻近物体 1").id
    occ_z_mm = float(world.model.geom_pos[occ_id][2]) * 1000.0
    expected_z_mm = 4.0 + table_geometry.stationary_stone_height(table) / 2.0
    assert occ_z_mm == pytest.approx(expected_z_mm, abs=0.2)

    # Verify hollow interior vs solid wall & seam non-leakage on bowl 1's 16 wall wedges.
    tray1 = r1_tray.resolve_tray(table, slot_id=1, require_confirmed=True)
    wedges = r1_tray.bowl_wall_segments(tray1, table["uncertainty_mm"])
    assert len(wedges) == r1_tray.WALL_SEGMENTS
    # Inner bottom radius stays Rbot=22.5, top stays Rin=35.0 (cavity hollow), outer chord >= Rout+U at seam midpoint!
    r_mid_outer = min(
        math.hypot((w[2][0] + w[3][0]) / 2.0, (w[2][1] + w[3][1]) / 2.0) for w in wedges
    )
    assert r_mid_outer >= tray1.outer_radius_mm + table["uncertainty_mm"] - 1e-6
    assert min(math.hypot(w[0][0], w[0][1]) for w in wedges) == pytest.approx(tray1.bottom_radius_mm, abs=1e-4)
    assert min(math.hypot(w[4][0], w[4][1]) for w in wedges) == pytest.approx(tray1.inner_radius_mm, abs=1e-4)

    # Empty-arm return world also includes all 3 bowls AND elevated S+F stone protection cylinders.
    ret = table_return.TableReturn({"cal": cal, "limits": limits}, cfg)
    ret_names = {ret.world.model.geom(i).name for i in range(ret.world.model.ngeom)}
    for sid in (1, 2, 3):
        assert f"实体盘 {sid} 盘底" in ret_names
        assert f"实体盘 {sid} 盘壁 1" in ret_names
        assert f"落点 {sid}" in ret_names
    drop3_id = ret.world.model.geom("落点 3").id
    drop3_top_mm = (float(ret.world.model.geom_pos[drop3_id][2]) + float(ret.world.model.geom_size[drop3_id][1])) * 1000.0
    assert drop3_top_mm >= 4.0 + table["stone_height_mm"] + table["uncertainty_mm"] - 0.1

    # Grazing rim with payload (Z = 15 mm < 20 mm rim) is rejected by MuJoCo collision clearance, while Z = 34 mm passes.
    planner = ColorPlanner(cal, limits, None, cfg)
    planner.set_scene(scene)
    planner.world.carry(True)
    # Exercise real production planner.segment() carried above bowl 1:
    # Z=80 -> Z=34 passes with positive clearance, while descending to Z=16 (stone bottom 11 < 20 mm rim) collides with bowl wall!
    q_high = planner.segment(table["start_ticks"], [*tray1.xy, 80.0], cfg["close_tick"])[-1]
    planner.world.carry(True)
    frames_safe = planner.segment(q_high, [*tray1.xy, 34.0], cfg["close_tick"], vertical=True, step="下降至释放高度")
    assert planner.world.clearance(frames_safe[-1])[0] > 0.005
    with pytest.raises(ValueError, match="实体盘 1"):
        planner.segment(frames_safe[-1], [*tray1.xy, 16.0], cfg["close_tick"], vertical=True, step="下降至释放高度")


# ============================================================================
# O03: Unified pre-release radial margin boundaries
# ============================================================================


def test_o03_radial_boundary_pre_release_and_eccentricity() -> None:
    cfg = _r1_curved_tray_cfg(overrides={"tray_radius_mm": 45.0, "inner_radius_mm": 35.0, "rim_height_mm": 12.0})
    table = cfg["table"]
    tray = r1_tray.resolve_tray(table, slot_id=1, require_confirmed=True)
    cx, cy = tray.xy

    # Exact review-05 boundary: Rin=35, Rcarry=23, Uxy=2, M=5, reserve=0 -> d=4 pass, d=5 fail, d=12 fail.
    for d, expected_ok in ((4.0, True), (5.0, False), (12.0, False)):
        _, margin = r1_tray.pre_release_radial_margin([cx + d, cy], tray, 23.0, 2.0, 5.0, 0.0)
        assert (margin > 1e-9) is expected_ok
        scene = _make_scene(cfg, [185.0, -130.0], slot_idx=0)
        if expected_ok:
            table_geometry.release_target([cx + d, cy], table, scene, 0.0)
        else:
            with pytest.raises(ValueError, match="1 号盘"):
                table_geometry.release_target([cx + d, cy], table, scene, 0.0)

    # Eccentricity / reserve increase can only shrink margin, never enlarge it.
    scene_ecc = _make_scene(cfg, [185.0, -130.0], slot_idx=0, carry_offset=2.0)
    with pytest.raises(ValueError, match="1 号盘"):
        table_geometry.release_target([cx + 4.0, cy], table, scene_ecc, 0.0)
    scene_plain = _make_scene(cfg, [185.0, -130.0], slot_idx=0)
    with pytest.raises(ValueError, match="1 号盘"):
        table_geometry.release_target([cx + 2.0, cy], table, scene_plain, reserve=5.0)

    # Enlarging outer radius Rout alone must NOT enlarge inner capacity Rin.
    cfg_wide_out = _r1_curved_tray_cfg(overrides={"tray_radius_mm": 50.0, "inner_radius_mm": 35.0})
    with pytest.raises(ValueError, match="1 号盘"):
        table_geometry.release_target([cx + 5.0, cy], cfg_wide_out["table"], scene_plain, 0.0)


# ============================================================================
# O04: Vertical rim clearance, max drop height & surface S invariance
# ============================================================================


def test_o04_vertical_rim_clearance_drop_limit_and_s_invariance() -> None:
    # 1) Exact review-05 worked example: F=3, H=12, P=5, Uz=2, M=5.
    cfg_ex = _r1_curved_tray_cfg(
        overrides={"rim_height_mm": 12.0, "floor_height_mm": 3.0, "max_drop_mm": 25.0}
    )
    tray_ex = r1_tray.resolve_tray(cfg_ex["table"], slot_id=1, require_confirmed=True)
    for g, z, expected_clr, expected_rim_ok in (
        (5.0, 15.0, -9.0, False),
        (5.0, 24.0, 0.0, False),
        (5.0, 25.0, 1.0, True),
        (7.0, 25.0, -1.0, False),
    ):
        res = r1_tray.vertical_release_check(z, 5.0, g, tray_ex, 2.0, 5.0)
        assert res["rim_clearance_mm"] == pytest.approx(expected_clr, abs=1e-6)
        assert res["rim_ok"] is expected_rim_ok
        if (g, z) == (5.0, 25.0):
            assert res["max_drop_mm"] == pytest.approx(19.0, abs=1e-6)

    # Synthetic Dmax=18 must reject max_drop=19.
    cfg_tight = _r1_curved_tray_cfg(
        overrides={"rim_height_mm": 12.0, "floor_height_mm": 3.0, "max_drop_mm": 18.0}
    )
    tray_tight = r1_tray.resolve_tray(cfg_tight["table"], slot_id=1, require_confirmed=True)
    res_tight = r1_tray.vertical_release_check(25.0, 5.0, 5.0, tray_tight, 2.0, 5.0)
    assert res_tight["rim_ok"] and not res_tight["drop_ok"] and not res_tight["ok"]

    # Shifting board S and TCP (P, G, Z) together preserves relative clearance & drop identically.
    delta_s = 12.5
    cfg_shifted = _r1_curved_tray_cfg(
        overrides={"rim_height_mm": 12.0, "floor_height_mm": 3.0, "max_drop_mm": 25.0}
    )
    cfg_shifted["table"]["corner"]["surface_z_mm"] = delta_s
    tray_shifted = r1_tray.resolve_tray(cfg_shifted["table"], slot_id=1, require_confirmed=True)
    res_s = r1_tray.vertical_release_check(25.0 + delta_s, 5.0 + delta_s, 5.0 + delta_s, tray_shifted, 2.0, 5.0)
    assert res_s["rim_clearance_mm"] == pytest.approx(1.0, abs=1e-6)
    assert res_s["max_drop_mm"] == pytest.approx(19.0, abs=1e-6)

    # 2) User's curved bowl (Rout=40, Rbot=22.5, Rin=35, H=20, F=3, Dmax=40, P=5):
    cfg_bowl = _r1_curved_tray_cfg()
    cfg_bowl["place_z"] = 15.0  # Old bare-board setpoint must NEVER be descended to directly!
    tray_bowl = r1_tray.resolve_tray(cfg_bowl["table"], slot_id=1, require_confirmed=True)
    assert not r1_tray.vertical_release_check(15.0, 5.0, 5.0, tray_bowl, 2.0, 5.0)["ok"]
    z_nom = r1_tray.resolve_release_z(cfg_bowl, cfg_bowl["table"], tray_bowl, grasp_z=5.0)
    assert z_nom == pytest.approx(34.0, abs=0.1)
    z_high_g = r1_tray.resolve_release_z(cfg_bowl, cfg_bowl["table"], tray_bowl, grasp_z=7.0)
    assert z_high_g == pytest.approx(36.0, abs=0.1)
    assert r1_tray.vertical_release_check(z_high_g, 5.0, 7.0, tray_bowl, 2.0, 5.0)["ok"]


# ============================================================================
# O05: Route consistency when G changes, drop interval empty, or survey >= transit
# ============================================================================


def test_o05_route_consistency_and_impossible_release_rejected_pre_pick() -> None:
    cfg = _r1_curved_tray_cfg()
    pick = [185.0, -130.0]
    place = cfg["table"]["destinations"][0]["xy"]

    r_nom = color_task.route(cfg, pick, place, grasp_z=5.0)
    r_high = color_task.route(cfg, pick, place, grasp_z=7.0)
    assert r_nom["下降至释放高度"][0][2] == pytest.approx(34.0, abs=0.1)
    assert r_high["下降至释放高度"][0][2] == pytest.approx(36.0, abs=0.1)
    assert r_nom["夹爪复核落点"][0][2] == pytest.approx(48.0, abs=0.1)
    assert r_nom["下降至释放高度"][0][2] < r_nom["夹爪复核落点"][0][2] < cfg["transit_z"]

    # Empty release interval (Dmax too tight) rejected before pick.
    cfg_empty = _r1_curved_tray_cfg(overrides={"max_drop_mm": 20.0})
    with pytest.raises(ValueError, match="无可行释放高度区间"):
        color_task.route(cfg_empty, pick, place)

    # Survey height >= transit height rejected.
    cfg_low_transit = _r1_curved_tray_cfg()
    cfg_low_transit["transit_z"] = 47.0
    with pytest.raises(ValueError, match="夹爪复核高度"):
        color_task.route(cfg_low_transit, pick, place)

    # Last-moment measured TCP Z below rim clearance is rejected by release_target.
    scene = _make_scene(cfg, pick, slot_idx=0, grasp_z=7.0)
    with pytest.raises(ValueError, match="距盘沿余量不足"):
        table_geometry.release_target(place, cfg["table"], scene, 0.0, release_z=33.0, cfg=cfg)


# ============================================================================
# O06: Wrist survey height F-shift and post-release Rin containment
# ============================================================================


def test_o06_wrist_survey_height_and_post_release_containment() -> None:
    for floor_f, expected_z in ((0.0, 45.0), (3.0, 48.0)):
        cfg = _r1_curved_tray_cfg(overrides={"floor_height_mm": floor_f})
        tray = r1_tray.resolve_tray(cfg["table"], slot_id=1, require_confirmed=True)
        assert r1_tray.wrist_survey_z(cfg, tray) == pytest.approx(expected_z, abs=1e-6)

    # Build wrist landing frame with a clear green stone at controlled offset d = 9, 10, 12 mm.
    cfg = _r1_curved_tray_cfg(overrides={"floor_height_mm": 3.0})
    tray = r1_tray.resolve_tray(cfg["table"], slot_id=1, require_confirmed=True)
    stone = {"color": "green", "radius_mm": 23.0}

    def _wrist_img(dx_mm: float) -> np.ndarray:
        frame = np.full((480, 640, 3), 175, dtype=np.uint8)
        # wrist matrix is [[0.2, 0], [0, -0.2]] -> 5 px/mm
        u = int(round(320 + dx_mm / 0.2))
        v = 240
        cv2.circle(frame, (u, v), int(round(23.0 / 0.2)), (124, 156, 119), -1)
        return frame

    # Wrong survey height (45 mm instead of 48 mm when hover_mm/4=10? shift by 15 mm -> 33 mm) rejected.
    with pytest.raises(ValueError, match="近照标定高度"):
        table_evidence.wrist_landing(_wrist_img(0.0), cfg, stone, [*tray.xy, 33.0], 0.0)

    # Exact review-05 post-release containment boundary: Rin=35, r=23, U=2 -> d=9 pass, d=10 fail, d=12 fail.
    for d, expected_ok in ((9.0, True), (10.0, False), (12.0, False)):
        _, margin = r1_tray.post_release_radial_margin([tray.xy[0] + d, tray.xy[1]], tray, 23.0, 23.0, 2.0)
        assert (margin > 1e-9) is expected_ok
        frame = _wrist_img(d)
        if expected_ok:
            xy, _ = table_evidence.wrist_landing(frame, cfg, stone, [*tray.xy, 48.0], 0.0)
            assert math.dist(xy, tray.xy) == pytest.approx(d, abs=0.8)
        else:
            with pytest.raises(ValueError, match="超出有效内半径"):
                table_evidence.wrist_landing(frame, cfg, stone, [*tray.xy, 48.0], 0.0)


# ============================================================================
# O07: Colored tray presence, uniform covers, missing/shifted bowl, edge stone
# ============================================================================


def test_o07_colored_tray_presence_covers_missing_shifted_and_edge_stone() -> None:
    cfg = _r1_curved_tray_cfg()
    sim = table_sim.TableSimulation(cfg)
    sim.set_stones([("green", [185.0, -130.0])])
    raw = sim.render_front()
    view, rt, _, _ = table_vision.prepare_front(raw, cfg)

    # 1) All 3 empty bowls pass with independent present/occupancy/visibility proof.
    slots = fixed_vision.observed_slots(view, rt)
    assert [s["state"] for s in slots] == ["empty", "empty", "empty"]
    assert all(s["present"] is True and s["occupancy"] == "empty" and s["visibility"] == "ok" for s in slots)
    fixed_vision.require_empty(view, rt)

    # 2) GPT Section 2.2 counterexample fills on slot 1 bounding box MUST all fail (never empty!).
    scfg = {**rt, "place": rt["drop_zones"][1], "table": {**rt["table"], "fixed_drop": {"xy": rt["table"]["destinations"][0]["xy"]}}}
    dest, tr, _ = fixed_vision._area(scfg, geometry_only=True)
    x, y, w, h = dest["box"]
    for fill_bgr in ((140, 140, 140), (160, 120, 100), (18, 18, 18)):
        covered = view.copy()
        covered[y : y + h, x : x + w] = fill_bgr
        row = fixed_vision.observed_slots(covered, rt)[0]
        assert row["state"] != "empty", (fill_bgr, row)
        assert row["present"] is False and row["obstruction"] is True
        assert fixed_vision.target_issue(rt["table"], [row]) != ""

    # 3) Missing bowl (bare neutral board) -> present=False, never empty!
    sim_missing = table_sim.TableSimulation(cfg)
    sim_missing.set_stones([("green", [185.0, -130.0])])
    sim_missing.tray_missing.add(1)
    v_miss, rt_miss, _, _ = table_vision.prepare_front(sim_missing.render_front(), cfg)
    row_miss = fixed_vision.observed_slots(v_miss, rt_miss)[0]
    assert row_miss["state"] == "unknown" and row_miss["present"] is False and row_miss["obstruction"] is True

    # 4) Shifted bowl (+18 mm) -> present=False, never empty!
    sim_shift = table_sim.TableSimulation(cfg)
    sim_shift.set_stones([("green", [185.0, -130.0])])
    sim_shift.tray_shift_mm[1] = (18.0, 0.0)
    v_shift, rt_shift, _, _ = table_vision.prepare_front(sim_shift.render_front(), cfg)
    row_shift = fixed_vision.observed_slots(v_shift, rt_shift)[0]
    assert row_shift["state"] != "empty" and row_shift["obstruction"] is True

    # 5) Edge stone sitting in the 28..35 mm outer inner band (outside legacy 28 mm disk) is detected!
    cx1, cy1 = rt["table"]["destinations"][0]["xy"]
    edge_uv = cv2.perspectiveTransform(np.float32([[[cx1 + 30.0, cy1]]]), np.linalg.inv(tr))[0, 0]
    edge_img = view.copy()
    cv2.circle(edge_img, (int(round(edge_uv[0])), int(round(edge_uv[1]))), 5, (72, 47, 86), -1)
    row_edge = fixed_vision.observed_slots(edge_img, rt)[0]
    assert row_edge["state"] != "empty"

    # 6) Transient occlusion disappears -> subsequent frame re-verifies empty cleanly.
    sim_arm = table_sim.TableSimulation(cfg)
    sim_arm.set_stones([("green", [185.0, -130.0])])
    sim_arm.tray_cover[1] = (30, 30, 30)
    v_occ, rt_occ, _, _ = table_vision.prepare_front(sim_arm.render_front(), cfg)
    assert fixed_vision.observed_slots(v_occ, rt_occ)[0]["state"] == "unknown"
    sim_arm.tray_cover.clear()
    v_clr, rt_clr, _, _ = table_vision.prepare_front(sim_arm.render_front(), cfg)
    assert fixed_vision.observed_slots(v_clr, rt_clr)[0]["state"] == "empty"


# ============================================================================
# O08: Effective glare denominator & per-frame history verification
# ============================================================================


def test_o08_glare_effective_denominator_and_per_frame_history() -> None:
    # 1) Exact review-05 O08 arithmetic: 10,000 px total, 2,000 verified glare (effective=8,000).
    tile = np.full((100, 100, 3), 128, dtype=np.uint8)
    glare = np.zeros((100, 100), dtype=np.uint8)
    glare[:20, :] = 255  # 2,000 glare pixels
    tile[:20, :] = 255

    # 600 extra clipped pixels -> 600 / 8000 = 7.5% > 7% -> REJECT in both table_vision & seg_light!
    tile_600 = tile.copy()
    tile_600[20:26, :100] = 255
    s600 = table_vision.effective_clip_stats(tile_600, glare)
    assert s600["effective_px"] == 8000 and s600["effective_clip_pct"] == pytest.approx(7.5, abs=1e-6)
    profile = {"gain_bgr": [1, 1, 1], "target_gray": 128, "max_clip_pct": 7.0, "max_cast_pct": 25.0}
    rep600 = seg_light._measure(tile_600, profile, glare=glare)
    assert not rep600["ok"] and rep600["clip_pct"] == pytest.approx(7.5, abs=0.05) and "过曝" in rep600["reason"]

    # 560 extra clipped pixels -> 560 / 8000 = 7.0% <= 7% -> PASS clip gate!
    tile_560 = tile.copy()
    tile_560[20:25, :100] = 255
    tile_560[25, :60] = 255
    s560 = table_vision.effective_clip_stats(tile_560, glare)
    assert s560["effective_clip_pct"] == pytest.approx(7.0, abs=1e-6)
    rep560 = seg_light._measure(tile_560, profile, glare=glare)
    assert rep560["clip_pct"] == pytest.approx(7.0, abs=0.05) and rep560["reason"] != "分区过曝"

    # Zero effective area -> insufficient=True, refused!
    all_glare = np.full((100, 100), 255, dtype=np.uint8)
    s_zero = table_vision.effective_clip_stats(tile, all_glare)
    assert s_zero["insufficient"] is True and s_zero["effective_px"] == 0
    rep_zero = seg_light._measure(tile, profile, glare=all_glare)
    assert not rep_zero["ok"] and "有效区域不足" in rep_zero["reason"]

    # 2) Earlier history frames with extra non-glare overexposure MUST NOT enter _contest_history.
    # Use a realistic soft-shoulder glare strip crossing out of the pick zone (so pick_lighting.glare verifies it),
    # and add extra non-glare overexposure ONLY on prior frame index 2 (inside sample.exposures[-3:-1]).
    cfg = _r1_curved_tray_cfg()
    sim = table_sim.TableSimulation(cfg)
    sim.set_stones([("green", [215.0, -130.0])])
    clean = sim.render_front()
    board = table_vision.locate(clean, cfg["table"])
    k, dist = table_vision._camera(cfg["table"])
    pick_pts = table_vision._zones(cfg["table"])[0][1][:4]
    pick_uv = cv2.projectPoints(
        np.column_stack([pick_pts, np.full(4, 20.0)]), np.asarray(board["rvec"]), np.asarray(board["tvec"]), k, dist
    )[0][:, 0, :]
    px0, py0 = int(pick_uv[:, 0].min()), int(pick_uv[:, 1].min())
    px1, py1 = int(pick_uv[:, 0].max()), int(pick_uv[:, 1].max())
    # Paint a long vertical soft-shoulder light strip at x_mm=138 (clear of markers 0, 1 and 7),
    # crossing cleanly past BOTH top (-39) and bottom (-216) edges of the rectified pick zone.
    strip_pts = np.array([[138.0, 2.0, 20.0], [138.0, -238.0, 20.0]], dtype=float)
    strip_uv = cv2.projectPoints(
        strip_pts, np.asarray(board["rvec"]), np.asarray(board["tvec"]), k, dist
    )[0][:, 0, :]
    strip_cx = int(round(float(strip_uv[:, 0].mean())))
    y_top = max(5, int(round(float(strip_uv[:, 1].min()))))
    y_bot = min(475, int(round(float(strip_uv[:, 1].max()))))
    glared = clean.copy()
    x0_b, x1_b = max(0, strip_cx - 22), min(640, strip_cx + 23)
    xs = np.arange(x0_b, x1_b)
    d_x = np.abs(xs - strip_cx)
    weight = np.clip((13.0 - d_x) / 6.0, 0.0, 1.0)
    target_val = np.rint(216.0 + (251.0 - 216.0) * weight)[None, :, None].astype(np.uint8)
    glared[y_top:y_bot, x0_b:x1_b] = np.maximum(glared[y_top:y_bot, x0_b:x1_b], target_val)
    # Keep gray_roi neutral so overall exposure stays valid and local_clip_only triggers cleanly.
    gu, gv, gw, gh = cfg["table"]["profiles"]["front_pick"]["gray_roi"]
    glared[gv : gv + gh, gu : gu + gw] = (180, 180, 180)
    blown_prior = glared.copy()
    blown_prior[py0 + 10 : py1 - 10, x1_b + 4 : px1 - 8] = 255
    seq = [glared, glared, blown_prior, glared, glared]
    sample = table_vision.sample_front(iter(seq).__next__, cfg["table"])
    _, rt, _, q = table_vision.prepare_front(sample, cfg)
    assert q["front_pick"]["ok"] and q["front_pick"]["reflection_verified"]
    earlier = rt["_contest_history"][2]
    # Frame index 2 (blown_prior) fails per-frame effective clip check and is excluded; index 3 passes -> len == 1!
    assert len(earlier) == 1


# ============================================================================
# O09: Synthetic burst regression + conditional 2026-12-30 live capture check
# ============================================================================


def test_o09_synthetic_burst_and_conditional_real_replay() -> None:
    cfg = _r1_curved_tray_cfg()
    sim = table_sim.TableSimulation(cfg)
    sim.set_stones([("green", [165.0, -160.0]), ("brown", [208.0, -115.0])])
    # Pre-occupy slot 3 with a rose-purple stone, matching field conditions.
    sim.tray_stones[3] = [{"color": "red", "paint": table_sim.CONTEST_PAINT["red"], "radius_mm": 16.0}]
    frames = [sim.render_front() for _ in range(5)]
    sample = table_vision.sample_front(iter(frames).__next__, cfg["table"])
    view, rt, board, quality = table_vision.prepare_front(sample, cfg)
    assert board["max_error_mm"] <= cfg["table"]["board_tol_mm"]
    assert quality["front_pick"]["ok"]
    slots = fixed_vision.observed_slots(view, rt)
    assert [s["state"] for s in slots] == ["empty", "empty", "occupied"]
    assert slots[2]["color"] == "red"

    # Also replay real 2026-12-30 photos & GPT counterexamples when present locally.
    studio = Path(__file__).resolve().parents[2] / "studio"
    f1 = studio / "data" / "auto_capture" / "2026-12-30" / "front" / "085654_130303_failure_7287119d.png"
    f2 = studio / "data" / "auto_capture" / "2026-12-30" / "front" / "085758_087362_failure_7a51c910.png"
    cfg_path = studio / "data" / "color_sort.json"
    if cfg_path.exists() and f1.exists() and f2.exists():
        saved = json.loads(cfg_path.read_text(encoding="utf-8"))
        real_cfg = color_sort.validate_config(color_sort.SortConfig.model_validate(saved["config"]))
        imgs = [cv2.imread(str(f1)), cv2.imread(str(f2))]
        ababb = table_vision.sample_front(iter([imgs[0], imgs[1], imgs[0], imgs[1], imgs[1]]).__next__, real_cfg["table"])
        rv, rrt, _, rq = table_vision.prepare_front(ababb, real_cfg)
        assert rq["front_pick"]["ok"] and rq["front_pick"]["reflection_verified"]
        assert rq["front_pick"]["effective_area_px"] > 0 and rq["front_pick"]["glare_excluded_clip_pct"] == 0.0
        rslots = fixed_vision.observed_slots(rv, rrt)
        assert [s["state"] for s in rslots] == ["empty", "empty", "occupied"]
        assert all(s["present"] is True for s in rslots)
        scfg = {**rrt, "place": rrt["drop_zones"][1], "table": {**rrt["table"], "fixed_drop": {"xy": rrt["table"]["destinations"][0]["xy"]}}}
        dest, _, _ = fixed_vision._area(scfg, geometry_only=True)
        bx, by, bw, bh = dest["box"]
        for fill in ((140, 140, 140), (160, 120, 100), (18, 18, 18)):
            mod = rv.copy()
            mod[by : by + bh, bx : bx + bw] = fill
            row0 = fixed_vision.observed_slots(mod, rrt)[0]
            assert row0["state"] != "empty" and row0["present"] is False and row0["obstruction"] is True


# ============================================================================
# O10: Mid-transfer camera dropout recovery & single-release idempotency
# ============================================================================


def test_o10_dropout_recovery_and_single_release_idempotency() -> None:
    cfg = _r1_curved_tray_cfg()
    # 1) Dropout during 释放前缓降 recovers cleanly with exactly 1 release and positive rim clearance.
    arm = table_sim.TableSimulation(cfg)
    arm.set_stones([("green", [185.0, -130.0])])
    send = arm.sort_segment
    interrupted = []

    def drop_once(frames, guard, feedback):
        if arm.result["step"] == "释放前缓降" and not interrupted:
            send(frames[:2], guard, feedback)
            interrupted.append(arm.writes)
            raise sort_camera.CameraGap("夹爪摄像头画面已中断")
        return send(frames, guard, feedback)

    arm.sort_segment = drop_once
    res = arm.run()
    assert interrupted and res["phase"] == "completed", res["message"]
    assert arm.grasp_attempts == arm.release_cmd_count == arm.release_count == 1
    assert len(arm.release_events) == 1
    ev = arm.release_events[0]
    assert ev["detached"] is True
    assert ev["independent_rim_clearance_mm"] > 5.0
    assert ev["independent_contained"] is True

    # 2) The jaws opened, but a missing landing must not count as a verified delivery.
    sticky = table_sim.TableSimulation(cfg, scenario="sticky")
    sticky.set_stones([("green", [185.0, -130.0])])
    res_sticky = sticky.run()
    assert res_sticky["phase"] == "error" and res_sticky["possible_load"] is False
    assert res_sticky["verification"]["jaw_open"] and res_sticky["verification"]["tray_frames"] < 2
    assert sticky.release_cmd_count == 1 and sticky.release_count == 1
    assert sticky.release_events[0]["detached"] is False
