"""OEM C++ follower joint simulation acceptance suite J01–J08 for R1 physical curved trays.

Uses the real compiled OEM simulator binary, in-memory serial bridge, temporary Studio gateway,
and synthetic cameras only. No real COM ports or real USB cameras are ever accessed.
"""

from __future__ import annotations

import math
import os
import struct
import time

import pytest

from lerobot.motors.nexarm.nexarm import CMD_WRITE_POS
from studio.backend import fixed_vision, r1_tray, sort_camera, table_vision
from studio.backend.table_sim import CONTEST_PAINT, TableSimulation
from tests.robots import test_nexarm_v1 as v1
from tests.robots.test_nexarm_color_joint import Scene
from tests.robots.test_nexarm_contest_joint import _approve as _approve_round, _wait
from tests.robots.test_nexarm_fixed_joint import fixed, rig  # noqa: F401
from tests.robots.test_nexarm_folded_open import _goals, _standby

pytestmark = pytest.mark.base


def _open_standby(rig, fixed):
    _standby(rig, fixed)
    fixed.q = [970, 3047, 1071, 2071, 2058, 1200]
    rig.sim.step("POSE " + " ".join(map(str, fixed.q)))


def _approve(rig, fixed, stones, colors):
    return _approve_round(rig, fixed, stones, colors, allow_folded_open=True)


def _configure_curved_bowls(
    scene: TableSimulation,
    *,
    overrides: dict | None = None,
    slot_overrides: dict[int, dict] | None = None,
) -> None:
    scene.table.update(
        surveyed=True,
        contest_stones=True,
        contest_third="taupe",
        colored_trays=True,
        **r1_tray.CURVED_BOWL_PRESET,
    )
    if overrides:
        scene.table.update(overrides)
    if slot_overrides:
        for slot in scene.table["destinations"]:
            if slot["id"] in slot_overrides:
                slot.update(slot_overrides[slot["id"]])
    scene.cfg["place_z"] = 34.0 + scene.table["corner"]["surface_z_mm"]


def _assert_independent_deliveries(scene: TableSimulation, expected_slots: list[int]) -> None:
    assert len(scene.release_events) == len(expected_slots)
    assert [ev["slot_id"] for ev in scene.release_events] == expected_slots
    for ev in scene.release_events:
        assert ev["detached"] is True, ev
        assert ev["independent_rim_clearance_mm"] is not None and ev["independent_rim_clearance_mm"] > 5.0, ev
        assert ev["independent_contained"] is True, ev


# ============================================================================
# J01: Two stones from standby (green -> 1, brown -> 3) with leader radio noise
# ============================================================================


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
@pytest.mark.parametrize("run_idx,realtime", [(1, False), (2, False), (3, True)], ids=["fast-1", "fast-2", "realtime"])
def test_j01_two_stones_curved_bowls_with_leader_interference(
    rig: Scene, fixed: TableSimulation, monkeypatch: pytest.MonkeyPatch, run_idx: int, realtime: bool  # noqa: F811
) -> None:
    if realtime:
        monkeypatch.setenv("NEXARM_COLOR_REALTIME", "1")
    _standby(rig, fixed)
    _configure_curved_bowls(fixed)
    stones = [("green", [164.0, -180.0]), ("brown", [219.0, -95.0])]
    fixed.set_stones(stones)
    saved = rig.post("calibrate", config=fixed.cfg, confirmed=True)
    assert saved.status_code == 200, saved.text[:300]
    # Inject leader radio packets before and during execution; PC control must ignore them.
    rig.sim.step(v1.LEADER)
    accepted = rig.post(
        "auto",
        colors=["green", "brown"],
        calibration_id=saved.json()["calibration_id"],
        confirmed=True,
        allow_folded_open=True,
    )
    assert accepted.status_code == 200, accepted.text[:300]
    # Inject another leader frame mid-round while polling.
    rig.sim.step(v1.LEADER)
    result = _wait(rig)
    assert result["phase"] == "completed", (result["step"], result["message"], result["batch"])
    assert [(i["number"], i["state"]) for i in result["batch"]["items"]] == [(1, "completed"), (3, "completed")], result["batch"]
    assert fixed.grasp_attempts == fixed.release_cmd_count == fixed.release_count == 2
    assert not result["possible_load"] and not fixed.grasped
    _assert_independent_deliveries(fixed, [1, 3])
    # Slot 2 remains empty and undisturbed.
    img, rt, *_ = table_vision.prepare_front(fixed.render_front(), fixed.cfg)
    slots = fixed_vision.observed_slots(img, rt)
    assert [s["state"] for s in slots] == ["occupied", "empty", "occupied"]


# ============================================================================
# J02: Slot 3 pre-occupied -> persistent skip vs cleared before end-of-round recheck
# ============================================================================


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
@pytest.mark.parametrize("clear_before_recheck", [False, True])
def test_j02_slot3_occupied_skip_and_optional_recheck_recovery(
    rig: Scene, fixed: TableSimulation, clear_before_recheck: bool  # noqa: F811
) -> None:
    _standby(rig, fixed)
    _configure_curved_bowls(fixed)
    fixed.tray_stones[3] = [{"color": "red", "paint": CONTEST_PAINT["red"], "radius_mm": 16.0}]
    stones = [("green", [164.0, -180.0]), ("brown", [219.0, -95.0])]
    fixed.set_stones(stones)
    saved = rig.post("calibrate", config=fixed.cfg, confirmed=True)
    assert saved.status_code == 200, saved.text[:300]

    if clear_before_recheck:
        publish = rig.task.publish

        def maybe_clear(**updates) -> None:
            publish(**updates)
            batch = updates.get("batch") or {}
            items = {i["number"]: i["state"] for i in batch.get("items", [])}
            if items.get(1) == "completed" and items.get(3) in ("deferred", "pending"):
                fixed.tray_stones.pop(3, None)

        rig.task.publish = maybe_clear

    accepted = rig.post(
        "auto",
        colors=["green", "brown"],
        calibration_id=saved.json()["calibration_id"],
        confirmed=True,
        allow_folded_open=True,
    )
    assert accepted.status_code == 200, accepted.text[:300]
    result = _wait(rig)
    items = {i["number"]: i for i in result["batch"]["items"]}
    if clear_before_recheck:
        assert result["phase"] == "completed", result["message"]
        assert items[1]["state"] == "completed" and items[3]["state"] == "completed"
        assert fixed.grasp_attempts == fixed.release_cmd_count == fixed.release_count == 2
        _assert_independent_deliveries(fixed, [1, 3])
    else:
        assert items[1]["state"] == "completed"
        assert items[3]["state"] == "skipped" and items[3]["rechecks"] >= 1
        assert "占用" in items[3]["reason"]
        assert fixed.grasp_attempts == fixed.release_cmd_count == fixed.release_count == 1
        _assert_independent_deliveries(fixed, [1])


# ============================================================================
# J03: Three colours with distinct per-slot F, H, Rin & neighbor avoidance
# ============================================================================


@pytest.mark.parametrize("fixed", ["r1", "r2"], indirect=True)
@pytest.mark.parametrize("run_idx,realtime", [(1, False), (2, False), (3, True)], ids=["fast-1", "fast-2", "realtime"])
def test_j03_three_distinct_trays_and_delivered_neighbors(
    rig: Scene, fixed: TableSimulation, monkeypatch: pytest.MonkeyPatch, run_idx: int, realtime: bool  # noqa: F811
) -> None:
    if realtime:
        monkeypatch.setenv("NEXARM_COLOR_REALTIME", "1")
    _open_standby(rig, fixed)
    _configure_curved_bowls(
        fixed,
        slot_overrides={
            1: {"tray_radius_mm": 40.0, "inner_radius_mm": 35.0, "rim_height_mm": 20.0, "floor_height_mm": 3.0},
            2: {"tray_radius_mm": 41.0, "inner_radius_mm": 36.0, "rim_height_mm": 18.0, "floor_height_mm": 4.0},
            3: {"tray_radius_mm": 39.0, "inner_radius_mm": 34.0, "rim_height_mm": 16.0, "floor_height_mm": 2.0},
        },
    )
    stones = [("green", [145.0, -85.0]), ("red", [228.0, -85.0]), ("brown", [185.0, -172.0])]
    _approve(rig, fixed, stones, colors=["green", "red", "brown"])
    result = _wait(rig)
    assert result["phase"] == "completed", (result["step"], result["message"])
    assert [(i["number"], i["state"]) for i in result["batch"]["items"]] == [
        (1, "completed"), (2, "completed"), (3, "completed"),
    ]
    assert fixed.grasp_attempts == fixed.release_cmd_count == fixed.release_count == 3
    assert not result["possible_load"] and not fixed.grasped
    _assert_independent_deliveries(fixed, sorted([ev["slot_id"] for ev in fixed.release_events])
                                   if [ev["slot_id"] for ev in fixed.release_events] == sorted([ev["slot_id"] for ev in fixed.release_events])
                                   else [ev["slot_id"] for ev in fixed.release_events])
    assert set(ev["slot_id"] for ev in fixed.release_events) == {1, 2, 3}


# ============================================================================
# J04: False-feasible rejection (missing tray / cover / tight drop limit -> 0 CMD 97)
# ============================================================================


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
@pytest.mark.parametrize("fault", ["missing_tray", "flat_cover", "tight_drop"])
def test_j04_unfeasible_tray_never_writes_motion(rig: Scene, fixed: TableSimulation, fault: str) -> None:  # noqa: F811
    _open_standby(rig, fixed)
    if fault == "tight_drop":
        _configure_curved_bowls(fixed, overrides={"max_drop_mm": 18.0})
        fixed.set_stones([("green", [185.0, -130.0])])
        saved = rig.post("calibrate", config=fixed.cfg, confirmed=True)
        assert saved.status_code == 409 and "释放高度" in saved.text
        assert CMD_WRITE_POS not in rig.sim.history
        return

    _configure_curved_bowls(fixed)
    if fault == "missing_tray":
        fixed.tray_missing.add(1)
    else:
        fixed.tray_cover[1] = (140, 140, 140)
    _approve(rig, fixed, [("green", [185.0, -130.0])], colors=["green"])
    result = _wait(rig)
    assert result["batch"]["items"][0]["state"] == "skipped"
    assert fixed.grasp_attempts == fixed.release_cmd_count == fixed.release_count == 0
    assert CMD_WRITE_POS not in rig.sim.history


# ============================================================================
# J05: Transient camera dropout while loaded -> replans from measured pose & completes once
# ============================================================================


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
def test_j05_loaded_dropout_replans_and_completes_once(
    rig: Scene, fixed: TableSimulation, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    _open_standby(rig, fixed)
    _configure_curved_bowls(fixed)
    import sys

    pkg = rig.task.__class__.__module__.rsplit(".", 1)[0]
    cam_mod = sys.modules[f"{pkg}.sort_camera"]
    dropped = []
    orig_seg = rig.mgr.sort_segment

    def inject_gap(frames, guard, feedback, *args, **kwargs):
        step = rig.task.status().get("step")
        if step in ("搬运至 B 点", "释放前缓降", "下降至释放高度") and not dropped:
            dropped.append(step)
            orig_seg(frames[:2], guard, feedback, *args, **kwargs)
            raise cam_mod.CameraGap("夹爪摄像头画面已中断")
        return orig_seg(frames, guard, feedback, *args, **kwargs)

    monkeypatch.setattr(rig.mgr, "sort_segment", inject_gap)
    _approve(rig, fixed, [("green", [185.0, -130.0])], colors=["green"])
    result = _wait(rig)
    assert dropped and result["phase"] == "completed", (result["step"], result["message"])
    assert fixed.grasp_attempts == fixed.release_cmd_count == fixed.release_count == 1
    _assert_independent_deliveries(fixed, [1])


# ============================================================================
# J06: Post-release faults (rim perch / sticky stone) never report success or double-drop
# ============================================================================


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
@pytest.mark.parametrize("fault", ["rim", "sticky"])
def test_j06_post_release_rim_and_sticky_never_mark_completed(
    rig: Scene, fixed: TableSimulation, fault: str  # noqa: F811
) -> None:
    _open_standby(rig, fixed)
    fixed.scenario = fault
    _configure_curved_bowls(fixed)
    _approve(rig, fixed, [("green", [185.0, -130.0])], colors=["green"])
    result = _wait(rig)
    assert result["phase"] == "error", result
    assert result["possible_load"] is False
    assert result["verification"]["jaw_open"] and result["verification"]["tray_frames"] < 2
    assert fixed.release_cmd_count == 1 and fixed.release_count == 1
    if fault == "rim":
        assert "超出有效内半径" in result["message"]
        assert fixed.release_events[0]["independent_contained"] is False
    else:
        assert fixed.release_events[0]["detached"] is False


# ============================================================================
# J07: E-stop mid-transport stops further CMD 97 writes with no auto-resume
# ============================================================================


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
def test_j07_estop_mid_transfer_blocks_all_subsequent_writes(rig: Scene, fixed: TableSimulation) -> None:  # noqa: F811
    _open_standby(rig, fixed)
    _configure_curved_bowls(fixed)
    estop_writes: list[int] = []
    publish = rig.task.publish

    def trigger_estop(**updates) -> None:
        publish(**updates)
        if updates.get("step") == "搬运至 B 点" and not estop_writes:
            assert rig.api.post("/api/motion/estop").status_code == 200
            estop_writes.append(rig.sim.history.count(CMD_WRITE_POS))

    rig.task.publish = trigger_estop
    _approve(rig, fixed, [("green", [185.0, -130.0])], colors=["green"])
    result = _wait(rig)
    assert estop_writes, result
    assert result["phase"] in ("stopped", "error")
    assert fixed.release_cmd_count == 0 and fixed.release_count == 0
    # Allow at most 1 in-flight packet at exact estop trigger; zero writes after stabilization.
    after_wait = rig.sim.history.count(CMD_WRITE_POS)
    assert after_wait - estop_writes[0] <= 1
    time.sleep(0.25)
    assert rig.sim.history.count(CMD_WRITE_POS) == after_wait


# ============================================================================
# J08: Re-entrancy guard & stale calibration signature rejected after tray change
# ============================================================================


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
def test_j08_reentrancy_and_tray_change_invalidates_calibration_id(
    rig: Scene, fixed: TableSimulation  # noqa: F811
) -> None:
    _open_standby(rig, fixed)
    _configure_curved_bowls(fixed)
    fixed.set_stones([("green", [185.0, -130.0])])
    first_cal = rig.post("calibrate", config=fixed.cfg, confirmed=True)
    assert first_cal.status_code == 200
    old_id = first_cal.json()["calibration_id"]

    # Changing bowl height invalidates the previous calibration signature.
    fixed.cfg["table"]["rim_height_mm"] = 19.0
    second_cal = rig.post("calibrate", config=fixed.cfg, confirmed=True)
    assert second_cal.status_code == 200
    new_id = second_cal.json()["calibration_id"]
    assert new_id != old_id
    stale = rig.post("auto", colors=["green"], calibration_id=old_id, confirmed=True)
    assert stale.status_code == 409
    assert CMD_WRITE_POS not in rig.sim.history

    # Valid signature starts once and rejects double-click re-entry.
    ok = rig.post("auto", colors=["green"], calibration_id=new_id, confirmed=True, allow_folded_open=True)
    assert ok.status_code == 200
    dup = rig.post("auto", colors=["green"], calibration_id=new_id, confirmed=True)
    assert dup.status_code == 409
    result = _wait(rig)
    assert result["phase"] == "completed", result["message"]
    assert fixed.release_count == 1
