"""Offline contracts for persistent numbered workstations and independent round ownership."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from studio.backend.color_sort import ColorSort
from studio.backend.sort_round import SortRound, Unavailable, for_color
from studio.backend.table_config import fixed_template
from studio.backend.table_reach import grid
from tests.robots.test_nexarm_contest_vision import numbered_layout
from tests.robots.test_nexarm_open_table import offline  # noqa: F401

pytestmark = pytest.mark.base


def _save(api, cfg):
    response = api.post("calibrate", json={"config": cfg, "confirmed": True})
    assert response.status_code == 200, response.text
    return response.json()


def test_migrate_and_reassign_without_overwriting_old_geometry_or_opening_devices(offline):
    api, task = offline
    old = fixed_template()
    old["table"]["surveyed"] = True
    saved = _save(api, old)
    original = task.path.read_bytes()
    numbered = numbered_layout(deepcopy(old))
    review = api.post("board/check", json={"config": numbered, "simulate": True}).json()
    assert task.path.read_bytes() == original
    assert [row["id"] for row in review["all_slots"]] == [1, 2, 3]
    assert all(len(row["uv"]) == 2 for row in review["all_slots"])
    first = _save(api, numbered)
    assert (task.path.parent / "color_sort_corner_fixed_before_numbered.json").read_bytes() == original
    slots = numbered["table"]["destinations"]
    locations = [row["xy"] for row in slots]
    slots[0]["color"], slots[1]["color"] = slots[1]["color"], slots[0]["color"]
    second = _save(api, numbered)
    assert len({first["calibration_id"], second["calibration_id"], saved["calibration_id"]}) == 3
    stale = dict(
        colors=["green"], confirmed=True,
        calibration_id=first["calibration_id"], control_version=second["control_version"],
    )
    assert api.post("auto", json=stale).status_code == 409
    restored = ColorSort(task.bus, object(), task.hardware, None)
    assert not restored.status().get("review_reason")
    loaded = restored.status()["config"]
    assert grid(loaded, 0)[1] == locations
    assert for_color(loaded, "green")["table"]["fixed_drop"]["xy"] == slots[1]["xy"]
    assert for_color(loaded, "red")["table"]["fixed_drop"]["xy"] == slots[0]["xy"]
    assert loaded == second["config"] and loaded["wrist"] == saved["config"]["wrist"]
    restored.hardware = lambda: SimpleNamespace(front_cam=9, wrist_cam=1)
    assert "双摄设备" in restored.status()["review_reason"]
    assert restored.status()["config"] == loaded


@pytest.mark.parametrize("problem", ["duplicate", "overlap", "color", "outside", "default", "unmapped"])
def test_invalid_numbering_does_not_invalidate_saved_layout(offline, problem):
    api, task = offline
    cfg = numbered_layout(fixed_template())
    _save(api, cfg)
    saved = task.path.read_bytes()
    slots = cfg["table"]["destinations"]
    if problem == "duplicate":
        slots[1]["id"] = 1
    if problem == "overlap":
        slots[1]["xy"] = [21, -185]
    if problem == "color":
        slots[1]["color"] = "green"
    if problem == "outside":
        slots[1]["xy"] = [210, -444]
    if problem == "default":
        cfg["table"]["fixed_drop"]["xy"] = list(slots[1]["xy"])
    if problem == "unmapped":
        del cfg["table"]["fixed_drop"]
    assert api.post("calibrate", json={"config": cfg, "confirmed": True}).status_code == 409
    assert task.path.read_bytes() == saved


@pytest.mark.parametrize("selection", [
    {}, {"colors": []}, {"colors": ["red", "red"]}, {"colors": ["white"]},
    {"color": "green", "colors": ["green"]},
])
def test_bad_selection_never_reserves_motion(offline, selection):
    api, task = offline
    saved = _save(api, numbered_layout(fixed_template()))
    req = dict(
        confirmed=True, calibration_id=saved["calibration_id"],
        control_version=saved["control_version"], **selection,
    )
    assert api.post("auto", json=req).status_code in (409, 422)
    assert task.status()["phase"] == "idle" and not task.busy()


def test_round_freezes_completed_items_and_cancellation_suppresses_final_recheck():
    cfg = numbered_layout(fixed_template())
    batch = SortRound(cfg, ["brown", "red", "green"])
    seen = []

    def perform(item):
        seen.append(item["color"])
        if item["color"] == "red":
            raise Unavailable("占用")

    def guard():
        if len(seen) == 3:
            raise RuntimeError("停止任务")

    with pytest.raises(RuntimeError, match="停止任务"):
        batch.run(perform, guard, lambda **_: None)
    assert seen == ["green", "red", "brown"]
    result = batch.interrupt("停止任务")
    assert [item["state"] for item in result["items"]] == ["completed", "interrupted", "interrupted"]
    assert not any(item["rechecks"] for item in result["items"])


def test_running_round_cannot_be_replaced_by_scan_or_save(offline):
    api, task = offline
    cfg = numbered_layout(fixed_template())
    _save(api, cfg)
    saved = task.path.read_bytes()
    task.state.update(phase="running")
    assert api.post("scan", json={"color": "green"}).status_code == 409
    assert api.post("calibrate", json={"config": cfg, "confirmed": True}).status_code == 409
    assert task.path.read_bytes() == saved and task.busy()


def test_gateway_restart_preserves_unresolved_load_across_calibration_and_observations(offline):
    api, task = offline
    saved = _save(api, numbered_layout(fixed_template()))
    task.bus.sort_source = lambda: (1, None)
    task.publish(possible_load=True)
    task.clear_observation("重新识别")
    restarted = ColorSort(task.bus, object(), task.hardware, None)
    assert restarted.status()["possible_load"]
    req = dict(
        confirmed=True, colors=["green"],
        calibration_id=saved["calibration_id"], control_version=task.status()["control_version"],
    )
    assert api.post("auto", json=req).status_code == 409
    with pytest.raises(ValueError, match="空爪"):
        restarted._confirm_empty(False)
    load_id = restarted.status()["load_id"]
    with pytest.raises(ValueError):
        restarted._confirm_empty(True)
    assert restarted.status()["load_id"] == load_id and restarted.load_marker.exists()
    restarted._confirm_empty(True, load_id)
    assert not ColorSort(task.bus, object(), task.hardware, None).status()["possible_load"]


def test_confirmed_delivery_survives_cancellation_between_items():
    cfg = numbered_layout(fixed_template())
    batch = SortRound(cfg, ["green", "red"])
    first = cfg["table"]["destinations"][0]

    def guard():
        if batch.delivered:
            raise RuntimeError("急停")

    def perform(item):
        batch.remember(first, {"cleared": True, "landed_xy": first["xy"]}, 22)

    with pytest.raises(RuntimeError, match="急停"):
        batch.run(perform, guard, lambda **_: None)
    assert [item["state"] for item in batch.interrupt("急停")["items"]] == ["completed", "interrupted"]
