"""Geometry previews never authorise motion. Synthetic cameras and in-memory OEM USB only."""

from __future__ import annotations

from copy import deepcopy

import pytest

from lerobot.motors.nexarm.nexarm import CMD_WRITE_POS
from tests.robots.test_nexarm_contest_joint import _wait
from tests.robots.test_nexarm_fixed_joint import fixed, rig  # noqa: F401
from tests.robots.test_nexarm_fixed_pick_gateway import PICK, approved  # noqa: F401

pytestmark = [pytest.mark.base, pytest.mark.parametrize("fixed", ["r1", "r2"], indirect=True)]


@pytest.fixture(autouse=True)
def _isolated_gateway(monkeypatch, tmp_path, request):
    monkeypatch.setattr("backend.server.PROJECT_ENV", tmp_path / ".env")
    monkeypatch.setenv("NEXARM_DEFAULT_SCENE", "open_table")
    monkeypatch.setenv("NEXARM_FIXED_PICK_MODE", "true" if "approved" in request.fixturenames else "false")


def _tint_overhead(station, patch) -> list[int]:
    """Strong, uniform colour cast leaves marker contrast and the entire board intact."""
    render = station.render
    frames = []

    def tinted(front):
        frame = render(front)
        if front:
            frame = frame.copy()
            frame[:, :, 0] //= 2
            frames.append(station.sim.history.count(CMD_WRITE_POS))
        return frame

    patch.setattr(station, "render", tinted)
    return frames


def _blocked(station, scene, frames: list[int]) -> None:
    result = _wait(station)
    station.mgr._motion_thread.join(5)
    assert not station.mgr._motion_thread.is_alive()
    assert result["phase"] == "error", result["message"]
    assert "全景取料" in result["message"] and "偏色" in result["message"]
    assert frames and not any(frames)
    assert CMD_WRITE_POS not in station.sim.history
    assert not scene.grasp_attempts and not scene.release_count


@pytest.mark.parametrize("relaxed", [False, True], ids=["strict", "continuous"])
def test_geometry_can_be_saved_but_auto_reads_again_before_writing(rig, fixed, monkeypatch, relaxed):  # noqa: F811
    fixed.set_stones([("green", PICK)])
    draft = deepcopy(fixed.cfg)
    draft["collision_only_mode"] = relaxed
    draft["table"]["surveyed"] = False
    with monkeypatch.context() as patch:
        frames = _tint_overhead(rig, patch)
        check = rig.post("board/check", config=draft, simulate=False)
        assert check.status_code == 200, check.text[:300]
        report = check.json()
        assert report["geometry_ok"] and not report["lighting_ok"] and not report["simulated"]
        assert report["board"] and report["raw_image"] and report["image"]
        assert not report["quality"]["front_pick"]["reference_ok"]
        assert all(slot["state"] == "unknown" for slot in report["all_slots"])
        assert rig.post("calibrate", config=draft, confirmed=True).status_code == 409
        draft["table"]["surveyed"] = True
        saved = rig.post("calibrate", config=draft, confirmed=True)
        assert saved.status_code == 200, saved.text[:300]
        state = saved.json()
        assert state["collision_only_mode"] is relaxed
        assert not state["scan_id"] and not state["plan_id"]
        request = {"colors": ["green"], "calibration_id": state["calibration_id"], "confirmed": True}
        frames.clear()
        assert rig.post("auto", **request).status_code == 200
        _blocked(rig, fixed, frames)

    # Restoring the camera alone cannot restart the task. A new request must
    # obtain valid pixels with the unchanged geometry and the same calibration ID.
    assert CMD_WRITE_POS not in rig.sim.history
    scan = rig.post("scan", color="green")
    assert scan.status_code == 200, scan.text[:300]
    observation = scan.json()
    assert observation["calibration_id"] == request["calibration_id"]
    assert observation["scan_id"] and observation["quality"]["front_pick"]["reference_ok"]
    assert CMD_WRITE_POS not in rig.sim.history
    assert rig.post("auto", **request).status_code == 200
    completed = _wait(rig)
    assert completed["phase"] == "completed", completed["message"]
    assert fixed.grasp_attempts == fixed.release_count == 1
    assert CMD_WRITE_POS in rig.sim.history


def test_manual_start_rechecks_light_after_good_preflight(rig, fixed, monkeypatch):  # noqa: F811
    fixed.set_stones([("green", PICK)])
    observation = rig.post("scan", color="green").json()
    assert observation["scan_id"], observation["message"]
    assert rig.post("plan", scan_id=observation["scan_id"]).status_code == 200
    ready = _wait(rig)
    assert ready["phase"] == "ready", ready["message"]
    frames = _tint_overhead(rig, monkeypatch)
    assert rig.post("start", plan_id=ready["plan_id"], confirmed=True).status_code == 200
    _blocked(rig, fixed, frames)
    assert rig.post("start", plan_id=ready["plan_id"], confirmed=True).status_code == 409


def test_taught_route_cannot_treat_bad_reference_as_missing_tags(rig, fixed, approved, monkeypatch):  # noqa: F811
    frames = _tint_overhead(rig, monkeypatch)
    assert rig.post("auto", **approved).status_code == 200
    _blocked(rig, fixed, frames)
    assert not any(warning["code"] == "front_view" for warning in rig.task.status()["warnings"])
