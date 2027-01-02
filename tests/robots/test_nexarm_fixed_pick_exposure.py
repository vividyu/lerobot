"""A bad pickup image must not hide a visible unsafe destination (simulated OEM USB only)."""

import cv2
import numpy as np
import pytest

from lerobot.motors.nexarm.nexarm import CMD_WRITE_POS
from studio.backend import r1_tray
from tests.robots.test_nexarm_contest_joint import _wait
from tests.robots.test_nexarm_fixed_joint import fixed, rig  # noqa: F401
from tests.robots.test_nexarm_fixed_pick_gateway import (
    PRESET_PICK,
    _ready_station,
    _studio_defaults,  # noqa: F401
    _with_pulses,
    approved,  # noqa: F401
)

# The gateway fixtures above add Studio to sys.path and use this module for the live request.
# isort: split
from backend import table_vision

pytestmark = [pytest.mark.base, pytest.mark.parametrize("fixed", ["r1", "r2"], indirect=True)]


def _plan(rig, fixed, tmp_path) -> dict:  # noqa: F811
    saved = rig.post("calibrate", config=fixed.cfg, confirmed=True)
    assert saved.status_code == 200, saved.text
    assert saved.json()["collision_only_mode"] is fixed.cfg["collision_only_mode"]
    body = _ready_station(rig, fixed, tmp_path)
    fixed.set_stones([("green", PRESET_PICK)])
    token = rig.task.status()["fixed_pick"]["planning_token"]
    plan = _with_pulses(rig, rig.post, "fixed/plan", planning_token=token, **body)
    assert plan.status_code == 200, plan.text
    return dict(
        **body,
        fixed_plan_id=plan.json()["plan_id"],
        control_version=rig.task.status()["control_version"],
        confirmed=True,
        confirmed_empty=True,
    )


@pytest.mark.parametrize("fault", ["occupied", "missing", "shifted", "covered", "empty"])
def test_glare_in_pick_zone_cannot_hide_target_tray(rig, fixed, tmp_path, monkeypatch, fault):  # noqa: F811
    fixed.cfg["collision_only_mode"] = False
    if fault in ("missing", "shifted", "covered"):
        fixed.table.update(
            contest_stones=True, contest_third="taupe", colored_trays=True, **r1_tray.CURVED_BOWL_PRESET
        )
        fixed.cfg["place_z"] = 34.0 + fixed.table["corner"]["surface_z_mm"]
    request = _plan(rig, fixed, tmp_path)

    if fault == "occupied":
        fixed.scenario = "occupied"
    elif fault == "missing":
        fixed.tray_missing.add(1)
    elif fault == "shifted":
        fixed.tray_shift_mm[1] = (18.0, 0.0)
    elif fault == "covered":
        fixed.tray_cover[1] = (30, 30, 30)

    render = fixed.render_front
    centre = {"u_r1": (324, 158), "u_r2": (313, 150)}[fixed.table["board_model"]]

    def overexposed():
        frame = render()
        cv2.circle(frame, centre, 25, (255, 255, 255), -1)
        return frame

    monkeypatch.setattr(fixed, "render_front", overexposed)
    accepted = rig.post("fixed/start", **request)
    assert accepted.status_code == 200, accepted.text
    result = _wait(rig)
    if fault == "empty":
        assert result["phase"] == "completed", result["message"]
        assert any(note["code"] == "front_view" for note in result["warnings"])
        assert fixed.grasp_attempts == fixed.release_count == 1
    else:
        assert result["phase"] == "error", result["message"]
        assert CMD_WRITE_POS not in rig.sim.history
        assert fixed.grasp_attempts == fixed.release_count == 0
        assert result["scene"]["reason"] in result["message"]
    assert result["board"]
    quality = result["quality"]["front_pick"]
    assert quality["reference_ok"] and quality["local_clip_only"]
    assert result["scene"]["slots"]


@pytest.mark.parametrize("fault", ["blur", "glare", "cast"])
def test_continuous_mode_needs_verified_destination(rig, fixed, tmp_path, monkeypatch, fault):  # noqa: F811
    fixed.cfg["collision_only_mode"] = True
    if fault == "blur":
        # The same empty-looking pixels fail only the destination's configured focus threshold.
        fixed.table["profiles"]["front_place"]["min_sharpness"] = 10000
    request = _plan(rig, fixed, tmp_path)
    render = fixed.render_front
    if fault == "glare":
        board = table_vision.locate(render(), fixed.table)
        xyz = np.array([[*fixed.destination, fixed.table["stone_height_mm"]]], dtype=float)
        uv, _ = cv2.projectPoints(
            xyz, np.asarray(board["rvec"]), np.asarray(board["tvec"]), *table_vision._camera(fixed.table)
        )
        centre = tuple(np.rint(uv[0, 0]).astype(int))

    def impaired():
        frame = render()
        if fault == "glare":
            cv2.circle(frame, centre, 16, (255, 255, 255), -1)
        elif fault == "cast":
            frame[:, :, 0] //= 2
        return frame

    monkeypatch.setattr(fixed, "render_front", impaired)
    accepted = rig.post("fixed/start", **request)
    assert accepted.status_code == 200, accepted.text
    result = _wait(rig)
    assert result["phase"] == "error", result["message"]
    assert CMD_WRITE_POS not in rig.sim.history
    assert fixed.grasp_attempts == fixed.release_count == 0
    if fault == "cast":
        assert "偏色" in result["message"]
    else:
        report = result["quality"]["front_place"]
        assert not report["ok"] and report["reference_ok"]
        assert ("过曝" if fault == "glare" else "模糊") in report["reason"]


def test_registered_tray_focus_failure_is_not_a_missing_marker(rig, fixed, approved, monkeypatch):  # noqa: F811
    lighting = table_vision._lighting

    def blurred_tray(frame, table, context, **kwargs):
        if context == "front_place":
            assert kwargs["board"]
            raise table_vision.FocusError("目标盘画面失焦")
        return lighting(frame, table, context, **kwargs)

    monkeypatch.setattr(table_vision, "_lighting", blurred_tray)
    accepted = rig.post("fixed/start", **approved)
    assert accepted.status_code == 200, accepted.text
    result = _wait(rig)
    assert result["phase"] == "error" and "目标盘画面失焦" in result["message"]
    assert CMD_WRITE_POS not in rig.sim.history
    assert fixed.grasp_attempts == fixed.release_count == 0
