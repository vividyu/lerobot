"""Gateway startup, survey isolation and cross-revision rejection without real devices."""

import json

import pytest

from tests.robots.test_nexarm_default_scene import SORT, studio  # noqa: F401

pytestmark = pytest.mark.base


def _template(api, layout):
    reply = api.get(f"{SORT}/template", params={"layout": layout, "fixed": True})
    assert reply.status_code == 200, reply.text
    cfg = reply.json()
    assert cfg["table"]["board_model"] == f"u_{layout}"
    assert not cfg["table"]["surveyed"]
    return cfg


def _confirm(api, cfg):
    cfg["table"]["surveyed"] = True
    result = api.post(f"{SORT}/calibrate", json={"config": cfg, "confirmed": True})
    assert result.status_code == 200, result.text
    return result.json()["calibration_id"]


def _restore(api, layout):
    params = {"layout": layout, "fixed": True}
    return api.get(f"{SORT}/saved-layout", params=params).json()["config"]


def test_r2_upgrade_keeps_r1_offline_until_explicit_calibration(studio, tmp_path):  # noqa: F811
    env = tmp_path / ".env"
    survey = tmp_path / "color_sort.json"
    with studio("open_table") as api:
        original = _template(api, "r1")
        old = _confirm(api, original)
    before = survey.read_bytes()
    env.write_text("NEXARM_DEFAULT_SCENE=open_table\nNEXARM_DEFAULT_BOARD=R2\n", encoding="utf-8")
    with studio() as api:
        state = api.get(f"{SORT}/status").json()
        assert state["config"] is None and not state["calibration_id"] and "R2" in state["message"]
        assert _restore(api, "r1") == original and _restore(api, "r2") is None
        cfg = _template(api, "r2")
        assert api.get("/api/health").json()["scene_preview"] == cfg["table"]
        assert api.post(f"{SORT}/calibrate", json={"config": cfg, "confirmed": True}).status_code == 409
        assert api.post(f"{SORT}/scan", json={"color": "green"}).status_code == 409
        assert survey.read_bytes() == before
        new = _confirm(api, cfg)
        assert new and old != new
        assert json.loads((tmp_path / "color_sort_r1_fixed.json").read_bytes()) == json.loads(before)
        version = api.get(f"{SORT}/status").json()["control_version"]
        body = {"calibration_id": old, "colors": ["green"], "confirmed": True, "control_version": version}
        assert api.post(f"{SORT}/auto", json=body).status_code == 409
    with studio() as api:
        assert api.get(f"{SORT}/status").json()["calibration_id"] == new
        assert api.get("/api/health").json()["sort_table"] == cfg["table"]
        assert _restore(api, "r1") == original and _restore(api, "r2") == cfg
        _confirm(api, original)
        assert _restore(api, "r2") == cfg
    assert json.loads((tmp_path / "color_sort_r2_fixed.json").read_bytes())["config"] == cfg


def test_r1_explicit_selection_still_uses_original_board(studio, tmp_path, monkeypatch):  # noqa: F811
    (tmp_path / ".env").write_text("NEXARM_DEFAULT_SCENE=open_table\nNEXARM_DEFAULT_BOARD=r2\n")
    monkeypatch.setenv("NEXARM_DEFAULT_BOARD", "r1")
    with studio() as api:
        assert api.get("/api/health").json()["scene_preview"] == _template(api, "r1")["table"]
        _confirm(api, _template(api, "r1"))
    with studio() as api:
        assert api.get("/api/health").json()["sort_table"]["board_model"] == "u_r1"


def test_r1_pose_and_plan_never_apply_to_r2_with_the_same_nine_tags(studio, tmp_path):  # noqa: F811
    with studio("open_table") as api:
        task = api.app.state.color_sort
        first, second = _template(api, "r1"), _template(api, "r2")
        assert first["table"]["marker_xy"] == second["table"]["marker_xy"]
        _confirm(api, first)
        pose = task.fixed_pick.pose_path
        plan = task.fixed_pick.plan_path
        pose.write_bytes(b"R1-station-pose")
        plan.write_bytes(b"R1-station-plan")
        _confirm(api, second)
        assert task.fixed_pick.pose_path == tmp_path / "fixed_pick_r2_pose.json"
        assert task.fixed_pick.plan_path == tmp_path / "fixed_pick_r2_plan.json"
        flag = task.status()["fixed_pick"]
        assert flag["available"] and not flag["taught"] and not flag["ready"]
        assert api.get(f"{SORT}/fixed/preview").status_code == 409
        assert pose.read_bytes() == b"R1-station-pose" and plan.read_bytes() == b"R1-station-plan"
