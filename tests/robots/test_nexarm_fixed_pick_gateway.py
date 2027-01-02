"""Run the prepared green-stone route through Studio, fake cameras and the C++ OEM follower."""

from __future__ import annotations

import asyncio
import json
import math
import os
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

from lerobot.motors.nexarm.nexarm import CMD_WRITE_POS
from studio.backend import photo_planner, r1_tray
from studio.backend.bus_manager import qt
from studio.backend.color_planner import ColorPlanner
from studio.backend.photo_pose import fingerprint, store
from studio.backend.sort_round import SortRound, for_color
from studio.backend.table_config import fixed_template
from studio.backend.table_sim import TableSimulation
from tests.robots import test_nexarm_v1 as v1
from tests.robots.test_nexarm_color_joint import PREFIX
from tests.robots.test_nexarm_contest_joint import _wait
from tests.robots.test_nexarm_default_scene import studio  # noqa: F401
from tests.robots.test_nexarm_fixed_joint import fixed, rig  # noqa: F401

pytestmark = pytest.mark.base
KEY = "NEXARM_FIXED_PICK_MODE"
PICK = [185.0, -125.0]
PRESET_PICK = [200.3, -145.0]


@pytest.fixture(autouse=True)
def _studio_defaults(monkeypatch, tmp_path):
    # Neither the workstation's .env nor a developer's physical USB IDs should enter the fixture.
    monkeypatch.setattr("backend.server.PROJECT_ENV", tmp_path / ".env")
    monkeypatch.setenv("NEXARM_DEFAULT_SCENE", "open_table")


@pytest.mark.parametrize(
    "file_value,override",
    [
        (None, None),
        ("bad", None),
        ("true", None),
        ("true", "false"),
        ("false", "true"),
    ],
)
def test_env_var_ignored_and_available_tracks_printed_station(
    studio, tmp_path, monkeypatch, file_value, override  # noqa: F811
):
    monkeypatch.delenv(KEY, raising=False)
    if file_value is not None:
        (tmp_path / ".env").write_text(f"\ufeff{KEY} = {file_value} # R1\n", encoding="utf-8")
    if override is not None:
        monkeypatch.setenv(KEY, override)
    with studio() as api:
        status = api.get(PREFIX + "/status").json()
        info = status["fixed_pick"]
        assert not info["available"] and not info["ready"] and not info["taught"]
        assert api.get(PREFIX + "/fixed/preview").status_code == 409
        assert api.post(
            PREFIX + "/fixed/plan", json={"calibration_id": "a" * 32, "planning_token": info["planning_token"]}
        ).status_code == 409
        assert api.post(PREFIX + "/fixed/preset", json={"calibration_id": "a" * 32}).status_code == 409
        assert api.post(
            PREFIX + "/fixed/start",
            json={
                "calibration_id": "a" * 32,
                "fixed_plan_id": "b" * 32,
                "control_version": status["control_version"],
                "confirmed": True,
                "confirmed_empty": True,
            },
        ).status_code == 409
        cfg = fixed_template("r1")
        cfg["table"]["surveyed"] = True
        saved = api.post(PREFIX + "/calibrate", json={"config": cfg, "confirmed": True})
        assert saved.status_code == 200, saved.text
        ready_info = api.get(PREFIX + "/status").json()["fixed_pick"]
        assert ready_info["available"] is (photo_planner.mj is not None)
        if photo_planner.mj is not None:
            assert ready_info["source"] == "preset" and not ready_info["ready"] and not ready_info["taught"]


def _pose(station, ticks):
    """Move the virtual servo readings without sending any Studio motion request."""
    station.sim.step("POSE " + " ".join(map(str, ticks)))
    assert station.api.post(v1.PULSE, json=station.identity()).json()["ok"]
    assert station.mgr.read_position()["follower_ticks"] == ticks


def _with_pulses(station, fn, *args, **kwargs):
    # Cold MuJoCo/ONNX loading can exceed the V1 control lease. As in Studio,
    # maintain the page heartbeat independently of a synchronous request.
    with ThreadPoolExecutor(max_workers=1) as pool:
        job = pool.submit(fn, *args, **kwargs)
        while not job.done():
            assert station.api.post(v1.PULSE, json=station.identity()).json()["ok"]
            station.mgr._service_v1()
            time.sleep(0.08)
        return job.result()


def _taught_ticks(scene):
    cfg = scene.cfg
    hover = np.array([*PICK, cfg["pick_z"] + cfg["hover_mm"]])
    return scene.planner._ik(hover, math.pi / 2, cfg["roll_tick"], cfg["open_tick"], 0)


def _ready_station(rig, fixed, tmp_path):  # noqa: F811
    if photo_planner.mj is None:
        pytest.skip("MuJoCo required to prepare a complete route")
    cfg = fixed.cfg
    home = fixed.table["start_ticks"]
    assert rig.mgr.config_path.parent == rig.task.path.parent == tmp_path
    qt.save_sorting_config({"poses": {"home": home}}, rig.mgr.config_path)
    fixed.planner = ColorPlanner(fixed.cal, fixed.limits, None, cfg, home=home)
    # Keep positioning noise separate from the choice of pickup coordinates.
    fixed.tool_offset_mm = [0.0, 0.0]
    return {"calibration_id": rig.task.status()["calibration_id"]}


@pytest.fixture
def approved(rig, fixed, tmp_path):  # noqa: F811
    body = _ready_station(rig, fixed, tmp_path)
    fixed.set_stones([("green", PICK)])
    _pose(rig, _taught_ticks(fixed))
    assert rig.api.post(PREFIX + "/fixed/teach", json=body).status_code == 409
    taught = rig.post("fixed/teach", **body)
    assert taught.status_code == 200, taught.text
    assert taught.json()["source"] == "taught" and taught.json()["taught"] and not taught.json()["ready"]
    token = taught.json()["planning_token"]
    plan = _with_pulses(rig, rig.post, "fixed/plan", planning_token=token, **body)
    assert plan.status_code == 200, plan.text
    info = plan.json()
    assert info["planning_token"] != token
    assert info["ready"] and info["plan_id"] and info["number"] == 1
    assert info["pick_xy"] == pytest.approx(PICK, abs=0.5)
    assert info["place_xy"] == fixed.destination.tolist()
    assert info["duration_s"] > 0
    _pose(rig, fixed.table["start_ticks"])
    assert CMD_WRITE_POS not in rig.sim.history
    return dict(
        **body,
        fixed_plan_id=info["plan_id"],
        control_version=rig.task.status()["control_version"],
        confirmed=True,
        confirmed_empty=True,
    )


def _check_preset(info, table):
    assert info["source"] == "preset" and not info["taught"]
    assert info["pick_xy"] == pytest.approx(PRESET_PICK, abs=0.5)
    x, y = info["pick_xy"]
    _, bottom, right, _ = table["pick_bounds"]
    assert info["inset_mm"] == pytest.approx([40, 40], abs=0.5)
    assert info["inset_mm"] == pytest.approx([right - x, y - bottom], abs=0.5)
    board = table["board_bounds"]
    assert info["board_xy"] == pytest.approx([420, 205], abs=0.5)
    assert info["board_xy"] == pytest.approx([x - board[0], board[3] - y], abs=0.5)
    green = next(slot for slot in table["destinations"] if slot["color"] == "green")
    assert (info["number"], info["place_xy"]) == (green["id"], green["xy"])
    return green["xy"]


@pytest.mark.parametrize("layout", ["r1", "r2"])
def test_offline_preset_preview_never_opens_serial_or_cameras(studio, layout):  # noqa: F811
    if photo_planner.mj is None:
        pytest.skip("MuJoCo required to prepare a complete route")
    cfg = fixed_template(layout)
    cfg["table"]["surveyed"] = True
    # This fixture fails on any camera acquisition or bus open, including at shutdown.
    with studio("open_table") as api:
        task = api.app.state.color_sort
        qt.save_sorting_config({"poses": {"home": cfg["table"]["start_ticks"]}}, task.bus.config_path)
        saved = api.post(PREFIX + "/calibrate", json={"config": cfg, "confirmed": True})
        assert saved.status_code == 200, saved.text
        body = {"calibration_id": saved.json()["calibration_id"]}
        preset = api.post(PREFIX + "/fixed/preset", json=body)
        assert preset.status_code == 200
        plan = api.post(PREFIX + "/fixed/plan", json={**body, "planning_token": preset.json()["planning_token"]})
        assert plan.status_code == 200, plan.text
        _check_preset(plan.json(), cfg["table"])
        preview = api.get(PREFIX + "/fixed/preview").json()
        assert preview["frames"] and preview["plan_id"] == plan.json()["plan_id"]
        assert not task.fixed_pick.pose_path.exists()


@pytest.mark.parametrize("fixed", ["r1", "r2"], indirect=True)
@pytest.mark.parametrize("remap", [False, True])
def test_default_preset_uses_board_model_without_teaching_then_transfers_and_parks(
    rig, fixed, tmp_path, monkeypatch, remap  # noqa: F811
):
    if remap:
        first, second, _ = fixed.table["destinations"]
        first["color"], second["color"] = second["color"], first["color"]
        fixed.destination = np.array(second["xy"])
        saved = rig.post("calibrate", config=fixed.cfg, confirmed=True)
        assert saved.status_code == 200, saved.text
    body = _ready_station(rig, fixed, tmp_path)
    home = fixed.table["start_ticks"]
    with monkeypatch.context() as patch:
        patch.setattr(rig.mgr, "read_photo_pose", lambda *a: pytest.fail("preset cannot sample a taught pose"))
        info = rig.api.get(PREFIX + "/status").json()["fixed_pick"]
        destination = _check_preset(info, fixed.table)
        assert not info["ready"] and not info["plan_id"]
        assert rig.api.get(PREFIX + "/fixed/preview").status_code == 409
        fixed.set_stones([("green", PRESET_PICK)])
        plan = _with_pulses(rig, rig.post, "fixed/plan", planning_token=info["planning_token"], **body)
        assert plan.status_code == 200, plan.text
        ready = plan.json()
        assert ready["ready"] and ready["plan_id"]
        _check_preset(ready, fixed.table)
        assert ready["pick_xy"] == pytest.approx(info["pick_xy"], abs=0.5)
        preview = rig.api.get(PREFIX + "/fixed/preview").json()
        assert preview["plan_id"] == ready["plan_id"]
        assert preview["frames"][0][:5] == preview["frames"][-1][:5] == home[:5]
        assert CMD_WRITE_POS not in rig.sim.history

    request = dict(
        **body,
        fixed_plan_id=ready["plan_id"],
        control_version=rig.task.status()["control_version"],
        confirmed=True,
        confirmed_empty=True,
    )
    accepted = rig.post("fixed/start", **request)
    assert accepted.status_code == 200, accepted.text
    state = _wait(rig)
    assert state["phase"] == "completed", (state["step"], state["message"])
    assert state["fixed_pick_run"] is True
    assert state["verification"]["source"] == "fixed_pick"
    assert state["image"] and state["wrist_image"]
    assert fixed.grasp_attempts == fixed.release_count == 1 and fixed.pick_eccentricity < 1
    release = fixed.release_events[0]
    assert release["detached"] and release["color"] == "green"
    assert math.dist(release["tcp_at_release"][:2], destination) < 1
    assert math.dist(release["drop_xy"], destination) < 7  # Includes the virtual stone's post-release sag.
    assert rig.sim.step("STEP 20")["pos"] == [*home[:5], fixed.cfg["open_tick"]]
    assert not state["possible_load"] and not rig.task.load_marker.exists()
    assert rig.task.auto_capture.indicator() == "off"
    assert not rig.task.auto_capture.root.exists()


@pytest.mark.parametrize("fixed", ["r1", "r2"], indirect=True)
def test_switch_back_to_preset_preserves_teaching_and_invalidates_old_plan(rig, fixed, approved):  # noqa: F811
    body = {"calibration_id": approved["calibration_id"]}
    saved = rig.task.fixed_pick.pose_path
    taught = saved.read_bytes()
    assert rig.api.post(PREFIX + "/fixed/preset", json=body).status_code == 409
    assert rig.post("fixed/preset", calibration_id="b" * 32).status_code == 409
    assert rig.post("fixed/preset", **body, pick_xy=PICK).status_code == 422
    assert rig.task.status()["fixed_pick"]["plan_id"] == approved["fixed_plan_id"]
    switch = rig.post("fixed/preset", **body)
    assert switch.status_code == 200, switch.text
    info = switch.json()
    _check_preset(info, fixed.table)
    assert not info["ready"] and not info["plan_id"] and math.dist(info["pick_xy"], PICK) > 1
    assert rig.api.get(PREFIX + "/fixed/preview").status_code == 409
    assert rig.post("fixed/start", **approved).status_code == 409
    replacement = _with_pulses(rig, rig.post, "fixed/plan", planning_token=info["planning_token"], **body)
    assert replacement.status_code == 200, replacement.text
    assert replacement.json()["ready"] and replacement.json()["plan_id"] != approved["fixed_plan_id"]
    assert rig.post("fixed/start", **approved).status_code == 409
    assert saved.read_bytes() == taught and CMD_WRITE_POS not in rig.sim.history


@pytest.mark.parametrize("fixed", ["r1", "r2"], indirect=True)
def test_dual_camera_preview_single_pick_and_return(rig, fixed, approved, monkeypatch):  # noqa: F811
    preview = rig.api.get(PREFIX + "/fixed/preview").json()
    home = fixed.table["start_ticks"]
    assert preview["fps"] == 20 and preview["plan_id"] == approved["fixed_plan_id"]
    assert preview["frames"][0][:5] == preview["frames"][-1][:5] == home[:5]
    assert CMD_WRITE_POS not in rig.sim.history

    captured = []
    render = rig.render
    # Only the overhead estimate is offset. The actual stone stays at the taught point.
    optical = TableSimulation(fixed.cfg)
    optical.set_stones([("green", [PICK[0] + 8.0, PICK[1]])])

    def record(front):
        writes = rig.sim.history.count(CMD_WRITE_POS)
        captured.append((front, writes, fixed.grasp_attempts))
        if front:
            return optical.render_front()
        frame = render(front)
        if writes:
            # No usable optical target at the pickup. This image is for the operator only.
            return np.full_like(frame, 37)
        return frame

    monkeypatch.setattr(rig, "render", record)
    accepted = rig.post("fixed/start", **approved)
    assert accepted.status_code == 200, accepted.text[:300]
    assert rig.post("fixed/start", **approved).status_code == 409
    state = _wait(rig)
    assert state["phase"] == "completed", (state["step"], state["message"])
    assert state["fixed_pick_run"] is True
    assert {front for front, n, _ in captured if not n} == {True, False}
    assert any(not front and n and not attempts for front, n, attempts in captured)
    assert state["image"] and state["wrist_image"] and state["scene"]["stone"]["color"] == "green"
    assert math.dist(state["scene"]["stone"]["xy"], PICK) > 5
    assert fixed.pick_eccentricity < 1
    assert not state["corrections"] and not state["drop_corrections"] and not state["possible_load"]
    assert state["verification"]["source"] == "fixed_pick"
    assert not state["verification"]["cleared"] and state["verification"]["delivery_status"] == "unverified"
    items = state["batch"]["items"]
    assert len(items) == 1 and items[0]["color"] == "green" and items[0]["delivery_status"] == "unverified"
    assert fixed.grasp_attempts == fixed.release_count == 1
    assert math.dist(fixed.drop, fixed.destination) < 7
    goals = [struct.unpack("<6h", data) for cmd, data in rig.sim.payloads if cmd == CMD_WRITE_POS]
    assert list(goals[-1]) == [*home[:5], fixed.cfg["open_tick"]]
    assert rig.sim.step("STEP 20")["pos"] == list(goals[-1])
    assert not rig.task.load_marker.exists()


@pytest.mark.parametrize("fixed", ["r1", "r2"], indirect=True)
def test_only_the_approved_green_request_is_accepted(rig, fixed, approved):  # noqa: F811
    # Visual mode toggle stays available and must not invalidate the prepared fixed trajectory.
    for enabled in (True, False):
        toggled = rig.post("mode", collision_only_mode=enabled)
        assert toggled.status_code == 200, toggled.text
        assert toggled.json()["collision_only_mode"] is enabled
        info = rig.task.status()["fixed_pick"]
        assert info["available"] and info["ready"] and info["plan_id"] == approved["fixed_plan_id"]
    current_cal = rig.task.status()["calibration_id"]
    current_req = {**approved, "calibration_id": current_cal}
    # Visual /auto and dedicated /fixed/start must never accept each other's parameters.
    assert rig.post("auto", colors=["green"], **current_req).status_code == 422
    assert rig.api.post(PREFIX + "/fixed/start", json=current_req).status_code == 409
    for patch in (
        {"confirmed": False},
        {"confirmed_empty": False},
        {"colors": ["red"]},
        {"colors": ["green"]},
        {"resume_id": "a" * 32},
        {"fixed_plan_id": "b" * 32},
        {"calibration_id": "c" * 32},
        {"control_version": current_req["control_version"] + 1},
        {"frames": [fixed.table["start_ticks"]]},
    ):
        response = rig.post("fixed/start", **(current_req | patch))
        assert response.status_code in (409, 422), (patch, response.text[:300])
    assert rig.post("fixed/start", **{k: v for k, v in current_req.items() if k != "fixed_plan_id"}).status_code == 422
    assert rig.post("fixed/start", **{k: v for k, v in current_req.items() if k != "control_version"}).status_code == 422
    assert CMD_WRITE_POS not in rig.sim.history
    changed = fixed.table["start_ticks"].copy()
    changed[0] += 25
    qt.save_sorting_config({"poses": {"home": changed}}, rig.mgr.config_path)
    assert not rig.task.status()["fixed_pick"]["ready"]
    assert rig.post("fixed/start", **current_req).status_code == 409
    assert CMD_WRITE_POS not in rig.sim.history


@pytest.mark.parametrize("fixed", ["r1", "r2"], indirect=True)
@pytest.mark.parametrize("legacy_mode", [False, True])
def test_legacy_taught_pose_survives_mode_toggle(rig, fixed, approved, legacy_mode):  # noqa: F811
    task = rig.task.fixed_pick
    pose = json.loads(task.pose_path.read_text(encoding="utf-8"))
    pose.pop("checksum", None)
    legacy_cfg = {**for_color(rig.task.state["config"], "green"), "collision_only_mode": legacy_mode}
    pose["station"] = fingerprint(legacy_cfg)
    store(task.pose_path, {**pose, "checksum": fingerprint(pose)})
    task._cache = None
    for mode in (True, False):
        assert rig.post("mode", collision_only_mode=mode).status_code == 200
        info = rig.task.status()["fixed_pick"]
        assert info["available"] and info["source"] == "taught" and info["taught"] and info["ready"]


@pytest.mark.parametrize("fixed", ["r1", "r2"], indirect=True)
@pytest.mark.parametrize("yolo,missing_markers", [(True, False), (True, True), (False, True)])
def test_registered_or_raw_inference_before_playback(
    rig, fixed, approved, monkeypatch, yolo, missing_markers  # noqa: F811
):
    if yolo and not os.getenv("NEXARM_TEST_SEG_PACKAGE"):
        pytest.skip("Synthetic R1 ONNX package required")
    engine = rig.task.segmenter

    def deploy():
        model = engine.models.import_model(Path(os.environ["NEXARM_TEST_SEG_PACKAGE"]).read_bytes())
        engine.models.activate(model["id"])
        return model["id"]

    model_id = _with_pulses(rig, deploy) if yolo else "opencv"
    if missing_markers:
        monkeypatch.setattr(fixed, "render_front", lambda: np.full((480, 640, 3), 35, np.uint8))
    predictions = []
    predict = engine.predict

    def trace(image, model_id):
        result = predict(image, model_id)
        predictions.append((model_id, rig.sim.history.count(CMD_WRITE_POS)))
        return result

    monkeypatch.setattr(engine, "predict", trace)
    accepted = rig.post("fixed/start", **approved, seg_model_id=model_id)
    assert accepted.status_code == 200, accepted.text[:300]
    result = _wait(rig)
    assert result["phase"] == "completed", result["message"]
    if yolo:
        assert predictions and set(predictions) == {(model_id, 0)}
    else:
        assert not predictions
    assert result["raw_image"] and result["wrist_image"]
    if missing_markers:
        assert result["mask_image"]
        assert not (result.get("scene") or {}).get("stone")
        assert any(note["code"] == "front_view" for note in result["warnings"])
    else:
        assert result["scene"]["stone"]["color"] == "green"
    assert fixed.release_count == fixed.grasp_attempts == 1
    assert fixed.q[:5] == fixed.table["start_ticks"][:5]


@pytest.mark.parametrize("fixed", ["r1", "r2"], indirect=True)
def test_cancel_during_replanning_does_not_replace_the_saved_trajectory(rig, fixed, approved, monkeypatch):  # noqa: F811
    # Seed a resumable visual round and verify fixed-pick replanning/cancel never clears it.
    visual_round = SortRound(rig.task.state["config"], ["green", "red"])
    visual_round.items[0]["state"] = "completed"
    visual_round.items[1]["state"] = "skipped"
    visual_round.items[1]["reason"] = "邻石贴靠"
    rig.task.round = visual_round
    expected_batch = visual_round.snapshot()
    rig.task.publish(phase="completed", batch=expected_batch, message="本轮完成，1 项跳过。")

    entered = threading.Event()

    def await_cancel(cfg, env, ticks, cancel):
        entered.set()
        assert cancel.wait(4)
        raise InterruptedError("规划已取消。")

    monkeypatch.setattr("backend.fixed_pick_motion.build_plan", await_cancel)
    with ThreadPoolExecutor(max_workers=1) as pool:
        token = rig.task.status()["fixed_pick"]["planning_token"]
        job = pool.submit(rig.post, "fixed/plan", calibration_id=approved["calibration_id"], planning_token=token)
        assert entered.wait(4)
        assert rig.task.status()["fixed_pick"]["planning"]
        assert rig.post("fixed/start", **approved).status_code == 409
        assert rig.post(
            "auto", colors=["green"], calibration_id=approved["calibration_id"], confirmed=True
        ).status_code == 409
        assert rig.post("stop").status_code == 200
        assert job.result(timeout=4).status_code == 409
    status = rig.task.status()
    assert status["phase"] == "completed" and status["batch"] == expected_batch and rig.task.round is visual_round
    assert not status["fixed_pick"]["planning"]
    assert status["fixed_pick"]["plan_id"] == approved["fixed_plan_id"]
    assert CMD_WRITE_POS not in rig.sim.history


@pytest.mark.parametrize("fixed", ["r1", "r2"], indirect=True)
def test_reteaching_invalidates_previous_plan_even_if_point_is_unchanged(rig, fixed, approved):  # noqa: F811
    _pose(rig, _taught_ticks(fixed))
    taught = rig.post("fixed/teach", calibration_id=approved["calibration_id"])
    assert taught.status_code == 200, taught.text
    info = taught.json()
    assert info["taught"] and not info["ready"] and not info["plan_id"]
    assert rig.api.get(PREFIX + "/fixed/preview").status_code == 409
    assert rig.post("fixed/start", **approved).status_code == 409
    assert CMD_WRITE_POS not in rig.sim.history


@pytest.mark.parametrize("fixed", ["r1", "r2"], indirect=True)
@pytest.mark.parametrize("fault", ["stale", "occupied"])
def test_startup_camera_failure_or_occupied_target_never_moves(rig, fixed, approved, fault):  # noqa: F811
    if fault == "stale":
        rig.fail = "stale"
    else:
        fixed.scenario = "occupied"
    accepted = rig.post("fixed/start", **approved)
    assert accepted.status_code == 200, accepted.text[:300]
    result = _wait(rig)
    assert result["phase"] == "error", result["message"]
    assert not fixed.grasp_attempts
    assert CMD_WRITE_POS not in rig.sim.history


@pytest.mark.parametrize("fixed", ["r1", "r2"], indirect=True)
def test_saved_plan_survives_restart_and_coexists_with_visual_sorting(rig, fixed, approved):  # noqa: F811
    source = rig.task
    station = type(source)(
        source.bus,
        source.cameras,
        source.hardware,
        source.logs,
        default_scene="open_table",
    )
    info = station.status()["fixed_pick"]
    assert info["available"] and info["ready"] and info["plan_id"] == approved["fixed_plan_id"]
    assert station.status()["control_version"] != approved["control_version"]
    station.auto_capture.close()
    assert CMD_WRITE_POS not in rig.sim.history

    # Normal visual sorting on the exact same station runs without restart and leaves fixed_pick_run False.
    scan = rig.post("scan", color="green")
    assert scan.status_code == 200, scan.text
    assert scan.json()["scan_id"] and not scan.json()["fixed_pick_run"]
    visual = rig.post(
        "auto",
        colors=["green"],
        calibration_id=approved["calibration_id"],
        confirmed=True,
        allow_folded_open=True,
    )
    assert visual.status_code == 200, visual.text
    completed = _wait(rig)
    assert completed["phase"] == "completed", completed["message"]
    assert completed["fixed_pick_run"] is False
    assert fixed.grasp_attempts == fixed.release_count == 1
    assert completed["control_version"] == approved["control_version"] + 1
    writes = rig.sim.history.count(CMD_WRITE_POS)
    assert rig.post(
        "auto", colors=["green"], calibration_id=approved["calibration_id"], confirmed=True,
        allow_folded_open=True, control_version=approved["control_version"],
    ).status_code == 409
    assert rig.post("fixed/start", **approved).status_code == 409
    assert rig.sim.history.count(CMD_WRITE_POS) == writes


@pytest.mark.parametrize("fixed", ["r1", "r2"], indirect=True)
def test_planner_upgrade_keeps_taught_pose_but_rejects_old_motion(rig, fixed, approved, monkeypatch):  # noqa: F811
    task = rig.task.fixed_pick
    previous_pose = task.pose_path.read_bytes()
    monkeypatch.setattr(f"{type(task).__module__}._REPLAY_VERSION", 999)
    status = rig.task.status()["fixed_pick"]
    assert status["available"] and status["taught"] and not status["ready"] and "规划版本" in status["reason"]
    assert rig.api.get(PREFIX + "/fixed/preview").status_code == 409
    assert rig.post("fixed/start", **approved).status_code == 409
    assert task.pose_path.read_bytes() == previous_pose
    assert CMD_WRITE_POS not in rig.sim.history


@pytest.mark.parametrize("fixed", ["r1", "r2"], indirect=True)
def test_tampered_return_frame_invalidates_entire_plan(rig, fixed, approved, tmp_path):  # noqa: F811
    prefix = "fixed_pick_r2" if fixed.table["board_model"] == "u_r2" else "fixed_pick"
    path = tmp_path / f"{prefix}_plan.json"
    edited = json.loads(path.read_text(encoding="utf-8"))
    edited["segments"][-1]["frames"][-1][0] += 10
    path.write_text(json.dumps(edited), encoding="utf-8")
    assert rig.api.get(PREFIX + "/fixed/preview").status_code == 409
    assert rig.post("fixed/start", **approved).status_code == 409
    assert CMD_WRITE_POS not in rig.sim.history


@pytest.mark.parametrize("fixed", ["r1", "r2"], indirect=True)
def test_actual_pose_changed_after_preparation_cannot_start_motion(rig, fixed, approved):  # noqa: F811
    moved = fixed.table["start_ticks"].copy()
    moved[0] += 60
    _pose(rig, moved)
    accepted = rig.post("fixed/start", **approved)
    if accepted.status_code == 200:
        assert _wait(rig)["phase"] == "error"
    else:
        assert accepted.status_code == 409
    assert CMD_WRITE_POS not in rig.sim.history


@pytest.mark.parametrize("fixed", ["r1", "r2"], indirect=True)
def test_cached_route_needs_the_physics_engine_and_cannot_use_legacy_start(rig, fixed, approved, monkeypatch):  # noqa: F811
    assert rig.post("start", plan_id=approved["fixed_plan_id"], confirmed=True).status_code == 409
    monkeypatch.setattr("backend.photo_planner.mj", None)
    info = rig.task.status()["fixed_pick"]
    assert not info["available"] and not info["ready"] and "MuJoCo" in info["reason"]
    assert rig.post("fixed/start", **approved).status_code == 409
    assert CMD_WRITE_POS not in rig.sim.history


@pytest.mark.parametrize("fixed", ["r1", "r2"], indirect=True)
def test_grab_view_is_nonblocking_and_never_keeps_a_stale_frame(rig, fixed):  # noqa: F811
    class Stream:
        age = 0.02

        def latest_before(self, now):
            return now - self.age, np.full((240, 320, 3), 75, np.uint8)

    camera = Stream()
    rig.task.fixed_pick._show_wrist(camera)
    assert rig.task.status()["wrist_image"]
    camera.age = 1.0
    rig.task.fixed_pick._show_wrist(camera)
    assert not rig.task.status()["wrist_image"]
    assert CMD_WRITE_POS not in rig.sim.history


@pytest.mark.parametrize("fixed", ["r1", "r2"], indirect=True)
@pytest.mark.parametrize(
    "camera,fault,step",
    [
        ("front", "stopped", "接近玉石"),
        ("wrist", "stopped", "搬运至 B 点"),
        ("front", "stale", "搬运至 B 点"),
        ("wrist", "duplicate", "搬运至 B 点"),
    ],
)
def test_stream_loss_stops_saved_trajectory_at_last_write(
    rig, fixed, approved, monkeypatch, camera, fault, step  # noqa: F811
):
    acquire = rig.acquire
    feedback = fixed.fixed_feedback
    captures = {}
    writes = []

    @contextmanager
    def observe(idx):
        with acquire(idx) as stream:
            captures[idx] = stream
            yield stream

    def disconnect(current, goal):
        actual = feedback(current, goal)
        if current == step and not writes:
            stream = captures[getattr(rig.hw, camera + "_cam")]
            if fault == "stopped":
                stream.stopped.set()
            elif fault == "stale":
                monkeypatch.setattr(type(stream), "timestamp", property(lambda cam: 0.0))
            else:
                stream.duplicate = True
            writes.append(rig.sim.history.count(CMD_WRITE_POS))
        return actual

    monkeypatch.setattr(rig, "acquire", observe)
    monkeypatch.setattr(fixed, "fixed_feedback", disconnect)
    assert rig.post("fixed/start", **approved).status_code == 200
    state = _wait(rig)
    assert state["phase"] in ("stopped", "error") and state["step"] == step
    assert ("全局" if camera == "front" else "夹爪") in state["message"]
    assert writes == [rig.sim.history.count(CMD_WRITE_POS)]
    held = step == "搬运至 B 点"
    assert bool(fixed.grasped) == state["possible_load"] == rig.task.load_marker.exists() == held
    assert not fixed.release_count


@pytest.mark.parametrize("fixed", ["r1", "r2"], indirect=True)
@pytest.mark.parametrize("estop", [False, True])
def test_stop_while_gripping_never_automatically_releases_or_returns(
    rig, fixed, approved, monkeypatch, estop  # noqa: F811
):
    sim = rig.sim
    write = sim.write

    def pause_in_transit(data):
        if data[4] == CMD_WRITE_POS and fixed.grasped and rig.task.state["step"] != "合爪":
            sim.pause = CMD_WRITE_POS
        return write(data)

    monkeypatch.setattr(sim, "write", pause_in_transit)
    emergency = threading.Thread(target=rig.api.post, args=(v1.STOP,))
    try:
        assert rig.post("fixed/start", **approved).status_code == 200
        _wait(rig, until_pause=True)
        assert sim.paused.is_set(), rig.task.state["message"]
        writes = sim.history.count(CMD_WRITE_POS)
        if estop:
            emergency.start()
            assert rig.mgr._estop_requested.wait(2)
        else:
            assert rig.post("stop").status_code == 200
    finally:
        sim.pause = None
        sim.resume.set()
    if estop:
        emergency.join(5)
        assert not emergency.is_alive() and rig.mgr.get_snapshot()["estop"]
    rig.mgr._motion_thread.join(5)
    assert not rig.mgr._motion_thread.is_alive()
    assert rig.task.status()["phase"] in (("stopped", "error") if estop else ("stopped",))
    assert sim.history.count(CMD_WRITE_POS) == writes
    assert fixed.grasped and not fixed.release_count
    assert rig.task.status()["possible_load"] and rig.task.status()["load_jammed"] and rig.task.load_marker.exists()
    assert rig.post("fixed/start", **approved).status_code == 409
    assert sim.history.count(CMD_WRITE_POS) == writes


@pytest.mark.parametrize("fixed", ["r1", "r2"], indirect=True)
def test_interruption_before_contact_preserves_load_lock_across_modes_and_restart(
    rig, fixed, approved, monkeypatch  # noqa: F811
):
    sim = rig.sim
    write = sim.write

    def pause_on_close_start(data):
        if data[4] == CMD_WRITE_POS and rig.task.state["step"] == "合爪" and not rig.task.state.get("contact"):
            sim.pause = CMD_WRITE_POS
        return write(data)

    monkeypatch.setattr(sim, "write", pause_on_close_start)
    try:
        assert rig.post("fixed/start", **approved).status_code == 200
        _wait(rig, until_pause=True)
        assert sim.paused.is_set(), rig.task.state["message"]
        assert rig.post("stop").status_code == 200
    finally:
        sim.pause = None
        sim.resume.set()
    rig.mgr._motion_thread.join(5)
    assert not rig.mgr._motion_thread.is_alive()
    after = rig.task.status()
    assert after["possible_load"] and after["load_jammed"] and after["load_id"]
    assert rig.task.load_marker.read_text(encoding="utf-8").strip() in {"jammed", "holding"}
    assert not after.get("contact")

    # Switching to continuous visual mode must NEVER auto-clear an unconfirmed fixed-pick load,
    # and confirmed_empty=True without the exact interruption load_id must also be rejected.
    assert rig.post("mode", collision_only_mode=True).status_code == 200
    cal_id = rig.task.status()["calibration_id"]
    ver = rig.task.status()["control_version"]
    writes_before = sim.history.count(CMD_WRITE_POS)
    for extra in (
        {"confirmed_empty": False},
        {"confirmed_empty": True},
        {"confirmed_empty": True, "load_id": "f" * 32},
    ):
        assert rig.post(
            "auto", colors=["green"], calibration_id=cal_id, control_version=ver, confirmed=True, **extra
        ).status_code == 409, extra
    assert rig.post("fixed/start", **(approved | {"calibration_id": cal_id, "control_version": ver})).status_code == 409
    assert sim.history.count(CMD_WRITE_POS) == writes_before

    # The strict load lock must survive gateway restart in continuous mode and still require exact load_id.
    restarted = type(rig.task)(
        rig.task.bus, rig.task.cameras, rig.task.hardware, rig.task.logs, default_scene="open_table"
    )
    try:
        r_status = restarted.status()
        assert r_status["collision_only_mode"] is True
        assert r_status["possible_load"] and r_status["load_jammed"] and r_status["load_id"]
        for args in ((False, None), (True, None), (True, "f" * 32)):
            with pytest.raises(ValueError):
                restarted._confirm_empty(*args)
    finally:
        restarted.auto_capture.close()

    # Only explicit manual empty confirmation bound to the exact load_id clears the lock.
    cleared = rig.post("confirm-empty", load_id=after["load_id"], confirmed_empty=True)
    assert cleared.status_code == 200, cleared.text
    assert not cleared.json()["possible_load"] and not cleared.json()["load_jammed"]
    assert not rig.task.load_marker.exists()


@pytest.mark.parametrize("fixed", ["r1", "r2"], indirect=True)
def test_delayed_start_after_stop_never_moves(rig, fixed, approved):  # noqa: F811
    delayed_fixed = dict(approved)
    planning_token = rig.task.status()["fixed_pick"]["planning_token"]
    delayed_auto = {
        "colors": ["green"],
        "calibration_id": approved["calibration_id"],
        "control_version": approved["control_version"],
        "confirmed": True,
        "allow_folded_open": True,
    }
    stopped = rig.post("stop")
    assert stopped.status_code == 200, stopped.text
    next_version = stopped.json()["control_version"]
    assert next_version == approved["control_version"] + 1
    next_token = stopped.json()["fixed_pick"]["planning_token"]
    assert next_token != planning_token and next_token == rig.task.status()["fixed_pick"]["planning_token"]
    assert rig.post(
        "fixed/plan", calibration_id=approved["calibration_id"], planning_token=planning_token
    ).status_code == 409
    assert rig.post("fixed/start", **delayed_fixed).status_code == 409
    assert rig.post("auto", **delayed_auto).status_code == 409
    # Send raw requests so the simulated UI cannot fill in a fresh confirmation on our behalf.
    headers = {"X-NexArm-Session": str(v1.session(rig.mgr)), "X-NexArm-Page": v1.PAGE}
    for action, body in (
        ("auto", delayed_auto),
        ("fixed/start", delayed_fixed),
        ("start", {"plan_id": "b" * 32, "confirmed": True}),
    ):
        missing = {k: v for k, v in body.items() if k != "control_version"}
        for invalid in (missing, {**missing, "control_version": None}, {**missing, "control_version": False}):
            res = rig.api.post(f"{PREFIX}/{action}", json=invalid, headers=headers)
            assert res.status_code == 422, (action, res.text[:300])
            assert any(err["loc"][-1] == "control_version" for err in res.json()["detail"])
    assert CMD_WRITE_POS not in rig.sim.history
    assert fixed.grasp_attempts == 0 and fixed.release_count == 0

    # A fresh confirmation bound to the post-stop control_version still runs normally.
    fresh = rig.post("fixed/start", **(delayed_fixed | {"control_version": next_version}))
    assert fresh.status_code == 200, fresh.text
    done = _wait(rig)
    assert done["phase"] == "completed", done["message"]
    assert fixed.grasp_attempts == fixed.release_count == 1
    writes = rig.sim.history.count(CMD_WRITE_POS)
    assert rig.post("fixed/start", **(delayed_fixed | {"control_version": next_version})).status_code == 409
    assert rig.sim.history.count(CMD_WRITE_POS) == writes


@pytest.mark.parametrize("fixed", ["r1", "r2"], indirect=True)
def test_stop_overtakes_auto_body_already_at_gateway(rig, fixed, approved, monkeypatch):  # noqa: F811
    """Stop must overtake an authenticated request whose JSON has not yet arrived."""
    arrived, proceed = threading.Event(), threading.Event()
    app = rig.api._transport.app

    async def network(scope, receive, send):
        async def slow_receive():
            if scope.get("path") == PREFIX + "/auto" and not arrived.is_set():
                arrived.set()
                while not proceed.is_set():
                    await asyncio.sleep(0.01)
            return await receive()

        return await app(scope, slow_receive, send)

    monkeypatch.setattr(rig.api._transport, "app", network)
    with ThreadPoolExecutor(max_workers=1) as pool:
        job = pool.submit(
            rig.post, "auto", colors=["green"], calibration_id=approved["calibration_id"],
            control_version=approved["control_version"], confirmed=True, allow_folded_open=True,
        )
        try:
            assert arrived.wait(4)
            assert rig.post("stop").status_code == 200
        finally:
            proceed.set()
        result = job.result(timeout=5)
    assert result.status_code == 409 and "启动请求已失效" in result.text
    assert CMD_WRITE_POS not in rig.sim.history and not fixed.grasp_attempts


@pytest.mark.parametrize("fixed", ["r1", "r2"], indirect=True)
def test_failed_camera_preflight_consumes_fixed_start_approval(rig, fixed, approved):  # noqa: F811
    original = fixed.scenario
    fixed.scenario = "occupied"
    assert rig.post("fixed/start", **approved).status_code == 200
    failed = _wait(rig)
    assert failed["phase"] == "error" and failed["control_version"] == approved["control_version"] + 1
    fixed.scenario = original
    assert rig.post("fixed/start", **approved).status_code == 409
    assert CMD_WRITE_POS not in rig.sim.history and not fixed.grasp_attempts
    # The saved route is reusable, but it must be explicitly confirmed again.
    fresh = {**approved, "control_version": failed["control_version"]}
    assert rig.post("fixed/start", **fresh).status_code == 200
    done = _wait(rig)
    assert done["phase"] == "completed", done["message"]
    assert fixed.grasp_attempts == fixed.release_count == 1


@pytest.mark.parametrize("fixed", ["r1", "r2"], indirect=True)
def test_manual_empty_ack_rejects_delayed_start_even_if_version_refreshed(rig, fixed, approved):  # noqa: F811
    rig.task.publish(possible_load=True, load_jammed=True)
    pending = rig.task.status()
    delayed = dict(
        colors=["green"], calibration_id=approved["calibration_id"], control_version=pending["control_version"],
        confirmed=True, confirmed_empty=True, load_id=pending["load_id"], allow_folded_open=True,
    )
    ack = rig.post("confirm-empty", confirmed_empty=True, load_id=pending["load_id"])
    assert ack.status_code == 200, ack.text[:300]
    current = ack.json()
    assert current["control_version"] == pending["control_version"] + 1
    assert not current["possible_load"] and not rig.task.load_marker.exists()
    assert rig.post("fixed/start", **approved).status_code == 409
    assert rig.post("auto", **delayed).status_code == 409
    delayed["control_version"] = current["control_version"]
    assert rig.post("auto", **delayed).status_code == 409
    assert CMD_WRITE_POS not in rig.sim.history and not fixed.grasp_attempts


@pytest.mark.parametrize("fixed", ["r1", "r2"], indirect=True)
@pytest.mark.parametrize("fault", ["missing_tray", "shifted_18mm", "covered_tray"])
def test_missing_shifted_or_occluded_target_tray_never_moves(rig, fixed, tmp_path, fault):  # noqa: F811
    if photo_planner.mj is None:
        pytest.skip("MuJoCo required to prepare a complete route")
    fixed.table.update(
        surveyed=True,
        contest_stones=True,
        contest_third="taupe",
        colored_trays=True,
        **r1_tray.CURVED_BOWL_PRESET,
    )
    fixed.cfg["place_z"] = 34.0 + fixed.table["corner"]["surface_z_mm"]
    saved = rig.post("calibrate", config=fixed.cfg, confirmed=True)
    assert saved.status_code == 200, saved.text
    body = _ready_station(rig, fixed, tmp_path)
    fixed.set_stones([("green", PRESET_PICK)])
    token = rig.task.status()["fixed_pick"]["planning_token"]
    plan = _with_pulses(rig, rig.post, "fixed/plan", planning_token=token, **body)
    assert plan.status_code == 200, plan.text
    if fault == "missing_tray":
        fixed.tray_missing.add(1)
    elif fault == "shifted_18mm":
        fixed.tray_shift_mm[1] = (18.0, 0.0)
    else:
        fixed.tray_cover[1] = (30, 30, 30)
    req = dict(
        **body,
        fixed_plan_id=plan.json()["plan_id"],
        control_version=rig.task.status()["control_version"],
        confirmed=True,
        confirmed_empty=True,
    )
    accepted = rig.post("fixed/start", **req)
    assert accepted.status_code == 200, accepted.text
    result = _wait(rig)
    assert result["phase"] == "error", (fault, result["message"])
    assert CMD_WRITE_POS not in rig.sim.history
    assert fixed.grasp_attempts == 0 and fixed.release_count == 0


@pytest.mark.parametrize("fixed", ["r1", "r2"], indirect=True)
@pytest.mark.parametrize("occupied", [True, False])
def test_yolo_transient_miss_still_blocks_occupied_target_slot(
    rig, fixed, approved, monkeypatch, occupied  # noqa: F811
):
    engine = rig.task.segmenter
    if os.getenv("NEXARM_TEST_SEG_PACKAGE"):
        def deploy():
            model = engine.models.import_model(Path(os.environ["NEXARM_TEST_SEG_PACKAGE"]).read_bytes())
            engine.models.activate(model["id"])
            return model["id"]

        model_id = _with_pulses(rig, deploy)
        real_predict = engine.predict
    else:
        # Deterministic stub producing one green stone on frames 1 & 3 and missing frame 2,
        # reproducing seg_perception.apply()'s ExposureError without an external ONNX zip.
        model_id = "1" * 32
        monkeypatch.setattr(engine, "active", lambda: model_id)
        monkeypatch.setattr(engine, "prepare_active", lambda: None)

        def real_predict(frame, mid):
            return [{"color": "green", "points": [[400, 200], [440, 200], [440, 240], [400, 240]]}]

    calls = 0

    def flaky_predict(frame, mid):
        nonlocal calls
        calls += 1
        if calls == 2:
            return []
        return real_predict(frame, mid)

    monkeypatch.setattr(engine, "predict", flaky_predict)
    if occupied:
        fixed.scenario = "occupied"
    accepted = rig.post("fixed/start", **approved, seg_model_id=model_id)
    assert accepted.status_code == 200, accepted.text
    result = _wait(rig)
    if occupied:
        assert result["phase"] == "error", result["message"]
        assert CMD_WRITE_POS not in rig.sim.history
        assert fixed.grasp_attempts == 0 and fixed.release_count == 0
    else:
        assert result["phase"] == "completed", result["message"]
        assert calls >= 2
        assert any(note["code"] == "front_view" for note in result["warnings"])
        assert fixed.grasp_attempts == fixed.release_count == 1


@pytest.mark.parametrize("fixed", ["r1", "r2"], indirect=True)
def test_cancel_fixed_plan_preserves_ready_visual_preflight(rig, fixed, approved, monkeypatch):  # noqa: F811
    obs = rig.post("scan", color="green").json()
    assert obs["scan_id"], obs["message"]
    assert rig.post("plan", scan_id=obs["scan_id"]).status_code == 200
    ready = _wait(rig)
    assert ready["phase"] == "ready" and ready["plan_id"], ready["message"]

    # Cancel may arrive ahead of the request body, while the worker runs or after it committed.
    cal = approved["calibration_id"]
    early = ready["fixed_pick"]["planning_token"]
    assert rig.post("fixed/plan", calibration_id=cal).status_code == 422
    assert rig.post("fixed/plan", calibration_id=cal, planning_token=None).status_code == 422
    assert rig.post("fixed/cancel").status_code == 422
    assert rig.post("fixed/cancel", planning_token="bad").status_code == 422
    before = rig.post("fixed/cancel", planning_token=early)
    assert before.status_code == 200 and before.json()["plan_id"] == ready["plan_id"]
    assert rig.post("fixed/plan", calibration_id=cal, planning_token=early).status_code == 409
    token = before.json()["fixed_pick"]["planning_token"]
    assert token != early
    planned = _with_pulses(rig, rig.post, "fixed/plan", calibration_id=cal, planning_token=token)
    assert planned.status_code == 200, planned.text[:300]
    route = planned.json()
    assert route["ready"] and route["plan_id"] != approved["fixed_plan_id"]
    current = route["planning_token"]
    assert current != token
    # The UI is still waiting for /status when the user clicks cancel.
    late = rig.post("fixed/cancel", planning_token=token).json()
    assert late["phase"] == "ready" and late["plan_id"] == ready["plan_id"] and late["expires_in_ms"] > 0
    assert late["fixed_pick"]["planning_token"] == current
    assert late["fixed_pick"]["plan_id"] == route["plan_id"]
    assert late["control_version"] == ready["control_version"] and not rig.task.cancel.is_set()

    entered = threading.Event()

    def await_cancel(cfg, env, ticks, cancel):
        entered.set()
        assert cancel.wait(4)
        raise InterruptedError("规划已取消。")

    monkeypatch.setattr("backend.fixed_pick_motion.build_plan", await_cancel)
    with ThreadPoolExecutor(max_workers=1) as pool:
        job = pool.submit(rig.post, "fixed/plan", calibration_id=cal, planning_token=current)
        assert entered.wait(4)
        assert rig.post("fixed/cancel", planning_token=token).status_code == 200
        assert not rig.task.fixed_pick._plan_cancel.is_set() and not job.done()
        assert rig.post("fixed/cancel", planning_token=current).status_code == 200
        assert job.result(timeout=4).status_code == 409
    after_cancel = rig.task.status()
    assert after_cancel["phase"] == "ready" and after_cancel["plan_id"] == ready["plan_id"]
    assert not after_cancel["fixed_pick"]["planning"]
    assert after_cancel["fixed_pick"]["planning_token"] != current
    assert after_cancel["fixed_pick"]["plan_id"] == route["plan_id"]
    assert after_cancel["control_version"] == ready["control_version"]
    assert not rig.task.cancel.is_set() and CMD_WRITE_POS not in rig.sim.history

    # Global stop can also interrupt compilation. It revokes the old start confirmation even
    # though the visual plan ID is still valid, unlike a scoped cancellation above.
    entered.clear()
    with ThreadPoolExecutor(max_workers=1) as pool:
        job = pool.submit(
            rig.post, "fixed/plan", calibration_id=cal, planning_token=after_cancel["fixed_pick"]["planning_token"]
        )
        assert entered.wait(4)
        stopped = rig.post("stop").json()
        assert job.result(timeout=4).status_code == 409
    assert stopped["phase"] == "ready" and stopped["plan_id"] == ready["plan_id"]
    assert stopped["control_version"] == ready["control_version"] + 1
    stale = dict(plan_id=ready["plan_id"], confirmed=True, allow_folded_open=True)
    assert rig.post("start", **stale, control_version=ready["control_version"]).status_code == 409
    assert rig.post(
        "start", **stale, control_version=stopped["control_version"], confirmed_empty=True, load_id="f" * 32
    ).status_code == 409
    assert not rig.task.cancel.is_set() and CMD_WRITE_POS not in rig.sim.history

    # Executing the preserved visual preflight must succeed instead of failing with 409.
    started = rig.post(
        "start",
        plan_id=ready["plan_id"],
        confirmed=True,
        control_version=stopped["control_version"],
        allow_folded_open=True,
    )
    assert started.status_code == 200, started.text
    assert started.json()["control_version"] == stopped["control_version"] + 1
    # A delayed retry of a cancellation must never signal the visual movement's cancel event.
    assert rig.post("fixed/cancel", planning_token=current).status_code == 200
    assert not rig.task.cancel.is_set()
    done = _wait(rig)
    assert done["phase"] == "completed", done["message"]
    assert fixed.grasp_attempts == fixed.release_count == 1
