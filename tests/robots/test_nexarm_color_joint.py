"""Two synthetic cameras, the actual motion planner, Studio, radio leader and C++ OEM firmware."""

from __future__ import annotations

import json
import math
import os
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import cv2
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "studio")]
from backend.bus_manager import default_lightbox_config, ticks_to_urdf_joints
from backend.color_sort import PREFIX
from backend.color_task import drop_change
from backend.color_vision import scan
from backend.vision import CameraPool
from tests.robots import test_nexarm_color_vision as images
from tests.robots import test_nexarm_v1 as v1

INITIAL = [1024, 1730, 2089, 2803, 2048, 1550]


def config():
    cfg = images.fixture_config()
    # The fifth point is a holdout. This residual must not shift the four-point
    # map or replace the independent wrist feedback in the simulated scene.
    cfg["pick"][4][2] += 5.25
    for row in cfg["place"]:
        row[2] -= 48.75
        row[3] -= 130
    return dict(
        cfg, pick_z=20, place_z=40, hover_mm=40, transit_z=80, roll_tick=2048, open_tick=1550, close_tick=2500
    )


class Scene:
    """Global coordinates have a 6 mm localisation bias. Generate wrist pixels from simulated FK."""

    tray = (320, 375)
    stone = (320, 260)
    fail = ""
    captures = 0

    def render(self, front):
        self.captures += 1
        step = self.task.state["step"]
        if front:
            moved = (
                step in ("提起核验", "搬运至同色盘", "下降至释放高度", "复核落点") and self.fail != "empty"
            )
            displaced = (self.fail == "plate" and moved) or (self.fail == "late" and step == "下降至释放高度")
            tray = (340, 375) if displaced else self.tray
            frame = images.scene(None if moved else self.stone, tray)
            if step == "复核落点" and self.fail != "no_drop":
                cv2.circle(frame, tray, 10, (25, 95, 28), -1)
            return frame
        if step == "夹爪视觉纠偏":
            ticks = self.mgr.get_snapshot()["follower_ticks"]
            x, y, _ = self.task.planner.tcp(ticks)
            yaw = ticks_to_urdf_joints(ticks, self.mgr.get_calibration())["joint1"]
            dx, dy = (261 - x, 0 - y) if self.fail != "drift" else (8, 0)
            if self.fail == "second_frame" and self.residuals and self.residuals[-1] <= 2:
                # Only the confirming frame is off target, still within the global 6 mm allowance.
                dx, dy = 4, 0
                self.writes_at_failure = self.sim.history.count(97)
            u = 320 + (math.cos(yaw) * dx - math.sin(yaw) * dy) / 0.2
            v = 240 - (math.sin(yaw) * dx + math.cos(yaw) * dy) / 0.2
            self.residuals.append(math.hypot(dx, dy))
            return images.wrist_frame(None if self.fail == "blind" else (round(u), round(v)))
        if self.fail == "miss" and step == "提起核验":
            return images.wrist_frame(None)
        return images.wrist_frame()

    @contextmanager
    def acquire(self, idx):
        assert idx in (90, 91)

        class Capture:
            stopped = threading.Event()

            @property
            def timestamp(self):
                return time.perf_counter()

            def next_frame(cam, after):
                frame = self.render(idx == 90)
                return (after - 1 if self.fail == "stale" else time.perf_counter()), frame

        yield Capture()

    def identity(self):
        snap = self.mgr.get_snapshot(self.page)
        return dict(session=snap["firmware"]["session"], page_id=v1.PAGE, pulse_token=snap["pulse_token"])

    def post(self, action, **body):
        headers = {"X-NexArm-Session": str(v1.session(self.mgr)), "X-NexArm-Page": v1.PAGE}
        # Each convenience call models a fresh confirmation. Raw API tests can omit the version.
        if action in ("start", "auto") and "control_version" not in body:
            body["control_version"] = self.task.state["control_version"]
        return self.api.post(PREFIX + "/" + action, json=body, headers=headers)

    def preflight(self, cfg: dict) -> dict:
        ok = self.post("calibrate", config=cfg, confirmed=True)
        assert ok.status_code == 200, ok.text[:300]
        result = self.post("scan", color="green").json()
        assert result["scan_id"] and len(result["scene"]["items"]) == 6, result["message"]
        assert result["scene"]["stone"]["xy"] == pytest.approx([255, 0], abs=0.1)
        assert result["scene"]["tray"]["xy"] == pytest.approx([120, -130], abs=0.1)
        result = self.post("plan", scan_id=result["scan_id"])
        assert result.status_code == 200, result.text[:300]
        return self.wait()

    def plan(self) -> str:
        state = self.preflight(config())
        assert state["phase"] == "ready", state["message"]
        return state["plan_id"]

    def wait(self):
        deadline = time.monotonic() + 65
        while time.monotonic() < deadline:
            state = self.api.get(PREFIX + "/status").json()
            if state["phase"] not in ("running", "planning"):
                return state
            pulse = self.api.post(v1.PULSE, json=self.identity())
            assert pulse.json()["ok"]
            self.mgr._service_v1()
            time.sleep(0.08)
        pytest.fail("sort worker did not finish")

    def start(self, plan):
        response = self.post("start", plan_id=plan, confirmed=True)
        assert response.status_code == 200, response.text[:400]
        return self.wait()


@pytest.fixture
def rig(tmp_path, monkeypatch):
    if not v1.OEM_SIM.is_file():
        pytest.skip("Build OEM follower simulator to exercise joint transport")
    trial = Scene()
    trial.residuals = []
    trial.hw = SimpleNamespace(front_cam=90, wrist_cam=91)
    monkeypatch.setattr(CameraPool, "acquire", lambda _, idx: trial.acquire(idx))
    lamp = dict(
        default_lightbox_config(),
        calibrated=True,
        width_mm=480,
        depth_mm=430,
        height_mm=360,
        g_mm=225,
        ap_mm=240,
        threshold_height_mm=10,
        curtain_drop_mm=85,
    )
    (tmp_path / "box.json").write_text(json.dumps(lamp))
    with v1.controller(v1.OEM_SIM) as sim, v1.gateway(tmp_path, monkeypatch, sim) as host:
        trial.api, trial.mgr, trial.sim = host
        api, mgr, _ = host
        trial.task = api.app.state.color_sort
        trial.task.hardware = lambda: trial.hw
        assert trial.captures == 0
        assert api.post("/api/follower/pairing", json={"confirmed": True, "mac": v1.MAC}).status_code == 200
        v1.oem_unlock(host)
        assert v1.control(api, mgr, "pc").status_code == 200
        trial.page = mgr.open_page(v1.PAGE)
        assert v1.page_power(api, trial.identity()).status_code == 200
        sim.step("POSE " + " ".join(map(str, INITIAL)))
        if not os.getenv("NEXARM_COLOR_REALTIME"):
            # Accelerate the test clock without skipping a single planned command/feedback pair.
            stream = mgr._stream_planned_frames

            def faster(device, frames, fps, **kwargs):
                assert fps == 20
                return stream(device, frames, 1000, exec_hz=1000, **kwargs)

            monkeypatch.setattr(mgr, "_stream_planned_frames", faster)
        yield trial
        assert not mgr.cal_path.exists()
        assert json.loads((tmp_path / "box.json").read_text()) == lamp


def test_joint_pc_feedback_sort_and_radio_exclusion(rig):
    token = rig.plan()
    assert 97 not in rig.sim.history
    assert rig.post("start", plan_id=token, confirmed=False).status_code == 409
    status = rig.start(token)
    assert status["phase"] == "completed", (status["step"], status["message"], rig.residuals)
    assert 1 <= len(status["corrections"]) <= 4
    assert len(rig.residuals) == len(status["corrections"]) + 2
    assert 5 < rig.residuals[0] < 7 and max(rig.residuals[-2:]) <= 2
    assert rig.sim.history.count(97) > 100
    assert rig.sim.step("STEP 0")["pos"][-1] == 1550
    assert rig.post("start", plan_id=token, confirmed=True).status_code == 409

    def handover():
        return {**rig.identity(), "handover_id": "c" * 32}

    rig.mgr._motion_thread.join(2)
    assert v1.control(rig.api, rig.mgr, "listen", **handover()).json()["handover_pending"]
    rig.sim.step(v1.LEADER)
    rig.sim.step("STEP 20")
    v1.service(rig.mgr)
    assert v1.page_power(rig.api, handover()).status_code == 200
    assert v1.control(rig.api, rig.mgr, "follow", **handover()).json()["firmware"]["mode"] == "following"
    rig.sim.step(v1.LEADER.replace("1180", "1320"))
    assert rig.sim.step("STEP 20")["pos"][2] == 1320
    old = rig.sim.history.count(97)
    scan = rig.post("scan", color="green").json()
    assert rig.post("plan", scan_id=scan["scan_id"]).status_code == 409
    assert rig.sim.history.count(97) == old


def test_coarse_pick_still_rejects_curtain_collision_before_motion(rig: Scene) -> None:
    state = rig.preflight(config() | {"transit_z": 128})
    assert state["phase"] == "error" and "top_curtain" in state["message"], state["message"]
    assert not state["plan_id"]
    assert 97 not in rig.sim.history


@pytest.mark.parametrize(
    ("fault", "stage", "message"),
    [
        ("stale", "", "过期"),
        ("blind", "夹爪视觉纠偏", "目标"),
        ("second_frame", "夹爪视觉纠偏", "连续两帧"),
        ("drift", "夹爪视觉纠偏", "纠偏"),
        ("miss", "提起核验", "夹住"),
        ("empty", "搬运至同色盘", "原位"),
        ("plate", "提起核验", "同色盘"),
        ("late", "下降至释放高度", "同色盘"),
        ("no_drop", "复核落点", "人工复核"),
    ],
)
def test_feedback_fault_never_claims_success(rig, fault, stage, message):
    token = rig.plan()
    rig.fail = fault
    result = rig.start(token)
    assert result["phase"] == "error", result["message"]
    assert result["step"] == stage and message in result["message"], result["message"]
    assert not result["plan_id"]
    if fault == "stale":
        assert 97 not in rig.sim.history
    if fault == "second_frame":
        assert result["corrections"] and rig.residuals[-2] <= 2 < rig.residuals[-1]
        assert rig.sim.history.count(97) == rig.writes_at_failure
        assert rig.sim.step("STEP 0")["pos"][5] == config()["open_tick"]
    if fault in ("empty", "plate", "miss", "late"):
        assert rig.sim.step("STEP 0")["pos"][5] == config()["close_tick"]


def test_scene_and_calibration_changes_invalidate_review(rig):
    token = rig.plan()
    rig.stone = (350, 260)
    state = rig.start(token)
    assert state["phase"] == "error" and "位置" in state["message"]
    assert 97 not in rig.sim.history
    rig.mgr._motion_thread.join(1)
    rig.stone = (320, 260)
    token = rig.plan()
    rig.hw.front_cam = 92
    assert rig.post("start", plan_id=token, confirmed=True).status_code == 409
    assert rig.post("scan", color="green").status_code == 409
    rig.hw.front_cam = 90
    token = rig.plan()
    rig.task.expires = time.monotonic() - 1
    assert rig.post("start", plan_id=token, confirmed=True).status_code == 409
    token = rig.plan()
    rig.sim.step("POSE 1070 1730 2089 2803 2048 1550")
    result = rig.start(token)
    assert result["phase"] == "error" and "起姿" in result["message"]
    assert 97 not in rig.sim.history


def test_plane_drafts_are_separate_checked_and_have_no_hardware_authority(rig: Scene) -> None:
    url = PREFIX + "/draft/"
    api = rig.api
    cfg = config()
    assert api.get(url + "pick").status_code == 409
    assert rig.post("draft/other", points=cfg["pick"]).status_code == 422
    for key, error in (("pick", 5.25), ("place", 0)):
        saved = rig.post("draft/" + key, points=cfg[key])
        assert saved.status_code == 200
        assert saved.json()["error_mm"] == pytest.approx(error, abs=0.001)
    assert rig.post("draft/place", points=cfg["pick"]).status_code == 409
    assert rig.post("draft/pick", points=cfg["pick"][:4]).status_code == 409
    for key in ("pick", "place"):
        assert api.get(url + key).json()["points"] == cfg[key]
    assert not rig.task.path.exists() and rig.task.status()["config"] is None
    assert rig.post("scan", color="green").status_code == 409
    assert rig.post("calibrate", config=cfg, confirmed=True).status_code == 200
    original = rig.task.path.read_bytes()
    assert rig.post("draft/pick", points=images.fixture_config()["pick"]).status_code == 200
    assert rig.task.path.read_bytes() == original and rig.task.status()["config"] == cfg
    rig.hw.front_cam = 92
    assert api.get(url + "pick").status_code == 409
    rig.hw.front_cam = 90
    draft = rig.task.path.with_name("color_sort_pick_draft.json")
    edited = json.loads(draft.read_text(encoding="utf-8"))
    edited["points"][4][2] += 7
    draft.write_text(json.dumps(edited), encoding="utf-8")
    assert api.get(url + "pick").status_code == 409
    assert not rig.captures and 97 not in rig.sim.history


def test_camera_and_calibration_contract(rig):
    assert rig.post("scan", color="green").status_code == 409
    assert not rig.captures
    assert rig.post("scan", color="pink").status_code == 422
    assert rig.post("calibrate", config=config(), confirmed=False).status_code == 409
    for change in ({"pick": []}, {"hover_mm": 130}, {"close_tick": 1540}, {"open_tick": 9}, {"wrist": {}}):
        assert rig.post("calibrate", config=config() | change, confirmed=True).status_code in (409, 422)
    for plane, excess in (("pick", 1), ("place", 5.25)):
        invalid = config()
        invalid[plane][4][2] += excess
        rejected = rig.post("calibrate", config=invalid, confirmed=True)
        assert rejected.status_code == 409 and "第五点复核" in rejected.json()["detail"]
    assert not rig.task.path.exists()
    assert rig.post("calibrate", config=config(), confirmed=True).status_code == 200
    assert rig.post("snapshot", camera="wrist").json()["image"].startswith("data:image/jpeg;base64,")
    rig.hw.wrist_cam = 90
    assert rig.post("snapshot", camera="front").status_code == 409
    assert rig.post("scan", color="green").status_code == 409
    assert rig.captures == 1
    assert 97 not in rig.sim.history


@pytest.mark.parametrize("fault", ["stop", "estop", "lease", "serial"])
def test_stop_lease_and_active_task_exclusion(rig, fault):
    token = rig.plan()
    api, mgr, sim = rig.api, rig.mgr, rig.sim
    request = {"plan_id": token, "confirmed": True, "control_version": rig.task.state["control_version"]}
    assert api.post(PREFIX + "/start", json=request).status_code == 409
    assert (
        api.post(
            PREFIX + "/start",
            headers={"X-NexArm-Page": v1.OTHER_PAGE, "X-NexArm-Session": str(v1.session(mgr))},
            json=request,
        ).status_code
        == 409
    )
    assert 97 not in sim.history
    sim.pause = 97
    assert rig.post("start", plan_id=token, confirmed=True).status_code == 200
    try:
        assert sim.paused.wait(4)
        if fault == "stop":
            # The bus reference is held by the pending write. The stop route must not need that lock.
            assert api.post(PREFIX + "/stop", json={}).status_code == 200
        elif fault == "estop":
            th = threading.Thread(target=api.post, args=(v1.STOP,))
            th.start()
            assert mgr._estop_requested.wait(1)
        elif fault == "lease":
            mgr._v1.pulse_at = 0.0
        else:
            sim.drop = 96
    finally:
        sim.resume.set()
    if fault == "estop":
        th.join(3)
        assert not th.is_alive() and mgr.get_snapshot()["estop"]
    mgr._motion_thread.join(4)
    assert not mgr._motion_thread.is_alive()
    state = api.get(PREFIX + "/status").json()
    assert state["phase"] in ("error", "stopped")
    assert sim.history.count(97) == 1
    assert not state["plan_id"]


def test_concurrent_request_and_plan_replay_denied(rig):
    token = rig.plan()
    assert rig.post("start", plan_id=token, confirmed=True).status_code == 200
    assert rig.post("scan", color="yellow").status_code == 409
    assert rig.post("start", plan_id=token, confirmed=True).status_code == 409
    assert rig.api.post("/api/motion/jog", json={"ticks": INITIAL}).status_code == 409
    assert rig.api.post("/api/pick/start", json={}).status_code == 409
    assert rig.api.post(v1.PULSE, json=rig.identity()).json()["ok"]
    rig.post("stop")
    rig.mgr._motion_thread.join(4)
    assert rig.task.status()["phase"] == "stopped"


@pytest.mark.parametrize("change", ["unchanged", "outside", "wrong", "correct"])
def test_only_local_same_color_plate_change_counts(change):
    scene = images.scene()
    result = scan(scene, config(), "green")
    after = scene.copy()
    if change != "unchanged":
        point = (340, 375) if change != "outside" else (420, 375)
        cv2.circle(after, point, 10, images.BGR["red"] if change == "wrong" else (25, 95, 28), -1)
    assert drop_change(scene, after, result["tray"], result["stone"]) == (change == "correct")
