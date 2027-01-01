"""Offline Studio camera, collision and execution interlock regression tests."""

from __future__ import annotations
import json
import sys
import time
import threading
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any
import numpy as np
import pytest
import requests
from fastapi import FastAPI
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "studio"), str(ROOT)]
from backend import photo_planner as physics, vision
from backend.bus_manager import NexArmBusManager, default_urdf_calibration, default_lightbox_config, qt
from backend.follower_v1 import BoardStatus, STOP
from backend.photo_pose import PhotoService, DEMO_START, DEMO_GOAL, DEMO_PROFILE

pytestmark = pytest.mark.base
engine = pytest.mark.skipif(physics.mj is None, reason="optional MuJoCo is not installed")
LOG = SimpleNamespace(emit=lambda *a: None)
START = [1100, 1910, 1250, 1750, 2048, 1790]


class Camera:
    opened = []

    def __init__(self, index: int, *args: Any) -> None:
        self.opened.append(index)

    def isOpened(self) -> bool:
        return True

    def get(self, *_: Any) -> float:
        return 0.0

    def grab(self) -> bool:
        return True

    def retrieve(self) -> tuple:
        return True, np.zeros((32, 32, 3), np.uint8)

    def set(self, *args: Any) -> None:
        pass

    def release(self) -> None:
        pass


@pytest.fixture
def cameras(monkeypatch):
    Camera.opened.clear()
    monkeypatch.setattr(vision.cv2, "VideoCapture", Camera)
    pool = vision.CameraPool(lambda: False)
    app = FastAPI()
    app.include_router(
        vision.vision_router(
            pool,
            lambda: SimpleNamespace(wrist_cam="3", front_cam="4"),
            SimpleNamespace(config_path=qt.DEFAULT_SORTING_CONFIG),
            LOG,
        )
    )
    yield TestClient(app), pool
    pool.release()


def test_failed_retrieve_never_publishes_an_allocated_buffer(monkeypatch):
    """DSHOW may allocate an image, time out, and leave unrelated bytes in it."""
    timeout = threading.Event()
    resume = threading.Event()
    stale = np.full((480, 640, 3), 180, dtype=np.uint8)
    good = np.full_like(stale, 12)

    class TimeoutCamera(Camera):
        count = 0

        def retrieve(self) -> tuple:
            self.count += 1
            if self.count == 1:
                return True, good
            if self.count == 2:
                return False, stale
            timeout.set()
            resume.wait(3)
            return True, good

    monkeypatch.setattr(vision.cv2, "VideoCapture", TimeoutCamera)
    pool = vision.CameraPool(lambda: False)
    with pool.acquire(2) as cap:
        try:
            assert timeout.wait(2)
            recent, stopped, err, ts = cap.snapshot_recent()
            assert not stopped and err and len(recent) == 1
            assert cap.frame is good and recent[0][0] == ts and recent[0][1] is good
            assert pool.stream_status()["2"]["error"]
            assert cap.latest_before(time.perf_counter())[1] is good
        finally:
            resume.set()
        after, frame = cap.next_frame(ts)
        assert after > ts and frame is good and not pool.stream_status()["2"]["error"]
        assert all(f is good for _, f in cap.snapshot_recent()[0])
    assert not pool.stream_status()


def test_grab_failure_skips_retrieve_and_empty_matrix_is_rejected():
    failed = SimpleNamespace(grab=lambda: False, retrieve=lambda: pytest.fail("retrieve after failed grab"))
    assert vision._grab_frame(failed) is None
    empty = SimpleNamespace(grab=lambda: True, retrieve=lambda: (True, np.empty((0, 0, 3), np.uint8)))
    assert vision._grab_frame(empty) is None


def test_stalled_preview_is_hidden_and_probe_cancels_without_a_new_frame(monkeypatch):
    waiting, resume = threading.Event(), threading.Event()

    class Stalled(Camera):
        def retrieve(self):
            if not waiting.is_set():
                waiting.set()
                return super().retrieve()
            resume.wait(3)
            return super().retrieve()

    monkeypatch.setattr(vision.cv2, "VideoCapture", Stalled)
    pool = vision.CameraPool(lambda: False)
    with pool.acquire(7) as cap:
        try:
            assert waiting.wait(1)
            first, _ = cap.next_frame(0)
            time.sleep(0.55)
            health = pool.stream_status()["7"]
            assert "停滞" in health["error"] and health["age_ms"] >= 500
            cancel = threading.Event()
            cancel.set()
            with pytest.raises(vision.HTTPException) as info:
                cap.next_frame(first, cancel=cancel)
            assert info.value.status_code == 409
        finally:
            resume.set()
        assert cap.next_frame(first)[0] > first and not pool.stream_status()["7"]["error"]


def test_dshow_reopens_only_unstarted_reader_with_same_index(monkeypatch):
    cv = vision.cv2
    attempts = []

    class Device(Camera):
        def __init__(self, index, backend):
            self.index = index
            self.props = {}
            self.released = False
            assert backend == cv.CAP_DSHOW
            attempts.append(self)

        def set(self, key, value):
            self.props[key] = value
            return True

        def get(self, key):
            return self.props.get(key, cv.VideoWriter_fourcc(*"YUY2"))

        def retrieve(self):
            if cv.CAP_PROP_FOURCC in self.props:
                time.sleep(1)
                return False, np.empty((480, 640, 3), dtype=np.uint8)
            return True, np.full((480, 640, 3), 88, np.uint8)

        def release(self):
            self.released = True

    monkeypatch.setattr(vision, "_DSHOW", True)
    monkeypatch.setattr(cv, "VideoCapture", Device)
    pool = vision.CameraPool(lambda: False)
    with pool.acquire(4) as cap:
        stamp, frame = cap.next_frame(time.perf_counter())
        assert (frame == 88).all() and [device.index for device in attempts] == [4, 4]
        first, second = attempts
        assert first.released and not second.released
        assert first.props[cv.CAP_PROP_FPS] == 30 and second.props[cv.CAP_PROP_FPS] == 15
        assert list(first.props)[-1] == cv.CAP_PROP_FOURCC
        assert first.props[cv.CAP_PROP_FOURCC] == cv.VideoWriter_fourcc(*"MJPG")
        assert cv.CAP_PROP_FOURCC not in second.props
        cap.next_frame(stamp)
        report = pool.stream_status()["4"]
        assert report["format"] == "YUY2" and not report["error"] and report["fps"] > 0
    assert second.released


@pytest.mark.parametrize(
    "name,score,number", [("和田玉", 0.95, "02"), ("和田玉", 0.49, "06"), ("未知", 0.99, "06")]
)
def test_shared_classify(cameras, monkeypatch, name, score, number):
    api, pool = cameras
    sent = []

    def predict(url, data):
        sent.append(data)
        return dict(
            model_name="test",
            inspection_ms=86,
            classification=dict(
                top1_class_name=name, top1_confidence=score, top5_classes=[name], top5_confidences=[score]
            ),
        )

    monkeypatch.setattr(vision.jade, "classify_image_bytes", predict)
    with pool.acquire(3) as cap:
        out = api.post("/api/vision/classify", json={}).json()
        assert out["recommended_bin"]["number"] == number
        assert out["review_required"] == (number == "06")
        assert api.get(out["snapshot_url"]).content == sent[0]
        assert Camera.opened == [3] and not cap.stopped.is_set()
        api.post("/api/vision/classify", json={"camera": "front"})
        assert Camera.opened == [3, 4]
    assert cap.stopped.is_set()


def test_camera_exclusive_timeout_unloaded(cameras, monkeypatch):
    api, pool = cameras
    pool.reserved = lambda: True
    assert api.post("/api/vision/classify", json={}).status_code == 409
    pool.reserved = lambda: False
    monkeypatch.setattr(
        vision.jade,
        "check_backend_health",
        lambda url: {"health": {"models_loaded": {"classification": False}}},
    )
    assert not api.get("/api/vision/health").json()["loaded"]

    def timeout(*args):
        raise requests.Timeout()

    monkeypatch.setattr(vision.jade, "classify_image_bytes", timeout)
    assert api.post("/api/vision/classify", json={}).status_code == 504
    monkeypatch.setattr(Camera, "isOpened", lambda self: False)
    assert api.post("/api/vision/classify", json={}).status_code == 503


@engine
@pytest.mark.parametrize(
    "ticks,part",
    [
        ([3596, 2203, 375, 3851, 3528, 2784], "link2|link3|link5"),
        ([3503, 583, 655, 3295, 640, 2415], "table"),
    ],
)
def test_collision_invalid_target(ticks, part):
    world = physics.CollisionWorld(default_urdf_calibration(), default_lightbox_config())
    with pytest.raises(physics.PlanningError, match=part):
        physics.plan_motion(
            world, DEMO_START, ticks, qt.DEFAULT_FOLLOWER_JOINT_LIMITS, DEMO_PROFILE, threading.Event()
        )


@pytest.mark.parametrize("span,speed,accel", [(1, 100, 120), (60, 100, 120), (1434, 100, 120), (600, 60, 45)])
def test_smooth_return_timing(span, speed, accel):
    count, ramp = physics.return_timing(span, speed, accel)
    q = span * np.array([physics.return_progress(i / count, ramp) for i in range(count + 1)])
    velocity = np.diff(q) * physics.PLAN_HZ
    acceleration = np.diff(velocity) * physics.PLAN_HZ
    assert q[0] == 0 and q[-1] == span and np.all(velocity >= 0)
    assert np.allclose(q + q[::-1], span)
    assert max(velocity) <= speed + 1e-7
    assert max(abs(acceleration)) <= accel * (1 - physics.RETURN_SLEW_FRACTION) + 1e-7
    if span == 1434:
        assert 16 < count / physics.PLAN_HZ < 17
        assert np.ptp(velocity[count // 4 : 3 * count // 4]) < 1e-7


@engine
@pytest.mark.parametrize("start", [DEMO_START, START])
def test_planner(start):
    world = physics.CollisionWorld(default_urdf_calibration(), default_lightbox_config())
    path = physics.plan_motion(
        world,
        start,
        DEMO_GOAL[:5] + [1999],
        qt.DEFAULT_FOLLOWER_JOINT_LIMITS,
        DEMO_PROFILE,
        threading.Event(),
    )
    assert path["kind"] in ("direct", "rrt") and path["min_clearance_mm"] >= 5
    assert path["frames"][0] == start and path["frames"][-1] == DEMO_GOAL
    assert all(q[5] == start[5] for q in path["frames"])


class Device:
    def __init__(self):
        self.actual = DEMO_GOAL.copy()
        self.writes = []
        self.fault = ""

    def v1_command(self, cmd, data):
        assert cmd == STOP and not data
        return bytes.fromhex("01 00 00 08 01 02 01 02 03 04")

    def write_positions(self, q):
        self.writes.append(q.copy())
        self.actual = q.copy()

    def read_positions(self, **kwargs):
        if self.writes and self.fault == "comm":
            raise OSError("communication lost")
        if self.writes and self.fault == "tracking":
            return [self.actual[0] + 80, *self.actual[1:]]
        return self.actual.copy()


@pytest.fixture
def arm(tmp_path):
    cfg = tmp_path / "sorting_bins.json"
    shutil.copyfile(qt.DEFAULT_SORTING_CONFIG, cfg)
    bus = NexArmBusManager(
        config_path=cfg, cal_path=tmp_path / "cal.json", lightbox_path=tmp_path / "lamp.json"
    )
    service = PhotoService(bus, LOG)
    app = FastAPI()
    app.include_router(service.router)
    dev = Device()
    bus._follower_bus = dev
    bus._snapshot.follower_connected = True
    bus._publish_v1(BoardStatus("pc", 0, True, False, True, 2, bytes(4)))
    bus._snapshot.ts = time.time()
    session = bus.get_snapshot()["firmware"]["session"]
    stop = threading.Event()

    def heartbeat():
        while not stop.wait(0.15) and bus.follower_pulse(session):
            pass

    worker = threading.Thread(target=heartbeat, daemon=True)
    worker.start()
    yield TestClient(app), bus, dev
    stop.set()
    worker.join(1)
    service.close()
    if bus._motion_thread:
        bus._motion_thread.join(2)


def wait(api, plan_id):
    for _ in range(600):
        p = api.get("/api/photo-pose/plan/" + plan_id).json()
        if p["state"] not in ("planning", "executing"):
            return p
        time.sleep(0.02)
    pytest.fail("photo task timeout")


def test_save_requires_telemetry(arm, monkeypatch):
    api, bus, dev = arm
    original = bus.config_path.read_bytes()
    bus._snapshot.telemetry_stale = True
    assert api.post("/api/photo-pose/save").status_code == 409
    bus._snapshot.telemetry_stale = False
    assert api.post("/api/photo-pose/save").status_code == 200
    pose = PhotoService(bus, LOG).info()["pose"]
    assert pose["ticks"] == DEMO_GOAL and "port" not in pose
    assert not dev.writes and bus.config_path.read_bytes() == original
    monkeypatch.setattr(physics, "mj", None)
    assert api.post("/api/photo-pose/plan").status_code == 503
    assert api.post("/api/photo-pose/execute", json={"plan_id": "x", "frames": []}).status_code == 422


@engine
def test_offline_preview(arm):
    api, bus, dev = arm
    bus._snapshot.follower_connected = False
    assert api.post("/api/photo-pose/save").status_code == 409
    plan_id = api.post("/api/photo-pose/plan").json()["plan_id"]
    p = wait(api, plan_id)
    assert p["state"] == "ready" and not p["executable"] and p["example_start"]
    assert api.post("/api/photo-pose/execute", json={"plan_id": plan_id}).status_code == 409
    assert not dev.writes


@engine
@pytest.mark.parametrize(
    "case", ["cal", "stale", "estop", "comm", "cancel", "success"]
)
def test_motion_guard(arm, case):
    api, bus, dev = arm
    bus.update_lightbox_config(dict(default_lightbox_config(), calibrated=True, g_mm=500, ap_mm=79.2))
    assert api.post("/api/photo-pose/save").status_code == 200
    dev.actual = DEMO_GOAL.copy()
    dev.actual[3] += 60
    plan_id = api.post("/api/photo-pose/plan").json()["plan_id"]
    p = wait(api, plan_id)
    assert p["executable"] and not dev.writes, p.get("reasons", p)
    bus._snapshot.ts = time.time()
    if case == "stale":
        bus._snapshot.telemetry_stale = True
    if case == "cal":
        bus.update_lightbox_config(dict(bus.get_lightbox_config(), g_mm=180))
    dev.fault = case
    r = api.post("/api/photo-pose/execute", json={"plan_id": plan_id})
    if case in ("cal", "stale"):
        assert r.status_code == 409 and not dev.writes
        return
    assert r.status_code == 200, r.text
    if case in ("estop", "cancel"):
        for _ in range(80):
            if dev.writes:
                break
            time.sleep(0.01)
        if case == "estop":
            bus.estop()
        else:
            restored = api.get("/api/photo-pose").json()["active"]
            assert restored["plan_id"] == plan_id and restored["state"] == "executing"
            api.post("/api/photo-pose/cancel", json={"plan_id": restored["plan_id"]})
        n = len(dev.writes)
    p = wait(api, plan_id)
    if case == "comm":
        assert len(dev.writes) == 1
    if case in ("estop", "cancel"):
        assert n == len(dev.writes)
    assert p["state"] == (
        "completed" if case == "success" else "cancelled" if case == "cancel" else "failed"
    ), p.get("message")
    assert api.post("/api/photo-pose/execute", json={"plan_id": plan_id}).status_code == 409


@engine
@pytest.mark.parametrize("start_drift,mid_lag,end_bias", [(1, 0, 0), (25, 80, 45), (-15, 120, -60)])
def test_photo_motion_ignores_servo_deviation_limits(arm, start_drift, mid_lag, end_bias):
    """Servo jitter, mid-motion lag, and steady-state arrival bias must NOT block or fail photo/return motion."""
    api, bus, dev = arm
    bus.update_lightbox_config(dict(default_lightbox_config(), calibrated=True, g_mm=500, ap_mm=79.2))
    dev.actual = [966, 3029, 1182, 2070, 2046, 2624]
    assert api.post("/api/photo-pose/save").status_code == 200
    dev.actual[1] = 3089
    pid = api.post("/api/photo-pose/plan").json()["plan_id"]
    plan = wait(api, pid)
    assert plan["executable"] and "tracking" not in plan and not dev.writes

    # Simulate start drift before confirmation and mid-motion lag + final steady bias
    dev.actual[4] = 2046 + start_drift
    dev.actual[5] -= 5
    orig_write = dev.write_positions

    def lagging_write(q):
        orig_write(q)
        dev.actual[1] = q[1] + mid_lag
        dev.actual[2] = q[2] + end_bias

    dev.write_positions = lagging_write
    read_calls = {"n": 0}
    orig_read = dev.read_positions

    def counting_read(**kwargs):
        read_calls["n"] += 1
        return orig_read(**kwargs)

    dev.read_positions = counting_read
    bus._snapshot.ts = time.time()
    assert api.post("/api/photo-pose/execute", json={"plan_id": pid}).status_code == 200
    final = wait(api, pid)
    assert final["state"] == "completed", final.get("message")
    assert dev.writes[-1] == plan["target_ticks"]
    # Macro-step streaming sends ~20Hz chunks (not every 60Hz frame) and does NOT read every frame
    assert len(dev.writes) < plan["trajectory"]["frame_count"]
    assert read_calls["n"] < len(dev.writes)
    report = bus.get_snapshot()["last_motion_report"]
    assert report is not None and report["ok"] is True and report["diffs"][2] == end_bias


@engine
def test_cancel_and_replace(arm):
    api, bus, dev = arm
    bus._snapshot.follower_connected = False
    first = api.post("/api/photo-pose/plan").json()["plan_id"]
    api.post("/api/photo-pose/cancel", json={"plan_id": first})
    assert wait(api, first)["state"] == "cancelled"
    second = api.post("/api/photo-pose/plan").json()["plan_id"]
    assert second != first
    assert api.get("/api/photo-pose/plan/" + first).status_code == 404
    assert api.post("/api/photo-pose/cancel", json={"plan_id": first}).status_code == 404
    api.post("/api/photo-pose/cancel", json={"plan_id": second})
    assert wait(api, second)["state"] == "cancelled"
    assert not dev.writes


def test_retired_controls_are_not_accepted(arm):
    api, bus, dev = arm
    assert api.post("/api/photo-pose/config", json={"speed": 400}).status_code == 404
    assert "settings" not in api.get("/api/photo-pose").json()
    assert api.post(RETURN, json={"destination": "home", "empty_lightbox": True}).status_code == 422
    assert api.post(RETURN, json={"destination": "home", "speed": 400}).status_code == 422
    assert api.post("/api/photo-pose/execute", json={"plan_id": "x", "confirm_empty": True}).status_code == 422
    assert not dev.writes


RETURN = "/api/photo-pose/plan-return"
PHOTO_TICKS = [1054, 1660, 1876, 2074, 2046, 2623]
HOME_TICKS = [962, 3088, 1025, 2057, 2047, 2594]


@engine
@pytest.mark.parametrize("legacy", [True, False])
def test_photo_pose_survives_port_change_but_plan_does_not(arm, legacy):
    api, bus, dev = arm
    bus.update_ports(follower_port="COM10")
    dev.actual = PHOTO_TICKS.copy()
    saved = api.post("/api/photo-pose/save").json()["pose"]
    path = bus.config_path.with_name("photo_pose.json")
    if legacy:
        path.write_text(json.dumps(dict(saved, port="COM10")), encoding="utf-8")
    original = path.read_bytes()

    bus.update_ports(follower_port="COM12")
    dev.actual = [*PHOTO_TICKS[:3], PHOTO_TICKS[3] + 60, PHOTO_TICKS[4], 2500]
    target = [*PHOTO_TICKS[:5], dev.actual[5]]
    bus._snapshot.ts = time.time()
    pid = api.post("/api/photo-pose/plan").json()["plan_id"]
    plan = wait(api, pid)
    assert plan["state"] == "ready" and plan["executable"], plan.get("reasons")
    assert plan["target_ticks"] == target and plan["min_clearance_mm"] >= 5
    assert not dev.writes
    if legacy:
        bus._snapshot.ts = time.time()
        assert api.post("/api/photo-pose/execute", json={"plan_id": pid}).status_code == 200
        assert wait(api, pid)["state"] == "completed"
        assert dev.writes[-1] == target
    else:
        # Already approved frames belong to the connection used to plan them.
        bus.update_ports(follower_port="COM13")
        assert api.post("/api/photo-pose/execute", json={"plan_id": pid}).status_code == 409
        assert not dev.writes
    assert path.read_bytes() == original


@engine
@pytest.mark.parametrize("guard", ["calibration", "collision"])
def test_photo_port_change_keeps_motion_guards(arm, guard):
    api, bus, dev = arm
    dev.actual = PHOTO_TICKS.copy()
    saved = api.post("/api/photo-pose/save").json()["pose"]
    saved["port"] = "COM10"
    if guard == "calibration":
        saved["calibration"] = "0" * 64
    else:
        saved["ticks"] = [3503, 583, 655, 3295, 640, 2415]  # table collision
    bus.config_path.with_name("photo_pose.json").write_text(json.dumps(saved), encoding="utf-8")
    bus.update_ports(follower_port="COM12")
    dev.actual = [*PHOTO_TICKS[:3], PHOTO_TICKS[3] + 60, PHOTO_TICKS[4], 2415]
    bus._snapshot.ts = time.time()
    pid = api.post("/api/photo-pose/plan").json()["plan_id"]
    plan = wait(api, pid)
    if guard == "calibration":
        assert plan["state"] == "ready" and plan["reasons"] == ["关节标定已改变，请重新示教拍照位"]
    else:
        assert plan["state"] == "failed" and "table" in plan["collision"]
    assert not plan["executable"]
    assert api.post("/api/photo-pose/execute", json={"plan_id": pid}).status_code == 409
    assert not dev.writes


def set_home(bus, ticks):
    cfg = qt.load_sorting_config(bus.config_path)
    cfg["poses"]["home"] = ticks
    qt.save_sorting_config(cfg, bus.config_path)


@pytest.fixture
def desktop(arm):
    """Use the gateway's real survey, model and serial worker, with no physical devices."""
    from backend.color_sort import ColorSort

    _, bus, dev = arm
    sorting = ColorSort(bus, object(), lambda: SimpleNamespace(front_cam=1, wrist_cam=2), LOG,
                        default_scene="open_table")
    service = PhotoService(bus, LOG, sorting)
    app = FastAPI()
    app.state.photo = service
    app.include_router(sorting.router)
    app.include_router(service.router)
    set_home(bus, [*DEMO_GOAL[:5], 2600])
    dev.actual[3] += 60
    with TestClient(app) as api:
        yield api, bus, dev, sorting
    service.close()


def survey_r1(api, obstacles=()):
    from backend.table_config import template

    cfg = template("r1")
    cfg["table"].update(surveyed=True, obstacles=list(obstacles))
    response = api.post("/api/color-sort/calibrate", json={"config": cfg, "confirmed": True})
    assert response.status_code == 200, response.text


def plan_return(api, bus, destination="home"):
    bus._snapshot.ts = time.time()
    response = api.post(RETURN, json={"destination": destination})
    assert response.status_code == 200, response.text
    return wait(api, response.json()["plan_id"])


@engine
def test_desktop_return_warns_without_consuming_pending_load(desktop):
    api, bus, dev, sorting = desktop
    request = {"destination": "home"}
    missing = plan_return(api, bus)
    assert missing["executable"] and "复核" in "".join(missing["warnings"])
    survey_r1(api)
    sorting.state["needs_review"] = True
    review = plan_return(api, bus)
    assert review["executable"] and "复核" in "".join(review["warnings"])
    sorting.state["needs_review"] = False
    sorting.state["possible_load"] = True
    sorting.state["load_jammed"] = True
    sorting.load_marker.write_text("jammed", encoding="utf-8")
    sorting.state["scene_type"] = "lightbox"
    pending = plan_return(api, bus)
    assert pending["executable"] and len(pending["warnings"]) == 2
    assert sorting.load_marker.read_text(encoding="utf-8") == "jammed"
    assert sorting.state["load_jammed"] and sorting.state["possible_load"]
    sorting.state["phase"] = "running"
    assert api.post(RETURN, json=request).status_code == 409
    assert not dev.writes


@engine
@pytest.mark.parametrize("grip,expected", [(1194, 1195), (2836, 2833)])
def test_manual_return_rebases_without_photo_metadata_or_timer(desktop, grip, expected):
    api, bus, dev, _ = desktop
    survey_r1(api)
    service = api.app.state.photo
    plan = plan_return(api, bus)
    pid = plan["plan_id"]
    service.deadline = time.monotonic() - 3600
    service.pose_path.write_text("unrelated photo record", encoding="utf-8")
    dev.actual[0] += 15
    dev.actual[5] = grip
    new_start = [*dev.actual[:5], expected]
    assert wait(api, pid)["executable"]
    bus._snapshot.ts = time.time()
    assert api.post("/api/photo-pose/execute", json={"plan_id": pid}).status_code == 200
    result = wait(api, pid)
    assert result["state"] == "completed" and result["rebased"], result.get("message")
    assert result["trajectory"]["sampled_ticks"][0] == new_start
    assert result["warnings"] and all(q[5] == expected for q in dev.writes)
    assert dev.writes[-1] == [*DEMO_GOAL[:5], expected]


@engine
def test_manual_return_retry_after_search_timeout_still_checks_solids(desktop, monkeypatch):
    api, bus, dev, _ = desktop
    survey_r1(api)

    def timeout(*args):
        raise physics.PlanningError("规划超时")

    monkeypatch.setattr(physics, "rrt_connect", timeout)
    plan = plan_return(api, bus)
    assert plan["executable"] and plan["direct_retry"] and "直达" in "".join(plan["warnings"])
    frames = plan["trajectory"]["sampled_ticks"]
    assert frames[0] == dev.actual and frames[-1] == DEMO_GOAL
    assert all(q[5] == dev.actual[5] for q in frames)
    survey_r1(api, [[122, -38, 0, 165, -12, 110]])
    blocked = plan_return(api, bus)
    assert blocked["state"] == "failed" and "固定障碍物" in blocked["message"]
    assert not dev.writes


@engine
def test_manual_return_cancel_during_rebase_has_no_writes(desktop, monkeypatch):
    api, bus, dev, _ = desktop
    survey_r1(api)
    plan = plan_return(api, bus)
    dev.actual[0] += 3
    started = threading.Event()
    route = physics.plan_motion

    def wait_for_cancel(world, start, target, limits, settings, cancel, **kwargs):
        started.set()
        assert cancel.wait(2)
        return route(world, start, target, limits, settings, cancel, **kwargs)

    monkeypatch.setattr(physics, "plan_motion", wait_for_cancel)
    body = {"plan_id": plan["plan_id"]}
    bus._snapshot.ts = time.time()
    assert api.post("/api/photo-pose/execute", json=body).status_code == 200
    assert started.wait(2)
    assert api.post("/api/photo-pose/cancel", json=body).status_code == 200
    assert wait(api, plan["plan_id"])["state"] == "cancelled" and not dev.writes


@engine
def test_confirm_unloaded_only_resolves_the_matching_interruption(desktop):
    api, bus, dev, sorting = desktop
    survey_r1(api)
    path = "/api/color-sort/confirm-empty"
    sorting.publish(possible_load=True)
    old = sorting.status()["load_id"]
    sorting.publish(possible_load=False)
    sorting.publish(possible_load=True)
    load = sorting.status()["load_id"]
    assert old != load
    assert api.post(path, json={"load_id": old, "confirmed_empty": True}).status_code == 409
    assert api.post(path, json={"load_id": load, "confirmed_empty": False}).status_code == 409
    ack = {"load_id": load, "confirmed_empty": True}
    sorting.publish(phase="running")
    assert api.post(path, json=ack).status_code == 409
    assert sorting.load_marker.exists()
    sorting.publish(phase="stopped")
    result = api.post(path, json=ack)
    assert result.status_code == 200 and not result.json()["possible_load"]
    assert not sorting.load_marker.exists() and not dev.writes
    assert api.post(path, json=ack).status_code == 409
    assert plan_return(api, bus)["executable"] and not dev.writes


@engine
@pytest.mark.parametrize("swap", [False, True])
def test_r2_manual_return_uses_new_survey_and_invalidates_on_board_swap(desktop, swap):
    from backend.table_config import template

    api, bus, dev, sorting = desktop
    cfg = template("r2")
    cfg["table"]["surveyed"] = True
    result = api.post("/api/color-sort/calibrate", json={"config": cfg, "confirmed": True})
    assert result.status_code == 200, result.text
    plan = plan_return(api, bus)
    assert plan["return_scene"] == "R2 实体板" and plan["executable"], plan
    assert not dev.writes
    if swap:
        survey_r1(api)
    bus._snapshot.ts = time.time()
    reply = api.post("/api/photo-pose/execute", json={"plan_id": plan["plan_id"]})
    assert reply.status_code == 200
    outcome = wait(api, plan["plan_id"])
    if swap:
        assert outcome["state"] == "failed" and "底板版本" in outcome["message"]
        assert not dev.writes
    else:
        assert outcome["state"] == "completed" and dev.writes
        assert dev.writes == plan["trajectory"]["sampled_ticks"][1:]


@engine
@pytest.mark.parametrize("case", ["survey", "load", "joint", "jaw", "success", "end_bias", "during"])
def test_r1_return_guard_and_confirmed_execution(desktop, case):
    api, bus, dev, sorting = desktop
    survey_r1(api)
    plan = plan_return(api, bus)
    assert plan["return_scene"] == "R1 实体板" and plan["executable"], plan
    assert plan["fps"] == 20 and plan["target_ticks"] == DEMO_GOAL
    assert not dev.writes
    if case == "survey":
        survey_r1(api, [[122, -38, 0, 165, -12, 110]])
    elif case == "load":
        sorting.load_marker.touch()
    elif case in ("joint", "jaw"):
        dev.actual[0 if case == "joint" else 5] += 25
    elif case == "end_bias":
        dev.fault = "tracking"
    elif case == "during":
        write = dev.write_positions

        def change_after_first(q):
            write(q)
            sorting.load_marker.touch()

        dev.write_positions = change_after_first
    bus._snapshot.ts = time.time()
    pid = plan["plan_id"]
    response = api.post("/api/photo-pose/execute", json={"plan_id": pid})
    if case == "survey":
        assert response.status_code == 200
        failed = wait(api, pid)
        assert failed["state"] == "failed" and "固定障碍物" in failed["message"] and not dev.writes
        return
    assert response.status_code == 200, response.text
    result = wait(api, pid)
    if case in ("load", "joint", "jaw", "during"):
        assert result["state"] == "completed" and dev.writes, result
        if case != "during":
            assert result["rebased"]
            assert max(abs(a - b) for a, b in zip(dev.writes[0], result["execution_start"], strict=True)) <= 2
        grip = DEMO_GOAL[5] + (25 if case == "jaw" else 0)
        assert all(q[5] == grip for q in dev.writes)
        assert dev.writes[-1] == [*DEMO_GOAL[:5], grip]
        if case in ("load", "during"):
            assert sorting.load_marker.exists()
    elif case == "end_bias":
        assert result["state"] == "completed" and "从实测位置规划" in result["message"]
        report = bus.get_snapshot()["last_motion_report"]
        assert report["ok"] and not report["precision_ok"] and report["diffs"][0] == 80
        assert report["actual"] == bus.get_snapshot()["follower_ticks"]
        assert not report["failed_axes"] and dev.writes == plan["trajectory"]["sampled_ticks"][1:]
    else:
        assert result["state"] == "completed", result
        assert dev.writes == plan["trajectory"]["sampled_ticks"][1:]


@engine
@pytest.mark.parametrize("target, obstacle", [
    ([1100, 1620, 1241, 1511, 2048, 1790], None),
    ([2100, 1620, 1241, 1511, 2048, 1790], None),
    (DEMO_GOAL, "固定障碍物 1"),
    (HOME_TICKS, "净距不足"),
])
def test_r1_return_uses_physical_geometry_without_virtual_zones(desktop, target, obstacle):
    api, bus, dev, _ = desktop
    survey_r1(api, [[122, -38, 0, 165, -12, 110]] if target == DEMO_GOAL else [])
    if target != HOME_TICKS:
        assert physics.CollisionWorld(bus.get_calibration()).clearance(target)[0] > 0.005
    set_home(bus, target)
    plan = plan_return(api, bus)
    assert plan["target_ticks"][:5] == target[:5]
    if obstacle is None:
        assert plan["state"] == "ready" and plan["executable"] and not dev.writes
        return
    assert plan["state"] == "failed" and obstacle in plan["message"], plan
    assert not plan["executable"] and not dev.writes


@engine
@pytest.mark.parametrize("released", [
    [1485, 1733, 1980, 2698, 2048, 1195],
    [1656, 1890, 1665, 2539, 2048, 1195],
    [1814, 1769, 1905, 2658, 2048, 1195],
])
def test_r1_return_from_each_simulated_drop(desktop, released):
    """Reproduce the three normal TableSimulation withdrawal poses on the printed R1."""
    api, bus, dev, _ = desktop
    survey_r1(api)
    home = [968, 3045, 1071, 2073, 2050, 2599]
    set_home(bus, home)
    dev.actual = released.copy()
    plan = plan_return(api, bus)
    assert plan["executable"] and plan["min_clearance_mm"] >= 5
    assert plan["trajectory"]["sampled_ticks"][0] == released
    assert plan["target_ticks"] == home[:5] + [released[5]]
    assert not dev.writes


@engine
@pytest.mark.parametrize("jammed", [False, True])
def test_r1_high_home_keeps_planned_elbow_lift_without_tracking_abort(desktop, jammed):
    api, bus, dev, _ = desktop
    survey_r1(api)
    set_home(bus, [968, 3045, 1071, 2073, 2050, 2599])
    start = [1037, 3146, 1014, 2037, 2083, 2628]
    dev.actual = start.copy()
    assert plan_return(api, bus, "home")["state"] == "ready"
    plan = plan_return(api, bus, "high_home")
    assert plan["state"] == "ready" and plan["elbow_departure"], plan
    assert plan["target_ticks"] == [968, 3045, 1231, 2073, 2050, 2628]
    assert not dev.writes
    if jammed:
        dev.read_positions = lambda **kwargs: start.copy()
    bus._snapshot.ts = time.time()
    pid = plan["plan_id"]
    assert api.post("/api/photo-pose/execute", json={"plan_id": pid}).status_code == 200
    result = wait(api, pid)
    assert dev.writes and all(q[5] == start[5] for q in dev.writes)
    assert result["state"] == "completed", result
    assert dev.writes[-1] == plan["target_ticks"]
    assert [1037, 3146, 1114, 2037, 2083, 2628] in dev.writes
    report = bus.get_snapshot()["last_motion_report"]
    assert report["precision_ok"] is not jammed
    if jammed:
        assert report["actual"] == start and report["diffs"][2] == -217


@engine
@pytest.mark.parametrize("jaw_drift", [0, -2])
def test_r1_high_home_records_real_elbow_sag_at_finish(desktop, jaw_drift):
    """Replay the measured arm coupling and gravity bias without retrying any step."""
    api, bus, dev, _ = desktop
    survey_r1(api)
    home = [968, 3045, 1071, 2073, 2050, 2599]
    set_home(bus, home)
    start = [1037, 3146, 1014, 2037, 2083, 2627]
    dev.actual = start.copy()
    plan = plan_return(api, bus, "high_home")
    assert plan["executable"] and plan["elbow_departure"]
    lifted = [1037, 3144, 1080, 2044, 2083, 2627 + jaw_drift]
    end = [972, 3051, 1192, 2072, 2055, 2627 + jaw_drift]
    high = plan["target_ticks"]
    write = dev.write_positions
    # The end of the lift and the start of the next leg can round to the same
    # tick. Use the leg's duration rather than searching for the last duplicate.
    from backend import table_unfold

    lift_goal = [*start[:2], start[2] + 100, *start[3:]]
    prefix = table_unfold._interpolate(start, lift_goal)
    first = len(prefix) - 1

    def under_load(q):
        write(q)
        if len(dev.writes) <= first:
            raised = max(0, q[2] - start[2] - 34)
            dev.actual[1] -= round(2 * raised / 66)
            dev.actual[2] = start[2] + raised
            dev.actual[3] += round(7 * raised / 66)
            dev.actual[5] += round(jaw_drift * raised / 66)
        else:
            dev.actual[2] = max(lifted[2], q[2] - 39)
            if q == high:
                dev.actual = end.copy()

    dev.write_positions = under_load
    bus._snapshot.ts = time.time()
    pid = plan["plan_id"]
    assert api.post("/api/photo-pose/execute", json={"plan_id": pid}).status_code == 200
    result = wait(api, pid)
    assert result["state"] == "completed", result.get("message")
    assert dev.writes[:first] == prefix[1:]
    assert all(q[:2] == start[:2] and q[3:] == start[3:] for q in dev.writes[:first])
    assert dev.writes == plan["trajectory"]["sampled_ticks"][1:]
    assert all(q[5] == start[5] for q in dev.writes[first:])
    assert dev.writes[-1] == high and dev.actual == end
    report = bus.get_snapshot()["last_motion_report"]
    assert report["target"] == high and report["diffs"][5] == jaw_drift
    assert report["ok"] and not report["precision_ok"] and report["actual"] == end
    assert report["diffs"][2] == -39 and not report["failed_axes"]
    assert qt.load_sorting_config(bus.config_path)["poses"]["home"] == home


@engine
def test_r1_high_home_checks_start_against_the_same_workcell(desktop):
    api, bus, dev, _ = desktop
    survey_r1(api)
    assert plan_return(api, bus, "high_home")["executable"]
    dev.actual = [1100, 1620, 1241, 1511, 2048, 1790]
    plan = plan_return(api, bus, "high_home")
    assert plan["state"] == "ready" and plan["executable"]
    assert not dev.writes


@engine
def test_return_both_destinations_from_photo(arm):
    """Saved folded home autonomously adjusts to nearest safe nearby pose; high_home lifts J3 +160."""
    api, bus, dev = arm
    dev.actual = PHOTO_TICKS.copy()
    set_home(bus, HOME_TICKS)
    original = bus.config_path.read_bytes()
    bus.update_lightbox_config(dict(default_lightbox_config(), calibrated=True, g_mm=500, ap_mm=79.2,
                                     width_mm=600, depth_mm=500, height_mm=600))
    bus._snapshot.ts = time.time()
    assert api.post("/api/photo-pose/save").status_code == 200
    saved = api.get("/api/photo-pose").json()["pose"]
    for destination in ("home", "high_home"):
        bus._snapshot.ts = time.time()
        response = api.post(RETURN, json={"destination": destination})
        assert response.status_code == 200, response.text
        p = wait(api, response.json()["plan_id"])
        assert p["executable"] is True and p["destination"] == destination, p.get("message")
        assert p["state"] == "ready" and p["min_clearance_mm"] >= 5
        frames = p["trajectory"]["sampled_ticks"]
        assert frames[0] == PHOTO_TICKS
        assert all(f[5] == 2623 for f in frames)
        if destination == "home":
            # Autonomously nudged J3 slightly above folded HOME_TICKS[2]=1025 while keeping J1/J2/J4/J5 unchanged
            assert p["target_ticks"][:2] == HOME_TICKS[:2]
            assert HOME_TICKS[2] < p["target_ticks"][2] < HOME_TICKS[2] + 160
            assert p["target_ticks"][3:5] == HOME_TICKS[3:5]
            assert frames[-1] == p["target_ticks"]
        else:
            assert frames[-1] == [962, 3088, 1185, 2057, 2047, 2623]
    assert not dev.writes and bus.config_path.read_bytes() == original
    assert api.get("/api/photo-pose").json()["pose"] == saved


@engine
def test_return_rejects_invalid_inputs(arm):
    api, bus, dev = arm
    for payload in ({"destination": "other"}, {"destination": "home", "ticks": DEMO_GOAL}):
        assert api.post(RETURN, json=payload).status_code == 422
    for target in (None, [1], [*HOME_TICKS[:2], 4095, *HOME_TICKS[3:]]):
        set_home(bus, target)
        bus._snapshot.ts = time.time()
        assert api.post(RETURN, json={"destination": "high_home"}).status_code == 409
    set_home(bus, [*HOME_TICKS[:2], 4000, *HOME_TICKS[3:]])
    clamped = plan_return(api, bus, "high_home")
    assert clamped["target_ticks"][2] == 4089 and "J3" in "".join(clamped["warnings"])
    set_home(bus, HOME_TICKS)
    bus._snapshot.telemetry_stale = True
    assert api.post(RETURN, json={"destination": "home"}).status_code == 409
    bus._snapshot.telemetry_stale = False
    bus._snapshot.ts = time.time()
    bus.estop()
    assert api.post(RETURN, json={"destination": "home"}).status_code == 409
    assert not dev.writes


@engine
def test_replan_from_stopped_shoulder(arm):
    api, bus, dev = arm
    bus.update_lightbox_config(dict(default_lightbox_config(), calibrated=True, g_mm=500, ap_mm=79.2,
                                     width_mm=600, depth_mm=500, height_mm=600, threshold_height_mm=12,
                                     curtain_drop_mm=48, origin_x_mm=0))
    dev.actual = [1054, 1654, 1853, 2074, 2045, 2624]
    set_home(bus, HOME_TICKS)
    bus._snapshot.ts = time.time()
    pid = api.post(RETURN, json=dict(destination="high_home")).json()["plan_id"]
    p = wait(api, pid)
    assert p["executable"] and p["min_clearance_mm"] >= 5
    assert p["trajectory"]["sampled_ticks"][0] == dev.actual and not dev.writes
    assert 6.5 < p["duration_s"] < 9.0


@engine
def test_retired_profile_ignored_and_physical_obstacles_retained(arm):
    api, bus, dev = arm
    bus.update_lightbox_config(dict(default_lightbox_config(), calibrated=True, g_mm=500, ap_mm=79.2))
    dev.actual = PHOTO_TICKS.copy()
    set_home(bus, HOME_TICKS)
    obsolete = bus.config_path.with_name("photo_limits.json")
    obsolete.write_text("obsolete", encoding="utf8")
    bus._snapshot.ts = time.time()
    pid = api.post(RETURN, json=dict(destination="high_home")).json()["plan_id"]
    p = wait(api, pid)
    assert p["executable"] and "tracking" not in p
    assert obsolete.read_text(encoding="utf8") == "obsolete"
    world = physics.CollisionWorld(default_urdf_calibration(), default_lightbox_config())
    assert "table" in world.names
    assert not ({"stone", "right_frame", "left_frame", "threshold", "top_curtain"} & set(world.names))
    # Table collision is still blocked, whereas lightbox panels no longer block planning
    assert world.clearance([3503, 583, 655, 3295, 640, 2415])[0] <= 0
    assert world.clearance([1708, 1376, 2721, 1919, 3934, 2100])[0] > 0.005


@engine
@pytest.mark.parametrize("case", ["changed", "success", "cancel"])
def test_return_execution_uses_shared_gateway(arm, case):
    api, bus, dev = arm
    bus.update_lightbox_config(dict(default_lightbox_config(), calibrated=True, g_mm=500, ap_mm=79.2))
    set_home(bus, [*DEMO_GOAL[:5], 2600])
    dev.actual[3] += 60
    bus._snapshot.ts = time.time()
    pid = api.post(RETURN, json={"destination": "home"}).json()["plan_id"]
    plan = wait(api, pid)
    assert plan["executable"] and plan["target_ticks"] == DEMO_GOAL and not dev.writes
    if case == "changed":
        set_home(bus, HOME_TICKS)
    bus._snapshot.ts = time.time()
    res = api.post("/api/photo-pose/execute", json={"plan_id": pid})
    if case == "changed":
        assert res.status_code == 200
        failed = wait(api, pid)
        assert failed["state"] == "failed" and "待命位坐标" in failed["message"] and not dev.writes
        return
    assert res.status_code == 200, res.text
    if case == "cancel":
        assert api.post("/api/photo-pose/cancel", json={"plan_id": pid}).status_code == 200
    final = wait(api, pid)
    assert final["state"] == ("cancelled" if case == "cancel" else "completed")
    if case == "success":
        assert dev.writes[-1] == DEMO_GOAL and "待命位" in final["message"]
    assert api.post("/api/photo-pose/execute", json={"plan_id": pid}).status_code == 409


@engine
@pytest.mark.parametrize(
    "folded_start",
    [
        [964, 3046, 1046, 2068, 2050, 2599],  # refined gripper_link/link2 gap ~4 mm
        [962, 3088, 1025, 2057, 2047, 2594],  # folded shoulder
    ],
)
def test_folded_start_auto_unfolds_j3_before_planning_photo_pose(arm, folded_start):
    """Fully folded start postures auto-lift J3 first so one-click photo planning succeeds."""
    api, bus, dev = arm
    bus.update_lightbox_config(
        dict(default_lightbox_config(), calibrated=True, g_mm=500, ap_mm=79.2, width_mm=600, depth_mm=500, height_mm=600)
    )
    dev.actual = PHOTO_TICKS.copy()
    assert api.post("/api/photo-pose/save").status_code == 200
    dev.actual = folded_start.copy()
    bus._snapshot.ts = time.time()
    pid = api.post("/api/photo-pose/plan").json()["plan_id"]
    plan = wait(api, pid)
    assert plan["state"] == "ready" and plan["executable"] is True, plan.get("message")
    assert plan["min_clearance_mm"] >= 5
    sampled = plan["trajectory"]["sampled_ticks"]
    assert sampled[0] == folded_start
    assert sampled[-1] == PHOTO_TICKS[:5] + [folded_start[5]]
    # First motion lifts J3 while keeping J1/J2/J4/J5 stationary
    first_moved = next(f for f in sampled[1:] if f != folded_start)
    assert first_moved[2] > folded_start[2]
    assert first_moved[0] == folded_start[0] and first_moved[1] == folded_start[1]


@engine
def test_folded_auto_unfold_still_rejects_external_obstacle_start():
    """Auto-unfold must NOT bypass external obstacle collisions (e.g. table) at start."""
    world = physics.CollisionWorld(default_urdf_calibration(), default_lightbox_config())
    table_hit = [3503, 583, 655, 3295, 640, 2415]
    with pytest.raises(physics.PlanningError, match="table"):
        physics.plan_motion(
            world, table_hit, DEMO_GOAL, qt.DEFAULT_FOLLOWER_JOINT_LIMITS, DEMO_PROFILE, threading.Event()
        )

