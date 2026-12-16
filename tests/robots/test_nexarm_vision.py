"""Offline Studio camera, collision and execution interlock regression tests."""

from __future__ import annotations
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
from backend.photo_pose import PhotoService, DEMO_START, DEMO_GOAL, DEMO_PROFILE

pytestmark = pytest.mark.base
engine = pytest.mark.skipif(physics.mj is None, reason="optional MuJoCo is not installed")
LOG = SimpleNamespace(emit=lambda *a: None)
ZONE = {"depth_start": 40, "left": -100, "depth": 180, "width": 200, "height": 95}
START = [1100, 1910, 1250, 1750, 2048, 1790]


class Camera:
    opened = []

    def __init__(self, index: int, *args: Any) -> None:
        self.opened.append(index)

    def isOpened(self) -> bool:
        return True

    def read(self) -> tuple:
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
        ([1708, 1376, 2721, 1919, 3934, 2100], "right_frame"),
        ([3299, 2458, 416, 3162, 1672, 1971], "top_curtain"),
        ([3596, 2203, 375, 3851, 3528, 2784], "link2"),
        ([3503, 583, 655, 3295, 640, 2415], "table"),
        (DEMO_GOAL, "stone"),
    ],
)
def test_collision_invalid_target(ticks, part):
    world = physics.CollisionWorld(default_urdf_calibration(), default_lightbox_config(), ZONE)
    with pytest.raises(physics.PlanningError, match=part):
        physics.plan_motion(
            world, DEMO_START, ticks, qt.DEFAULT_FOLLOWER_JOINT_LIMITS, DEMO_PROFILE, threading.Event()
        )


@engine
@pytest.mark.parametrize("start,kind", [(DEMO_START, "rrt"), (START, "direct")])
def test_planner(start, kind):
    world = physics.CollisionWorld(default_urdf_calibration(), default_lightbox_config(), None)
    path = physics.plan_motion(
        world,
        start,
        DEMO_GOAL[:5] + [1999],
        qt.DEFAULT_FOLLOWER_JOINT_LIMITS,
        DEMO_PROFILE,
        threading.Event(),
    )
    assert path["kind"] == kind and path["min_clearance_mm"] >= 5
    assert path["frames"][0] == start and path["frames"][-1] == DEMO_GOAL
    assert all(q[5] == start[5] for q in path["frames"])


class Device:
    def __init__(self):
        self.actual = DEMO_GOAL.copy()
        self.writes = []
        self.fault = ""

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
    bus._snapshot.state = "IDLE_MONITOR"
    bus._snapshot.sync_mode = "pc"
    bus._snapshot.ts = time.time()
    yield TestClient(app), bus, dev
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
    assert PhotoService(bus, LOG).info()["pose"]["ticks"] == DEMO_GOAL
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
    "case", ["start", "grip", "cal", "stale", "estop", "comm", "cancel", "tracking", "success"]
)
def test_motion_guard(arm, case):
    api, bus, dev = arm
    bus.update_lightbox_config(dict(default_lightbox_config(), calibrated=True, g_mm=166))
    assert api.post("/api/photo-pose/save").status_code == 200
    assert (
        api.post(
            "/api/photo-pose/config",
            json=dict(
                speed=200,
                acceleration=500,
                tracking_ticks=1,
                margin_mm=2,
                zone=dict(ZONE, depth_start=185, depth=35, height=30),
            ),
        ).status_code
        == 200
    )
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
    if case == "start":
        dev.actual[0] += 2
    if case == "grip":
        dev.actual[5] += 2
    dev.fault = case
    r = api.post("/api/photo-pose/execute", json={"plan_id": plan_id})
    if case in ("cal", "start", "grip", "stale"):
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
    if case in ("comm", "tracking"):
        assert len(dev.writes) == 1
    if case in ("estop", "cancel"):
        assert n == len(dev.writes)
    assert p["state"] == (
        "completed" if case == "success" else "cancelled" if case == "cancel" else "failed"
    ), p.get("message")
    assert api.post("/api/photo-pose/execute", json={"plan_id": plan_id}).status_code == 409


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


def test_reject_invalid_zone_and_excess_speed(arm):
    api, bus, dev = arm
    for values in ({"speed": 400}, {"zone": dict(ZONE, depth=600)}):
        profile = dict(DEMO_PROFILE, zone=ZONE, tracking_ticks=2)
        profile.update(values)
        assert api.post("/api/photo-pose/config", json=profile).status_code == 422
    assert api.get("/api/photo-pose").json()["settings"] is None
