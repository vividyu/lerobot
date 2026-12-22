"""Offline Studio -> simulated leader + production follower simulator -> PyAV -> LeRobot."""

from __future__ import annotations

import json
import struct
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "studio")]
from backend import pick_capture, server, vision  # noqa: E402
from backend.bus_manager import NexArmBusManager  # noqa: E402
from tests.robots import test_nexarm_v1 as v1  # noqa: E402
from tests.robots.test_nexarm_studio_backend import _FakeBus  # noqa: E402

pytestmark = pytest.mark.dataset
REPO = "local/jade_pick_place_v1"
START = "/api/pick/start"
STATUS = "/api/pick/status"
STOP = "/api/pick/stop"


class Leader(_FakeBus):
    def __init__(self):
        super().__init__("LEADER", is_leader=True)
        self.releases = 0
        self.samples = 0
        self.positions = [978, 952, 1160, 2013, 2120, 1989]

    def set_torque(self, enable):
        assert enable is False
        self.releases += 1
        super().set_torque(enable)

    def read_positions(self, retries=1):
        self.samples += 1
        self.positions[1] = 952 + self.samples
        self.positions[2] = 1160 + 2 * self.samples
        self.positions[5] = 1989 - self.samples % 50
        return super().read_positions(retries)


class SyntheticCamera:
    def __init__(self, index, _backend):
        self.index = index
        self.released = False
        self.stalled = False
        self.count = 0

    def isOpened(self):
        return True

    def set(self, *_):
        return True

    def read(self):
        time.sleep(0.023 if self.index == 1 else 0.045)
        self.count += 1
        if self.stalled:
            return False, None
        color = (10, self.count % 128, 225) if self.index == 1 else (225, self.count % 128, 10)
        return True, np.full((480, 640, 3), color, np.uint8)

    def release(self):
        self.released = True


@pytest.fixture
def pair(monkeypatch, tmp_path):
    if not v1.OEM_SIM.is_file():
        pytest.skip("Build the OEM-compatible C++ follower simulator")
    cameras = {}
    hw = SimpleNamespace(front_cam="1", wrist_cam="2", follower_port="SIM", leader_port="LEADER", fps="30")

    def camera(index, backend):
        cameras[index] = SyntheticCamera(index, backend)
        return cameras[index]

    monkeypatch.setattr(vision.cv2, "VideoCapture", camera)
    monkeypatch.setattr(server.launcher_core, "HF_LEROBOT_CACHE", tmp_path / "datasets")
    monkeypatch.setattr(server.launcher_core, "read_nexarm_yaml", lambda *_: hw)
    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "torch"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")
    with v1.controller(v1.OEM_SIM) as sim, v1.gateway(tmp_path, monkeypatch, sim) as rig:
        api, mgr, _ = rig
        v1.oem_unlock(rig)
        assert v1.control(api, mgr, "pc").status_code == 200
        leader = Leader()

        def factory(port, **kwargs):
            assert port == "LEADER"
            return leader

        mgr._bus_factory = factory
        page = mgr.open_page(v1.PAGE)

        def identity():
            snap = mgr.get_snapshot(page)
            return {"session": snap["firmware"]["session"], "page_id": v1.PAGE, "pulse_token": snap["pulse_token"]}

        assert v1.page_power(api, identity()).status_code == 200
        NexArmBusManager.start_background_poll(mgr)
        headers = {"X-NexArm-Page": v1.PAGE, "X-NexArm-Session": str(v1.session(mgr))}

        def start(**overrides):
            body = {**identity(), "confirmed": True, "repo_id": REPO, "fps": 10, "task": "夹起白玉并放到垫上"}
            return api.post(START, json={**body, **overrides}, headers=headers)

        def wait(*phases, minimum=0, timeout=12):
            end = time.perf_counter() + timeout
            while time.perf_counter() < end:
                status = api.get(STATUS).json()
                if status["phase"] in phases and status["frames"] >= minimum:
                    return status
                assert status["phase"] != "error", status
                if not mgr.get_snapshot()["estop"]:
                    mgr.follower_pulse(**{k if k != "pulse_token" else "token": v for k, v in identity().items()})
                time.sleep(0.035)
            pytest.fail(f"waiting for {phases}: {api.get(STATUS).json()}")

        def stop(save=True, rid=None):
            return api.post(STOP, json={"recording_id": rid or api.get(STATUS).json()["recording_id"], "save": save})

        yield SimpleNamespace(api=api, mgr=mgr, sim=sim, leader=leader, cameras=cameras, hw=hw, headers=headers,
                              root=tmp_path / "datasets" / REPO, start=start, stop=stop, wait=wait)


def test_pick_joint_teleoperation_to_real_dataset(pair, monkeypatch):
    from lerobot.datasets import LeRobotDataset

    p = pair
    assert p.start().status_code == 200
    p.wait("recording", minimum=1)
    assert p.start().status_code == 409
    assert p.stop(False, "1" * 32).status_code == 409
    assert p.api.post("/api/jobs/start", json={"kind": "train"}, headers=p.headers).status_code == 409
    assert p.api.post("/api/motion/gripper", json={"action": "open"}, headers=p.headers).status_code == 409
    assert p.api.post("/api/trajectories/record/stop").status_code == 409
    p.wait("recording", minimum=11)
    assert p.stop().status_code == 200
    status = p.wait("saved", timeout=40)
    assert status["frames"] == status["total_frames"] >= 11
    assert status["episodes"] == 1 and status["max_skew_ms"] < 100
    assert all(c.released for c in p.cameras.values())
    assert not p.leader.connected and p.leader.releases == 1
    assert p.sim.history.count(98) == 1 and 0xE4 not in p.sim.history and 0xE5 in p.sim.history
    goals = [struct.unpack("<6h", data) for cmd, data in p.sim.payloads if cmd == 97]
    assert len(goals) > status["frames"] * 2
    ds = LeRobotDataset(REPO, root=p.root, video_backend="pyav")
    assert ds.num_frames == status["frames"] and ds.fps == 10
    stamps = [json.loads(row) for row in (p.root / "timing/episode-000000.jsonl").read_text().splitlines()]
    assert len(stamps) == len(ds)
    for i in range(len(ds)):
        s = stamps[i]
        assert max(s["front_time"], s["wrist_time"]) <= s["state_time"] <= s["action_time"]
        assert s["action_time"] - min(s["front_time"], s["wrist_time"]) <= 0.1
        frame = ds[i]
        front, wrist = (frame["observation.images." + cam] for cam in ("front", "wrist"))
        assert front[0].mean() > front[2].mean() and wrist[0].mean() < wrist[2].mean()
        action = tuple(frame["action"].tolist())
        state = tuple(frame["observation.state"].tolist())
        assert action in goals and state != action
        n = (action[2] - 1160) // 2
        assert action[1] == 3144 - n and action[5] == 2597 - 4 * (n % 50)
    datasets = p.api.get("/api/health").json()["datasets"]
    assert any(row["repo_id"] == REPO and row["pick_fps"] == 10 and row["pick_task"] == status["task"]
               for row in datasets)
    monkeypatch.setattr(server.ExternalJobManager, "start", lambda self, kind, cmd: {"cmd": cmd})
    params = {"repo_id": REPO, "policy": "act", "pick_fps": 10}
    res = p.api.post("/api/jobs/start", json={"kind": "train", "params": params}, headers=p.headers)
    assert res.status_code == 200, res.text
    assert {"--policy.chunk_size=20", "--policy.n_action_steps=1", "--dataset.video_backend=pyav",
            "--num_workers=0", "--policy.pretrained_backbone_weights=null", f"--dataset.root={p.root}"} <= set(res.json()["cmd"])


def test_pick_requires_session_and_explicit_confirmation(pair):
    p = pair
    assert p.start(confirmed=False).status_code == 409
    assert p.start(repo_id="../outside").status_code == 422
    assert p.start(fps=12).status_code == 409
    assert p.start(page_id="b" * 32).status_code == 409
    assert p.start(session=0).status_code == 409
    assert p.start(pulse_token="expired").status_code == 409
    p.hw.wrist_cam = p.hw.front_cam
    assert p.start().status_code == 409
    assert not p.cameras and p.leader.releases == 0 and 97 not in p.sim.history


def test_camera_rate_check_precedes_leader_release_or_follower_motion(pair):
    # The wrist cannot provide 30 Hz. The front may also fall short on a loaded Windows runner.
    assert pair.start(fps=30).status_code == 200
    error = pair.wait("error")["error"]
    assert "摄像头" in error and "低于所选 30 Hz" in error
    assert pair.leader.releases == 0 and 97 not in pair.sim.history
    assert not pair.root.exists()


def test_cancel_during_alignment_never_resumes(pair, monkeypatch):
    seen = []
    write = pair.mgr._follower_bus.write_positions

    def capture(goal):
        write(goal)
        seen.append(goal)

    monkeypatch.setattr(pair.mgr._follower_bus, "write_positions", capture)
    assert pair.start().status_code == 200
    deadline = time.perf_counter() + 3
    while not seen and time.perf_counter() < deadline:
        pair.wait("preparing")
        time.sleep(0.01)
    assert seen
    assert pair.stop(False).status_code == 200
    count = len(seen)
    pair.wait("discarded")
    assert len(seen) == count and not pair.root.exists()


@pytest.mark.parametrize("fault", ["cancel", "discard", "estop", "camera", "leader", "feedback", "lease", "short", "timeout"])
def test_pick_incomplete_episodes_do_not_enter_dataset(pair, monkeypatch, fault):
    p = pair
    if fault == "timeout":
        monkeypatch.setattr(pick_capture, "MAX_SECONDS", 1)
    assert p.start().status_code == 200
    if fault == "cancel":
        assert p.stop(False).status_code == 200
        p.wait("discarded")
        assert p.leader.releases == 0 and 97 not in p.sim.history
    else:
        p.wait("recording", minimum=1)
        if fault in ("discard", "short"):
            assert p.stop(fault == "short").status_code == 200
        elif fault == "estop":
            assert p.api.post(v1.STOP).status_code == 200
        elif fault == "camera":
            p.cameras[2].stalled = True
        elif fault == "leader":
            monkeypatch.setattr(p.leader, "read_positions", lambda *_: None)
        elif fault == "feedback":
            monkeypatch.setattr(p.mgr._follower_bus, "read_positions", lambda **_: None)
        elif fault == "lease":
            p.mgr._v1.pulse_at -= v1.UI_TIMEOUT + 1
            v1.service(p.mgr)
        p.wait("discarded" if fault == "discard" else "error")
        if fault in ("estop", "feedback", "lease"):
            assert p.mgr.get_snapshot()["estop"]
            assert 97 not in p.sim.history[p.sim.history.index(0xE1) + 1:]
    assert not p.root.exists() and not p.leader.connected
    assert all(camera.released for camera in p.cameras.values())
