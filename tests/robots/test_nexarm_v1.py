"""Studio -> motor driver -> in-memory USB -> production follower C++ -> simulated AT32."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "studio")]
from backend.bus_manager import NexArmBusManager  # noqa: E402
from backend.follower_v1 import BoardStatus, parse_mac  # noqa: E402
from backend.server import create_app  # noqa: E402
from lerobot.motors.nexarm.nexarm import NexArmMotorsBus  # noqa: E402

SIM = Path(os.getenv("NEXARM_SIMULATOR", ROOT.parents[1] / "firmware/nexarm-follower/.build/simulator.exe"))
MAC = "02:03:04:05:06:07"
LEADER = "LEADER 020304050607 978 952 1080 2013 2120 1989"
CONNECT = {"firmware_v1": True, "follower_port": "SIM", "leader_port": "LEADER"}
CONTROL = "/api/follower/control"
TORQUE = "/api/motion/torque"
STOP = "/api/motion/estop"


@pytest.mark.parametrize("mac", ["", "00:00:00:00:00:00", "ff:ff:ff:ff:ff:ff", "010203040506", "xyz"])
def test_v1_invalid_mac(mac):
    with pytest.raises(ValueError):
        parse_mac(mac)


@pytest.mark.parametrize(
    "raw",
    [
        bytes(10),
        bytes([1, 6, 0, 0, 0, 2, 0, 0, 0, 0]),
        bytes([1, 1, 0, 0, 4, 2, 0, 0, 0, 0]),
        bytes([1, 1, 0, 0, 1, 2, 1, 0, 0, 0]),
        bytes([1, 5, 0, 0, 3, 2, 0, 0, 0, 0]),
    ],
)
def test_v1_invalid_status(raw):
    class Broken:
        def v1_command(self, cmd, data):
            return raw

    with pytest.raises(RuntimeError):
        BoardStatus.read(Broken())


class Simulator:
    def __init__(self):
        self.process = subprocess.Popen([str(SIM)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.lock = threading.RLock()
        self.rx = bytearray()
        self.history = []
        self.drop = None
        self.paused = threading.Event()
        self.resume = threading.Event()
        self.pause = None
        self.is_open = True

    def close(self):
        self.is_open = False

    def step(self, command):
        with self.lock:
            self.process.stdin.write(command + "\n")
            self.process.stdin.flush()
            result = json.loads(self.process.stdout.readline())
            assert "error" not in result
            self.rx.extend(bytes.fromhex(result["usb"]))
            return result

    def write(self, data):
        cmd = data[4]
        self.history.append(cmd)
        with self.lock:
            self.step("USB " + data.hex())
            self.step("STEP 4")
            if cmd == self.drop:
                self.rx.clear()
        if cmd == self.pause:
            self.paused.set()
            assert self.resume.wait(3)
        return len(data)

    def reset_input_buffer(self):
        self.rx.clear()

    @property
    def in_waiting(self):
        return len(self.rx)

    def read(self, n):
        data = bytes(self.rx[:n])
        del self.rx[:n]
        return data


@pytest.fixture
def rig(tmp_path):
    if not SIM.is_file():
        pytest.skip("Run firmware/nexarm-follower/build_sim.py or set NEXARM_SIMULATOR")
    sim = Simulator()

    class MemoryBus(NexArmMotorsBus):
        def connect(self):
            assert self.port == "SIM"
            self._serial = sim

    mgr = NexArmBusManager(
        bus_factory=MemoryBus,
        config_path=tmp_path / "config.json",
        traj_dir=tmp_path / "traj",
        cal_path=tmp_path / "cal.json",
        lightbox_path=tmp_path / "box.json",
    )
    mgr.start_background_poll = lambda: None
    try:
        with TestClient(create_app(mgr, auto_connect_on_startup=False, audit_log_path=None)) as api:
            yield api, mgr, sim
    finally:
        sim.resume.set()
        sim.process.stdin.close()
        sim.process.wait(timeout=3)
        sim.process.stdout.close()


def session(mgr):
    return mgr.get_snapshot()["firmware"]["session"]


def control(api, mgr, action, **kwargs):
    return api.post(CONTROL, json={"session": session(mgr), "confirmed": True, "action": action, **kwargs})


def power(api, mgr, enable=True):
    return api.post(TORQUE, json={"session": session(mgr), "enable": enable})


def service(mgr):
    mgr._v1.checked_at = 0
    mgr._service_v1()


def connect(rig):
    api, mgr, sim = rig
    snap = api.post("/api/connect", json=CONNECT).json()
    assert snap["estop"] and snap["firmware"]["mode"] == "locked"
    assert sim.history == [0xE0, 96]
    assert "challenge" not in snap["firmware"]
    assert api.post("/api/motion/reset-estop").status_code == 409
    assert control(api, mgr, "unlock").json()["firmware"]["mode"] == "idle"


def listen(rig, leader=LEADER):
    api, mgr, sim = rig
    connect(rig)
    assert control(api, mgr, "listen", mac=MAC).json()["firmware"]["mode"] == "listening"
    assert control(api, mgr, "follow").status_code == 409
    sim.step(leader)
    sim.step("STEP 20")
    service(mgr)
    assert mgr.get_snapshot()["firmware"]["fresh"]
    assert power(api, mgr).json()["firmware"]["authorized"]


def follow(rig):
    api, mgr, sim = rig
    listen(rig)
    out = control(api, mgr, "follow")
    assert out.status_code == 200, out.text
    assert out.json()["sync_mode"] == "espnow"
    assert sim.step("STEP 0")["moves"] == 0


def test_v1_no_fallback_or_automatic_unlock(rig):
    api, mgr, sim = rig
    sim.drop = 0xE0
    assert api.post("/api/connect", json=CONNECT).status_code == 409
    assert sim.history == [0xE0] and mgr.get_snapshot()["firmware"] is None


def test_v1_confirmation_sessions_and_pc(rig):
    api, mgr, sim = rig
    connect(rig)
    old = session(mgr)
    assert control(api, mgr, "pc", confirmed=False).status_code == 409
    assert control(api, mgr, "pc").json()["sync_mode"] == "pc"
    assert api.post(TORQUE, json={"enable": True, "session": old}).status_code == 409
    assert api.post("/api/follower/pulse", json={"session": old}).json() == {"ok": False}
    assert api.post("/api/sync-mode", json={"mode": "espnow", "confirmed": True}).status_code == 409
    assert api.post("/api/calibration/midpoint", json={}).status_code == 409
    assert (
        api.post("/api/motion/test-arm", json={"target": "leader", "profile": "two-axis"}).status_code == 409
    )
    assert api.post("/api/motion/jog", json={"ticks": [978, 3144, 1065, 2013, 2120, 2597]}).status_code == 409
    assert power(api, mgr).status_code == 200
    service(mgr)
    assert sim.history[-1] == 0xE5
    assert mgr._safe_write_positions(
        mgr._follower_bus, [978, 3144, 1065, 2013, 2120, 2597], mgr._motion_gen, None
    )
    assert api.post("/api/motion/read-position").json()["follower_ticks"][2] == 1065
    assert power(api, mgr, False).json()["firmware"]["mode"] == "idle"
    assert sim.step("STEP 10")["off"] == 1
    assert sim.history.count(98) == 2


def test_v1_joint_follow_heartbeat_and_pc_handoff(rig):
    api, mgr, sim = rig
    follow(rig)
    for _ in range(8):
        assert api.post("/api/follower/pulse", json={"session": session(mgr)}).json()["ok"]
        assert sim.step("STEP 150")["mode"] == 5
        service(mgr)
    s = sim.step("STEP 1")
    assert s["moves"] > 0 and s["pos"] == [978, 3144, 1080, 2013, 2120, 2597]
    assert sim.history.count(0xE5) == 8 and s["on"] == 1
    assert 97 not in sim.history and not {33, 69, 128, 129}.intersection(sim.history)
    assert api.post("/api/motion/jog", json={"ticks": s["pos"]}).status_code == 409
    assert control(api, mgr, "pc").json()["firmware"]["authorized"] is False
    sim.step(LEADER.replace("1080", "1120"))
    assert sim.step("STEP 250")["moves"] == s["moves"]
    assert sim.history.count(98) == 1


@pytest.mark.parametrize("fault", ["radio", "board_heartbeat", "page", "missing_ack"])
def test_v1_lease_loss(rig, fault):
    api, mgr, sim = rig
    follow(rig)
    if fault == "radio":
        sim.step("OFF")
        assert sim.step("STEP 121")["mode"] == 0
    elif fault == "board_heartbeat":
        assert sim.step("STEP 601")["mode"] == 0
    elif fault == "page":
        mgr._v1.pulse_at -= 2
        assert not mgr.follower_pulse(session(mgr))
    else:
        sim.drop = 0xE5
    service(mgr)
    assert mgr.get_snapshot()["estop"] and mgr.get_snapshot()["firmware"]["mode"] == "locked"
    moves = sim.step("STEP 0")["moves"]
    sim.step(LEADER)
    assert sim.step("STEP 300")["moves"] == moves
    assert control(api, mgr, "follow").status_code == 409


def test_v1_estop_no_ack_requires_new_stop(rig):
    api, mgr, sim = rig
    follow(rig)
    sim.drop = 0xE1
    out = api.post(STOP).json()
    assert out["estop"] and out["firmware"]["mode"] == "unknown"
    assert control(api, mgr, "unlock").status_code == 409
    sim.drop = None
    out = api.post(STOP).json()
    assert out["firmware"]["mode"] == "locked"
    assert control(api, mgr, "unlock").json()["firmware"]["mode"] == "idle"
    assert sim.step("STEP 1000")["moves"] == 0


def test_v1_alignment_mismatch(rig):
    api, mgr, sim = rig
    listen(rig, LEADER.replace("1080", "1260"))
    assert control(api, mgr, "follow").status_code == 409
    assert mgr.get_snapshot()["estop"]
    assert sim.step("STEP 100")["moves"] == 0


def test_v1_interrupt_handoff(rig):
    api, mgr, sim = rig
    listen(rig)
    sim.pause = 0xE4
    with ThreadPoolExecutor(2) as pool:
        change = pool.submit(control, api, mgr, "follow")
        assert sim.paused.wait(2)
        stop = pool.submit(api.post, STOP)
        try:
            assert mgr._estop_requested.wait(1)
        finally:
            sim.resume.set()
        assert change.result().status_code == 409
        assert stop.result().json()["firmware"]["mode"] == "locked"
    assert sim.history[-1] == 0xE1
    assert sim.step("STEP 800")["moves"] == 0


def test_v1_poll_thread_during_motion_and_disconnect(rig):
    api, mgr, sim = rig
    follow(rig)
    NexArmBusManager.start_background_poll(mgr)
    deadline = time.monotonic() + 1
    while sim.history.count(0xE5) < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert sim.history.count(0xE5) >= 2
    snap = api.post("/api/disconnect").json()
    assert snap["estop"] and snap["firmware"] is None
    assert sim.step("STEP 10")["mode"] == 0


def test_v1_pc_jog_stop_and_stale_session(rig):
    api, mgr, sim = rig
    connect(rig)
    assert control(api, mgr, "pc").status_code == 200
    assert power(api, mgr).status_code == 200
    owner = session(mgr)
    NexArmBusManager.start_background_poll(mgr)
    request = {"ticks": [978, 3144, 1160, 2013, 2120, 2597], "duration_s": 2.0}
    for headers in ({}, {"X-NexArm-Session": str(owner - 1)}):
        assert api.post("/api/motion/jog", json=request, headers=headers).status_code == 409
    assert (
        api.post("/api/motion/jog", json=request, headers={"X-NexArm-Session": str(owner)}).status_code == 200
    )
    deadline = time.monotonic() + 1
    while (sim.history.count(0xE5) < 2 or sim.history.count(97) < 3) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert sim.history.count(0xE5) >= 2 and sim.history.count(97) >= 3
    assert control(api, mgr, "idle").status_code == 409
    assert api.post(STOP).json()["firmware"]["mode"] == "locked"
    mgr._motion_thread.join(timeout=1)
    assert not mgr._motion_thread.is_alive()
    assert sim.history.count(98) == 1
    assert not set(sim.history[sim.history.index(0xE1) + 1 :]).intersection({97, 98, 0xE5})
    assert api.post(TORQUE, json={"enable": True, "session": owner}).status_code == 409
    assert control(api, mgr, "unlock").json()["firmware"]["mode"] == "idle"
    n = sim.step("STEP 0")["moves"]
    assert sim.step("STEP 2500")["moves"] == n


def test_v1_disconnect_and_reconnect_stays_locked(rig):
    api, mgr, sim = rig
    follow(rig)
    owner = session(mgr)
    assert api.post("/api/disconnect").json()["estop"]
    assert sim.history[-1] == 0xE1
    assert api.post("/api/connect", json=CONNECT).status_code == 409
    assert api.post("/api/motion/reset-estop").status_code == 200
    assert api.post("/api/connect", json=CONNECT).json()["firmware"]["mode"] == "locked"
    assert sim.history[-3:] == [0xE1, 0xE0, 96]
    assert control(api, mgr, "unlock", session=owner).status_code == 409
    assert api.post("/api/motion/read-position").status_code == 200
    assert power(api, mgr, False).json()["firmware"]["mode"] == "locked"
    assert sim.step("STEP 1")["off"] == 1


def test_v1_reject_changed_challenge_and_failed_power_confirmation(rig):
    api, mgr, sim = rig
    api.post("/api/connect", json=CONNECT)
    sim.step("USB ffffff02e11d")  # external STOP, new board token
    assert control(api, mgr, "unlock").status_code == 409
    assert 0xE2 not in sim.history
    assert control(api, mgr, "unlock").status_code == 200
    assert control(api, mgr, "pc").status_code == 200
    sim.drop = 0xE0
    assert power(api, mgr).status_code == 409
    assert sim.history[-1] == 0xE1
    assert 98 not in sim.history


def test_v1_wrong_radio_never_authorizes_follow(rig):
    api, mgr, sim = rig
    connect(rig)
    assert control(api, mgr, "listen", mac=MAC).status_code == 200
    sim.step(LEADER.replace("020304050607", "020304050609"))
    sim.step("STEP 50")
    service(mgr)
    assert not mgr.get_snapshot()["firmware"]["fresh"]
    assert power(api, mgr).status_code == 409
    assert control(api, mgr, "follow").status_code == 409
    assert not {98, 0xE4}.intersection(sim.history)


def test_v1_stale_pose_cannot_authorize_power(rig):
    api, mgr, sim = rig
    connect(rig)
    assert control(api, mgr, "pc").status_code == 200
    sim.drop = 96
    assert power(api, mgr).status_code == 409
    assert sim.history[-2:] == [96, 0xE1]
    assert mgr.get_snapshot()["estop"] and 98 not in sim.history


def test_v1_lost_feedback_mid_jog(rig):
    api, mgr, sim = rig
    connect(rig)
    assert control(api, mgr, "pc").status_code == 200
    assert power(api, mgr).status_code == 200
    sim.pause = 97
    try:
        mgr.jog_to([978, 3144, 1160, 2013, 2120, 2597], duration_s=1)
        assert sim.paused.wait(1)
        sim.drop = 96
    finally:
        sim.resume.set()
    mgr._motion_thread.join(timeout=2)
    assert mgr.get_snapshot()["estop"]
    assert sim.history[-1] == 0xE1
    assert sim.step("STEP 0")["mode"] == 0
