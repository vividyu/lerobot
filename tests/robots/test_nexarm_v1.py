"""Studio -> motor driver -> in-memory USB -> production follower C++ -> simulated AT32."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "studio")]
from backend.bus_manager import NexArmBusManager  # noqa: E402
from backend.follower_v1 import FRAME_MAX_AGE, UI_TIMEOUT, BoardStatus, parse_mac  # noqa: E402
from backend.port_probe import scan_ports  # noqa: E402
from backend.server import create_app  # noqa: E402
from lerobot.motors.nexarm.nexarm import SYSTEM_ID, NexArmMotorsBus, build_frame  # noqa: E402

SIM = Path(os.getenv("NEXARM_SIMULATOR", ROOT.parents[1] / "firmware/nexarm-follower/.build/simulator.exe"))
MAC = "02:03:04:05:06:07"
START = [978, 3144, 1160, 2013, 2120, 2597]
LEADER = "LEADER 020304050607 978 952 1180 2013 2120 1989"
CONNECT = {"firmware_v1": True, "follower_port": "SIM", "leader_port": "LEADER"}
FACTORY_TELEMETRY = build_frame(
    SYSTEM_ID, 11, bytes(12) + struct.pack("<6h", *START)
)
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
        bytes([1, 2, 0, 0, 0x65, 2, 0, 0, 0, 0]),  # aligning outside following
        bytes([1, 5, 0, 0, 0x27, 2, 0, 0, 0, 0]),  # aligning without capability
        bytes([1, 5, 0, 0, 0x87, 2, 0, 0, 0, 0]),  # unknown flag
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
        self.opened = []
        self.history = []
        self.payloads = []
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
        self.payloads.append((cmd, bytes(data[5:-1])))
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
def rig(tmp_path, monkeypatch):
    if not SIM.is_file():
        pytest.skip("Run firmware/nexarm-follower/build_sim.py or set NEXARM_SIMULATOR")
    sim = Simulator()
    monkeypatch.setattr(
        "backend.bus_manager.qt.resolve_ports_from_yaml",
        lambda: {"follower_port": "SIM", "leader_port": "LEADER", "baudrate": 1_000_000},
    )

    class MemoryBus(NexArmMotorsBus):
        def connect(self):
            sim.opened.append(self.port)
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
        app = create_app(mgr, auto_connect_on_startup=False, audit_log_path=None, pairing_path=tmp_path / "pair.json")
        with TestClient(app) as api:
            yield api, mgr, sim
    finally:
        sim.resume.set()
        sim.process.stdin.close()
        sim.process.wait(timeout=3)
        sim.process.stdout.close()


def session(mgr):
    return mgr.get_snapshot()["firmware"]["session"]


@pytest.mark.parametrize(
    "devices,query,roles,commands",
    [
        (["v1", "leader"], True, ["follower", "leader"], [0xE0]),
        (["leader", "factory"], True, ["leader", "unsupported"], []),
        (["factory"], True, ["unsupported"], []),
        (["factory"], False, ["unsupported"], []),
        (["v1"], True, ["follower"], [0xE0]),
        (["v1"], False, ["ambiguous"], []),
        (["no_reply"], True, ["ambiguous"], [0xE0]),
        (["v1", "silent"], True, ["ambiguous", "ambiguous"], []),
        (["v1", "factory"], True, ["ambiguous", "unsupported"], []),
        (["busy", "v1"], True, ["error", "ambiguous"], []),
        (["noise"], True, ["ambiguous"], []),
        (["late", "leader"], True, ["ambiguous", "leader"], []),
        (["spoof", "other"], True, ["ambiguous"], []),
    ],
)
def test_port_discovery_with_firmware(rig, monkeypatch, devices, query, roles, commands):
    """Simulate USB enumeration and run the real parser and follower firmware."""
    _, _, sim = rig
    ports = []
    closed = []
    for i, name in enumerate(devices):
        ch340 = name not in ("other", "spoof")
        ports.append(SimpleNamespace(device=f"COM{i + 44}", vid=0x1A86 if ch340 else 0, pid=0x7523,
                                     description="other" if name == "other" else "USB-SERIAL CH340", hwid=""))
    monkeypatch.setattr("serial.tools.list_ports.comports", lambda: ports)

    class FakeUSB(NexArmMotorsBus):
        def connect(self):
            self.name = devices[int(self.port[3:]) - 44]
            if self.name == "busy":
                raise PermissionError("in use")
            if self.name in ("v1", "no_reply"):
                self._serial = sim
                if self.name == "no_reply":
                    sim.drop = 0xE0
                return
            raw = bytearray({
                "leader": b"[POS] 978 952 1180 2013 2120 1989\r\n",
                "factory": FACTORY_TELEMETRY,
                "noise": b"\xff\xff\xff\x1a\x0b",
            }.get(self.name, b""))
            self._serial = SimpleNamespace(read=lambda n: bytes([raw.pop(0)]) if raw else b"",
                                           in_waiting=0, close=lambda: None)

        def listen_identity(self, **kwargs):
            identity = super().listen_identity(timeout=0.01, **kwargs)
            if self.name == "late":
                self._serial.in_waiting = 1
            return identity

        def disconnect(self):
            closed.append(self.name)
            super().disconnect()

    monkeypatch.setattr("lerobot.motors.nexarm.nexarm.NexArmMotorsBus", FakeUSB)
    rows = scan_ports(query_status=query)
    assert [row["role"] for row in rows] == roles
    assert sim.history == commands
    assert sorted(closed) == sorted(set(devices) - {"other"})
    assert "challenge" not in json.dumps(rows)
    for row, name in zip(rows, devices):
        assert all(word not in row["detail"].lower() for word in ("v1", "空闲", "监听"))
        if name == "busy":
            assert "串口被占用" in row["detail"]
        expected = {"follower": "v1", "unsupported": "factory"}.get(row["role"])
        assert row["firmware"] == expected
        if name == "v1":
            assert not sim.is_open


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


def begin_listening(rig, leader=LEADER):
    api, mgr, sim = rig
    connect(rig)
    assert control(api, mgr, "listen", mac=MAC).json()["firmware"]["mode"] == "listening"
    assert control(api, mgr, "follow").status_code == 409
    sim.step(leader)
    sim.step("STEP 20")
    service(mgr)
    assert mgr.get_snapshot()["firmware"]["fresh"]


def listen(rig, leader=LEADER):
    api, mgr, _ = rig
    begin_listening(rig, leader)
    assert power(api, mgr).json()["firmware"]["authorized"]


def follow(rig, leader=LEADER):
    api, mgr, sim = rig
    listen(rig, leader)
    out = control(api, mgr, "follow")
    assert out.status_code == 200, out.text
    assert out.json()["sync_mode"] == "espnow"
    assert sim.step("STEP 0")["moves"] == 0


def test_v1_wireless_following_cannot_be_blocked_by_external_jobs(rig, monkeypatch):
    api, _, sim = rig
    follow(rig)
    monkeypatch.setattr("backend.server.subprocess.Popen", lambda *a, **kw: pytest.fail("unexpected launch"))
    for kind in ("train", "jade_sorting"):
        assert api.post("/api/jobs/start", json={"kind": kind, "params": {"vision_only": True}}).status_code == 409
    assert api.post(STOP).json()["firmware"]["mode"] == "locked"
    assert sim.history[-1] == 0xE1


def test_v1_default_connection_is_read_only_and_locked(rig):
    api, _, sim = rig
    response = api.post("/api/connect", json={})
    assert response.status_code == 200, response.text
    snap = response.json()
    assert snap["firmware"]["version"] == 1 and snap["firmware"]["mode"] == "locked"
    assert snap["estop"] and snap["follower_connected"] and not snap["leader_connected"]
    assert sim.opened == ["SIM"] and sim.history == [0xE0, 96]


@pytest.mark.parametrize(
    "options",
    [
        {"firmware_v1": False},
        {"firmware_v1": False, "confirmed_pc": True},
        {"confirmed_pc": True},
        {"firmware_v1": True, "confirmed_pc": True},
        {"firmware_v1": 1},
        {"firmware_v1": "true"},
        {"firmware_v1": None},
    ],
)
def test_v1_rejects_legacy_or_non_boolean_selection_before_open(rig, options):
    api, mgr, sim = rig
    response = api.post("/api/connect", json={"follower_port": "SIM", **options})
    assert 400 <= response.status_code < 500, response.text
    assert not sim.opened and not sim.history
    assert not mgr.get_snapshot()["follower_connected"]


def test_v1_disabled_factory_routes_never_open_a_port(rig):
    api, _, sim = rig
    for path, body in (
        ("/api/sync-mode", {"mode": "off", "confirmed": True}),
        ("/api/sync-mode", {"mode": "espnow", "confirmed": True}),
        ("/api/calibration/midpoint", {"action": "begin"}),
    ):
        assert 400 <= api.post(path, json=body).status_code < 500
    assert not sim.opened and not sim.history


def test_v1_factory_telemetry_cannot_answer_status_handshake(rig, monkeypatch):
    api, mgr, sim = rig

    def factory_reply(data):
        sim.history.append(data[4])
        sim.rx.extend(FACTORY_TELEMETRY)
        return len(data)

    monkeypatch.setattr(sim, "write", factory_reply)
    result = api.post("/api/connect", json={"follower_port": "SIM"})
    assert result.status_code == 409, result.text
    assert sim.opened == ["SIM"] and sim.history == [0xE0]
    snap = mgr.get_snapshot()
    assert snap["firmware"] is None and not snap["follower_connected"]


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
    prior = sim.history.copy()
    assert 400 <= api.post("/api/sync-mode", json={"mode": "espnow", "confirmed": True}).status_code < 500
    assert 400 <= api.post("/api/calibration/midpoint", json={"action": "begin"}).status_code < 500
    assert sim.history == prior and sim.opened == ["SIM"]
    assert (
        api.post("/api/motion/test-arm", json={"target": "leader", "profile": "two-axis"}).status_code == 409
    )
    assert api.post("/api/motion/jog", json={"ticks": [978, 3144, 1165, 2013, 2120, 2597]}).status_code == 409
    assert power(api, mgr).status_code == 200
    service(mgr)
    assert sim.history[-1] == 0xE5
    assert mgr._safe_write_positions(
        mgr._follower_bus, [978, 3144, 1165, 2013, 2120, 2597], mgr._motion_gen, None
    )
    assert api.post("/api/motion/read-position").json()["follower_ticks"][2] == 1165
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
    assert s["moves"] > 0 and s["pos"] == [978, 3144, 1180, 2013, 2120, 2597]
    assert sim.history.count(0xE5) == 8 and s["on"] == 1
    assert 97 not in sim.history and not {33, 69, 128, 129}.intersection(sim.history)
    assert api.post("/api/motion/jog", json={"ticks": s["pos"]}).status_code == 409
    assert control(api, mgr, "pc").json()["firmware"]["authorized"] is False
    sim.step(LEADER.replace("1180", "1220"))
    assert sim.step("STEP 250")["moves"] == s["moves"]
    assert sim.history.count(98) == 1


@pytest.mark.parametrize("fault", ["radio", "board_heartbeat", "page", "missing_ack", "estop"])
def test_v1_lease_loss(rig, fault):
    api, mgr, sim = rig
    start, goal = _boundary(2, 1)
    sim.step("POSE " + " ".join(map(str, start)))
    follow(rig, _leader_for(goal))
    assert sim.step("STEP 160")["moves"] > 0 and mgr.get_snapshot()["firmware"]["aligning"]
    if fault == "estop":
        assert api.post(STOP).json()["estop"]
    elif fault == "radio":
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


@pytest.fixture
def legacy_board(rig, monkeypatch):
    """Exercise the original empty E4 path with genuine status frames minus the new capability."""
    _, _, sim = rig
    write = sim.write

    def old_status(frame):
        length = write(frame)
        offset = 0
        while offset < len(sim.rx):
            end = offset + 4 + sim.rx[offset + 3]
            cmd = sim.rx[offset + 4]
            if 0xE0 <= cmd <= 0xE5 and end - offset == 16:
                data = sim.rx[offset + 5 : end - 1]
                data[4] &= 0x07
                sim.rx[offset:end] = build_frame(SYSTEM_ID, cmd, bytes(data))
            offset = end
        return length

    monkeypatch.setattr(sim, "write", old_status)
    yield
    assert not {0xE6, 0xE7}.intersection(sim.history)
    assert [payload for cmd, payload in sim.payloads if cmd == 0xE4] == [b""]


@pytest.mark.parametrize("gap", [80, 81])
@pytest.mark.parametrize("second_check", [False, True])
def test_v1_handoff_alignment_boundary(rig, legacy_board, monkeypatch, gap, second_check):
    """Change only J3 before the first or the second alignment sample."""
    api, mgr, sim = rig
    shifted = LEADER.replace("1180", str(START[2] + gap))
    listen(rig, LEADER if second_check else shifted)
    if second_check:
        original = sim.write

        def change_after_first_sample(frame):
            length = original(frame)
            if frame[4] == 0xE4:
                assert sim.step(shifted)["mode"] == 4
            return length

        monkeypatch.setattr(sim, "write", change_after_first_sample)
    response = control(api, mgr, "follow")
    assert sim.history.count(0xE4) == 1 and 97 not in sim.history
    state = sim.step("STEP 60")
    assert state["on"] == 1 and not state["off"]
    if gap == 80:
        assert response.status_code == 200 and state["mode"] == 5 and state["moves"] > 0
    else:
        assert response.status_code == 409 and not state["moves"]
        assert state["mode"] == 0 and mgr.get_snapshot()["estop"]


@pytest.mark.parametrize(("samples", "age", "fresh"), [(2, 0, False), (3, 0, True), (3, 119, True), (3, 120, False)])
def test_v1_handoff_radio_boundary(rig, samples, age, fresh):
    api, mgr, sim = rig
    connect(rig)
    assert control(api, mgr, "listen", mac=MAC).status_code == 200
    sim.step(LEADER)
    sim.step(f"STEP {samples * 4}")
    sim.step("OFF")
    sim.step(f"STEP {age}")
    # The simulator takes a status snapshot before advancing the next 4 ms.
    assert BoardStatus.read(mgr._follower_bus).fresh is fresh
    assert not {0xE4, 98, 97}.intersection(sim.history)


@pytest.mark.parametrize("failure", ["busy", "timeout", "invalid"])
def test_v1_handoff_ignores_old_position_when_new_read_fails(rig, monkeypatch, failure):
    api, mgr, sim = rig
    follow(rig)
    assert control(api, mgr, "pc").status_code == 200
    last = mgr.get_snapshot()["follower_ticks"]
    # Stale but plausible buffer contents must not replace the previous good sample.
    sim.rx.extend(build_frame(SYSTEM_ID, 96, struct.pack("<6h", 978, 3144, 1500, 2013, 2120, 2597)))
    start = len(sim.history)
    original = sim.write

    def interrupt(frame):
        length = original(frame)
        assert frame[4] == 96
        sim.rx.clear()
        if failure == "busy":
            sim.rx.extend(build_frame(SYSTEM_ID, 0xE0, bytes([1, 2, 9, 0, 1, 2, 0, 0, 0, 0])))
        if failure == "invalid":
            sim.rx.extend(build_frame(SYSTEM_ID, 96, struct.pack("<6h", *([-1] * 6))))
        return length

    monkeypatch.setattr(sim, "write", interrupt)
    assert api.post("/api/motion/read-position").status_code == 409
    snap = mgr.get_snapshot()
    assert snap["follower_ticks"] == last and snap["telemetry_stale"]
    assert sim.history[start:] == [96] and not snap["firmware"]["authorized"]
    monkeypatch.setattr(sim, "write", original)
    sim.step("STEP 80")
    fresh = api.post("/api/motion/read-position").json()
    assert not fresh["telemetry_stale"] and fresh["follower_ticks"] == sim.step("STEP 0")["pos"]
    assert sim.history[start:] == [96, 96]


def test_v1_alignment_mismatch(rig, legacy_board):
    api, mgr, sim = rig
    listen(rig, LEADER.replace("1180", "1360"))
    assert control(api, mgr, "follow").status_code == 409
    assert mgr.get_snapshot()["estop"]
    assert sim.step("STEP 100")["moves"] == 0


def _leader_for(pose):
    """Invert the factory mapping. A fully open jaw uses the lower clamp."""
    raw = pose.copy()
    raw[1] = 4096 - pose[1]
    raw[5] = 2048 + (pose[5] - 2833) // 4
    return "LEADER 020304050607 " + " ".join(map(str, raw))


def _boundary(axis, sign):
    # Folded factory poses are not a safe origin for large motions.
    start = [978, 2300, 1800, 2013, 2120, 1195]
    if axis == 5 and sign < 0:
        start[5] = 2833
    goal = start.copy()
    goal[axis] += sign * (1638 if axis == 5 else 512)
    return start, goal


@pytest.mark.parametrize("axis", range(6), ids=[f"J{i}" for i in range(1, 7)])
@pytest.mark.parametrize("sign", [-1, 1])
def test_v1_gradual_handoff_at_limit(rig, axis, sign):
    api, mgr, sim = rig
    start, goal = _boundary(axis, sign)
    sim.step("POSE " + " ".join(map(str, start)))
    listen(rig, _leader_for(goal))
    assert sim.history.index(0xE6) < sim.history.index(98)
    reply = control(api, mgr, "follow")
    assert reply.status_code == 200, reply.text
    board = reply.json()["firmware"]
    assert board["mode"] == "following" and board["gradual_supported"] and board["aligning"]
    assert sim.history.index(98) < sim.history.index(0xE6, sim.history.index(98)) < sim.history.index(0xE4)
    assert all(not data for cmd, data in sim.payloads if cmd == 0xE6)
    assert [data for cmd, data in sim.payloads if cmd == 0xE4] == [struct.pack("<12h", *start, *goal)]

    # E5 also advances simulated time by 4 ms. A 104 ms window contains at most 11 steps.
    previous = start[axis]
    for _ in range(70):
        assert mgr.follower_pulse(session(mgr))
        state = sim.step("STEP 100")
        assert state["mode"] == 5 and state["on"] == 1 and not state["off"]
        pose = state["pos"]
        assert all(pose[i] == start[i] for i in range(6) if i != axis)
        assert 0 <= sign * (pose[axis] - previous) <= 11 * (4 if axis == 5 else 3)
        assert sign * (goal[axis] - pose[axis]) >= 0
        previous = pose[axis]
        service(mgr)
        if not mgr.get_snapshot()["firmware"]["aligning"]:
            break
    else:
        pytest.fail("Alignment did not complete after 7 simulated seconds")
    assert sim.step("STEP 0")["pos"] == goal and 97 not in sim.history
    assert mgr.get_snapshot()["firmware"]["mode"] == "following"


@pytest.mark.parametrize("axis", range(6), ids=[f"J{i}" for i in range(1, 7)])
@pytest.mark.parametrize("sign", [-1, 1])
def test_v1_gradual_preflight_denies_one_tick_over_limit(rig, axis, sign):
    api, mgr, sim = rig
    start, goal = _boundary(axis, sign)
    # J6 targets are clamped by the radio decoder. Move the measured origin instead.
    start[axis] -= sign
    sim.step("POSE " + " ".join(map(str, start)))
    begin_listening(rig, _leader_for(goal))
    response = power(api, mgr)
    assert response.status_code == 409
    limit = 1638 if axis == 5 else 512
    assert f"J{axis+1} 偏差 {sign*(limit+1):+d} ticks，允许 ±{limit} ticks" in response.json()["detail"]
    assert 0xE6 in sim.history and not {98, 97, 0xE4}.intersection(sim.history)
    assert not sim.step("STEP 200")["moves"]


@pytest.mark.parametrize("failure", ["collision", "no_target", "changed_target"])
def test_v1_gradual_refuses_unchecked_path(rig, failure):
    api, mgr, sim = rig
    begin_listening(rig)
    if failure == "collision":
        # The folded target has < 5 mm model clearance and is well inside the tick limit.
        sim.step(LEADER.replace("1180", "1060"))
        sim.step("STEP 16")
    elif failure == "no_target":
        sim.drop = 0xE6
    else:
        assert power(api, mgr).status_code == 200
        sim.step(LEADER.replace("1180", str(START[2] + 513)))
        sim.step("STEP 16")
    response = control(api, mgr, "follow") if failure == "changed_target" else power(api, mgr)
    assert response.status_code == 409
    if failure == "collision":
        assert "碰撞" in response.json()["detail"]
    if failure == "changed_target":
        assert "J3 偏差 +513 ticks" in response.json()["detail"]
    assert sim.history.count(98) == int(failure == "changed_target")
    assert 0xE6 in sim.history and not {0xE4, 97}.intersection(sim.history)
    assert sim.step("STEP 100")["moves"] == 0


@pytest.mark.parametrize("invalid", ["different_goal", "expired"])
def test_v1_gradual_e4_requires_live_single_use_e6(rig, invalid):
    _, mgr, sim = rig
    listen(rig)
    bus = mgr._follower_bus
    goal = bus.v1_command(0xE6)
    assert struct.unpack("<6h", goal) == (978, 3144, 1180, 2013, 2120, 2597)
    approved = struct.pack("<6h", *START) + goal
    if invalid == "expired":
        sim.step("STEP 500")
        request = approved
    else:
        request = approved[:-1] + bytes([approved[-1] ^ 1])
    for payload in (request, approved):
        response = bus.v1_command(0xE4, payload)
        assert response[1:3] == bytes([3, 3])  # listening, not ready
    assert sim.step("STEP 100")["moves"] == 0


@pytest.mark.parametrize("axis", [2, 5], ids=["arm", "claw"])
def test_v1_board_independently_rejects_an_over_limit_origin(rig, axis):
    _, mgr, sim = rig
    start, goal = _boundary(axis, 1)
    sim.step("POSE " + " ".join(map(str, start)))
    listen(rig, _leader_for(goal))
    bus = mgr._follower_bus
    snapshot = bus.v1_command(0xE6)
    start[axis] -= 1
    response = bus.v1_command(0xE4, struct.pack("<6h", *start) + snapshot)
    assert response[1:3] == bytes([0, 4])  # locked, mismatch
    limit = 1638 if axis == 5 else 512
    assert struct.unpack("<BBhh", bus.v1_command(0xE7)) == (1, axis + 1, limit + 1, limit)
    assert sim.step("STEP 100")["moves"] == 0


def test_v1_unstable_second_start_sample_reports_original_delta(rig, monkeypatch):
    api, mgr, sim = rig
    listen(rig)
    write = sim.write

    def drift_after_first_read(frame):
        size = write(frame)
        if frame[4] == 0xE4:
            assert sim.step("BIAS 0 0 -81 0 0 0")["mode"] == 4
        return size

    monkeypatch.setattr(sim, "write", drift_after_first_read)
    reply = control(api, mgr, "follow")
    assert reply.status_code == 409
    assert "从臂读数变化 · J3 偏差 -81 ticks，允许 ±80 ticks" in reply.json()["detail"]
    assert 0xE7 in sim.history and sim.step("STEP 200")["moves"] == 0


@pytest.mark.parametrize(
    ("kind", "delta", "limit"),
    [(3, 128, 128), (3, -129, 128), (4, -150, 150), (4, 151, 150), (5, -80, 80), (5, 81, 80)],
)
def test_v1_gradual_jump_tracking_and_drift(rig, kind, delta, limit):
    _, mgr, sim = rig
    follow(rig)
    # The alignment phase checks total drift, then normal following checks frame-to-frame jumps.
    if kind != 5:
        assert sim.step("STEP 400")["pos"][2] == 1180
        assert not BoardStatus.read(mgr._follower_bus).aligning
    if kind == 4:
        sim.step(f"BIAS 0 0 {delta} 0 0 0")
    else:
        sim.step(LEADER.replace("1180", str(1180 + delta)))
    result = sim.step("STEP 60")
    service(mgr)
    if abs(delta) <= limit:
        assert result["mode"] == 5 and not mgr.get_snapshot()["estop"]
        return
    assert result["mode"] == 0 and mgr.get_snapshot()["estop"]
    assert 0xE7 in sim.history
    assert struct.unpack("<BBhh", mgr._follower_bus.v1_command(0xE7)) == (kind, 3, delta, limit)
    assert f"J3 偏差 {delta:+d} ticks，允许 ±{limit} ticks" in mgr.get_snapshot()["error"]
    assert sim.step("STEP 600")["moves"] == result["moves"]


@pytest.mark.parametrize(("axis", "delta", "limit"), [(2, 5, 5), (2, 6, 5), (5, 12, 12), (5, -13, 12)])
def test_v1_gradual_actual_start_must_match_e4(rig, monkeypatch, axis, delta, limit):
    api, mgr, sim = rig
    listen(rig)
    write = sim.write

    def drift_at_confirm(frame):
        if frame[4] == 0xE4:
            bias = [0] * 6
            bias[axis] = delta
            sim.step("BIAS " + " ".join(map(str, bias)))
        return write(frame)

    monkeypatch.setattr(sim, "write", drift_at_confirm)
    response = control(api, mgr, "follow")
    if abs(delta) <= limit:
        assert response.status_code == 200, response.text
    else:
        assert response.status_code == 409 and mgr.get_snapshot()["estop"]
        assert f"J{axis+1} 偏差 {delta:+d} ticks，允许 ±{limit} ticks" in response.json()["detail"]
        assert sim.step("STEP 100")["moves"] == 0 and 0xE7 in sim.history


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
    request = {"ticks": [978, 3144, 1260, 2013, 2120, 2597], "duration_s": 2.0}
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
        mgr.jog_to([978, 3144, 1260, 2013, 2120, 2597], duration_s=1)
        assert sim.paused.wait(1)
        sim.drop = 96
    finally:
        sim.resume.set()
    mgr._motion_thread.join(timeout=2)
    assert mgr.get_snapshot()["estop"]
    assert sim.history[-1] == 0xE1
    assert sim.step("STEP 0")["mode"] == 0


PAGE = "a" * 32
OTHER_PAGE = "b" * 32
WS = "/ws/telemetry?page_id="
PULSE = "/api/follower/pulse"


def current_frame(ws, mgr):
    """Ignore queued telemetry from before an acknowledged session change."""
    current = session(mgr)
    for _ in range(40):
        snap = ws.receive_json()
        if (snap.get("firmware") or {}).get("session") == current:
            return snap
    pytest.fail("no telemetry for the current firmware session")


def pulse_body(ws, mgr):
    snap = current_frame(ws, mgr)
    token = snap.get("pulse_token")
    assert isinstance(token, str) and token
    return {"session": snap["firmware"]["session"], "page_id": PAGE, "pulse_token": token}


def page_power(api, identity):
    return api.post(TORQUE, json={"enable": True, **identity})


def prepare_page(rig, wireless=False):
    api, mgr, sim = rig
    connect(rig)
    if wireless:
        assert control(api, mgr, "listen", mac=MAC).status_code == 200
        sim.step(LEADER)
        sim.step("STEP 20")
        service(mgr)
    else:
        assert control(api, mgr, "pc").status_code == 200


@pytest.mark.parametrize("wireless", [False, True], ids=["pc", "following"])
def test_v1_page_heartbeat_and_owner_timeout(rig, wireless):
    api, mgr, sim = rig
    prepare_page(rig, wireless)
    with api.websocket_connect(WS + PAGE) as ws:
        assert page_power(api, pulse_body(ws, mgr)).status_code == 200
        if wireless:
            assert control(api, mgr, "follow", **pulse_body(ws, mgr)).status_code == 200
        with api.websocket_connect(WS + OTHER_PAGE) as other:
            spectator = current_frame(other, mgr)
            assert spectator["pulse_owner"] is False and not spectator.get("pulse_token")
            for _ in range(5):
                assert api.post(PULSE, json=pulse_body(ws, mgr)).json() == {"ok": True}
                assert sim.step("STEP 150" if wireless else "STEP 450")["mode"] == (5 if wireless else 2)
                service(mgr)
                assert sim.history[-1] == 0xE5
            assert sim.history.count(0xE5) == 5 and sim.history.count(98) == 1
            assert (0xE4 in sim.history) == wireless
            # Fresh telemetry and a late browser reply must not revive an expired lease.
            late = pulse_body(ws, mgr)
            with mgr._lock:
                mgr._v1.pulse_at -= UI_TIMEOUT + 1
            assert api.post(PULSE, json=late).json() == {"ok": False}
            service(mgr)
            assert mgr.get_snapshot()["estop"] and sim.history[-1] == 0xE1
            assert sim.step("STEP 700")["mode"] == 0
            assert not current_frame(ws, mgr).get("pulse_token")


def test_v1_page_binding_and_replay_protection(rig):
    api, mgr, sim = rig
    prepare_page(rig)
    assert page_power(api, {"session": session(mgr), "page_id": PAGE}).status_code == 409
    with api.websocket_connect(WS + PAGE) as ws:
        request = pulse_body(ws, mgr)
        old_session = request["session"]
        assert page_power(api, {**request, "page_id": OTHER_PAGE}).status_code == 409
        assert 98 not in sim.history
        assert page_power(api, pulse_body(ws, mgr)).status_code == 200
        older, newer = pulse_body(ws, mgr), pulse_body(ws, mgr)
        assert newer["session"] != old_session and older["pulse_token"] != newer["pulse_token"]
        assert api.post(PULSE, json=newer).json() == {"ok": True}
        timestamp = mgr._v1.pulse_at
        with api.websocket_connect("/ws/telemetry") as legacy:
            assert not current_frame(legacy, mgr).get("pulse_token")
            assert api.post(PULSE, json={"session": session(mgr)}).json() == {"ok": False}
            assert mgr._v1.pulse_at == timestamp
        with api.websocket_connect(WS + OTHER_PAGE) as other:
            current_frame(other, mgr)
            for rejected in (
                newer,  # duplicate
                older,  # out of order
                {**pulse_body(ws, mgr), "session": old_session},
                {**pulse_body(ws, mgr), "page_id": OTHER_PAGE},
            ):
                assert api.post(PULSE, json=rejected).json() == {"ok": False}
                assert mgr._v1.pulse_at == timestamp
        pending = pulse_body(ws, mgr)
    with api.websocket_connect(WS + PAGE) as reconnected:
        current = pulse_body(reconnected, mgr)
        assert current["session"] == pending["session"]
        assert api.post(PULSE, json=pending).json() == {"ok": False}
        assert api.post(PULSE, json=current).json() == {"ok": True}
        service(mgr)
        assert sim.history[-1] == 0xE5 and sim.history.count(98) == 1


def test_v1_expired_frame_cannot_refresh_an_active_page(rig):
    api, mgr, _ = rig
    prepare_page(rig)
    with api.websocket_connect(WS + PAGE) as ws:
        assert page_power(api, pulse_body(ws, mgr)).status_code == 200
        assert api.post(PULSE, json=pulse_body(ws, mgr)).json() == {"ok": True}
        with mgr._lock:
            # Newer than the previous ACK, yet stale by itself. The page is still well within its lease.
            link, page = mgr._v1, mgr._pages[PAGE]
            now = time.perf_counter()
            previous = now - (FRAME_MAX_AGE + UI_TIMEOUT) / 2
            link.last_page_ack = link.pulse_at = previous
            token = page.issue(link.session)
            page.frames[-1] = (token, now - FRAME_MAX_AGE - 0.1)
            assert not link.expired()
            assert not mgr.follower_pulse(link.session, PAGE, token)
            assert link.pulse_at == link.last_page_ack == previous
        assert api.post(PULSE, json=pulse_body(ws, mgr)).json() == {"ok": True}


@pytest.mark.parametrize("wireless", [False, True], ids=["power", "follow"])
@pytest.mark.parametrize("invalid", ["missing", "expired", "reconnected"])
def test_v1_page_action_requires_recent_frame_on_this_socket(rig, wireless, invalid):
    api, mgr, sim = rig
    prepare_page(rig, wireless)
    with api.websocket_connect(WS + PAGE) as ws:
        if wireless:
            assert page_power(api, pulse_body(ws, mgr)).status_code == 200
        previous = pulse_body(ws, mgr)
    with api.websocket_connect(WS + PAGE) as ws:
        request = pulse_body(ws, mgr)
        assert request["session"] == previous["session"]
        if invalid == "reconnected":
            request = previous
        elif invalid == "missing":
            del request["pulse_token"]
        else:
            with mgr._lock:
                frames = mgr._pages[PAGE].frames
                token = request["pulse_token"]
                index = next(i for i, (key, _) in enumerate(frames) if key == token)
                frames[index] = (token, time.perf_counter() - FRAME_MAX_AGE - 0.1)
            # A different fresh frame must not make the expired request acceptable.
            assert pulse_body(ws, mgr)["pulse_token"] != token
        result = control(api, mgr, "follow", **request) if wireless else page_power(api, request)
        assert result.status_code == 409
        assert sim.history.count(98) == int(wireless) and 0xE4 not in sim.history
        assert sim.step("STEP 0")["moves"] == 0


def test_v1_only_power_owner_can_confirm_follow(rig):
    api, mgr, sim = rig
    prepare_page(rig, wireless=True)
    with api.websocket_connect(WS + PAGE) as ws, api.websocket_connect(WS + OTHER_PAGE) as other:
        assert page_power(api, pulse_body(ws, mgr)).status_code == 200
        assert not current_frame(other, mgr).get("pulse_token")
        assert control(api, mgr, "follow").status_code == 409
        stolen = {**pulse_body(ws, mgr), "page_id": OTHER_PAGE}
        assert control(api, mgr, "follow", **stolen).status_code == 409
        assert 0xE4 not in sim.history
        assert control(api, mgr, "follow", **pulse_body(ws, mgr)).status_code == 200
        assert sim.history.count(0xE4) == 1 and sim.history.count(98) == 1


def test_v1_bound_pc_jog_requires_both_owner_headers(rig):
    api, mgr, sim = rig
    prepare_page(rig)
    with api.websocket_connect(WS + PAGE) as ws:
        assert page_power(api, pulse_body(ws, mgr)).status_code == 200
        for page in (None, OTHER_PAGE):
            req = {"enable": False, "session": session(mgr), "page_id": page}
            assert api.post(TORQUE, json=req).status_code == 409
        assert sim.history.count(98) == 1
        owner = {"X-NexArm-Session": str(session(mgr))}
        request = {"ticks": [978, 3144, 1260, 2013, 2120, 2597], "duration_s": 2.0}
        for headers in (owner, {**owner, "X-NexArm-Page": OTHER_PAGE}, {"X-NexArm-Page": PAGE}):
            assert api.post("/api/motion/jog", json=request, headers=headers).status_code == 409
        assert 97 not in sim.history
        headers = {**owner, "X-NexArm-Page": PAGE}
        assert api.post("/api/motion/jog", json=request, headers=headers).status_code == 200
        assert api.post(STOP).json()["firmware"]["mode"] == "locked"
        mgr._motion_thread.join(timeout=2)
        assert not mgr._motion_thread.is_alive()


@pytest.mark.parametrize("valid_token", [True, False])
def test_v1_expired_listening_page_cannot_start_following(rig, valid_token):
    api, mgr, sim = rig
    prepare_page(rig, wireless=True)
    with api.websocket_connect(WS + PAGE) as ws:
        assert page_power(api, pulse_body(ws, mgr)).status_code == 200
        request = pulse_body(ws, mgr)
        if not valid_token:
            request["pulse_token"] = "0" * 24
        with mgr._lock:
            mgr._v1.pulse_at -= UI_TIMEOUT + 1
        assert control(api, mgr, "follow", **request).status_code == 409
        assert 0xE4 not in sim.history and sim.history[-1] == 0xE1
        board = sim.step("STEP 0")
        assert board["mode"] == 0 and board["moves"] == 0 and mgr.get_snapshot()["estop"]
