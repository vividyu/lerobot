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
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "studio")]
from nexarm import resolve_probed_ports  # noqa: E402
from backend.bus_manager import NexArmBusManager  # noqa: E402
from backend.follower_v1 import FRAME_MAX_AGE, UI_TIMEOUT, BoardStatus, parse_mac  # noqa: E402
from backend.port_probe import scan_ports  # noqa: E402
from backend.server import create_app  # noqa: E402
from lerobot.motors.nexarm.nexarm import SYSTEM_ID, NexArmMotorsBus, build_frame  # noqa: E402

SIM = Path(os.getenv("NEXARM_SIMULATOR", ROOT.parents[1] / "firmware/nexarm-follower/.build/simulator.exe"))
OEM_SIM = Path(os.getenv("NEXARM_OEM_SIMULATOR", ROOT.parents[1] / "firmware/nexarm-follower-oem/.build/simulator.exe"))
MAC = "02:03:04:05:06:07"
START = [978, 3144, 1160, 2013, 2120, 2597]
LEADER = "LEADER 020304050607 978 952 1180 2013 2120 1989"
CONNECT = {"firmware_v1": True, "follower_port": "SIM", "leader_port": "LEADER"}
FACTORY_TELEMETRY = build_frame(
    SYSTEM_ID, 11, bytes(12) + struct.pack("<6h", *START)
)
CONTROL = "/api/follower/control"
PREFLIGHT = "/api/follower/preflight"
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
        bytes([1, 5, 0, 0, 0x37, 2, 0, 0, 0, 0]),  # immediate follow cannot align
        bytes([1, 5, 0, 0, 0x0F, 2, 0, 0, 0, 0]),  # autonomous requires direct
        bytes([1, 5, 0, 0, 0x5F, 2, 0, 0, 0, 0]),  # no autonomous ramp protocol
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
    def __init__(self, simulator=SIM):
        self.process = subprocess.Popen([str(simulator)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.lock = threading.RLock()
        self.rx = bytearray()
        self.opened = []
        self.history = []
        self.payloads = []
        self.confirmed = None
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
            received = self.step("USB " + data.hex())
            if cmd == 0xE4:
                self.confirmed = received  # After E4 processing, before the next radio packet.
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
def rig(tmp_path, monkeypatch, request):
    if not SIM.is_file():
        pytest.skip("Run firmware/nexarm-follower/build_sim.py or set NEXARM_SIMULATOR")
    # Optional older C++ simulator lets the compatibility cases exercise a real ramp.
    old_binary = os.environ.get("NEXARM_GUARDED_SIMULATOR") if "guarded_board" in request.fixturenames else None
    with controller(old_binary or SIM) as sim, gateway(tmp_path, monkeypatch, sim) as client:
        yield client


@pytest.fixture
def oem(tmp_path, monkeypatch):
    if not OEM_SIM.is_file():
        pytest.skip("Build the OEM-compatible simulator or set NEXARM_OEM_SIMULATOR")
    with controller(OEM_SIM) as sim:
        # Replacing Studio or its USB session must not restart the simulated controller.
        yield sim, lambda: gateway(tmp_path, monkeypatch, sim)


@contextmanager
def controller(simulator):
    sim = Simulator(simulator)
    try:
        yield sim
    finally:
        sim.resume.set()
        sim.process.stdin.close()
        sim.process.wait(timeout=3)
        sim.process.stdout.close()


@contextmanager
def gateway(tmp_path, monkeypatch, sim):
    monkeypatch.setattr(
        "backend.bus_manager.qt.resolve_ports_from_yaml",
        lambda: {"follower_port": "SIM", "leader_port": "LEADER", "baudrate": 1_000_000},
    )

    class MemoryBus(NexArmMotorsBus):
        def connect(self):
            sim.opened.append(self.port)
            assert self.port == "SIM"
            sim.is_open = True
            self._serial = sim

    mgr = NexArmBusManager(
        bus_factory=MemoryBus,
        config_path=tmp_path / "config.json",
        traj_dir=tmp_path / "traj",
        cal_path=tmp_path / "cal.json",
        lightbox_path=tmp_path / "box.json",
    )
    mgr.start_background_poll = lambda: None
    app = create_app(mgr, auto_connect_on_startup=False, audit_log_path=None, pairing_path=tmp_path / "pair.json")
    with TestClient(app) as api:
        yield api, mgr, sim


def session(mgr):
    return mgr.get_snapshot()["firmware"]["session"]


@pytest.mark.parametrize(
    "devices,query,roles,commands",
    [
        (["v1", "leader"], True, ["follower", "leader"], [0xE0]),
        (["leader", "factory"], True, ["leader", "unsupported"], [0xE0]),
        (["streaming"], True, ["unsupported"], [0xE0]),  # CMD11 plus a non-OEM E0 is inconsistent.
        (["factory"], True, ["unsupported"], [0xE0]),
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
    check_discovery(rig[2], monkeypatch, devices, query, roles, commands)


@pytest.mark.parametrize(
    "devices,query,roles,commands",
    [
        (["leader", "streaming"], True, ["leader", "follower"], [0xE0]),
        (["streaming"], True, ["follower"], [0xE0]),
        (["streaming"], False, ["unsupported"], []),
        (["streaming", "silent"], True, ["unsupported", "ambiguous"], []),
    ],
)
def test_oem_port_discovery(oem, monkeypatch, devices, query, roles, commands):
    check_discovery(oem[0], monkeypatch, devices, query, roles, commands)


@pytest.mark.parametrize(
    "follower,preferred,expected_order",
    [
        ("v1", "COM45", ["COM45", "COM44"]),
        ("v1", "COM44", ["COM44", "COM45"]),  # Saved port now belongs to the silent peer.
        ("v1", None, ["COM44", "COM45"]),
        ("v1", "COM99", ["COM44", "COM45"]),
        ("legacy_locked", "COM45", ["COM45", "COM44"]),  # Discovery must not request E7.
    ],
)
def test_confirmed_port_discovery_with_silent_peer(rig, monkeypatch, follower, preferred, expected_order):
    rows, order = check_discovery(
        rig[2], monkeypatch, ["silent", follower], True, ["ambiguous", "follower"], [0xE0, 0xE0],
        confirmed_nexarm_only=True, preferred_follower=preferred,
    )
    assert order == expected_order
    assert rows[0]["probe_state"] == "silent"
    assert resolve_probed_ports(rows) == dict(
        ambiguous=False, follower_port="COM45", leader_port=None, follower_firmware="v1",
    )


def test_confirmed_oem_port_discovery_with_silent_peer(oem, monkeypatch):
    rows, order = check_discovery(
        oem[0], monkeypatch, ["streaming", "silent"], True, ["follower", "ambiguous"], [0xE0, 0xE0],
        confirmed_nexarm_only=True,
    )
    assert order == ["COM44", "COM45"]
    assert rows[1]["probe_state"] == "silent"
    assert resolve_probed_ports(rows) == dict(
        ambiguous=False, follower_port="COM44", leader_port=None, follower_firmware="v1",
    )


@pytest.mark.parametrize(
    "devices,query,confirmed,expected_order",
    [
        (["v1", "silent"], False, True, []),
        (["v1", "silent"], True, False, []),
        (["v1", "silent", "leader"], True, True, []),
        (["v1", "busy"], True, True, []),
        (["v1", "noise"], True, True, []),
        (["v1", "spoof"], True, True, []),
        (["v1", "duplicate"], True, True, []),
        (["late", "v1"], True, True, ["COM45"]),
        (["delayed", "v1"], True, True, ["COM44", "COM45"]),
        (["v1", "bad_checksum"], True, True, ["COM44", "COM45"]),
        (["v1", "bad_status"], True, True, ["COM44", "COM45"]),
        (["v1", "write_error"], True, True, ["COM44", "COM45"]),
        (["v1", "factory"], True, True, ["COM44", "COM45"]),
        (["v1", "v1"], True, True, ["COM44", "COM45"]),
        (["silent", "silent"], True, True, ["COM44", "COM45"]),
    ],
)
def test_dual_port_discovery_refuses_conflicts(rig, monkeypatch, devices, query, confirmed, expected_order):
    rows, order = check_discovery(
        rig[2], monkeypatch, devices, query, None, [0xE0] * len(expected_order),
        confirmed_nexarm_only=confirmed, preferred_follower="COM44",
    )
    assert order == expected_order
    assert resolve_probed_ports(rows) == dict(
        ambiguous=True, follower_port=None, leader_port=None, follower_firmware=None,
    )
    for device, row in zip(devices, rows, strict=True):
        if device != "silent" or not order:
            assert row.get("probe_state") != "silent"


def check_discovery(sim, monkeypatch, devices, query, roles, commands, **options):
    ports = []
    closed = []
    requests = []
    delayed = []
    for i, name in enumerate(devices):
        ch340 = name not in ("other", "spoof")
        port = "com44" if name == "duplicate" else f"COM{i + 44}"
        ports.append(SimpleNamespace(device=port, vid=0x1A86 if ch340 else 0, pid=0x7523,
                                     description="other" if name == "other" else "USB-SERIAL CH340", hwid=""))
    names = {port.device: name for port, name in zip(ports, devices, strict=True)}
    monkeypatch.setattr("serial.tools.list_ports.comports", lambda: ports)

    class FakeUSB(NexArmMotorsBus):
        def connect(self):
            self.name = names[self.port]
            if self.name == "busy":
                raise PermissionError("in use")
            if self.name in ("v1", "no_reply", "streaming"):
                self._serial = sim
                if self.name == "streaming":
                    sim.rx.extend(FACTORY_TELEMETRY)
                if self.name == "no_reply":
                    sim.drop = 0xE0
                return
            raw = bytearray({
                "leader": b"[POS] 978 952 1180 2013 2120 1989\r\n",
                "factory": FACTORY_TELEMETRY,
                "noise": b"\xff\xff\xff\x1a\x0b",
            }.get(self.name, b""))

            def read(n):
                data = bytes(raw[:n])
                del raw[:n]
                if self._serial.in_waiting:
                    self._serial.in_waiting = len(raw)
                return data

            def receive(data):
                raw.extend(data)
                self._serial.in_waiting = len(raw)

            def write(data):
                sim.history.append(data[4])
                if self.name == "write_error":
                    raise OSError("USB disconnected")
                if self.name == "delayed":
                    delayed.append(receive)
                if self.name == "legacy_locked":
                    receive(build_frame(SYSTEM_ID, 0xE0, bytes([1, 0, 0, 4, 0x40, 2, 1, 2, 3, 4])))
                if self.name == "bad_status":
                    receive(build_frame(SYSTEM_ID, 0xE0, bytes([1]) + bytes(9)))  # Invalid channel.
                if self.name == "bad_checksum":
                    reply = build_frame(SYSTEM_ID, 0xE0, bytes([1, 1, 0, 0, 0x10, 2]) + bytes(4))
                    receive(reply[:-1] + bytes([reply[-1] ^ 1]))
                return len(data)

            self._serial = SimpleNamespace(
                read=read, write=write,
                in_waiting=0, close=lambda: None, reset_input_buffer=raw.clear,
            )

        def _send(self, frame, *args, **kwargs):
            requests.append((self.port, frame))
            if delayed:
                delayed.pop()(b"!")  # First port starts talking while the other port is queried.
            return super()._send(frame, *args, **kwargs)

        def listen_identity(self, **kwargs):
            identity = super().listen_identity(timeout=0.01, **kwargs)
            if self.name == "late":
                self._serial.in_waiting = 1
            return identity

        def disconnect(self):
            closed.append(self.name)
            super().disconnect()

    monkeypatch.setattr("lerobot.motors.nexarm.nexarm.NexArmMotorsBus", FakeUSB)
    rows = scan_ports(query_status=query, **options)
    if roles is not None:
        assert [row["role"] for row in rows] == roles
    assert [frame for _, frame in requests] == [build_frame(SYSTEM_ID, cmd) for cmd in commands]
    assert sim.history == commands
    assert sorted(closed) == sorted(name for name in devices if name != "other")
    assert "challenge" not in json.dumps(rows)
    for row, name in zip(rows, devices):
        assert all(word not in row["detail"].lower() for word in ("v1", "空闲", "监听"))
        if name == "busy":
            assert "串口被占用" in row["detail"]
        expected = {"follower": "v1", "unsupported": "factory"}.get(row["role"])
        assert row["firmware"] == expected
        if name in ("v1", "streaming"):
            assert not sim.is_open
    return rows, [port for port, _ in requests]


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
    assert sim.confirmed["mode"] == 5 and sim.confirmed["moves"] == 0
    assert sim.step("STEP 0")["moves"] == 1  # First new 4 ms sample can already move.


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
    stopped = sim.step("STEP 0")
    sim.step(LEADER.replace("1180", "1220"))
    assert sim.step("STEP 250")["moves"] == stopped["moves"]
    assert sim.history.count(98) == 1


@pytest.mark.parametrize("fault", ["board_heartbeat", "page", "missing_ack", "estop"])
def test_v1_lease_loss(rig, fault):
    api, mgr, sim = rig
    start, goal = _boundary(2, 1)
    sim.step("POSE " + " ".join(map(str, start)))
    follow(rig, _leader_for(goal))
    assert sim.step("STEP 160")["pos"] == goal and not mgr.get_snapshot()["firmware"]["aligning"]
    if fault == "estop":
        assert api.post(STOP).json()["estop"]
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
    before = sim.step("STEP 0")
    sim.drop = 0xE1
    out = api.post(STOP).json()
    assert out["estop"] and out["firmware"]["mode"] == "unknown"
    assert control(api, mgr, "unlock").status_code == 409
    sim.drop = None
    out = api.post(STOP).json()
    assert out["firmware"]["mode"] == "locked"
    assert control(api, mgr, "unlock").json()["firmware"]["mode"] == "idle"
    assert sim.step("STEP 1000")["moves"] == before["moves"]


@pytest.fixture
def guarded_board(rig, monkeypatch):
    """Use a guarded simulator when supplied, otherwise replay its capability and E4 acknowledgement."""
    if os.environ.get("NEXARM_GUARDED_SIMULATOR"):
        return True
    _, _, sim = rig
    write = sim.write

    def previous_status(frame):
        # The new simulator has no ramp. Stop its radio before the synthetic
        # acknowledgement so no instantaneous target passes as a gradual step.
        if frame[4] == 0xE4:
            sim.step("OFF")
        length = write(frame)
        offset = 0
        while offset < len(sim.rx):
            end = offset + 4 + sim.rx[offset + 3]
            cmd = sim.rx[offset + 4]
            if 0xE0 <= cmd <= 0xE5 and end - offset == 16:
                data = sim.rx[offset + 5 : end - 1]
                data[4] = (data[4] & 7) | 0x40
                if cmd == 0xE4 and data[1] == 5:
                    data[4] |= 0x20  # Old gradual controller is aligning.
                sim.rx[offset:end] = build_frame(SYSTEM_ID, cmd, bytes(data))
            offset = end
        return length

    monkeypatch.setattr(sim, "write", previous_status)
    return False


@pytest.mark.parametrize("accepted", [True, False])
@pytest.mark.parametrize("pending", [True, False])
def test_v1_legacy_handoff_status_replay(rig, guarded_board, monkeypatch, accepted, pending):
    """A pre-ramp board expects an empty E4. Replay its final or pending wire replies."""
    api, mgr, sim = rig
    write = sim.write
    queued = False

    def old_status(frame):
        nonlocal queued
        cmd = frame[4]
        if cmd == 0xE4 or (cmd == 0xE0 and queued):
            sim.history.append(cmd)
            sim.payloads.append((cmd, bytes(frame[5:-1])))
            queued = cmd == 0xE4 and pending
            if queued:
                fields = [1, 4, 10, 0, 7, 2]
            elif accepted:
                fields = [1, 5, 0, 0, 7, 2]
            else:
                fields = [1, 0, 4 if cmd == 0xE4 else 0, 4, 1, 2]
            sim.rx.extend(build_frame(SYSTEM_ID, cmd, bytes(fields) + bytes(4)))
            return len(frame)
        length = write(frame)
        if 0xE0 <= cmd <= 0xE5 and len(sim.rx) == 16:
            data = sim.rx[5:-1]
            data[4] &= 0x07
            sim.rx[:] = build_frame(SYSTEM_ID, cmd, bytes(data))
        return length

    monkeypatch.setattr(sim, "write", old_status)
    listen(rig)
    assert not mgr.get_snapshot()["firmware"]["gradual_supported"]
    response = control(api, mgr, "follow")
    assert response.status_code == (200 if accepted else 409)
    assert mgr.get_snapshot()["estop"] is not accepted
    assert not {0xE6, 0xE7, 97}.intersection(sim.history)
    assert [payload for cmd, payload in sim.payloads if cmd == 0xE4] == [b""]


@pytest.mark.parametrize(
    ("samples", "age", "fresh"),
    [(0, 0, False), (1, 0, True), (1, 120, True), (1, 499, True), (1, 500, False)],
)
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


def test_v1_direct_board_refuses_empty_e4(rig):
    api, mgr, sim = rig
    listen(rig)
    bus = mgr._follower_bus
    target = bus.v1_command(0xE6)
    for payload in (b"", struct.pack("<6h", *START) + target):
        reply = bus.v1_command(0xE4, payload)
        assert reply[1] == 3 and reply[2] != 0
    assert not sim.step("STEP 150")["moves"]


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
def test_v1_direct_first_sample_after_large_gap(rig, axis, sign):
    api, mgr, sim = rig
    start, goal = _boundary(axis, sign)
    if axis != 5:
        goal[axis] += sign * 401  # 913 ticks, beyond the old 512-tick cutoff.
    else:
        start[axis] -= sign * 101  # Measured start beyond the old 1638-tick travel test.
    sim.step("POSE " + " ".join(map(str, start)))
    listen(rig, _leader_for(goal))
    assert sim.history.index(0xE6) < sim.history.index(98)
    reply = control(api, mgr, "follow")
    assert reply.status_code == 200, reply.text
    board = reply.json()["firmware"]
    assert board["mode"] == "following" and board["direct_follow"]
    assert not board["gradual_supported"] and not board["aligning"]
    assert sim.history.index(98) < sim.history.index(0xE6, sim.history.index(98)) < sim.history.index(0xE4)
    assert all(not data for cmd, data in sim.payloads if cmd == 0xE6)
    assert [data for cmd, data in sim.payloads if cmd == 0xE4] == [struct.pack("<12h", *start, *goal)]

    assert sim.confirmed["mode"] == 5 and sim.confirmed["pos"] == start and sim.confirmed["moves"] == 0
    state = sim.step("STEP 0")
    assert state["now"] - sim.confirmed["now"] == 4
    assert state["pos"] == goal and state["moves"] == 1
    assert state["on"] == 1 and state["off"] == 0 and 97 not in sim.history
    # Three host reads: connection, power, E4 approval. No AT32 alignment queries.
    assert state["reads"] == sim.history.count(96) == 3


@pytest.mark.parametrize("axis", range(6), ids=[f"J{i}" for i in range(1, 7)])
@pytest.mark.parametrize("sign", [-1, 1])
def test_v1_gradual_preflight_denies_one_tick_over_limit(rig, guarded_board, axis, sign):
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
def test_v1_gradual_refuses_unchecked_path(rig, guarded_board, failure):
    api, mgr, sim = rig
    begin_listening(rig)
    if failure == "collision":
        # The folded target has < 5 mm model clearance and is well inside the tick limit.
        sim.step(_leader_for([978, 3144, 1004, 2048, 2120, 2597]))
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
def test_v1_direct_e4_requires_live_single_use_e6(rig, invalid):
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


@pytest.mark.parametrize("axis,bad", [(2, 0), (5, 4095)])
def test_v1_direct_invalid_e4_origin_consumes_snapshot(rig, axis, bad):
    _, mgr, sim = rig
    listen(rig)
    bus = mgr._follower_bus
    target = bus.v1_command(0xE6)
    origin = START.copy()
    origin[axis] = bad
    for preview_start in (origin, START):
        result = bus.v1_command(0xE4, struct.pack("<6h", *preview_start) + target)
        assert result[1:3] == bytes([3, 3])
    assert sim.step("STEP 100")["moves"] == 0


def test_v1_direct_waits_for_new_radio_instead_of_applying_e6_or_rechecking_at32(rig, monkeypatch):
    api, mgr, sim = rig
    listen(rig)
    write = sim.write

    def interrupt_radio(frame):
        if frame[4] == 0xE4:
            sim.step("OFF")
            sim.step("POSE 978 3144 1050 2013 2120 2597")
        return write(frame)

    monkeypatch.setattr(sim, "write", interrupt_radio)
    reply = control(api, mgr, "follow")
    assert reply.status_code == 200 and not reply.json()["firmware"]["aligning"]
    idle = sim.step("STEP 380")
    assert idle["mode"] == 5 and idle["pos"][2] == 1050 and idle["moves"] == 0
    assert idle["reads"] == sim.history.count(96) == 3
    sim.step(LEADER.replace("1180", "2010"))
    current = sim.step("STEP 4")
    assert current["moves"] == 1 and current["pos"][2] == 2010
    assert not {97, 0xE7}.intersection(sim.history)


@pytest.mark.parametrize("delta", [-800, -129, 128, 129, 1300])
def test_v1_direct_every_fresh_frame(rig, delta):
    _, mgr, sim = rig
    follow(rig)
    assert sim.step("STEP 400")["pos"][2] == 1180
    assert not BoardStatus.read(mgr._follower_bus).aligning
    # The direct path only consumes fresh radio packets, never tracking feedback.
    sim.step("BIAS 0 0 220 0 0 0")
    baseline = sim.step("STEP 60")
    assert baseline["mode"] == 5
    goals = [
        [978, 3144, 1180 + delta, 2013, 2120, 2597],
        [1789, 2100, 1070, 2500, 1100, 1195],
        [1055, 3351, 1840, 1430, 2570, 2833],
    ]
    for index, goal in enumerate(goals, 1):
        sim.step(_leader_for(goal))
        sample = sim.step("STEP 4")
        assert sample["mode"] == 5 and sample["pos"] == goal
        assert sample["moves"] == baseline["moves"] + index
    # Equal radio positions with new timestamps still produce a full command.
    assert sim.step("STEP 24")["moves"] == sample["moves"] + 6
    assert not {97, 0xE7}.intersection(sim.history)
    service(mgr)
    assert not mgr.get_snapshot()["estop"]


@pytest.mark.parametrize("gap", [119, 120, 121, 500, 1500, 3000])
def test_v1_direct_loss_only_pauses_forwarding(rig, gap):
    _, mgr, sim = rig
    follow(rig)
    baseline = sim.step("OFF")
    for offset in range(0, gap, 150):
        state = sim.step(f"STEP {min(150, gap - offset)}")
        assert state["mode"] == 5 and state["moves"] == baseline["moves"]
        assert mgr.follower_pulse(session(mgr))
        service(mgr)
        assert not mgr.get_snapshot()["estop"]
    if gap >= 500:
        assert not mgr.get_snapshot()["firmware"]["fresh"]
    # Neither another transmitter nor malformed coordinates can drive the arm.
    for packet in (LEADER.replace("020304050607", "020304050609"), LEADER.replace("1180", "4095")):
        sim.step(packet)
        assert sim.step("STEP 16")["moves"] == baseline["moves"]
    sim.step(LEADER.replace("1180", "2510"))
    resumed = sim.step("STEP 4")
    assert resumed["mode"] == 5 and resumed["pos"][2] == 2510 and resumed["moves"] == baseline["moves"] + 1
    assert resumed["on"] == sim.history.count(0xE4) == 1 and 97 not in sim.history


@pytest.mark.parametrize("fault", ["no_reply", "invalid_position"])
def test_v1_missing_optional_at32_telemetry_cannot_abort_direct_follow(rig, fault):
    api, mgr, sim = rig
    follow(rig)
    start = sim.step("STEP 150")
    assert start["reads"] == sim.history.count(96) == 3
    if fault == "no_reply":
        sim.step("DROP_READ 1")
    else:
        sim.step("BIAS 0 0 -1180 0 0 0")
    # Request the actual telemetry packet, not just a missing host-side acknowledgement.
    sim.step("USB " + build_frame(SYSTEM_ID, 96, b"").hex())
    sim.step(LEADER.replace("1180", "2010"))
    state = sim.step("STEP 180")
    assert state["mode"] == 5 and state["pos"][2] == 2010 and state["reads"] == start["reads"] + 1
    service(mgr)
    assert not mgr.get_snapshot()["estop"] and sim.history[-1] == 0xE5
    sim.step("DROP_READ 0")
    sim.step("BIAS 0 0 0 0 0 0")
    assert api.post("/api/motion/read-position").json()["follower_ticks"][2] == 2010


@pytest.mark.parametrize("failure", ["estop", "heartbeat", "pc"])
def test_v1_direct_no_radio_revival_after_control_lost(rig, failure):
    api, mgr, sim = rig
    follow(rig)
    baseline = sim.step("OFF")
    if failure == "estop":
        assert api.post(STOP).json()["estop"]
    elif failure == "pc":
        assert control(api, mgr, "pc").status_code == 200
    else:
        sim.step("STEP 601")
        service(mgr)
        assert mgr.get_snapshot()["estop"]
    sim.step(LEADER.replace("1180", "2320"))
    state = sim.step("STEP 1000")
    assert state["mode"] == (2 if failure == "pc" else 0) and state["moves"] == baseline["moves"]


def test_v1_interrupt_handoff(rig):
    api, mgr, sim = rig
    listen(rig)
    sim.pause = 0xE4
    with ThreadPoolExecutor(2) as pool:
        change = pool.submit(control, api, mgr, "follow")
        assert sim.paused.wait(2)
        accepted = sim.step("STEP 0")
        assert accepted["mode"] == 5 and accepted["moves"] == 1
        stop = pool.submit(api.post, STOP)
        try:
            assert mgr._estop_requested.wait(1)
        finally:
            sim.resume.set()
        assert change.result().status_code == 409
        assert stop.result().json()["firmware"]["mode"] == "locked"
    assert sim.history[-1] == 0xE1
    assert sim.step("STEP 800")["moves"] == accepted["moves"]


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


def preview(api: TestClient, identity: dict) -> dict:
    result = api.post(PREFLIGHT, json=identity)
    assert result.status_code == 200, result.text
    report = result.json()
    assert report["session"] == identity["session"]
    return report


def test_v1_direct_preview_never_claims_clearance_or_moves(rig, monkeypatch):
    """A direct follower can preview the mapped target without loading a physics model."""
    api, mgr, sim = rig

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected collision check for a direct follower")

    monkeypatch.setattr("backend.takeover.warmup_takeover", forbidden)
    monkeypatch.setattr("backend.takeover.inspect_takeover_path", forbidden)
    monkeypatch.setattr("backend.bus_manager.takeover_gap_error", forbidden)
    folded = [969, 3053, 1004, 2048, 2055, 1501]
    begin_listening(rig, _leader_for(folded))
    assert mgr.get_snapshot()["firmware"]["direct_follow"]
    with api.websocket_connect(WS + PAGE) as ws:
        report = preview(api, pulse_body(ws, mgr))
        assert report["ok"] and report["stage"] == "direct" and report["direct_follow"]
        assert report["start"] == START and report["target"] == folded
        assert not report["unfolding"] and report["start_mm"] is report["target_mm"] is None
        assert not {97, 98, 0xE4}.intersection(sim.history)
        assert page_power(api, pulse_body(ws, mgr)).status_code == 200
        live = [1401, 1711, 2098, 2030, 1970, 2833]
        sim.step(_leader_for(live))
        sim.step("STEP 20")
        response = control(api, mgr, "follow", **pulse_body(ws, mgr))
        assert response.status_code == 200, response.text
        assert not response.json()["firmware"]["aligning"]
        assert sim.step("STEP 0")["pos"] == live
        assert [data for cmd, data in sim.payloads if cmd == 0xE4] == [struct.pack("<12h", *START, *live)]
        assert sim.history.count(0xE6) == 3


def test_v1_live_preview_rechecks_both_arms_without_power(rig, guarded_board):
    """Feed 250 Hz leader data through the firmware decoder. Only issue E0, 96 and E6."""
    api, mgr, sim = rig
    origin = [969, 3053, 1096, 2073, 2055, 1500]
    # Synthetic folded target. The historical telemetry didn't record the actual E6 frame.
    folded = [969, 3053, 1004, 2048, 2055, 1501]
    clear = [969, 3053, 1200, 2073, 2055, 1501]
    sim.step("POSE " + " ".join(map(str, origin)))
    begin_listening(rig, _leader_for(folded))
    before = len(sim.history)
    with api.websocket_connect(WS + PAGE) as ws:
        blocked = preview(api, pulse_body(ws, mgr))
        assert blocked["start"] == origin and blocked["target"] == folded
        assert not blocked["ok"] and blocked["stage"] == "target"
        assert blocked["start_mm"] > 5 >= blocked["target_mm"]

        sim.step(_leader_for(clear))
        sim.step("STEP 24")
        ready = preview(api, pulse_body(ws, mgr))
        assert ready["ok"] and ready["stage"] == "ready"
        assert ready["target"] == clear and ready["target_mm"] > 5
        assert ready["sampled_at"] > blocked["sampled_at"]
        # Simulate manually changing the unpowered follower, retaining the same leader.
        sim.step("POSE " + " ".join(map(str, clear)))
        again = preview(api, pulse_body(ws, mgr))
        assert again["start"] == clear and again["target"] == clear and again["ok"]

        sim.step("OFF")
        sim.step("STEP 510")
        assert api.post(PREFLIGHT, json=pulse_body(ws, mgr)).status_code == 409
    frames = sim.history[before:]
    assert frames.count(0xE6) == 3 and frames.count(96) >= 3
    assert set(frames) <= {0xE0, 96, 0xE6}
    state = sim.step("STEP 500")
    assert state["mode"] == 3 and state["moves"] == state["on"] == state["off"] == 0


@pytest.mark.parametrize("change", ["before_power", "after_power", "estop"])
def test_v1_preview_never_grants_later_motion(rig, guarded_board, change):
    api, mgr, sim = rig
    begin_listening(rig)
    with api.websocket_connect(WS + PAGE) as ws:
        identity = pulse_body(ws, mgr)
        assert preview(api, identity)["ok"]
        if change == "estop":
            assert api.post(STOP).json()["estop"]
            assert api.post(PREFLIGHT, json=identity).status_code == 409
            assert page_power(api, identity).status_code == 409
        else:
            if change == "after_power":
                assert page_power(api, pulse_body(ws, mgr)).status_code == 200
            # Both the power check and E4 must query the current leader again.
            sim.step(_leader_for([978, 3144, 1004, 2048, 2120, 2597]))
            sim.step("STEP 24")
            if change == "before_power":
                rejected = page_power(api, pulse_body(ws, mgr))
            else:
                rejected = control(api, mgr, "follow", **pulse_body(ws, mgr))
            assert rejected.status_code == 409 and "目标" in rejected.json()["detail"]
            assert sim.history.count(0xE6) == (3 if change == "after_power" else 2)
    assert sim.history.count(98) == int(change == "after_power")
    assert 0xE4 not in sim.history and 97 not in sim.history
    state = sim.step("STEP 500")
    assert state["mode"] == 0 and state["moves"] == 0


@pytest.mark.parametrize("case", ["elbow", "wrist_and_claw", "estop", "radio_loss"])
def test_v1_preview_then_gradually_unfold(rig, guarded_board, case):
    """Use real E6 sampling, one-shot E4 and the firmware ramp, never a PC escape waypoint."""
    api, mgr, sim = rig
    start = [1030, 3222, 1044, 2061, 2049, 2549]
    target = [1030, 3222, 1120, 2061, 2049, 2549]
    if case == "wrist_and_claw":
        target[3], target[5] = 2062, 2445
    sim.step("POSE " + " ".join(map(str, start)))
    assert api.post("/api/follower/pairing", json={"mac": MAC, "confirmed": True}).status_code == 200
    connect(rig)
    with api.websocket_connect(WS + PAGE) as ws:
        def request() -> dict:
            return dict(pulse_body(ws, mgr), handover_id="c" * 32)

        assert control(api, mgr, "listen", **request()).status_code == 200
        sim.step(_leader_for(target))
        sim.step("STEP 20")
        service(mgr)
        report = preview(api, request())
        assert report["ok"] and report["unfolding"] and report["stage"] == "ready", report
        assert report["start"] == start and report["target"] == target
        assert 0 < report["start_mm"] <= 5 < report["target_mm"]
        assert not ({97, 98, 0xE4} & set(sim.history))
        assert page_power(api, request()).status_code == 200
        reply = control(api, mgr, "follow", **request())
        assert reply.status_code == 200, reply.text
        assert reply.json()["firmware"]["aligning"]
        assert [c for c in sim.history if c in (0xE6, 98, 0xE4)] == [0xE6, 0xE6, 98, 0xE6, 0xE4]
        assert [data for cmd, data in sim.payloads if cmd == 0xE4] == [struct.pack("<12h", *start, *target)]
        if not guarded_board:
            # Status replay covers Studio acknowledgement only. A real prior
            # binary is needed to observe the mechanics of the removed ramp.
            assert api.post(STOP).json()["estop"] and sim.step("STEP 500")["moves"] == 0
            return
        previous = start
        for step in range(160):
            # 5 ms + at most one 4 ms USB exchange per iteration is below the 10 ms step period.
            state = sim.step("STEP 5")
            pose = state["pos"]
            assert state["mode"] == 5 and pose[:2] == start[:2] and pose[4] == start[4]
            assert 0 <= pose[2] - previous[2] <= 3 and pose[2] <= target[2]
            assert previous[3] <= pose[3] <= target[3]
            assert 0 <= previous[5] - pose[5] <= 4 and target[5] <= pose[5]
            previous = pose
            if case in ("estop", "radio_loss") and step == 19:
                assert start[2] < pose[2] < target[2]
                if case == "estop":
                    assert api.post(STOP).json()["estop"]
                else:
                    sim.step("OFF")
                    assert sim.step("STEP 125")["mode"] == 0
                    service(mgr)
                    assert mgr.get_snapshot()["estop"]
                halted = sim.step("STEP 0")
                sim.step(_leader_for(target))
                assert halted["mode"] == 0 and sim.step("STEP 800")["moves"] == halted["moves"]
                break
            if step % 20 == 19:
                assert api.post(PULSE, json=pulse_body(ws, mgr)).json()["ok"]
                service(mgr)
                if not mgr.get_snapshot()["firmware"]["aligning"]:
                    assert pose == target
                    break
        else:
            pytest.fail("unfolding did not finish")
    assert sim.history.count(98) == 1 and 97 not in sim.history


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


# OEM-compatible controller. Its radio session outlives the Studio process.
def oem_connect(rig):
    api, mgr, sim = rig
    reply = api.post("/api/connect", json=CONNECT)
    assert reply.status_code == 200, reply.text
    snapshot = reply.json()
    board = snapshot["firmware"]
    assert board["autonomous_follow"] and board["direct_follow"] and not board["gradual_supported"]
    assert not snapshot["estop"] and not board["authorized"]
    assert sim.history == [0xE0]
    assert not sim.step("STEP 120")["moves"]


def oem_unlock(rig):
    api, mgr, _ = rig
    oem_connect(rig)
    reply = control(api, mgr, "unlock")
    assert reply.status_code == 200 and reply.json()["firmware"]["mode"] == "idle"
    assert api.post("/api/motion/read-position").json()["follower_ticks"] == START


def oem_listen(rig):
    api, mgr, sim = rig
    oem_unlock(rig)
    assert control(api, mgr, "listen", mac=MAC).json()["firmware"]["mode"] == "listening"
    sim.step(LEADER)
    assert sim.step("STEP 20")["moves"] == 0
    service(mgr)
    assert mgr.get_snapshot()["firmware"]["fresh"]


def oem_follow(rig):
    api, mgr, sim = rig
    oem_listen(rig)
    assert power(api, mgr).json()["firmware"]["authorized"]
    assert control(api, mgr, "follow").json()["firmware"]["mode"] == "following"
    assert sim.confirmed["moves"] == 0
    assert sim.history.count(98) == sim.history.count(0xE4) == 1
    assert sim.step("STEP 4")["pos"][2] == 1180


def test_oem_attach_and_close_leave_factory_control_untouched(oem):
    sim, studio = oem
    with studio() as rig:
        oem_connect(rig)
        api, mgr, _ = rig
        service(mgr)
        assert power(api, mgr).status_code == 409
        assert control(api, mgr, "pc").status_code == 409
        assert control(api, mgr, "listen", mac=MAC).status_code == 409
        assert api.post("/api/disconnect").status_code == 200
    assert set(sim.history) == {0xE0}
    state = sim.step("STEP 2000")
    assert state["moves"] == state["on"] == state["off"] == 0


def test_oem_explicit_estop_before_studio_control_is_distinct_from_factory_start(oem):
    sim, studio = oem
    with studio() as rig:
        oem_connect(rig)
        api, _, _ = rig
        assert api.post(STOP).json()["estop"] and sim.history[-1] == 0xE1
    with studio() as (api, mgr, _):
        result = api.post("/api/connect", json=CONNECT).json()
        assert result["estop"] and result["firmware"]["mode"] == "locked"
        assert control(api, mgr, "unlock").json()["firmware"]["mode"] == "idle"
    assert not {97, 98, 0xE4}.intersection(sim.history)


@pytest.mark.parametrize("missing_at_connect", [True, False])
def test_oem_locked_read_recovers_without_clearing_stop(oem, missing_at_connect):
    sim, studio = oem
    read = "/api/motion/read-position"
    with studio() as rig:
        oem_connect(rig)
        api, _, _ = rig
        assert api.post(STOP).json()["firmware"]["fault"] == 8

    # Reopen Studio with the ESP32 still locked, then restore AT32 feedback.
    with studio() as (api, mgr, _):
        if missing_at_connect:
            sim.step("DROP_READ 1")
        before = api.post("/api/connect", json=CONNECT).json()
        assert before["estop"] and before["telemetry_stale"] is missing_at_connect
        if missing_at_connect:
            assert "未收到从臂位置" in before["error"]
        else:
            sim.step("DROP_READ 1")
            assert api.post(read).status_code == 409
            failed = mgr.get_snapshot()
            assert failed["telemetry_stale"] and failed["follower_ticks"] == before["follower_ticks"]
            assert "读取位置失败" in failed["error"]

        sim.step("DROP_READ 0")
        sim.step("POSE 1017 3165 1046 2062 2024 1500")
        sim.step(LEADER)
        sim.step("STEP 100")
        fresh = api.post(read).json()
        assert fresh["follower_ticks"] == [1017, 3165, 1046, 2062, 2024, 1500]
        assert not fresh["telemetry_stale"] and not fresh["consecutive_errors"]
        assert fresh["error"] == api.get("/api/telemetry").json()["error"] == ""
        assert fresh["estop"] and fresh["state"] == "ESTOP"
        assert fresh["motion_label"] == before["motion_label"]
        assert fresh["firmware"]["session"] == before["firmware"]["session"]
        assert fresh["firmware"]["fault"] == 8 and not fresh["firmware"]["authorized"]
        assert sim.history == [0xE0, 0xE1, 0xE0] + [96] * (2 if missing_at_connect else 3)

        # A new stop must be acknowledged by the board, not served from the last snapshot.
        ack = api.post(STOP).json()
        assert ack["firmware"]["session"] != fresh["firmware"]["session"]
        assert ack["firmware"]["mode"] == "locked" and ack["firmware"]["fault"] == 8
        assert not ack["firmware"]["authorized"] and not ack["error"]
        assert api.post(read).json()["follower_ticks"] == fresh["follower_ticks"]

    assert sim.history[-2:] == [0xE1, 96]
    state = sim.step("STEP 100")
    assert state["moves"] == state["on"] == state["off"] == 0


@pytest.mark.parametrize("exit_path", ["disconnect", "shutdown", "lifespan", "last_window"])
def test_oem_follow_survives_gateway_exit_and_allows_read_only_reconnect(oem, exit_path):
    sim, studio = oem
    with studio() as rig:
        api, mgr, _ = rig
        oem_follow(rig)
        start = len(sim.history)
        if exit_path == "disconnect":
            out = api.post("/api/disconnect").json()
            assert not out["estop"] and out["state"] == "DISCONNECTED"
        elif exit_path == "shutdown":
            assert api.post("/api/shutdown").status_code == 200
        elif exit_path == "last_window":
            api.app.state.exit_on_window_close = True
            with api.websocket_connect(WS + PAGE) as ws:
                assert current_frame(ws, mgr)["firmware"]["mode"] == "following"
            assert api.app.state.shutdown_flag.wait(4)
    assert not sim.is_open
    sim.step(LEADER.replace("1180", "1880"))
    offline = sim.step("STEP 10000")
    assert offline["mode"] == 5 and offline["pos"][2] == 1880 and offline["on"] == 1
    with studio() as (api, mgr, _):
        result = api.post("/api/connect", json=CONNECT).json()
        assert result["firmware"]["mode"] == "following" and result["firmware"]["authorized"]
        assert result["sync_mode"] == "espnow" and not result["estop"]
        assert api.post("/api/motion/read-position").json()["follower_ticks"][2] == 1880
        assert not set(sim.history[start:]) - {0xE0, 96}
        assert sim.opened == ["SIM", "SIM"]
        assert api.post(STOP).json()["estop"]
        halted = sim.step("STEP 0")
        sim.step(LEADER)
        assert halted["mode"] == 0 and sim.step("STEP 1000")["moves"] == halted["moves"]


@pytest.mark.parametrize("unsupported", ["no_radio", "stale_page", "missed_status"])
def test_oem_new_page_can_exit_follow_without_reauthorizing(oem, unsupported):
    sim, studio = oem
    with studio() as rig:
        api, mgr, _ = rig
        oem_listen(rig)
        with api.websocket_connect(WS + PAGE) as ws:
            assert page_power(api, pulse_body(ws, mgr)).status_code == 200
            assert control(api, mgr, "follow", **pulse_body(ws, mgr)).status_code == 200
        start = len(sim.history)
        if unsupported == "no_radio":
            sim.step("OFF")
        if unsupported == "missed_status":
            sim.drop = 0xE0
        mgr._v1.pulse_at -= UI_TIMEOUT + 2
        baseline = sim.step("STEP 0")
        assert sim.step("STEP 3000")["mode"] == 5
        service(mgr)
        sim.drop = None
        if unsupported == "no_radio":
            assert sim.step("STEP 4")["moves"] == baseline["moves"]
        sim.step(LEADER.replace("1180", "1810"))
        assert sim.step("STEP 8")["pos"][2] == 1810
        service(mgr)
        assert not set(sim.history[start:]) - {0xE0, 96}
        assert not mgr.get_snapshot()["estop"]
        with api.websocket_connect(WS + OTHER_PAGE) as second:
            frame = current_frame(second, mgr)
            assert frame["firmware"]["mode"] == "following"
            result = control(api, mgr, "pc", page_id=OTHER_PAGE, pulse_token=frame["pulse_token"])
            assert result.status_code == 200, result.text
            assert not result.json()["firmware"]["authorized"]
        stopped = sim.step("STEP 0")
        assert stopped["mode"] == 2 and sim.step("STEP 1000")["moves"] == stopped["moves"]
        assert sim.history.count(0xE4) == sim.history.count(98) == 1 and 0xE1 not in sim.history


@pytest.mark.parametrize("fault", ["no_heartbeat", "lost_page", "gateway_shutdown"])
def test_oem_pc_still_has_leases_and_stop_on_exit(oem, fault):
    sim, studio = oem
    with studio() as rig:
        api, mgr, _ = rig
        oem_unlock(rig)
        assert control(api, mgr, "pc").status_code == 200
        assert power(api, mgr).json()["firmware"]["authorized"]
        service(mgr)
        assert sim.history[-1] == 0xE5
        if fault == "no_heartbeat":
            assert sim.step("STEP 2100")["mode"] == 0
        elif fault == "lost_page":
            mgr._v1.pulse_at -= UI_TIMEOUT + 1
            service(mgr)
            assert mgr.get_snapshot()["estop"] and sim.history[-1] == 0xE1
    assert sim.step("STEP 0")["mode"] == 0
    if fault == "gateway_shutdown":
        assert sim.history[-1] == 0xE1


def test_oem_no_unattended_handover_before_confirm(oem):
    sim, studio = oem
    with studio() as rig:
        api, mgr, _ = rig
        oem_listen(rig)
        assert power(api, mgr).json()["firmware"]["authorized"]
        mgr._v1.pulse_at -= UI_TIMEOUT + 1
        service(mgr)
        assert mgr.get_snapshot()["estop"] and sim.history[-1] == 0xE1
    assert 0xE4 not in sim.history and sim.step("STEP 3000")["moves"] == 0
