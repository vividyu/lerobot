#!/usr/bin/env python3
"""Offline unit & API tests for NexArm Industrial Studio backend."""

from __future__ import annotations

import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from typing import Any
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

FINSH_ROOT = Path(__file__).resolve().parents[2]
STUDIO_ROOT = FINSH_ROOT / "studio"
if str(FINSH_ROOT) not in sys.path:
    sys.path.insert(0, str(FINSH_ROOT))
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from backend.bus_manager import (  # noqa: E402
    NexArmBusManager,
    compute_limit_status,
    compute_tcp_pose,
    default_lightbox_config,
    default_urdf_calibration,
    load_urdf_calibration,
    save_urdf_calibration,
    ticks_to_urdf_joints,
)
from backend.follower_v1 import FollowerLink  # noqa: E402
from backend.vision import vision_router  # noqa: E402
from backend.server import create_app  # noqa: E402
import nexarm as launcher  # noqa: E402


@pytest.mark.parametrize("args", [
    ["teleop"], ["record"], ["rollout"], ["test", "test-follower"],
    ["sort", "run", "--dry-run"], ["sort", "test-bin"], ["sort", "teach-poses"],
    ["sort", "run", "--vision-only", "--policy-path", "model"],
])
def test_launcher_rejects_non_studio_hardware_commands_at_entry(monkeypatch, args):
    monkeypatch.setattr(launcher, "find_conda_exe", lambda: pytest.fail("unexpected environment lookup"))
    assert launcher.main(args) == 2
    assert launcher.dispatch_direct_command(None, args[0], args[1:]) == 2


def test_launcher_identifies_v1_without_legacy_fallback():
    assert launcher._allowed_command("sort", ["run", "--vision-only"])
    assert launcher._allowed_command("train", [])
    rows = [{"port": "SIM_L", "role": "leader"}, {"port": "SIM_F", "role": "follower", "firmware": "factory"}]
    assert launcher.resolve_probed_ports(rows)["ambiguous"]
    rows[1]["firmware"] = "v1"
    assert launcher.resolve_probed_ports(rows)["follower_port"] == "SIM_F"


@pytest.fixture
def live_page(monkeypatch):
    """Long motions run without a browser. Lease expiry is covered in test_nexarm_v1."""
    monkeypatch.setattr(FollowerLink, "expired", lambda self: False)


class _FakeBus:
    """In-memory v1 follower or factory leader. No serial I/O."""

    def __init__(self, port: str, is_leader: bool = False) -> None:
        self.port = port
        self.is_leader = is_leader
        self.connected = False
        self.torque = False
        self.authorized = False
        self.board_mode = 1  # idle
        self.stop_count = 0
        self.commands: list[int] = []
        self.positions = [1024, 2400, 1200, 2048, 2048, 2000]
        self.written_goals: list[list[float]] = []

    def connect(self) -> None:
        self.connected = True

    def listen_identity(self):
        assert self.is_leader
        return "leader", self.positions.copy()

    def v1_command(self, cmd: int, data: bytes = b"") -> bytes:
        assert self.connected
        self.commands.append(cmd)
        if self.is_leader:
            raise TimeoutError("leader has no v1 status")
        if cmd in (0xE1, 0xE2, 0xE3, 68):
            self.authorized = False
        if cmd == 0xE1:
            self.board_mode = 0
            self.stop_count += 1
        elif cmd == 0xE2:
            assert self.board_mode == 0 and data == self.stop_count.to_bytes(4, "little")
            self.board_mode = 1
        elif cmd == 68:
            assert self.board_mode != 0 and data in (b"\x00", b"\x01")
            self.board_mode = 1 + data[0]
            return data
        elif cmd == 0xE3:
            assert self.board_mode != 0 and len(data) == 6
            self.board_mode = 3
        elif cmd == 0xE4:
            assert self.board_mode == 3 and self.authorized
            self.board_mode = 5
        else:
            assert cmd in (0xE0, 0xE5) and not data
        locked = self.board_mode == 0
        flags = 1 | (2 if self.board_mode in (3, 5) else 0) | (4 if self.authorized else 0)
        challenge = self.stop_count if locked else 0
        return bytes([1, self.board_mode, 0, 8 if locked else 0, flags, 2]) + challenge.to_bytes(4, "little")

    def disconnect(self) -> None:
        self.connected = False

    def read_positions(self, retries: int = 3) -> list[float]:
        if not self.connected:
            raise RuntimeError("Bus not connected")
        return [float(v) for v in self.positions]

    def write_positions(self, positions: list[float]) -> None:
        assert self.connected and self.board_mode == 2 and self.authorized and self.torque
        self.written_goals.append([float(v) for v in positions])
        self.positions = [int(round(v)) for v in positions]

    def set_torque(self, enable: bool) -> None:
        assert self.connected
        if enable:
            assert not self.is_leader and self.board_mode in (2, 3)
        elif self.board_mode != 0:
            self.board_mode = 1
        self.torque = self.authorized = enable


def _session(mgr):
    return mgr.get_snapshot()["firmware"]["session"]


def _headers(mgr):
    return {"X-NexArm-Session": str(_session(mgr))}


def _authorize_pc(mgr):
    claim = mgr.follower_control("pc", _session(mgr), confirmed=True)
    assert claim["sync_mode"] == "pc" and not claim["firmware"]["authorized"]
    snap = mgr.set_torque(True, session=_session(mgr))
    assert snap["firmware"]["authorized"]
    return snap


def _connect_pc(mgr, follower="SIM_F", *, connect_leader=False):
    snap = mgr.connect(follower, "SIM_L", connect_leader=connect_leader)
    assert snap["follower_connected"] and snap["firmware"]["mode"] == "idle", snap["error"]
    return _authorize_pc(mgr)


def _make_manager(tmp_path: Path) -> tuple[NexArmBusManager, dict[str, _FakeBus]]:
    buses: dict[str, _FakeBus] = {}

    def _factory(port: str, **kwargs: Any) -> _FakeBus:
        bus = _FakeBus(port, is_leader=port == "SIM_L")
        buses[port] = bus
        return bus

    cfg_path = tmp_path / "sorting_bins.json"
    cfg_path.write_text(
        json.dumps(
            {
                "joint_limits": [
                    [0, 4095],
                    [0, 3120],
                    [0, 4095],
                    [0, 4095],
                    [0, 4095],
                    [1195, 2833],
                ],
                "open_gripper": 1550,
                "home_pose": [1024, 2900, 1024, 2048, 2048, 2600],
            }
        ),
        encoding="utf-8",
    )
    traj_dir = tmp_path / "trajectories"
    traj_dir.mkdir(parents=True, exist_ok=True)
    cal_path = tmp_path / "urdf_calibration.json"

    mgr = NexArmBusManager(
        config_path=cfg_path,
        traj_dir=traj_dir,
        cal_path=cal_path,
        bus_factory=_factory,
    )
    return mgr, buses


def test_servo_controls_single_request_and_read_only_feedback(tmp_path, monkeypatch):
    mgr, buses = _make_manager(tmp_path)
    monkeypatch.setattr(mgr, "start_background_poll", lambda: None)
    app = create_app(bus_manager=mgr, auto_connect_on_startup=False, audit_log_path=tmp_path / "audit.jsonl")
    with TestClient(app) as client:
        read = "/api/motion/read-position"
        torque = "/api/motion/torque"
        assert client.post(read).status_code == 409
        mgr.connect("COM4")
        mgr.follower_control("pc", _session(mgr), confirmed=True)
        bus = buses["COM4"]
        calls = []
        set_torque = bus.set_torque

        def torque_spy(enable):
            calls.append(("torque", enable))
            set_torque(enable)

        def power(enable):
            return client.post(torque, json={"enable": enable, "session": _session(mgr)})

        monkeypatch.setattr(bus, "set_torque", torque_spy)

        def sample(retries):
            calls.append(("read", retries))
            return bus.positions.copy()

        monkeypatch.setattr(bus, "read_positions", sample)
        for enable in (True, False):
            snap = power(enable).json()
            assert snap["torque_requested"] is enable and snap["torque_verified"] is False
        bus.positions[1] += 100
        snap = client.post(read).json()
        assert calls == [("read", 1), ("torque", True), ("torque", False), ("read", 1)]
        assert bus.commands.count(68) == 1
        assert snap["follower_ticks"] == bus.positions and snap["ts"] > 0
        assert len(snap["angles_deg"]) == 5 and snap["tcp"] and 0 <= snap["gripper_open_pct"] <= 100
        assert snap["torque_requested"] is False
        bus.positions[2] = 4095
        failed = client.post(read)
        assert failed.status_code == 409 and "读取位置失败" in failed.json()["detail"]
        assert "CMD 96" not in failed.json()["detail"]
        stale = client.get("/api/telemetry").json()
        assert stale["telemetry_stale"] and stale["follower_ticks"] == snap["follower_ticks"]
        client.post("/api/motion/estop")
        assert power(True).status_code == 409
        assert power(False).json()["estop"]
        assert mgr.get_snapshot()["estop"] and not bus.written_goals
        assert calls[4:] == [("read", 1), ("torque", False)]


def test_legacy_calibration_and_sync_routes_never_open_ports(tmp_path):
    mgr, buses = _make_manager(tmp_path)
    original = mgr.config_path.read_bytes()
    app = create_app(bus_manager=mgr, auto_connect_on_startup=True, audit_log_path=tmp_path / "audit.jsonl")
    with TestClient(app) as client:
        for action in ("begin", "release", "reconnect", "finish", "cancel"):
            response = client.post("/api/calibration/midpoint", json={"action": action, "confirmed": True})
            assert 400 <= response.status_code < 500
        for mode in ("espnow", "off"):
            response = client.post("/api/sync-mode", json={"mode": mode, "confirmed": True})
            assert 400 <= response.status_code < 500
        for options in ({"confirmed_pc": True}, {"firmware_v1": False}):
            response = client.post("/api/connect", json={"follower_port": "SIM_F", **options})
            assert 400 <= response.status_code < 500
            with pytest.raises(RuntimeError):
                mgr.connect("SIM_F", **options)
        assert not buses
        assert mgr.config_path.read_bytes() == original
        assert not (tmp_path / ".midpoint-session.json").exists()


def test_busy_port_retries_only_on_explicit_connect(tmp_path, monkeypatch):
    mgr, buses = _make_manager(tmp_path)
    monkeypatch.setattr(mgr, "start_background_poll", lambda: None)
    attempts = []

    def connect(device):
        attempts.append(device.port)
        if len(attempts) == 1:
            raise PermissionError("port busy")
        device.connected = True

    monkeypatch.setattr(_FakeBus, "connect", connect)
    app = create_app(bus_manager=mgr, auto_connect_on_startup=False, audit_log_path=None)
    with TestClient(app) as client:
        request = {"follower_port": "SIM_F"}
        failed = client.post("/api/connect", json=request)
        assert failed.status_code == 409 and "SIM_F" in failed.json()["detail"]
        assert "串口被占用" in failed.json()["detail"] and "port busy" not in failed.json()["detail"]
        assert attempts == ["SIM_F"] and not mgr.get_snapshot()["follower_connected"]
        assert client.post("/api/connect", json=request).json()["follower_connected"]
        assert attempts == ["SIM_F", "SIM_F"] and buses["SIM_F"].commands == [0xE0]


def test_read_position_rejects_overlapping_torque_request(tmp_path, monkeypatch):
    mgr, buses = _make_manager(tmp_path)
    monkeypatch.setattr(mgr, "start_background_poll", lambda: None)
    app = create_app(bus_manager=mgr, auto_connect_on_startup=False, audit_log_path=tmp_path / "audit.jsonl")
    with TestClient(app) as client, ThreadPoolExecutor(max_workers=1) as pool:
        _connect_pc(mgr)
        reading, resume = Event(), Event()

        def hold_read(retries):
            reading.set()
            assert resume.wait(3)
            return buses["SIM_F"].positions

        monkeypatch.setattr(buses["SIM_F"], "read_positions", hold_read)
        pending = pool.submit(client.post, "/api/motion/read-position")
        try:
            assert reading.wait(3)
            payload = {"enable": False, "session": _session(mgr)}
            assert client.post("/api/motion/torque", json=payload).status_code == 409
            assert buses["SIM_F"].torque
        finally:
            resume.set()
        assert pending.result().status_code == 200


# ============================================================================
# 1. Kinematics, Calibration & Limit Helpers
# ============================================================================


def test_ticks_to_urdf_joints_zero_and_gripper_symmetry():
    cal = default_urdf_calibration()
    # At exact zero_ticks + fully open gripper, each joint equals its calibrated offset_deg
    ticks = [*cal["zero_ticks"][:5], cal["gripper_open_ticks"]]
    joints = ticks_to_urdf_joints(ticks, cal)
    for i in range(1, 6):
        assert joints[f"joint{i}"] == pytest.approx(math.radians(cal["offset_deg"][i - 1]), abs=1e-4)
    assert joints["left_jaw_joint"] == pytest.approx(0.0, abs=1e-5)
    assert joints["right_jaw_joint"] == pytest.approx(0.0, abs=1e-5)
    assert joints["gripper_open_pct"] == pytest.approx(100.0, abs=0.1)

    # At fully closed gripper, jaws move symmetrically inward
    ticks_closed = [*cal["zero_ticks"][:5], cal["gripper_closed_ticks"]]
    joints_closed = ticks_to_urdf_joints(ticks_closed, cal)
    assert joints_closed["left_jaw_joint"] == pytest.approx(-cal["jaw_max_travel_m"], abs=1e-5)
    assert joints_closed["right_jaw_joint"] == pytest.approx(cal["jaw_max_travel_m"], abs=1e-5)
    assert joints_closed["gripper_open_pct"] == pytest.approx(0.0, abs=0.1)


def test_compute_tcp_pose_finite_and_changes_with_joint1():
    zero_joints = {"joint1": 0.0, "joint2": 0.0, "joint3": 0.0, "joint4": 0.0, "joint5": 0.0}
    tcp0 = compute_tcp_pose(zero_joints)
    assert tcp0["x_mm"] > 100.0
    assert tcp0["z_mm"] > 100.0
    assert abs(tcp0["y_mm"]) < 5.0

    # Rotating joint1 by +90 deg (around -Z in URDF) swings TCP from +X toward -Y
    rot_joints = {**zero_joints, "joint1": math.pi / 2.0}
    tcp_rot = compute_tcp_pose(rot_joints)
    assert tcp_rot["y_mm"] < -100.0
    assert tcp_rot["z_mm"] == pytest.approx(tcp0["z_mm"], abs=1.0)


def test_compute_limit_status_boundaries():
    limits = [(0, 4095), (0, 3120), (0, 3500), (0, 4095), (0, 4095), (1195, 2833)]
    statuses = compute_limit_status([2000, 3120, 3470, 2048, 2048, 2000], limits)
    assert statuses[0] == "ok"
    assert statuses[1] == "limit"
    assert statuses[2] == "warn"
    assert statuses[5] == "ok"
    # Full range [0, 4095] never triggers false soft-limit warnings
    full = [(0, 4095)] * 5 + [(1195, 2833)]
    assert compute_limit_status([0, 3300, 4095, 2048, 2048, 2833], full) == ["ok"] * 6


def test_urdf_calibration_persistence_and_clamping(tmp_path: Path):
    cal_file = tmp_path / "cal.json"
    saved = save_urdf_calibration(
        {
            "zero_ticks": [1000, 2000, 1000, 2000, 2000, 2800],
            "sign": [2, -5, -1, 1, 1, 1],
            "offset_deg": [1.5, -2.25, 0, 0, 0, 0],
            "gripper_open_ticks": 1200,
            "gripper_closed_ticks": 2800,
            "jaw_max_travel_m": 0.03,
        },
        cal_file,
    )
    assert saved["sign"] == [1, -1, -1, 1, 1, 1]
    reloaded = load_urdf_calibration(cal_file)
    assert reloaded == saved


# ============================================================================
# 2. NexArmBusManager State Machine, Soft Limits & E-Stop
# ============================================================================


@pytest.mark.usefixtures("live_page")
def test_bus_manager_connect_jog_soft_limit_and_estop(tmp_path: Path):
    mgr, buses = _make_manager(tmp_path)
    try:
        snap = _connect_pc(mgr, "COM4")
        assert snap["follower_connected"] is True
        assert snap["state"] == "IDLE_MONITOR"
        assert "joint1" in snap["urdf_joints"]

        # Jog exceeding ID2 soft limit (3120) must be clamped automatically
        mgr.jog_to([1100, 3500, 1250, 2048, 2048, 1800], duration_s=0.05)
        if mgr._motion_thread is not None:
            mgr._motion_thread.join(timeout=3.0)
        assert buses["COM4"].positions[1] == 3120
        assert buses["COM4"].positions[0] == 1100

        # E1 revokes authorization without an implicit CMD 98 release.
        estop_snap = mgr.estop()
        assert estop_snap["estop"] is True
        assert estop_snap["state"] == "ESTOP"
        assert buses["COM4"].torque and not estop_snap["firmware"]["authorized"]
        assert estop_snap["firmware"]["mode"] == "locked"

        with pytest.raises(RuntimeError):
            mgr.jog_to([1200, 2500, 1200, 2048, 2048, 1800], duration_s=0.05)

        with pytest.raises(RuntimeError):
            mgr.reset_estop()
        reset_snap = mgr.follower_control("unlock", _session(mgr), confirmed=True)
        assert reset_snap["estop"] is False
        assert reset_snap["state"] == "IDLE_MONITOR"
        assert not reset_snap["firmware"]["authorized"]
        _authorize_pc(mgr)
        mgr.jog_to([1200, 2500, 1200, 2048, 2048, 1800], duration_s=0.05)
        if mgr._motion_thread is not None:
            mgr._motion_thread.join(timeout=3.0)
        assert buses["COM4"].positions[0] == 1200
    finally:
        mgr.shutdown()


def test_bus_manager_leader_recording_and_disconnected_pose(tmp_path: Path, monkeypatch):
    mgr, buses = _make_manager(tmp_path)
    monkeypatch.setattr(mgr, "start_background_poll", lambda: None)
    try:
        _connect_pc(mgr, connect_leader=True)
        with pytest.raises(RuntimeError):
            mgr.start_record_trajectory("unsupported", mode="follower")
        mgr.start_record_trajectory("demo_box", mode="leader", fps=50)
        time.sleep(0.18)
        res = mgr.stop_record_trajectory()
        assert res["saved"] is True
        assert res["frames"] >= 2
        assert (tmp_path / "trajectories" / "demo_box.json").is_file()
        assert not buses["SIM_F"].written_goals
        assert mgr.get_snapshot()["follower_ticks"] == buses["SIM_F"].positions
        assert mgr.get_snapshot()["leader_mapped"] != mgr.get_snapshot()["follower_ticks"]
        assert mgr.get_snapshot()["telemetry_stale"]

        before = mgr.read_position()
        after = mgr.disconnect()
        assert not buses["SIM_F"].connected and not buses["SIM_L"].connected
        assert not after["follower_connected"] and after["firmware"] is None
        for key in ("follower_ticks", "urdf_joints", "tcp"):
            assert after[key] == before[key]
        assert after["commanded_urdf_joints"] is None
    finally:
        mgr.shutdown()


# ============================================================================
# 3. FastAPI REST + URDF Assets + WebSocket Telemetry
# ============================================================================


@pytest.mark.usefixtures("live_page")
def test_fastapi_endpoints_urdf_assets_and_ws_telemetry(tmp_path: Path):
    mgr, _buses = _make_manager(tmp_path)
    # Seed a sample trajectory for 3D preview endpoint test
    (tmp_path / "trajectories" / "lightbox.json").write_text(
        json.dumps(
            {
                "name": "lightbox",
                "mode": "teleop",
                "fps": 60,
                "frame_count": 3,
                "duration_s": 1.0,
                "created_at": "2026-12-09 15:00:00",
                "frames": [
                    [1024, 2900, 1024, 2048, 2048, 1550],
                    [1100, 2600, 1150, 2000, 2048, 1550],
                    [1200, 2400, 1250, 1950, 2048, 2500],
                ],
            }
        ),
        encoding="utf-8",
    )
    _connect_pc(mgr, "COM4")
    app = create_app(bus_manager=mgr, auto_connect_on_startup=False, audit_log_path=tmp_path / "audit.jsonl")

    with TestClient(app) as client:
        # 1. Health check
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        body = r_health.json()
        assert body["status"] == "ok"
        assert body["telemetry"]["follower_connected"] is True

        # 2. Official URDF file served statically under /urdf without package:// paths
        r_urdf = client.get("/urdf/nexarm.urdf")
        assert r_urdf.status_code == 200
        assert "<robot" in r_urdf.text
        assert "meshes/base_link.STL" in r_urdf.text
        assert "package://" not in r_urdf.text

        # 3. Trajectory list & 3D preview sampled_urdf
        r_list = client.get("/api/trajectories")
        assert r_list.status_code == 200
        assert r_list.json()["trajectories"][0]["name"] == "lightbox"

        r_detail = client.get("/api/trajectories/lightbox")
        assert r_detail.status_code == 200
        detail = r_detail.json()
        assert len(detail["sampled_urdf"]) == 3
        assert "joint1" in detail["sampled_urdf"][0]
        assert "left_jaw_joint" in detail["sampled_urdf"][0]

        # 4. Jog + Gripper + E-Stop + Reset via REST
        r_jog = client.post(
            "/api/motion/jog", headers=_headers(mgr),
            json={"ticks": [1050, 3300, 1100, 2048, 2048, 1600], "duration_s": 0.05},
        )
        assert r_jog.status_code == 200
        if mgr._motion_thread is not None:
            mgr._motion_thread.join(timeout=3.0)
        assert client.get("/api/telemetry").json()["follower_ticks"][1] == 3120

        r_estop = client.post("/api/motion/estop")
        assert r_estop.status_code == 200
        assert r_estop.json()["estop"] is True

        r_blocked = client.post("/api/motion/gripper", headers=_headers(mgr), json={"action": "open"})
        assert r_blocked.status_code == 409

        assert client.post("/api/motion/reset-estop").status_code == 409
        r_reset = client.post(
            "/api/follower/control", json={"action": "unlock", "confirmed": True, "session": _session(mgr)}
        )
        assert r_reset.status_code == 200
        assert not r_reset.json()["estop"] and r_reset.json()["firmware"]["mode"] == "idle"

        # 5. Calibration update
        cal = default_urdf_calibration()
        cal["offset_deg"][0] = 5.0
        r_cal = client.post("/api/urdf/calibration", json=cal)
        assert r_cal.status_code == 200
        assert r_cal.json()["offset_deg"][0] == 5.0

        # 6. WebSocket 40Hz telemetry stream
        with client.websocket_connect("/ws/telemetry") as ws:
            msg: dict[str, Any] = ws.receive_json()
            assert msg["state"] == "IDLE_MONITOR"
            assert len(msg["follower_ticks"]) == 6
            assert "x_mm" in msg["tcp"]
            assert "joint1" in msg["urdf_joints"]


def test_bus_manager_rejects_leader_port_as_follower_and_switches_ports(tmp_path: Path):
    """Only the V1 follower acknowledges E0. Factory leaders retain their passive identity path."""
    buses: dict[str, _FakeBus] = {}

    def _factory(port: str, **kwargs: Any) -> _FakeBus:
        bus = _FakeBus(port, is_leader=port == "COM4")
        buses[port] = bus
        return bus

    cfg_path = tmp_path / "sorting_bins.json"
    cfg_path.write_text(json.dumps({"open_gripper": 1550}), encoding="utf-8")
    mgr = NexArmBusManager(
        config_path=cfg_path,
        traj_dir=tmp_path / "trajectories",
        cal_path=tmp_path / "cal.json",
        bus_factory=_factory,
    )
    try:
        # Attempting to connect COM4 (Leader) as Follower must be rejected
        bad = mgr.connect("COM4", "COM3")
        assert bad["follower_connected"] is False and bad["error"]
        assert buses["COM4"].commands == [0xE0] and not buses["COM4"].connected

        # Switching to COM3 (real Follower) succeeds cleanly
        good = mgr.connect("COM3", "COM4", connect_leader=True)
        assert good["leader_connected"] and not buses["COM4"].commands
        assert good["follower_connected"] is True
        assert good["follower_port"] == "COM3"
        assert good["leader_port"] == "COM4"
    finally:
        mgr.shutdown()


PROBE = "/api/ports/probe"
QUERY_STATUS = {"query_status": True}
CONFIRMED_PROBE = {**QUERY_STATUS, "confirmed_nexarm_only": True}
OLD_PORTS = {"follower_port": "COM70", "leader_port": "COM71"}


@pytest.fixture
def camera_settings(tmp_path, monkeypatch):
    """Exercise the actual YAML reader and writer against isolated configuration files."""
    paths = []
    for key in ("TELEOP_YAML", "RECORD_YAML", "INFERENCE_YAML"):
        path = tmp_path / getattr(launcher, key).name
        path.write_text(
            "robot:\n  port: COM70\n  cameras:\n"
            "    front:\n      index_or_path: 1\n"
            "    wrist:\n      index_or_path: 2\n"
            "teleop:\n  port: COM71\nfps: 30\n",
            encoding="utf-8",
        )
        monkeypatch.setattr(launcher, key, path)
        paths.append(path)
    monkeypatch.setattr(launcher, "discover_local_datasets", lambda: [])
    monkeypatch.setattr(launcher, "discover_trained_policies", lambda: [])
    monkeypatch.setattr(
        "backend.bus_manager.qt.resolve_ports_from_yaml", lambda: {**OLD_PORTS, "baudrate": 1_000_000}
    )
    monkeypatch.setattr("backend.bus_manager.load_lightbox_config", lambda _: default_lightbox_config())
    monkeypatch.setattr("backend.vision.cv2.VideoCapture", lambda *args: pytest.fail("unexpected camera open"))
    mgr, buses = _make_manager(tmp_path)
    monkeypatch.setattr(mgr, "start_background_poll", lambda: None)
    with TestClient(create_app(mgr, auto_connect_on_startup=False, audit_log_path=None)) as api:
        yield api, paths, mgr.config_path
    assert not buses


@pytest.mark.parametrize("front,wrist", [("2", "1"), (" 0 ", " 3 "), (" 3 ", " 0 ")])
def test_camera_settings_reload_and_invalidate_old_observations(camera_settings, front, wrist):
    api, paths, _ = camera_settings
    sorting = api.app.state.color_sort
    sorting.expires = time.monotonic() + 60
    sorting.publish(
        phase="ready",
        config={"pick_z": 21},
        scene={"stone": {}},
        scan_id="old-scan",
        plan_id="old-plan",
        image="old-front",
        raw_image="old-raw",
        wrist_image="old-wrist",
        mask_image="old-mask",
    )
    result = api.post("/api/config/hardware", json={**OLD_PORTS, "front_cam": front, "wrist_cam": wrist})
    assert result.status_code == 200, result.text
    expected = {**OLD_PORTS, "front_cam": front.strip(), "wrist_cam": wrist.strip(), "fps": 30}
    assert result.json()["yaml"] == api.get("/api/health").json()["yaml"] == expected
    for path in paths:
        saved = launcher.read_nexarm_yaml(path)
        assert (saved.front_cam, saved.wrist_cam) == (front.strip(), wrist.strip())
    status = api.get("/api/color-sort/status").json()
    assert status["config"] == {"pick_z": 21}
    assert status["phase"] != "ready" and status["scene"] is None
    for key in ("scan_id", "plan_id", "image", "raw_image", "wrist_image", "mask_image"):
        assert not status.get(key), key


@pytest.mark.parametrize("front,wrist", [("-1", "3"), ("0", "abc"), (" ", "2"), ("4", "1\nfps: 5")])
def test_camera_settings_invalid_id_leaves_all_files_unchanged(camera_settings, front, wrist):
    api, paths, config = camera_settings
    original = {path: path.read_bytes() for path in [*paths, config]}
    result = api.post("/api/config/hardware", json={**OLD_PORTS, "front_cam": front, "wrist_cam": wrist})
    assert result.status_code in (400, 422), result.text
    for path, content in original.items():
        assert path.read_bytes() == content, path


def test_camera_settings_switch_live_mjpeg_after_save(camera_settings, monkeypatch):
    """Keep a subscription alive across the same save that the settings panel performs."""
    api, paths, _ = camera_settings
    sort = api.app.state.color_sort
    pool = sort.cameras
    opened, released = [], []

    class Device:
        def __init__(self, index, backend):
            self.index = index
            opened.append(index)

        def isOpened(self):
            return True

        def set(self, *args):
            pass

        def get(self, *_):
            return 0.0

        def grab(self):
            return True

        def retrieve(self):
            import numpy as np

            pixels = np.full((480, 640, 3), 112, dtype=np.uint8)
            pixels[0, 0] = self.index
            return True, pixels

        def release(self):
            released.append(self.index)

    monkeypatch.setattr("backend.vision.cv2.VideoCapture", Device)
    monkeypatch.setattr("backend.vision.jade.encode_jpeg_bgr", lambda frame, quality: str(frame[0, 0, 0]).encode())
    router = vision_router(pool, lambda: launcher.read_nexarm_yaml(paths[0]), sort.bus, sort.logs)
    stream = next(route.endpoint for route in router.routes if route.name == "stream")
    response = stream("front")
    assert "no-store" in response.headers["cache-control"]
    frames = response.body_iterator

    def frame():
        return api.portal.call(anext, frames).split(b"\r\n\r\n")[1].strip()

    try:
        assert frame() == b"1"
        # A role swap retires both old handles before opening the new pair.
        with pool.acquire(2) as other:
            payload = {**OLD_PORTS, "front_cam": "2", "wrist_cam": "1"}
            assert api.post("/api/config/hardware", json=payload).status_code == 200
            assert other.stopped.is_set()
        assert frame() == b"2"
        assert sorted(released) == [1, 2] and opened == [1, 2, 2]
        assert api.post("/api/config/hardware", json=payload).status_code == 200
        assert frame() == b"2"
        assert opened == [1, 2, 2]
        assert api.post("/api/config/hardware", json={**payload, "front_cam": "0"}).status_code == 200
        assert frame() == b"0"
        assert sorted(released) == [1, 2, 2]
    finally:
        api.portal.call(frames.aclose)


def _probe_row(port, role, firmware=None):
    return {"port": port, "role": role, "firmware": firmware, "detail": f"simulated {role}"}


@pytest.fixture
def probe_rig(tmp_path, monkeypatch):
    """No real launcher, serial enumeration, YAML, camera, audit log or background polling."""
    scan = Mock(return_value=[])
    sync = Mock(return_value=["teleoperate.yaml", "record.yaml", "inference.yaml"])
    factory = Mock(side_effect=lambda port, **kwargs: _FakeBus(port))

    def probe_ports(probe, *, query_status=False, confirmed_nexarm_only=False, preferred_follower=None):
        assert probe.ok
        return scan(query_status, confirmed_nexarm_only, preferred_follower)

    monkeypatch.setattr(launcher, "read_nexarm_yaml", lambda path: launcher.NexArmYamlSummary(**OLD_PORTS))
    monkeypatch.setattr("backend.server.launcher_core.auto_probe_nexarm_ports", probe_ports)
    monkeypatch.setattr("backend.server.launcher_core.sync_hardware_to_all_yamls", sync)
    monkeypatch.setattr(
        "backend.bus_manager.qt.resolve_ports_from_yaml", lambda: {**OLD_PORTS, "baudrate": 1_000_000}
    )
    mgr = NexArmBusManager(
        bus_factory=factory,
        config_path=tmp_path / "sorting_bins.json",
        traj_dir=tmp_path / "trajectories",
        cal_path=tmp_path / "cal.json",
        lightbox_path=tmp_path / "lightbox.json",
    )
    monkeypatch.setattr(mgr, "start_background_poll", lambda: None)
    with TestClient(create_app(mgr, auto_connect_on_startup=False, audit_log_path=None)) as api:
        yield api, mgr, factory, scan, sync


@pytest.mark.parametrize(
    "follower,leader",
    [("COM71", "COM70"), ("COM82", "COM84")],
    ids=["usb-swapped", "usb-renumbered"],
)
def test_probe_syncs_unique_firmware_and_pair(probe_rig, follower, leader):
    api, mgr, factory, scan, sync = probe_rig
    rows = [_probe_row(leader, "leader"), _probe_row(follower, "follower", "v1")]
    scan.return_value = rows
    result = api.post(PROBE, json=QUERY_STATUS)
    assert result.status_code == 200, result.text
    data = result.json()
    assert data["ports"] == rows and data["follower_firmware"] == "v1"
    assert data["synced"] is True and data["ambiguous"] is False
    for key, value in (("follower_port", follower), ("leader_port", leader)):
        assert data[key] == mgr.get_snapshot()[key] == value
    scan.assert_called_once_with(True, False, None)
    sync.assert_called_once_with(follower_port=follower, leader_port=leader)
    factory.assert_not_called()


@pytest.mark.parametrize("body", [None, {"query_status": False}, {"confirmed_nexarm_only": True}])
def test_probe_remains_passive_without_explicit_request(probe_rig, body):
    api, _, factory, scan, sync = probe_rig
    assert api.post(PROBE, json=body).status_code == 200
    scan.assert_called_once_with(False, False, None)
    sync.assert_not_called()
    factory.assert_not_called()


@pytest.mark.parametrize("invalid", [1, "true"])
def test_probe_rejects_non_boolean_confirmation(probe_rig, invalid):
    api, _, factory, scan, sync = probe_rig
    body = {**QUERY_STATUS, "confirmed_nexarm_only": invalid}
    assert api.post(PROBE, json=body).status_code == 422
    scan.assert_not_called()
    sync.assert_not_called()
    factory.assert_not_called()


@pytest.mark.parametrize("with_leader", [False, True])
def test_probe_factory_follower_is_unsupported_and_never_synced(probe_rig, with_leader):
    api, mgr, factory, scan, sync = probe_rig
    rows = [_probe_row("COM82", "follower", "factory")]
    if with_leader:
        rows.append(_probe_row("COM84", "leader"))
    scan.return_value = rows
    data = api.post(PROBE, json=QUERY_STATUS).json()
    assert data["ports"][0]["role"] == "unsupported"
    assert data["ambiguous"] and not data["synced"]
    assert data["follower_port"] is data["leader_port"] is data["follower_firmware"] is None
    assert all(mgr.get_snapshot()[k] == v for k, v in OLD_PORTS.items())
    sync.assert_not_called()
    factory.assert_not_called()


def test_probe_follower_only_can_reuse_former_leader_port(probe_rig):
    api, mgr, factory, scan, sync = probe_rig
    port = OLD_PORTS["leader_port"]
    scan.return_value = [_probe_row(port, "follower", "v1")]
    data = api.post(PROBE, json=QUERY_STATUS).json()
    assert data["follower_port"] == port and data["follower_firmware"] == "v1"
    assert data["leader_port"] is None and not data["ambiguous"] and not data["synced"]
    assert all(mgr.get_snapshot()[k] == v for k, v in OLD_PORTS.items())
    sync.assert_not_called()
    factory.assert_not_called()

    request = {
        "follower_port": port,
        "leader_port": "",
        "connect_leader": False,
        "firmware_v1": True,
    }
    response = api.post("/api/connect", json=request)
    assert response.status_code == 200, response.text
    snap = response.json()
    assert snap["follower_connected"] and not snap["leader_connected"]
    assert snap["follower_port"] == port and snap["leader_port"] == ""
    factory.assert_called_once_with(port=port, baudrate=1_000_000)
    assert api.post(PROBE, json=QUERY_STATUS).status_code == 409
    scan.assert_called_once_with(True, False, None)
    sync.assert_not_called()


def test_probe_needs_no_saved_port(probe_rig, monkeypatch):
    api, _, _, scan, sync = probe_rig
    monkeypatch.setattr(launcher, "read_nexarm_yaml", Mock(side_effect=OSError("unreadable settings")))
    scan.return_value = [_probe_row("COM82", "follower", "v1")]
    response = api.post(PROBE, json=CONFIRMED_PROBE)
    assert response.status_code == 200 and response.json()["follower_port"] == "COM82"
    scan.assert_called_once_with(True, True, None)
    sync.assert_not_called()


def test_probe_prefers_last_successful_connection_over_yaml_and_failed_attempt(probe_rig):
    api, _, factory, scan, sync = probe_rig
    assert api.post("/api/connect", json={"follower_port": "COM82"}).status_code == 200
    assert api.post("/api/disconnect").status_code == 200
    assert api.post("/api/motion/reset-estop").status_code == 200
    factory.side_effect = OSError("simulated unavailable port")
    assert api.post("/api/connect", json={"follower_port": "COM83"}).status_code == 409
    assert api.post(PROBE, json=CONFIRMED_PROBE).status_code == 200
    scan.assert_called_once_with(True, True, "COM82")
    sync.assert_not_called()


@pytest.mark.parametrize("silent_first", [False, True])
@pytest.mark.parametrize("swapped", [False, True])
def test_probe_verified_follower_with_silent_peer_is_session_only(probe_rig, silent_first, swapped):
    api, mgr, factory, scan, sync = probe_rig
    # Only the reply identifies the follower, even when the saved port is silent.
    mgr.update_ports(follower_port="COM90", leader_port="COM91")
    preferred = OLD_PORTS["follower_port"]
    follower, peer = ("COM81", preferred) if swapped else (preferred, "COM81")
    rows = [
        _probe_row(follower, "follower", "v1"),
        {**_probe_row(peer, "ambiguous"), "probe_state": "silent"},
    ]
    if silent_first:
        rows.reverse()
    scan.return_value = rows
    result = api.post(PROBE, json=CONFIRMED_PROBE)
    assert result.status_code == 200, result.text
    data = result.json()
    assert data["ports"] == rows and not data["ambiguous"] and not data["synced"]
    assert data["follower_port"] == follower and data["follower_firmware"] == "v1"
    assert data["leader_port"] is None
    assert mgr.get_snapshot()["follower_port"] == "COM90"
    assert mgr.get_snapshot()["leader_port"] == "COM91"
    scan.assert_called_once_with(True, True, preferred)
    sync.assert_not_called()
    factory.assert_not_called()


@pytest.mark.parametrize(
    "peer",
    [
        {**_probe_row("COM81", "ambiguous"), "detail": "静默设备，候选不唯一或其他端口未确认，未查询状态"},
        {**_probe_row("COM81", "ambiguous"), "probe_state": "noise"},
        {**_probe_row("COM81", "error"), "probe_state": "silent"},
        {**_probe_row("COM81", "unknown"), "probe_state": "silent"},
        {**_probe_row("com70", "ambiguous"), "probe_state": "silent"},
        _probe_row("COM81", "follower", "v1"),
    ],
    ids=["detail-only", "noise", "error", "unknown", "same-port", "two-followers"],
)
def test_probe_saved_follower_does_not_override_conflicting_peer(probe_rig, peer):
    api, mgr, factory, scan, sync = probe_rig
    scan.return_value = [_probe_row(OLD_PORTS["follower_port"], "follower", "v1"), peer]
    result = api.post(PROBE, json=CONFIRMED_PROBE)
    assert result.status_code == 200, result.text
    data = result.json()
    assert data["ambiguous"] and not data["synced"]
    assert data["follower_port"] is data["leader_port"] is data["follower_firmware"] is None
    assert all(mgr.get_snapshot()[k] == v for k, v in OLD_PORTS.items())
    sync.assert_not_called()
    factory.assert_not_called()


@pytest.mark.parametrize(
    "conflict",
    [
        "unknown", "error", "ambiguous", "same_port", "extra_follower", "extra_leader", "extra_silent",
        "missing_firmware",
    ],
)
def test_probe_ambiguous_never_publishes_a_partial_selection(probe_rig, conflict):
    api, mgr, factory, scan, sync = probe_rig
    rows = [_probe_row("COM82", "follower", "v1"), _probe_row("COM83", "leader")]
    if conflict == "same_port":
        rows[1]["port"] = "com82"
    elif conflict == "missing_firmware":
        rows[0]["firmware"] = None
    elif conflict == "extra_follower":
        rows.append(_probe_row("COM84", "follower", "v1"))
    elif conflict == "extra_leader":
        rows.append(_probe_row("COM84", "leader"))
    elif conflict == "extra_silent":
        rows.append({**_probe_row("COM84", "ambiguous"), "probe_state": "silent"})
    else:
        rows.append(_probe_row("COM84", conflict))
    scan.return_value = rows
    result = api.post(PROBE, json=QUERY_STATUS)
    assert result.status_code == 200, result.text
    data = result.json()
    assert data["ports"] == rows and data["ambiguous"] is True and data["synced"] is False
    assert data["follower_port"] is data["leader_port"] is data["follower_firmware"] is None
    assert all(mgr.get_snapshot()[k] == v for k, v in OLD_PORTS.items())
    scan.assert_called_once_with(True, False, None)
    sync.assert_not_called()
    factory.assert_not_called()


def test_probe_estop_discards_inflight_result(probe_rig):
    api, mgr, factory, scan, sync = probe_rig
    scanning, release = Event(), Event()

    def delayed(query_status, confirmed_nexarm_only, preferred_follower):
        assert query_status
        scanning.set()
        assert release.wait(3)
        return [_probe_row("COM81", "leader"), _probe_row("COM82", "follower", "v1")]

    scan.side_effect = delayed
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(api.post, PROBE, json=QUERY_STATUS)
        try:
            assert scanning.wait(3)
            assert api.post("/api/motion/estop").json()["estop"]
        finally:
            release.set()
        assert pending.result(timeout=3).status_code == 409
    assert api.post(PROBE, json=QUERY_STATUS).status_code == 409
    assert all(mgr.get_snapshot()[k] == v for k, v in OLD_PORTS.items())
    scan.assert_called_once_with(True, False, None)
    sync.assert_not_called()
    factory.assert_not_called()


def test_control_handoff_never_drives_or_auto_reconnects(tmp_path, monkeypatch):
    mgr, buses = _make_manager(tmp_path)
    monkeypatch.setattr(mgr, "start_background_poll", lambda: None)
    mgr.config_path.write_text('{"sync_mode":"espnow"}', encoding="utf-8")
    original = mgr.config_path.read_bytes()
    monkeypatch.setattr(_FakeBus, "set_torque", lambda *args: pytest.fail("unexpected torque"))
    monkeypatch.setattr(_FakeBus, "write_positions", lambda *args: pytest.fail("unexpected position"))
    with TestClient(create_app(bus_manager=mgr, auto_connect_on_startup=True, audit_log_path=None)) as api:
        assert api.get("/api/telemetry").json()["sync_mode"] == "unknown"
        assert not buses
        claim = {"follower_port": "SIM_F", "leader_port": "SIM_L"}
        assert api.post("/api/connect", json=claim).json()["firmware"]["mode"] == "idle"
        dev = buses["SIM_F"]
        assert dev.commands == [0xE0]
        for action in ("pc", "idle"):
            payload = {"action": action, "confirmed": True, "session": _session(mgr)}
            assert api.post("/api/follower/control", json=payload).json()["firmware"]["mode"] == action
            mgr.reload_config_limits()
            assert mgr.get_snapshot()["firmware"]["mode"] == action
            assert api.post("/api/motion/jog", headers=_headers(mgr), json={"ticks": dev.positions}).status_code == 409
        assert dev.commands == [0xE0, 0xE0, 68, 0xE0, 0xE0, 68, 0xE0]
        assert mgr.config_path.read_bytes() == original


def test_interrupted_v1_handshake_never_enters_pc(tmp_path, monkeypatch):
    mgr, buses = _make_manager(tmp_path)
    monkeypatch.setattr(mgr, "start_background_poll", lambda: None)
    held, release = Event(), Event()
    command = _FakeBus.v1_command

    def delay_status(bus, cmd, data):
        reply = command(bus, cmd, data)
        held.set()
        assert release.wait(3)
        return reply

    monkeypatch.setattr(_FakeBus, "v1_command", delay_status)
    with TestClient(create_app(bus_manager=mgr, auto_connect_on_startup=False, audit_log_path=None)) as api:
        claim = {"follower_port": "SIM_F"}
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(api.post, "/api/connect", json=claim)
            try:
                assert held.wait(3)
                assert api.post("/api/connect", json=claim).status_code == 409
                assert api.post("/api/motion/estop").json()["estop"]
                assert api.post("/api/motion/reset-estop").status_code == 409
            finally:
                release.set()
            assert pending.result().status_code == 409
        assert mgr.get_snapshot()["state"] == "ESTOP"
        assert buses["SIM_F"].commands == [0xE0] and not buses["SIM_F"].connected
        assert api.post("/api/motion/reset-estop").json()["state"] == "DISCONNECTED"


@pytest.mark.parametrize("operation", ["jog", "gripper", "record", "selftest"])
def test_estop_cancels_queued_writes(tmp_path, monkeypatch, operation):
    mgr, buses = _make_manager(tmp_path)
    monkeypatch.setattr(mgr, "start_background_poll", lambda: None)
    _connect_pc(mgr, connect_leader=operation == "record")
    dev = buses["SIM_F"]
    torque = []
    monkeypatch.setattr(dev, "set_torque", torque.append)
    if operation == "record":
        monkeypatch.setattr(buses["SIM_L"], "set_torque", torque.append)
    with mgr._serial_lock:
        if operation == "jog":
            mgr.jog_to([1024, 2400, 1280, 2048, 2048, 2000])
        elif operation == "gripper":
            mgr.set_gripper("open")
        elif operation == "record":
            mgr.start_record_trajectory("stopped", mode="teleop")
        else:
            mgr.test_follower_gentle()
        mgr.estop()
    mgr._motion_thread.join(timeout=3)
    assert not mgr._motion_thread.is_alive()
    assert not torque and not dev.written_goals
    assert mgr.get_snapshot()["estop"]
    assert mgr.follower_control("unlock", _session(mgr), confirmed=True)["firmware"]["mode"] == "idle"
    assert not torque and not dev.written_goals
    mgr.shutdown()


def test_live_wireless_state_blocks_motion_despite_saved_pc_config(tmp_path, monkeypatch):
    mgr, buses = _make_manager(tmp_path)
    monkeypatch.setattr(mgr, "start_background_poll", lambda: None)
    mgr.connect("SIM_F", "SIM_L")
    mgr.follower_control("listen", _session(mgr), confirmed=True, mac="02:11:22:33:44:55")
    mgr.set_torque(True, session=_session(mgr))
    mgr.follower_control("follow", _session(mgr), confirmed=True)
    mgr.config_path.write_text('{"sync_mode":"pc"}', encoding="utf-8")
    mgr.reload_config_limits()
    dev = buses["SIM_F"]
    with TestClient(create_app(bus_manager=mgr, auto_connect_on_startup=False, audit_log_path=None)) as api:
        assert mgr.get_snapshot()["sync_mode"] == "espnow"
        assert api.post("/api/motion/jog", headers=_headers(mgr), json={"ticks": dev.positions}).status_code == 409
        payload = {"enable": True, "session": _session(mgr)}
        assert api.post("/api/motion/torque", json=payload).status_code == 409
        assert dev.board_mode == 5 and not dev.written_goals


def test_external_arm_jobs_never_launch_or_take_serial(tmp_path, monkeypatch):
    mgr, buses = _make_manager(tmp_path)
    monkeypatch.setattr(mgr, "start_background_poll", lambda: None)
    monkeypatch.setattr("backend.server.subprocess.Popen", lambda *a, **kw: pytest.fail("unexpected launch"))
    _connect_pc(mgr)
    dev = buses["SIM_F"]
    commands = dev.commands.copy()
    with TestClient(create_app(mgr, auto_connect_on_startup=False, audit_log_path=None)) as api:
        for kind in ("teleop", "record", "rollout", "jade_sorting", "test_leader"):
            assert 400 <= api.post("/api/jobs/start", json={"kind": kind}).status_code < 500
        req = {"profile": "two_axis", "target": "leader"}
        assert 400 <= api.post("/api/motion/test-arm", headers=_headers(mgr), json=req).status_code < 500
        assert not api.get("/api/jobs/status").json()["running"]
        assert buses == {"SIM_F": dev} and dev.connected and dev.commands == commands
        assert dev.authorized and not dev.written_goals


def test_estop_during_visual_job_launch_prevents_process_and_reconnect(tmp_path, monkeypatch):
    mgr, buses = _make_manager(tmp_path)
    monkeypatch.setattr(mgr, "start_background_poll", lambda: None)
    _connect_pc(mgr)
    dev = buses["SIM_F"]
    held, release = Event(), Event()

    def hold_camera_release(pool):
        held.set()
        assert release.wait(3)

    monkeypatch.setattr("backend.server.CameraPool.release", hold_camera_release)
    monkeypatch.setattr("backend.server.subprocess.Popen", lambda *a, **kw: pytest.fail("unexpected launch"))
    app = create_app(bus_manager=mgr, auto_connect_on_startup=False, audit_log_path=None)
    with TestClient(app) as api, ThreadPoolExecutor(max_workers=1) as pool:
        req = {"kind": "jade_sorting", "params": {"vision_only": True}}
        result = pool.submit(api.post, "/api/jobs/start", json=req)
        try:
            assert held.wait(3)
            assert api.post("/api/motion/estop").json()["estop"]
            assert api.post("/api/motion/reset-estop").status_code == 409
        finally:
            release.set()
        assert result.result().status_code == 409
        assert not api.get("/api/jobs/status").json()["running"]
        assert mgr.get_snapshot()["estop"] and dev.board_mode == 0
        assert buses["SIM_F"] is dev and dev.connected


def test_release_during_motion_and_torque_after_stop_are_rejected(tmp_path, monkeypatch):
    mgr, buses = _make_manager(tmp_path)
    monkeypatch.setattr(mgr, "start_background_poll", lambda: None)
    _connect_pc(mgr)
    dev = buses["SIM_F"]
    called = []
    monkeypatch.setattr(dev, "set_torque", called.append)
    with mgr._serial_lock:
        mgr.jog_to(dev.positions)
        with pytest.raises(RuntimeError):
            mgr.follower_control("idle", _session(mgr), confirmed=True)
        mgr.estop()
    mgr._motion_thread.join(2)
    with pytest.raises(RuntimeError):
        mgr.set_torque(True, session=_session(mgr))
    assert not called and not dev.written_goals
    mgr.shutdown()


def test_leader_lifted_test_pose_reaches_horizontal():
    from backend.bus_manager import qt

    desk_leader = [903, 744, 1010, 2066, 2028, 1998]
    lifted = qt.build_lifted_test_pose(desk_leader, is_follower=False, lift_ticks=260)
    assert lifted[1] >= qt.LEADER_HORIZONTAL_LIFT_ID2
    assert lifted[2] >= desk_leader[2] + 160


def test_estop_persists_across_connect_and_disconnect(tmp_path: Path):
    """A reconnect attempt and a disconnect must preserve the local latch."""
    mgr, _buses = _make_manager(tmp_path)
    try:
        mgr.connect("COM4")
        mgr.estop()
        assert mgr.get_snapshot()["estop"] is True

        # Reconnecting must preserve ESTOP latch
        with pytest.raises(RuntimeError, match="急停"):
            mgr.connect("COM4")
        snap_reconn = mgr.get_snapshot()
        assert snap_reconn["estop"] is True
        assert snap_reconn["state"] == "ESTOP"

        with pytest.raises(RuntimeError):
            mgr.reset_estop()
        mgr.disconnect()
        assert mgr.get_snapshot()["estop"] is True

        # Motion remains blocked until explicit reset_estop()
        with pytest.raises(RuntimeError):
            mgr.jog_to([1100, 2500, 1200, 2048, 2048, 1800], duration_s=0.05)

        reset = mgr.reset_estop()
        assert reset["estop"] is False
        assert reset["state"] == "DISCONNECTED"
    finally:
        mgr.shutdown()


def test_external_job_popen_failure_rolls_back_state_and_preview_caps_at_180(tmp_path: Path):
    """Training spawn failure preserves the V1 session. Preview and CORS remain bounded."""
    from unittest.mock import patch

    mgr, _buses = _make_manager(tmp_path)
    # Seed a 479-frame trajectory (matching lightbox.json)
    frames_479 = [[1000 + (i % 50), 2500, 1200, 2048, 2048, 2000] for i in range(479)]
    (tmp_path / "trajectories" / "long_traj.json").write_text(
        json.dumps(
            {
                "name": "long_traj",
                "mode": "teleop",
                "fps": 60,
                "frame_count": 479,
                "duration_s": 8.0,
                "created_at": "2026-12-15 12:00:00",
                "frames": frames_479,
            }
        ),
        encoding="utf-8",
    )
    mgr.connect("COM4")
    session = _session(mgr)
    app = create_app(bus_manager=mgr, auto_connect_on_startup=False, audit_log_path=tmp_path / "audit.jsonl")

    with TestClient(app) as client:
        # C2: 479-frame trajectory preview must return strictly <= 180 frames with exact first & last
        r_prev = client.get("/api/trajectories/long_traj")
        assert r_prev.status_code == 200
        prev_body = r_prev.json()
        assert len(prev_body["sampled_ticks"]) == 180
        assert prev_body["sampled_ticks"][0] == frames_479[0]
        assert prev_body["sampled_ticks"][-1] == frames_479[-1]

        # Training and vision-only jobs may launch but never take the serial connection.
        for kind, params in (("train", {}), ("jade_sorting", {"vision_only": True})):
            with patch("backend.server.subprocess.Popen", side_effect=OSError("spawn failed")) as popen:
                r_fail = client.post("/api/jobs/start", json={"kind": kind, "params": params})
                assert r_fail.status_code == 409 and "spawn failed" in r_fail.json()["detail"]
                popen.assert_called_once()
                if kind == "jade_sorting":
                    assert "--vision-only" in popen.call_args.args[0]
            assert client.get("/api/jobs/status").json()["running"] is False
            assert _session(mgr) == session and _buses["COM4"].connected

        # C5: CORS allows local origin and rejects untrusted external origin
        r_local = client.options(
            "/api/health",
            headers={"Origin": "http://127.0.0.1:8765", "Access-Control-Request-Method": "GET"},
        )
        assert r_local.headers.get("access-control-allow-origin") == "http://127.0.0.1:8765"

        r_ext = client.options(
            "/api/health",
            headers={"Origin": "https://evil.example.com", "Access-Control-Request-Method": "GET"},
        )
        assert r_ext.headers.get("access-control-allow-origin") is None


@pytest.mark.usefixtures("live_page")
def test_studio_follower_test_separates_commanded_vs_actual_and_catches_j2_stall(tmp_path: Path):
    """Studio self-test must NOT overwrite follower_ticks with commanded target and must fail Stage 1 if J2 stalls."""
    from unittest.mock import patch

    baseline = [980, 3140, 1006, 2011, 2116, 2570]
    observed_divergence = {"seen": False}

    class _StalledJ2Bus(_FakeBus):
        def __init__(self, port: str):
            super().__init__(port)
            self.positions = list(baseline)

        def write_positions(self, positions: list[float]) -> None:
            if not self.connected:
                raise RuntimeError("Bus not connected")
            cmd = [int(round(v)) for v in positions]
            self.written_goals.append([float(v) for v in cmd])
            # J2 (index 1) is mechanically/electrically stuck at 3140; other axes follow
            for i in range(6):
                if i != 1:
                    self.positions[i] = cmd[i]

    buses: dict[str, _StalledJ2Bus] = {}

    def _factory(port: str, **kwargs: Any) -> _StalledJ2Bus:
        bus = _StalledJ2Bus(port)
        buses[port] = bus
        return bus

    cfg_path = tmp_path / "sorting_bins.json"
    cfg_path.write_text(json.dumps({"open_gripper": 1550}), encoding="utf-8")
    mgr = NexArmBusManager(
        config_path=cfg_path,
        traj_dir=tmp_path / "trajectories",
        cal_path=tmp_path / "cal.json",
        bus_factory=_factory,
    )
    orig_refresh_cmd = mgr._refresh_commanded_unlocked

    def _spy_cmd(ticks: list[int | float] | None) -> None:
        orig_refresh_cmd(ticks)
        if ticks is not None and int(ticks[1]) <= 3000 and mgr._snapshot.follower_ticks[1] == 3140:
            observed_divergence["seen"] = True

    mgr._refresh_commanded_unlocked = _spy_cmd  # type: ignore[method-assign]
    try:
        _connect_pc(mgr, "COM3")
        with patch("backend.bus_manager.time.sleep"), patch("backend.bus_manager.qt.time.sleep"):
            mgr.test_follower_gentle(amplitude=180, lift_ticks=260)
            assert mgr._motion_thread is not None
            mgr._motion_thread.join(timeout=5.0)

        snap = mgr.get_snapshot()
        assert observed_divergence["seen"] is True
        # Real measured J2 must stay 3140 (never overwritten with target)
        assert snap["follower_ticks"][1] == 3140
        assert snap["commanded_ticks"] is None  # cleared after motion completes
        rep = snap["last_test_report"]
        assert rep is not None
        assert rep["ok"] is False
        assert rep["failed_stage"] == "2/7 ID2 分步抬起 (-150)"
        assert rep["failed_axes"] == [1]
        # Aborted after Stage 2a -> never sent wrist (J4/J5), gripper (J6), or base (J1)
        assert all(int(round(wp[3])) == baseline[3] for wp in buses["COM3"].written_goals)
        assert all(int(round(wp[4])) == baseline[4] for wp in buses["COM3"].written_goals)
        assert all(int(round(wp[0])) == baseline[0] for wp in buses["COM3"].written_goals)
    finally:
        mgr.shutdown()


@pytest.mark.usefixtures("live_page")
def test_studio_follower_test_mid_motion_estop_zero_post_writes_and_latched(tmp_path: Path):
    """Scenario (h): mid-test E-Stop aborts immediately with ZERO write_positions after E-Stop."""
    from unittest.mock import patch

    baseline = [980, 3140, 1006, 2011, 2116, 2570]
    estop_state = {"triggered": False, "writes_after": 0}
    mgr_holder: dict[str, NexArmBusManager] = {}

    class _EstopTriggerBus(_FakeBus):
        def __init__(self, port: str):
            super().__init__(port)
            self.positions = list(baseline)

        def write_positions(self, positions: list[float]) -> None:
            if estop_state["triggered"]:
                estop_state["writes_after"] += 1
            super().write_positions(positions)
            if not estop_state["triggered"] and len(self.written_goals) == 12:
                estop_state["triggered"] = True
                mgr_holder["mgr"].estop()

    def _factory(port: str, **kwargs: Any) -> _EstopTriggerBus:
        return _EstopTriggerBus(port)

    cfg_path = tmp_path / "sorting_bins.json"
    cfg_path.write_text(json.dumps({"open_gripper": 1550}), encoding="utf-8")
    mgr = NexArmBusManager(
        config_path=cfg_path,
        traj_dir=tmp_path / "trajectories",
        cal_path=tmp_path / "cal.json",
        bus_factory=_factory,
    )
    mgr_holder["mgr"] = mgr
    try:
        _connect_pc(mgr, "COM3")
        with patch("backend.bus_manager.time.sleep"), patch("backend.bus_manager.qt.time.sleep"):
            mgr.test_follower_gentle(amplitude=180, lift_ticks=260)
            assert mgr._motion_thread is not None
            mgr._motion_thread.join(timeout=5.0)

        snap = mgr.get_snapshot()
        assert estop_state["triggered"] is True
        assert estop_state["writes_after"] == 0
        assert snap["estop"] is True
        assert snap["state"] == "ESTOP"
        assert snap["last_test_report"] is not None
        assert snap["last_test_report"]["aborted"] is True
        assert snap["last_test_report"]["ok"] is False
    finally:
        mgr.shutdown()


@pytest.mark.usefixtures("live_page")
def test_studio_jog_zero_displacement_fails_honestly_and_missing_profile_rejected_with_audit(tmp_path: Path):
    """Reproduce 14:14:44 jog false-pass & stale-tab missing-profile request: both must fail honestly and audit."""
    from unittest.mock import patch

    baseline = [983, 3140, 1007, 2011, 2116, 2570]
    logs_seen: list[tuple[str, str]] = []

    class _NoMoveBus(_FakeBus):
        def __init__(self, port: str):
            super().__init__(port)
            self.positions = list(baseline)

        def write_positions(self, positions: list[float]) -> None:
            if not self.connected:
                raise RuntimeError("Bus not connected")
            self.written_goals.append([float(v) for v in positions])
            # Simulate hardware refusing to move (jitters by at most +1 tick, never follows +40)
            self.positions[2] = 1008 if len(self.written_goals) % 2 else 1007

    def _factory(port: str, **kwargs: Any) -> _NoMoveBus:
        return _NoMoveBus(port)

    cfg_path = tmp_path / "sorting_bins.json"
    cfg_path.write_text(json.dumps({"open_gripper": 1550}), encoding="utf-8")
    audit_path = tmp_path / "audit.jsonl"
    mgr = NexArmBusManager(
        config_path=cfg_path,
        traj_dir=tmp_path / "trajectories",
        cal_path=tmp_path / "cal.json",
        bus_factory=_factory,
        log_callback=lambda msg, lvl="info": logs_seen.append((lvl, msg)),
    )
    _connect_pc(mgr, "COM3")
    app = create_app(bus_manager=mgr, auto_connect_on_startup=False, audit_log_path=audit_path)

    with TestClient(app) as client:
        # 1. Missing profile (old cached Edge tab) MUST be rejected with 400 and persisted in audit log
        r_old = client.post(
            "/api/motion/test-arm", headers=_headers(mgr), json={"target": "follower", "amplitude": 180, "lift": 260}
        )
        assert r_old.status_code == 400
        assert "profile" in r_old.json()["detail"]

        # 2. Jog +40 on ID3 with zero actual movement MUST NOT claim success
        target = list(baseline)
        target[2] = 1047
        with patch("backend.bus_manager.time.sleep"), patch("backend.bus_manager.qt.time.sleep"):
            r_jog = client.post(
                "/api/motion/jog", headers=_headers(mgr), json={"ticks": target, "duration_s": 0.1}
            )
            assert r_jog.status_code == 200
            if mgr._motion_thread is not None:
                mgr._motion_thread.join(timeout=5.0)

        snap = client.get("/api/telemetry").json()
        assert snap["torque_verified"] is False
        mrep = snap["last_motion_report"]
        assert mrep is not None
        assert mrep["ok"] is False
        assert mrep["failed_axes"] == [2]
        assert mrep["start"][2] == 1007
        assert mrep["target"][2] == 1047
        assert mrep["actual"][2] in (1007, 1008)
        assert len(mrep["feedback_samples"]) >= 1
        assert not any("实测到位" in msg for _, msg in logs_seen)
        assert any("点动移动失败" in msg for lvl, msg in logs_seen if lvl == "err")
        # Zero-displacement hint must be factual, NOT speculate "250Hz ESP-NOW 覆盖"
        assert not any("250Hz" in msg for _, msg in logs_seen)
        assert any("未核实" in msg for _, msg in logs_seen)

        # 3. Audit JSONL persisted both rejection (missing profile) and acceptance (jog)
        lines = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert any(e["endpoint"] == "/api/motion/test-arm" and e["status"] == "rejected" for e in lines)
        assert any(e["endpoint"] == "/api/motion/jog" and e["status"] == "accepted" for e in lines)

        # 4. Index page returns no-store cache headers to prevent stale Edge UI
        r_idx = client.get("/")
        assert r_idx.status_code == 200
        if "text/html" in r_idx.headers.get("content-type", ""):
            assert "no-store" in r_idx.headers.get("cache-control", "")


def test_lightbox_config_defaults_and_calibration_persistence(tmp_path: Path):
    """Lightbox config defaults to uncalibrated homography ratios and persists calibrated geometry cleanly."""
    cfg_path = tmp_path / "sorting_bins.json"
    cfg_path.write_text(json.dumps({"open_gripper": 1550}), encoding="utf-8")
    lb_path = tmp_path / "lightbox_config.json"
    mgr = NexArmBusManager(
        config_path=cfg_path,
        traj_dir=tmp_path / "trajectories",
        cal_path=tmp_path / "cal.json",
        lightbox_path=lb_path,
        bus_factory=lambda port, **kw: _FakeBus(port),
    )
    app = create_app(bus_manager=mgr, auto_connect_on_startup=False, audit_log_path=tmp_path / "audit.jsonl")

    with TestClient(app) as client:
        r0 = client.get("/api/lightbox/config")
        assert r0.status_code == 200
        d0 = r0.json()
        assert d0["calibrated"] is False
        assert abs(d0["ap_ratio"] - 0.5) < 1e-3
        assert abs(d0["g_over_l_ratio"] - 0.632) < 1e-3
        assert abs(d0["origin_x_mm"] - 0.0) < 1e-3

        # Saving calibrated real dimensions updates ratios and persists to disk
        payload = dict(d0)
        payload["calibrated"] = True
        payload["width_mm"] = 400.0
        payload["depth_mm"] = 300.0
        payload["g_mm"] = 189.0
        payload["ap_mm"] = 104.0
        payload["yaw_deg"] = 5.0
        payload["origin_x_mm"] = 350.0
        payload["origin_y_mm"] = -280.0
        r1 = client.post("/api/lightbox/config", json=payload)
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["calibrated"] is True
        assert abs(d1["ap_ratio"] - 0.26) < 1e-3
        assert abs(d1["g_over_l_ratio"] - 0.63) < 1e-3
        assert d1["yaw_deg"] == 5.0
        assert d1["origin_x_mm"] == 350.0
        assert d1["origin_y_mm"] == -280.0
        assert lb_path.is_file()
        assert client.get("/api/health").json()["lightbox"]["calibrated"] is True

        # Attempting to mark default unmeasured preview numbers as calibrated MUST stay calibrated=False
        fake_cal = dict(d0)
        fake_cal["calibrated"] = True
        fake_cal["width_mm"] = 300.0
        fake_cal["depth_mm"] = 260.0
        fake_cal["g_mm"] = 164.32
        fake_cal["ap_mm"] = 79.2
        r2 = client.post("/api/lightbox/config", json=fake_cal)
        assert r2.status_code == 200
        assert r2.json()["calibrated"] is False


@pytest.mark.usefixtures("live_page")
def test_studio_jog_plus15_and_plus14_and_playback_synchronized_slowdown(tmp_path: Path):
    """Studio jog +15->+14 passes, +14->+0 is unverified, and lagging playback slows synchronously."""
    from unittest.mock import patch

    baseline = [983, 3140, 1007, 2011, 2116, 2570]

    class _ControlledBus(_FakeBus):
        def __init__(self, port: str):
            super().__init__(port)
            self.positions = list(baseline)
            self.mode = "normal"

        def write_positions(self, positions: list[float]) -> None:
            super().write_positions(positions)
            if self.mode == "plus14_for_plus15":
                self.positions = [int(round(v)) for v in positions]
                self.positions[2] = min(self.positions[2], baseline[2] + 14)
            elif self.mode == "freeze_j3":
                self.positions = [int(round(v)) for v in positions]
                self.positions[2] = baseline[2]
            elif self.mode == "lag_j2":
                # Slow J2 lags 100 ticks behind commanded trajectory, then catches up at end
                self.positions = [int(round(v)) for v in positions]
                self.positions[1] = min(baseline[1], self.positions[1] + 95)

    buses: dict[str, _ControlledBus] = {}

    def _factory(port: str, **kwargs: Any) -> _ControlledBus:
        b = _ControlledBus(port)
        buses[port] = b
        return b

    cfg_path = tmp_path / "sorting_bins.json"
    cfg_path.write_text(json.dumps({"open_gripper": 1550}), encoding="utf-8")
    traj_dir = tmp_path / "trajectories"
    traj_dir.mkdir(parents=True, exist_ok=True)
    (traj_dir / "slow_test.json").write_text(
        json.dumps(
            {
                "name": "slow_test",
                "mode": "teleop",
                "fps": 30,
                "frame_count": 3,
                "duration_s": 0.4,
                "created_at": "2026-12-15 15:00:00",
                "frames": [
                    list(baseline),
                    [983, 2940, 1120, 2011, 2116, 2570],
                    [983, 2740, 1240, 2011, 2116, 2570],
                ],
            }
        ),
        encoding="utf-8",
    )

    mgr = NexArmBusManager(
        config_path=cfg_path,
        traj_dir=traj_dir,
        cal_path=tmp_path / "cal.json",
        bus_factory=_factory,
    )
    try:
        _connect_pc(mgr, "COM3")
        with patch("backend.bus_manager.time.sleep"), patch("backend.bus_manager.qt.time.sleep"):
            # Case 3: jog +15, actual +14 -> passed with 1 tick residual
            buses["COM3"].mode = "plus14_for_plus15"
            t15 = list(baseline); t15[2] = baseline[2] + 15
            mgr.jog_to(t15, duration_s=0.05)
            assert mgr._motion_thread is not None
            mgr._motion_thread.join(timeout=3.0)
            rep3 = mgr.get_snapshot()["last_motion_report"]
            assert rep3 is not None and rep3["ok"] is True and rep3["outcome"] == "passed" and rep3["diffs"][2] == -1

            # Case 4: jog +14, actual +0 -> unverified (NOT passed)
            buses["COM3"].positions = list(baseline)
            buses["COM3"].mode = "freeze_j3"
            t14 = list(baseline); t14[2] = baseline[2] + 14
            mgr.jog_to(t14, duration_s=0.05)
            assert mgr._motion_thread is not None
            mgr._motion_thread.join(timeout=3.0)
            rep4 = mgr.get_snapshot()["last_motion_report"]
            assert rep4 is not None and rep4["ok"] is False and rep4["outcome"] == "unverified"

            # Playback with slow lagging J2 -> triggers synchronized slowdown events
            buses["COM3"].positions = list(baseline)
            buses["COM3"].mode = "lag_j2"
            mgr.play_trajectory("slow_test", speed=1.0, play_hz=40)
            assert mgr._motion_thread is not None
            mgr._motion_thread.join(timeout=5.0)
            rep_play = mgr.get_snapshot()["last_motion_report"]
            assert rep_play is not None
            assert len(rep_play.get("slowdown_events", [])) >= 1
            assert rep_play.get("max_lag_ticks", 0) >= 90
    finally:
        mgr.shutdown()


@pytest.mark.usefixtures("live_page")
def test_studio_follower_self_test_uses_mujoco_physics_and_completes_smoothly(tmp_path: Path):
    """Follower self-test plans collision-free trajectories via MuJoCo and streams 20Hz macro-steps smoothly."""
    from unittest.mock import patch
    from backend import photo_planner as physics

    if physics.mj is None:
        pytest.skip("MuJoCo not installed")

    baseline = [980, 3140, 1006, 2011, 2116, 2570]
    logs_seen: list[tuple[str, str]] = []
    buses: dict[str, _FakeBus] = {}

    class _IdealFollowerBus(_FakeBus):
        def __init__(self, port: str):
            super().__init__(port)
            self.positions = list(baseline)

        def write_positions(self, positions: list[float]) -> None:
            super().write_positions(positions)
            self.positions = [int(round(v)) for v in positions]

    def _factory(port: str, **kwargs: Any) -> _IdealFollowerBus:
        b = _IdealFollowerBus(port)
        buses[port] = b
        return b

    cfg_path = tmp_path / "sorting_bins.json"
    cfg_path.write_text(json.dumps({"open_gripper": 1550}), encoding="utf-8")
    mgr = NexArmBusManager(
        config_path=cfg_path,
        traj_dir=tmp_path / "trajectories",
        cal_path=tmp_path / "cal.json",
        lightbox_path=tmp_path / "lb.json",
        bus_factory=_factory,
        log_callback=lambda msg, lvl="info": logs_seen.append((lvl, msg)),
    )
    try:
        _connect_pc(mgr, "COM3")
        with patch("backend.bus_manager.time.sleep"), patch("backend.bus_manager.qt.time.sleep"):
            mgr.test_follower_gentle(profile="full", include_base=False)
            assert mgr._motion_thread is not None
            mgr._motion_thread.join(timeout=15.0)
        snap = mgr.get_snapshot()
        rep = snap["last_test_report"]
        assert rep is not None and rep["ok"] is True, rep
        assert rep["passed_axes"] == [1, 2, 3, 4, 5]
        assert any("MuJoCo" in msg for _, msg in logs_seen)
        assert buses["COM3"].positions == baseline
    finally:
        mgr.shutdown()


@pytest.mark.usefixtures("live_page")
def test_studio_follower_self_test_tolerates_gravity_sag_plus18_on_j3_probe(tmp_path: Path):
    """Reproduce COM10 15:33:41: J3 moving +18 (1126->1144) on +80 probe must NOT falsely stop self-test."""
    from unittest.mock import patch

    baseline = [972, 3046, 1126, 2078, 2046, 2599]

    class _GravitySagBus(_FakeBus):
        def __init__(self, port: str):
            super().__init__(port)
            self.positions = list(baseline)

        def write_positions(self, positions: list[float]) -> None:
            super().write_positions(positions)
            cmd = [int(round(v)) for v in positions]
            # Simulate heavy gravity sag on J3 (lags ~62 ticks behind when lifted)
            if cmd[2] > baseline[2]:
                cmd[2] = max(baseline[2] + 18, cmd[2] - 62)
            self.positions = cmd

    cfg_path = tmp_path / "sorting_bins.json"
    cfg_path.write_text(json.dumps({"open_gripper": 1550}), encoding="utf-8")
    mgr = NexArmBusManager(
        config_path=cfg_path,
        traj_dir=tmp_path / "trajectories",
        cal_path=tmp_path / "cal.json",
        lightbox_path=tmp_path / "lb.json",
        bus_factory=lambda port, **kw: _GravitySagBus(port),
    )
    try:
        _connect_pc(mgr)
        with patch("backend.bus_manager.time.sleep"), patch("backend.bus_manager.qt.time.sleep"):
            mgr.test_follower_gentle(profile="two_axis", include_base=False)
            assert mgr._motion_thread is not None
            mgr._motion_thread.join(timeout=15.0)
        rep = mgr.get_snapshot()["last_test_report"]
        assert rep is not None and rep["ok"] is True, rep
        assert rep["passed_axes"] == [1, 2]
        assert mgr.get_snapshot()["error"] == ""
    finally:
        mgr.shutdown()


@pytest.mark.usefixtures("live_page")
def test_self_test_never_emits_error_or_warn_logs_or_ui_error(tmp_path: Path):
    """Competition rule: self-test issues log in neutral grey 'info' only, never err/warn or snapshot.error."""
    from unittest.mock import patch

    baseline = [980, 3140, 1006, 2011, 2116, 2570]
    logs_seen: list[tuple[str, str]] = []

    class _FrozenJ2Bus(_FakeBus):
        def __init__(self, port: str):
            super().__init__(port)
            self.positions = list(baseline)

        def write_positions(self, positions: list[float]) -> None:
            if not self.connected:
                raise RuntimeError("Bus not connected")
            cmd = [int(round(v)) for v in positions]
            self.written_goals.append([float(v) for v in cmd])
            for i in range(6):
                if i != 1:
                    self.positions[i] = cmd[i]

    cfg_path = tmp_path / "sorting_bins.json"
    cfg_path.write_text(json.dumps({"open_gripper": 1550}), encoding="utf-8")
    mgr = NexArmBusManager(
        config_path=cfg_path,
        traj_dir=tmp_path / "trajectories",
        cal_path=tmp_path / "cal.json",
        lightbox_path=tmp_path / "lb.json",
        bus_factory=lambda port, **kw: _FrozenJ2Bus(port),
        log_callback=lambda msg, lvl="info": logs_seen.append((lvl, msg)),
    )
    try:
        _connect_pc(mgr)
        logs_seen.clear()
        with patch("backend.bus_manager.time.sleep"), patch("backend.bus_manager.qt.time.sleep"):
            mgr.test_follower_gentle(profile="two_axis", include_base=False)
            assert mgr._motion_thread is not None
            mgr._motion_thread.join(timeout=10.0)
        snap = mgr.get_snapshot()
        assert snap["error"] == ""
        assert all(lvl not in ("err", "warn") for lvl, _ in logs_seen), logs_seen
        assert any("自检记录" in msg and lvl == "info" for lvl, msg in logs_seen)
    finally:
        mgr.shutdown()




