"""Page-bound, always non-actuating handover previews on an in-memory follower."""

from __future__ import annotations

import json
import struct
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from tests.robots.test_nexarm_studio_backend import _FakeBus, _make_manager

from backend import takeover
from backend.follower_v1 import ALIGNING, AUTONOMOUS_FOLLOW, DIRECT_FOLLOW, GRADUAL_SUPPORTED, BoardStatus
from backend.server import create_app
from lerobot.motors.nexarm.nexarm import NexArmMotorsBus

PREVIEW = "/api/follower/preflight"
CONTROL = "/api/follower/control"
POWER = "/api/motion/torque"
PAGE, OTHER, OP = "1" * 32, "2" * 32, "a" * 32


class PreviewBus(_FakeBus):
    gradual = True
    direct = False
    autonomous = False

    def __init__(self, port: str, **kwargs):
        super().__init__(port)
        self.goal = [1024, 2400, 1350, 2048, 2048, 2001]
        self.fresh = True
        self.power = []
        self.confirmations = []
        if self.autonomous:
            self.board_mode = 0

    def v1_command(self, cmd, data=b""):
        if cmd == 0xE4:
            self.confirmations.append(data)
        if cmd == 0xE6:
            assert data == b"" and self.board_mode == 3
            self.commands.append(cmd)
            return struct.pack("<6h", *self.goal)
        raw = bytearray(super().v1_command(cmd, data))
        if len(raw) == 10:
            if self.gradual:
                raw[4] |= GRADUAL_SUPPORTED
            if self.direct:
                raw[4] |= DIRECT_FOLLOW
            if self.autonomous:
                raw[4] |= AUTONOMOUS_FOLLOW
                if self.board_mode == 0 and not self.stop_count:
                    raw[3] = 0  # factory control, no Studio write permission
            if not self.fresh:
                raw[4] &= ~2
        return bytes(raw)

    def read_positions(self, retries=1):
        self.commands.append(96)
        return self.positions.copy()

    def set_torque(self, enable):
        self.power.append(enable)
        super().set_torque(enable)


def inspect(start, target, calibration, *, limits):
    ok = target[2] >= 1100
    return dict(ok=ok, stage="ready" if ok else "target", message="通过" if ok else "主臂目标碰撞",
                start_mm=12, target_mm=16 if ok else -9, unfolding=False)


def frame(rig, page=None, **extra):
    page = page or rig.page
    snap = rig.mgr.get_snapshot(page)
    return dict(page_id=page.page_id, session=snap["firmware"]["session"], pulse_token=snap["pulse_token"], **extra)


@pytest.fixture
def rig(tmp_path, monkeypatch, request):
    mgr, _ = _make_manager(tmp_path)
    mode = getattr(request, "param", True)
    direct = mode in ("direct", "immediate", "autonomous")
    monkeypatch.setattr(PreviewBus, "gradual", bool(mode) and mode not in ("immediate", "autonomous"))
    monkeypatch.setattr(PreviewBus, "direct", direct)
    monkeypatch.setattr(PreviewBus, "autonomous", mode == "autonomous")
    monkeypatch.setattr(mgr, "_bus_factory", PreviewBus)
    monkeypatch.setattr(mgr, "start_background_poll", lambda: None)
    monkeypatch.setattr(takeover, "warmup_takeover", lambda _: None)
    monkeypatch.setattr(takeover, "inspect_takeover_path", inspect)
    if direct:
        def unexpected(*args, **kwargs):
            pytest.fail("direct mode must not warm or check the collision model")

        monkeypatch.setattr(takeover, "warmup_takeover", unexpected)
        monkeypatch.setattr(takeover, "inspect_takeover_path", unexpected)
    audit = tmp_path / "preview.jsonl"
    app = create_app(mgr, auto_connect_on_startup=False, audit_log_path=audit, pairing_path=tmp_path / "pair.json")
    with TestClient(app) as api:
        mgr.connect("SIM_F", "SIM_L")
        res = api.post("/api/follower/pairing", json={"mac": "02:AB:CD:00:11:22", "confirmed": True})
        assert res.status_code == 200
        yield SimpleNamespace(mgr=mgr, api=api, page=mgr.open_page(PAGE), dev=mgr._follower_bus, audit=audit)


def listen(rig, **extra):
    response = rig.api.post(CONTROL, json=frame(rig, confirmed=True, action="listen", **extra))
    assert response.status_code == 200, response.text
    rig.dev.commands.clear()


def audit_entries(rig, endpoint):
    return [entry for entry in map(json.loads, rig.audit.read_text("utf-8").splitlines())
            if entry["endpoint"] == endpoint and entry["status"] == "rejected"]


def test_preview_refreshes_both_poses_without_motion_or_power_and_limits_audit_rate(rig):
    listen(rig)
    rig.dev.goal[2] = 1024
    req = frame(rig)
    for _ in range(3):
        result = rig.api.post(PREVIEW, json=req).json()
        assert result["ok"] is False and result["stage"] == "target"
        assert result["start"] == rig.dev.positions and result["target"] == rig.dev.goal
        assert result["session"] == req["session"] and result["target_mm"] == -9
    entries = audit_entries(rig, PREVIEW)
    assert len(entries) == 1 and entries[0]["payload"]["target"] == rig.dev.goal
    assert req["pulse_token"] not in rig.audit.read_text("utf-8")
    assert "session" not in entries[0]["payload"]
    rig.dev.positions[2], rig.dev.goal[2] = 1210, 1310
    current = rig.api.post(PREVIEW, json=frame(rig)).json()
    assert current["ok"] and current["start"][2] == 1210 and current["target"][2] == 1310
    assert current["sampled_at"] >= result["sampled_at"]
    assert rig.dev.commands.count(96) == rig.dev.commands.count(0xE6) == 4
    assert set(rig.dev.commands) == {0xE0, 96, 0xE6}
    assert not rig.dev.power and not rig.dev.written_goals


def test_preview_enforces_gap_and_no_client_injected_goal(rig):
    listen(rig)
    assert rig.api.post(PREVIEW, json=frame(rig, target=rig.dev.goal)).status_code == 422
    assert rig.api.post(PREVIEW, json=frame(rig, direct_follow=True)).status_code == 422
    assert not rig.mgr.get_snapshot()["firmware"]["direct_follow"]
    rig.dev.goal[3] += 513
    result = rig.api.post(PREVIEW, json=frame(rig)).json()
    assert result["stage"] == "limits" and "J4" in result["message"] and "512" in result["message"]
    assert result["target"] == rig.dev.goal and not result["ok"]
    rig.dev.goal[5] = 2834
    assert rig.api.post(PREVIEW, json=frame(rig)).status_code == 409
    assert not rig.dev.power and not rig.dev.written_goals


def test_immediate_follow_accepts_direct_flag_but_never_aligning():
    raw = bytes([1, 5, 0, 0, DIRECT_FOLLOW | 7, 2, 0, 0, 0, 0])
    board = BoardStatus.read(SimpleNamespace(v1_command=lambda *_: raw))
    assert board.samples_target and board.immediate_follow and not board.aligning
    raw = bytes([1, 5, 0, 0, DIRECT_FOLLOW | ALIGNING | 7, 2, 0, 0, 0, 0])
    with pytest.raises(RuntimeError, match="状态异常"):
        BoardStatus.read(SimpleNamespace(v1_command=lambda *_: raw))


@pytest.mark.parametrize("flags", [0, GRADUAL_SUPPORTED, DIRECT_FOLLOW, AUTONOMOUS_FOLLOW | DIRECT_FOLLOW])
def test_only_factory_based_radio_setup_extends_the_reply_timeout(monkeypatch, flags):
    device = NexArmMotorsBus("SIM_F")
    timeouts = {}

    def send(frame, *, expected_cmd, reply_timeout, strict):
        assert strict and frame[4] == expected_cmd
        timeouts[expected_cmd] = reply_timeout
        return expected_cmd, bytes([1, 1, 0, 0, flags | 1, 2, 0, 0, 0, 0])

    monkeypatch.setattr(device, "_send", send)
    for cmd, data in ((0xE0, b""), (0xE3, bytes.fromhex("020304050607")), (0xE1, b""), (0xE5, b"")):
        device.v1_command(cmd, data)
    assert timeouts[0xE0] == timeouts[0xE1] == timeouts[0xE5] == 0.08
    assert timeouts[0xE3] == (1.0 if flags & AUTONOMOUS_FOLLOW else 0.08)
    device.disconnect()
    with pytest.raises(RuntimeError, match="握手"):
        device.v1_command(0xE3, bytes.fromhex("020304050607"))


def test_oem_untouched_status_is_not_an_estop_acknowledgement():
    raw = bytes([1, 0, 0, 0, AUTONOMOUS_FOLLOW | DIRECT_FOLLOW | 1, 2, 1, 0, 0, 0])
    device = SimpleNamespace(v1_command=lambda *_: raw)
    assert BoardStatus.read(device).factory_control
    with pytest.raises(RuntimeError, match="急停未确认"):
        BoardStatus.read(device, 0xE1)


@pytest.mark.parametrize("rig", ["autonomous"], indirect=True)
def test_factory_control_never_issues_reads_or_writes_before_claim(rig, monkeypatch):
    def missed_query(cmd, data):
        assert cmd == 0xE0 and not data
        raise TimeoutError("no E0")

    assert rig.dev.commands == [0xE0]
    assert not rig.mgr.get_snapshot()["estop"] and rig.mgr.get_snapshot()["telemetry_stale"]
    for endpoint, payload in [
        ("/api/motion/read-position", {}), (POWER, frame(rig, enable=False)),
        (CONTROL, frame(rig, confirmed=True, action="pc")),
    ]:
        assert rig.api.post(endpoint, json=payload).status_code == 409
    with monkeypatch.context() as patch:
        patch.setattr(rig.dev, "v1_command", missed_query)
        rig.mgr._service_v1()
        assert "状态未更新" in rig.mgr.get_snapshot()["error"] and not rig.mgr.get_snapshot()["estop"]
    rig.mgr._v1.checked_at = 0
    rig.mgr._service_v1()
    assert not rig.mgr.get_snapshot()["error"]
    assert rig.dev.commands == [0xE0, 0xE0]
    assert rig.api.post("/api/shutdown").status_code == 200
    assert rig.dev.commands == [0xE0, 0xE0]


@pytest.mark.parametrize("rig", ["autonomous"], indirect=True)
def test_board_reboot_while_independent_returns_to_unclaimed_oem_control(rig):
    assert rig.api.post(CONTROL, json=frame(rig, confirmed=True, action="unlock")).status_code == 200
    listen(rig)
    assert rig.api.post(POWER, json=frame(rig, enable=True)).status_code == 200
    assert rig.api.post(CONTROL, json=frame(rig, confirmed=True, action="follow")).status_code == 200
    session = frame(rig)["session"]
    rig.mgr.close_page(rig.page)
    rig.dev.commands.clear()
    rig.mgr._v1.pulse_at -= 10
    rig.dev.board_mode, rig.dev.authorized = 0, False
    rig.mgr._service_v1()
    assert rig.dev.commands == [0xE0]
    snap = rig.mgr.get_snapshot()
    assert not snap["estop"] and snap["telemetry_stale"]
    assert snap["firmware"]["mode"] == "locked" and snap["firmware"]["session"] != session
    assert rig.api.post("/api/motion/read-position").status_code == 409
    assert rig.dev.commands == [0xE0] and not rig.dev.written_goals


@pytest.mark.parametrize("rig", ["direct", "immediate"], indirect=True)
def test_direct_mode_samples_new_endpoints_without_gap_or_geometry_checks(rig):
    listen(rig)
    assert rig.mgr.get_snapshot()["firmware"]["direct_follow"]
    rig.dev.goal = [3400, 1300, 1004, 2048, 3000, 1195]
    report = rig.api.post(PREVIEW, json=frame(rig)).json()
    assert report["direct_follow"] and report["stage"] == "direct" and report["ok"]
    assert report["start_mm"] is report["target_mm"] is None and not report["unfolding"]
    assert report["target"] == rig.dev.goal and report["start"] == rig.dev.positions
    assert not rig.dev.power and not rig.dev.confirmations and not rig.dev.written_goals
    assert rig.api.post(POWER, json=frame(rig, enable=True)).status_code == 200
    rig.dev.goal[2], rig.dev.positions[0] = 1018, 2000
    response = rig.api.post(CONTROL, json=frame(rig, confirmed=True, action="follow"))
    assert response.status_code == 200 and response.json()["firmware"]["mode"] == "following"
    assert rig.dev.power == [True] and not rig.dev.written_goals
    assert rig.dev.commands.count(0xE6) == 3
    assert rig.dev.confirmations == [struct.pack("<12h", *rig.dev.positions, *rig.dev.goal)]
    assert rig.api.post("/api/motion/estop").json()["firmware"]["mode"] == "locked"


@pytest.mark.parametrize("rig", ["direct", "immediate"], indirect=True)
@pytest.mark.parametrize("fault", ["radio", "position", "target", "capability"])
def test_direct_mode_rejects_invalid_or_stale_data_before_power(rig, fault):
    listen(rig)
    if fault == "radio":
        rig.dev.fresh = False
    elif fault == "position":
        rig.dev.positions[3] = 4095
    elif fault == "target":
        rig.dev.goal[5] = 2834
    else:
        rig.dev.direct = False
    assert rig.api.post(PREVIEW, json=frame(rig)).status_code == 409
    assert rig.api.post(POWER, json=frame(rig, enable=True)).status_code == 409
    assert not rig.dev.confirmations and not rig.dev.power and not rig.dev.written_goals


@pytest.mark.parametrize("rig", ["immediate"], indirect=True)
def test_immediate_follow_heartbeat_survives_a_radio_gap_and_failed_telemetry(rig, monkeypatch):
    listen(rig)
    assert rig.api.post(POWER, json=frame(rig, enable=True)).status_code == 200
    send = rig.dev.v1_command

    def wait_for_next_frame(cmd, data=b""):
        if cmd == 0xE4:
            rig.dev.fresh = False
        return send(cmd, data)

    monkeypatch.setattr(rig.dev, "v1_command", wait_for_next_frame)
    response = rig.api.post(CONTROL, json=frame(rig, confirmed=True, action="follow"))
    assert response.status_code == 200, response.text
    board = response.json()["firmware"]
    assert board["mode"] == "following" and board["direct_follow"] and not board["gradual_supported"]
    assert not board["aligning"] and not board["fresh"]
    assert len(rig.dev.confirmations) == 1 and len(rig.dev.confirmations[0]) == 24

    # Exercise the actual poll loop with bounded reads and no worker or serial hardware.
    def miss(retries=1):
        rig.dev.commands.append(96)
        raise TimeoutError("No position reply from NexArm v1")

    class PollTwice(Event):
        pauses = 0

        def wait(self, timeout=None):
            self.pauses += 1
            rig.mgr._v1.checked_at = 0  # advance the heartbeat deadline without sleeping
            if self.pauses == 2:
                self.set()
            return self.is_set()

    rig.dev.commands.clear()
    rig.mgr._v1.checked_at = 0
    with monkeypatch.context() as patch:
        patch.setattr(rig.dev, "read_positions", miss)
        patch.setattr(rig.mgr, "_shutdown_event", PollTwice())
        rig.mgr._poll_loop()
    assert rig.dev.commands == [0xE5, 96, 0xE5, 96] and not rig.mgr.get_snapshot()["estop"]
    rig.dev.fresh = True
    rig.mgr._v1.checked_at = 0
    rig.mgr._service_v1()
    resumed = rig.mgr.get_snapshot()["firmware"]
    assert resumed["mode"] == "following" and resumed["fresh"] and resumed["session"] == board["session"]
    assert set(rig.dev.commands) == {0xE5, 96} and len(rig.dev.confirmations) == 1
    assert rig.dev.power == [True] and not rig.dev.written_goals
    assert rig.api.post("/api/motion/estop").json()["firmware"]["mode"] == "locked"


@pytest.mark.parametrize("rig", ["direct", "immediate"], indirect=True)
def test_direct_handover_cannot_change_ramp_policy_in_a_live_session(rig):
    listen(rig)
    rig.dev.gradual = not rig.dev.gradual
    rig.mgr._service_v1()
    assert rig.mgr.get_snapshot()["estop"]
    assert not rig.dev.confirmations and not rig.dev.power


def test_old_session_cannot_switch_to_direct_mode_during_refresh(rig):
    listen(rig)
    rig.dev.direct = True
    rig.mgr._service_v1()
    assert rig.mgr.get_snapshot()["estop"]
    assert not rig.dev.confirmations and not rig.dev.power


def test_preview_rejects_foreign_page_stale_token_or_wrong_mode(rig):
    old = frame(rig)
    assert rig.api.post(PREVIEW, json=old).status_code == 409
    listen(rig)
    for body in (old, frame(rig, rig.mgr.open_page(OTHER)), frame(rig, handover_id=OP),
                 dict(frame(rig), pulse_token="invalid")):
        assert rig.api.post(PREVIEW, json=body).status_code == 409
    assert not rig.dev.commands
    rig.dev.fresh = False
    assert rig.api.post(PREVIEW, json=frame(rig)).status_code == 409
    assert rig.dev.commands == [0xE0]
    assert not rig.dev.power and not rig.dev.written_goals


def test_preview_handover_owner_can_resume_inspection_after_unarmed_cancellation(rig):
    listen(rig, handover_id=OP)
    manual, active = frame(rig), frame(rig, handover_id=OP)
    assert rig.api.post(PREVIEW, json=manual).status_code == 409
    assert rig.api.post(PREVIEW, json=active).json()["ok"]
    assert rig.api.post("/api/follower/cancel-handover", json=dict(page_id=PAGE, handover_id=OP)).json()["ok"]
    assert rig.api.post(PREVIEW, json=active).status_code == 409
    assert rig.api.post(PREVIEW, json=frame(rig)).json()["ok"]
    assert not rig.dev.power and not rig.dev.written_goals


@pytest.mark.parametrize("rig", [False], indirect=True)
def test_previous_firmware_has_no_preview_and_never_gets_an_e6(rig):
    listen(rig)
    assert rig.api.post(PREVIEW, json=frame(rig)).status_code == 409
    assert not rig.dev.commands and not rig.dev.power
    assert rig.api.post(POWER, json=frame(rig, enable=True)).status_code == 200
    assert rig.api.post(CONTROL, json=frame(rig, confirmed=True, action="follow")).status_code == 200
    assert 0xE6 not in rig.dev.commands and 0xE4 in rig.dev.commands


@pytest.mark.parametrize("failure", ["read", "target", "geometry", "calibration", "expired"])
def test_unavailable_samples_or_model_never_return_the_previous_approval(rig, monkeypatch, failure):
    listen(rig)
    assert rig.api.post(PREVIEW, json=frame(rig)).json()["ok"]
    req = frame(rig)
    if failure == "read":
        monkeypatch.setattr(rig.dev, "read_positions", lambda **kwargs: None)
    elif failure == "target":
        send = rig.dev.v1_command
        monkeypatch.setattr(rig.dev, "v1_command", lambda cmd, data=b"": b"short" if cmd == 0xE6 else send(cmd, data))
    elif failure == "expired":
        key, sent = rig.page.frames.pop()
        rig.page.frames.append((key, sent - 1.5))
    else:
        def unavailable(*args, **kwargs):
            if failure == "geometry":
                raise ValueError("无法加载接管碰撞模型")
            rig.mgr._calibration["zero_ticks"] = [2048] * 6
            return inspect(*args, **kwargs)

        monkeypatch.setattr(takeover, "inspect_takeover_path", unavailable)
    response = rig.api.post(PREVIEW, json=req)
    if failure == "geometry":
        assert response.status_code == 200 and not response.json()["ok"] and "模型" in response.json()["message"]
    else:
        assert response.status_code == 409
    assert not rig.dev.power and not rig.dev.written_goals and not rig.mgr.get_snapshot()["estop"]


@pytest.mark.parametrize("after_power", [True, False])
def test_real_takeover_never_reuses_a_preview_and_audits_the_rejected_pair(rig, after_power):
    listen(rig)
    assert rig.api.post(PREVIEW, json=frame(rig)).json()["ok"]
    if after_power:
        assert rig.api.post(POWER, json=frame(rig, enable=True)).status_code == 200
        assert rig.api.post(PREVIEW, json=frame(rig)).status_code == 409
    rig.dev.positions[0] += 4
    rig.dev.goal[2] = 1002
    url, payload = (CONTROL, dict(confirmed=True, action="follow")) if after_power else (POWER, dict(enable=True))
    assert rig.api.post(url, json=frame(rig, **payload)).status_code == 409
    assert rig.mgr.get_snapshot()["estop"]
    sample = audit_entries(rig, url)[0]["payload"]["preflight"]
    assert sample["start"] == rig.dev.positions and sample["target"] == rig.dev.goal and sample["stage"] == "target"
    assert rig.dev.commands.count(0xE6) == 2 + int(after_power)
    assert 0xE4 not in rig.dev.commands and not rig.dev.written_goals
    assert rig.dev.power == ([True] if after_power else [])


@pytest.mark.parametrize("change", ["estop", "socket", "radio"])
def test_stale_inspection_cannot_succeed_and_does_not_delay_estop(rig, monkeypatch, change):
    listen(rig)
    entered, release = Event(), Event()

    def delayed(*args, **kwargs):
        entered.set()
        assert release.wait(timeout=3)
        return inspect(*args, **kwargs)

    monkeypatch.setattr(takeover, "inspect_takeover_path", delayed)
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = pool.submit(rig.api.post, PREVIEW, json=frame(rig))
        try:
            assert entered.wait(timeout=2)
            assert rig.api.post(POWER, json=frame(rig, enable=True)).status_code == 409
            if change == "estop":
                assert pool.submit(rig.api.post, "/api/motion/estop").result(timeout=1).json()["estop"]
                assert rig.dev.commands[-1] == 0xE1
            elif change == "socket":
                rig.mgr.close_page(rig.page)
            else:
                rig.dev.fresh = False
        finally:
            release.set()
        assert pending.result(timeout=1).status_code == 409
        assert not rig.dev.power and not rig.dev.written_goals
