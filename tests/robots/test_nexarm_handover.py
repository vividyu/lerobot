"""Offline tests for a single confirmed, page-bound control handover."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from tests.robots.test_nexarm_studio_backend import _make_manager

from backend.follower_v1 import UI_TIMEOUT
from backend.server import ExternalJobManager, LogHub, PhotoService, create_app

PAIR = "/api/follower/pairing"
CONTROL = "/api/follower/control"
CANCEL = "/api/follower/cancel-handover"
POWER = "/api/motion/torque"
PAGE, OTHER = "1" * 32, "2" * 32
OP, BACK = "a" * 32, "b" * 32
MAC = "02:AB:CD:00:11:22"


@pytest.fixture
def rig(tmp_path, monkeypatch):
    mgr, buses = _make_manager(tmp_path)
    monkeypatch.setattr(mgr, "start_background_poll", lambda: None)
    path = tmp_path / "private" / "pair.json"
    photos = PhotoService(mgr, LogHub())
    monkeypatch.setattr("backend.server.PhotoService", lambda *_: photos)
    app = create_app(mgr, pairing_path=path, auto_connect_on_startup=False, audit_log_path=None)
    with TestClient(app) as api:
        mgr.connect("SIM_F", "SIM_L")
        page = mgr.open_page(PAGE)
        dev = buses["SIM_F"]
        original = dev.set_torque
        power = []

        def torque(enable):
            power.append(enable)
            original(enable)

        monkeypatch.setattr(dev, "set_torque", torque)
        yield SimpleNamespace(mgr=mgr, dev=dev, api=api, path=path, page=page, power=power, photos=photos)


def request(rig, operation=OP):
    snap = rig.mgr.get_snapshot(rig.page)
    return dict(
        session=snap["firmware"]["session"], pulse_token=snap["pulse_token"],
        page_id=PAGE, handover_id=operation,
    )


def mode(rig, action, operation=OP, **options):
    return rig.api.post(CONTROL, json=dict(request(rig, operation), confirmed=True, action=action, **options))


def listen(rig):
    assert rig.api.post(PAIR, json={"mac": MAC, "confirmed": True}).status_code == 200
    result = mode(rig, "listen")
    assert result.status_code == 200, result.text
    assert result.json()["firmware"]["mode"] == "listening" and result.json()["handover_pending"]


def power(rig, operation=OP):
    response = rig.api.post(POWER, json=dict(request(rig, operation), enable=True))
    assert response.status_code == 200, response.text
    assert response.json()["firmware"]["authorized"]
    return response.json()


def wait_stopped(rig, expected="locked"):
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        snap = rig.mgr.get_snapshot()
        if snap["firmware"]["mode"] == expected and not rig.mgr._stops_pending:
            assert snap["estop"] and not snap["handover_pending"] and snap["error"]
            return
        time.sleep(0.005)
    pytest.fail("stop did not complete")


def test_pairing_is_explicit_validated_atomic_and_persistent(rig, monkeypatch):
    before = rig.dev.commands.copy()
    assert rig.api.get(PAIR).json() == {"mac": ""}
    assert rig.api.post(PAIR, json={"mac": MAC}).status_code == 409
    assert rig.api.post(PAIR, json={"mac": MAC, "confirmed": 1}).status_code == 422
    assert rig.api.post(PAIR, json={"mac": "02abcd001122", "confirmed": True}).json() == {"mac": MAC}
    for invalid in ("", "000000000000", "01:02:03:04:05:06", "FF:FF:FF:FF:FF:FF", "xyz"):
        assert rig.api.post(PAIR, json={"mac": invalid, "confirmed": True}).status_code == 400

    def denied(*args):
        raise PermissionError("read only")

    monkeypatch.setattr(Path, "replace", denied)
    assert rig.api.post(PAIR, json={"mac": "020000000033", "confirmed": True}).status_code == 409
    assert list(rig.path.parent.iterdir()) == [rig.path]
    app = create_app(rig.mgr, pairing_path=rig.path, auto_connect_on_startup=False, audit_log_path=None)
    with TestClient(app) as fresh:
        assert fresh.get(PAIR).json() == {"mac": MAC}
        assert rig.dev.commands == before and not rig.power


def test_switching_usb_ports_does_not_rebind_leader(rig, monkeypatch):
    assert rig.api.post(PAIR, json={"mac": MAC, "confirmed": True}).status_code == 200
    peer = rig.path.read_bytes()
    original = request(rig)
    assert rig.api.post("/api/disconnect").json()["estop"]
    assert rig.api.post("/api/connect", json={"follower_port": "SIM_F2"}).status_code == 409
    assert rig.api.post("/api/motion/reset-estop").json()["state"] == "DISCONNECTED"
    rig.mgr.update_ports(follower_port="SIM_F2", leader_port="SIM_L2")
    snap = rig.api.post("/api/connect", json={"follower_port": "SIM_F2", "leader_port": "SIM_L2"}).json()
    assert snap["follower_port"] == "SIM_F2" and snap["leader_port"] == "SIM_L2"
    assert rig.api.get(PAIR).json() == {"mac": MAC}
    assert rig.api.post(CONTROL, json=dict(original, confirmed=True, action="listen")).status_code == 409
    device = rig.mgr._follower_bus
    addresses = []
    exchange = device.v1_command

    def capture(cmd, data):
        if cmd == 0xE3:
            addresses.append(data.hex(":").upper())
        return exchange(cmd, data)

    monkeypatch.setattr(device, "v1_command", capture)
    assert mode(rig, "listen", BACK).status_code == 200
    assert addresses == [MAC] and rig.path.read_bytes() == peer
    assert not device.authorized and not device.written_goals
    assert rig.api.post(CANCEL, json=dict(page_id=PAGE, handover_id=BACK)).json()["ok"]


def test_no_guessing_mac_or_reusing_cancelled_start(rig):
    assert mode(rig, "listen").status_code == 409
    assert rig.api.post(PAIR, json={"mac": MAC, "confirmed": True}).status_code == 200
    assert mode(rig, "listen", mac="021122334455").status_code == 409
    assert rig.api.post(CANCEL, json=dict(page_id=PAGE, handover_id=OP)).json()["ok"]
    assert mode(rig, "listen").status_code == 409
    rig.path.write_text("not json")
    assert mode(rig, "listen", BACK).status_code == 409
    assert rig.dev.commands == [0xE0]


def test_legacy_listen_accepts_an_explicit_address_but_cannot_override_pairing(rig):
    legacy = dict(action="listen", confirmed=True, mac=MAC, session=request(rig)["session"])
    assert rig.api.post(CONTROL, json=dict(legacy, page_id=PAGE)).status_code == 409
    assert rig.api.post(CONTROL, json=legacy).status_code == 200
    assert mode(rig, "idle", None).status_code == 200
    assert rig.api.post(PAIR, json={"mac": MAC, "confirmed": True}).status_code == 200
    legacy["session"] = request(rig)["session"]
    for page in (None, PAGE, OTHER):
        wrong = dict(legacy, mac="021122334455", page_id=page)
        assert rig.api.post(CONTROL, json=wrong).status_code == 409
    assert rig.dev.commands.count(0xE3) == 1
    assert rig.api.post(CONTROL, json=dict(legacy, mac="02abcd001122")).status_code == 200


@pytest.mark.parametrize("wireless", [False, True])
def test_only_owner_can_change_control_but_any_page_can_stop_then_release_locked(rig, wireless):
    if wireless:
        listen(rig)
        power(rig)
        assert mode(rig, "follow").status_code == 200
    else:
        assert rig.api.post(PAIR, json={"mac": MAC, "confirmed": True}).status_code == 200
        assert mode(rig, "pc", None).status_code == 200
        power(rig, None)
    before = rig.dev.commands.copy()
    for page in (None, OTHER):
        common = dict(session=request(rig)["session"], page_id=page)
        headers = {"X-NexArm-Page": page} if page else {}
        for action in ("idle", "pc", "listen"):
            req = dict(common, action=action, confirmed=True, mac=MAC)
            assert rig.api.post(CONTROL, json=req).status_code == 409
        assert rig.api.post(POWER, json=dict(common, enable=False)).status_code == 409
        assert rig.api.post("/api/disconnect", headers=headers).status_code == 409
        assert rig.api.post("/api/motion/read-position", headers=headers).status_code == 200
    assert rig.dev.commands == before and rig.power == [True]
    stop = rig.api.post("/api/motion/estop", headers=headers).json()["firmware"]
    assert stop["mode"] == "locked"
    release = rig.api.post(POWER, json=dict(enable=False, session=stop["session"], page_id=OTHER))
    assert release.json()["estop"] and rig.power == [True, False]


def test_original_pose_error_survives_stop_confirmation_and_locked_read(rig, monkeypatch):
    listen(rig)
    power(rig)
    real = rig.dev.v1_command
    verifying = False

    def mismatch(cmd, data):
        nonlocal verifying
        if cmd == 0xE4:
            verifying = True
            return bytes([1, 4, 10, 0, 7, 2, 0, 0, 0, 0])
        if cmd == 0xE0 and verifying:
            verifying = False
            return bytes([1, 0, 0, 4, 1, 2, 1, 0, 0, 0])
        return real(cmd, data)

    monkeypatch.setattr(rig.dev, "v1_command", mismatch)
    result = mode(rig, "follow")
    assert result.status_code == 409 and "姿态偏差过大" in result.json()["detail"]
    wait_stopped(rig)
    assert rig.mgr.get_snapshot()["firmware"]["fault"] == 8
    assert "姿态偏差过大" in rig.api.post("/api/motion/read-position").json()["error"]
    assert "姿态偏差过大" in rig.api.post("/api/motion/estop").json()["error"]


def test_one_sequence_each_way_no_replayed_writes(rig):
    assert rig.api.post(PAIR, json={"mac": MAC, "confirmed": True}).status_code == 200
    assert mode(rig, "pc", None).status_code == 200
    power(rig, None)
    rig.dev.commands.clear()
    rig.power.clear()
    assert rig.api.post(PAIR, json={"mac": MAC, "confirmed": True}).status_code == 409
    assert mode(rig, "listen").status_code == 200
    stale = dict(request(rig), enable=True)
    assert power(rig)["handover_pending"]
    assert rig.api.post(POWER, json=stale).status_code == 409
    follow = dict(request(rig), confirmed=True, action="follow")
    assert rig.api.post(CONTROL, json=follow).json()["firmware"]["mode"] == "following"
    assert rig.api.post(CONTROL, json=follow).status_code == 409
    assert not rig.mgr.get_snapshot()["handover_pending"]
    switched = mode(rig, "pc", BACK).json()
    assert not switched["firmware"]["authorized"] and switched["handover_pending"]
    assert rig.api.post("/api/motion/read-position").json()["follower_ticks"] == rig.dev.positions
    assert not power(rig, BACK)["handover_pending"]
    assert mode(rig, "listen", OP).status_code == 409
    assert [c for c in rig.dev.commands if c != 0xE0] == [0xE3, 0xE4, 68]
    assert rig.power == [True, True] and not rig.dev.written_goals


@pytest.mark.parametrize("state", ["planning", "executing", "busy_lock"])
def test_never_change_modes_during_photo_tasks_or_queue_behind_their_lock(rig, state):
    assert rig.api.post(PAIR, json={"mac": MAC, "confirmed": True}).status_code == 200
    photos = rig.photos
    photos.pose_path.write_text('{"ticks":[978,3100,1060,2048,2048,2600]}')
    pose = photos.pose_path.read_bytes()
    photos.plan = {"state": state if state != "busy_lock" else "ready", "plan_id": "test-plan"}
    photos.frames = [rig.dev.positions.copy()]
    original = photos.plan.copy()
    before = rig.dev.commands.copy()
    with ThreadPoolExecutor(1) as pool:
        if state == "busy_lock":
            with photos.lock:
                rejected = pool.submit(mode, rig, "listen").result(timeout=1)
        else:
            rejected = mode(rig, "listen")
    assert rejected.status_code == 409
    assert rig.dev.commands == before and not rig.mgr.get_snapshot()["handover_pending"]
    assert photos.plan == original and photos.frames and photos.pose_path.read_bytes() == pose
    photos.plan["state"] = "ready"
    assert mode(rig, "listen", BACK).status_code == 200
    assert not photos.plan and not photos.frames and photos.pose_path.read_bytes() == pose


@pytest.mark.parametrize("state", ["TRAJ_PLAYBACK", "JOG_CONTROL", "TELEOP_RECORD"])
def test_motion_or_recording_rejects_handover_before_the_worker_exits(rig, state):
    assert rig.api.post(PAIR, json={"mac": MAC, "confirmed": True}).status_code == 200
    assert mode(rig, "pc", None).status_code == 200
    power(rig, None)
    before = rig.dev.commands.copy()
    entered, resume = Event(), Event()

    def motion():
        with rig.mgr._serial_lock:
            entered.set()
            resume.wait(3)

    rig.mgr._launch_motion(state, "test", motion)
    try:
        assert entered.wait(1)
        with ThreadPoolExecutor(1) as pool:
            assert pool.submit(mode, rig, "listen").result(timeout=1).status_code == 409
    finally:
        resume.set()
        rig.mgr._motion_thread.join(timeout=2)
    assert rig.dev.commands == before and not rig.mgr.get_snapshot()["handover_pending"]


def test_running_external_job_prevents_handover(rig, monkeypatch):
    assert rig.api.post(PAIR, json={"mac": MAC, "confirmed": True}).status_code == 200
    with monkeypatch.context() as patch:
        patch.setattr(ExternalJobManager, "status", lambda self: {"running": True})
        assert mode(rig, "listen").status_code == 409
    assert rig.dev.commands == [0xE0] and not rig.mgr.get_snapshot()["handover_pending"]


def test_telemetry_frames_must_match_each_new_session(rig):
    assert rig.api.post(PAIR, json={"mac": MAC, "confirmed": True}).status_code == 200
    with rig.api.websocket_connect(f"/ws/telemetry?page_id={PAGE}") as socket:
        first = socket.receive_json()
        start = dict(session=first["firmware"]["session"], handover_id=OP, page_id=PAGE)
        unconfirmed = dict(start, action="listen", confirmed=True)
        assert rig.api.post(CONTROL, json=unconfirmed).status_code == 409
        first_token = first["pulse_token"]
        result = rig.api.post(CONTROL, json=dict(unconfirmed, pulse_token=first_token))
        assert result.status_code == 200
        active = result.json()["firmware"]["session"]
        assert active != start["session"]
        delayed = dict(start, enable=True, session=active, pulse_token=first_token)
        assert rig.api.post(POWER, json=delayed).status_code == 409
        assert not rig.power and not rig.mgr.get_snapshot()["handover_pending"]


def test_power_replay_cannot_restart_an_expired_approval(rig):
    listen(rig)
    body = request(rig)
    rig.mgr._v1.pulse_at -= UI_TIMEOUT
    rig.mgr._handover.started -= UI_TIMEOUT
    assert not rig.api.post("/api/follower/pulse", json=body).json()["ok"]
    assert rig.api.post(POWER, json=dict(body, enable=True)).status_code == 409
    assert not rig.power and not rig.mgr.get_snapshot()["handover_pending"]


def test_owner_retains_exclusive_control_between_requests(rig):
    listen(rig)
    before = rig.dev.commands.copy()
    body = request(rig)
    assert rig.api.post("/api/follower/pulse", json=body).json()["ok"]
    other_page = rig.mgr.open_page(OTHER)
    assert not rig.mgr.get_snapshot(other_page)["pulse_owner"]
    assert rig.api.post(POWER, json={"session": body["session"], "enable": True}).status_code == 409
    assert rig.api.post(POWER, json=dict(body, page_id=OTHER, enable=True)).status_code == 409
    assert rig.api.post(CANCEL, json=dict(page_id=OTHER, handover_id=OP)).status_code == 409
    assert mode(rig, "idle", None).status_code == 409
    for endpoint in [PAIR, "/api/disconnect", "/api/motion/jog", "/api/jobs/start", "/api/config/hardware"]:
        assert rig.api.post(endpoint, json={}).status_code == 409
    assert rig.mgr.get_snapshot()["handover_pending"]
    assert rig.dev.commands == before and not rig.power
    assert rig.api.post(CANCEL, json=dict(page_id=PAGE, handover_id=OP)).json()["ok"]
    assert rig.api.post(POWER, json=dict(body, enable=True)).status_code == 409
    assert not rig.mgr.get_snapshot()["handover_pending"] and not rig.power
    assert mode(rig, "pc", None).status_code == 200


@pytest.mark.parametrize("failure", ["timeout", "closed", "replaced", "stale_page"])
def test_unpowered_listener_never_resumes_after_interruption(rig, failure, monkeypatch):
    if failure == "timeout":
        monkeypatch.setattr("backend.bus_manager.HANDOVER_TIMEOUT", 0.15)
    listen(rig)
    delayed = dict(request(rig), enable=True)
    if failure == "timeout":
        rig.mgr._handover.timer.join(timeout=1)
    elif failure == "closed":
        rig.mgr.close_page(rig.page)
    elif failure == "replaced":
        rig.mgr.open_page(PAGE)
    else:
        rig.mgr._v1.pulse_at -= UI_TIMEOUT
        rig.mgr._handover.started -= UI_TIMEOUT
        rig.mgr._service_v1()
    assert not rig.mgr.get_snapshot()["handover_pending"]
    assert rig.api.post(POWER, json=delayed).status_code == 409
    assert rig.dev.board_mode == 3 and not rig.power and 0xE4 not in rig.dev.commands


@pytest.mark.parametrize("failure", ["cancel", "closed", "invalid_token", "missing_stop_ack", "timeout"])
def test_interrupted_powered_listener_latches_and_cannot_follow(rig, failure, monkeypatch):
    listen(rig)
    power(rig)
    delayed = dict(request(rig), action="follow", confirmed=True)
    if failure == "closed":
        rig.mgr.close_page(rig.page)
    elif failure == "invalid_token":
        assert rig.api.post(CONTROL, json=dict(delayed, pulse_token="expired")).status_code == 409
    elif failure == "timeout":
        rig.mgr._expire_handover(rig.mgr._handover)
    else:
        if failure == "missing_stop_ack":
            monkeypatch.setattr(rig.dev, "v1_command", lambda *args: b"")
        assert rig.api.post(CANCEL, json=dict(page_id=PAGE, handover_id=OP)).json()["ok"]
    wait_stopped(rig, "unknown" if failure == "missing_stop_ack" else "locked")
    assert rig.api.post(CONTROL, json=delayed).status_code == 409
    assert rig.power == [True] and 0xE4 not in rig.dev.commands


@pytest.mark.parametrize("stage", [0xE3, 0xE4])
def test_cancellation_preempts_inflight_exchange_without_waiting_for_serial(rig, monkeypatch, stage):
    assert rig.api.post(PAIR, json={"mac": MAC, "confirmed": True}).status_code == 200
    if stage == 0xE4:
        listen(rig)
        power(rig)
    original = rig.dev.v1_command
    entered, resume = Event(), Event()

    def pause(cmd, data):
        result = original(cmd, data)
        if cmd == stage:
            entered.set()
            assert resume.wait(3)
        return result

    monkeypatch.setattr(rig.dev, "v1_command", pause)
    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(mode, rig, "listen" if stage == 0xE3 else "follow")
        try:
            assert entered.wait(2)
            assert rig.api.post(CANCEL, json=dict(page_id=PAGE, handover_id=OP)).json()["ok"]
            assert rig.mgr.get_snapshot()["estop"]
        finally:
            resume.set()
        assert pending.result(timeout=2).status_code == 409
    wait_stopped(rig)
    assert rig.dev.commands[-1] == 0xE1 and rig.dev.commands.count(stage) == 1
    assert not rig.dev.written_goals


@pytest.mark.parametrize("stage", ["wireless_power", "return_read", "return_power"])
def test_estop_while_reading_before_power_prevents_torque_write(rig, monkeypatch, stage):
    listen(rig)
    returning = stage.startswith("return_")
    if returning:
        power(rig)
        assert mode(rig, "follow").status_code == 200
        assert mode(rig, "pc", BACK).status_code == 200
        rig.power.clear()
    entered, resume = Event(), Event()

    def delayed_read(retries):
        entered.set()
        assert resume.wait(3)
        return rig.dev.positions.copy()

    monkeypatch.setattr(rig.dev, "read_positions", delayed_read)
    with ThreadPoolExecutor(2) as pool:
        req = dict(request(rig, BACK if returning else OP), enable=True)
        if stage == "return_read":
            pending = pool.submit(rig.api.post, "/api/motion/read-position")
        else:
            pending = pool.submit(rig.api.post, POWER, json=req)
        try:
            assert entered.wait(2)
            stop = pool.submit(rig.api.post, "/api/motion/estop")
            assert rig.mgr._estop_requested.wait(2)
        finally:
            resume.set()
        assert pending.result(timeout=2).status_code == 409
        assert stop.result(timeout=2).json()["firmware"]["mode"] == "locked"
    assert rig.api.post(POWER, json=req).status_code == 409
    assert not rig.power and not rig.dev.written_goals and rig.dev.commands[-1] == 0xE1


@pytest.mark.parametrize("stage", ["power", "follow"])
def test_lost_ack_stops_instead_of_retrying(rig, monkeypatch, stage):
    listen(rig)
    if stage == "follow":
        power(rig)
    real = rig.dev.v1_command

    def lost_ack(cmd, data):
        result = real(cmd, data)
        if (stage == "power" and cmd == 0xE0 and rig.dev.authorized) or cmd == 0xE4:
            raise TimeoutError("missing reply")
        return result

    monkeypatch.setattr(rig.dev, "v1_command", lost_ack)
    if stage == "power":
        result = rig.api.post(POWER, json=dict(request(rig), enable=True))
    else:
        result = mode(rig, "follow")
    assert result.status_code == 409
    wait_stopped(rig)
    assert "missing reply" in rig.mgr.get_snapshot()["error"]
    assert rig.power == [True] and rig.dev.commands.count(0xE4) == int(stage == "follow")
    assert rig.dev.commands[-1] == 0xE1
