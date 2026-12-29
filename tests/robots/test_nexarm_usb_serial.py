"""Offline USB fault injection. All ports, video sources and firmware are simulated."""

from __future__ import annotations

import json
import threading
import time

import pytest

from tests.robots.test_nexarm_fast_joint import previews
from tests.robots.test_nexarm_pick_capture import paired_studio
from tests.robots.test_nexarm_studio_backend import _connect_pc, _make_manager

pytestmark = pytest.mark.dataset


def test_usb_diagnostics_is_cached_and_locked_unplug_never_writes(tmp_path, monkeypatch):
    mgr, buses = _make_manager(tmp_path)
    monkeypatch.setattr(mgr, "start_background_poll", lambda: None)
    assert mgr.usb_diagnostics()["follower"]["age_ms"] is None
    mgr.connect("SIM_F", "SIM_L", connect_leader=True)
    dev = buses["SIM_F"]
    mgr.estop()
    commands = list(dev.commands)
    assert commands[-1] == 0xE1
    status = mgr.usb_diagnostics()
    assert status["leader"]["state"] == status["follower"]["state"] == "online"
    assert status["follower"]["port"] == "SIM_F"
    assert "challenge" not in json.dumps(status)
    mgr._follower_health.last_reply -= 5
    mgr._service_v1()
    assert mgr.usb_diagnostics()["follower"]["state"] == "unknown"
    assert mgr.usb_diagnostics()["follower"]["age_ms"] >= 5000
    # Simulate a driver whose is_open flag remains true on USB removal.
    def invalid_queue(self):
        raise OSError("USB handle removed")

    monkeypatch.setattr(type(dev), "has_pending_input", property(invalid_queue), raising=False)
    mgr._follower_health.last_passive_check = 0
    for _ in range(10):
        mgr.usb_diagnostics()
    assert dev.connected
    mgr._service_v1()
    mgr._service_v1()
    snap = mgr.get_snapshot()
    assert snap["estop"] and snap["firmware"] is None and not snap["follower_connected"]
    assert dev.commands == commands and not dev.connected
    assert mgr.usb_diagnostics()["follower"]["disconnects"] == 1
    with pytest.raises(RuntimeError, match="急停"):
        mgr.connect("SIM_F")
    reset = mgr.reset_estop()
    assert not reset["leader_connected"] and not buses["SIM_L"].connected
    assert reset["state"] == "DISCONNECTED" and dev.commands == commands
    mgr.begin_port_probe()
    mgr.shutdown()


def test_stop_timeout_does_not_invent_usb_disconnect_or_replay_control(tmp_path, monkeypatch):
    mgr, buses = _make_manager(tmp_path)
    monkeypatch.setattr(mgr, "start_background_poll", lambda: None)
    _connect_pc(mgr)
    follower = buses["SIM_F"]
    send = follower.v1_command

    def lost_reply(cmd, data=b""):
        send(cmd, data)
        raise TimeoutError("No valid NexArm v1 reply")

    with monkeypatch.context() as patch:
        patch.setattr(follower, "v1_command", lost_reply)
        snap = mgr.estop()
        assert snap["estop"] and snap["firmware"]["mode"] == "unknown"
        row = mgr.usb_diagnostics()["follower"]
        assert row["connected"] and row["state"] == "stale" and row["disconnects"] == 0
    commands = list(follower.commands)
    mgr._service_v1()
    assert follower.commands == commands
    assert mgr.estop()["firmware"]["mode"] == "locked"
    assert mgr.usb_diagnostics()["follower"]["state"] == "online"
    assert follower.commands == [*commands, 0xE1] and not follower.written_goals
    mgr.shutdown()


def test_idle_leader_timeout_does_not_block_follower_stop_or_keep_stale_positions(tmp_path, monkeypatch):
    mgr, buses = _make_manager(tmp_path)
    seen, resume = threading.Event(), threading.Event()
    try:
        _connect_pc(mgr, connect_leader=True)
        leader, follower = buses["SIM_L"], buses["SIM_F"]

        def delayed_read(*args):
            seen.set()
            assert resume.wait(2)
            raise OSError("leader unplugged")

        monkeypatch.setattr(leader, "read_positions", delayed_read)
        assert seen.wait(1)
        assert mgr._serial_lock.acquire(timeout=0.2)
        mgr._serial_lock.release()
        mgr.estop()
        assert follower.commands[-1] == 0xE1 and not resume.is_set()
        resume.set()
        deadline = time.monotonic() + 1
        while leader.connected:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        snap = mgr.get_snapshot()
        assert not snap["leader_connected"] and snap["leader_ticks"] is snap["leader_mapped"] is None
        assert mgr._leader_bus is None and snap["follower_connected"]
        report = mgr.usb_diagnostics()
        assert report["leader"]["state"] == "offline" and report["leader"]["disconnects"] == 1
        assert report["follower"]["state"] == "online"
    finally:
        resume.set()
        mgr.shutdown()


@pytest.mark.parametrize("fast", [True, False])
def test_leader_loss_aborts_smooth_alignment_before_next_goal(monkeypatch, tmp_path, fast):
    with paired_studio(monkeypatch, tmp_path, fast=fast) as p:
        read = p.leader.read_positions

        def read_during_alignment(*args, **kwargs):
            if len(p.cmd97_events) >= 3:
                raise OSError("USB leader missing")
            return read(*args, **kwargs)

        monkeypatch.setattr(p.leader, "read_positions", read_during_alignment)
        assert p.start(**({} if fast else {"follow_only": True})).status_code == 200
        p.wait("error", timeout=6)
        assert len(p.cmd97_events) == 3
        assert p.mgr.get_snapshot()["estop"] and 0xE1 in p.sim.history
        assert p.mgr.usb_diagnostics()["leader"]["disconnects"] == 1
        assert 97 not in p.sim.history[p.sim.history.index(0xE1) + 1:]
        assert not p.leader.connected


def test_powered_hub_removed_during_fast_follow_does_not_resume_on_return(monkeypatch, tmp_path):
    """Direct global camera, wrist and two serial ports on the same failed USB hub."""
    with paired_studio(monkeypatch, tmp_path, fast=True) as p, previews(p, monkeypatch) as feed:
        assert p.start().status_code == 200
        p.wait("recording")
        failed = threading.Event()
        leader_read, sim_write = p.leader.read_positions, p.sim.write

        def disconnected_leader(*args):
            if failed.is_set():
                raise OSError("hub removed")
            return leader_read(*args)

        def disconnected_follower(data):
            if failed.is_set():
                raise OSError("hub removed")
            return sim_write(data)

        monkeypatch.setattr(p.leader, "read_positions", disconnected_leader)
        monkeypatch.setattr(p.sim, "write", disconnected_follower)
        feed.fault = "wrist_out"
        failed.set()
        p.wait("error", timeout=5)
        snap = p.mgr.get_snapshot()
        assert snap["estop"] and not snap["follower_connected"] and not snap["leader_connected"]
        assert snap["firmware"] is None and not p.leader.connected
        report = p.mgr.usb_diagnostics()
        assert all(info["state"] == "offline" for info in report.values())
        assert report["follower"]["disconnects"] == 1
        assert report["follower"]["error"]
        before = len(p.cmd97_events), len(p.sim.opened), p.sim.history.count(98)
        failed.clear()
        feed.fault = ""
        time.sleep(0.25)
        assert before == (len(p.cmd97_events), len(p.sim.opened), p.sim.history.count(98))
        assert p.mgr.get_snapshot()["estop"]
