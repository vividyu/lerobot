"""Offline Studio handover tests. Only temporary server scripts and loopback ports."""

from __future__ import annotations

import os
import re
import shutil
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import psutil
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "studio")]

import nexarm  # noqa: E402
from studio.backend import instance  # noqa: E402


# An older gateway has no /api/instance. Close the listener before releasing the
# simulated serial device so that merely waiting for a free TCP port would fail.
FAKE_SERVER = """
import json, os, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

folder = Path(__file__).parent
mode = sys.argv[1] if len(sys.argv) == 2 else 'replacement'
def record(event):
    with (folder / 'events').open('a') as f:
        print(event, file=f)

class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    def reply(self, status, payload):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)
    def do_GET(self):
        if self.path == '/api/instance' and mode in ('new', 'replacement'):
            self.reply(200, {'app': 'NexArm Industrial Studio', 'pid': os.getpid()})
            if mode == 'replacement':
                self.server.done = True
        elif self.path == '/openapi.json':
            title = 'Other service' if mode == 'other' else 'NexArm Industrial Studio'
            self.reply(200, {'info': {'title': title}, 'paths': {
                '/api/shutdown': {'post': {}}, '/api/motion/estop': {'post': {}},
                '/api/telemetry': {'get': {}}}})
        else:
            self.reply(404, {})
    def do_POST(self):
        record(self.path)
        self.reply(200, {'status': 'shutting_down'})
        self.server.done = True

port = int(sys.argv[sys.argv.index('--port') + 1]) if '--port' in sys.argv else 0
with HTTPServer(('127.0.0.1', port), Handler) as server:
    record(mode)
    (folder / 'port').write_text(str(server.server_port))
    server.done = False
    server.timeout = .2
    deadline = time.monotonic() + 10
    while not server.done and time.monotonic() < deadline:
        server.handle_request()
time.sleep(.25)
record('released')
"""


@contextmanager
def fake_gateway(root, mode):
    folder = root / "studio" / "backend"
    folder.mkdir(parents=True)
    script = folder / "server.py"
    script.write_text(FAKE_SERVER)
    shutil.copyfile(instance.__file__, folder / "instance.py")
    flags = ["-B", "-u", "-X", "utf8"] if mode == "legacy" else []
    proc = subprocess.Popen([sys.executable, *flags, str(script), mode])
    try:
        deadline = time.monotonic() + 5
        while not (folder / "port").exists() or not (folder / "port").stat().st_size:
            assert proc.poll() is None and time.monotonic() < deadline
            time.sleep(.02)
        port = int((folder / "port").read_text())
        assert port not in (8765, 18765)
        yield proc, port, folder / "events"
    finally:
        if proc.poll() is None:
            proc.terminate()
        proc.wait(timeout=5)


@pytest.mark.parametrize("mode", ["legacy", "new"])
def test_relaunch_waits_for_old_gateway_and_ignores_other_checkout(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(nexarm, "FINSH_ROOT", tmp_path)
    probe = SimpleNamespace(python_exe=Path(sys.executable), env_name="test")
    with fake_gateway(tmp_path / "other", "new") as (other, _, unrelated):
        with fake_gateway(tmp_path, mode) as (proc, old_port, events):
            # Test explicit port reuse and detection of an old instance on a different port.
            requested = old_port if mode == "new" else 0
            assert nexarm.launch_studio(probe, port=requested, open_browser=False) == 0
            assert proc.wait(timeout=1) == 0
            assert events.read_text().splitlines() == [
                mode, "/api/shutdown", "released", "replacement", "released",
            ]
            assert other.poll() is None and unrelated.read_text().splitlines() == ["new"]


@pytest.mark.parametrize("mode", ["other", "new"])
def test_wrong_identity_never_receives_shutdown(tmp_path, mode):
    with fake_gateway(tmp_path, mode) as (proc, port, events):
        assert not instance.contact_gateway(port, proc.pid + 1, shutdown=True, legacy=True)
        assert events.read_text().splitlines() == [mode]


@pytest.mark.parametrize("lock", ["startup", "running"])
def test_lock_excludes_concurrent_start_and_allows_reuse(tmp_path, lock):
    with instance.gateway_lock(tmp_path, lock):
        with pytest.raises(RuntimeError, match="重复启动"), instance.gateway_lock(tmp_path, lock):
            pytest.fail("second process acquired the same lock")
    with instance.gateway_lock(tmp_path, lock):
        pass


def test_refused_or_slow_shutdown_blocks_replacement(monkeypatch, tmp_path):
    proc = Mock(pid=123)
    proc.wait.side_effect = psutil.TimeoutExpired(0.01)
    monkeypatch.setattr(instance, "previous_gateways", lambda _: [(proc, [12345])])
    monkeypatch.setattr(instance, "contact_gateway", lambda *a, **kw: True)
    with pytest.raises(RuntimeError, match="退出超时"):
        instance.retire_previous(tmp_path / "server.py", 0, timeout=0.01)
    proc.terminate.assert_not_called()
    proc.kill.assert_not_called()


def test_interrupted_startup_waits_for_child_to_listen(monkeypatch):
    proc = Mock(pid=456)
    proc.poll.return_value = None
    proc.wait.side_effect = [subprocess.TimeoutExpired("startup", .25)] * 2 + [0]
    request = Mock(side_effect=[False, True])
    monkeypatch.setattr(instance, "contact_gateway", request)
    assert nexarm._stop_studio_child(proc, 12345) == 0
    assert request.call_count == 2
    request.assert_called_with(12345, 456, shutdown=True)


def test_failed_handover_cannot_start_another_gateway(tmp_path, monkeypatch):
    monkeypatch.setattr(nexarm, "FINSH_ROOT", tmp_path)
    script = tmp_path / "studio" / "backend" / "server.py"
    script.parent.mkdir(parents=True)
    script.touch()
    monkeypatch.setattr(subprocess, "run", Mock(return_value=SimpleNamespace(returncode=1)))
    monkeypatch.setattr(subprocess, "Popen", Mock(side_effect=AssertionError("unexpected launch")))
    probe = SimpleNamespace(python_exe=Path(sys.executable), env_name="test")
    assert nexarm.launch_studio(probe, open_browser=False) == 1


def test_unavailable_explicit_port_leaves_gateway_running(tmp_path, monkeypatch):
    monkeypatch.setattr(nexarm, "FINSH_ROOT", tmp_path)
    probe = SimpleNamespace(python_exe=Path(sys.executable), env_name="test")
    with fake_gateway(tmp_path, "new") as (proc, _, events), socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        assert nexarm.launch_studio(probe, port=listener.getsockname()[1], open_browser=False) == 1
        assert proc.poll() is None and events.read_text().splitlines() == ["new"]


def test_shutdown_rejects_new_control_requests():
    from fastapi.testclient import TestClient
    from backend.server import create_app

    app = create_app(auto_connect_on_startup=False, audit_log_path=None)
    with TestClient(app) as client:
        assert client.get("/api/instance").json() == {"app": instance.TITLE, "pid": os.getpid()}
        assert client.post("/api/shutdown").json() == {"status": "shutting_down"}
        response = client.post("/api/motion/reset-estop")
        assert response.status_code == 409
        assert "正在退出" in response.json()["detail"]
        assert client.post("/api/motion/estop").status_code == 200


def test_old_window_cannot_take_over_reused_port_or_keep_new_gateway_open():
    from fastapi.testclient import TestClient
    from backend.server import create_app

    def desktop():
        return TestClient(create_app(exit_on_window_close=True, audit_log_path=None))

    def gateway_id(client):
        return re.search(r'name="nexarm-gateway" content="([a-f0-9]+)"', client.get("/").text)[1]

    with desktop() as old:
        stale = gateway_id(old)
    with desktop() as client:
        current = gateway_id(client)
        assert current != stale
        origin = {"origin": "http://testserver"}
        for query in ("", f"?gateway={stale}"):
            for path in ("/ws/telemetry", "/ws/logs"):
                with client.websocket_connect(path + query, headers=origin) as ws:
                    assert ws.receive()["code"] == 4001
        for headers in (origin, {**origin, "X-NexArm-Gateway": stale}):
            assert client.post("/api/shutdown", headers=headers).status_code == 409
            assert client.post("/api/motion/estop", headers=headers).status_code == 200
        with client.websocket_connect(f"/ws/telemetry?gateway={current}", headers=origin) as ws:
            assert ws.receive_json()["estop"]
        headers = {**origin, "X-NexArm-Gateway": current}
        assert client.post("/api/shutdown", headers=headers).status_code == 200
