"""Offline Studio handoff to the external classification and rehearsal commands."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi import HTTPException

from examples.nexarm import jade_sorting as jade
from studio.backend import camera_identity as camera
from tests.robots.test_nexarm_studio_backend import _make_manager

from backend import server  # isort: skip

pytestmark = pytest.mark.base
FRONT = r"@device:pnp:\\?\USB#VID_2BDF&PID_029A#direct"
WRIST = r"@device:pnp:\\?\USB#VID_32E6&PID_9005#hub"
BUILTIN = r"@device:pnp:\\?\USB#VID_3277&PID_0096#builtin"


@pytest.fixture
def job(tmp_path, monkeypatch):
    # Stored 2 / 0 is stale before the child's first capture.
    yaml = tmp_path / "teleoperate.yaml"
    yaml.write_text("robot:\n  cameras:\n    front: {index_or_path: 2}\n    wrist: {index_or_path: 0}\n")
    rig = SimpleNamespace(paths={0: BUILTIN, 1: FRONT, 2: WRIST}, opened=[], released=[], fault="")

    class Camera:
        def __init__(self, index, backend):
            self.index = index
            self.frames = 0
            rig.opened.append(index)

        def isOpened(self):
            return True

        def set(self, key, value):
            return True

        def read(self):
            self.frames += 1
            if rig.fault == "unplug":
                rig.paths[self.index] = BUILTIN
            if rig.fault == "stale" and self.frames > 1:
                return False, None
            return True, np.full((64, 64, 3), 0 if rig.fault == "black" else 90, np.uint8)

        def release(self):
            rig.released.append(self.index)

    monkeypatch.setattr(camera, "_directshow", lambda: True)
    monkeypatch.setattr(camera, "video_inputs", lambda: rig.paths.copy())
    monkeypatch.setattr(jade.cv2, "VideoCapture", Camera)
    monkeypatch.setattr(jade, "time", SimpleNamespace(sleep=lambda _: None))
    monkeypatch.setattr(jade, "OUTPUT_SNAPSHOT_DIR", tmp_path / "output")
    monkeypatch.setattr(jade, "check_backend_health", lambda _: {"health": {"status": "ok"}})
    rig.classify = Mock(
        return_value={"classification": {"top1_class_name": "翡翠", "top1_confidence": 0.98}, "inspection_ms": 4}
    )
    monkeypatch.setattr(jade, "classify_image_bytes", rig.classify)
    for name in ("NexArmMotorsBus", "report_sorting_completion", "_load_act_policy_and_processors"):
        monkeypatch.setattr(jade, name, lambda *a, **kw: pytest.fail("vision-only operation violated"))
    mgr, buses = _make_manager(tmp_path)
    monkeypatch.setattr(server.launcher_core, "TELEOP_YAML", yaml)
    monkeypatch.setattr(server, "STUDIO_ROOT", tmp_path)
    monkeypatch.setattr(server, "_usb_models", lambda logs: {"front": "2bdf:029a", "wrist": "32e6:9005"})
    start = Mock(return_value={"running": True})
    monkeypatch.setattr(server.ExternalJobManager, "start", start)
    app = server.create_app(mgr, auto_connect_on_startup=False, audit_log_path=None)
    launch = next(route.endpoint for route in app.routes if getattr(route, "name", "") == "api_job_start")

    def command(kind="jade_sorting", role="wrist"):
        launch(server.ExternalJobRequest(kind=kind, params={"vision_only": True, "camera": role}))
        cmd = start.call_args.args[1]
        assert cmd[1:3] == ["-m", "examples.nexarm.jade_sorting"]
        assert start.call_args.kwargs["uses_camera"]
        assert ("--vision-only" in cmd) == (kind == "jade_sorting")
        return [f"--config={tmp_path / 'bins.json'}", *cmd[3:]]

    rig.command = command
    rig.parent = camera.CameraIdentity(tmp_path / "data" / "camera_identity.json")
    yield rig
    assert not buses
    assert rig.opened == rig.released


def test_first_rehearsal_binding_can_be_imported_by_parent_after_renumber(job):
    assert jade.main([*job.command(), "--once"]) == 0
    assert job.opened == [2]
    job.paths = {0: FRONT, 1: WRIST, 2: BUILTIN}
    assert job.parent.resolve("wrist", {"front": 2, "wrist": 0}) == 1
    assert jade.main(job.command("classify_once", "front")) == 0
    assert job.opened == [2, 0] and job.classify.call_count == 2


def test_interactive_rehearsal_rechecks_identity_before_each_capture(job, monkeypatch):
    def answer(_):
        if not job.opened:
            return ""
        if len(job.opened) == 1:
            job.paths = {0: WRIST, 1: FRONT, 2: BUILTIN}
            return ""
        return "q"

    monkeypatch.setattr("builtins.input", answer)
    assert jade.main(job.command()) == 0
    assert job.opened == [2, 0] and job.classify.call_count == 2


@pytest.mark.parametrize("fault", ["black", "unplug", "stale"])
def test_unplug_during_snapshot_or_black_frame_never_classified(job, fault):
    job.fault = fault
    with pytest.raises(RuntimeError):
        jade.main(job.command("classify_once"))
    assert job.opened == [2]
    job.classify.assert_not_called()


@pytest.mark.parametrize("role", ["1", 0])
def test_studio_job_cannot_bypass_binding_via_numeric_camera(job, role):
    with pytest.raises(HTTPException, match="请选择"):
        job.command(role=role)
    assert not job.opened


def test_missing_yaml_does_not_use_default_camera_ids(job, tmp_path):
    cmd = job.command("classify_once")
    (tmp_path / "teleoperate.yaml").unlink()
    with pytest.raises(RuntimeError, match="未配置"):
        jade.main(cmd)
    assert not job.opened
