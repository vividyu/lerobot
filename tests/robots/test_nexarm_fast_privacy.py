"""Fast teaching leaves no recordings or request audit. Only simulated USB devices are used."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI

from tests.robots.test_nexarm_fast_joint import ROLES, previews
from tests.robots.test_nexarm_pick_capture import REPO, START, paired_studio, v1, vision

pytestmark = pytest.mark.dataset


@pytest.fixture
def audit_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Exercise the real audit writer, normally disabled in the in-memory gateway."""
    path = tmp_path / "studio_audit.jsonl"
    create_app = v1.create_app

    def audited_app(*args: Any, **kwargs: Any) -> FastAPI:
        kwargs["audit_log_path"] = path
        return create_app(*args, **kwargs)

    monkeypatch.setattr(v1, "create_app", audited_app)
    return path


def test_fast_preview_and_live_follow_leave_no_teaching_data(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, audit_path: Path,
) -> None:
    with paired_studio(monkeypatch, tmp_path, fast=True) as p:
        # Connection, ownership and torque requests are still audited before the demo.
        before = audit_path.read_bytes()
        assert b"/api/motion/torque" in before
        fast = p.api.app.state.color_sort.cameras.fast
        with previews(p, monkeypatch) as feed:
            readers = [fast.readers[role] for role in ROLES]
            assert p.start().status_code == 200
            state = p.wait("recording")
            assert state["follow_state"] == "following" and state["follow_only"]
            telemetry = p.api.get("/api/telemetry").json()
            assert telemetry["demo_following"]
            assert telemetry["record_frames"] == telemetry["record_fps"] == 0
            # Exclude the initial alignment. Verify changing CMD 97 goals while both
            # synthetic camera streams continue delivering independently marked images.
            began = time.perf_counter()
            index = len(p.cmd97_events)
            while len(p.cmd97_events) < index + 8 or not all(feed.valid_after(role, began) for role in ROLES):
                assert time.perf_counter() - began < 5
                p.pulse()
                time.sleep(0.03)
            assert len({goal for _, goal, _ in p.cmd97_events[index:]}) > 1
            assert all(reader.packet and reader.signatures for reader in readers)
            assert p.stop(False).status_code == 200
            final = p.wait("discarded")
            assert not p.api.get("/api/telemetry").json().get("demo_following")
        assert all(not reader.packet and not reader.signatures for reader in readers)
        assert final["frames"] == final["total_frames"] == final["episodes"] == final["queue_capacity"] == 0
        assert not final["segments"] and not final["export_receipt"] and not final["root"]
        assert p.api.get("/api/pick/recordings").json() == {"recordings": []}
        assert not p.mgr.get_snapshot()["estop"]
    assert audit_path.read_bytes() == before
    assert not any(p.base.rglob("*"))
    assert not any((tmp_path / "traj").rglob("*"))


def test_normal_recording_still_audits_start(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, audit_path: Path,
) -> None:
    with paired_studio(monkeypatch, tmp_path, fast=False) as p:
        assert p.start().status_code == 200
        assert p.wait("recording", minimum=2)["frames"] >= 2
        assert not p.api.get("/api/telemetry").json().get("demo_following")
        assert p.stop(False).status_code == 200
        p.wait("discarded")
    rows = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
    starts = [row for row in rows if row["endpoint"] == START]
    assert len(starts) == 1 and starts[0]["status"] == "accepted"
    assert starts[0]["payload"]["repo_id"] == REPO


def test_fast_camera_binding_survives_reorder_without_writing(tmp_path: Path) -> None:
    """Resolve mock identities without ever starting a camera reader or enumerating host USB."""
    path = tmp_path / "camera_identity.json"
    indices = {"front": 1, "wrist": 2}
    initial = {1: "a" * 16, 2: "b" * 16}
    swapped = {1: initial[2], 2: initial[1]}
    pool = vision.CameraPool(lambda: False, teach_fast=True, identity_path=path)
    fast = pool.fast
    assert fast is not None
    for paths, expected in [(initial, (1, 2)), (swapped, (2, 1))]:
        for role, index in zip(ROLES, expected, strict=True):
            reader, _, _ = fast.try_subscribe(role, indices, fast.epoch, start=False)
            assert reader is not None
            assert fast.resolve(reader, paths=paths) == index
            pool.identity.verify(role, indices, index, paths=paths)
            fast.unsubscribe(reader)
        fast.stop()
        assert not path.exists()

    # A later normal session can persist these same mappings. A fresh demo must
    # honor them even when indices differ, without creating another binding.
    assert pool.identity.resolve("front", indices, paths=swapped) == 2
    saved = path.read_bytes()
    assert json.loads(saved)["bindings"] == {"front": initial[1], "wrist": initial[2]}
    reopened = vision.CameraPool(lambda: False, teach_fast=True, identity_path=path).fast
    assert reopened is not None
    reader, _, _ = reopened.try_subscribe("wrist", indices, reopened.epoch, start=False)
    assert reader is not None and reopened.resolve(reader, paths=swapped) == 1
    reopened.unsubscribe(reader)
    assert path.read_bytes() == saved
