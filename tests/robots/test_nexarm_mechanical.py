"""HTTP, grouping, persistence and read failures with in-memory follower feedback only."""

from __future__ import annotations

import csv
import io
import sys
import time
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "studio")]
from backend.mechanical import PREFIX  # noqa: E402
from tests.robots import test_nexarm_studio_backend as studio  # noqa: E402


@pytest.fixture
def bench(tmp_path, monkeypatch):
    mgr, devices = studio._make_manager(tmp_path)
    monkeypatch.setattr(mgr, "start_background_poll", lambda: None)
    monkeypatch.setattr(studio.FollowerLink, "expired", lambda self: False)
    app = studio.create_app(
        mgr, auto_connect_on_startup=False, audit_log_path=None, pairing_path=tmp_path / "pair.json"
    )
    with TestClient(app) as api:
        studio._connect_pc(mgr)
        api.headers.update(studio._headers(mgr))
        yield api, mgr, devices["SIM_F"]


def create(api, kind="repeatability", **values):
    spec = {
        "kind": kind,
        "axis": 6 if kind == "gripper" else 3,
        "name": "=1+2",
        "reference": "标尺 A",
        **values,
    }
    result = api.post(PREFIX + "/runs", json=spec)
    assert result.status_code == 200, result.text
    return result.json()["run"]["id"]


def arrive(bench, run_id, *, delta=60, goal=1200, axis=3, error=0, load=0, external=None):
    # Inject the completed jog. Real PC jog receipt creation is covered in the C++ integration suite.
    _, mgr, device = bench
    target = [1024, 2400, 1200, 2048, 2048, 2000]
    target[axis - 1] = goal
    start = target.copy()
    start[axis - 1] -= delta
    device.positions = target.copy()
    device.positions[axis - 1] += error
    receipt = {
        "id": uuid4().hex,
        "start": start,
        "target": target,
        "actual": device.positions.copy(),
        "port": device.port,
        "warning": "偏移" if error else "",
    }
    mgr._measurement_arrival = (mgr._motion_gen, time.perf_counter() - 1.0, receipt)
    return {"run_id": run_id, "arrival_id": receipt["id"], "load_g": load, "external_mm": external}


def capture(bench, run_id, **kw):
    response = bench[0].post(PREFIX + "/sample", json=arrive(bench, run_id, **kw))
    assert response.status_code == 200, response.text
    return response.json()["run"]


def test_record_external_export_undo_and_restart(bench, tmp_path):
    api, mgr, device = bench
    original = mgr.config_path.read_bytes()
    group = create(api)
    run = capture(bench, group, error=-37)
    (row,) = run["samples"]
    assert row["error_ticks"][2] == -37 and row["warning"] == "偏移"
    assert row["target_tcp_mm"] != row["tcp_mm"]
    assert row["spread"] == [0] * 6 and len(row["reads"]) == 7
    assert run["target"] == row["target"] and run["summary"]["external_count"] == 0
    assert all(m["source"] != "external" for m in run["summary"]["metrics"])
    capture(bench, group, external=[1, 2, 3])
    run = capture(bench, group, external=[1, 2, 4])
    assert not run["summary"]["ready"]
    assert not device.written_goals
    mgr.disconnect()
    key = {"run_id": group, "sample_id": row["id"]}
    assert api.post(PREFIX + "/undo", json=key).status_code == 409
    assert api.post(PREFIX + "/external", json={**key, "external_mm": [1]}).status_code == 422
    edited = api.post(PREFIX + "/external", json={**key, "external_mm": [1, 2, 2]}).json()["run"]
    assert edited["summary"]["ready"]
    exported = api.get(PREFIX + "/export/" + group).json()
    assert edited == exported and exported["calibration"] == mgr.get_calibration()
    assert edited["summary"]["details"]["external_mm"]["range"] == [0, 0, 2]
    table = api.get(PREFIX + "/export/" + group + ".csv")
    assert table.headers["content-disposition"].endswith('.csv"')
    records = list(csv.DictReader(io.StringIO(table.content.decode("utf-8-sig"))))
    assert len(records) == 3 and records[0]["name"] == "'=1+2"
    assert float(records[0]["external_z_mm"]) == 2 and records[0]["error_ticks_J3"] == "-37"
    assert not mgr.cal_path.exists() and mgr.config_path.read_bytes() == original
    restarted, _ = studio._make_manager(tmp_path)
    with TestClient(
        studio.create_app(restarted, auto_connect_on_startup=False, audit_log_path=None)
    ) as other:
        assert other.get(PREFIX).json()["run"] == edited
        for row in reversed(edited["samples"]):
            result = other.post(PREFIX + "/undo", json={**key, "sample_id": row["id"]})
            assert result.status_code == 200
        assert result.json()["run"]["target"] is None
        assert result.json()["run"]["samples"] == []


@pytest.mark.parametrize("kind", ["backlash", "gravity", "gripper"])
def test_bidirectional_load_and_width(bench, kind):
    api, _, _ = bench
    group = create(api, kind)
    if kind == "backlash":
        capture(bench, group, external=[0, 0, 0])
        report = capture(bench, group, delta=-60, external=[3, 4, 0])["summary"]
        assert report["details"]["external_mm"]["delta"] == [-3, -4, 0]
    elif kind == "gravity":
        capture(bench, group, external=[150])
        report = capture(bench, group, load=30, external=[148.5], error=-12)["summary"]
        assert report["details"]["external_mm"]["delta"] == [1.5]
        assert any(m["value"] == "0.000 / -12.000" for m in report["metrics"])
        bad = arrive(bench, group, load=40, external=[147])
        assert api.post(PREFIX + "/sample", json=bad).status_code == 422
    else:
        capture(bench, group, axis=6, goal=1800, external=[26])
        report = capture(bench, group, axis=6, goal=2200, error=-10, external=[15])["summary"]
        assert [(r["tick"], r["width_mm"]) for r in report["curve"]] == [(1800, 26), (2190, 15)]
        bad = arrive(bench, group, axis=6, goal=1850, external=[-1])
        assert api.post(PREFIX + "/sample", json=bad).status_code == 422
    assert report["ready"] and len(api.get(PREFIX).json()["run"]["samples"]) == 2


@pytest.mark.parametrize(
    "invalid",
    [
        {"axis": 6},
        {"axis": True},
        {"name": " "},
        {"reference": ""},
        {"kind": "other"},
        {"kind": "gripper", "axis": 1},
        {"target": [1] * 6},
    ],
)
def test_validation_no_file(bench, invalid, tmp_path):
    api, _, _ = bench
    data = {"kind": "backlash", "axis": 3, "name": "sample", "reference": "scale", **invalid}
    assert api.post(PREFIX + "/runs", json=data).status_code == 422
    assert api.get(PREFIX).json()["run"] is None
    assert not (tmp_path / "mechanical_measurements").exists()


def test_invalid_or_stale_arrivals_do_not_write_or_read(bench, monkeypatch):
    api, mgr, device = bench
    group = create(api)
    capture(bench, group)
    monkeypatch.setattr(device, "read_positions", lambda **_: pytest.fail("unexpected read"))
    for changes in ({"delta": -50}, {"goal": 1260}, {"load": 1}, {"external": [12]}, {"load": False}):
        data = arrive(bench, group, **changes)
        assert api.post(PREFIX + "/sample", json=data).status_code == 422
    for changes in ({"delta": 1}, {"delta": 0}):
        data = arrive(bench, group, **changes)
        assert api.post(PREFIX + "/sample", json=data).status_code == 409
    stale = arrive(bench, group)
    fresh = arrive(bench, group)
    assert api.post(PREFIX + "/sample", json=stale).status_code == 409
    cal = mgr.get_calibration()
    cal["zero_ticks"] = [2000] * 6
    mgr.update_calibration(cal)
    assert api.post(PREFIX + "/sample", json=fresh).status_code == 409
    assert api.post(PREFIX + "/sample", json=arrive(bench, group)).status_code == 409
    assert len(api.get(PREFIX).json()["run"]["samples"]) == 1


def test_zero_displacement_and_write_failure(bench, monkeypatch):
    api, _, _ = bench
    group = create(api)
    data = arrive(bench, group, error=-59)
    assert api.post(PREFIX + "/sample", json=data).status_code == 409
    data = arrive(bench, group, error=-5)
    with monkeypatch.context() as m:

        def failed(*args):
            raise PermissionError("denied")

        m.setattr(Path, "replace", failed)
        assert api.post(PREFIX + "/sample", json=data).status_code == 500
    assert not api.get(PREFIX).json()["run"]["samples"]
    assert api.post(PREFIX + "/sample", json=data).status_code == 200
    row = {"run_id": group, "sample_id": data["arrival_id"]}
    assert api.post(PREFIX + "/undo", json=row).status_code == 200
    assert api.post(PREFIX + "/sample", json=data).status_code == 409


def test_unreadable_history_is_not_silently_replaced(bench, tmp_path):
    api, _, _ = bench
    create(api)
    path = tmp_path / "mechanical_measurements" / "history.json"
    path.write_text("{")
    assert api.get(PREFIX).status_code == 500
    data = {"kind": "backlash", "axis": 3, "name": "sample", "reference": "scale"}
    assert api.post(PREFIX + "/runs", json=data).status_code == 500
    assert path.read_text() == "{"


def test_arrival_changes_while_persisting_do_not_commit(bench, monkeypatch):
    api, mgr, _ = bench
    group = create(api)
    data = arrive(bench, group)
    monkeypatch.setattr("backend.mechanical.os.fsync", lambda _: mgr._estop_requested.set())
    result = api.post(PREFIX + "/sample", json=data)
    assert result.status_code == 409
    assert api.get(PREFIX).json()["run"]["samples"] == []
