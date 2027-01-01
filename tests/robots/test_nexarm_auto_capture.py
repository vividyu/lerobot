"""Exercise the archive with synthetic images, a private sample DB and an in-memory follower."""

import json
import os
import threading
import time

import cv2
import numpy as np
import pytest

from studio.backend.auto_capture import AutoCapture, CaptureSettings
from studio.backend.color_sort import PREFIX
from studio.backend.seg_data import SegData
from studio.backend.table_config import template
from tests.robots.test_nexarm_contest_joint import _approve, _wait
from tests.robots.test_nexarm_fixed_joint import fixed, rig  # noqa: F401
from tests.robots.test_nexarm_open_table import offline  # noqa: F401
from tests.robots.test_nexarm_sort_stress import _body, _finish

pytestmark = pytest.mark.base
CFG = {"table": {"board_model": "u_r1"}}


def image(x=160):
    frame = np.full((480, 640, 3), 182, np.uint8)
    cv2.circle(frame, (x, 130), 12, (8, 142, 18), -1)
    return frame


def drained(sink):
    deadline = time.monotonic() + 8
    while sink.status()["queued"]:
        if time.monotonic() >= deadline:
            pytest.fail(f"stuck writer: {sink.status()}")
        time.sleep(0.01)
    return sink.status()


def test_isolated_simulation_stress_and_preferences(offline, monkeypatch):  # noqa: F811
    api, sort = offline
    sink = sort.auto_capture
    state = api.get("auto-capture").json()
    assert not state["settings"]["enabled"] and not sink.root.exists()
    assert state["settings"]["deduplicate"] and state["settings"]["to_yolo"]
    assert api.get("status").json()["auto_capture"] == "off"
    for invalid in ({"session": "../foo"}, {"enabled": "true"}, {"directory": ".."}, {"frame": [1]}):
        assert api.post("auto-capture", json=invalid).status_code == 422
    settings = dict(state["settings"], enabled=True, session="学校 A-03")
    assert api.post("auto-capture", json=settings).json()["active_session"] == "学校 A-03"
    assert sink.indicator() == "on"
    assert sink.begin({"table": {"board_model": "corner"}}, "") is None
    opened = []
    monkeypatch.setattr(os, "startfile", opened.append, raising=False)
    monkeypatch.setattr("subprocess.Popen", lambda args: opened.append(args[-1]))
    assert api.post("auto-capture/open", json={}).status_code == 200
    assert [str(p) for p in opened] == [str(sink.root)]
    trial = api.post("simulate", json={"config": template("r1"), "color": "green"})
    assert trial.status_code == 200, trial.text[:200]
    _finish(api, sort, _body())
    assert sink._worker is None
    sink.close()
    assert not list(sink.root.iterdir())
    assert not any(sink.status()["today"].values())


@pytest.mark.parametrize("layout", ["r1", "r2"])
def test_default_off_never_starts_writer_or_creates_archive(tmp_path, layout: str) -> None:
    archive = AutoCapture(tmp_path)
    assert archive.begin(template(layout), "new-station") is None
    assert archive.indicator() == "off"
    assert archive._worker is None and archive.status()["queued"] == 0
    assert not archive.root.exists() and not archive.path.exists()
    archive.close()


def test_r2_capture_identifies_board_in_sample_metadata(tmp_path):
    archive = AutoCapture(tmp_path)
    library = SegData(tmp_path / "seg")
    archive.bind(library)
    archive.configure(CaptureSettings(enabled=True))
    run = archive.begin(template("r2"), "r2-cal")
    assert run is not None
    run.observe(image(), None)
    archive.close()
    state = drained(archive)
    assert not state["last_error"]
    file = next((archive.root / state["day"] / "front").glob("*_round_start_*.json"))
    sample = json.loads(file.read_text(encoding="utf-8"))
    assert sample["board_model"] == "u_r2" and sample["calibration_id"] == "r2-cal"
    assert len(library.overview()["samples"]) == 1


@pytest.mark.parametrize("enabled", [False, True])
def test_explicit_capture_preference_survives_restart(tmp_path, enabled: bool) -> None:
    archive = AutoCapture(tmp_path)
    assert not archive.settings.enabled
    archive.configure(CaptureSettings(enabled=enabled, session="课间"))
    archive.close()
    reopened = AutoCapture(tmp_path)
    assert reopened.settings.session == "课间"
    assert reopened.indicator() == ("on" if enabled else "off")
    assert (reopened.begin(CFG, "cal") is not None) is enabled
    assert reopened.root.exists() is enabled
    reopened.close()


def test_near_duplicates_restart_raw_images_and_catalog(tmp_path):
    archive = AutoCapture(tmp_path)
    data = SegData(tmp_path / "seg")
    archive.bind(data)
    archive.configure(CaptureSettings(enabled=True))
    run = archive.begin(CFG, "cal-a")
    raw = image()
    run.observe(raw, None)
    raw[:] = 0
    run("before_pick", "front", image() + 4)
    run("wrist", "wrist", image())
    run("failure", "front", image(), reason="未定位", step="抓前")
    run("after_pick", "front", image(245))
    archive.close()
    state = drained(archive)
    assert not state["last_error"]
    assert state["today"] == {
        "front": 2, "wrist": 1, "pending": 2, "duplicates": 2, "failures": 0, "dropped": 0,
    }
    front = archive.root / state["day"] / "front"
    start = next(front.glob("*_round_start_*.png"))
    assert np.array_equal(cv2.imdecode(np.frombuffer(start.read_bytes(), np.uint8), 1), image())
    assert json.loads(start.with_suffix(".json").read_text())["last_failure"]["reason"] == "未定位"
    items = data.overview()["samples"]
    assert len(items) == 2
    for sample in items:
        assert sample["session"] == state["active_session"] == "auto-" + state["day"].replace("-", "")
        assert sample["split"] == "train" and not sample["reviewed"] and sample["revision"] == 0
        assert sample["meta"]["source"] == "auto_sort" and sample["meta"]["camera"] == "front"
        assert not sample["polygons"]
    reopened = AutoCapture(tmp_path)
    reopened.bind(data)
    assert reopened.status()["today"] == state["today"]
    reopened.begin(CFG, "cal-a").observe(image(), None)
    reopened.close()
    assert reopened.status()["today"]["duplicates"] == 3
    assert len(list(front.glob("*.png"))) == 2


@pytest.mark.parametrize("before_pick", [True, False])
def test_first_pregrasp_exposure_is_only_submitted_once(tmp_path, before_pick):
    archive = AutoCapture(tmp_path)
    archive.bind(SegData(tmp_path / "seg"))
    archive.configure(CaptureSettings(enabled=True, before_pick=before_pick))
    run = archive.begin(CFG, "single")
    for x in range(120, 246, 18):
        frame = image(x)
        run("before_pick", "front", frame)
        run("before_pick", "front", frame + 3)
        drained(archive)
    archive.close()
    counts = archive.status()["today"]
    assert counts["front"] == counts["pending"] == (7 if before_pick else 1)
    assert counts["duplicates"] == (7 if before_pick else 0)
    assert not counts["dropped"]


def test_filter_switches_and_retry_indexing_after_failure(tmp_path, monkeypatch):
    archive = AutoCapture(tmp_path)
    data = SegData(tmp_path / "seg")
    archive.bind(data)
    settings = CaptureSettings(enabled=True, round_start=False, wrist=False, to_yolo=False)
    archive.configure(settings)
    run = archive.begin(CFG, "test")
    run.observe(image(), None)
    run("failure", "wrist", image(), reason="光照")
    run("failure", "front", image(), reason="光照")
    assert drained(archive)["today"]["failures"] == 1
    assert not (tmp_path / "seg").exists()
    archive.configure(CaptureSettings(enabled=True))
    with monkeypatch.context() as patch:
        def reject(*args):
            raise ValueError("测试场次已移至验证集")

        patch.setattr(data, "add_pending", reject)
        archive.begin(CFG, "test").observe(image(), None)
        assert "已移至验证集" in drained(archive)["last_error"]
    archive.begin(CFG, "test").observe(image(), None)
    archive.close()
    assert len(data.overview()["samples"]) == 1
    assert len(list(archive.root.rglob("*.png"))) == 1
    assert archive.status()["today"]["pending"] == 1


def test_reject_held_out_session_before_recording(offline, tmp_path):  # noqa: F811
    api, sort = offline
    catalog = SegData(tmp_path / "seg")
    catalog.add_image(image(), "比赛留出", "test", "test.png", {})
    sort.auto_capture.bind(catalog)
    result = api.post("auto-capture", json={"enabled": True, "session": "比赛留出"})
    assert result.status_code == 409 and "不属于训练集" in result.json()["detail"]
    assert sort.auto_capture.settings == CaptureSettings()
    assert not sort.auto_capture.root.exists()


def test_rejected_scan_only_records_its_own_raw_exposure(offline, monkeypatch, tmp_path):  # noqa: F811
    api, sort = offline
    catalog = SegData(tmp_path / "seg")
    sort.auto_capture.bind(catalog)
    sort.state["config"] = template("r1")
    monkeypatch.setattr(sort, "require_saved", lambda config: None)
    monkeypatch.setattr(sort, "signature", lambda: "offline")

    def lost_focus(cfg, capture):
        capture.remember(image(180))
        raise ValueError("未找到九码")

    monkeypatch.setattr(sort, "capture_front", lost_focus)
    assert api.post("auto-capture", json={"enabled": True}).status_code == 200
    assert api.post("scan", json={"color": "green"}).status_code == 409
    sort.auto_capture.close()
    (sample,) = catalog.overview()["samples"]
    assert sample["meta"]["event"] == "failure" and sample["meta"]["reason"] == "未找到九码"
    assert np.array_equal(catalog.image(sample["id"]), image(180))
    assert api.get("status").json()["auto_capture"] == "on"


def test_capacity_and_corrupt_preferences_do_not_break_sorting(tmp_path):
    (tmp_path / "auto_capture.json").write_text("bad")
    archive = AutoCapture(tmp_path, max_bytes=1)
    assert not archive.settings.enabled and archive.status()["last_error"]
    archive.configure(CaptureSettings(enabled=True))
    archive.begin(CFG, "cal").observe(image(), None)
    state = drained(archive)
    assert state["paused"] and state["today"]["dropped"] == 1
    assert not list(archive.root.rglob("*.png"))
    archive.max_bytes = 1024 * 1024
    archive.configure(CaptureSettings(enabled=True, to_yolo=False))
    archive.begin(CFG, "cal").observe(image(), None)
    archive.close()
    assert archive.status()["today"]["front"] == 1


def test_backpressure_cannot_hold_the_producer(tmp_path, monkeypatch):
    archive = AutoCapture(tmp_path, capacity=1)
    archive.configure(CaptureSettings(enabled=True))
    run = archive.begin(CFG, "cal")
    busy, release = threading.Event(), threading.Event()

    def blocked(job):
        busy.set()
        release.wait(5)
        raise OSError("模拟磁盘错误")

    monkeypatch.setattr(archive, "_save", blocked)
    run.observe(image(), None)
    assert busy.wait(3)
    try:
        raw = image()
        for _ in range(32):
            run("before_pick", "front", raw)
        state = archive.status()
        assert state["queued"] == 2 and state["today"]["dropped"] == 31
    finally:
        release.set()
        archive.close()
    assert "模拟磁盘错误" in archive.status()["last_error"]
    assert archive.status()["today"]["dropped"] == 33


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
def test_full_r1_round_finishes_with_writer_blocked(rig, fixed, monkeypatch):  # noqa: F811
    archive = rig.task.auto_capture
    busy, release = threading.Event(), threading.Event()
    save = archive._save

    def blocked(job):
        busy.set()
        release.wait(170)
        save(job)

    monkeypatch.setattr(archive, "_save", blocked)
    assert rig.post("auto-capture", enabled=True).status_code == 200
    assert rig.api.get(PREFIX + "/auto-capture").json()["settings"]["enabled"]
    stones = [("green", [140.3, -80]), ("red", [230.3, -80]), ("brown", [185.3, -175])]
    try:
        _approve(rig, fixed, stones)
        assert busy.wait(10)
        assert rig.post("auto-capture", enabled=False).status_code == 409
        result = _wait(rig)
        assert result["phase"] == "completed", result["message"]
        assert fixed.release_count == fixed.grasp_attempts == 3
        assert archive.status()["queued"] and not list(archive.root.rglob("*.png"))
    finally:
        release.set()
    state = drained(archive)
    assert not state["last_error"] and not state["today"]["dropped"]
    assert state["today"]["front"] >= 3 and state["today"]["wrist"] >= 1
    assert rig.api.get(PREFIX + "/auto-capture").json() == state
    samples = rig.api.get("/api/seg/samples").json()["samples"]
    assert len(samples) == state["today"]["pending"]
    assert any(s["meta"].get("projection") for s in samples)
    assert all(s["session"] == state["active_session"] and not s["reviewed"] for s in samples)
    assert rig.post("auto-capture", enabled=False).status_code == 200
