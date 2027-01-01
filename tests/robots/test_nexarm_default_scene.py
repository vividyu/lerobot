"""Offline startup scene selection must never turn a drawing into a live survey."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from tests.robots.test_nexarm_studio_backend import _make_manager

from backend import server  # noqa: E402
from backend.bus_manager import default_lightbox_config  # noqa: E402
from backend.table_config import template  # noqa: E402
from tests.robots.test_nexarm_color_vision import fixture_config  # noqa: E402

pytestmark = pytest.mark.base
KEY = "NEXARM_DEFAULT_SCENE"
SORT = "/api/color-sort"


@pytest.fixture
def studio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    env = tmp_path / ".env"
    monkeypatch.delenv(KEY, raising=False)
    monkeypatch.delenv("NEXARM_DEFAULT_BOARD", raising=False)
    monkeypatch.setattr(server, "PROJECT_ENV", env)
    ports = dict(follower_port="SIM_F", leader_port="SIM_L", baudrate=1_000_000)
    hardware = SimpleNamespace(**ports, front_cam="0", wrist_cam="1", fps="30")
    monkeypatch.setattr(server.launcher_core, "read_nexarm_yaml", lambda _: hardware)
    monkeypatch.setattr(server.launcher_core, "discover_local_datasets", lambda: [])
    monkeypatch.setattr(server.launcher_core, "discover_trained_policies", lambda: [])
    monkeypatch.setattr(server.qt, "resolve_ports_from_yaml", lambda: ports.copy())
    monkeypatch.setattr("backend.bus_manager.load_lightbox_config", lambda _: default_lightbox_config())
    monkeypatch.setattr(server.CameraPool, "acquire", lambda *_: pytest.fail("unexpected camera access"))

    @contextmanager
    def boot(setting: str | None = None) -> Iterator[TestClient]:
        if setting is not None:
            env.write_text(f"\ufeff{KEY} = {setting}  # 工控台启动场景\n", encoding="utf-8")
        mgr, buses = _make_manager(tmp_path)
        monkeypatch.setattr(mgr, "start_background_poll", lambda: None)
        app = server.create_app(
            mgr, auto_connect_on_startup=False, audit_log_path=None, pairing_path=tmp_path / "pairing.json"
        )
        with TestClient(app) as api:
            yield api
        assert not buses

    return boot


def check_scene(api: TestClient, expected: str, saved: dict | None = None) -> None:
    health = api.get("/api/health").json()
    status = api.get(f"{SORT}/status").json()
    assert health["scene_type"] == status["scene_type"] == expected
    assert status["config"] == saved
    assert health["sort_table"] == (saved or {}).get("table")
    if expected == "open_table" and saved is None:
        preview = health["scene_preview"]
        assert preview["corner"] and preview["surveyed"] is False
        left, bottom, right, top = preview["board_bounds"]
        assert preview["board_model"] == "u_r1"
        assert (right - left, top - bottom) == pytest.approx((800, 600))
        assert preview["corner"]["surface_z_mm"] == 0
    else:
        assert health.get("scene_preview") is None
    if saved is None:
        assert api.post(f"{SORT}/scan", json={"color": "green"}).status_code == 409
        status = api.get(f"{SORT}/status").json()
        assert not status["scan_id"] and not status["plan_id"]


def save_survey(api: TestClient, layout: str) -> dict:
    cfg = template("corner" if layout == "corner" else "rect")
    if layout == "legacy":
        del cfg["table"]
        cfg.update(fixture_config())
    else:
        cfg["table"]["surveyed"] = True
    result = api.post(f"{SORT}/calibrate", json={"config": cfg, "confirmed": True})
    assert result.status_code == 200, result.text
    return result.json()["config"]


@pytest.mark.parametrize(
    "setting,override,expected",
    [
        (None, None, "lightbox"),
        ("unknown", None, "lightbox"),
        ('"open_table"', None, "open_table"),
        ("'lightbox'", None, "lightbox"),
        ("开放桌面", None, "open_table"),
        ("灯箱", None, "lightbox"),
        ("open_table", "lightbox", "lightbox"),
        ("lightbox", "open_table", "open_table"),
    ],
)
def test_scene_without_calibration(studio, tmp_path, monkeypatch, setting, override, expected):
    if override:
        monkeypatch.setenv(KEY, override)
    with studio(setting) as api:
        check_scene(api, expected)
    assert not list(tmp_path.glob("color_sort*.json"))


def test_unsurveyed_disk_example_is_for_preview_only(studio, tmp_path):
    path = tmp_path / "color_sort.json"
    path.write_text(json.dumps({"config": template("corner")}), encoding="utf-8")
    before = path.read_bytes()
    with studio("open_table") as api:
        check_scene(api, "open_table")
    assert path.read_bytes() == before


def test_malformed_survey_is_not_overwritten(studio, tmp_path):
    path = tmp_path / "color_sort.json"
    path.write_bytes(b'{"invalid":true}')
    with studio("open_table") as api:
        check_scene(api, "open_table")
        cfg = template("corner")
        cfg["table"]["surveyed"] = True
        result = api.post(f"{SORT}/calibrate", json={"config": cfg, "confirmed": True})
        assert result.status_code == 409 and "color_sort.json" in result.json()["detail"]
    assert path.read_bytes() == b'{"invalid":true}'


@pytest.mark.parametrize("layout", ["legacy", "table", "corner"])
@pytest.mark.parametrize("setting", [None, "unknown", "matching"])
def test_startup_keeps_matching_survey_or_uses_it_as_default(studio, tmp_path, layout, setting):
    expected = "lightbox" if layout == "legacy" else "open_table"
    with studio() as api:
        saved = save_survey(api, layout)
    path = tmp_path / "color_sort.json"
    before = path.read_bytes()
    with studio(expected if setting == "matching" else setting) as api:
        check_scene(api, expected, saved)
    assert path.read_bytes() == before


@pytest.mark.parametrize("old,new", [("legacy", "corner"), ("corner", "legacy"), ("table", "legacy")])
def test_scene_mismatch_preserves_survey_until_explicit_save(studio, tmp_path, old, new):
    with studio() as api:
        save_survey(api, old)
    path = tmp_path / "color_sort.json"
    backup = tmp_path / f"color_sort_{old}.json"
    before = path.read_bytes()
    expected = "lightbox" if new == "legacy" else "open_table"
    with studio(expected) as api:
        check_scene(api, expected)
        assert path.read_bytes() == before and not backup.exists()
        saved = save_survey(api, new)
        check_scene(api, expected, saved)
    assert json.loads(backup.read_bytes()) == json.loads(before)
    assert json.loads(path.read_bytes())["config"] == saved
