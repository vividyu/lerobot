"""Use local temporary surveys only. No camera, serial, or Studio process is opened."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from studio.backend.bus_manager import default_urdf_calibration
from studio.backend.color_sort import PREFIX, ColorSort
from studio.backend.photo_pose import fingerprint
from studio.backend.table_config import fixed_template, template

pytestmark = pytest.mark.base

CENTRES = [
    [101.3, 25], [225.3, 25], [342.3, 25],
    [345.3, -367], [85.3, -375], [-72.7, -372],
    [180.3, -263], [10.3, -374], [336.3, -216],
]
CAMERA = {"fx": 272.18, "fy": 272.18, "cx": 320, "cy": 240, "dist": [0.010001, 0, 0, 0, 0]}


def old_example() -> dict:
    cfg = fixed_template()
    table = cfg["table"]
    del table["trial_markers"]
    tray = template("corner")["table"]
    table.update(marker_xy=tray["marker_xy"], camera=tray["camera"], surveyed=True)
    return cfg


def write(path: Path, cfg: dict) -> None:
    data = {
        "config": cfg,
        "devices": {"front": 1, "wrist": 2},
        "calibration": fingerprint(default_urdf_calibration()),
    }
    path.write_text(json.dumps(data), encoding="utf-8")


def gateway(folder: Path, *, scene: str = "open_table") -> ColorSort:
    bus = SimpleNamespace(cal_path=folder / "zero.json", get_calibration=default_urdf_calibration)
    return ColorSort(
        bus, object(), lambda: SimpleNamespace(front_cam=1, wrist_cam=2), None, default_scene=scene,
    )


def client(service: ColorSort) -> TestClient:
    app = FastAPI()
    app.include_router(service.router)
    return TestClient(app, base_url="http://testserver" + PREFIX + "/")


def test_measured_template_is_specific_to_fixed_corner(tmp_path: Path) -> None:
    with client(gateway(tmp_path)) as api:
        cfg = api.get("template?layout=corner&fixed=true").json()
        assert cfg == fixed_template()
        table = cfg["table"]
        assert table["marker_xy"] == CENTRES and table["marker_size_mm"] == 46
        assert table["trial_markers"] and table["camera"] == CAMERA
        assert not table["surveyed"] and "unfold" not in table
        assert api.post("calibrate", json={"config": cfg, "confirmed": True}).status_code == 409
        for path in ("template", "template?layout=corner", "template?layout=rect&fixed=true"):
            table = api.get(path).json()["table"]
            assert table["camera"]["fx"] == 465 and table["marker_xy"] != CENTRES
            assert "trial_markers" not in table and "unfold" not in table
    assert not list(tmp_path.glob("*.json"))


def test_active_old_example_is_only_a_draft_until_reconfirmed(tmp_path: Path) -> None:
    path = tmp_path / "color_sort.json"
    cfg = old_example()
    cfg["table"]["fixed_drop"]["xy"] = [24, -188]
    cfg["table"]["obstacles"] = [[360, -190, 0, 401, -120, 125]]
    cfg["wrist"]["center"] = [315, 194]
    write(path, cfg)
    original = path.read_bytes()
    service = gateway(tmp_path)
    with client(service) as api:
        status = api.get("status").json()
        assert status["needs_review"] and not status["calibration_id"]
        assert "复核" in status["message"] and "保存" in status["message"]
        draft = status["config"]
        expected = deepcopy(cfg)
        expected["table"].update(marker_xy=CENTRES, camera=CAMERA, trial_markers=True, surveyed=False)
        assert draft == expected
        assert not service.scene_info()["sort_table"]
        assert service.scene_info()["scene_preview"] == draft["table"]
        assert api.post("scan", json={"color": "green"}).status_code == 409
        stale = {
            "confirmed": True, "color": "green",
            "calibration_id": "0" * 32, "control_version": status["control_version"],
        }
        assert api.post("auto", json=stale).status_code == 409
        loaded = api.get("saved-layout?layout=corner&fixed=true").json()
        assert loaded["needs_review"] and loaded["config"] == draft
        assert api.post("calibrate", json={"confirmed": True, "config": cfg}).status_code == 409
        assert path.read_bytes() == original
        draft["table"]["surveyed"] = True
        state = api.post("calibrate", json={"confirmed": True, "config": draft}).json()
        assert state["calibration_id"] and not state["needs_review"]
    reloaded = gateway(tmp_path).status()
    assert not reloaded["needs_review"] and reloaded["config"] == draft
    assert reloaded["calibration_id"] == state["calibration_id"]


@pytest.mark.parametrize("kind", ["centres", "focal", "distortion", "explicit_orientation", "size", "rect", "tray"])
def test_user_overrides_and_other_modes_survive_reload(tmp_path: Path, kind: str) -> None:
    cfg = old_example()
    table = cfg["table"]
    if kind == "centres":
        table["marker_xy"][1][0] += 1
    elif kind == "focal":
        table["camera"]["fx"] = 438.5
    elif kind == "distortion":
        table["camera"]["dist"][0] = 0.015
    elif kind == "explicit_orientation":
        table["trial_markers"] = False
    elif kind == "size":
        table["marker_size_mm"] = 45
    elif kind == "rect":
        cfg = fixed_template("rect")
    elif kind == "tray":
        cfg = template("corner")
    cfg["table"]["surveyed"] = True
    write(tmp_path / "color_sort.json", cfg)
    state = gateway(tmp_path).status()
    assert state["config"] == cfg and state["calibration_id"] and not state["needs_review"]


def test_switch_modes_keeps_field_backup_and_migrates_legacy_backup_on_read(tmp_path: Path) -> None:
    path = tmp_path / "color_sort.json"
    backup = tmp_path / "color_sort_corner_fixed.json"
    write(path, old_example())
    previous = fixed_template()
    previous["wrist"]["center"] = [317, 193]
    write(backup, previous)
    original = backup.read_bytes()
    tray = template("corner")
    tray["table"]["surveyed"] = True
    with client(gateway(tmp_path)) as api:
        assert api.post("calibrate", json={"config": tray, "confirmed": True}).status_code == 200
        assert backup.read_bytes() == original
        assert api.get("saved-layout?layout=corner&fixed=true").json()["config"] == previous
        write(backup, old_example())
        original = backup.read_bytes()
        restored = api.get("saved-layout?layout=corner&fixed=true").json()
        assert restored["config"] == fixed_template() and restored["needs_review"]
        assert backup.read_bytes() == original
        assert api.get("status").json()["config"] == tray


@pytest.mark.parametrize("layout", ["rect", "tray"])
def test_unfold_is_confined_to_fixed_corner_tables(tmp_path: Path, layout: str) -> None:
    cfg = fixed_template("rect") if layout == "rect" else template("corner")
    with client(gateway(tmp_path)) as api:
        request = {"scenario": "unfold", "config": cfg, "color": "green"}
        assert api.post("simulate", json=request).status_code == 409
        cfg["table"].update(unfold={"left_mm": 200, "height_mm": 550}, surveyed=True)
        assert api.post("calibrate", json={"config": cfg, "confirmed": True}).status_code == 409
    assert not (tmp_path / "color_sort.json").exists()


@pytest.mark.parametrize("left,height", [(49, 500), (501, 350), (60, 199), (300, 801)])
def test_unfold_space_requires_bounded_dimensions(tmp_path: Path, left: int, height: int) -> None:
    cfg = fixed_template()
    cfg["table"].update(unfold={"left_mm": left, "height_mm": height}, surveyed=True)
    with client(gateway(tmp_path)) as api:
        assert api.post("calibrate", json={"config": cfg, "confirmed": True}).status_code == 422
    assert not (tmp_path / "color_sort.json").exists()
