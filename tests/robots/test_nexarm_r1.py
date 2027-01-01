"""R1 artwork, gateway and simulated optics. All storage is temporary, with no hardware."""

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from studio.backend import table_vision
from studio.backend.bus_manager import default_urdf_calibration
from studio.backend.color_sort import PREFIX, ColorSort, SortConfig, validate_config
from studio.backend.photo_planner import mj
from studio.backend.table_config import fixed_template, template

pytestmark = pytest.mark.base


def _gateway(folder: Path) -> ColorSort:
    bus = SimpleNamespace(cal_path=folder / "zero.json", get_calibration=default_urdf_calibration)
    return ColorSort(
        bus, object(), lambda: SimpleNamespace(front_cam=1, wrist_cam=2), None, default_scene="open_table",
    )


@pytest.fixture
def api(tmp_path: Path):
    app = FastAPI()
    app.include_router(_gateway(tmp_path).router)
    with TestClient(app, base_url="http://testserver" + PREFIX + "/") as client:
        yield client


def test_r1_aruco_ids_centres_quiet_zones_and_drawing_datums():
    art = Path(__file__).parents[2] / "studio/frontend/src/assets/board-r1.png"
    image = cv2.imdecode(np.fromfile(art, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    assert image.shape == (1800, 2400)
    ar = cv2.aruco
    quads, ids, _ = ar.ArucoDetector(ar.getPredefinedDictionary(ar.DICT_4X4_50)).detectMarkers(image)
    assert sorted(ids.ravel()) == list(range(1, 10))
    cfg = template("r1")
    table = cfg["table"]
    corners = table_vision._marks(table)
    paper = table_vision._paper(corners, table)
    for idx, quad in zip(ids.ravel(), quads, strict=True):
        pixels = quad[0] + [[0, 0], [1, 0], [1, 1], [0, 1]]
        drawing = (corners[idx - 1, :, :2] - [-219.7, 60]) * [1, -1]
        np.testing.assert_allclose(pixels / 3, drawing, atol=1 / 3)
        np.testing.assert_allclose(np.ptp(drawing, axis=0), [46, 46], atol=0.001)
        np.testing.assert_allclose(np.ptp(paper[idx - 1], axis=0), [62, 62], atol=0.001)
    assert table["pick_bounds"] == [130.3, -185, 240.3, -70]
    assert table["trial_markers"] is False and not table["obstacles"]
    assert table["destinations"] == [
        {"id": 1, "color": "green", "xy": [46.3, -234]},
        {"id": 2, "color": "red", "xy": [-63.7, -172]},
        {"id": 3, "color": "brown", "xy": [-69.7, -284]},
    ]


def test_r1_template_remains_available_but_the_default_preview_is_r2(api, tmp_path):
    cfg = api.get("template?layout=r1&fixed=true").json()
    assert cfg == template("r1") and not cfg["table"]["surveyed"]
    assert _gateway(tmp_path).scene_info() == {
        "scene_type": "open_table", "scene_preview": template("r2")["table"], "sort_table": None,
    }
    assert api.post("calibrate", json={"config": cfg, "confirmed": True}).status_code == 409
    assert api.post("scan", json={"color": "green"}).status_code == 409
    assert not api.get("status").json()["calibration_id"]
    assert not list(tmp_path.glob("*.json"))


def test_r1_and_old_notch_store_separate_surveys_and_colour_assignment(api, tmp_path):
    old = fixed_template()
    cfg = template("r1")
    slots = cfg["table"]["destinations"]
    slots[0]["color"], slots[1]["color"] = "red", "green"
    for survey in (old, cfg, old):
        survey["table"]["surveyed"] = True
        response = api.post("calibrate", json={"config": survey, "confirmed": True})
        assert response.status_code == 200 and response.json()["calibration_id"]
        assert _gateway(tmp_path).scene_info()["sort_table"] == survey["table"]
    assert api.get("saved-layout?layout=r1&fixed=true").json()["config"] == cfg
    assert api.get("saved-layout?layout=corner&fixed=true").json()["config"] == old
    assert api.get("status").json()["config"] == old


def test_r1_pre_model_export_is_only_a_review_draft(tmp_path):
    cfg = template("r1")
    board = cfg["table"]
    del board["board_model"]
    board["surveyed"] = True
    stand = [450, -470, 0, 480, -420, 80]
    board["obstacles"] = [[-219.7, -60, -4, -139.7, 60, 0], stand]
    cfg["wrist"]["center"] = [323, 226]
    saved = {"config": cfg}
    path = tmp_path / "color_sort.json"
    path.write_text(json.dumps(saved), encoding="utf8")
    original = path.read_bytes()
    service = _gateway(tmp_path)
    status = service.status()
    assert status["needs_review"] and not status["calibration_id"] and "R1" in status["message"]
    restored = status["config"]
    assert service.scene_info()["sort_table"] is None
    assert restored["table"]["obstacles"] == [stand]
    assert restored["table"]["board_model"] == "u_r1" and not restored["table"]["surveyed"]
    assert restored["wrist"] == cfg["wrist"]
    assert service.saved_layout("corner", True)["config"] is None
    assert service.saved_layout("r1", True)["config"] == restored
    assert path.read_bytes() == original
    with pytest.raises(ValueError, match="R1"):
        validate_config(SortConfig.model_validate(cfg))
    app = FastAPI()
    app.include_router(service.router)
    with TestClient(app, base_url="http://testserver" + PREFIX + "/") as client:
        assert client.post("scan", json={"color": "green"}).status_code == 409
        restored["table"]["surveyed"] = True
        response = client.post("calibrate", json={"config": restored, "confirmed": True})
        assert response.status_code == 200 and response.json()["calibration_id"]
    assert json.loads((tmp_path / "color_sort_r1_before_upgrade.json").read_text(encoding="utf8")) == saved


@pytest.mark.parametrize("field", ["marker_xy", "pick_bounds", "destinations", "trial_markers", "corner"])
def test_r1_rejects_repositioning_printed_features(field):
    cfg = template("r1")
    table = cfg["table"]
    if field == "destinations":
        table[field][1]["xy"][0] += 1
    elif field == "marker_xy":
        table[field][6][0] -= 1
    elif field == "trial_markers":
        table[field] = True
    elif field == "corner":
        table[field]["width_mm"] = 169
    else:
        table[field][0] -= 1
    with pytest.raises(ValueError, match="R1"):
        validate_config(SortConfig.model_validate(cfg))


@pytest.mark.skipif(mj is None, reason="MuJoCo not installed")
@pytest.mark.parametrize("color,scenario", [("green", "shift"), ("red", "normal"), ("brown", "normal")])
def test_r1_simulated_pick_with_real_print(api, color, scenario):
    cfg = template("r1")
    body = {"config": cfg, "color": color, "scenario": scenario}
    state = api.post("simulate", json=body).json()
    assert state["phase"] == "completed", state.get("message")
    assert state["possible_load"] is False
    assert state["board"]["max_error_mm"] < cfg["table"]["board_tol_mm"]
    sim = state["simulation"]
    assert sim["release_count"] == 1
    assert sim["destination_xy"] == next(s["xy"] for s in cfg["table"]["destinations"] if s["color"] == color)
    assert not api.get("status").json()["calibration_id"]


@pytest.mark.parametrize("scenario,reason", [("occluded", "复核码"), ("occupied", "占用")])
def test_r1_simulated_obstruction_prevents_motion(api, scenario, reason):
    body = {"config": template("r1"), "color": "green", "scenario": scenario}
    state = api.post("simulate", json=body).json()
    assert state["phase"] == "error" and reason in state["message"]
    assert state["simulation"]["writes"] == 0
