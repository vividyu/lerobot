"""R1/R2 inspection and sampling against generated board images only."""

from __future__ import annotations

from copy import deepcopy

import cv2
import numpy as np
import pytest

from studio.backend import table_vision as vision
from studio.backend.color_task import encode
from studio.backend.table_config import template
from studio.backend.table_sim import TableSimulation
from tests.robots.test_nexarm_open_table import offline  # noqa: F401

pytestmark = pytest.mark.base


@pytest.fixture(params=["r1", "r2"])
def cfg(request):
    return template(request.param)


@pytest.mark.parametrize("legacy", [False, True])
def test_camera_move_and_nonuniform_legacy_rectangle_do_not_affect_pick_or_drop(cfg, legacy):
    table = cfg["table"]
    for key in ("front_pick", "front_place"):
        profile = table["profiles"][key]
        assert profile["board_neutral"]
        if legacy:
            del profile["board_neutral"]
    before = deepcopy(cfg)
    sim = TableSimulation(cfg)
    centers = []
    for shift in (-12, 12):
        sim.shift = shift
        raw = sim.render_front()
        x, y, w, h = profile["gray_roi"]
        raw[y : y + h, x : x + w // 2] = 0
        raw[y : y + h, x + w // 2 : x + w] = 240
        frame = vision.sample_front(lambda image=raw: image, table)
        _, _, board, reports = vision.prepare_front(frame, cfg)
        centers.append(vision._front_grid(table, board).mean(axis=(0, 1, 2)))
        for key in ("front_pick", "front_place"):
            q = reports[key]
            assert q["ok"] and q["reference_source"] == "front_board"
            assert 3 <= q["gray_valid_count"] <= q["gray_total_count"]
            assert len(q["gray_regions"]) <= 16
            assert q["corrected_gray_bgr"] == pytest.approx([128] * 3, abs=1)
            assert q["gray_bgr"] == vision.lighting_check(frame, table, key)["gray_bgr"]
    assert np.linalg.norm(centers[1] - centers[0]) > 10
    assert cfg == before


def test_multizone_consensus_rejects_local_shadow_glare_and_coloured_patches(cfg):
    # The channel medians (154, 156, 158) are not any one square.
    colors = [(150, 156, 162), (154, 152, 158), (158, 160, 154), (90, 90, 90), (253,) * 3, (150, 60, 70)]
    raw = np.zeros((480, 640, 3), np.uint8)
    grid = []
    for index, bgr in enumerate(colors):
        x = index * 12 + 20
        raw[20:28, x : x + 8] = bgr
        grid.append(np.stack(np.meshgrid(np.arange(x, x + 8), np.arange(20, 28)), axis=-1))
    grid = np.float32(grid)
    profile = cfg["table"]["profiles"]["front_pick"]
    ref = vision._front_board_sample(raw, grid, profile)
    assert (ref.valid_count, ref.total_count) == (3, 6)
    assert ref.sample[0, 0].tolist() == [154, 156, 158]
    assert sum(not region["ok"] for region in ref.regions) == 3
    assert vision._front_board_sample(raw, grid[:2], profile).sample is None


def test_bad_manual_reference_preserves_raw_image_and_geometry(offline, cfg, monkeypatch):  # noqa: F811
    api, sort = offline
    table = cfg["table"]
    profile = table["profiles"]["front_pick"]
    profile["board_neutral"] = False
    x, y, w, h = profile["gray_roi"]
    raw = TableSimulation(cfg).render_front()
    raw[y : y + h, x : x + w // 2] = 0
    raw[y : y + h, x + w // 2 : x + w] = 240
    monkeypatch.setattr(TableSimulation, "render_front", lambda self: raw.copy())
    req = {"config": cfg, "simulate": True}
    result = api.post("board/check", json=req)
    assert result.status_code == 200, result.text[:300]
    report = result.json()
    assert report["geometry_ok"] and not report["lighting_ok"] and report["simulated"]
    assert report["raw_image"] == encode(raw) and report["image"]
    assert len(report["board"]["ids"]) == 9
    assert len(report["all_slots"]) == 3
    assert all(slot["state"] == "unknown" for slot in report["all_slots"])
    assert report["quality"]["front_place"]["ok"]
    check = api.post("lighting/check", json={**req, "context": "front_pick"}).json()
    assert check["raw_image"] == report["raw_image"] and not check["lighting_ok"]
    for q in (report["quality"]["front_pick"], check["quality"]):
        assert "灰块被遮挡或不均匀" in q["reason"]
        assert not q["gray_regions"][0]["ok"]
        assert q["gray_regions"][0]["quad_uv"][0] == [x, y]
    assert not sort.path.exists() and not sort.status()["calibration_id"]
    with pytest.raises(vision.ReferenceQualityError):
        vision.prepare_front(raw, cfg)


def test_no_auto_reference_does_not_fall_back_to_good_fixed_pixels(offline, cfg, monkeypatch):  # noqa: F811
    api, _ = offline
    raw = TableSimulation(cfg).render_front()
    raw[:, :, 0] //= 2
    x, y, w, h = cfg["table"]["profiles"]["front_pick"]["gray_roi"]
    raw[y : y + h, x : x + w] = 170
    monkeypatch.setattr(TableSimulation, "render_front", lambda self: raw.copy())
    proof = api.post("board/check", json={"config": cfg, "simulate": True}).json()
    assert proof["geometry_ok"] and not proof["lighting_ok"] and proof["lighting_warnings"]
    assert proof["raw_image"] == encode(raw)
    q = proof["quality"]["front_pick"]
    assert q["reference_source"] == "unavailable"
    assert q["gray_valid_count"] < 3 and q["gray_total_count"] > 3
    assert any(not region["ok"] and region["reason"] for region in q["gray_regions"])
    assert q["gain_bgr"] == [1, 1, 1]


def test_missing_witness_retains_only_raw_and_never_reuses_prior_geometry(offline, cfg, monkeypatch):  # noqa: F811
    api, sort = offline
    cfg["collision_only_mode"] = True
    req = {"config": cfg, "simulate": True}
    assert api.post("board/check", json=req).json()["geometry_ok"]
    raw = TableSimulation(cfg, scenario="occluded").render_front()
    monkeypatch.setattr(TableSimulation, "render_front", lambda self: raw.copy())
    report = api.post("board/check", json=req).json()
    assert not report["geometry_ok"] and "复核码" in report["geometry_error"]
    assert report["image"] == report["raw_image"] == encode(raw)
    assert not report.get("board") and not report.get("all_slots")
    assert not sort.status()["calibration_id"]


def test_auto_sampling_excludes_print_and_work_zones(cfg):
    table = cfg["table"]
    raw = TableSimulation(cfg).render_front()
    board = vision.locate(raw, table)
    grid = vision._front_grid(table, board)
    k, dist = vision._camera(table)
    projected = cv2.undistortPoints(grid.reshape(-1, 1, 2), k, dist, P=k)
    xy = cv2.perspectiveTransform(projected, np.linalg.inv(vision._homography(board, k, 0)))
    forbidden = list(vision._paper(vision._marks(table), table)) + [a[:4] for _, a, _ in vision._zones(table)]
    assert len(grid) >= 3
    for patch in xy.reshape(-1, 64, 2):
        hull = cv2.convexHull(patch)
        assert all(cv2.intersectConvexConvex(hull, np.float32(zone))[0] == 0 for zone in forbidden)


def test_manual_reference_over_pick_area_is_a_colour_error_in_inspection_only(cfg):
    table = cfg["table"]
    raw = TableSimulation(cfg).render_front()
    board = vision.locate(raw, table)
    _, points, z = vision._zones(table)[0]
    center = np.float64([[*points[4], z]])
    uv = cv2.projectPoints(
        center, np.asarray(board["rvec"]), np.asarray(board["tvec"]), *vision._camera(table)
    )[0]
    x, y = np.rint(uv[0, 0]).astype(int).tolist()
    table["profiles"]["front_pick"].update(board_neutral=False, gray_roi=[x - 8, y - 8, 16, 16])
    cfg["collision_only_mode"] = True
    _, _, geometry, quality = vision.prepare_front(raw, cfg, inspection=True)
    assert geometry["ids"] == board["ids"]
    assert "搜索区域重叠" in quality["front_pick"]["reason"]
    assert not quality["front_pick"]["gray_regions"][0]["ok"]
    with pytest.raises(vision.ReferenceQualityError, match="搜索区域重叠"):
        vision.prepare_front(raw, cfg)


def test_camera_failure_cannot_replay_an_earlier_request(offline, cfg, monkeypatch):  # noqa: F811
    api, sort = offline
    req = {"config": cfg, "simulate": True}
    assert api.post("board/check", json=req).json()["geometry_ok"]

    def unavailable(*args, **kwargs):
        raise ValueError("全局摄像头未返回画面")

    monkeypatch.setattr(sort, "_test_frame", unavailable)
    reply = api.post("board/check", json=req)
    assert reply.status_code == 409
    assert "未返回画面" in reply.json()["detail"]
    assert "raw_image" not in reply.json()
