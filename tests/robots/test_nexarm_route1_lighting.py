"""Offline verification of Route-1 lighting, move-proof white balance and dual-camera YOLO-Seg."""

from __future__ import annotations

import json
import math
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from studio.backend import (
    color_sort,
    color_vision,
    seg_perception,
    seg_runtime,
    seg_train,
    table_config,
    table_sim,
    table_vision,
)

pytestmark = pytest.mark.base


def _r1_neutral_cfg() -> dict:
    cfg = table_config.r1_template()
    cfg["table"].update(contest_stones=True, contest_third="taupe")
    for profile in cfg["table"]["profiles"].values():
        profile["board_neutral"] = True
    return cfg


@pytest.mark.parametrize(("shift", "angle"), [(-22, 0), (0, 0), (24, 0), (14, 1)])
def test_front_board_neutral_survives_camera_move_and_dead_gray_roi(shift: int, angle: int) -> None:
    cfg = _r1_neutral_cfg()
    sim = table_sim.TableSimulation(cfg)
    sim.shift = shift
    sim.set_stones([("green", [152, -148]), ("red", [218, -108])])
    raw = sim.render_front()
    # Simulate the fixed gray_roi falling off-board onto a dark desk after moving the camera.
    u, v, w, h = cfg["table"]["profiles"]["front_pick"]["gray_roi"]
    raw[v : v + h, u : u + w] = (5, 4, 6)
    # Also add a harsh fluorescent glare bar across one band of the board.
    raw[240:310, 420:448] = 254

    # Legacy mode (board_neutral=False) fails immediately when gray_roi lands on dark pixels.
    legacy = deepcopy(cfg)
    for p in legacy["table"]["profiles"].values():
        p["board_neutral"] = False
    with pytest.raises(ValueError, match="光照不足"):
        table_vision.prepare_front(raw, legacy)

    # Board-neutral mode tracks blank R1 board patches via live ArUco pose.
    view, runtime, board, quality = table_vision.prepare_front(raw, cfg)
    assert quality["front_pick"]["ok"] and quality["front_pick"]["reference_source"] == "front_board"
    assert quality["front_place"]["ok"] and quality["front_place"]["reference_source"] == "front_board"
    assert "gray_quad_uv" in quality["front_pick"]
    assert board["max_error_mm"] <= cfg["table"]["board_tol_mm"]
    scene = color_vision.scan(view, runtime, "green")
    assert not scene["reason"] and scene["stone"]["xy"] == pytest.approx([152, -148], abs=2.5)


def test_front_board_neutral_allows_pick_zone_over_old_gray_roi_and_rejects_bad_lighting() -> None:
    cfg = _r1_neutral_cfg()
    sim = table_sim.TableSimulation(cfg)
    sim.set_stones([("green", [185, -130])])
    raw = sim.render_front()
    # Point legacy gray_roi straight into the projected pick area.
    board = table_vision.locate(raw, cfg["table"])
    k, dist = table_vision._camera(cfg["table"])
    pick_uv = cv2.projectPoints(
        np.array([[185.0, -130.0, cfg["table"]["stone_height_mm"]]]),
        np.asarray(board["rvec"]),
        np.asarray(board["tvec"]),
        k,
        dist,
    )[0][0, 0]
    cfg["table"]["profiles"]["front_pick"]["gray_roi"] = [int(pick_uv[0]) - 8, int(pick_uv[1]) - 8, 16, 16]
    # Must not fail with "灰块与搜索区域重叠" when board_neutral is active.
    _, _, _, quality = table_vision.prepare_front(raw, cfg)
    assert quality["front_pick"]["ok"] and quality["front_pick"]["reference_source"] == "front_board"

    # Truly dark or strongly tinted boards must still be rejected.
    with pytest.raises(ValueError, match="光照不足"):
        table_vision.prepare_front((raw // 5).astype(np.uint8), cfg)
    tinted = raw.copy()
    tinted[:, :, 0] = np.clip(tinted[:, :, 0].astype(np.int16) - 65, 0, 255).astype(np.uint8)
    tinted[:, :, 2] = np.clip(tinted[:, :, 2].astype(np.int16) + 55, 0, 255).astype(np.uint8)
    with pytest.raises(ValueError, match="偏色|不均匀|参考不足"):
        table_vision.prepare_front(tinted, cfg)


@pytest.mark.parametrize(
    ("board_bgr", "desc"),
    [
        ((74, 74, 74), "dim_ambient_without_led"),
        ((165, 185, 198), "warm_indoor_lamp"),
        ((198, 184, 166), "cool_led_cast"),
        ((222, 220, 219), "bright_white_board"),
    ],
)
def test_wrist_adaptive_white_balance_without_led_and_shadowed_gray_roi(board_bgr: tuple, desc: str) -> None:
    cfg = _r1_neutral_cfg()
    frame = np.full((480, 640, 3), board_bgr, dtype=np.uint8)
    # Paint a green jade in the center scaled with the ambient illumination.
    scale = np.asarray(board_bgr, dtype=float) / 128.0
    stone_bgr = tuple(int(np.clip(round(c * s), 0, 255)) for c, s in zip((72, 130, 65), scale, strict=True))
    cv2.circle(frame, (320, 240), 46, stone_bgr, -1)
    # Put black gripper fingers at the bottom and a dark shadow right over legacy gray_roi [516, 140].
    frame[340:, :170] = (4, 4, 4)
    frame[340:, 470:] = (4, 4, 4)
    frame[120:220, 480:620] = (12, 10, 14)

    norm, quality = table_vision.prepare_wrist(frame, cfg, "wrist_pick")
    assert quality["ok"], (desc, quality["reason"])
    assert quality["reference_source"] == "wrist_board_adaptive"
    assert quality["corrected_gray_bgr"] == pytest.approx([128, 128, 128], abs=4)
    report = color_vision.inspect_wrist(norm, "green", cfg=cfg, pick_align=True)
    assert report["ok"], (desc, report["error"])


@pytest.mark.parametrize("fault", ["dark", "colored_cover", "overexposed", "blurred"])
def test_wrist_adaptive_white_balance_still_rejects_unusable_frames(fault: str) -> None:
    cfg = _r1_neutral_cfg()
    frame = np.full((480, 640, 3), 130, dtype=np.uint8)
    cv2.circle(frame, (320, 240), 44, (65, 145, 60), -1)
    if fault == "dark":
        frame[:] = (12, 12, 12)
        cv2.circle(frame, (320, 240), 44, (20, 26, 20), -1)
    elif fault == "colored_cover":
        frame[:] = (40, 65, 205)
        cv2.circle(frame, (320, 240), 44, (65, 145, 60), -1)
    elif fault == "overexposed":
        frame[:120, :] = 255
    else:
        frame = cv2.GaussianBlur(frame, (31, 31), 9.0)
    with pytest.raises(ValueError):
        table_vision.prepare_wrist(frame, cfg, "wrist_pick")


def test_wrist_contest_shadow_recovery_fills_gripper_shadow_without_admitting_neutral_shadow() -> None:
    cfg = _r1_neutral_cfg()
    frame = np.full((480, 640, 3), 134, dtype=np.uint8)
    # Green contest stone whose center is darkened by the gripper shadow (V=26 < 34 cutoff).
    cv2.circle(frame, (320, 240), 54, (65, 118, 60), -1)
    cv2.circle(frame, (320, 240), 20, (14, 27, 13), -1)

    legacy = deepcopy(cfg)
    legacy["table"]["profiles"]["wrist_pick"]["board_neutral"] = False
    textured = color_vision.inspect_wrist(frame, "green", cfg=legacy, pick_align=True)
    assert textured["ok"] and not textured["masks"]["merged"][240, 320]

    recovered = color_vision.inspect_wrist(frame, "green", cfg=cfg, pick_align=True)
    assert recovered["ok"] and recovered["masks"]["merged"][240, 320]

    # Pure neutral dark shadow must still be rejected.
    shadow_only = np.full((480, 640, 3), 134, dtype=np.uint8)
    cv2.circle(shadow_only, (320, 240), 54, (28, 28, 28), -1)
    assert not color_vision.inspect_wrist(shadow_only, "green", cfg=cfg, pick_align=True)["ok"]


def test_multiclass_yolo_fusion_accepts_lighting_shifted_stone_while_blocking_conflicts_and_glare() -> None:
    region = np.full((140, 180), 255, dtype=np.uint8)
    mask = cv2.circle(np.zeros_like(region), (90, 70), 18, 255, -1)
    # Simulate a stone whose color shifted outside rigid HSV/Lab _RANGES under dim/shadowed lighting
    # (dark shaded green BGR=(24, 30, 26): V=30 < 34 cutoff -> 0% match in strict contest green/red/taupe HSV).
    view = np.full((140, 180, 3), 135, dtype=np.uint8)
    view[mask > 0] = (24, 30, 26)
    runtime = {"table": _r1_neutral_cfg()["table"]}
    assert not any(
        color_vision._stone_masks(view, cv2.cvtColor(view, cv2.COLOR_BGR2HSV), c, runtime, overhead=True)[0].any()
        for c in ("green", "red", "brown")
    )

    # 1. High-confidence multi-class YOLO prediction is accepted despite HSV dropout.
    high = [{"color": "green", "score": 0.88, "mask": mask}]
    masks, unknown = seg_perception._fuse(view, runtime, high, region)
    np.testing.assert_array_equal(masks["green"], mask)
    assert not unknown

    # 2. Low confidence (< 0.75) without HSV support stays unverified.
    low = [{"color": "green", "score": 0.62, "mask": mask}]
    masks_low, unknown_low = seg_perception._fuse(view, runtime, low, region)
    assert not masks_low["green"].any() and len(unknown_low) == 1

    # 3. Single-class model (color=None) without HSV support stays unverified.
    single = [{"color": None, "score": 0.95, "mask": mask}]
    masks_single, unknown_single = seg_perception._fuse(view, runtime, single, region)
    assert not any(m.any() for m in masks_single.values()) and len(unknown_single) == 1

    # 4. Explicit HSV conflict (clearly green stone predicted as red) stays rejected.
    green_view = np.full((140, 180, 3), 135, dtype=np.uint8)
    green_view[mask > 0] = table_sim.PAINT["green"]
    conflict = [{"color": "red", "score": 0.96, "mask": mask}]
    masks_c, unknown_c = seg_perception._fuse(green_view, runtime, conflict, region)
    assert not masks_c["red"].any() and len(unknown_c) >= 1

    # 5. Foreign yellow object misclassified as green stays rejected.
    yellow_view = np.full((140, 180, 3), 135, dtype=np.uint8)
    yellow_view[mask > 0] = table_sim.PAINT["yellow"]
    masks_y, unknown_y = seg_perception._fuse(yellow_view, runtime, high, region)
    assert not masks_y["green"].any() and len(unknown_y) >= 1

    # 6. Neutral bright highlight / glare stays rejected even at score=0.96.
    glare_view = np.full((140, 180, 3), 140, dtype=np.uint8)
    glare_view[mask > 0] = (195, 195, 195)
    masks_g, unknown_g = seg_perception._fuse(glare_view, runtime, [{"color": "green", "score": 0.96, "mask": mask}], region)
    assert not masks_g["green"].any() and len(unknown_g) >= 1


def test_seg_train_tracks_front_and_wrist_active_models_independently(tmp_path: Path, monkeypatch) -> None:
    store = seg_train.SegTrain(tmp_path)
    assert store.active() == "opencv"
    assert store.active("wrist") == "opencv"
    assert store.status()["wrist_active"] == "opencv"

    fake_a = "a" * 32
    fake_b = "b" * 32
    monkeypatch.setattr(store, "load_runtime", lambda mid, activating=False: ((mid,), {"id": mid}, object()))
    front_loaded, wrist_loaded = [], []
    store.activate(fake_a, lambda *args: front_loaded.append(args[1]["id"]), target="front")
    assert store.active("front") == fake_a
    assert store.active("wrist") == "opencv"
    assert front_loaded == [fake_a]

    store.activate(fake_b, lambda *args: wrist_loaded.append(args[1]["id"]), target="wrist")
    assert store.active("front") == fake_a
    assert store.active("wrist") == fake_b
    assert wrist_loaded == [fake_b]

    # Rolling back wrist to OpenCV preserves front selection.
    store.activate("opencv", target="wrist")
    assert store.active("front") == fake_a
    assert store.active("wrist") == "opencv"
    assert store.status()["wrist_previous"] == fake_b


def test_seg_api_supports_wrist_capture_and_wrist_activation(tmp_path: Path) -> None:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from studio.backend import seg_data

    data = seg_data.SegData(tmp_path)
    train = seg_train.SegTrain(tmp_path)
    seg = seg_runtime.Segmenter(train)
    calls: list[str] = []
    imgs = {
        "wrist": np.full((480, 640, 3), 120, np.uint8),
        "front": np.full((480, 640, 3), 135, np.uint8),
    }
    sorting = SimpleNamespace(
        state={"config": {}},
        segmenter=seg,
        seg_image=lambda cam="front": (calls.append(cam) or ("1", imgs[cam])),
        require_saved=lambda cfg: None,
    )
    app = FastAPI()
    app.include_router(seg_data.router(data))
    app.include_router(seg_train.router(train, seg.prepare_loaded, seg.prepare_loaded_wrist))
    app.include_router(seg_runtime.router(data, sorting))
    client = TestClient(app)

    r1 = client.post("/api/seg/capture", json={"session": "w1", "split": "train", "camera": "wrist"})
    assert r1.status_code == 200, r1.text
    assert r1.json()["meta"]["camera"] == "wrist" and r1.json()["name"].startswith("wrist-")
    assert calls == ["wrist"]

    r2 = client.post("/api/seg/capture", json={"session": "f1", "split": "train"})
    assert r2.status_code == 200, r2.text
    assert r2.json()["meta"]["camera"] == "front" and r2.json()["name"].startswith("front-")

    st = client.get("/api/seg/status").json()
    assert st["active"] == "opencv" and st["wrist_active"] == "opencv"
    assert client.post("/api/seg/activate", json={"model_id": "opencv", "target": "wrist"}).status_code == 200


class _MockWristYOLO:
    """Synthetic wrist YOLO-Seg engine detecting a stone even under extreme lighting shift."""

    def __init__(self, *, single_class: bool = True, obstacle: list | None = None):
        self.single_class = single_class
        self.obstacle = obstacle
        self.calls = 0

    def active(self) -> str:
        return "opencv"

    def active_wrist(self) -> str:
        return "w" * 32

    def prepare_active(self) -> None:
        pass

    def prepare_active_wrist(self) -> None:
        pass

    def predict_wrist(self, image: np.ndarray, model_id: str) -> list[dict]:
        assert model_id == "w" * 32
        self.calls += 1
        # Detect the dark non-background stone blob (excluding near-black gripper fingers < 35).
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        bg = float(np.median(gray[:90, 40:600]))
        fg = ((np.abs(gray.astype(np.int16) - bg) >= 24) & (gray >= 38)).astype(np.uint8) * 255
        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        rows = []
        for c in contours:
            if cv2.contourArea(c) >= 200:
                rows.append(
                    {
                        "color": None if self.single_class else "green",
                        "score": 0.94,
                        "points": c[:, 0].tolist(),
                    }
                )
        if self.obstacle is not None:
            rows.append({"color": "obstacle", "score": 0.85, "points": self.obstacle})
        return rows


def test_wrist_yolo_accepts_desaturated_and_soft_boundaries_but_checks_obstacles() -> None:
    cfg = _r1_neutral_cfg()
    # Completely desaturated dark stone that fails HSV/Lab completely.
    raw = np.full((480, 640, 3), 145, dtype=np.uint8)
    cv2.circle(raw, (325, 236), 44, (52, 52, 52), -1)

    assert not color_vision.inspect_wrist(raw, "green", cfg=cfg, pick_align=True)["ok"]

    engine = _MockWristYOLO(single_class=True)
    rep = color_vision.inspect_wrist(raw, "green", cfg=cfg, pick_align=True, raw_frame=raw, segmenter=engine)
    assert rep["ok"] and rep["detector"] == "yolo" and engine.calls == 1
    assert rep["selected"][0] == pytest.approx([325, 236], abs=1.5)

    # Frame quality is checked at acquisition. A confident mask can have a soft edge.
    blurred = cv2.GaussianBlur(raw, (31, 31), 8.0)
    rep_blur = color_vision.inspect_wrist(blurred, "green", cfg=cfg, pick_align=True, raw_frame=blurred, segmenter=engine)
    assert rep_blur["ok"] and rep_blur["selected"][0] == pytest.approx([325, 236], abs=1.5)

    # Overlapping obstacle must reject grasp.
    obs_engine = _MockWristYOLO(single_class=True, obstacle=[[300, 210], [350, 210], [350, 260], [300, 260]])
    rep_obs = color_vision.inspect_wrist(raw, "green", cfg=cfg, pick_align=True, raw_frame=raw, segmenter=obs_engine)
    assert not rep_obs["ok"] and rep_obs["reject_code"] == "obstacle_overlap"


def test_r1_hover_yolo_succeeds_under_dim_shifted_light() -> None:
    """Use wrist YOLO-Seg at hover even when wrist HSV fails completely."""
    cfg = _r1_neutral_cfg()
    sim = table_sim.TableSimulation(cfg)
    sim.set_stones([("green", [185, -130])])
    # Render a desaturated olive-gray stone on the wrist view under dim warm room light
    # (traditional HSV drops out).
    orig_wrist_render = sim.wrist.render
    observed = []

    def shifted_wrist() -> np.ndarray:
        observed.append(sim.result["step"])
        img = orig_wrist_render()
        # Shift lighting warm & dimmer and desaturate the stone pixels on wrist only.
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        stone = hsv[:, :, 1] > 45
        out = np.clip(img.astype(np.float32) * np.array([0.76, 0.84, 0.92]), 0, 255).astype(np.uint8)
        out[stone] = (46, 52, 50)
        return out

    sim.wrist.render = shifted_wrist
    engine = _MockWristYOLO(single_class=True)
    sim.segmenter = engine
    report = sim.run()
    assert report["phase"] == "completed", report["message"]
    # The strict hover check reads a stationary pair before closing once.
    assert engine.calls >= 2 and observed.count("夹爪视觉纠偏") == 2
    assert not {"下降至观察高度", "近距复核", "下降抓取"}.intersection(observed)
    assert sim.grasp_attempts == sim.release_count == 1
    event = sim.release_events[0]
    assert event["detached"] and event["grasp_z_actual"] == pytest.approx(cfg["pick_z"], abs=.4)
    assert math.dist(event["drop_xy"], sim.destination) + sim.table["stone_radius_mm"] < color_vision.DROP_RADIUS_MM


def test_real_color_sort_config_is_valid_and_passes_real_r1_photo() -> None:
    cfg_path = Path(__file__).resolve().parents[2] / "studio" / "data" / "color_sort.json"
    if not cfg_path.exists():
        pytest.skip("color_sort.json not present")
    saved = json.loads(cfg_path.read_text(encoding="utf-8"))
    validated = color_sort.validate_config(color_sort.SortConfig.model_validate(saved["config"]))
    assert all(p.get("board_neutral") is True for p in validated["table"]["profiles"].values())

    sample_photo = (
        Path(__file__).resolve().parents[2]
        / "studio"
        / "data"
        / "auto_capture"
        / "2026-12-29"
        / "front"
        / "114533_172874_round_start_7a664a4a.png"
    )
    if sample_photo.exists():
        raw = cv2.imread(str(sample_photo))
        assert raw is not None
        # Even if we destroy the old fixed gray_roi [471, 85], real R1 photo still registers cleanly!
        raw[85:101, 471:487] = (4, 4, 4)
        _, _, board, quality = table_vision.prepare_front(raw, validated)
        assert board["max_error_mm"] <= validated["table"]["board_tol_mm"]
        assert quality["front_pick"]["ok"] and quality["front_pick"]["reference_source"] == "front_board"


def test_real_20261230_glare_and_colored_trays_pass_with_default_7pct_clip_limit() -> None:
    """Replay the real 2026-12-30 live field captures (18% pick glare + 3 colored bowls)."""
    from studio.backend import fixed_vision, seg_light

    studio = Path(__file__).resolve().parents[2] / "studio"
    cfg_path = studio / "data" / "color_sort.json"
    f1 = studio / "data" / "auto_capture" / "2026-12-30" / "front" / "085654_130303_failure_7287119d.png"
    f2 = studio / "data" / "auto_capture" / "2026-12-30" / "front" / "085758_087362_failure_7a51c910.png"
    if not (cfg_path.exists() and f1.exists() and f2.exists()):
        pytest.skip("2026-12-30 live field captures not present")
    saved = json.loads(cfg_path.read_text(encoding="utf-8"))
    # Reuse the camera calibration, not the operator's last competition switch.
    saved["config"]["collision_only_mode"] = False
    cfg = color_sort.validate_config(color_sort.SortConfig.model_validate(saved["config"]))
    assert cfg["table"]["profiles"]["front_pick"]["max_clip_pct"] == 7
    assert cfg["table"].get("colored_trays") is True

    imgs = [cv2.imread(str(f1)), cv2.imread(str(f2))]
    for seq in ([imgs[0]] * 5, [imgs[1]] * 5, [imgs[0], imgs[1], imgs[0], imgs[1], imgs[1]]):
        sample = table_vision.sample_front(iter(seq).__next__, cfg["table"])
        view, rt, board, quality = table_vision.prepare_front(sample, cfg)
        assert board["max_error_mm"] <= cfg["table"]["board_tol_mm"]
        assert quality["front_pick"]["ok"] and quality["front_pick"]["reflection_verified"]
        assert quality["front_pick"]["glare_excluded_clip_pct"] <= 1.0
        assert "_glare" in rt and cv2.countNonZero(rt["_glare"]) > 2000

        # seg_light must also pass with verified glare excluded so YOLO-Seg is never blocked.
        light = seg_light.calibrate(view, rt)
        assert light["ok"], light["reason"]
        assert light["zones"]["pick"]["ok"] and light["zones"]["pick"]["clip_pct"] == 0.0

        # Slots 1 (purple) and 2 (pink) are empty bowls; slot 3 (green bowl) holds the rose-purple stone.
        slots = fixed_vision.observed_slots(view, rt)
        assert [s["state"] for s in slots] == ["empty", "empty", "occupied"]
        assert slots[2]["color"] == "red"

        # Both green and taupe (brown) stones in the pick zone are detected cleanly on every burst!
        green_scene, _ = color_sort.preview(sample, cfg, "green")
        assert not green_scene["reason"] and green_scene["stone"] is not None
        assert green_scene["stone"]["xy"] == pytest.approx([161.2, -162.5], abs=2.5)

        brown_scene, _ = color_sort.preview(sample, cfg, "brown")
        assert brown_scene["stone"] is not None
        assert brown_scene["stone"]["xy"] == pytest.approx([207.2, -115.0], abs=2.5)
        assert "落点已被占用" in brown_scene["reason"]

        fast, _ = color_sort.preview(sample, {**cfg, "collision_only_mode": True}, "brown")
        assert not fast["reason"] and fast["stone"] is not None
        assert any("落点已被占用" in warning for warning in fast["warnings"])


def test_colored_trays_detect_empty_occupied_same_color_and_obstruction() -> None:
    """Synthetic colored trays must allow empty bowls and reject stones, covers, or dark lenses."""
    from studio.backend import fixed_vision

    cfg = _r1_neutral_cfg()
    cfg["table"]["colored_trays"] = True
    sim = table_sim.TableSimulation(cfg)
    sim.set_stones([("green", [185, -130])])
    raw = sim.render_front()
    view, rt, _, _ = table_vision.prepare_front(raw, cfg)

    # Paint three colored matte bowls onto slots 1, 2, 3 (purple with shading, pink, light green).
    tray_colors = {1: (116, 98, 111), 2: (106, 112, 133), 3: (96, 114, 105)}
    slot_centers = {}
    for slot in rt["table"]["destinations"]:
        sid = slot["id"]
        scfg = {**rt, "place": rt["drop_zones"][sid], "table": {**rt["table"], "fixed_drop": {"xy": slot["xy"]}}}
        dest, _, area = fixed_vision._area(scfg, geometry_only=True)
        cx, cy = map(int, np.rint(dest["uv"]))
        slot_centers[sid] = (cx, cy)
        cv2.circle(view, (cx, cy), 34, tray_colors[sid], -1)
    # Add realistic directional shading tilt across slot 1 bowl.
    cx1, cy1 = slot_centers[1]
    yy, xx = np.mgrid[cy1 - 32 : cy1 + 32, cx1 - 32 : cx1 + 32]
    ramp = np.clip((xx - cx1) * 0.45, -14, 14).astype(np.int16)
    patch = view[cy1 - 32 : cy1 + 32, cx1 - 32 : cx1 + 32].astype(np.int16)
    disk = (xx - cx1) ** 2 + (yy - cy1) ** 2 <= 30 ** 2
    patch[disk] = np.clip(patch[disk] + ramp[disk, None], 0, 255)
    view[cy1 - 32 : cy1 + 32, cx1 - 32 : cx1 + 32] = patch.astype(np.uint8)

    # All three empty colored bowls pass!
    slots = fixed_vision.observed_slots(view, rt)
    assert [s["state"] for s in slots] == ["empty", "empty", "empty"]
    fixed_vision.require_empty(view, rt)

    # Placing a dark stone inside the green bowl (slot 3) marks it occupied.
    cx3, cy3 = slot_centers[3]
    occupied = view.copy()
    cv2.circle(occupied, (cx3 + 3, cy3 - 2), 11, (72, 47, 86), -1)
    slots_occ = fixed_vision.observed_slots(occupied, rt)
    assert [s["state"] for s in slots_occ] == ["empty", "empty", "occupied"]
    assert slots_occ[2]["color"] == "red"

    # Covering slot 1 with a dark object or big foreign stripe rejects it cleanly.
    covered = view.copy()
    cv2.rectangle(covered, (cx1 - 24, cy1 - 24), (cx1 + 24, cy1 + 24), (18, 18, 18), -1)
    assert fixed_vision.observed_slots(covered, rt)[0]["obstruction"] is True
    with pytest.raises(ValueError, match="实体盘"):
        fixed_vision.require_empty(covered, rt)

