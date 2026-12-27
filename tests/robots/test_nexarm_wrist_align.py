"""Offline replay, synthetic edge cases, sample archival and joint sims for Step-9 wrist alignment."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import cv2
import numpy as np
import pytest

from lerobot.motors.nexarm.nexarm import CMD_WRITE_POS
from studio.backend import color_vision as vision, table_evidence
from studio.backend.table_config import fixed_template
from studio.backend.vision_samples import VisionSampleStore
from tests.robots.test_nexarm_contest_joint import STONES, _approve, _wait
from tests.robots.test_nexarm_fixed_joint import _approval, fixed, rig  # noqa: F401

pytestmark = pytest.mark.base

SCREENSHOT = Path(__file__).resolve().parents[4] / "docs" / "optimize" / "NexArm-20261225-143327-wrist.png"
CROP_Y, CROP_X, CROP_H, CROP_W = 223, 1372, 455, 606


def _fixed_cfg(*, numbered: bool = False) -> dict:
    cfg = fixed_template()
    cfg["table"]["fixed_drop"]["xy"] = [13.6, -179.3]
    if numbered:
        cfg["table"]["destinations"] = [
            {"id": 1, "color": "green", "xy": [13.6, -179.3]},
            {"id": 2, "color": "red", "xy": [-50.0, -250.0]},
        ]
    return cfg


def _veined_dark_jade(
    center: tuple[int, int] = (320, 240),
    *,
    radius: int = 72,
    vein_side: str = "bottom",
    side_light: bool = False,
    notch_side: str | None = None,
    circular: bool = False,
    with_fingers: bool = True,
) -> np.ndarray:
    """Render a realistic mottled dark-green jade with pale green mineral veins on a white board."""
    yy, xx = np.mgrid[0:480, 0:640]
    if side_light:
        # Reproduce the 75-level overhead board illumination gradient + faint upper cast shadow.
        level = np.clip(92 + 74 * (yy / 479.0) + 12 * (xx / 639.0 - 0.5), 75, 178).astype(np.uint8)
        frame = np.dstack([level + 2, level - 2, level])
        shadow = np.zeros((480, 640), np.uint8)
        cv2.ellipse(shadow, (center[0] - 8, center[1] - radius - 14), (radius - 10, 26), 0, 0, 360, 48, -1)
        shadow = cv2.GaussianBlur(shadow, (31, 31), 7)
        frame = cv2.subtract(frame, cv2.merge([shadow] * 3))
    else:
        frame = np.full((480, 640, 3), (138, 134, 136), dtype=np.uint8)

    cx, cy = center
    stone = np.zeros((480, 640), np.uint8)
    if circular:
        cv2.circle(stone, (cx, cy), radius, 255, -1)
    else:
        pts = np.array(
            [
                [cx - int(radius * 0.96), cy - int(radius * 0.18)],
                [cx - int(radius * 0.52), cy - int(radius * 0.92)],
                [cx + int(radius * 0.42), cy - int(radius * 0.86)],
                [cx + int(radius * 0.95), cy - int(radius * 0.22)],
                [cx + int(radius * 0.82), cy + int(radius * 0.68)],
                [cx + int(radius * 0.12), cy + int(radius * 0.94)],
                [cx - int(radius * 0.68), cy + int(radius * 0.72)],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(stone, [pts], 255)

    # Dark mottled emerald jade interior (real core gray < 28 so _stone_mask cannot swallow it).
    rng = np.random.default_rng(20261225)
    dark_tex = np.zeros((480, 640, 3), np.uint8)
    dark_tex[:, :, 0] = rng.integers(5, 13, size=(480, 640), dtype=np.uint8)
    dark_tex[:, :, 1] = rng.integers(14, 27, size=(480, 640), dtype=np.uint8)
    dark_tex[:, :, 2] = rng.integers(3, 10, size=(480, 640), dtype=np.uint8)
    frame[stone > 0] = dark_tex[stone > 0]

    # Add deep U-shaped low-saturation pale-green mineral veins matching the exact 14:33:27
    # pocket#20 BGR=(82, 83, 75) (H=85, S=24, Lab a=125, G-R=+8): dropped by baseline
    # wrist_mask (leaving solidity < 0.80 with dark lobes on both sides), recovered by pick_align.
    vein = np.zeros((480, 640), np.uint8)
    offsets = {
        "bottom": (0, int(radius * 0.64), (int(radius * 0.42), int(radius * 0.66))),
        "top": (0, -int(radius * 0.64), (int(radius * 0.42), int(radius * 0.66))),
        "left": (-int(radius * 0.64), 0, (int(radius * 0.66), int(radius * 0.42))),
        "right": (int(radius * 0.64), 0, (int(radius * 0.66), int(radius * 0.42))),
    }
    ox, oy, axes = offsets[vein_side]
    cv2.ellipse(vein, (cx + ox, cy + oy), axes, 0, 0, 360, 255, -1)
    cv2.ellipse(
        vein,
        (cx + int(radius * 0.68), cy - int(radius * 0.05)),
        (int(radius * 0.52), int(radius * 0.34)),
        0,
        0,
        360,
        255,
        -1,
    )
    vein &= stone
    frame[vein > 0] = (82, 83, 75)

    # Optional real small physical notch cut back to board color on one edge.
    if notch_side is not None:
        bg = (138, 134, 136)
        n_pos = {
            "top": (cx + int(radius * 0.25), cy - int(radius * 0.82)),
            "bottom": (cx - int(radius * 0.25), cy + int(radius * 0.82)),
            "left": (cx - int(radius * 0.85), cy + int(radius * 0.15)),
            "right": (cx + int(radius * 0.85), cy - int(radius * 0.15)),
        }[notch_side]
        cv2.circle(frame, n_pos, int(radius * 0.18), bg, -1)

    if with_fingers:
        # Black gripper fingers at bottom corners, cleanly separated from stone.
        cv2.fillPoly(frame, [np.array([[0, 395], [140, 330], [175, 479], [0, 479]], np.int32)], (2, 1, 0))
        cv2.fillPoly(frame, [np.array([[639, 395], [500, 330], [465, 479], [639, 479]], np.int32)], (2, 1, 0))
    return frame


def test_screenshot_replay_baseline_and_vein_recovery() -> None:
    """Replay the 14:33:27 cropped screenshot across 45 crop/interpolation variants."""
    if not SCREENSHOT.exists():
        pytest.skip("14:33:27 local screenshot PNG not present on this machine")
    full = cv2.imread(str(SCREENSHOT))
    assert full is not None and full.shape[:2] == (1491, 2553)
    cfg = _fixed_cfg()

    nominal = cv2.resize(
        full[CROP_Y : CROP_Y + CROP_H, CROP_X : CROP_X + CROP_W], (640, 480), interpolation=cv2.INTER_LINEAR,
    )
    # 1. Baseline reproduces solidity failure WITHOUT short-circuiting sharpness.
    base_report = vision.inspect_wrist(nominal, "green", cfg=cfg, pick_align=False)
    assert not base_report["ok"]
    assert base_report["reject_code"] == "shape_solidity"
    assert "完整度" in base_report["error"] and "模糊" not in base_report["error"]
    assert len(base_report["candidates"]) == 1
    cand = base_report["candidates"][0]
    assert 0.75 < cand["solidity"] < 0.80
    assert cand["aspect"] < 2.4 and cand["rect_fill"] >= 0.50
    assert cand["sharp_ok"] and cand["edge_median"] >= 22

    # 2. Scoped pick_align recovery passes across all 45 crop/interpolation combinations.
    interps = (cv2.INTER_NEAREST, cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_AREA, cv2.INTER_LANCZOS4)
    centers = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            crop = full[CROP_Y + dy : CROP_Y + dy + CROP_H, CROP_X + dx : CROP_X + dx + CROP_W]
            for interp in interps:
                img = cv2.resize(crop, (640, 480), interpolation=interp)
                rep = vision.inspect_wrist(img, "green", cfg=cfg, pick_align=True)
                assert rep["ok"], (dx, dy, interp, rep["error"])
                assert len(rep["candidates"]) == 1
                item = rep["candidates"][0]
                assert item["solidity"] >= 0.85 and item["rect_fill"] >= 0.70 and item["aspect"] < 1.2
                assert item["sharp_ok"] and item["center_filled"]
                centers.append(item["center_uv"])
    spread = np.ptp(np.asarray(centers), axis=0)
    assert spread[0] < 4.0 and spread[1] < 4.0

    # 3. A pickup screenshot is not holding evidence or proof of a landing.
    assert not vision.holding(nominal, cfg, "green")
    with pytest.raises(ValueError):
        table_evidence.wrist_landing(nominal, cfg, {"radius_mm": 18, "color": "green"}, [90, 0, 45], 0)


@pytest.mark.parametrize(
    ("kwargs", "numbered"),
    [
        ({"vein_side": "bottom", "side_light": True}, False),
        ({"vein_side": "left", "side_light": True, "notch_side": "top"}, False),
        ({"vein_side": "right", "notch_side": "bottom"}, True),
        ({"vein_side": "top", "notch_side": "right"}, True),
        ({"vein_side": "bottom", "circular": True}, False),
    ],
)
def test_synthetic_veined_jade_positives(kwargs: dict, numbered: bool) -> None:
    cfg = _fixed_cfg(numbered=numbered)
    frame_a = _veined_dark_jade((320, 236), **kwargs)
    frame_b = _veined_dark_jade((321, 237), **kwargs)
    # In numbered mode, add an equally coloured stone outside the 18 mm aim radius (> 90 px away).
    if numbered:
        cv2.circle(frame_a, (100, 120), 26, (62, 167, 38), -1)
        cv2.circle(frame_b, (100, 120), 26, (62, 167, 38), -1)
    obs_a, rep_a = vision.correction_report(frame_a, cfg, "green", 0.0, pick_align=True)
    obs_b, rep_b = vision.correction_report(frame_b, cfg, "green", 0.0, pick_align=True)
    assert rep_a["ok"] and rep_b["ok"]
    assert math.dist(obs_a["delta"], obs_b["delta"]) < 1.0
    uv_a = obs_a["uv"]
    assert rep_a["masks"]["merged"][round(uv_a[1]), round(uv_a[0])] > 0
    assert math.dist(uv_a, (320, 236)) < 14


@pytest.mark.parametrize(
    ("fault", "expected_code"),
    [
        ("two_close_10px", "duplicate"),
        ("duplicate", "duplicate"),
        ("finger_center", None),
        ("central_hole", "center_empty"),
        ("true_blur", "blur"),
        ("edge_clipped", "clipped_or_large"),
        ("shadow_only", "missing"),
    ],
)
def test_wrist_align_negative_cases(fault: str, expected_code: str | None) -> None:
    cfg = _fixed_cfg()
    if fault == "two_close_10px":
        frame = np.full((480, 640, 3), (138, 134, 136), dtype=np.uint8)
        cv2.circle(frame, (240, 240), 45, (14, 28, 12), -1)
        cv2.circle(frame, (340, 240), 45, (14, 28, 12), -1)  # 10 px gap
    elif fault == "duplicate":
        frame = _veined_dark_jade((240, 230), radius=54)
        cv2.circle(frame, (410, 230), 34, (62, 167, 38), -1)
    elif fault == "finger_center":
        frame = _veined_dark_jade((320, 240))
        cv2.rectangle(frame, (292, 210), (348, 479), (2, 1, 0), -1)
    elif fault == "central_hole":
        frame = _veined_dark_jade((320, 240))
        cv2.circle(frame, (320, 240), 22, (138, 134, 136), -1)
    elif fault == "true_blur":
        frame = cv2.GaussianBlur(_veined_dark_jade((320, 240)), (29, 29), 7.5)
    elif fault == "edge_clipped":
        frame = _veined_dark_jade((320, 60), radius=64)
    else:  # shadow_only
        frame = np.full((480, 640, 3), (138, 134, 136), dtype=np.uint8)
        cv2.circle(frame, (320, 240), 70, (66, 64, 66), -1)

    report = vision.inspect_wrist(frame, "green", cfg=cfg, pick_align=True)
    assert not report["ok"], (fault, report)
    if expected_code is not None:
        assert report["reject_code"] == expected_code, (fault, report["reject_code"], report["error"])
    with pytest.raises(vision.WristVisionError):
        vision.wrist_center(frame, cfg, "green", pick_align=True)


def test_transport_keeps_its_own_size_box_and_detachment_requirements() -> None:
    """Mineral veins can contribute to shape, never substitute for the phase-specific evidence."""
    cfg = _fixed_cfg()
    veined = _veined_dark_jade((320, 240), radius=74, vein_side="bottom", side_light=True, circular=True)
    # Confirm baseline fails solidity while pick_align passes.
    base_rep = vision.inspect_wrist(veined, "green", cfg=cfg, pick_align=False)
    pick_rep = vision.inspect_wrist(veined, "green", cfg=cfg, pick_align=True)
    assert not base_rep["ok"] and base_rep["reject_code"] == "shape_solidity"
    assert pick_rep["ok"]
    stone = {"radius_mm": 18, "color": "green"}
    tcp = [13.6, -179.3, 45.0]
    xy, near = table_evidence.wrist_landing(veined, cfg, stone, tcp, 0)
    assert xy == pytest.approx(tcp[:2], abs=0.5)
    assert not vision.holding(veined, cfg, "green")  # exceeds hold_box
    with pytest.raises(ValueError, match="尺寸不符"):
        table_evidence.wrist_landing(veined, cfg, {**stone, "radius_mm": 6}, tcp, 0)
    with pytest.raises(ValueError, match="偏离 B 点"):
        table_evidence.wrist_landing(veined, cfg, stone, [50, -179.3, 45], 0)
    with pytest.raises(ValueError, match="未缩小"):
        table_evidence.wrist_detached(veined, cfg, "green", near)


def test_vision_sample_store_resilience(tmp_path: Path) -> None:
    """Verify atomic write, whitelisted metadata, queue-full, quota-full and permission errors."""
    cfg = _fixed_cfg()
    cfg["secret_token"] = "MUST_NOT_LEAK"
    img = _veined_dark_jade((320, 240))
    rep = vision.inspect_wrist(img, "green", cfg=cfg, pick_align=True)

    # 1. Normal write + atomic directory + whitelisted metadata.
    store = VisionSampleStore(tmp_path / "samples", enabled=True, min_free_bytes=0)
    eid = store.record_wrist(
        step="夹爪视觉纠偏",
        frame_role="first",
        color="green",
        raw_frame=img,
        norm_frame=img,
        report=rep,
        outcome="ok",
        confirm_captured=True,
        delta_mm=[0.5, -0.4],
        iteration=1,
        calibration_id="abc123",
        cfg=cfg,
    )
    assert eid and store.flush(5.0)
    matches = list((tmp_path / "samples").glob(f"*/{eid}"))
    assert len(matches) == 1
    folder = matches[0]
    for name in ("raw_wrist.png", "norm_wrist.png", "mask_base.png", "mask_dark.png", "mask_vein.png", "mask_merged.png", "overlay.png", "meta.json"):
        assert (folder / name).exists(), name
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    assert meta["event_id"] == eid and meta["confirm_captured"] is True
    assert "secret_token" not in json.dumps(meta)
    assert len(meta["candidates"]) == 1 and meta["candidates"][0]["solidity"] >= 0.82
    store.close()

    # 2. Quota limit pauses gracefully without raising or deleting existing samples.
    quota = VisionSampleStore(tmp_path / "samples", enabled=True, max_bytes=1, min_free_bytes=0)
    quota.record_wrist(
        step="夹爪视觉纠偏", frame_role="first", color="green", raw_frame=img, norm_frame=img, report=rep, outcome="error",
    )
    assert quota.flush(5.0)
    st = quota.status()
    assert st["paused"] and "容量上限" in st["last_error"]
    assert folder.exists()  # Existing samples retained.
    quota.close()

    # 3. Unwritable path (file where directory expected) pauses gracefully without raising.
    blocker = tmp_path / "blocked_file"
    blocker.write_text("not a dir", encoding="utf-8")
    broken = VisionSampleStore(blocker / "nested", enabled=True, min_free_bytes=0)
    broken.record_wrist(
        step="夹爪视觉纠偏", frame_role="first", color="green", raw_frame=img, norm_frame=img, report=rep, outcome="error",
    )
    assert broken.flush(5.0)
    assert broken.status()["paused"] and broken.status()["last_error"]
    broken.close()

    # 4. Bounded queue overflow drops without blocking.
    tiny = VisionSampleStore(tmp_path / "tiny", enabled=False, queue_size=1)
    assert tiny.record_wrist(step="夹爪视觉纠偏", frame_role="first", color="green", raw_frame=img, norm_frame=img) is None


def _veined_projection(image, paint, step, side_light, seen):
    """Paint the same mineral texture at the simulator's current stone projection."""
    mask = np.all(image == paint, axis=2).astype(np.uint8)
    if not mask.any():
        return image
    uv, radius = cv2.minEnclosingCircle(cv2.findNonZero(mask))
    r = 64 if step in {"夹爪视觉纠偏", "下降至观察高度", "近距复核", "下降抓取"} else round(radius)
    seen[step] = r
    frame = _veined_dark_jade(tuple(map(round, uv)), radius=r, circular=True, side_light=side_light)
    if not side_light:
        frame[np.all(frame == (138, 134, 136), axis=2)] = 128
    return frame


def _setup_folded_veined(rig, fixed, monkeypatch, *, numbered, side_light, seen):  # noqa: F811
    """Keep the veined dark-green jade throughout pickup, transport and withdrawal."""
    fixed.cfg["table"]["unfold"] = {"left_mm": 300.0, "height_mm": 500.0}
    fixed.cfg["table"]["start_ticks"] = [972, 3044, 1071, 2078, 2052, 1198]
    fixed.q = list(fixed.cfg["table"]["start_ticks"])
    rig.sim.step("POSE " + " ".join(map(str, fixed.q)))
    base_render = fixed.render_wrist

    def veined_wrist():
        return _veined_projection(base_render(), fixed.paint, rig.task.state["step"], side_light, seen)

    monkeypatch.setattr(fixed, "render_wrist", veined_wrist)
    if numbered:
        return _approve(rig, fixed, [STONES[0]], colors=["green"])
    assert rig.post("calibrate", config=fixed.cfg, confirmed=True).status_code == 200
    assert rig.post("auto", **_approval(rig)).status_code == 200
    return None


@pytest.mark.parametrize("numbered", [False, True])
@pytest.mark.parametrize("side_light", [False, True])
def test_folded_joint_veined_jade_single_b_and_contest_slot1(rig, fixed, monkeypatch, numbered, side_light) -> None:  # noqa: F811
    """Full folded-start joint C++ OEM sim through Step 9, descent checks, contact grasp and wrist delivery."""
    seen = {}
    slots = _setup_folded_veined(rig, fixed, monkeypatch, numbered=numbered, side_light=side_light, seen=seen)
    result = _wait(rig)
    assert result["phase"] == "completed", (
        result["step"], result["message"], fixed.pick_error, result.get("corrections"), fixed.pick.tolist(),
    )
    assert fixed.grasp_attempts == fixed.release_count == 1
    assert seen["试提核验"] == seen["松爪前复核"] == 45
    assert seen["夹爪复核落点"] > seen["确认脱爪"] > 45
    assert result["verification"]["cleared"] and result["verification"]["empty_frames"] == 2
    assert result["verification"]["tray_frames"] == 2
    target_xy = slots[0]["xy"] if slots else fixed.cfg["table"]["fixed_drop"]["xy"]
    assert math.dist(result["verification"]["landed_xy"], target_xy) + fixed.table["stone_radius_mm"] < 45

    # Verify alignment samples were archived asynchronously into the isolated tmp_path store.
    assert rig.task.samples.flush(5.0)
    st = rig.task.samples.status()
    assert st["saved_count"] >= 2 and not st["paused"]

    # Inspect actual C++ follower write packets: open -> close (contact hold) -> open at release.
    goals = [struct.unpack("<6h", data) for cmd, data in rig.sim.payloads if cmd == CMD_WRITE_POS]
    assert goals and goals[-1][5] == fixed.cfg["open_tick"]


@pytest.mark.parametrize(
    "fixed,fault", [
        ("corner", "first_hollow"), ("corner", "confirm_missing"), ("corner", "confirm_flat_blur"),
        ("corner", "confirm_swap"), ("corner", "same_center_swap"), ("r1", "same_center_swap"),
        ("corner", "split"), ("r1", "split"),
    ], indirect=["fixed"],
)
def test_step9_wrist_failure_stops_before_descent_and_archives_sample(rig, fixed, monkeypatch, fault: str) -> None:  # noqa: F811
    """Step-9 failures must never descend, close jaws or auto-resume, and must save exact diagnostics."""
    base_wrist = fixed.render_wrist
    base_front = fixed.render_front
    seen = {"align_calls": 0, "writes_at_step9": None}

    def render_wrist():
        step = rig.task.state["step"]
        if step == "夹爪视觉纠偏":
            seen["align_calls"] += 1
            if seen["writes_at_step9"] is None:
                seen["writes_at_step9"] = rig.sim.history.count(CMD_WRITE_POS)
            if fault == "first_hollow" and seen["align_calls"] == 1:
                frame = _veined_dark_jade((320, 240), radius=66)
                cv2.circle(frame, (320, 240), 22, (138, 134, 136), -1)
                return frame
            if fault == "confirm_missing" and seen["align_calls"] == 2:
                # Empty sharp white board with black textured fingers (passes prepare_wrist, fails missing).
                blank = np.full((480, 640, 3), (138, 134, 136), dtype=np.uint8)
                for x in (144, 472):
                    cv2.rectangle(blank, (x, 185), (x + 24, 295), (35, 35, 35), -1)
                    for y in range(192, 294, 12):
                        cv2.line(blank, (x + 4, y), (x + 20, y), (145, 145, 145), 2)
                return blank
            if fault == "confirm_flat_blur" and seen["align_calls"] == 2:
                return np.full((480, 640, 3), (138, 134, 136), dtype=np.uint8)
            if fault == "confirm_swap" and seen["align_calls"] == 2:
                return _veined_dark_jade((356, 240), radius=64)  # shifted > 7 mm
            if fault == "same_center_swap" and seen["align_calls"] == 2:
                blank = np.full((480, 640, 3), 128, dtype=np.uint8)
                for x in (144, 472):
                    cv2.rectangle(blank, (x, 185), (x + 24, 295), (35, 35, 35), -1)
                    for y in range(192, 294, 12):
                        cv2.line(blank, (x + 4, y), (x + 20, y), (145, 145, 145), 2)
                cv2.circle(blank, (320, 240), 12, (30, 110, 20), -1)
                return blank
            if fault == "split":
                frame = _veined_dark_jade((320, 240), radius=64, circular=True)
                frame[160:320, 318:323] = (138, 134, 136)
                return frame
            return _veined_dark_jade((320, 240), radius=64)
        return base_wrist()

    def render_front():
        frame = base_front()
        # Simulate tool tip occluding A right at Step 8 hover height.
        if fixed.table.get("board_model") != "u_r1" and rig.task.state["step"] == "移至预抓高度":
            cv2.circle(frame, (320, 240), 4, (175, 175, 175), -1)
        return frame

    monkeypatch.setattr(fixed, "render_wrist", render_wrist)
    monkeypatch.setattr(fixed, "render_front", render_front)
    assert rig.post("auto", **_approval(rig)).status_code == 200
    result = _wait(rig)

    assert result["phase"] == "error"
    assert result["step"] == "夹爪视觉纠偏", result["message"]
    assert fixed.grasp_attempts == fixed.release_count == 0
    assert not result.get("possible_load")
    # Zero motion commands after Step 9 entered (no blind descent or jaw close).
    assert rig.sim.history.count(CMD_WRITE_POS) == seen["writes_at_step9"]

    assert rig.task.samples.flush(5.0)
    metas = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(Path(rig.task.samples.root).glob("*/*/meta.json"))
    ]
    assert metas
    (last,) = [m for m in metas if m["outcome"] == "error"]
    assert last["step"] == "夹爪视觉纠偏" and last["outcome"] == "error"
    if fault == "first_hollow":
        assert last["frame_role"] == "first" and last["confirm_captured"] is False
        assert "中心为空" in result["message"]
    elif fault == "confirm_missing":
        assert last["frame_role"] == "confirm" and last["confirm_captured"] is True
        assert last["reject_code"] == "missing" and "唯一同色目标" in result["message"]
    elif fault == "confirm_flat_blur":
        assert last["frame_role"] == "confirm" and last["reject_code"] == "wrist_quality"
        assert "raw_wrist" in last["files"]
    elif fault == "same_center_swap":
        assert last["frame_role"] == "confirm" and last["reject_code"] == "shape_mismatch"
    elif fault == "split":
        assert last["frame_role"] == "first" and last["reject_code"] == "split"
    else:
        assert last["frame_role"] == "confirm" and last["reject_code"] == "frame_mismatch"
        assert "两帧纠偏" in result["message"]


def test_overhead_projection_occlusion_marks_note_only_when_verified(rig, fixed, monkeypatch) -> None:  # noqa: F811
    """Global occlusion note appears only when check_pick_view legitimately defers to wrist."""
    base_front = fixed.render_front
    base_wrist = fixed.render_wrist
    seen = {"occluded_published": False}

    def occluded_front():
        frame = base_front()
        if rig.task.state["step"] == "移至预抓高度":
            # Hide the stone right under the hovering tool projection.
            frame[np.all(frame == fixed.paint, axis=2)] = 175
        return frame

    def fail_wrist():
        if rig.task.state["step"] == "夹爪视觉纠偏":
            if (rig.task.state.get("scene") or {}).get("occlusion_note"):
                seen["occluded_published"] = True
            return np.full((480, 640, 3), (138, 134, 136), dtype=np.uint8)
        return base_wrist()

    monkeypatch.setattr(fixed, "render_front", occluded_front)
    monkeypatch.setattr(fixed, "render_wrist", fail_wrist)
    assert rig.post("auto", **_approval(rig)).status_code == 200
    result = _wait(rig)
    assert result["phase"] == "error" and result["step"] == "夹爪视觉纠偏"
    assert seen["occluded_published"]
    assert result["scene"]["occlusion_note"] == "全局视角受夹爪遮挡，已转夹爪复核"
    assert result["scene"]["reason"] == ""


@pytest.mark.parametrize("abort_kind", ["estop", "control_loss"])
def test_step9_estop_and_control_loss_halt_immediately_without_descent(rig, fixed, monkeypatch, abort_kind: str) -> None:  # noqa: F811
    """E-stop or control loss during Step 9 stops immediately with zero further position writes."""
    from tests.robots import test_nexarm_v1 as v1

    base_wrist = fixed.render_wrist
    state = {"triggered": False, "writes_at_abort": None}

    def interrupt_wrist():
        if rig.task.state["step"] == "夹爪视觉纠偏" and not state["triggered"]:
            state["triggered"] = True
            state["writes_at_abort"] = rig.sim.history.count(CMD_WRITE_POS)
            rig.sim.paused.set()
            assert rig.sim.resume.wait(5)
            return _veined_dark_jade((320, 240), radius=64, circular=True)
        return base_wrist()

    monkeypatch.setattr(fixed, "render_wrist", interrupt_wrist)
    assert rig.post("auto", **_approval(rig)).status_code == 200
    # Stop renewing the lease before revoking it. Do not race a second
    # pulse request against the E-stop which invalidates that very token.
    try:
        _wait(rig, until_pause=True)
        assert state["triggered"]
        if abort_kind == "estop":
            assert rig.api.post(v1.STOP).status_code == 200
        else:
            rig.mgr._v1.pulse_at = 0.0
    finally:
        rig.sim.resume.set()
    rig.mgr._motion_thread.join(5)
    result = rig.task.status()
    assert state["triggered"]
    assert result["phase"] in ("error", "stopped")
    assert fixed.grasp_attempts == fixed.release_count == 0
    assert not result.get("possible_load")
    assert rig.sim.history.count(CMD_WRITE_POS) == state["writes_at_abort"]

