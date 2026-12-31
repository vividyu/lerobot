"""Camera axes, pose-conditioned observation and R20 field replay. No devices."""
from __future__ import annotations

import json
import math
import os
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from studio.backend import color_vision as vision, seg_runtime, seg_train, vision_samples, wrist_servo
from tests.robots.test_nexarm_r13_hover import ROOT, setup, stone
from tests.robots.test_nexarm_r17_feedback import _archive
from tests.robots.test_nexarm_r19_feedback import _replay
from tests.robots.test_nexarm_wrist_pregrasp import HoverModel, prediction

pytestmark = pytest.mark.base


@pytest.mark.parametrize("yaw", [-75., 0., 32., 90.])
def test_physical_wrist_axes_follow_link4(yaw: float) -> None:
    task, _, _ = setup()
    cfg = deepcopy(task.cfg)
    theta = math.radians(yaw)
    radial = np.array([math.cos(theta), -math.sin(theta)])
    tangent = np.array([math.sin(theta), math.cos(theta)])
    tilt = math.radians(8)
    for z in (45., 25., 5.):
        view = wrist_servo.pick_view(task.cfg, z, tilt=tilt)
        aim, matrix = vision.wrist_plane(view, yaw)
        assert matrix @ [10, 0] == pytest.approx(-2 * tangent)
        assert matrix @ [0, 10] == pytest.approx(-2 * radial / math.cos(tilt))
        assert np.linalg.det(matrix) < 0
        # A pitch change alone shifts the optical axis radially; at
        # contact the measured operator landmark remains invariant.
        t = (z - 5) / 40
        assert aim == pytest.approx([319 + t, 395 - 155*t - (z-5)*math.sin(tilt)/.2])
    assert task.cfg == cfg
    with pytest.raises(ValueError, match="朝向"):
        wrist_servo.pick_view(task.cfg, 45, tilt=math.pi / 2)


@pytest.mark.parametrize("override", [
    {"matrix": [[.16, -.03], [.04, -.19]]}, {"yaw_deg": 90}, {"center": [319, 231]},
    {"hold_box": [168, 242, 307, 215]},
    {"contact_center": [306, 398], "matrix": [[.19, .03], [.03, -.18]]},
])
def test_custom_survey_keeps_pixel_axes(override: dict) -> None:
    task, _, _ = setup()
    cfg = task.cfg
    cfg["wrist"].update(override)
    assert not vision.r1_stock_mount(cfg)
    for z in (45., 25., 5.):
        view = wrist_servo.pick_view(cfg, z, tilt=.04)
        assert vision.wrist_plane(view, 32)[1] == pytest.approx(vision.wrist_plane(cfg, 32)[1])
    assert wrist_servo.pick_view(cfg, 5)["wrist"]["center"] == override.get("contact_center", cfg["wrist"]["center"])


@pytest.mark.parametrize("contact", [[319, 324], [306, 398], [319, 395]])
def test_contact_override_preserves_axes_and_pitch_with_real_r21_anchor(contact: list[int]) -> None:
    task, _, _ = setup()
    original = deepcopy(task.cfg)
    cfg = deepcopy(original)
    cfg["wrist"]["contact_center"] = contact
    assert vision.r1_stock_mount(cfg)
    anchor = [305.575, 223.296]
    yaw = 32.08
    tilt = math.radians(.882)

    def projection(survey: dict, z: float) -> tuple[np.ndarray, np.ndarray]:
        view = wrist_servo.pick_view(survey, z, anchor, 43.9, tilt=tilt, anchor_tilt=.01)
        return vision.wrist_plane(view, yaw)

    for z in (43.9, 26., 5.7, 5.):
        uv, matrix = projection(cfg, z)
        basis_uv, basis_matrix = projection(original, z)
        t = (z - 5) / (43.9 - 5)
        assert matrix == pytest.approx(basis_matrix)
        assert uv == pytest.approx(basis_uv + (1 - t) * np.subtract(contact, [319, 395]), abs=5e-5)
    assert cfg["wrist"]["contact_center"] == contact
    assert cfg["wrist"]["center"] == [320, 240]


def test_r1_archive_independent_arucos_confirm_both_axes() -> None:
    path = ROOT / "studio/data/auto_capture/2026-12-28/wrist/155705_061859_failure_821e5089.png"
    if not path.exists():
        pytest.skip("Optional wide wrist exposure absent")
    raw = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
    corners, ids, _ = detector.detectMarkers(raw)
    centers = {int(k): pts.reshape(4, 2).mean(axis=0) for k, pts in zip(ids.ravel(), corners, strict=True)}
    task, _, _ = setup()
    _, m = vision.wrist_plane(task.cfg, 0)
    # Other view height and pose. Only test the signs and dominant axes
    # against the board's 02 -> 03 (+X) and 03 -> 09 (-Y) baselines.
    east = m @ (centers[3] - centers[2])
    south = m @ (centers[9] - centers[3])
    assert east[0] > 5 * abs(east[1]) and -south[1] > 5 * abs(south[0])


def _projection(data: dict) -> tuple:
    task, _, _ = setup()
    row = data["feedback"][-1]
    q, end = row["legs"][0]["from_ticks"], row["actual"]
    xy, finish = [task.planner.tcp(pose) for pose in (q, end)]
    yaw = math.degrees(task.planner._angles(q)[0])
    first = np.mean([r["uv"] for r in data["source_pair"]], axis=0)
    _, m = vision.wrist_plane(task._pick_view(xy[2], q), yaw)
    anchor = first - np.linalg.solve(m, np.subtract(data["global_xy"], xy[:2]))
    task._hover_uv, task._hover_z, task._hover_tilt = anchor.tolist(), xy[2], task._wrist_tilt(q)
    aim, m2 = vision.wrist_plane(task._pick_view(finish[2], end), math.degrees(task.planner._angles(end)[0]))
    return anchor, aim, m2, finish


def test_r20_static_object_reprojects_on_original_and_five_lossy_previews() -> None:
    data = _archive(20)
    anchor, aim, matrix, finish = _projection(data)
    assert anchor == pytest.approx([304.54, 219.16], abs=.01)
    assert aim == pytest.approx([304.54, 221.82], abs=.01)
    assert len(data["preview_replay"]) == 5
    assert data["raw_failure_replay"]["diff_to_global_mm"] > 8
    for shot in [data["raw_failure_replay"], *data["preview_replay"]]:
        scale = math.sqrt(shot["area"] / data["source_pair"][1]["area"])
        residual = matrix @ (shot["uv"] - aim) / scale
        estimate = finish[:2] + residual
        assert math.dist(estimate, data["global_xy"]) < .36
        assert wrist_servo.ALIGN_MM < np.linalg.norm(residual) < 2.30
        assert math.dist(estimate, data["global_xy"]) < math.dist(finish[:2], data["global_xy"])


@pytest.mark.skipif(not os.getenv("NEXARM_WRIST_R17_PACKAGE"), reason="Needs pregrasp ONNX package")
def test_r20_real_onnx_and_feedback_end_before_missing_confirm(tmp_path: Path, monkeypatch) -> None:
    data = _archive(20)
    task, sim, events = setup()
    p = task.planner
    task.scene["stone"]["xy"] = task.reviewed["stone"]["xy"] = data["global_xy"]
    p.set_scene(task.scene)
    leg = data["feedback"][-1]
    windows, after = leg["load_feedback"], leg["actual"]
    sim.q = leg["legs"][0]["from_ticks"]
    assert len(windows) == 18 and len(data["trace"]) == 63
    for row in data["trace"]:
        assert p.tcp(row["ticks"]) == pytest.approx(row["pad_mm"], abs=.01)
    sent = _replay(sim, [r["actual"] for r in windows] + [after])
    files = [ROOT / row["file"] for row in data["source_pair"]]
    files.append(ROOT / "studio/data/auto_capture/2026-12-31/wrist" / data["raw_failure_replay"]["file"])
    if not all(path.exists() for path in files):
        pytest.skip("Original R20 wrist images absent")
    engine = seg_runtime.Segmenter(seg_train.SegTrain(tmp_path))
    model = engine.models.import_model(Path(os.environ["NEXARM_WRIST_R17_PACKAGE"]).read_bytes())
    engine.models.activate(model["id"], engine.prepare_loaded_wrist, target="wrist")
    task.segmenter = engine
    samples, observed = [], []
    task.samples = SimpleNamespace(record_wrist=lambda **event: samples.append(event))
    inspect = vision.correction_report

    def measure(*args, **kwargs):
        observation, result = inspect(*args, **kwargs)
        # Retain the live observation by reference: the servo normalises
        # its displacement by the measured image scale before confirmation.
        observed.append((observation, result["selected"][2]))
        return observation, result

    monkeypatch.setattr(vision, "correction_report", measure)

    class MissingConfirmation(Exception):
        pass

    def render():
        if not files:
            raise MissingConfirmation
        assert (not sent and len(files) > 1) or (len(files) == 1 and sim.q == after)
        return cv2.imdecode(np.fromfile(files.pop(0), np.uint8), cv2.IMREAD_COLOR)

    sim.wrist.render = render
    with pytest.raises(MissingConfirmation):
        task.align(sim.q)
    assert len(observed) == 3 and len(samples) == 2
    for (obs, obj), row in zip(observed, [*data["source_pair"], data["raw_failure_replay"]], strict=True):
        assert obj["from_yolo"] and obj["yolo_score"] == pytest.approx(row["score"], abs=.003)
        assert obs["uv"] == pytest.approx(row["uv"], abs=.3)
    residual = observed[-1][0]["delta"]
    assert residual == pytest.approx([-.447, -2.195], abs=.08)
    assert math.dist(np.add(p.tcp(after)[:2], residual), data["global_xy"]) < .4
    assert task.corrections == [[3.33, -4.0]]
    assert sent[1:] == [row["target"] for row in windows]
    (report,) = task.motion_history
    assert not report.get("tail_recheck") and report["actual"] == after
    assert [r["compensation_ticks"] for r in report["load_feedback"]] == [r["compensation_ticks"] for r in windows]
    assert task._hover_uv == pytest.approx([304.54, 219.16], abs=.1)
    # The request for the missing next frame clears the live overlay.
    aims = [state["aim_uv"] for _, state, image in events if image and state and state.get("aim_uv")]
    assert aims[-1] == pytest.approx([304.54, 221.82], abs=.1)
    assert task._confirm_hover and task._reference is None and not sim.grasp_attempts


def test_synthetic_pair_near_last_centroid_only_proposes_a_small_level_correction() -> None:
    # This is a separate simulation of two fresh frames, not a
    # continuation of the truncated real recording above.
    task, sim, _ = setup()
    start = [1390, 1568, 2164, 2721, 2045, 1199]
    sim.q = [1390, 1559, 2186, 2725, 2045, 1199]
    xy = [201.42216, -163.71686]
    task.scene["stone"]["xy"] = task.reviewed["stone"]["xy"] = xy
    task.planner.set_scene(task.scene)
    task._hover_uv, task._hover_z = [304.54, 219.16], 43.6
    task._hover_tilt, task._hover_area = task._wrist_tilt(start), 12586.
    task._hover_estimate, task._last_hover_error = xy.copy(), 6.13
    task._confirm_hover, task.corrections = True, [[3.33, -4.]]
    task.segmenter = HoverModel([prediction(315, 218, axes=(65, 59))], [prediction(314, 218, axes=(65, 59))])
    images = iter([stone(315, 218), stone(314, 218)])
    sim.wrist.render = lambda: next(images)
    planned, delta, error, z = task._align(sim.q, xy)
    assert wrist_servo.ALIGN_MM < error < 2.4 and z == 43.6
    assert delta == pytest.approx([-.36, -1.83], abs=.12)
    assert math.dist(planned["stone"]["xy"], xy) < .3
    assert len(task.segmenter.frames) == 2 and not sim.writes and not sim.grasp_attempts


@pytest.mark.parametrize("u,previous_shift", [(343, 0), (352, 4)])
def test_inconsistent_pair_archives_both_exposures_and_pose_without_motion(
    tmp_path: Path, u: int, previous_shift: int,
) -> None:
    task, sim, _ = setup()
    xyz = task.planner.tcp(sim.q)
    task._confirm_hover, task._last_hover_error = True, 9.
    # First case exceeds 4 mm from the previous pick but not the 6 mm
    # global gate. Second is near the prior estimate yet fails the global gate.
    yaw = math.radians(32)
    task._hover_estimate = np.subtract(xyz[:2], np.array([math.sin(yaw), math.cos(yaw)]) * previous_shift).tolist()
    task._hover_uv, task._hover_z = [320, 240], xyz[2]
    task._hover_tilt = task._wrist_tilt(sim.q)
    task.corrections = [[3.33, -4.0]]
    task.segmenter = HoverModel([prediction(u, 240)], [prediction(u + 2, 240)])
    images = iter([stone(u, 240), stone(u + 2, 240)])
    sim.wrist.render = lambda: next(images)
    task.samples = vision_samples.VisionSampleStore(tmp_path, enabled=True, simulated=True, min_free_bytes=0)
    try:
        with pytest.raises(wrist_servo.ReobserveError, match="前一观察位置不一致"):
            task._align(sim.q, xyz[:2])
        assert task.samples.flush() and task.samples.status()["saved_count"] == 2
    finally:
        task.samples.close()
    paths = list(tmp_path.glob("*/*/meta.json"))
    captures = sorted([json.loads(p.read_text("utf8")) for p in paths], key=lambda e: e["frame_role"] != "first")
    assert [e["frame_role"] for e in captures] == ["first", "confirm"]
    assert len({p.with_name("raw_wrist.png").read_bytes() for p in paths}) == 2
    assert len({e["extra"]["pair_id"] for e in captures}) == 1
    for event in captures:
        assert event["reject_code"] == "wrist_pair" and event["extra"]["ticks"] == sim.q
        assert event["extra"]["pad_xyz_mm"] == xyz
        assert np.linalg.det(event["extra"]["base_mm_per_px_before_zoom"]) < 0
    assert task._reference is None and not sim.writes and not sim.grasp_attempts
