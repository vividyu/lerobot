"""R21 archived exposures, FK and empty-jaw withdrawal. Never synthesize a missing raw exposure."""

from __future__ import annotations

import math
import os
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from studio.backend import color_task, color_vision, seg_runtime, seg_train, table_vision, wrist_servo
from tests.robots.test_nexarm_r13_hover import ROOT, setup
from tests.robots.test_nexarm_r17_feedback import _archive

pytestmark = pytest.mark.base


def _image(row: dict) -> np.ndarray:
    path = ROOT / row["file"]
    if not path.is_file():
        pytest.skip("Local R21 wrist originals absent")
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


def _setup_replay():
    data = _archive(21)
    task, sim, _ = setup()
    task.scene["stone"]["xy"] = task.reviewed["stone"]["xy"] = data["global_xy"]
    task.planner.set_scene(task.scene)
    sim.q = data["source_samples"][0]["extra"]["ticks"].copy()
    return data, task, sim


@pytest.mark.skipif(not os.getenv("NEXARM_WRIST_R17_PACKAGE"), reason="Needs pregrasp ONNX package")
def test_r21_onnx_eight_frames_but_first_pair_no_longer_needs_a_side_step(tmp_path: Path) -> None:
    data, task, sim = _setup_replay()
    rows = data["source_samples"]
    assert len(rows) == 8 and len(data["trace"]) == 262
    for row in data["trace"]:
        assert task.planner.tcp(row["ticks"]) == pytest.approx(row["pad_mm"], abs=.01)
    engine = seg_runtime.Segmenter(seg_train.SegTrain(tmp_path))
    model = engine.models.import_model(Path(os.environ["NEXARM_WRIST_R17_PACKAGE"]).read_bytes())
    engine.models.activate(model["id"], engine.prepare_loaded_wrist, target="wrist")
    task.segmenter = engine
    captures = []
    task.samples = SimpleNamespace(record_wrist=lambda **event: captures.append(event))
    images = iter(_image(row) for row in rows[:2])
    sim.wrist.render = lambda: next(images)
    task.align(sim.q)
    # R21 moved at 4.96 mm. The 5 mm policy diverges here; later archived
    # images are independent detector checks, not the outcome of this policy.
    assert data["corrections"] and not task.corrections and not sim.writes
    assert 4.8 < math.dist(task.planner.tcp(sim.q)[:2], data["global_xy"]) <= wrist_servo.ALIGN_MM
    assert math.dist(task._reference.center_xy, data["global_xy"]) < .1
    for event, row in zip(captures, rows[:2], strict=True):
        entry = event["report"]["candidates"][0]
        assert entry["from_yolo"] and entry["center_uv"] == pytest.approx(row["uv"], abs=.2)
        assert entry["yolo_score"] == pytest.approx(row["score"], abs=.002)
        assert event["extra"]["aim_uv"] == pytest.approx(row["extra"]["aim_uv"], abs=.05)
    for row in rows[2:]:
        raw = _image(row)
        assert task.planner.tcp(row["extra"]["ticks"]) == pytest.approx(row["extra"]["pad_xyz_mm"], abs=.01)
        obj = max(engine.predict_wrist(raw, model["id"]), key=lambda item: item["score"])
        moments = cv2.moments(np.array(obj["points"], dtype=np.float32))
        uv = [moments[k] / moments["m00"] for k in ("m10", "m01")]
        assert obj["color"] == "green" and obj["score"] == pytest.approx(row["score"], abs=.002)
        assert uv == pytest.approx(row["uv"], abs=.2)


def test_r21_low_frame_and_previews_disagree_with_hover_and_are_not_move_targets() -> None:
    data, task, sim = _setup_replay()
    first = data["source_samples"][0]["extra"]
    task._hover_uv = first["aim_uv"]
    task._hover_z = first["z_mm"]
    task._hover_tilt = task._wrist_tilt(first["ticks"])
    sim.q = data["feedback"][-1]["actual"]
    x, y, z = task.planner.tcp(sim.q)
    assert [x, y, z] == pytest.approx([201.2, -160.8, 5.7])
    view = task._pick_view(z, sim.q)
    aim, matrix = color_vision.wrist_plane(view, first["yaw_deg"])
    assert aim == pytest.approx([318.76, 391.88], abs=.02)
    assert np.allclose(matrix, data["low_matrix"])
    row = data["low_raw_replay"]
    raw = _image(row)
    frame, _ = table_vision.prepare_wrist(raw, task.cfg, "wrist_pick")
    area = data["source_samples"][-1]["area"]
    result = color_vision.inspect_wrist(
        frame, "green", cfg=view, pick_align=True, descent_reference_area=area, raw_frame=raw,
    )
    assert result["ok"], result["error"]
    uv, contour, _ = result["selected"]
    assert uv == pytest.approx(row["uv"], abs=.1)
    assert cv2.contourArea(contour) == pytest.approx(row["area"], abs=1)
    assert len(data["low_preview_replay"]) == 4
    for shot in [row, *data["low_preview_replay"]]:
        # The four previews may be recompressions of the same exposure.
        delta = matrix @ (shot["uv"] - aim) / math.sqrt(shot["area"] / area)
        assert np.linalg.norm(delta) == pytest.approx(9.01, abs=.1)
        assert math.dist(np.add([x, y], delta), data["aligned_xy"]) > 6.5
    assert not sim.writes and not sim.grasp_attempts


def test_r21_midpoint_and_vertical_escape_from_recorded_low_pose() -> None:
    data, task, sim = _setup_replay()
    pick = data["global_xy"]
    route = color_task.route(task.cfg, pick, task.scene["destination"]["xy"])
    middle = route["下降至观察高度"][0][2]
    assert middle == 26 and wrist_servo.above_stone(task.cfg, middle)
    sim.q = data["feedback"][-1]["actual"].copy()
    task._servo_pose = sim.q.copy()
    x, y, _ = task.planner.tcp(sim.q)
    stream = sim.sort_segment
    path = []

    def trace(frames, guard, feedback):
        path.extend(task.planner.tcp(q) for q in frames)
        assert all(q[5] == 1199 for q in frames)
        return stream(frames, guard, feedback)

    sim.sort_segment = trace
    task._withdraw_for_recheck("下降抓取", middle, 0, "低位偏差")
    assert max(math.dist(p[:2], [x, y]) for p in path) < 1.0
    assert path[-1][2] == pytest.approx(middle, abs=.5)
    assert task._servo_pose is None and task._confirm_hover and not sim.grasp_attempts


def test_r21_rejected_pairs_retain_distinct_exposures_and_projection() -> None:
    """Synthetic distractor beyond 18 mm, preserving subpixel jitter between exposures."""
    data, task, sim = _setup_replay()
    first = data["source_samples"][0]["extra"]
    task._hover_uv, task._hover_z = first["aim_uv"], first["z_mm"]
    task._hover_tilt = task._wrist_tilt(first["ticks"])
    sim.q = data["feedback"][-1]["actual"].copy()
    captures = []
    task.samples = SimpleNamespace(record_wrist=lambda **event: captures.append(event))
    task._reference = wrist_servo.Reference(
        11796.5, np.subtract(data["aligned_xy"], [12., -8.]),
        cv2.ellipse2Poly((315, 222), (61, 61), 0, 0, 360, 5)[:, None, :], data["global_xy"],
    )
    offsets = iter([0, 1, 0, -1])

    def render() -> np.ndarray:
        bg = np.full((480, 640, 3), 155, np.uint8)
        return cv2.circle(bg, (314 + next(offsets), 330), 84, sim.paint, -1)

    sim.wrist.render = render
    with pytest.raises(wrist_servo.ReferenceMismatch):
        task._measure_descent("下降抓取", sim.q)
    assert not sim.writes
    assert len(captures) == 4
    ids = [event["extra"]["pair_id"] for event in captures]
    assert ids[0] == ids[1] != ids[2] == ids[3]
    for event in captures:
        assert event["reject_code"] == "descent_projection"
        assert event["extra"]["ticks"] == sim.q
        assert event["extra"]["aim_uv"] == pytest.approx([318.76, 391.88], abs=.02)
        assert event["delta_mm"] is None
    assert not np.array_equal(captures[0]["raw_frame"], captures[1]["raw_frame"])


@pytest.mark.parametrize("where", ["下降至观察高度", "下降抓取", "下探前", "合爪前"])
def test_r21_no_hover_lock_still_corrects_only_at_clearance(where: str) -> None:
    data, task, sim = _setup_replay()
    sim.q = data["feedback"][-2]["actual"].copy()
    stream = sim.sort_segment
    move = task.move
    paths, slipped = [], []

    def trace(frames, guard, feedback):
        step = sim.result["step"]
        paths.append((step, np.array([task.planner.tcp(q) for q in frames])))
        stream(frames, guard, feedback)
        if not slipped and step == where:
            sim.q[0] += 15
            slipped.append(len(paths))

    sim.sort_segment = trace

    def before_action(step, *args, **kwargs):
        if not slipped and (where, step) in {("下探前", "下降抓取"), ("合爪前", "合爪")}:
            sim.q[0] += 15
            slipped.append(len(paths))
        return move(step, *args, **kwargs)

    task.move = before_action

    class CloseRequested(Exception):
        pass

    def close(_frames):
        raise CloseRequested

    task.contact_close = close
    with pytest.raises(CloseRequested):
        task._global_descent()
    assert slipped
    after = paths[slipped[0]:]
    if where in {"下降抓取", "合爪前"}:
        _, up = after.pop(0)
        assert up[-1, 2] - up[0, 2] > 18
        assert np.linalg.norm(up[:, :2] - up[0, :2], axis=1).max() < 1
    mid, shift = after[0]
    assert mid == "下降至观察高度" and shift[:, 2].min() > 24 and np.ptp(shift[:, 2]) < 1
    assert math.dist(shift[0, :2], shift[-1, :2]) > 2
    assert math.dist(task.planner.tcp(sim.q)[:2], data["global_xy"]) < 2


@pytest.mark.parametrize("case", ["closed", "load", "budget", "cancelled", "low_target"])
def test_r21_no_unverified_recovery(case: str) -> None:
    data, task, sim = _setup_replay()
    sim.q = data["feedback"][-1]["actual"].copy()
    if case == "closed":
        sim.q[5] = 1850
    if case == "load":
        task.planner.contact = {"actual": 1850}
    if case == "cancelled":
        task.cancel.set()
    with pytest.raises((ValueError, RuntimeError)):
        task._withdraw_for_recheck("下降抓取", 10 if case == "low_target" else 26,
                                  wrist_servo.MAX_RETREATS if case == "budget" else 0, "低位偏差")
    assert not sim.writes and not sim.grasp_attempts
