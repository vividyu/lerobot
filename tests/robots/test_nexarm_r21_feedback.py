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
def test_r21_onnx_eight_frames_but_first_frame_no_longer_needs_a_side_step(tmp_path: Path) -> None:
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
    assert len(captures) == 1 and not captures[0]["confirm_captured"]
    for event, row in zip(captures, rows[:1], strict=True):
        entry = event["report"]["candidates"][0]
        assert entry["from_yolo"] and entry["center_uv"] == pytest.approx(row["uv"], abs=.2)
        assert entry["yolo_score"] == pytest.approx(row["score"], abs=.002)
        assert event["extra"]["aim_uv"] == pytest.approx(row["extra"]["aim_uv"], abs=1)
    for row in rows[1:]:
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


def test_r21_replay_plan_is_a_single_vertical_between_hover_and_close() -> None:
    data, task, sim = _setup_replay()
    route = color_task.route(task.cfg, data["global_xy"], task.scene["destination"]["xy"])
    stages = list(route)
    i = stages.index("移至预抓高度")
    assert stages[i:i + 3] == ["移至预抓高度", "下降抓取", "合爪"]
    assert route["下降抓取"][0][2] == 5 and route["下降抓取"][2]
    assert not sim.writes
