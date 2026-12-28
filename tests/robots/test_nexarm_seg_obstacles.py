"""YOLO fusion on a simulated R1 table. No external camera or arm is opened."""

from dataclasses import replace

import cv2
import numpy as np
import pytest

from studio.backend import color_task, photo_planner, seg_perception, table_geometry, table_sim, table_vision
from studio.backend.color_sort import preview
from studio.backend.seg_runtime import project
from studio.backend.table_config import template
from tests.robots.test_nexarm_seg_runtime import SPREAD, Engine, sample_for

pytestmark = pytest.mark.base


@pytest.mark.parametrize("paint", [(13, 194, 235), (230, 188, 122), (233, 233, 233), (200, 35, 210), (45, 45, 45)])
def test_unknown_neighbour_is_not_free_space_even_if_the_model_only_sees_green(paint):
    sim = table_sim.TableSimulation(template("r1"))
    sim.set_stones([("green", [185, -130]), ("red", [232, -130])])
    sim.stones[1]["paint"] = paint
    sample = table_vision.sample_front(sim.render_front, sim.table)
    scene, view = preview(sample, sim.cfg, "green", segmenter=Engine())
    assert view["quality"]["segmentation"]["instances"] == 1
    assert any(item.get("unverified") and item["color"] == "unknown" for item in scene["items"])
    with pytest.raises(ValueError):
        color_task.check_scene(scene, cfg=sim.cfg)


def test_white_board_is_not_a_foreground_stone():
    view = np.full((120, 160, 3), 192, np.uint8)
    region = np.full(view.shape[:2], 255, np.uint8)
    assert not seg_perception._fuse(view, {}, [], region)[1]
    cv2.circle(view, (60, 50), 13, (232, 232, 232), -1)
    assert len(seg_perception._fuse(view, {}, [], region)[1]) == 1


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize("overlap", [1, 3])
def test_overlap_uses_smaller_instance_and_never_assigns_a_pixel_twice(reverse, overlap):
    view = np.full((100, 160, 3), 130, np.uint8)
    region = np.full(view.shape[:2], 255, np.uint8)
    masks = []
    for color, box in [("green", (10, 20, 40, 40)), ("red", (50 - overlap, 30, 20, 20))]:
        x, y, w, h = box
        mask = np.zeros_like(region)
        mask[y : y + h, x : x + w] = 255
        view[mask != 0] = table_sim.PAINT[color]
        masks.append({"mask": mask, "color": color, "score": 0.98})
    if reverse:
        masks.reverse()
    if overlap > 2:
        with pytest.raises(table_vision.ExposureError, match="重叠"):
            seg_perception._fuse(view, {}, masks, region)
    else:
        results, _ = seg_perception._fuse(view, {}, masks, region)
        assert not cv2.countNonZero(results["green"] & results["red"])


def test_votes_require_the_latest_three_consecutive_exposures():
    sample, cfg = sample_for(SPREAD)
    alternating = Engine(lambda rows, i: rows if i % 2 else [])
    with pytest.raises(table_vision.ExposureError, match="连续三帧"):
        preview(sample, cfg, "green", segmenter=alternating)
    blank = np.zeros_like(sample.frame)
    frames = [sample.frame] * 3 + [blank] + [sample.frame] * 3
    burst = table_vision.sample_front(iter(frames).__next__, cfg["table"])
    assert burst.total == 7 and len(burst.exposures) == 3
    incomplete = replace(burst, exposures=burst.exposures[-1:])
    with pytest.raises(table_vision.ExposureError, match="至少三帧"):
        preview(incomplete, cfg, "green", segmenter=Engine())


def test_unprojectable_remote_detection_is_skipped_but_straddling_the_pick_plane_stops(monkeypatch):
    region = np.zeros((100, 160), np.uint8)
    region[10:61, 20:81] = 255
    monkeypatch.setattr(table_vision, "_view", lambda table: np.eye(3))
    # Positive depth for y > 50. At y = 100, a point (x, 100) maps to (x/5, 20).
    mapping = {"k": np.eye(3), "dist": np.zeros(5), "inverse": [[1, 0, 0], [0, 1, 0], [0, 0.1, -5]]}
    for y in (42, 50):
        with pytest.raises(ValueError, match="投影深度"):
            project([[130, y]], mapping)
    np.testing.assert_allclose(project([[130, 100]], mapping), [[26, 20]])

    def detect(points):
        engine = Engine(lambda rows, i: [{"color": "green", "score": 0.9, "points": points}])
        return seg_perception._instances(np.zeros((120, 240, 3), np.uint8), engine, "", mapping, {}, region)

    assert not detect([[130, 42], [180, 42], [180, 50], [130, 50]])
    with pytest.raises(ValueError, match="投影边界"):
        detect([[130, 42], [180, 42], [180, 100], [130, 100]])


@pytest.mark.parametrize("existing", [False, True])
def test_geometry_alone_cannot_hide_a_neighbour_or_new_arrival(monkeypatch, existing):
    sample, cfg = sample_for(SPREAD)
    view, runtime, board, quality = table_vision.prepare_front(sample, cfg)
    table = cfg["table"]
    position = [185, -130]
    shadow = np.zeros(view.shape[:2], np.uint8)
    centre = tuple(np.rint(table_vision.preview_xy(table, np.array([position]))[0]).astype(int))
    cv2.circle(shadow, centre, 12, 255, -1)
    view[shadow != 0] = (25, 25, 25)
    monkeypatch.setattr(seg_perception, "_tool_parts", lambda *args: [shadow])
    neighbour = {"kind": "stone", "xy": position, "outer_radius_mm": 20}
    reviewed = {"stone": {}, "items": [neighbour] if existing else []}
    tool = (object(), [], reviewed)
    with pytest.raises(table_vision.ExposureError, match="邻石" if existing else "不稳定"):
        seg_perception.apply(Engine(), sample, view, runtime, board, quality, tool=tool)
    assert "_seg_masks" not in runtime


def _jaw_pixels(cycle, ticks):
    # Render the actual moving jaw through the distorted camera rather than
    # copying the rectified mask generated by the perception implementation.
    world = cycle.planner.world
    model = world.model
    pose = photo_planner.mj.MjData(model)
    angles = photo_planner.ticks_to_urdf_joints(ticks, world.cal)
    pose.qpos[:] = [angles[key] for key in world.keys]
    photo_planner.mj.mj_fwdPosition(model, pose)
    index = world.names.index("left_jaw_link")
    mesh = model.geom_dataid[index]
    offset = model.mesh_vertadr[mesh]
    vertices = model.mesh_vert[offset : offset + model.mesh_vertnum[mesh]]
    points = (vertices @ pose.geom_xmat[index].reshape(3, 3).T + pose.geom_xpos[index]) * 1000
    points -= [table_geometry.BASE_RIGHT_MID_X_MM, 0, cycle.table["corner"]["surface_z_mm"]]
    board = cycle.latest_board
    pixels = cv2.projectPoints(
        points, np.asarray(board["rvec"]), np.asarray(board["tvec"]), *table_vision._camera(cycle.table)
    )[0]
    return cv2.convexHull(np.rint(pixels).astype(np.int32))


@pytest.mark.parametrize("intrusion", [False, True])
def test_projected_jaw_through_approach_and_lift_keeps_new_neutral_neighbour(monkeypatch, intrusion):
    sim = table_sim.TableSimulation(template("r1"))
    sim.set_stones([("green", [185, -130])])
    sim.segmenter = Engine()
    original = color_task.ColorCycle.tray_frame
    observations = []

    def over_tool(cycle, *, update=False, over_pick=None):
        if over_pick is None:
            return original(cycle, update=update)
        jaw = _jaw_pixels(cycle, over_pick)
        board = cycle.latest_board
        patch = np.array([[140, -115], [168, -115], [168, -90], [140, -90]], np.float64)
        pixels = cv2.projectPoints(
            np.column_stack((patch, np.full(4, cycle.table["stone_height_mm"]))),
            np.array(board["rvec"]), np.array(board["tvec"]), *table_vision._camera(cycle.table),
        )[0]

        def render():
            raw = sim.render_front()
            cv2.fillConvexPoly(raw, jaw, (25, 25, 25))
            if intrusion:
                cv2.fillConvexPoly(raw, np.rint(pixels).astype(np.int32), (25, 25, 25))
            return raw

        with monkeypatch.context() as patcher:
            patcher.setattr(sim.front, "render", render)
            frame = original(cycle, update=update, over_pick=over_pick)
            observations.append((update, sim.result["quality"]["segmentation"]["tool_pixels"]))
            return frame

    monkeypatch.setattr(color_task.ColorCycle, "tray_frame", over_tool)
    report = sim.run()
    if intrusion:
        assert report["phase"] == "error" and "新增物体" in report["message"], report["message"]
        assert sim.grasp_attempts == sim.release_count == 0
    else:
        assert report["phase"] == "completed", report["message"]
        assert sim.grasp_attempts == sim.release_count == 1
        assert {lifted for lifted, count in observations if count > 0} == {False, True}
