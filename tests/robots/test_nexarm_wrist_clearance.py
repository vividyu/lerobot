"""Offline J5 camera sweep and full-stroke gripper envelope checks."""

from collections import Counter

import numpy as np
import pytest

from studio.backend import photo_planner as physics, wrist_clearance as wrist
from studio.backend.bus_manager import TICKS_TO_RAD, default_urdf_calibration

pytestmark = pytest.mark.base
ENGINE = pytest.mark.skipif(physics.mj is None, reason="MuJoCo unavailable")


def test_wrist_only_mesh_keeps_whole_faces_and_both_extremes_of_both_jaws():
    _, full = physics.robot_xml()
    _, local = physics.robot_xml(wrist_travel_m=0.025)
    assert len(local) == 19 and "link5_0.stl" not in local

    def faces(data):
        assert len(data) == 84 + int.from_bytes(data[80:84], "little") * 50
        return [data[i : i + 50] for i in range(84, len(data), 50)]

    for name in ("camera_link", "gripper_link"):
        assert sum(key.startswith(name) for key in full) == 2
        chunks = [local[f"{name}_{i}.stl"] for i in range(8)]
        source = (physics.URDF_DIR / "meshes" / f"{name}.STL").read_bytes()
        assert Counter(face for data in chunks for face in faces(data)) == Counter(faces(source))
    for name, shift in (("left_jaw_link", -0.025), ("right_jaw_link", 0.025)):
        data = local[f"{name}_0.stl"]
        vertices = np.ndarray((len(faces(data)), 3, 3), "<f4", data, 96, (50, 12, 4))
        opened, closed = np.split(vertices, 2)
        assert Counter(faces(data)[: len(opened)]) == Counter(faces(full[f"{name}_0.stl"]))
        np.testing.assert_allclose(closed, opened + [0, shift, 0], atol=1e-8)


@ENGINE
def test_continuous_camera_bound_and_shared_cells_across_forward_and_reverse_segments(monkeypatch):
    cal = default_urdf_calibration()
    wrist._world.cache_clear()
    original = physics.CollisionWorld.pair_distance
    visited = set()

    def track(world, i, j, limit):
        visited.add((world.model.geom(i).name, world.model.geom(j).name))
        return original(world, i, j, limit)

    monkeypatch.setattr(physics.CollisionWorld, "pair_distance", track)
    full = wrist.check_roll_sweep(cal, 1024, 3072)
    assert 5.7 < full < 6.1
    assert len(visited) == 8 * (8 + 1 + 2)
    assert all(a.startswith("camera_link_") and not b.startswith("link5_") for a, b in visited)
    visited.clear()
    left = wrist.check_roll_sweep(cal, 2121, 1024)
    right = wrist.check_roll_sweep(cal, 3072, 2121)
    assert min(left, right) == full and not visited
    # Revisiting a geometry after a zero/sign/offset change must select the new physical cells.
    cal["offset_deg"][4] = 45
    with pytest.raises(ValueError, match="净距不足"):
        wrist.check_roll_sweep(cal, 3072, 3072)
    cal["sign"][4] = -1
    assert wrist.check_roll_sweep(cal, 3072, 3072) > 5
    cal["zero_ticks"][4] = 0
    with pytest.raises(ValueError, match="净距不足"):
        wrist.check_roll_sweep(cal, 3072, 3072)


@ENGINE
def test_clear_endpoints_cannot_authorize_a_long_sweep_through_the_camera():
    cal = default_urdf_calibration()
    cal["zero_ticks"][4] = 0
    assert wrist.check_roll_sweep(cal, 1, 1) > 5
    assert wrist.check_roll_sweep(cal, 4094, 4094) > 5
    with pytest.raises(ValueError, match="净距不足"):
        wrist.check_roll_sweep(cal, 1, 4094)


@ENGINE
def test_jaw_stroke_changes_invalidate_cache_and_cell_padding_covers_unsampled_angles(monkeypatch):
    cal = default_urdf_calibration()
    assert wrist.check_roll_sweep(cal, 2048, 2058) > 5

    def narrow_gap(world, i, j, limit):
        tick = world.data.qpos[world.qpos] / TICKS_TO_RAD
        if abs(tick - 5) < 0.01 and world.model.geom(j).name == "left_jaw_link_0":
            return (5 + world.pad_mm / 2) / 1000
        return limit

    monkeypatch.setattr(physics.CollisionWorld, "pair_distance", narrow_gap)
    cal["jaw_max_travel_m"] = 0.032
    with pytest.raises(ValueError, match="净距不足"):
        wrist.check_roll_sweep(cal, 2048, 2058)
    monkeypatch.setattr(physics.CollisionWorld, "pair_distance", lambda *args: float("nan"))
    with pytest.raises(ValueError, match="净距计算异常"):
        wrist.check_roll_sweep(cal, 2090, 2091)
    wrist._world.cache_clear()


@ENGINE
def test_invalid_calibration_and_encoder_data_never_reuse_a_safe_cell():
    cal = default_urdf_calibration()
    for bad in (True, 1500.5, None, -1, 4096):
        with pytest.raises(ValueError):
            wrist.check_roll_sweep(cal, 2048, bad)
    for patch in (
        {"zero_ticks": []},
        {"offset_deg": [0, 0, 0, 0, np.nan, 0]},
        {"sign": [1, 1, 1, 1, 0, 1]},
        {"jaw_max_travel_m": np.inf},
        {"gripper_open_ticks": cal["gripper_closed_ticks"]},
    ):
        with pytest.raises(ValueError):
            wrist.check_roll_sweep({**cal, **patch}, 2048, 2048)


def test_missing_engine_blocks_roll_checks(monkeypatch):
    monkeypatch.setattr(physics, "mj", None)
    with pytest.raises(ValueError, match="MuJoCo"):
        wrist.check_roll_sweep(default_urdf_calibration(), 2048, 2048)
