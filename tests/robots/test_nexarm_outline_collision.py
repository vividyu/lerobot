"""Physical R1 neighbour envelopes from simulated, rectified overhead frames."""

from copy import deepcopy

import numpy as np
import pytest

from studio.backend import color_vision, photo_planner as physics, table_geometry as geo, table_vision
from studio.backend.bus_manager import BASE_RIGHT_MID_X_MM
from studio.backend.color_planner import ColorPlanner
from studio.backend.table_config import r1_template
from studio.backend.table_sim import TableSimulation

pytestmark = pytest.mark.base
ENGINE = pytest.mark.skipif(physics.mj is None, reason="MuJoCo unavailable")


def observe(neighbor):
    cfg = r1_template()
    cfg["adaptive_pick"] = True
    sim = TableSimulation(cfg)
    sim.set_stones([("green", [185, -130]), ("red", neighbor)])
    image, runtime = table_vision.prepare_front(sim.render_front(), cfg)[:2]
    scene = color_vision.scan(image, runtime, "green")
    assert not scene["reason"]
    red = next(item for item in scene["items"] if item["color"] == "red")
    return sim, scene, red


def test_only_spaced_contours_with_clear_payload_envelopes_reach_planning():
    sim, touching, red = observe([185, -84])
    assert not geo.can_check_pair(sim.table, touching["stone"], red)
    with pytest.raises(ValueError, match="间距不足"):
        geo.scene_geometry(sim.table, touching, use_outlines=True)
    sim, scene, red = observe([185, -76])
    table, stone = sim.table, scene["stone"]
    assert geo.can_check_pair(table, stone, red)
    with pytest.raises(ValueError, match="间距不足"):
        geo.scene_geometry(table, scene)  # Default cylindrical check remains active.
    base = geo.scene_geometry(table, scene, use_outlines=True)
    geo.release_target(scene["destination"]["xy"], table, scene, reserve=12)
    stone["observed_xy"] = stone["xy"].copy()
    stone["xy"][1] -= 3
    stone["pick_offset_mm"] = [0, -3]
    shifted = geo.scene_geometry(table, scene, use_outlines=True)
    assert shifted[0] == pytest.approx(base[0] + 3)
    assert shifted[2] == base[2]  # The neighbour stays in the observed frame.
    with pytest.raises(ValueError, match="释放余量不足"):
        geo.release_target(scene["destination"]["xy"], table, scene, reserve=12)
    # A correction back toward the neighbour consumes the remaining clearance.
    stone["xy"][1] += 4
    assert not geo.can_check_pair(table, stone, red)
    with pytest.raises(ValueError, match="间距不足"):
        geo.scene_geometry(table, scene, use_outlines=True)


def test_invalid_unobserved_and_legacy_obstacles_do_not_gain_a_narrower_envelope():
    sim, scene, red = observe([234, -90])
    table = sim.table
    original = geo.scene_geometry(table, scene)
    assert len(original[2][0]) == 4
    old = {**table, "board_model": None}
    assert not geo.can_check_pair(old, scene["stone"], red)
    # Legacy boards retain the cylindrical envelope at the old height.
    legacy = geo.scene_geometry(old, scene, use_outlines=True)
    assert legacy[:2] == original[:2]
    assert legacy[2] == ((*original[2][0][:3], old["stone_height_mm"]),)
    assert original[2][0][3] == table["stone_height_mm"] + table["uncertainty_mm"]
    for change in (
        {"unverified": True},
        {"color": "unknown"},
        {"outline_mm": None},
        {"outline_mm": [[0, 0]] * 129},
        {"outline_mm": [[1, 2], [3, 4], [float("inf"), 4]]},
        {"outline_mm": scene["stone"]["outline_mm"]},
        {"outer_radius_mm": 5},
        {"observed_xy": [235, -90]},
    ):
        other = {**red, **change}
        assert not geo.can_check_pair(table, scene["stone"], other)
        altered = {**scene, "items": [scene["stone"], other]}
        assert geo.scene_geometry(table, altered, use_outlines=True) == original


def mesh_vertices_mm(world, name):
    model, data = world.model, world.data
    physics.mj.mj_fwdPosition(model, data)
    geom = model.geom(name).id
    assert model.geom_type[geom] == physics.mj.mjtGeom.mjGEOM_MESH
    mesh = model.mesh(model.geom_dataid[geom])
    first = int(mesh.vertadr[0])
    vertices = model.mesh_vert[first : first + int(mesh.vertnum[0])]
    xyz = vertices @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
    return xyz * 1000 - [BASE_RIGHT_MID_X_MM, 0, 0]


@ENGINE
def test_compiled_mesh_covers_all_extremes_and_fingers_and_payload_still_collide():
    sim, scene, red = observe([185, -76])
    arm = ColorPlanner(sim.cal, sim.limits, None, sim.cfg)
    arm.set_scene(scene)
    world = arm.world
    vertices = mesh_vertices_mm(world, "邻近物体 1")
    uncertainty = sim.table["uncertainty_mm"]
    assert vertices[:, 2].min() == pytest.approx(0, abs=1e-5)
    assert vertices[:, 2].max() == pytest.approx(sim.table["stone_height_mm"] + uncertainty)
    angles = np.linspace(0, 2 * np.pi, 1440)
    axes = np.stack([np.cos(angles), np.sin(angles)])
    measured = (np.asarray(red["outline_mm"]) @ axes).max(axis=0)
    assert ((vertices[:, :2] @ axes).max(axis=0) - measured).min() >= uncertainty
    xyz = np.array([*scene["stone"]["xy"], sim.cfg["pick_z"]])
    blocked = arm._ik(xyz, np.pi / 2, 2048, sim.cfg["open_tick"], 0)
    with pytest.raises(ValueError, match="邻近物体"):
        arm.check(blocked)
    alternative = arm._ik(xyz, np.pi / 2, 2389, sim.cfg["open_tick"], 0)
    world.carry(True, lifting=True)
    gap, first, second = world.clearance(alternative)
    assert gap * 1000 > 5 and {first, second} == {"夹持物", "邻近物体 1"}


@ENGINE
def test_shape_identity_uses_the_actual_contour_and_preserves_mixed_unfold_obstacles():
    sim, scene, red = observe([234, -90])
    slot = sim.table["destinations"][1]
    scene["occupied_slots"] = [{**slot, "state": "occupied", "radius_mm": 23}]
    arm = ColorPlanner(sim.cal, sim.limits, None, sim.cfg)
    arm.set_scene(scene)
    initial = arm.world
    arm.set_scene(deepcopy(scene))
    assert arm.world is initial
    x0, y0 = red["xy"]
    red["outline_mm"] = [[x0 + y - y0, y0 - x + x0] for x, y in red["outline_mm"]]
    arm.set_scene(scene)
    assert arm.world.model is not initial.model
    assert len({initial.shape, arm.world.shape}) == 2
    # Unfolding temporarily appends the target as a full-size obstacle.
    sr, tr, extras = arm.world.shape
    target = (*scene["stone"]["xy"], sr, sim.table["stone_height_mm"])
    departing = geo.TableWorld(sim.cal, sim.cfg, (sr, tr, (*extras, target)), 0)
    mesh_vertices_mm(departing, "邻近物体 2")
    for name in ("邻近物体 1", "邻近物体 3"):
        assert departing.model.geom(name).type[0] == physics.mj.mjtGeom.mjGEOM_CYLINDER
