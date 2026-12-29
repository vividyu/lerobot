"""Physical R1 neighbour envelopes from simulated, rectified overhead frames."""

from copy import deepcopy

import numpy as np
import pytest

from studio.backend import color_vision, photo_planner as physics, table_geometry as geo, table_vision
from studio.backend.bus_manager import BASE_RIGHT_MID_X_MM
from studio.backend.color_planner import ColorPlanner
from studio.backend.color_task import check_scene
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


def test_partial_white_region_is_not_reported_as_two_stones_too_close():
    sim, scene, _ = observe([185, -76])
    scene["items"] = [
        scene["stone"],
        {
            "kind": "stone", "color": "white", "unverified": True, "clipped": True,
            "xy": [112, -146], "radius_mm": 73, "outer_radius_mm": 73, "observed_radius_mm": 27,
        },
    ]
    with pytest.raises(ValueError, match="未核实的白色轮廓.*反光"):
        check_scene(scene, cfg=sim.cfg)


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


def _obstacle(center=(264, -130), size=(4, 84), *, explicit=True):
    x, y = center
    a, b = size
    radius = float(np.hypot(a, b))
    return {
        "kind": "stone", "color": "obstacle" if explicit else "unknown",
        "xy": [x, y], "uv": [x + 320, 240 - y], "unverified": True, "obstacle": explicit,
        "clipped": False, "observed_radius_mm": radius, "radius_mm": radius, "outer_radius_mm": radius,
        "outline_mm": [[x - a, y - b], [x - a, y + b], [x + a, y + b], [x + a, y - b]],
    }


@pytest.mark.parametrize("explicit", [True, False])
def test_long_obstacle_keeps_its_true_extremes_in_candidate_and_order_checks(explicit):
    from studio.backend.round_order import plan_order
    from studio.backend.sort_round import SortRound

    sim, scene, _ = observe([234, -90])
    stone = scene["stone"]
    pending = SortRound(sim.cfg, ["green"]).items
    scene["slots"] = [{**s, "state": "empty"} for s in sim.table["destinations"]]
    clear = _obstacle(explicit=explicit)
    blocked = _obstacle(size=(84, 4), explicit=explicit)
    assert blocked["radius_mm"] == clear["radius_mm"]
    assert np.linalg.norm(np.subtract(clear["xy"], stone["xy"])) < clear["radius_mm"]
    for item, expected in ((clear, True), (blocked, False)):
        scene["items"] = [stone, item]
        assert geo.obstacle_clear(sim.table, item, stone["xy"], 45) is expected
        assert geo.obstacle_clear(sim.table, item, np.asarray(stone["xy"]), 45) is expected
        order = plan_order(pending, scene, sim.cfg)
        assert order["feasible_count"] == int(expected)
        if not expected:
            with pytest.raises(ValueError, match="间距不足"):
                geo.scene_geometry(sim.table, scene)
            continue
        shape = geo.scene_geometry(sim.table, scene)
        assert shape == geo.scene_geometry(sim.table, scene, use_outlines=True)
        polygon = np.asarray(shape[2][0][4])
        angles = np.linspace(0, 2 * np.pi, 720)
        axes = np.stack([np.cos(angles), np.sin(angles)])
        measured = (np.asarray(item["outline_mm"]) @ axes).max(axis=0)
        assert ((polygon @ axes).max(axis=0) - measured).min() >= sim.table["uncertainty_mm"]


@pytest.mark.parametrize("fault", [
    {"clipped": True}, {"clipped": None}, {"outline_mm": None}, {"outline_mm": [[0, 0]] * 3},
    {"outline_mm": [[0, 0]] * 129}, {"outline_mm": [[0, 0], [0, 1], [2, float("nan")]]},
    {"observed_radius_mm": 3}, {"xy": [290, -130]}, {"unverified": False},
])
def test_unknown_height_obstacle_never_disappears_even_on_target_pixel_or_bad_outline(fault):
    sim, scene, _ = observe([234, -90])
    stone = scene["stone"]
    item = {**_obstacle(), "uv": stone["uv"], **fault}
    scene["items"] = [stone, item]
    assert not geo.obstacle_clear(sim.table, item, stone["xy"], 45)
    with pytest.raises(ValueError, match="障碍物"):
        geo.scene_geometry(sim.table, scene)


def test_partial_stone_retains_full_diameter_and_malformed_obstacles_cannot_be_targets():
    sim, scene, _ = observe([234, -90])
    stone = scene["stone"]
    item = _obstacle(explicit=False)
    item.update(clipped=True, radius_mm=item["observed_radius_mm"] + 2 * sim.table["stone_radius_mm"])
    assert not geo.obstacle_clear(sim.table, item, stone["xy"], 45)
    with pytest.raises(ValueError, match="间距不足"):
        geo.scene_geometry(sim.table, {**scene, "items": [stone, item]})
    for field in ({"obstacle": True}, {"unverified": True}, {"color": "obstacle"}):
        with pytest.raises(ValueError, match="不能作为抓取目标"):
            geo.scene_geometry(sim.table, {**scene, "stone": {**stone, **field}})


def test_physical_obstacles_include_drop_and_registered_solids_outside_pick_guide():
    sim, scene, _ = observe([234, -90])
    stone = scene["stone"]
    for item, message in (
        (_obstacle(scene["destination"]["xy"], (4, 20)), "落点间距不足"),
        (_obstacle((25, -88), (6, 26)), "卡口"),
        (_obstacle((578, -130), (4, 20)), "底板边界"),
    ):
        with pytest.raises(ValueError, match=message):
            geo.scene_geometry(sim.table, {**scene, "items": [stone, item]})
    table = {**sim.table, "obstacles": [[263, -130, 90, 265, -120, 100]]}
    with pytest.raises(ValueError, match="固定障碍物"):
        geo.scene_geometry(table, {**scene, "items": [stone, _obstacle()]})


@ENGINE
@pytest.mark.parametrize("points", [37, 320])
def test_rotated_mesh_after_projection_and_vertex_limit_encloses_every_input_point(points):
    sim, scene, _ = observe([234, -90])
    theta = np.arange(points) * (2 * np.pi / points)
    raw = np.float32(np.column_stack([84 * np.cos(theta), 4 * np.sin(theta)]))[:, None, :]
    transform = np.array([[0.8, 0.6, 296], [-0.6, 0.8, -248], [0, 0, 1]])
    obstacle = color_vision._unverified_stone(raw, transform, "obstacle", sim.table, clipped=False)
    assert len(obstacle["outline_mm"]) == (points if points < color_vision.MAX_OUTLINE_POINTS else 4)
    arm = ColorPlanner(sim.cal, sim.limits, None, sim.cfg)
    arm.set_scene({**scene, "items": [scene["stone"], obstacle]})
    vertices = mesh_vertices_mm(arm.world, "邻近物体 1")
    raw_mm = raw[:, 0] @ transform[:2, :2].T + transform[:2, 2]
    angles = np.linspace(0, 2 * np.pi, 1440)
    axes = np.stack([np.cos(angles), np.sin(angles)])
    assert ((vertices[:, :2] @ axes).max(axis=0) - (raw_mm @ axes).max(axis=0)).min() >= sim.table["uncertainty_mm"]


def test_all_numbered_slots_check_obstacle_against_selected_fixed_drop():
    sim, scene, _ = observe([234, -90])
    stone = scene["stone"]
    for slot in sim.table["destinations"]:
        local = {**sim.table, "fixed_drop": {"xy": slot["xy"]}}
        item = _obstacle(slot["xy"], (6, 24))
        scene["destination"]["xy"] = slot["xy"]
        with pytest.raises(ValueError, match="落点间距不足"):
            geo.scene_geometry(local, {**scene, "items": [stone, item]})


@ENGINE
@pytest.mark.parametrize("adaptive", [False, True])
def test_unknown_obstacle_height_protects_the_arm_above_pick_height(adaptive):
    sim, scene, _ = observe([234, -90])
    arm = ColorPlanner(sim.cal, sim.limits, None, {**sim.cfg, "adaptive_pick": adaptive})
    stone = scene["stone"]
    # A peer with valid geometry is a mesh even for a fixed J5 approach.
    arm.set_scene(scene)
    mesh_vertices_mm(arm.world, "邻近物体 1")
    xyz = np.array([*stone["xy"], 90.0])
    goal = arm._ik(xyz, np.pi / 2, 2048, sim.cfg["open_tick"], 0)
    # Same footprint. A surveyed low stone clears the elbow, an obstacle of
    # unknown height beneath the elbow must block even an empty-arm transfer.
    scene["items"] = [stone, _obstacle((100, -65), (6, 26), explicit=False)]
    arm.set_scene(scene)
    arm.check(goal)
    scene["items"] = [stone, _obstacle((100, -65), (6, 26))]
    arm.set_scene(scene)
    vertices = mesh_vertices_mm(arm.world, "邻近物体 1")
    assert vertices[:, 2].max() == pytest.approx(1000)
    with pytest.raises(ValueError, match="邻近物体"):
        arm.check(goal)
