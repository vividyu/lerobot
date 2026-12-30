"""Offline R1 camera recovery through the production high-standby and pickup planners."""

import threading
import time
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from studio.backend import color_task, table_unfold
from studio.backend.bus_manager import default_urdf_calibration, v1_joint_limits
from studio.backend.color_planner import ColorPlanner
from studio.backend.sort_paths import ClearanceError
from tests.robots.test_nexarm_collision_only_mode import _r1_relaxed_cfg

pytestmark = pytest.mark.base

_HOME = [968, 3045, 1071, 2073, 2050, 2599]
_START = [1024, 3141, 1063, 2191, 2064, 2635]
_PICK = (153.0, -100.0)
_OBSTACLE = {
    "kind": "stone", "color": "obstacle", "obstacle": True, "unverified": True, "clipped": False,
    "xy": [185.0, -70.0], "radius_mm": 14.15, "outer_radius_mm": 14.15, "observed_radius_mm": 14.15,
    "outline_mm": [[175.0, -80.0], [195.0, -80.0], [195.0, -60.0], [175.0, -60.0]],
    "box": [290, 162, 20, 20],
}


class _Camera:
    def __init__(self, index: int):
        self.open_index = index
        self.stopped = threading.Event()
        self.frame = np.zeros((480, 640, 3), dtype=np.uint8)
        self.frame[10:20] = index

    @property
    def timestamp(self) -> float:
        return time.perf_counter()

    def next_frame(self, after: float) -> tuple[float, np.ndarray]:
        return self.timestamp, self.frame


@pytest.fixture
def cycle() -> color_task.ColorCycle:
    cfg = _r1_relaxed_cfg()
    stone = {
        "kind": "stone", "color": "green", "xy": list(_PICK), "uv": [300.0, 220.0],
        "radius_mm": 15.0, "outer_radius_mm": 15.0, "box": [290, 210, 20, 20],
    }
    scene = {
        "stone": stone, "tray": None, "items": [deepcopy(stone)], "reason": "",
        "destination": {"kind": "fixed", "xy": cfg["table"]["fixed_drop"]["xy"], "outer_radius_mm": 40.0},
    }
    planner = ColorPlanner(default_urdf_calibration(), v1_joint_limits({}), None, cfg, home=_HOME.copy())
    planner.set_scene(scene)
    return color_task.ColorCycle(
        SimpleNamespace(pick_valid=lambda _: True), planner, cfg, scene, "green", threading.Event(),
        lambda **_: None, lambda: None, _Camera(90), _Camera(91),
    )


def _centres(planner: ColorPlanner) -> set[tuple[float, float]]:
    return {tuple(item[:2]) for item in planner.world.shape[2]}


def test_recovered_high_preserves_target_and_obstacle_across_rescan(cycle, monkeypatch):
    """A rigid obstacle seen only while resuming must survive release of the departure world."""
    planner = cycle.planner
    departure = table_unfold.plan_departure(planner, _START.copy(), cycle.scene, cycle.guard)
    assert departure is not None and departure.via_high
    high = departure.targets[-1]
    paused = [1020, 3134, 1168, 2182, 2063, 2635]
    # Mock only optical inputs. Use the real recovery, scene merge, MuJoCo model and preflight.
    scan = deepcopy(cycle.reviewed)
    scan["items"].append(deepcopy(_OBSTACLE))
    monkeypatch.setattr(color_task, "fresh_front", lambda cam, *_a, **_kw: cam.frame)
    monkeypatch.setattr(color_task.table_vision, "prepare_front", lambda im, cfg, _: (im, cfg, {}, {}))
    monkeypatch.setattr(color_task.vision, "scan", lambda *_a, **_kw: deepcopy(scan))
    monkeypatch.setattr(color_task.fixed_vision, "observed_slots", lambda *_a: [])
    monkeypatch.setattr(color_task.table_evidence, "check_pick_view", lambda *_a, **_kw: False)

    obstacle = tuple(_OBSTACLE["xy"])
    with departure.checking(planner, cycle.guard):
        assert _PICK in _centres(planner)
        frames = cycle._resume_leg(table_unfold.HIGH_STEP, high, None, paused.copy)
        assert frames[0] == paused and frames[-1] == high
        assert {_PICK, obstacle} <= _centres(planner)
    assert obstacle in _centres(planner)
    assert _PICK not in _centres(planner)

    # The fingers hide the obstacle in the next scan. Never discard it when reselecting the target.
    scan["items"].pop()
    opened = [*high[:5], cycle.cfg["open_tick"]]
    cycle.bus.sort_read = opened.copy
    try:
        cycle._observe_after_open()
        path = planner.segment(opened, [*_PICK, 80.0], opened[5], step="接近玉石")
    except ClearanceError:
        # A blocked approach is acceptable only if the new obstacle was retained.
        assert obstacle in _centres(planner)
        return
    assert obstacle in _centres(planner)
    assert min(planner.world.clearance(q, ignore_arm_self=True)[0] for q in path) > 0.002


def test_lift_recovery_preserves_only_the_initial_support_contact(cycle, monkeypatch):
    """At lift onset the stone still rests on the board. Resume must use normal lift geometry."""
    planner = cycle.planner
    planner.contact = {"hold": 1781, "actual": 1781, "contact_detected": True}
    start = [1316, 1622, 1760, 2366, 2048, 1781]
    xyz = [*_PICK, 80.0]
    monkeypatch.setattr(cycle, "verify_hold", lambda: None)
    monkeypatch.setattr(cycle, "tray_frame", lambda **_: None)
    initial = planner.segment(start, xyz, cycle.cfg["close_tick"], vertical=True, step="提起核验")
    assert planner.world.lifting
    resumed = cycle._resume_leg("提起核验", initial[-1], xyz, start.copy)
    assert resumed[0] == start and resumed[-1] == initial[-1]
    assert all(frame[5] == 1781 for frame in resumed)
    # A horizontal departure at pickup height must still respect the board.
    with pytest.raises(ClearanceError, match="夹持物.*底板|底板.*夹持物"):
        planner.segment(start, [200.0, -120.0, 80.0], cycle.cfg["close_tick"], step="搬运至 B 点")
