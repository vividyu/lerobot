"""Tabletop feedback replay. No ports, hardware, background services or wall clock."""

from copy import deepcopy

import pytest

from studio.backend.color_task import check_neighbors
from studio.backend.motion_feedback import MotionFeedback
from studio.backend.table_config import fixed_template
from studio.backend.table_sim import TableSimulation
from studio.backend.table_unfold import STEPS

pytestmark = pytest.mark.base
START = [972, 3044, 1071, 2078, 2052, 1198]


@pytest.mark.parametrize("response", [-4, 0])
def test_small_wrist_correction_alone_cannot_prove_a_jam(response):
    monitor = MotionFeedback("移至预抓高度", START)
    for command in (1, 4, 8, 13, 17):
        target, actual = START.copy(), START.copy()
        target[3] += command
        actual[3] += response
        monitor.sample(target, actual)
    monitor.sample(target, actual, final=True)
    assert monitor.report(target, actual)["error_ticks"][3] == response - 17


@pytest.mark.parametrize("bias", [35, 56])
def test_preloaded_elbow_replans_shoulder_from_measured_lift(monkeypatch, bias):
    sim = TableSimulation(fixed_template(), scenario="unfold")
    follow = sim.fixed_feedback
    send = sim.sort_segment
    shoulder = []

    def load(step, goal):
        sample = follow(step, goal)
        if step == STEPS[0]:
            sample[2] = max(START[2], goal[2] - bias)
            sim.q = list(sample)
        return sample

    def observe(frames, guard, feedback):
        if sim.result["step"] == STEPS[1]:
            shoulder.append(frames[0])
        send(frames, guard, feedback)

    monkeypatch.setattr(sim, "fixed_feedback", load)
    monkeypatch.setattr(sim, "sort_segment", observe)
    result = sim.run()
    assert result["phase"] == "completed", result["message"]
    elbow = next(row for row in result["motion_feedback"] if row["step"] == STEPS[0])
    assert elbow["error_ticks"][2] == -bias
    assert shoulder == [elbow["actual"]]


@pytest.mark.parametrize("response", [0, -6])
def test_motion_of_other_axes_cannot_hide_stalled_or_reversed_elbow(response):
    monitor = MotionFeedback("提起核验", START)
    with pytest.raises(RuntimeError, match="J3.*卡住"):
        for i in range(1, 10):
            target, actual = START.copy(), START.copy()
            actual[1] = target[1] = START[1] - i * 20
            target[2] += i * 20
            actual[2] += i * response + i % 2
            monitor.sample(target, actual)
    assert i < 9


def test_progress_with_persistent_tracking_bias_is_not_stall():
    monitor = MotionFeedback("搬运至 B 点", START)
    for i in range(1, 14):
        target, actual = START.copy(), START.copy()
        target[0] += 24 * i
        actual[0] += 24 * i - 140
        actual[5] += 100
        monitor.sample(target, actual)
    monitor.sample(target, actual, final=True)
    assert monitor.report(target, actual)["peak_arm_error_ticks"][0] == 140


def test_measured_pose_after_large_transit_offset_is_the_next_start(monkeypatch):
    sim = TableSimulation(fixed_template())
    send = sim.sort_segment
    recorded = []

    def offset(frames, guard, feedback):
        step = sim.result["step"]
        if step in ("高位对中", "移至预抓高度"):
            recorded.append((step, frames))
        send(frames, guard, feedback)
        if step == "接近玉石":
            sim.q[0] += 125

    monkeypatch.setattr(sim, "sort_segment", offset)
    result = sim.run()
    assert result["phase"] == "completed", result["message"]
    leg = next(row for row in result["motion_feedback"] if row["step"] == "接近玉石")
    assert leg["error_ticks"][0] == 125 and leg["xy_error_mm"] > 16
    assert [name for name, _ in recorded] == ["高位对中", "移至预抓高度"]
    center, descent = (frames for _, frames in recorded)
    assert center[0] == leg["actual"] and descent[0] == center[-1]
    xy_path = [sim.planner.tcp(q) for q in center]
    assert max(abs(p[2] - xy_path[0][2]) for p in xy_path) <= 1
    assert max(abs(a - b) for a, b in zip(xy_path[-1][:2], xy_path[0][:2])) > 10
    for q in descent:
        assert sim.planner.tcp(q)[:2] == pytest.approx(xy_path[-1][:2], abs=1)
    assert sim.release_count == 1


@pytest.mark.parametrize("step,operation", [("合爪前预检", "合爪"), ("松爪前复核", "松爪")])
def test_new_stable_pose_is_used_after_preflight(monkeypatch, step, operation):
    sim = TableSimulation(fixed_template())
    read, send = sim.sort_read, sim.sort_segment
    poses = []
    reads = 0

    def shifted():
        nonlocal reads
        if sim.result["step"] == step:
            reads += 1
            if reads == 2:
                sim.q[4] += 9
                poses.append(list(sim.q))
        return read()

    def observe(frames, guard, feedback):
        if sim.result["step"] == operation and len(poses) == 1:
            poses.append(frames[0])
        send(frames, guard, feedback)

    monkeypatch.setattr(sim, "sort_read", shifted)
    monkeypatch.setattr(sim, "sort_segment", observe)
    result = sim.run()
    assert result["phase"] == "completed", result["message"]
    assert len(poses) == 2 and poses[0] == poses[1]


def test_same_colour_neighbour_remains_an_obstacle_after_pick():
    item = {"kind": "stone", "color": "green", "xy": [100, -90], "uv": [35, 80], "outer_radius_mm": 15}
    selected = {**item, "xy": [25, -105], "uv": [55, 60], "selected": True}
    before = {"stone": selected, "items": [selected, item]}
    after = {"stone": None, "stone_missing": True, "items": [deepcopy(item)]}
    check_neighbors(before, after)
    after["items"][0]["xy"][0] += 10
    with pytest.raises(ValueError, match="邻近物体"):
        check_neighbors(before, after)


def test_stationary_joint_distinguishes_one_static_load_shift_from_continuous_drift():
    monitor = MotionFeedback("合爪", START)
    sample = START.copy()
    sample[2] -= 56
    for _ in range(9):
        monitor.sample(START, sample)
    with pytest.raises(RuntimeError, match="J3.*持续偏移"):
        for _ in range(6):
            sample[2] -= 8
            monitor.sample(START, sample)
