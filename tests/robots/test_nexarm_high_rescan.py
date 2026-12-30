"""R1 high standby and last-moment perception through the memory-only OEM gateway."""

import math
import struct
import sys

import pytest

from lerobot.motors.nexarm.nexarm import CMD_WRITE_POS
from studio.backend import table_unfold
from tests.robots.test_nexarm_collision_only_mode import _configure_relaxed_sim
from tests.robots.test_nexarm_contest_joint import _wait
from tests.robots.test_nexarm_fixed_joint import fixed, rig  # noqa: F401
from tests.robots.test_nexarm_folded_open import HIGH, _standby

pytestmark = [pytest.mark.base, pytest.mark.parametrize("fixed", ["r1"], indirect=True)]

START = [1024, 3141, 1063, 2191, 2064, 2635]
STONES = [("green", [207, -87]), ("red", [128, -139]), ("brown", [220, -168])]
RESCAN = "张爪后重新识别"


def _run(rig, fixed, monkeypatch, stones, change=None):
    _standby(rig, fixed)
    fixed.q = START.copy()
    rig.sim.step("POSE " + " ".join(map(str, START)))
    _configure_relaxed_sim(fixed)
    fixed.set_stones(stones)
    state = rig.post("calibrate", config=fixed.cfg, confirmed=True).json()
    log = []
    write = rig.sim.write
    render = fixed.render_front

    def record(data):
        if data[4] == CMD_WRITE_POS:
            log.append((rig.task.state["step"], list(struct.unpack("<6h", data[5:-1]))))
        return write(data)

    def expose():
        if rig.task.state["step"] == RESCAN:
            if change and not any(step == RESCAN for step, _ in log):
                change()
            log.append((RESCAN, fixed.q.copy()))
        return render()

    monkeypatch.setattr(rig.sim, "write", record)
    monkeypatch.setattr(fixed, "render_front", expose)
    result = rig.post(
        "auto", colors=[color for color, _ in stones], calibration_id=state["calibration_id"],
        confirmed=True, allow_folded_open=True,
    )
    assert result.status_code == 200, result.text[:300]
    return _wait(rig), log


def test_field_fold_then_three_colors_with_fresh_scene(rig, fixed, monkeypatch):  # noqa: F811
    result, log = _run(rig, fixed, monkeypatch, STONES)
    assert result["phase"] == "completed", result["message"]
    assert fixed.release_count == fixed.grasp_attempts == 3, result["batch"]
    assert all(e["detached"] and e["independent_contained"] for e in fixed.release_events)
    steps = [s for s, _ in log]
    high = steps.index(table_unfold.HIGH_STEP)
    opening = steps.index("张开夹爪")
    assert 0 < high < opening
    assert all(s == table_unfold.ESCAPE_STEP and q[:2] == START[:2] and q[3:] == START[3:]
               for s, q in log[:high])
    assert all(q[5] == START[5] for _, q in log[:opening])
    assert log[opening - 1][1] == [*HIGH[:5], START[5]]
    assert table_unfold.ESCAPE_STEP not in steps[opening:]
    for i, step in enumerate(steps):
        if step == "接近玉石" and steps[i - 1] != step:
            assert steps[i - 1] == RESCAN
            assert log[i - 1][1][5] == fixed.cfg["open_tick"]


def test_post_open_target_shift_updates_first_approach(rig, fixed, monkeypatch):  # noqa: F811
    target = [197, -130]
    seen = []
    segment = rig.mgr.sort_segment

    def record(frames, guard, feedback):
        if rig.task.state["step"] == "接近玉石":
            seen.append(rig.task.planner.tcp(frames[-1])[:2])
        return segment(frames, guard, feedback)

    monkeypatch.setattr(rig.mgr, "sort_segment", record)
    result, _ = _run(rig, fixed, monkeypatch, [("green", [185, -130])],
                     lambda: fixed.set_stones([("green", target)]))
    assert result["phase"] == "completed" and seen, result["message"]
    assert math.dist(seen[0], target) < 3
    assert fixed.release_count == 1 and fixed.release_events[0]["detached"]


def test_green_and_rose_after_passive_settling(rig, fixed, monkeypatch):  # noqa: F811
    segment = rig.mgr.sort_segment
    samples = [
        [1024, 3126, 1063, 2191, 2065, 2635],
        [1024, 3093, 1062, 2191, 2064, 2635],
    ]

    def settled(frames, guard, feedback):
        if rig.task.state["step"] != table_unfold.ESCAPE_STEP:
            return segment(frames, guard, feedback)

        def read(target, actual):
            if samples:
                actual = samples.pop(0)
            else:
                actual = [actual[0], 3093, *actual[2:]]
            feedback(target, actual)

        segment(frames, guard, read)
        fixed.q[1] = 3093
        rig.sim.step("POSE " + " ".join(map(str, fixed.q)))

    monkeypatch.setattr(rig.mgr, "sort_segment", settled)
    result, log = _run(rig, fixed, monkeypatch, [("green", [153, -100]), ("red", [228, -176])])
    assert not samples and result["phase"] == "completed", result["message"]
    assert {e["number"] for e in result["batch"]["items"] if e["state"] == "completed"} == {1, 2}
    assert fixed.release_count == fixed.grasp_attempts == 2
    assert all(e["detached"] and e["independent_contained"] for e in fixed.release_events)
    assert all(q[1] == START[1] for step, q in log if step == table_unfold.ESCAPE_STEP)


@pytest.mark.parametrize("late", [False, True])
def test_new_rigid_obstacle_prevents_approach(rig, fixed, monkeypatch, late):  # noqa: F811
    task_module = sys.modules[type(rig.task).__module__]
    vision = sys.modules[task_module.ColorCycle.__module__].vision
    scan = vision.scan
    inserted = []

    def changed(*args, **kwargs):
        scene = scan(*args, **kwargs)
        if kwargs.get("reference") is not None and (not late or rig.task.state["step"] == RESCAN):
            inserted.append(True)
            scene["items"].append({
                "kind": "stone", "obstacle": True, "unverified": True, "color": "obstacle",
                "xy": [185, -70], "radius_mm": 14.15, "outer_radius_mm": 14.15,
                "outline_mm": [[175, -80], [195, -80], [195, -60], [175, -60]],
            })
        return scene

    monkeypatch.setattr(vision, "scan", changed)
    result, log = _run(rig, fixed, monkeypatch, [("green", [185, -130])])
    assert inserted and not fixed.grasp_attempts
    assert "接近玉石" not in [s for s, _ in log], result["message"]
    if late:
        assert any(s == RESCAN for s, _ in log)
    else:
        assert not log
    assert result["phase"] == "error" or result["batch"]["items"][0]["state"] == "skipped"
