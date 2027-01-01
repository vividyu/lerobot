"""R2 competition rounds on virtual curved trays via the OEM follower simulator."""

import math

import pytest

from tests.robots.test_nexarm_contest_joint import _approve, _wait
from tests.robots.test_nexarm_fixed_joint import fixed, rig  # noqa: F401
from tests.robots.test_nexarm_folded_open import _standby
from tests.robots.test_nexarm_r1_tray_joint import _assert_independent_deliveries, _configure_curved_bowls

pytestmark = [pytest.mark.base, pytest.mark.parametrize("fixed", ["r2"], indirect=True)]


@pytest.mark.parametrize("scenario", ["normal", "miss_once", "drag"])
def test_r2_continuous_round_from_standby(rig, fixed, monkeypatch, scenario):  # noqa: F811
    """The green centre is outside R1. Only the simulated encoders and pixels are perturbed."""
    _standby(rig, fixed)
    _configure_curved_bowls(fixed)
    fixed.cfg["collision_only_mode"] = True
    fixed.tool_offset_mm = [-3.6, 2.0]
    if scenario == "miss_once":
        fixed.scenario = scenario

    views, motions, drift = [], [], []
    render, feedback = fixed.render_wrist, fixed.fixed_feedback

    def camera():
        frame = render()
        step = rig.task.state["step"]
        if step in {"夹爪视觉纠偏", "下降至观察高度", "近距复核", "下降抓取", "合爪前预检"}:
            x, y, z = fixed.planner.tcp(fixed.q)
            dx, dy = fixed.tool_offset_mm
            views.append((step, fixed.color, z, math.dist(fixed.pick, [x + dx, y + dy])))
        return frame

    def encoders(step, goal):
        # Inject a lateral displacement at the first loaded feedback samples.
        if fixed.color == "red" and step == "提起核验" and len(drift) < 3:
            goal = goal.copy()
            goal[0] += 65 if scenario == "drag" else 7
            x, y, z = fixed.planner.tcp(goal)
            drift.append((math.dist([x, y], fixed.planner._pick), z))
        return feedback(step, goal)

    monkeypatch.setattr(fixed, "render_wrist", camera)
    monkeypatch.setattr(fixed, "fixed_feedback", encoders)
    monkeypatch.setattr(rig.task, "record_feedback", motions.append)
    stones = [("green", [125, -80]), ("red", [210.3, -80])]
    _approve(rig, fixed, stones, ["green", "red"], allow_folded_open=True)
    result = _wait(rig)
    assert drift and drift[-1][1] < 11, (drift, result["message"])
    if scenario == "drag":
        assert drift[-1][0] > 15
        assert result["phase"] == "error" and result["possible_load"] and fixed.grasped
        assert "夹持物" in result["message"] and "底板" in result["message"]
        _assert_independent_deliveries(fixed, [1])
        return

    assert result["phase"] == "completed", (result["message"], result["batch"])
    assert 2 < drift[-1][0] < 5
    assert [(s, color) for s, color, *_ in views] == [("夹爪视觉纠偏", c) for c, _ in stones]
    assert all(abs(z - 46) < 1 and 4 <= error <= 5 for _, _, z, error in views), views
    steps = [m["step"] for m in motions]
    assert steps.count("下降抓取") == 2 and fixed.grasp_attempts == 2
    assert {"下降至观察高度", "近距复核", "夹爪视觉纠偏"}.isdisjoint(steps)
    lift = next(m for m in motions if m["color"] == "red" and m["step"] == "提起核验")
    assert lift["peak_arm_error_ticks"][0] == 7
    empty = scenario == "miss_once"
    if empty:
        retreat = next(m for m in motions if m["step"] == "空夹撤离")
        assert retreat["color"] == "green" and fixed.planner.tcp(retreat["actual"])[2] == pytest.approx(81, abs=1)
    assert [i["state"] for i in result["batch"]["items"]] == ["skipped" if empty else "completed", "completed"]
    _assert_independent_deliveries(fixed, [2] if empty else [1, 2])
    assert not result["possible_load"] and not fixed.grasped
