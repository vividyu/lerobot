"""Folded-start checks using synthetic images, encoder samples and MuJoCo only."""

from copy import deepcopy

import pytest

from studio.backend import table_reach
from studio.backend.table_config import fixed_template
from studio.backend.table_sim import TableSimulation
from studio.backend.table_unfold import STEPS

pytestmark = pytest.mark.base
FOLDED = [972, 3044, 1071, 2078, 2052, 1198]


@pytest.mark.parametrize(
    "width,height,boxes,expected",
    [
        (None, None, [], "净空"),
        (50, 500, [], "展开左界"),
        (300, 260, [], "展开高度上限"),
        (300, 500, [[-425, -151, -4, -155, 77, 112]], "固定障碍物"),
        (300, 500, [[100, -20, 270, 120, 15, 380]], "转入板内"),
    ],
)
def test_unfold_preflights_every_leg_before_writes(width, height, boxes, expected):
    cfg = fixed_template()
    cfg["table"].update(start_ticks=FOLDED.copy(), obstacles=boxes)
    if width is not None:
        cfg["table"]["unfold"] = {"left_mm": width, "height_mm": height}
    sim = TableSimulation(cfg)
    result = sim.run()
    assert result["phase"] == "error" and expected in result["message"], result["message"]
    assert sim.q == FOLDED and not sim.writes and not sim.release_count
    with pytest.raises(ValueError, match="净距"):
        sim.planner.check(FOLDED)


def test_unfold_cannot_be_used_to_escape_an_unrecognised_pose():
    sim = TableSimulation(fixed_template(), scenario="unfold")
    sim.q[4] += 200
    result = sim.run()
    assert result["phase"] == "error" and "折叠范围" in result["message"], result["message"]
    assert not sim.writes


def test_unfold_rejects_possible_remaining_load_after_restart():
    sim = TableSimulation(fixed_template(), scenario="unfold")
    sim.q[5] = 1781
    result = sim.run()
    assert result["phase"] == "error" and "空爪" in result["message"], result["message"]
    assert not sim.writes and sim.q[5] == 1781


def test_surveyed_ceiling_still_applies_inside_board():
    cfg = fixed_template()
    cfg["table"]["unfold"] = {"left_mm": 300, "height_mm": 200}
    sim = TableSimulation(cfg)
    result = sim.run()
    assert result["phase"] == "error" and "展开高度上限" in result["message"], result["message"]
    assert not sim.writes


def test_valid_pose_skips_departure_even_when_clearance_is_configured(monkeypatch):
    cfg = fixed_template()
    cfg["table"]["unfold"] = {"left_mm": 50, "height_mm": 500}
    sim = TableSimulation(cfg)
    send = sim.sort_segment

    def observe(frames, guard, feedback):
        assert sim.result["step"] not in STEPS
        send(frames, guard, feedback)

    monkeypatch.setattr(sim, "sort_segment", observe)
    result = sim.run()
    assert result["phase"] == "completed", result["message"]
    assert sim.release_count == 1


def test_reach_probes_corrections_from_inside_after_folded_start(monkeypatch):
    sim = TableSimulation(fixed_template(), scenario="unfold")
    sim.table["reserve_mm"] = 2
    # Exercise one interior grid point including its four orthogonal offsets.
    monkeypatch.setattr(table_reach, "grid", lambda *_: ([[200, -133]], [sim.destination.tolist()]))
    rows = list(table_reach.build_map(sim.cfg, sim.cal, sim.limits, 0, sim.cancel))
    assert len(rows) == 1 and rows[0]["ok"], rows
    assert not sim.writes and sim.q == FOLDED


def test_unfold_from_surveyed_fold_restores_fences_and_holds_jaw(monkeypatch):
    cfg = fixed_template()
    original = deepcopy(cfg)
    sim = TableSimulation(cfg, scenario="unfold")
    steps = []
    send = sim.sort_segment

    def observe(frames, guard, feedback):
        step = sim.result["step"]
        if step in STEPS:
            steps.append(step)
            assert all(q[5] == FOLDED[5] for q in frames)
            for a, b in zip(frames, frames[1:]):
                assert max(abs(x - y) for x, y in zip(a, b, strict=True)) <= 10
            if step == STEPS[0]:
                assert all(q[:2] + q[3:] == FOLDED[:2] + FOLDED[3:] for q in frames)
                assert frames[-1][2] > FOLDED[2] + 150
        if step == "张开夹爪":
            with pytest.raises(ValueError, match="净距"):
                sim.planner.check(FOLDED)
        send(frames, guard, feedback)

    monkeypatch.setattr(sim, "sort_segment", observe)
    result = sim.run()
    assert result["phase"] == "completed", result["message"]
    assert tuple(steps) == STEPS and result["simulation"]["release_error_mm"] < 7
    assert sim.release_count == 1 and cfg == original
    with pytest.raises(ValueError, match="净距"):
        sim.planner.check(FOLDED)


@pytest.mark.parametrize(
    "fault,reason",
    [("jaw", "开度"), ("stuck", "未跟上"), ("cancel", "停止"), ("camera", "双摄")],
)
def test_unfold_faults_stop_before_shoulder_without_recovery(monkeypatch, fault, reason):
    sim = TableSimulation(fixed_template(), scenario="unfold")
    send = sim.fixed_feedback

    def interrupt(step, target):
        assert step == STEPS[0]
        sample = send(step, target)
        if fault == "jaw":
            sample[5] += 25
        elif fault == "stuck":
            sample[2] = FOLDED[2]
        elif fault == "cancel":
            sim.cancel.set()
        elif fault == "camera":
            sim.front.stopped.set()
        sim.q = sample
        return sample

    monkeypatch.setattr(sim, "fixed_feedback", interrupt)
    result = sim.run()
    assert result["phase"] == "error" and reason in result["message"], result["message"]
    assert sim.writes and not sim.grasp_attempts and not sim.release_count
    assert result["step"] == STEPS[0]
    with pytest.raises(ValueError, match="净距"):
        sim.planner.check(FOLDED)
