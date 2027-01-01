"""Single-stone misses under the OEM simulator, with in-memory USB and synthetic cameras."""

from __future__ import annotations

import math
import sys
from types import ModuleType

import pytest

from lerobot.motors.nexarm.nexarm import CMD_WRITE_POS
from studio.backend.sort_round import PickMiss, SortRound
from studio.backend.table_config import template
from studio.backend.table_sim import TableSimulation
from tests.robots import test_nexarm_v1 as v1
from tests.robots.test_nexarm_collision_only_mode import _configure_relaxed_sim
from tests.robots.test_nexarm_color_joint import Scene
from tests.robots.test_nexarm_contest_joint import _wait
from tests.robots.test_nexarm_fixed_joint import fixed, rig  # noqa: F401
from tests.robots.test_nexarm_folded_open import _standby

pytestmark = pytest.mark.base


def test_unhandled_alignment_fault_never_advances_a_round() -> None:
    batch = SortRound(template("r1"), ["green", "red"])
    tried = []

    def fail(item: dict) -> None:
        tried.append(item["number"])
        raise PickMiss("仍在低位")

    with pytest.raises(PickMiss):
        batch.run(fail, lambda: None, lambda **kwargs: None)
    assert tried == [1]
    assert not batch.delivered


def _start(rig: Scene, fixed: TableSimulation, colors: list[str]) -> dict:  # noqa: F811
    _standby(rig, fixed)
    _configure_relaxed_sim(fixed)
    fixed.set_stones([("green", [164.0, -180.0]), ("red", [219.0, -95.0])])
    saved = rig.post("calibrate", config=fixed.cfg, confirmed=True)
    assert saved.status_code == 200, saved.text[:300]
    accepted = rig.post(
        "auto", colors=colors, calibration_id=saved.json()["calibration_id"],
        confirmed=True, allow_folded_open=True,
    )
    assert accepted.status_code == 200, accepted.text[:300]
    return _wait(rig)


def _module(rig: Scene) -> ModuleType:  # noqa: F811
    # TestClient may have imported backend under a different package prefix.
    return sys.modules[type(rig.task).__module__]


def test_round_warnings_deduplicate_status_and_logs(rig: Scene, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    task, logs = rig.task, []
    monkeypatch.setattr(_module(rig).sort_policy, "MAX_WARNINGS", 2)
    monkeypatch.setattr(task.logs, "emit", lambda text, level: logs.append(text))
    task.emit_warning("neighbors", "邻石间距 3 mm", "预抓")
    task.emit_warning("vision", "反光", "识别")
    task.emit_warning("neighbors", "邻石间距 4 mm", "预抓")
    task.emit_warning("planner", " 邻石间距 3 mm ", "下降")
    task.emit_warning("neighbors", "邻石间距 2 mm", "下降")
    task.emit_warning("neighbors", "邻石间距 3 mm", "预抓")
    assert [w["message"] for w in task.status()["warnings"]] == ["反光", "邻石间距 2 mm"]
    assert len(logs) == 3
    task.clear_observation("下一轮")
    task.emit_warning("neighbors", "邻石间距 3 mm", "预抓")
    assert len(task.status()["warnings"]) == 1
    assert len(logs) == 4 and logs[-1] == logs[0]


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
@pytest.mark.parametrize("blind", [False, True])
def test_pair_from_standby_uses_only_hover_pixels(
    rig: Scene, fixed: TableSimulation, monkeypatch: pytest.MonkeyPatch, blind: bool,  # noqa: F811
) -> None:
    """The virtual tool offset affects both wrist pixels and physical contact."""
    render = fixed.render_wrist
    views, motions = [], []
    fixed.tool_offset_mm = [-3.6, 2.0]

    def wrist():
        frame = render()
        step = rig.task.state["step"]
        if step in {"夹爪视觉纠偏", "下降至观察高度", "近距复核", "下降抓取", "合爪前预检"}:
            x, y, z = fixed.planner.tcp(fixed.q)
            dx, dy = fixed.tool_offset_mm
            views.append((step, fixed.color, z, math.dist(fixed.pick, [x + dx, y + dy])))
            if blind and fixed.color == "green":
                frame[(frame == fixed.paint).all(axis=2)] = 175
        return frame

    monkeypatch.setattr(fixed, "render_wrist", wrist)
    monkeypatch.setattr(rig.task, "record_feedback", motions.append)
    result = _start(rig, fixed, ["green", "red"])
    assert result["phase"] == "completed", (result["message"], result["batch"])
    assert [i["state"] for i in result["batch"]["items"]] == ["completed", "completed"]
    assert fixed.grasp_attempts == 2 and [e["slot_id"] for e in fixed.release_events] == [1, 2]
    assert all(e["detached"] and e["independent_contained"] for e in fixed.release_events)
    assert [(step, color) for step, color, *_ in views] == [("夹爪视觉纠偏", "green"), ("夹爪视觉纠偏", "red")]
    assert all(abs(z - 45) < 1 and 4 <= error <= 5 for _, _, z, error in views)
    steps = [m["step"] for m in motions]
    assert steps.count("下降抓取") == 2
    assert {"下降至观察高度", "近距复核", "夹爪视觉纠偏"}.isdisjoint(steps)
    assert any(w["code"] == "wrist_align" for w in result["warnings"]) == blind


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
@pytest.mark.parametrize(
    "fault,colors",
    [("vision", ["green", "red"]), ("error", ["green", "red"]), ("empty", ["green", "red"]), ("empty", ["green"])],
)
def test_missed_pick_withdraws_then_preflights_remaining_colour(
    rig: Scene, fixed: TableSimulation, monkeypatch: pytest.MonkeyPatch, fault: str, colors: list[str],  # noqa: F811
) -> None:
    mod = _module(rig)
    correction = mod.vision.correction_report
    prepare = rig.task._prepare_auto
    warn = rig.task.emit_warning
    starts, motions, alerts = [], [], []

    def observe(*args, **kwargs):
        starts.append((rig.task.state["color"], list(fixed.q)))
        return prepare(*args, **kwargs)

    def invalid_result(*args, **kwargs):
        obs, report = correction(*args, **kwargs)
        if rig.task.state["color"] == "green":
            if fault == "error":
                raise RuntimeError("腕摄模型推理失败")
            obs["delta"] = [math.nan, 0]
        return obs, report

    def notice(code, *args, **kwargs):
        if code in {"pick_miss", "empty_grip"}:
            alerts.append((code, rig.task.state["color"], list(fixed.q)))
        return warn(code, *args, **kwargs)

    if fault != "empty":
        monkeypatch.setattr(mod.vision, "correction_report", invalid_result)
    else:
        fixed.scenario = "miss_once"
    monkeypatch.setattr(rig.task, "_prepare_auto", observe)
    monkeypatch.setattr(rig.task, "emit_warning", notice)
    monkeypatch.setattr(rig.task, "record_feedback", motions.append)
    result = _start(rig, fixed, colors)
    assert result["phase"] == "completed", (result["message"], result["batch"])
    first = [m for m in motions if m["color"] == "green"]
    assert first[-1]["step"] == "空夹撤离"
    before, after = [rig.task.planner.tcp(m["actual"]) for m in first[-2:]]
    assert math.dist(before[:2], after[:2]) < 2
    assert after[2] == pytest.approx(fixed.cfg["transit_z"], abs=1)
    assert first[-1]["actual"][5] == fixed.cfg["open_tick"]
    assert alerts == [("pick_miss", "green", first[-1]["actual"])]
    assert [s[0] for s in starts] == colors
    assert not result["possible_load"] and not rig.task.load_marker.exists()
    batch = result["batch"]
    missed = batch["items"][0]
    assert missed["state"] == "skipped" and missed["rechecks"] == 0
    assert 1 not in rig.task.round.delivered and batch["can_resume"]
    if fault != "empty":
        assert ("无效" if fault == "vision" else "腕摄模型推理失败") in missed["reason"]
        assert before[2] == pytest.approx(45, abs=1)
    else:
        assert missed["delivery_status"] == "empty_grip" and before[2] < 10
    assert fixed.grasp_attempts == len(colors) - int(fault != "empty")
    if len(colors) == 2:
        assert starts[1][1] == first[-1]["actual"]
        assert batch["items"][1]["state"] == "completed"
        assert [e["slot_id"] for e in fixed.release_events] == [2]
    else:
        assert not fixed.release_events and fixed.q == first[-1]["actual"]


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
@pytest.mark.parametrize("fault", ["estop", "serial", "camera", "limit", "load", "collision", "stall"])
def test_miss_cannot_mask_unsafe_handoff(
    rig: Scene, fixed: TableSimulation, monkeypatch: pytest.MonkeyPatch, fault: str,  # noqa: F811
) -> None:
    mod = _module(rig)
    writes = []

    def blocked(cycle, hover):
        writes.append(rig.sim.history.count(CMD_WRITE_POS))
        if fault == "estop":
            rig.api.post(v1.STOP)
        elif fault == "serial":
            rig.sim.drop = 96
        elif fault == "camera":
            cycle.wrist.stopped.set()
        elif fault == "limit":
            cycle.planner.limits[0, 1] = hover[0] - 1
        elif fault == "load":
            rig.task.publish(possible_load=True)
        elif fault == "collision":
            # Add real MuJoCo geometry at the actual jaw, not a mocked exception.
            x, y, _ = cycle.planner.tcp(hover)
            cycle.planner.cfg = {
                **cycle.cfg, "table": {
                    **cycle.cfg["table"], "obstacles": [[x - 60, y - 60, 0, x + 60, y + 60, 130]],
                },
            }
            cycle.planner.world = None
            cycle.planner.set_scene(cycle.scene)
        else:
            monkeypatch.setattr(fixed, "fixed_feedback", lambda step, goal: list(hover))
        raise mod.PickMiss("本块对准失败")

    monkeypatch.setattr(mod.ColorCycle, "align", blocked)
    result = _start(rig, fixed, ["green", "red"])
    assert len(writes) == 1 and writes[0] > 0
    assert result["phase"] in ("error", "stopped"), result["message"]
    assert all(item["state"] == "interrupted" for item in result["batch"]["items"])
    assert fixed.grasp_attempts == 0 and not fixed.release_events
    if fault != "stall":
        assert rig.sim.history.count(CMD_WRITE_POS) == writes[0]
    if fault == "estop":
        assert rig.mgr.get_snapshot()["estop"]
    if fault == "camera":
        assert "夹爪摄像头画面已中断" in result["message"]
    if fault == "limit":
        assert "J1 限位" in result["message"]
    if fault == "load":
        assert result["possible_load"] and rig.task.load_marker.exists()
    if fault == "collision":
        assert result["risk"] and result["risk"]["distance_mm"] <= 0, result["message"]


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
def test_failed_reopening_after_empty_probe_keeps_load_marker(
    rig: Scene, fixed: TableSimulation, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    feedback = fixed.fixed_feedback
    steps: set[str] = set()

    def jam(step: str, goal: list[int]) -> list[int]:
        steps.add(step)
        fixed.scenario = "empty"
        if step == "空夹张开":
            return list(fixed.q)
        return feedback(step, goal)

    monkeypatch.setattr(fixed, "fixed_feedback", jam)
    result = _start(rig, fixed, ["green", "red"])
    assert result["phase"] == "error" and result["possible_load"], result["message"]
    assert rig.task.load_marker.exists() and fixed.grasp_attempts == 1
    assert "空夹张开" in steps and not steps.intersection({"搬运至 B 点", "松爪", "空夹撤离"})
    assert all(item["state"] == "interrupted" for item in result["batch"]["items"])
