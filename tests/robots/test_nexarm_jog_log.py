"""Jog diagnostics using recorded positions only, with no serial or camera access."""

import pytest

from studio.backend.bus_manager import _jog_failure_log, qt

pytestmark = pytest.mark.base

START = [1313, 1643, 1769, 2411, 2054, 1554]
GOAL = [1313, 1821, 1769, 2411, 2054, 1553]
FINAL = [1314, 1643, 1768, 2409, 2054, 1553]


def test_completed_jog_reports_failed_shoulder_without_one_tick_noise() -> None:
    report = qt.evaluate_point_move(label="点动移动", port="SIM", start=START, target=GOAL, actual=FINAL)
    log = _jog_failure_log(report, target_sent=True)
    assert "目标指令已发完" in log and "执行后回读" in log
    assert "J2" in log and "目标=1821[+178]" in log and "实测=1643[+0]" in log
    assert "J6" not in log and "stopped" not in log
    assert not report["ok"] and report["outcome"] == "stopped" and report["failed_axes"] == [1]
    assert "J6" in report["reason"] and report["micro_axes"] == [5]


def test_partial_jog_preserves_rollback_and_unexpected_gripper_motion() -> None:
    final = [*FINAL[:-1], 1510]
    peak = [START[0], 1680, *START[2:]]
    report = qt.evaluate_point_move(
        label="点动移动", port="SIM", start=START, target=GOAL, actual=final,
        samples=[(0.1, peak), (0.2, final)],
    )
    log = _jog_failure_log(report, target_sent=False)
    assert "目标指令已发完" not in log and "未发到最终目标" in log
    assert "运动回落" in log and "J6" in log and "实测 -44" in log
