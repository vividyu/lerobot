"""R1 high standby through the real photo service, with no physical devices."""

import time

import pytest

from tests.robots.test_nexarm_vision import arm, desktop, engine, plan_return, set_home, wait  # noqa: F401

pytestmark = [pytest.mark.base, engine]

HOME = [968, 3045, 1071, 2073, 2050, 2599]
FOLDED = [1024, 3141, 1063, 2191, 2064, 2635]
HIGH = [968, 3045, 1231, 2073, 2050, 2635]


def _high_plan(station: tuple, start: list[int]) -> dict:
    from backend.table_config import template

    api, bus, dev, _ = station
    cfg = template("r1")
    cfg["collision_only_mode"] = True
    cfg["table"].update(surveyed=True, obstacles=[])
    saved = api.post("/api/color-sort/calibrate", json={"config": cfg, "confirmed": True})
    assert saved.status_code == 200, saved.text
    set_home(bus, HOME.copy())
    dev.actual = start.copy()
    plan = plan_return(api, bus, "high_home")
    assert plan["executable"] and plan["target_ticks"] == HIGH and not dev.writes
    return plan


def _execute(station: tuple, plan: dict) -> dict:
    api, bus, _, _ = station
    bus._snapshot.ts = time.time()
    response = api.post("/api/photo-pose/execute", json={"plan_id": plan["plan_id"]})
    assert response.status_code == 200, response.text
    return wait(api, plan["plan_id"])


def test_high_home_final_read_loss_latches_instead_of_reporting_arrival(desktop: tuple) -> None:  # noqa: F811
    _, bus, dev, _ = desktop
    plan = _high_plan(desktop, FOLDED)
    assert plan["elbow_departure"]
    dev.fault = "comm"  # Writes and heartbeat still succeed. Only CMD 96 fails.
    result = _execute(desktop, plan)
    assert result["state"] != "completed" and dev.writes[-1] == HIGH
    assert bus.get_snapshot()["estop"]


def test_high_home_passive_shoulder_drift_is_logged_not_reported_as_arrival(desktop: tuple) -> None:  # noqa: F811
    _, bus, dev, _ = desktop
    plan = _high_plan(desktop, FOLDED)
    assert plan["elbow_departure"]
    lifted = [1024, 3141, 1163, 2191, 2064, 2635]
    write = dev.write_positions
    stalled = False

    def jam_after_lift(q: list[int]) -> None:
        nonlocal stalled
        write(q)
        if q[2] > lifted[2] or q[:2] != lifted[:2] or q[3:] != lifted[3:]:
            stalled = True
        if stalled:
            dev.actual = lifted.copy()
            dev.actual[1] -= 6  # Gravity alone moves J2 in the commanded direction.

    dev.write_positions = jam_after_lift
    result = _execute(desktop, plan)
    assert lifted in dev.writes and stalled
    assert result["state"] == "completed" and "实测偏差" in result["message"]
    report = bus.get_snapshot()["last_motion_report"]
    assert report["ok"] and not report["precision_ok"] and report["actual"] == dev.actual
    assert report["target"] == HIGH and report["diffs"][2] == -68


def test_high_home_noop_preview_keeps_zero_writes_after_four_ticks(desktop: tuple) -> None:  # noqa: F811
    _, _, dev, _ = desktop
    plan = _high_plan(desktop, HIGH)
    assert plan["already_there"] and not plan["elbow_departure"]
    dev.actual[1] -= 4
    result = _execute(desktop, plan)
    assert result["state"] == "completed", result["message"]
    assert dev.writes == []
