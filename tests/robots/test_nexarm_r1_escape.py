"""R1 departure from the measured deep fold through the in-memory OEM control path."""

from __future__ import annotations

import math
import struct
import threading

import pytest

from lerobot.motors.nexarm.nexarm import CMD_READ_POS, CMD_WRITE_POS
from studio.backend import table_unfold
from studio.backend.bus_manager import qt
from tests.robots import test_nexarm_v1 as v1
from tests.robots.test_nexarm_contest_joint import _wait
from tests.robots.test_nexarm_fixed_joint import fixed, rig  # noqa: F401

pytestmark = [pytest.mark.base, pytest.mark.parametrize("fixed", ["r1"], indirect=True)]

FOLDED = [1037, 3146, 1014, 2037, 2083, 2628]
HOME = [968, 3045, 1071, 2073, 2050, 2599]
HIGH = [968, 3045, 1231, 2073, 2050, FOLDED[5]]
STONES = [("green", [218.55, -95.93]), ("brown", [155.29, -177.88])]


@pytest.fixture
def departure(rig, fixed, tmp_path, monkeypatch):  # noqa: F811
    """Use a temporary saved home distinct from the encoder pose and the R1 map pose."""
    assert rig.mgr.config_path.parent == tmp_path
    qt.save_sorting_config({"poses": {"home": HOME.copy()}}, rig.mgr.config_path)
    fixed.q = FOLDED.copy()
    rig.sim.step("POSE " + " ".join(map(str, fixed.q)))
    fixed.table.update(contest_stones=True, contest_third="taupe")
    fixed.set_stones(STONES)
    saved = rig.post("calibrate", config=fixed.cfg, confirmed=True)
    assert saved.status_code == 200, saved.text[:300]
    rig.sim.step(v1.LEADER)
    packets = []
    write = rig.sim.write

    def record(data: bytes) -> int:
        if data[4] == CMD_WRITE_POS:
            goal = list(struct.unpack("<6h", data[5:-1]))
            packets.append((rig.task.state["step"], goal, len(rig.sim.history)))
        return write(data)

    monkeypatch.setattr(rig.sim, "write", record)
    return packets


def _start(rig, *, consent: bool = True) -> None:
    result = rig.post(
        "auto",
        colors=[color for color, _ in STONES],
        calibration_id=rig.task.status()["calibration_id"],
        confirmed=True,
        allow_folded_open=consent,
    )
    assert result.status_code == 200, result.text[:300]


def _elbow_only(packets: list) -> None:
    assert packets
    previous = FOLDED[2]
    for step, q, _ in packets:
        assert step == table_unfold.ESCAPE_STEP
        assert q[:2] == FOLDED[:2] and q[3:] == FOLDED[3:]
        assert previous <= q[2]
        previous = q[2]
    assert previous > FOLDED[2]


@pytest.mark.parametrize("preload", [0, 56])
def test_oem_elbow_then_high_standby_before_opening_and_two_deliveries(
    rig, fixed, departure, monkeypatch, preload  # noqa: F811
):
    feedback = fixed.fixed_feedback

    def under_gravity(step, goal):
        actual = feedback(step, goal)
        if step == table_unfold.ESCAPE_STEP:
            actual[2] = max(FOLDED[2], actual[2] - preload)
            fixed.q = actual.copy()
        return actual

    monkeypatch.setattr(fixed, "fixed_feedback", under_gravity)
    _start(rig)
    state = _wait(rig)
    assert state["phase"] == "completed" and fixed.release_count == 2, state["message"]
    high = next(i for i, (s, _, _) in enumerate(departure) if s == table_unfold.HIGH_STEP)
    opening = next(i for i, (s, _, _) in enumerate(departure) if s == "张开夹爪")
    assert 1 < high < opening
    _elbow_only(departure[:high])
    # The next segment must start near the measured elbow, even with substantial static error.
    measured = departure[high - 1][1][2] - preload
    assert abs(departure[high][1][2] - measured) <= 10
    assert all(s == table_unfold.HIGH_STEP for s, _, _ in departure[high:opening])
    assert all(q[5] == FOLDED[5] for _, q, _ in departure[high:opening])
    assert departure[opening - 1][1] == HIGH
    approach = next(i for i, (s, _, _) in enumerate(departure) if s == "接近玉石")
    assert approach > opening
    assert all(q[:5] == HIGH[:5] for _, q, _ in departure[opening:approach])
    assert departure[approach - 1][1][5] == fixed.cfg["open_tick"]
    # Observe real read packets between the last goal of each leg and the next joint's first goal.
    for index in (high, opening):
        assert CMD_READ_POS in rig.sim.history[departure[index - 1][2] + 1 : departure[index][2]]
    assert all(s not in (table_unfold.ESCAPE_STEP, table_unfold.HIGH_STEP) for s, _, _ in departure[opening:])
    assert fixed.grasp_attempts == len(STONES)
    assert {color for color, _, _ in fixed.releases} == {"green", "brown"}
    slots = {slot["color"]: slot for slot in fixed.table["destinations"]}
    for color, source, xy in fixed.releases:
        assert source == dict(STONES)[color]
        assert slots[color]["id"] == {"green": 1, "brown": 3}[color]
        assert math.dist(xy, slots[color]["xy"]) < 10
    assert qt.load_sorting_config(rig.mgr.config_path)["poses"]["home"] == HOME


def test_oem_measured_fold_after_high_home_finishes_two_stones(rig, fixed, departure, monkeypatch):  # noqa: F811
    feedback = fixed.fixed_feedback
    end = [972, 3051, 1192, 2072, 2055, FOLDED[5]]
    lifted = [1037, 3144, 1080, 2044, 2083, FOLDED[5]]

    def measured(step: str, goal: list[int]) -> list[int]:
        actual = feedback(step, goal)
        if step == table_unfold.ESCAPE_STEP:
            travel = max(0, goal[2] - FOLDED[2] - 34)
            actual[1] -= round(2 * travel / 66)
            actual[2] = FOLDED[2] + travel
            actual[3] += round(7 * travel / 66)
        elif step == table_unfold.HIGH_STEP:
            actual[2] = max(lifted[2], goal[2] - 39)
            if goal == HIGH:
                actual = end.copy()
        fixed.q = actual.copy()
        return actual

    monkeypatch.setattr(fixed, "fixed_feedback", measured)
    _start(rig)
    result = _wait(rig)
    assert result["phase"] == "completed" and fixed.release_count == 2, result["message"]
    high = next(i for i, (s, _, _) in enumerate(departure) if s == table_unfold.HIGH_STEP)
    first_open = next(i for i, (s, _, _) in enumerate(departure) if s == "张开夹爪")
    _elbow_only(departure[:high])
    assert max(abs(a - b) for a, b in zip(departure[high][1], lifted, strict=True)) <= 10
    assert all(s == table_unfold.HIGH_STEP for s, _, _ in departure[high:first_open])
    assert departure[first_open - 1][1] == HIGH
    assert departure[first_open][1][:5] == end[:5]
    assert not any(s in (table_unfold.ESCAPE_STEP, table_unfold.HIGH_STEP) for s, _, _ in departure[first_open:])
    assert fixed.grasp_attempts == 2
    assert {color for color, _, _ in fixed.releases} == {"green", "brown"}


def test_oem_resume_uses_actual_standby_without_repeating_a_delivery(rig, fixed, departure):  # noqa: F811
    brown = fixed.stones.pop()
    _start(rig)
    first = _wait(rig)
    assert first["phase"] == "completed" and first["batch"]["can_resume"], first["message"]
    assert [color for color, _, _ in fixed.releases] == ["green"]
    # Simulate the plate being replenished and a separately completed high return.
    fixed.stones.append(brown)
    fixed.q = [972, 3051, 1192, 2072, 2055, 2627]
    rig.sim.step("POSE " + " ".join(map(str, fixed.q)))
    body = dict(
        resume_id=first["batch"]["id"], colors=["green", "brown"],
        confirmed=True, calibration_id=first["calibration_id"], allow_folded_open=True,
    )
    before = len(departure)
    assert rig.post("auto", **body).status_code == 409
    assert len(departure) == before
    response = rig.post("auto", confirmed_empty=True, **body)
    assert response.status_code == 200, response.text[:300]
    final = _wait(rig)
    assert final["phase"] == "completed", final["message"]
    assert final["batch"]["id"] == first["batch"]["id"]
    assert [color for color, _, _ in fixed.releases] == ["green", "brown"], final["batch"]
    assert departure[before][0] == table_unfold.ESCAPE_STEP
    assert departure[before][1][:2] == [972, 3051]
    assert departure[before][1][3:] == [2072, 2055, 2627]


def test_oem_deep_fold_needs_empty_jaw_consent_before_any_motion(rig, fixed, departure):  # noqa: F811
    _start(rig, consent=False)
    result = _wait(rig)
    assert result["phase"] == "error" and "空爪" in result["message"], result["message"]
    assert not departure and CMD_WRITE_POS not in rig.sim.history
    assert fixed.q == FOLDED


def test_oem_deep_fold_cannot_substitute_a_missing_home(rig, fixed, departure):  # noqa: F811
    qt.save_sorting_config({"poses": {"home": None}}, rig.mgr.config_path)
    assert rig.post("calibrate", config=fixed.cfg, confirmed=True).status_code == 200
    _start(rig)
    result = _wait(rig)
    assert result["phase"] == "error" and "待命位" in result["message"], result["message"]
    assert not departure and CMD_WRITE_POS not in rig.sim.history
    assert fixed.q == FOLDED


@pytest.mark.parametrize("travel", [0, 10])
def test_oem_blocked_or_insufficient_escape_cannot_start_high_or_open(
    rig, fixed, departure, monkeypatch, travel  # noqa: F811
):
    feedback = fixed.fixed_feedback

    def obstruct(step, goal):
        actual = feedback(step, goal)
        if step == table_unfold.ESCAPE_STEP:
            actual[2] = min(actual[2], FOLDED[2] + travel)
            fixed.q = actual.copy()
        return actual

    monkeypatch.setattr(fixed, "fixed_feedback", obstruct)
    _start(rig)
    result = _wait(rig)
    assert result["phase"] == "error", result["message"]
    _elbow_only(departure)
    assert fixed.q[2] <= FOLDED[2] + travel
    assert not fixed.grasp_attempts and not fixed.release_count


def test_oem_deep_clear_shoulder_reanchors_before_lift_and_delivers_both(
    rig, fixed, departure, monkeypatch,  # noqa: F811
):
    """This deep shoulder used to start by opening the jaws because its meshes were clear."""
    # Keep the actual wrist angle. Only the synthetic elbow starts farther out.
    start = [1002, 3141, 1050, 1977, 2172, 2636]
    settled = [1003, 3140, 1051, 1978, 2171, 2634]
    fixed.q = start.copy()
    fixed.set_stones([("green", [151.71, -153.82]), ("brown", [223.07, -98.76])])
    rig.sim.step("POSE " + " ".join(map(str, start)))
    read = rig.mgr.sort_read
    moved = False

    def settle_before_launch():
        nonlocal moved
        if not moved and rig.task.state["step"] == table_unfold.ESCAPE_STEP:
            assert not departure
            moved = True
            fixed.q = settled.copy()
            rig.sim.step("POSE " + " ".join(map(str, settled)))
        return read()

    monkeypatch.setattr(rig.mgr, "sort_read", settle_before_launch)
    _start(rig)
    status = _wait(rig)
    assert moved and status["phase"] == "completed", status["message"]
    first_high = next(i for i, (step, _, _) in enumerate(departure) if step == table_unfold.HIGH_STEP)
    first_open = next(i for i, (step, _, _) in enumerate(departure) if step == "张开夹爪")
    assert 0 < first_high < first_open
    lift = departure[:first_high]
    assert all(step == table_unfold.ESCAPE_STEP for step, _, _ in lift)
    assert all(q[:2] == settled[:2] and q[3:] == settled[3:] for _, q, _ in lift)
    elbow = [q[2] for _, q, _ in lift]
    assert elbow == sorted(elbow) and elbow[-1] > settled[2]
    assert departure[first_open - 1][1] == [*HIGH[:5], settled[5]]
    assert all(q[5] == settled[5] for _, q, _ in departure[:first_open])
    assert fixed.grasp_attempts == fixed.release_count == 2
    assert [i["number"] for i in status["batch"]["items"] if i["state"] == "completed"] == [1, 3]


def test_oem_missing_last_pose_before_lift_does_not_use_cached_preview(
    rig, fixed, departure, monkeypatch,  # noqa: F811
):
    read = rig.mgr.sort_read

    def disconnect_before_lift():
        if rig.task.state["step"] == table_unfold.ESCAPE_STEP and not departure:
            raise RuntimeError("抬肘前六轴回读超时")
        return read()

    monkeypatch.setattr(rig.mgr, "sort_read", disconnect_before_lift)
    _start(rig)
    state = _wait(rig)
    assert state["phase"] == "error" and "抬肘前六轴回读超时" in state["message"]
    assert not departure and CMD_WRITE_POS not in rig.sim.history
    assert not fixed.grasp_attempts and not fixed.release_count


def test_unrecognised_deep_fold_is_not_a_completed_round_with_two_skips(rig, fixed, departure):  # noqa: F811
    """Replay the field readings and both observed targets on the OEM simulator."""
    fixed.q = [1002, 3141, 999, 1977, 2172, 2636]
    fixed.set_stones([("green", [151.71, -153.82]), ("brown", [223.07, -98.76])])
    rig.sim.step("POSE " + " ".join(map(str, fixed.q)))
    _start(rig)
    state = _wait(rig)
    assert state["phase"] == "error", state["message"]
    assert "从臂起姿" in state["message"] and "J5" in state["message"]
    assert "模型净距" in state["message"] and "折叠范围" in state["message"]
    assert "抬肘起姿下限" not in state["message"]
    risk = state["risk"]
    assert risk["ticks"] == fixed.q and risk["distance_mm"] < 0
    assert {risk["first"], risk["second"]} == {"link2", "link4"}
    assert all(i["state"] == "interrupted" and not i["rechecks"] for i in state["batch"]["items"])
    assert not departure and not fixed.grasp_attempts and not fixed.release_count


def test_oem_estop_mid_escape_prevents_any_followup_write(rig, fixed, departure, monkeypatch):  # noqa: F811
    sim = rig.sim
    write = sim.write

    def pause_elbow(data: bytes) -> int:
        if data[4] == CMD_WRITE_POS and struct.unpack("<6h", data[5:-1])[2] >= FOLDED[2] + 24:
            sim.pause = CMD_WRITE_POS
        return write(data)

    monkeypatch.setattr(sim, "write", pause_elbow)
    stop = threading.Thread(target=rig.api.post, args=(v1.STOP,))
    try:
        _start(rig)
        _wait(rig, until_pause=True)
        assert sim.paused.is_set(), rig.task.status()["message"]
        _elbow_only(departure)
        sent = sim.history.count(CMD_WRITE_POS)
        stop.start()
        assert rig.mgr._estop_requested.wait(2)
    finally:
        sim.resume.set()
    stop.join(5)
    rig.mgr._motion_thread.join(5)
    assert not rig.mgr._motion_thread.is_alive()
    assert rig.mgr.get_snapshot()["estop"]
    assert sent == len(departure) == sim.history.count(CMD_WRITE_POS)
    assert not fixed.grasp_attempts and not fixed.release_count
    assert rig.task.status()["phase"] in {"error", "stopped"}
