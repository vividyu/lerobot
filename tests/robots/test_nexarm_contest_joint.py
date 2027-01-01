"""A single approval for an entire round on an in-memory OEM follower and synthetic cameras."""

import math
import struct
import threading
import time

import cv2
import numpy as np
import pytest

from studio.backend import fixed_vision, table_vision
from studio.backend.table_sim import PAINT
from tests.robots import test_nexarm_v1 as v1
from tests.robots.test_nexarm_contest_vision import STONES, numbered_layout
from tests.robots.test_nexarm_fixed_joint import fixed, rig  # noqa: F401

from lerobot.motors.nexarm.nexarm import CMD_WRITE_POS

pytestmark = pytest.mark.base


def _approve(rig, scene, stones, colors=None, *, allow_folded_open=False):
    cfg = scene.cfg if scene.cfg["table"].get("destinations") else numbered_layout(scene.cfg)
    scene.set_stones(stones)
    saved = rig.post("calibrate", config=cfg, confirmed=True)
    assert saved.status_code == 200, saved.text[:300]
    slots = cfg["table"]["destinations"]
    request = dict(colors=colors or [slot["color"] for slot in slots], calibration_id=saved.json()["calibration_id"],
                   allow_folded_open=allow_folded_open)
    assert rig.post("auto", confirmed=False, **request).status_code == 409
    assert CMD_WRITE_POS not in rig.sim.history
    # A radio packet cannot displace a PC-controlled follower.
    rig.sim.step(v1.LEADER)
    accepted = rig.post("auto", confirmed=True, **request)
    assert accepted.status_code == 200, accepted.text[:400]
    assert rig.post("auto", confirmed=True, **request).status_code == 409
    return slots


def _wait(rig, *, until_pause=False):
    # Retain the page lease over a full three-colour round at either clock rate.
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        if until_pause and rig.sim.paused.is_set():
            return
        status = rig.task.status()
        if status["phase"] not in ("running", "planning"):
            return status
        # The simulated emergency stop may revoke the lease after the
        # status read but before the worker publishes its terminal state.
        # Read estop and token atomically. Missing live tokens still fail.
        snap = rig.mgr.get_snapshot(rig.page)
        if not snap["estop"]:
            identity = dict(session=snap["firmware"]["session"], page_id=v1.PAGE, pulse_token=snap["pulse_token"])
            rig.api.post(v1.PULSE, json=identity)
        rig.mgr._service_v1()
        time.sleep(0.08)
    pytest.fail("round did not finish")


@pytest.mark.parametrize("fixed", ["corner", "r1", "r2"], indirect=True)
def test_numbered_round_uses_one_approval_and_one_persistent_scene(rig, fixed):  # noqa: F811
    # Sheet 3's three suggested positions, expressed in the Studio coordinate system.
    stones = STONES
    if fixed.table.get("board_model") == "u_r1":
        stones = [("green", [140.3, -80]), ("red", [230.3, -80]), ("brown", [185.3, -175])]
    elif fixed.table.get("board_model") == "u_r2":
        stones = [("green", [130.3, -80]), ("red", [210.3, -80]), ("brown", [170.3, -155])]
    slots = _approve(rig, fixed, stones)
    cfg = fixed.cfg
    result = _wait(rig)
    report = result["batch"]["items"]
    assert result["phase"] == "completed", (result["message"], report)
    assert [(item["color"], item["number"], item["state"]) for item in report] == [
        (slot["color"], slot["id"], "completed") for slot in slots
    ], report
    assert fixed.release_count == fixed.grasp_attempts == len(slots)
    for (color, source, actual), slot, stone in zip(fixed.releases, slots, stones, strict=True):
        assert color == slot["color"] == stone[0] and source == stone[1]
        assert math.dist(actual, slot["xy"]) + cfg["table"]["stone_radius_mm"] < 45
    # A completed status alone cannot establish a successful release.
    image, runtime, *_ = table_vision.prepare_front(fixed.render_front(), cfg)
    occupied = fixed_vision.inspect_slots(image, runtime)
    assert [(p["state"], p.get("color")) for p in occupied] == [
        ("occupied", slot["color"]) for slot in slots
    ]
    goals = [struct.unpack("<6h", data) for cmd, data in rig.sim.payloads if cmd == CMD_WRITE_POS]
    assert sum(a[5] >= fixed.contact_tick > b[5] for a, b in zip(goals, goals[1:])) == len(slots)
    assert goals[-1][5] == cfg["open_tick"]
    assert rig.sim.step("STEP 20")["pos"] == fixed.q


@pytest.mark.parametrize("persistent", [False, True])
def test_numbered_round_waits_for_focus_before_any_write(rig, fixed, monkeypatch, persistent):  # noqa: F811
    """PC ownership, radio exclusion and camera settling use the production acquisition path."""
    render = fixed.render_front
    writes = []

    def focusing():
        frame = render()
        writes.append(rig.sim.history.count(CMD_WRITE_POS))
        return np.full_like(frame, 173) if persistent or len(writes) <= 2 else frame

    monkeypatch.setattr(fixed, "render_front", focusing)
    _approve(rig, fixed, [STONES[0]], colors=["green"])
    status = _wait(rig)
    assert writes[:5] == [0] * 5
    if persistent:
        assert status["phase"] == "error" and "模糊" in status["message"]
        assert 5 <= len(writes) <= 40 and CMD_WRITE_POS not in rig.sim.history
        assert fixed.grasp_attempts == fixed.release_count == 0
    else:
        assert status["phase"] == "completed", status["message"]
        assert status["board"]["samples"] == {"used": 5, "total": 5}
        assert fixed.grasp_attempts == fixed.release_count == 1


def test_green_round_with_a_cast_shadow_releases_once_at_slot_one(rig, fixed, monkeypatch):  # noqa: F811
    """Add a soft shadow to the synthetic raw A image before it is rectified."""
    render = fixed.render_front

    def shaded():
        frame = render()
        if fixed.grasped or fixed.drop is not None or fixed.release_count:
            return frame
        jade = cv2.inRange(frame, fixed.paint, fixed.paint)
        x, y, w, h = cv2.boundingRect(jade)
        shade = np.zeros_like(jade)
        center = (x + w // 2 + 18, y + h // 2 + 18)
        cv2.ellipse(shade, center, (w // 2, h // 2), 45, 0, 360, 90, -1)
        shade = cv2.GaussianBlur(shade, (0, 0), 4)
        frame = cv2.subtract(frame, cv2.merge([shade] * 3))
        frame[jade != 0] = (84, 104, 80)
        return frame

    monkeypatch.setattr(fixed, "render_front", shaded)
    slots = _approve(rig, fixed, [STONES[0]], colors=["green"])
    result = _wait(rig)
    assert result["phase"] == "completed", result["message"]
    assert fixed.grasp_attempts == fixed.release_count == 1, result["batch"]
    assert result["batch"]["items"][0]["rechecks"] == 0
    assert math.dist(fixed.releases[0][2], slots[0]["xy"]) + fixed.table["stone_radius_mm"] < 45


def test_same_colour_neighbour_is_not_picked_and_unavailable_items_get_one_recheck(rig, fixed):  # noqa: F811
    # A second green remains. Red is missing. Brown exists but its target is occupied.
    stones = [STONES[0], ("green", [162, -175]), STONES[2], ("red", [18, -283])]
    _approve(rig, fixed, stones)
    result = _wait(rig)
    report = result["batch"]["items"]
    assert result["phase"] == "completed", (result["message"], report)
    assert [(item["state"], item["rechecks"]) for item in report] == [
        ("completed", 0), ("skipped", 1), ("skipped", 1)
    ], report
    assert "未找到" in report[1]["reason"] and "占用" in report[2]["reason"]
    assert fixed.release_count == fixed.grasp_attempts == 1
    assert fixed.releases[0][:2] == STONES[0]
    for stone, (_, original_xy) in zip(fixed.stones[1:], stones[1:], strict=True):
        assert stone["xy"].tolist() == original_xy


def test_absent_colours_never_send_position_writes(rig, fixed):  # noqa: F811
    _approve(rig, fixed, [("blue", STONES[0][1])])
    result = _wait(rig)
    assert result["phase"] == "completed"
    assert [(item["state"], item["rechecks"]) for item in result["batch"]["items"]] == [("skipped", 1)] * 3
    assert not fixed.grasp_attempts and not fixed.release_count
    assert CMD_WRITE_POS not in rig.sim.history


def test_missing_red_returns_after_brown_and_is_picked_once(rig, fixed, monkeypatch):  # noqa: F811
    original = fixed.render_front
    red = []

    def delayed_red():
        # Keep the red object out of view until the *next* observation of its
        # own target, after the other selected colour has already been delivered.
        if not red:
            red.append(fixed.stones.pop())
        if fixed.release_count == 1 and rig.task.state["color"] == "red" and len(fixed.stones) == 1:
            fixed.stones.append(red[0])
        return original()

    monkeypatch.setattr(fixed, "render_front", delayed_red)
    _approve(rig, fixed, [STONES[2], STONES[1]], colors=["red", "brown"])
    result = _wait(rig)
    assert result["phase"] == "completed", result["message"]
    assert [(item["color"], item["state"], item["rechecks"]) for item in result["batch"]["items"]] == [
        ("red", "completed", 1), ("brown", "completed", 0)
    ]
    assert [stone[0] for stone in fixed.releases] == ["brown", "red"]
    assert fixed.grasp_attempts == 2


def test_lease_lost_during_round_forbids_all_followup_writes(rig, fixed):  # noqa: F811
    sim = rig.sim
    sim.pause = CMD_WRITE_POS
    try:
        _approve(rig, fixed, STONES)
        _wait(rig, until_pause=True)
        assert sim.paused.is_set()
        rig.mgr._v1.pulse_at = 0.0
    finally:
        sim.pause = None
        sim.resume.set()
    rig.mgr._motion_thread.join(5)
    result = rig.task.status()
    assert result["phase"] in {"error", "stopped"}
    assert all(item["state"] == "interrupted" for item in result["batch"]["items"])
    assert not fixed.grasp_attempts and not fixed.release_count
    assert sim.history.count(CMD_WRITE_POS) == 1


def test_estop_on_second_colour_preserves_first_delivery_and_stops_remaining_writes(rig, fixed, monkeypatch):  # noqa: F811
    sim = rig.sim
    original_write = sim.write

    def interrupt_second(data):
        if data[4] == CMD_WRITE_POS and rig.task.state["color"] == "red" and not sim.paused.is_set():
            sim.pause = CMD_WRITE_POS
        return original_write(data)

    monkeypatch.setattr(sim, "write", interrupt_second)
    thread = threading.Thread(target=rig.api.post, args=(v1.STOP,))
    try:
        _approve(rig, fixed, STONES)
        _wait(rig, until_pause=True)
        assert sim.paused.is_set()
        writes = sim.history.count(CMD_WRITE_POS)
        thread.start()
        assert rig.mgr._estop_requested.wait(2)
    finally:
        sim.pause = None
        sim.resume.set()
    thread.join(5)
    rig.mgr._motion_thread.join(5)
    assert not rig.mgr._motion_thread.is_alive()
    assert rig.mgr.get_snapshot()["estop"]
    assert sim.history.count(CMD_WRITE_POS) == writes
    assert fixed.release_count == 1 and fixed.releases[0][0] == "green"
    result = rig.task.status()
    assert result["phase"] in {"error", "stopped"}
    assert [item["state"] for item in result["batch"]["items"]] == ["completed", "interrupted", "interrupted"]


@pytest.mark.parametrize("red_slot_occupied", [False, True])
def test_three_colour_round_only_revisits_red_after_two_deliveries(
    rig, fixed, monkeypatch, red_slot_occupied,
):  # noqa: F811
    render = fixed.render_front
    seen = []

    def observe():
        color = rig.task.state["color"]
        if not seen or seen[-1] != color:
            seen.append(color)
        if not red_slot_occupied and len(seen) == 4 and len(fixed.stones) == 2:
            assert fixed.release_count == 2
            fixed.stones.append({"color": "red", "xy": np.array(STONES[1][1], dtype=float), "paint": PAINT["red"]})
        return render()

    monkeypatch.setattr(fixed, "render_front", observe)
    stones = [*STONES, ("green", [-72, -184])] if red_slot_occupied else [STONES[0], STONES[2]]
    slots = _approve(rig, fixed, stones)
    status = _wait(rig)
    assert status["phase"] == "completed", status["message"]
    assert seen == ["green", "red", "brown", "red"]
    red = status["batch"]["items"][1]
    assert red["rechecks"] == 1
    assert red["state"] == ("skipped" if red_slot_occupied else "completed")
    expected = ["green", "brown"] if red_slot_occupied else ["green", "brown", "red"]
    assert [color for color, _, _ in fixed.releases] == expected
    assert fixed.release_count == fixed.grasp_attempts == len(expected)
    if red_slot_occupied:
        assert "占用" in red["reason"]
        assert fixed.stones[-1]["xy"].tolist() == slots[1]["xy"]
