"""Closed-loop R1 descent with synthetic wrist images, FK, IK and a private virtual arm."""

import math

import cv2
import numpy as np
import pytest

from studio.backend import color_task, wrist_servo
from studio.backend.table_config import template
from studio.backend.table_sim import TableSimulation

pytestmark = pytest.mark.base


def test_stationary_pair_uses_grasp_tolerance_independently_of_high_plane() -> None:
    """Old high-plane disagreement must not veto an aligned, stable pair."""
    cfg = template("r1")
    origin = [185.0, -130.0]

    def sample(dx: int) -> tuple:
        pixel = (320 + dx, 240)
        contour = cv2.ellipse2Poly(pixel, (60, 60), 0, 0, 360, 5)[:, None, :]
        return np.asarray(pixel), contour, {}

    reference = wrist_servo.Reference.at_hover((sample(0),), [[180.39, -130.0]], origin)
    centered = reference.observe(cfg, 0, origin, (sample(0), sample(0)), [0, 0])
    assert centered.error == 0
    assert math.dist(centered.centers[0], reference.center_xy) == pytest.approx(4.61)
    # One stable pair straddles 5 mm. Another is just outside that window.
    edge = reference.observe(cfg, 0, origin, (sample(24), sample(26)), [0, 0])
    assert edge.error == pytest.approx(wrist_servo.ALIGN_MM) and wrist_servo.ALIGN_MM == 5
    assert reference.observe(cfg, 0, origin, (sample(26), sample(26)), [0, 0]).error > 5
    with pytest.raises(wrist_servo.ReobserveError, match="双帧"):
        reference.observe(cfg, 0, origin, (sample(12), sample(24)), [0, 0])
    with pytest.raises(wrist_servo.ReferenceMismatch):
        reference.observe(cfg, 0, [210.0, -130.0], (sample(0), sample(0)), [0, 0])


def test_same_stone_has_two_horizontal_moves_across_all_heights() -> None:
    origin = [185.0, -130.0]
    used = [[8, 0], [-5, 0]]
    wrist_servo.check_budget(origin, used[:1], origin, used[1])
    wrist_servo.check_budget(origin, used, origin, [0, 0])  # a new observation is still allowed
    with pytest.raises(wrist_servo.AlignmentLimit, match="2 次"):
        wrist_servo.check_budget(origin, used, origin, [0, 1])
    with pytest.raises(wrist_servo.AlignmentLimit, match="超限"):
        wrist_servo.check_budget(origin, [], [math.nan, 0], [1, 0])


@pytest.fixture
def sim(monkeypatch):
    """Collect every published servo decision and approach path without using a device."""
    sim = TableSimulation(template("r1"))
    sim.set_stones([("green", [185, -130])])
    sim.events = []
    publish = color_task.ColorCycle._servo

    def observe(cycle, stage, state, message, **values):
        sim.events.append((stage, state, sim.writes, values))
        publish(cycle, stage, state, message, **values)

    monkeypatch.setattr(color_task.ColorCycle, "_servo", observe)
    return sim


def test_small_wrist_residual_does_not_trigger_another_move(sim) -> None:
    sim.wrist_bias_mm = [3, 0]
    result = sim.run()
    assert result["phase"] == "completed", result["message"]
    assert any(
        2 < values.get("error_mm", 0) <= 5
        for step, state, _, values in sim.events if step in wrist_servo.STAGES and state == "aligned"
    )
    assert len(result["corrections"]) == 1  # only the first hover, no low-level corrections
    assert sim.grasp_attempts == sim.release_count == 1


@pytest.mark.parametrize("stage", wrist_servo.STAGES)
@pytest.mark.parametrize("ticks", [10, -10])
def test_measured_small_drift_uses_fresh_observation_without_chasing_ticks(sim, stage, ticks):
    """Keep the former 10-tick cases, measuring the actual remaining optical error."""
    send = sim.sort_segment
    slipped = []

    def slip(frames, guard, feedback):
        send(frames, guard, feedback)
        if not slipped and sim.result["step"] == stage:
            sim.q[0] += ticks
            slipped.append(sim.writes)

    sim.sort_segment = slip
    result = sim.run()
    assert result["phase"] == "completed", result["message"]
    assert slipped and sim.grasp_attempts == sim.release_count == 1
    errors = [
        v["error_mm"] for name, state, count, v in sim.events
        if name == stage and count >= slipped[0] and state in {"retry", "aligned"} and "error_mm" in v
    ]
    assert errors and errors[-1] <= wrist_servo.ALIGN_MM
    # A broad stone may still need clearance even within 5 mm. That side
    # step must be charged against the same budget, after rising clear.
    room_moves = [v for _, state, _, v in sim.events if state == "correcting" and v.get("needs_room")]
    assert all(wrist_servo.above_stone(sim.cfg, v["z_mm"]) for v in room_moves)
    assert len(result["corrections"]) == (2 if room_moves or errors[0] > wrist_servo.ALIGN_MM else 1)


@pytest.mark.parametrize("stage", wrist_servo.STAGES)
@pytest.mark.parametrize("ticks", [15, -15])
def test_measured_drift_is_corrected_before_close(sim, stage, ticks):
    """A real displacement moves both the tool and the projected stone in the image."""
    move = sim.sort_segment
    paths = []
    injected = []

    def slip(frames, guard, feedback):
        name = sim.result["step"]
        paths.append((name, np.array([sim.planner.tcp(q) for q in frames])))
        move(frames, guard, feedback)
        if not injected and name == stage:
            sim.q[0] += ticks
            injected.append(len(paths))

    sim.sort_segment = slip
    report = sim.run()
    assert report["phase"] == "completed", report["message"]
    assert sim.pick_error < 2.5 and sim.grasp_attempts == sim.release_count == 1
    assert any(n == stage and state == "retry" for n, state, *_ in sim.events)
    assert any(n == stage and state == "correcting" for n, state, *_ in sim.events)
    assert {n for n, state, *_ in sim.events if state == "aligned"} >= set(wrist_servo.STAGES)
    assert len(report["corrections"]) == 2  # one at hover, one after the slip
    assert sum(math.hypot(*d) for d in report["corrections"]) <= 18
    if stage != wrist_servo.STAGES[0]:
        first, path = paths[injected[0]]
        assert first == wrist_servo.STAGES[0] and path[-1, 2] > path[0, 2] + 8
        assert max(np.linalg.norm(path[:, :2] - path[0, :2], axis=1)) <= 1.0
    for name, path in paths:
        if name in wrist_servo.STAGES and min(path[:, 2]) < 18:
            assert max(np.linalg.norm(path[:, :2] - path[0, :2], axis=1)) <= 1.0


@pytest.mark.parametrize("stage", ["夹爪视觉纠偏", *wrist_servo.STAGES])
def test_one_bad_pair_auto_refocuses_without_writes(sim, stage):
    """Drop an out-of-focus confirmation frame, then require two new exposures before motion."""
    render = sim.wrist.render
    exposures = []

    def focus():
        frame = render()
        if sim.result["step"] == stage:
            exposures.append(sim.writes)
            if len(exposures) == 2:
                return np.full_like(frame, 175)
        return frame

    sim.wrist.render = focus
    result = sim.run()
    assert result["phase"] == "completed", result["message"]
    assert len(exposures) >= 4 and len(set(exposures[:4])) == 1
    assert any(n == stage and status == "retry" for n, status, *_ in sim.events)
    assert sim.grasp_attempts == sim.release_count == 1


@pytest.mark.parametrize("failure", ["focus", "swapped", "reversed", "stale"])
def test_unreliable_evidence_never_drives_a_correction(sim, failure):
    """No retries of a stale stream and no chasing alternating pairs or a replacement target."""
    render = sim.wrist.render
    fresh = sim.wrist.next_frame
    exposures = []

    def fault(after):
        if sim.result["step"] != "近距复核":
            return fresh(after)
        exposures.append(sim.writes)
        if failure == "stale":
            return after - 1, render()
        if failure == "reversed":
            sim.wrist_bias_mm = [7 if (len(exposures) - 1) % 4 < 2 else -7, 0]
        stamp, frame = fresh(after)
        if failure == "focus":
            frame[:] = 175
        if failure == "swapped":
            frame[:] = 175
            cv2.circle(frame, (320, 240), 45, sim.paint, -1)
        return stamp, frame

    sim.wrist.next_frame = fault
    report = sim.run()
    assert report["phase"] == "error" and report["step"] == "近距复核", report["message"]
    assert report["wrist_servo"]["state"] == "blocked"
    assert sim.grasp_attempts == sim.release_count == 0 and not sim.grasped
    assert set(exposures) == {sim.writes}
    assert len(exposures) == {"stale": 1, "focus": 3, "swapped": 6, "reversed": 12}[failure]


def test_terminal_shortfall_uses_one_vertical_extension(sim):
    """One early stop above the stone must not trigger an open-loop closure."""
    send = sim.sort_segment
    attempts = []

    def short(frames, guard, feedback):
        if sim.result["step"] == "下降抓取":
            attempts.append(sim.writes)
            if len(attempts) == 1:
                # End close to the previous 14 mm observation instead of Z5.
                return
        send(frames, guard, feedback)

    sim.sort_segment = short
    report = sim.run()
    assert report["phase"] == "completed", report["message"]
    assert len(attempts) == 2 and sim.grasp_attempts == sim.release_count == 1


def test_repeated_low_slip_cannot_trigger_unbounded_reentry(sim):
    send = sim.sort_segment
    visits = []

    def slip(frames, guard, feedback):
        send(frames, guard, feedback)
        if sim.result["step"] == "下降抓取":
            visits.append(sim.writes)
            sim.q[0] += 15

    sim.sort_segment = slip
    result = sim.run()
    assert result["phase"] == "error" and result["wrist_servo"]["state"] == "blocked"
    assert len(visits) == 2 and not sim.grasp_attempts and not sim.release_count
    assert len(result["corrections"]) == 2
    assert sim.writes == visits[-1]


def test_encoder_shift_after_final_observation_requires_new_images(sim):
    """A late displacement is not a licence to close on a stale wrist pair."""
    original = sim.sort_read
    closure = []

    def settle():
        if not closure and sim.result["step"] == "合爪前预检":
            sim.q[0] += 15
            closure.append(sim.writes)
        return original()

    sim.sort_read = settle
    outcome = sim.run()
    assert outcome["phase"] == "completed", outcome["message"]
    assert len(closure) == 1 and sim.grasp_attempts == sim.release_count == 1
    checks = [(state, count) for name, state, count, _ in sim.events if name == "下降抓取"]
    assert ("retry", closure[0]) in checks
    assert checks[-1][0] == "aligned" and checks[-1][1] > closure[0]


def test_cancel_between_stationary_pairs_prevents_motion(sim, monkeypatch):
    """Cancel while refocusing, including when the device is still reporting positions."""
    publish = color_task.ColorCycle._servo
    normal = sim.wrist.render
    at_cancel = []

    def blur():
        if sim.result["step"] == "下降至观察高度":
            return np.full((480, 640, 3), 175, np.uint8)
        return normal()

    def stop(cycle, stage, state, message, **values):
        publish(cycle, stage, state, message, **values)
        if state == "retry":
            at_cancel.append(sim.writes)
            sim.cancel.set()

    monkeypatch.setattr(color_task.ColorCycle, "_servo", stop)
    sim.wrist.render = blur
    result = sim.run()
    assert result["phase"] == "error" and result["wrist_servo"]["state"] == "blocked"
    assert at_cancel == [sim.writes]
    assert not sim.grasp_attempts and not sim.release_count


@pytest.mark.parametrize("yaw", [-45, 50])
def test_image_scale_and_yaw_preserve_intended_grasp_offset(yaw):
    """A labelled centroid is not the grasp point of an asymmetric stone."""
    cfg = template("r1")
    goal = [185.0, -130.0]
    center, offset = [183.0, -129.0], [2.0, -1.0]

    def pair(px, r):
        contour = cv2.ellipse2Poly(tuple(px), (r, r), 0, 0, 360, 5)[:, None, :]
        return ((np.asarray(px), contour, {}),) * 2

    ref = wrist_servo.Reference.at_hover(pair([320, 240], 60), [center, center], goal)
    # The same 3-D object appears 50% larger, the camera rotates with J1.
    angle = math.radians(yaw)
    uv = np.rint([320 - 7.5 * math.sin(angle), 240 - 7.5 * math.cos(angle)]).astype(int)
    result = ref.observe(cfg, yaw, [183.0, -130.0], pair(uv, 90), offset)
    assert result.delta == pytest.approx([2, 0], abs=0.10)
    assert result.centers[0] == pytest.approx(center, abs=0.10)


@pytest.mark.parametrize("stage", ["下降至观察高度", "下降抓取"])
def test_visually_centered_despite_encoder_error_replans_without_side_step(sim, stage):
    """The stone and TCP have shifted together. Confirm visually before accepting the new point."""
    move = sim.sort_segment
    shift = []

    def displace(frames, guard, feedback):
        move(frames, guard, feedback)
        if sim.result["step"] == stage and not shift:
            before = sim.planner.tcp(sim.q)
            sim.q[0] += 15
            shift.extend(np.subtract(sim.planner.tcp(sim.q), before)[:2])
            sim.pick += shift

    sim.sort_segment = displace
    result = sim.run()
    assert result["phase"] == "completed", result["message"]
    assert math.hypot(*shift) > wrist_servo.ALIGN_MM
    checks = [(state, writes) for step, state, writes, _ in sim.events if step == stage]
    assert any(state == "retry" for state, _ in checks)
    assert checks[-1][0] == "aligned" and len({writes for _, writes in checks}) == 1
    assert len(result["corrections"]) == 1
    assert sim.pick_error < 2.5 and sim.grasp_attempts == sim.release_count == 1
