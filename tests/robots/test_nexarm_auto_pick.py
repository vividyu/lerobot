"""Offline checks for the fixed-point wrist and the empty/loaded decision boundary."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from studio.backend import color_vision as vision, table_evidence
from studio.backend.color_task import route
from studio.backend.table_config import fixed_template
from studio.backend.table_sim import TableSimulation

pytestmark = pytest.mark.base


def test_fixed_heights_follow_survey_and_legacy_route_keeps_its_shape():
    cfg = fixed_template()
    a, b = [183.6, -129.3], cfg["table"]["fixed_drop"]["xy"]
    for offset in (0, 4):
        shifted = {**cfg, **{key: cfg[key] + offset for key in ("pick_z", "place_z", "transit_z")}}
        stages = route(shifted, a, b)
        assert [goal[2] - offset for goal, _, _ in stages.values() if goal] == [
            80, 45, 26, 14, 5, 26, 80, 80, 31, 15, 45, 80, 80,
        ]
    del cfg["table"]["fixed_drop"]
    legacy = route(cfg, a, b)
    assert "试提核验" not in legacy and "搬运至同色盘" in legacy


def shadow_image():
    # Dark green veins in the shadow, well below the normal value threshold.
    frame = np.full((480, 640, 3), 175, np.uint8)
    cv2.rectangle(frame, (0, 320), (145, 479), (3, 3, 3), -1)
    cv2.rectangle(frame, (495, 320), (639, 479), (3, 3, 3), -1)
    cv2.ellipse(frame, (315, 192), (91, 80), 15, 0, 360, (7, 15, 5), -1)
    cv2.line(frame, (259, 178), (384, 211), (9, 9, 9), 4)
    return frame


def test_shadow_is_local_to_fixed_wrist_and_does_not_imply_a_successful_pick():
    cfg, frame = fixed_template(), shadow_image()
    assert not vision.target_pixels(frame, "green", cfg).any()
    assert vision.wrist_center(frame, cfg, "green") == pytest.approx([315, 192], abs=1)
    assert not vision.holding(frame, cfg, "green")  # outside the surveyed box
    cfg["wrist"]["hold_box"] = [190, 95, 260, 205]
    assert vision.holding(frame, cfg, "green")
    with pytest.raises(ValueError, match="目标颜色"):
        table_evidence.require_empty_jaws(frame, cfg, "green")
    del cfg["table"]["fixed_drop"]
    assert not vision.holding(frame, cfg, "green")


@pytest.mark.parametrize("fault", ["duplicate", "hole", "gray", "blur"])
def test_unreliable_shadow_cannot_steer(fault):
    cfg, frame = fixed_template(), shadow_image()
    if fault == "duplicate":
        cv2.circle(frame, (140, 200), 50, (7, 15, 5), -1)
    if fault == "hole":
        cv2.circle(frame, (315, 192), 26, (175, 175, 175), -1)
    if fault == "gray":
        frame = cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    if fault == "blur":
        frame = cv2.GaussianBlur(frame, (61, 61), 15)
    with pytest.raises(ValueError):
        vision.wrist_center(frame, cfg, "green")


@pytest.mark.parametrize("fault", ["small_shift", "large_shift", "jaw_slips", "stopped", "camera_lost"])
def test_trial_lift_protection_and_measured_vertical_continuation(fault):
    sim = TableSimulation(fixed_template())
    actuate = sim.sort_segment
    stages = []

    def inject(frames, guard, feedback):
        step = sim.result["step"]
        stages.append(step)
        actuate(frames, guard, feedback)
        if step == "试提核验":
            if fault == "jaw_slips":
                sim.q[5] += 55
            elif fault == "stopped":
                sim.cancel.set()
            elif fault == "camera_lost":
                sim.wrist.stopped.set()
            else:
                sim.q[0] += 12 if fault == "small_shift" else 24
        if step == "提起核验":
            assert sim.planner.world.lifting
            xy = sim.planner.tcp(frames[0])[:2]
            assert max(math.dist(sim.planner.tcp(q)[:2], xy) for q in frames) < 1
        if step == "搬运至 B 点":
            assert not sim.planner.world.lifting

    sim.sort_segment = inject
    result = sim.run()
    assert result["contact"] and result["recovery_count"] == 0, result["message"]
    if fault in {"small_shift", "large_shift"}:
        assert result["phase"] == "completed", result["message"]
        assert stages.index("试提核验") < stages.index("提起核验") < stages.index("搬运至 B 点")
        assert sim.release_count == 1
        trial = next(record for record in result["motion_feedback"] if record["step"] == "试提核验")
        assert trial["error_ticks"][0] == (12 if fault == "small_shift" else 24)
    else:
        assert result["phase"] == "error" and stages[-1] == "试提核验"
        assert sim.grasped and not sim.release_count


def test_cancellation_during_recovery_forbids_retry_and_lateral_travel():
    sim = TableSimulation(fixed_template(), scenario="miss_once")
    actuate = sim.sort_segment
    stages = []

    def stop(frames, guard, feedback):
        stages.append(sim.result["step"])
        actuate(frames, guard, feedback)
        if stages[-1] == "空夹张开":
            sim.cancel.set()

    sim.sort_segment = stop
    result = sim.run()
    assert result["phase"] == "error" and stages[-1] == "空夹张开"
    assert sim.grasp_attempts == 1 and not sim.release_count


@pytest.mark.parametrize("fault", ["transient", "persistent", "cast", "stopped"])
def test_exposure_recheck_never_replays_an_action(fault):
    sim = TableSimulation(fixed_template())
    at_rest = []

    def expose():
        image = sim.render_wrist()
        if sim.result["step"] == "近距复核":
            at_rest.append(sim.writes)
            if len(at_rest) == 1 or fault == "persistent":
                if fault == "cast":
                    image[140:156, 516:532] = (70, 202, 106)
                else:
                    # A neutral 230 patch can be a perfectly usable white board.
                    # Saturate 10% of the actual frame to force an exposure retry.
                    image[:48] = 255
            if fault == "stopped":
                sim.cancel.set()
        return image

    sim.wrist.render = expose
    result = sim.run()
    assert len(set(at_rest)) == 1
    assert result["recovery_count"] == 0
    if fault == "transient":
        assert len(at_rest) == 3  # one rejected and two good frames
        assert result["phase"] == "completed" and sim.release_count == 1
    else:
        assert len(at_rest) == (3 if fault == "persistent" else 1)
        assert result["phase"] == "error" and not sim.grasp_attempts
