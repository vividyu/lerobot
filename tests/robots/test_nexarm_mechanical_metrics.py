"""Offline fixtures for signed, independently measured mechanical errors."""

import json
import math
from copy import deepcopy

import pytest

from studio.backend.mechanical_metrics import summarize, validate_samples


def sample(i, external=None, *, direction="increasing", load=0, tick=1800, j6=2400, goal=2400, z=10):
    return {
        "id": str(i),
        "target": [1100, 1810, 1900, 2050, 2020, goal],
        "start": [1100, 1750 if direction == "increasing" else 1900, 1900, 2050, 2020, 2300],
        "ticks": [1100, tick, 1900, 2050, 2020, j6],
        "tcp_mm": [100, 20, z],
        "direction": direction,
        "load_g": load,
        "external_mm": external,
    }


@pytest.mark.parametrize(
    ("kind", "axis"), [("repeatability", 2), ("backlash", 2), ("gravity", 2), ("gripper", 6)]
)
def test_empty_and_single_readings_are_not_measurements(kind, axis):
    for samples in ([], [sample(1)]):
        report = summarize(kind, axis, samples)
        assert not report["ready"]
        assert report["external_count"] == 0
        assert report["notes"]
        assert not any(m["source"] == "external" and m["unit"] == "mm" for m in report["metrics"])
        if samples and kind != "gripper":
            assert {"encoder", "model"} <= {m["source"] for m in report["metrics"]}
        json.dumps(report, allow_nan=False)


def test_repeatability_spread_is_relative_to_external_center_not_command():
    data = [
        sample(i, [x, 17, 0.5], tick=t) for i, (x, t) in enumerate([(97, 1807), (100, 1809), (103, 1811)])
    ]
    before = deepcopy(data)
    report = summarize("repeatability", 2, data)
    assert report["ready"] and report["external_count"] == 3
    external = report["details"]["external_mm"]
    assert external["mean"] == [100, 17, 0.5]
    assert external["rms_radius"] == pytest.approx(math.sqrt(6))
    assert external["max_radius"] == 3
    assert external["range"] == [6, 0, 0]
    assert report["details"]["encoder_ticks"]["std"][1] == 2
    assert report["details"]["model_mm"]["rms_radius"] == 0
    assert data == before
    assert {m["source"] for m in report["metrics"]} == {"external", "encoder", "model"}


def test_external_series_never_uses_model_or_encoder_as_substitute():
    observations = [sample(1, [0, 0, 0]), sample(2, z=100), sample(3, [0, 0, 0])]
    result = summarize("repeatability", 2, observations)
    assert not result["ready"] and result["count"] == 3
    assert result["details"]["external_mm"]["count"] == 2
    assert result["details"]["external_mm"]["rms_radius"] == 0
    assert result["details"]["model_mm"]["rms_radius"] > 0
    report = summarize("gravity", 2, [sample(1, [24]), sample(2, load=200, z=7)])
    assert not report["ready"]
    assert report["details"]["external_mm"]["delta"] is None
    assert report["details"]["model_mm"]["delta"] == [3]
    assert not any(m["unit"] == "mm" and m["source"] == "external" for m in report["metrics"])


def test_backlash_uses_difference_of_direction_means_regardless_of_order_or_group_size():
    observations = [
        sample(1, [3, 6, 3], direction="decreasing", tick=1814, z=5),
        sample(2, [5, 1, 3], tick=1808, z=7),
        sample(3, [7, 3, 3], tick=1810, z=9),
    ]
    result = summarize("backlash", 2, observations)
    assert result["ready"]
    assert result["details"]["external_mm"]["delta"] == [3, -4, 0]
    assert result["details"]["encoder_ticks"]["delta"][1] == -5
    assert result["details"]["model_mm"]["delta"] == [0, 0, 3]
    assert {"source": "external", "label": "双向回程差", "value": 5, "unit": "mm"} in result["metrics"]
    assert result == summarize("backlash", 2, observations[::-1])
    assert not summarize("backlash", 2, observations[1:])["ready"]


@pytest.mark.parametrize("loaded_height", [22.5, 25, 31])
def test_gravity_reports_sag_down_positive_without_clipping(loaded_height):
    report = summarize(
        "gravity",
        3,
        [sample(1, [loaded_height], load=210, z=9), sample(2, [26], z=13), sample(3, [24], z=15)],
    )
    assert report["ready"] and report["details"]["load_g"] == 210
    assert report["details"]["external_mm"]["delta"] == [25 - loaded_height]
    assert report["details"]["model_mm"]["delta"] == [5]
    assert any("初测" in note for note in report["notes"])


def test_within_group_scatter_warning():
    observations = [
        sample(3 * j + i, [height], load=j * 100) for j in range(2) for i, height in enumerate([19, 20, 21])
    ]
    report = summarize("gravity", 2, observations)
    assert report["ready"] and any("波动" in note for note in report["notes"])


@pytest.mark.parametrize("kind", ["repeatability", "backlash"])
def test_gripper_goal_must_remain_the_same_for_xyz_comparisons(kind):
    with pytest.raises(ValueError, match="J6"):
        validate_samples(kind, 2, [sample(1), sample(2, goal=2350)])


def test_gravity_warns_if_load_requires_a_different_gripper_goal():
    observations = [sample(1, [12]), sample(2, [8], goal=2450, load=50)]
    report = summarize("gravity", 2, observations)
    assert report["ready"] and any("J6" in note for note in report["notes"])


def test_gripper_warns_if_wrist_posture_changes():
    observations = [sample(1, [12]), sample(2, [3], goal=2510, j6=2512)]
    observations[1]["target"][3] += 2
    report = summarize("gripper", 6, observations)
    assert report["ready"] and any("J1–J5" in note for note in report["notes"])


def test_gripper_curve_groups_by_target_and_direction_but_uses_settled_readback():
    observations = [
        sample(1, [12.0], j6=2498, goal=2500),
        sample(2, [10.0], j6=2496, goal=2500),
        sample(3, [9.0], j6=2502, goal=2500, direction="decreasing"),
        sample(4, [28.4], j6=1550, goal=1555),
        sample(5, None, j6=2500, goal=2500),
    ]
    report = summarize("gripper", 6, observations)
    assert report["ready"] and report["external_count"] == 4
    assert [p["tick"] for p in report["curve"]] == [1550, 2497, 2502]
    assert report["curve"][1] == {
        "direction": "increasing",
        "target_tick": 2500,
        "tick": 2497,
        "width_mm": 11,
        "count": 2,
        "spread_mm": 2,
    }
    assert not summarize("gripper", 6, observations[:3])["ready"]


@pytest.mark.parametrize(("goal", "tick", "width"), [(2600, 2400, 5), (2600, 2580, 10), (2400, 2580, 7)])
def test_jitter_or_stalled_gripper_is_not_two_widths(goal, tick, width):
    observations = [sample(1, [10]), sample(2, [width], j6=tick, goal=goal)]
    assert not summarize("gripper", 6, observations)["ready"]


def test_bad_gripper_curve_flags_nonmonotonic_segments():
    data = [sample(1, [20], j6=2100, goal=2100), sample(2, [25])]
    report = summarize("gripper", 6, data)
    assert any("复测后" in note for note in report["notes"])


@pytest.mark.parametrize(
    ("kind", "axis", "samples"),
    [
        ("repeatability", 6, []),
        ("unknown", 2, []),
        ("backlash", 2, [sample(1), sample(1)]),
        ("backlash", 2, [sample(1), sample(2, load=50)]),
        ("repeatability", 2, [sample(1), sample(2, direction="decreasing")]),
        ("gravity", 2, [sample(1, load=20), sample(2, load=40)]),
        ("gravity", 2, [sample(1), sample(2, load=40, direction="decreasing")]),
        ("gravity", 2, [sample(1, load=-1)]),
        ("gravity", 2, [sample(1, load=True)]),
        ("gravity", 2, [sample(1, [1, 2, 3])]),
        ("repeatability", 2, [sample(1, [1, math.nan, 3])]),
        ("gripper", 6, [sample(1, [-0.1])]),
        ("gripper", 6, [sample(1, [math.inf])]),
        ("gripper", 6, [sample(1, [True])]),
        ("repeatability", 2, [sample(1), {**sample(2), "target": [1500] * 6}]),
    ],
)
def test_no_mixing_or_invalid_measurements(kind, axis, samples):
    with pytest.raises(ValueError):
        summarize(kind, axis, samples)
