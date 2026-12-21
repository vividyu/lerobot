"""Offline geometric checks for the single segment executed by the follower."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "studio")]
from backend import takeover  # noqa: E402
from backend.bus_manager import default_urdf_calibration, v1_joint_limits  # noqa: E402

ENGINE = pytest.mark.skipif(takeover.physics.mj is None, reason="MuJoCo unavailable")
LIMITS = v1_joint_limits({})
START = [978, 2300, 1800, 2013, 2120, 1195]
TARGET = [1490, 2812, 2312, 2525, 2632, 2833]
FOLDED = [1030, 3222, 1044, 2061, 2049, 2549]
LIFTED = [1030, 3222, 1120, 2061, 2049, 2549]


def check(a, b):
    return takeover.validate_takeover_path(a, b, default_urdf_calibration(), limits=LIMITS)


@ENGINE
def test_all_six_axes_simultaneous_in_both_directions():
    a, b = START.copy(), TARGET.copy()
    assert check(a, b) is None
    assert check(b, a) is None
    assert check(a, a) is None
    assert a == START and b == TARGET


@ENGINE
def test_folded_real_pair_would_deepen_link_overlap():
    with pytest.raises(ValueError, match="起姿.*gripper_link.*link1.*调整从臂"):
        check([1030, 3230, 1029, 2062, 2049, 2548], [1013, 3176, 1018, 2112, 2096, 2369])
    # Same six initial deltas including J6 -179, with both elbows clear of the folded region.
    assert check([1030, 3230, 1189, 2062, 2049, 2548], [1013, 3176, 1178, 2112, 2096, 2369]) is None
    # Lifting J3 alone cannot bypass a second gripper / upper arm overlap.
    with pytest.raises(ValueError, match="起姿.*gripper_link.*link1"):
        check([1030, 3230, 1029, 2062, 2049, 2548], [1030, 3230, 1140, 2062, 2049, 2548])


@ENGINE
def test_upper_arm_partition_keeps_every_original_triangle_exactly_once():
    physics = takeover.physics
    source = (physics.URDF_DIR / "meshes" / "link2.STL").read_bytes()
    chunks = [data for name, data in physics.robot_xml()[1].items() if name.startswith("link2_")]

    def faces(data):
        assert len(data) == 84 + int.from_bytes(data[80:84], "little") * 50
        return [data[i:i + 50] for i in range(84, len(data), 50)]

    assert len(chunks) == 5
    assert Counter(face for data in chunks for face in faces(data)) == Counter(faces(source))


@ENGINE
def test_refinement_removes_false_fold_but_keeps_secondary_contacts():
    for posture in ([978, 3144, 1060, 2013, 2120, 2597], [964, 3046, 1069, 2068, 2050, 2599]):
        report = takeover.inspect_takeover_path(posture, posture, default_urdf_calibration(), limits=LIMITS)
        assert report["ok"] and report["start_mm"] > 5 and not report["unfolding"]
    deep = [1030, 3222, 1028, 2061, 2049, 2548]
    report = takeover.inspect_takeover_path(deep, LIFTED, default_urdf_calibration(), limits=LIMITS)
    assert not report["ok"] and report["stage"] == "start" and report["start_mm"] < 0
    assert "gripper_link" in report["message"] and "调整从臂" in report["message"]


@ENGINE
def test_target_is_independent_of_start_and_cannot_be_clamped():
    # The logged E6 ticks were not retained. Use a representative, explicitly synthetic goal.
    target = [969, 3053, 1004, 2048, 2055, 1501]
    for elbow in (1096, 1150, 1250):
        start = [969, 3053, elbow, 2073, 2055, 1500]
        report = takeover.inspect_takeover_path(start, target, default_urdf_calibration(), limits=LIMITS)
        assert report["stage"] == "target" and not report["ok"]
        assert report["start_mm"] > 5 and report["target_mm"] < 0
        assert "调整主臂" in report["message"]
    assert target == [969, 3053, 1004, 2048, 2055, 1501]


@ENGINE
def test_opening_both_tight_pairs_checks_the_real_rounded_segment():
    for goal in (LIFTED, [1026, 3221, 1120, 2062, 2049, 2549], [985, *LIFTED[1:]], [*LIFTED[:5], 1195]):
        report = takeover.inspect_takeover_path(FOLDED, goal, default_urdf_calibration(), limits=LIMITS)
        assert report["ok"] and report["unfolding"]
        assert 0 < report["start_mm"] < 5 < report["target_mm"]
        with pytest.raises(ValueError, match="接管目标"):
            check(goal, FOLDED)
    with pytest.raises(ValueError, match="接管目标"):
        check(FOLDED, [*LIFTED[:2], 1046, *LIFTED[3:]])
    with pytest.raises(ValueError, match="从臂起姿"):
        check(FOLDED, [*FOLDED[:2], 1043, *FOLDED[3:]])


@ENGINE
@pytest.mark.parametrize("elbow", [1033, 1039])
def test_positive_gap_that_can_close_within_firmware_start_drift_is_blocked(elbow):
    start = [*FOLDED[:2], elbow, *FOLDED[3:]]
    report = takeover.inspect_takeover_path(start, LIFTED, default_urdf_calibration(), limits=LIMITS)
    assert report["stage"] == "start" and not report["ok"] and 0 < report["start_mm"] < 5
    assert "读数偏移" in report["message"]


@ENGINE
def test_table_and_self_collision_are_both_rejected():
    with pytest.raises(ValueError, match="桌面"):
        check([3503, 583, 655, 3295, 640, 2415], START)
    with pytest.raises(ValueError, match="接管目标.*link"):
        check(START, [3596, 2203, 375, 3851, 3528, 2784])


@ENGINE
def test_real_collision_in_the_middle_with_two_clear_endpoints():
    a = [3021, 1962, 599, 2288, 3076, 2548]
    b = [3075, 2357, 1111, 1963, 3247, 1383]
    check(a, a)
    check(b, b)
    with pytest.raises(ValueError, match="接管途中"):
        check(a, b)


def fake_world(monkeypatch, distance):
    world = SimpleNamespace(cal=default_urdf_calibration(), clearance=distance)
    monkeypatch.setattr(takeover, "_get_world", lambda _: world)


def test_every_axis_including_gripper_uses_the_same_progress(monkeypatch):
    progress = []

    def distance(q, **kwargs):
        fractions = [(v - a) / (b - a) for a, b, v in zip(START, TARGET, q, strict=True)]
        progress.append(fractions)
        # The synthetic obstacle is at 25% progress, beyond the initial feedback box.
        return abs(fractions[0] - 0.25) * 0.2, "left_jaw_link", "link1"

    fake_world(monkeypatch, distance)
    with pytest.raises(ValueError, match="接管途中"):
        check(START, TARGET)
    assert [0.25] * 6 in progress
    assert all(len(set(frame)) == 1 for frame in progress)


@pytest.mark.parametrize("obstacle", ["table", "deeper", "other_pair", "between_ticks"])
def test_folded_exception_checks_table_and_progress_at_each_tick(monkeypatch, obstacle):
    def distance(q):
        d = 0.002 + (q[2] - FOLDED[2]) * 0.0003
        return (0.001 if obstacle == "deeper" and q[2] == 1049 else d), "link4", "link2"

    fake_world(monkeypatch, distance)
    monkeypatch.setattr(takeover, "_check_start_drift", lambda *args: None)

    def clearance(q):
        if obstacle == "table" or (obstacle == "between_ticks" and q[2] == 1082):
            return 0, "link2", "table"
        return 0.04, "link2", "table"

    second = SimpleNamespace(clearance=lambda q: (
        0.003 if obstacle == "other_pair" and q[2] == 1047 else 0.004 + (q[2] - 1044) * 0.0002,
        "gripper_link", "link2",
    ))
    other = SimpleNamespace(clearance=clearance)
    monkeypatch.setattr(takeover, "_fold_views", lambda world, start: ([(world, 0.002), (second, 0.004)], other))
    with pytest.raises(ValueError, match="桌面" if obstacle in ("table", "between_ticks") else "折叠区脱离"):
        check(FOLDED, LIFTED)


@pytest.mark.parametrize("bad", [None, 0, 4095, True, 2100.5, float("nan")])
def test_invalid_encoder_values_are_never_clamped_or_rounded(bad):
    with pytest.raises(ValueError, match="目标 J1"):
        check(START, [bad, *TARGET[1:]])


def test_all_six_joint_limits_and_pose_lengths_are_required():
    limits = [*LIMITS[:5], (1210, 2800)]
    with pytest.raises(ValueError, match="起姿 J6"):
        takeover.validate_takeover_path(START, TARGET, {}, limits=limits)
    with pytest.raises(ValueError, match="六轴限位"):
        takeover.validate_takeover_path(START, TARGET, {}, limits=limits[:5])
    with pytest.raises(ValueError, match="六轴位置"):
        check(START[:5], TARGET)


def test_missing_or_failed_geometry_can_never_approve_motion(monkeypatch):
    monkeypatch.setattr(takeover.physics, "mj", None)
    with pytest.raises(ValueError, match="碰撞检查组件"):
        check(START, TARGET)
    fake_world(monkeypatch, lambda *args, **kwargs: (float("nan"), "link2", "table"))
    with pytest.raises(ValueError, match="无法确认"):
        check(START, TARGET)


def test_warmup_reuses_only_the_exact_calibration_snapshot(monkeypatch):
    created = []

    def build(cal):
        created.append(cal)
        return SimpleNamespace(cal=cal, clearance=lambda *args, **kwargs: (1.0, "tool", "table"))

    monkeypatch.setattr(takeover.physics, "mj", object())
    monkeypatch.setattr(takeover.physics, "CollisionWorld", build)
    cal = default_urdf_calibration()
    takeover._world.cache_clear()
    try:
        takeover.warmup_takeover(cal)
        assert check(START, TARGET) is None
        cal["zero_ticks"][0] += 10
        takeover.validate_takeover_path(START, TARGET, cal, limits=LIMITS)
        assert created == [default_urdf_calibration(), cal]
        cal["sign"][2] = 0
        with pytest.raises(ValueError, match="标定"):
            takeover.warmup_takeover(cal)
    finally:
        takeover._world.cache_clear()
