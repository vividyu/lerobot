"""Offline checks for the one-way J3 exit from a measured R1 fold."""

import pytest

from studio.backend import photo_planner, table_unfold
from studio.backend.r1_escape import ElbowEscape
from tests.robots.test_nexarm_r1_escape_geometry import FOLD, rig

pytestmark = [pytest.mark.base, pytest.mark.skipif(photo_planner.mj is None, reason="MuJoCo unavailable")]

MEASURED = [1024, 3141, 1063, 2191, 2064, 2635]


def lifted(travel: int) -> list[int]:
    return [*MEASURED[:2], MEASURED[2] + travel, *MEASURED[3:]]


@pytest.mark.parametrize("start", [MEASURED, [*FOLD[:2], 1005, *FOLD[3:]]])
def test_deeper_known_pairs_can_only_depart_on_the_measured_j3_path(start: list[int]) -> None:
    arm = rig().planner
    world = arm.world
    before = world.clearance(start)
    monitor = ElbowEscape(arm, start)
    gaps = {}
    for i, j, initial in monitor.close:
        bodies = frozenset((world.names[i], world.names[j]))
        gaps[bodies] = min(gaps.get(bodies, float("inf")), initial * 1000)
    if start == MEASURED:
        assert gaps[frozenset(("link1", "gripper_link"))] == pytest.approx(-4.143, abs=0.01)
        assert gaps[frozenset(("link2", "gripper_link"))] == pytest.approx(-2.324, abs=0.01)
    else:
        assert gaps[frozenset(("link2", "link4"))] < -2.5
    # Even other pieces of these three body pairs stay in the ordinary sweep.
    kept = set(zip(monitor.others.a, monitor.others.b, strict=True))
    assert kept == set(zip(world.a, world.b, strict=True)) - {(i, j) for i, j, _ in monitor.close}
    assert any(frozenset((world.names[i], world.names[j])) in gaps for i, j in kept)
    frames = table_unfold.escape_segment(arm, start)
    assert frames[-1][2] == start[2] + 100
    for q in frames:
        assert q[:2] == start[:2] and q[3:] == start[3:]
        monitor.check(q, measured=True, final=q == frames[-1])
    assert monitor.cleared and arm.world is world and world.clearance(start) == before
    arm.check(frames[-1])
    with pytest.raises(ValueError, match="模型重叠"):
        arm.check(start)


@pytest.mark.parametrize("measured", [False, True])
def test_one_mesh_turning_inward_between_valid_endpoints_stops_the_lift(monkeypatch, measured: bool) -> None:
    arm = rig().planner
    monitor = ElbowEscape(arm, MEASURED)
    distances = monitor._distances
    # The less deeply overlapping of two pieces of the same body moves
    # closer again for half a tick. It stays above its initial gap throughout.
    index = max(
        (
            k
            for k, (i, j, _) in enumerate(monitor.close)
            if {arm.world.names[i], arm.world.names[j]} == {"link1", "gripper_link"}
        ),
        key=lambda k: monitor.close[k][2],
    )
    initial = monitor.close[index][2]

    def dip(q):
        gaps = distances(q)
        if q[2] == MEASURED[2] + 1.5:
            gaps[index] = initial + 0.0001
        return gaps

    monkeypatch.setattr(monitor, "_distances", dip)
    with pytest.raises(ValueError, match="未持续分离"):
        monitor.check(lifted(3), measured=measured)
    assert monitor.previous == MEASURED
    assert arm.risk["distance_mm"] == pytest.approx(initial * 1000 + 0.1)


@pytest.mark.parametrize("gap", [-1e-8, float("nan")])
def test_a_separated_piece_cannot_touch_again_or_lose_its_distance(monkeypatch, gap: float) -> None:
    arm = rig().planner
    monitor = ElbowEscape(arm, MEASURED)
    distances = monitor._distances
    index = next(k for k, (_, _, initial) in enumerate(monitor.close) if initial < 0)

    def recontact(q):
        gaps = distances(q)
        # Crossing zero must stop even within the solver's numerical noise.
        gaps[index] = 1e-8 if q[2] < MEASURED[2] + 1 else gap
        return gaps

    monkeypatch.setattr(monitor, "_distances", recontact)
    with pytest.raises(ValueError, match="未持续分离"):
        monitor.check(lifted(1), measured=True)
    assert arm.risk["distance_mm"] is None or arm.risk["distance_mm"] < 0


def test_small_passive_wrist_drift_cannot_deepen_a_known_overlap() -> None:
    arm = rig().planner
    monitor = ElbowEscape(arm, MEASURED)
    drift = MEASURED.copy()
    drift[3] += 1
    with pytest.raises(ValueError, match="未持续分离"):
        monitor.check(drift, measured=True)
    assert arm.risk["distance_mm"] < -4.143


def test_one_count_roll_chatter_and_elbow_settling_during_shoulder_shift() -> None:
    arm = rig().planner
    monitor = ElbowEscape(arm, MEASURED)
    # Synthetic intermediate samples reproducing the recorded -2.324615 mm
    # substep, followed by the observed stopped pose and a simulated lift.
    for q in (
        [1024, 3126, 1063, 2191, 2065, 2635],
        [1024, 3093, 1062, 2191, 2064, 2635],
        [1024, 3093, 1063, 2191, 2064, 2635],
    ):
        monitor.check(q, measured=True)
        assert monitor.previous == q and not monitor.cleared
    monitor.check([1024, 3093, 1132, 2191, 2064, 2635], measured=True, final=True)
    assert monitor.cleared


@pytest.mark.parametrize("axis,sign", [(2, -1), (4, 1)])
def test_feedback_noise_cannot_accumulate_or_change_the_command(axis, sign) -> None:
    # Start two ticks higher so the ordinary margin does not trip first.
    start = lifted(2) if axis == 2 else MEASURED
    monitor = ElbowEscape(rig().planner, start)
    drift = start.copy()
    drift[axis] += sign
    monitor.check(drift, measured=True)
    drift[axis] += sign
    with pytest.raises(ValueError, match="未持续分离.*相邻回读"):
        monitor.check(drift, measured=True)
    with pytest.raises(ValueError, match="指令包含其他关节|反向移动"):
        ElbowEscape(rig().planner, start).check(drift)


def test_unlisted_mesh_retains_full_sweep_margin_on_one_tick_settling() -> None:
    monitor = ElbowEscape(rig().planner, lifted(-1))
    with pytest.raises(ValueError, match="link4 与 link2 之间的路径余量无法确认"):
        monitor.check(lifted(-2), measured=True)


def test_raw_recontact_stops_even_within_one_encoder_count(monkeypatch) -> None:
    monitor = ElbowEscape(rig().planner, MEASURED)
    distances = monitor._distances
    index = next(k for k, (_, _, initial) in enumerate(monitor.close) if initial > 0)

    def touching(q):
        gaps = distances(q)
        if q[4] != MEASURED[4]:
            gaps[index] = -1e-8
        return gaps

    monkeypatch.setattr(monitor, "_distances", touching)
    with pytest.raises(ValueError, match="未持续分离"):
        monitor.check([*MEASURED[:4], MEASURED[4] + 1, MEASURED[5]], measured=True)


def test_handover_needs_full_clearance_and_never_reopens_an_exception() -> None:
    arm = rig().planner
    with pytest.raises(ValueError, match="净距不足"):
        ElbowEscape(arm, MEASURED).check(lifted(26), measured=True, final=True)
    monitor = ElbowEscape(arm, MEASURED)
    monitor.check(lifted(27), measured=True, final=True)
    assert monitor.cleared
    # Within the feedback chatter allowance, but back below the ordinary margin.
    with pytest.raises(ValueError, match="净距不足"):
        monitor.check(lifted(26), measured=True)


def test_j3_never_reverses_on_command_or_walks_back_under_feedback_chatter() -> None:
    arm = rig().planner
    preview = ElbowEscape(arm, MEASURED)
    preview.check(lifted(50))
    with pytest.raises(ValueError, match="反向移动"):
        preview.check(lifted(49))
    with pytest.raises(ValueError, match="超出抬肘行程"):
        preview.check(lifted(101))
    monitor = ElbowEscape(arm, MEASURED)
    for travel in (50, 49, 48):
        monitor.check(lifted(travel), measured=True)
    assert monitor.cleared
    with pytest.raises(ValueError, match="反向移动"):
        monitor.check(lifted(47), measured=True)


def test_interruption_during_separation_checks_restores_the_collision_world(monkeypatch) -> None:
    arm = rig().planner
    world = arm.world
    monitor = ElbowEscape(arm, MEASURED)
    distances = monitor._distances

    def lost_control() -> None:
        raise InterruptedError("控制权丢失")

    def interrupt(q):
        arm.guard = lost_control
        return distances(q)

    monkeypatch.setattr(monitor, "_distances", interrupt)
    with pytest.raises(InterruptedError, match="控制权丢失"):
        monitor.check(lifted(5), measured=True)
    assert arm.world is world and monitor.previous == MEASURED
