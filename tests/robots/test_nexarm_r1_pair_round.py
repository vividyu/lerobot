"""Two competition stones on a synthetic R1 board and the in-memory OEM follower."""

import math

import pytest

from studio.backend.table_sim import TableSimulation
from tests.robots.test_nexarm_color_joint import Scene
from tests.robots.test_nexarm_contest_joint import _approve, _wait
from tests.robots.test_nexarm_fixed_joint import fixed, rig  # noqa: F401
from tests.robots.test_nexarm_folded_open import HOME, OPEN, _goals, _standby

pytestmark = pytest.mark.base


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
@pytest.mark.parametrize(
    "closed,wide,stones",
    [
        pytest.param(False, False, [("green", [219, -95]), ("brown", [164, -180])], id="open"),
        pytest.param(True, False, [("green", [234, -181]), ("brown", [146, -117])], id="near-edge"),
        pytest.param(True, False, [("green", [224, -160]), ("brown", [164, -120])], id="inset"),
        pytest.param(True, True, [("green", [151.5, -152.9]), ("brown", [222.6, -99.8])], id="wide"),
    ],
)
def test_two_stones_from_standby_align_at_every_height(
    rig: Scene,  # noqa: F811
    fixed: TableSimulation,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    closed: bool,
    wide: bool,
    stones: list[tuple[str, list[float]]],
) -> None:
    """Each stone needs its own hover reference and three aligned pairs before closure."""
    if closed:
        _standby(rig, fixed)
    else:
        fixed.q = [970, 3047, 1071, 2071, 2058, 1200]
        rig.sim.step("POSE " + " ".join(map(str, fixed.q)))
    fixed.table.update(contest_stones=True, contest_third="taupe")
    if wide:
        fixed.table["camera"].update(wide_left=True, cx=416)
        for name in ("front_pick", "front_place"):
            fixed.table["profiles"][name]["gray_roi"] = [471, 85, 16, 16]
        acquire = rig.acquire

        def reader(index, *, wide_left=False):
            assert wide_left == (index == rig.hw.front_cam)
            return acquire(index)

        monkeypatch.setattr(rig.task.cameras, "acquire", reader)
    stages = ["夹爪视觉纠偏", "下降至观察高度", "近距复核", "下降抓取"]
    aligned = []
    publish = rig.task.publish

    def observe(**updates) -> None:
        publish(**updates)
        servo = updates.get("wrist_servo") or {}
        if servo.get("state") == "aligned":
            aligned.append(
                (rig.task.state["color"], servo["stage"], fixed.grasp_attempts, fixed.release_count)
            )

    monkeypatch.setattr(rig.task, "publish", observe)
    if closed:
        fixed.set_stones(stones)
        saved = rig.post("calibrate", config=fixed.cfg, confirmed=True)
        assert saved.status_code == 200, saved.text[:300]
        assert not _goals(rig)
        response = rig.post(
            "auto",
            colors=["green", "brown"],
            calibration_id=saved.json()["calibration_id"],
            confirmed=True,
            allow_folded_open=True,
        )
        assert response.status_code == 200, response.text[:300]
        slots = fixed.table["destinations"]
    else:
        slots = _approve(rig, fixed, stones, colors=["green", "brown"])
    result = _wait(rig)
    assert result["phase"] == "completed", (result["step"], result["message"])
    assert [(item["number"], item["state"]) for item in result["batch"]["items"]] == [
        (1, "completed"),
        (3, "completed"),
    ], result["batch"]
    if closed:
        goals = _goals(rig)
        first_arm = next(i for i, q in enumerate(goals) if q[:5] != HOME[:5])
        assert first_arm > 1 and goals[first_arm - 1][5] == OPEN
        assert goals[first_arm][2] > HOME[2] and goals[first_arm][5] == OPEN
    assert aligned == [(color, stage, i, i) for i, (color, _) in enumerate(stones) for stage in stages]
    assert fixed.grasp_attempts == fixed.release_count == 2
    assert not result["possible_load"] and not fixed.grasped
    for (color, source, xy), index in zip(fixed.releases, (0, 2), strict=True):
        assert color == slots[index]["color"] and source == dict(stones)[color]
        assert math.dist(xy, slots[index]["xy"]) + fixed.table["stone_radius_mm"] < 45
