"""R1 obstacle contours through Studio, a simulated leader and the OEM follower simulator."""

import pytest

from lerobot.motors.nexarm.nexarm import CMD_WRITE_POS
from tests.robots.test_nexarm_contest_joint import _approve, _wait
from tests.robots.test_nexarm_fixed_joint import fixed, rig  # noqa: F401
from tests.robots.test_nexarm_seg_runtime import Engine

pytestmark = pytest.mark.base


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize(
    "pixels, blocker",
    [
        # Both contours are outside the pick ROI. One lies beneath the
        # elbow during transfer, the other covers the release site.
        ([[260, 100], [268, 100], [268, 136], [260, 136]], "邻近物体"),
        ([[221, 221], [232, 221], [232, 250], [221, 250]], "落点间距不足"),
    ],
)
def test_obstacle_outside_pick_blocks_before_first_position_write(
    rig, fixed, monkeypatch, adaptive, pixels, blocker,
):  # noqa: F811
    fixed.cfg["adaptive_pick"] = adaptive

    def obstacle(stones, _call):
        return [*stones, {"color": "obstacle", "score": 0.93, "points": pixels}]

    # Supply only synthetic raw instance output. Image registration, fusion,
    # calibration, order selection and all MuJoCo checks run unmodified.
    detector = Engine(obstacle)
    detector.prepare_active = detector.active
    monkeypatch.setattr(rig.task, "segmenter", detector)
    _approve(rig, fixed, [("green", [185, -130])], colors=["green"])
    status = _wait(rig)
    assert detector.calls >= 3
    assert CMD_WRITE_POS not in rig.sim.history
    assert fixed.grasp_attempts == fixed.release_count == 0
    assert status["quality"]["segmentation"]["obstacles"] == 1
    assert any(item.get("obstacle") and item.get("outline_mm") for item in status["scene"]["items"])
    report = status["batch"]["items"][0]
    assert report["state"] != "completed"
    assert blocker in report["reason"] or blocker in status["message"], (status["message"], report)
