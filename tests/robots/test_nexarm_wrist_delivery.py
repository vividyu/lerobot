"""A blocked overhead destination must not decide the result of a fixed-point transfer."""

import math

import cv2
import numpy as np
import pytest

from studio.backend import table_evidence
from studio.backend.table_config import fixed_template
from studio.backend.table_sim import PAINT, TableSimulation
from tests.robots.test_nexarm_contest_joint import STONES, _approve, _wait
from tests.robots.test_nexarm_fixed_joint import fixed, rig  # noqa: F401

pytestmark = pytest.mark.base


@pytest.mark.parametrize("scenario", ["normal", "sticky", "rim"])
def test_covered_slot_in_oem_round(rig, fixed, monkeypatch, scenario):  # noqa: F811
    """Occlude B before scanning and keep it covered during actual simulated writes."""
    from backend import fixed_vision, table_evidence, table_vision

    prepare = table_vision.prepare_front
    observations = []

    def obscure(*args, **kwargs):
        view, cfg, board, quality = prepare(*args, **kwargs)
        x, y = map(round, cfg["place"][-1][:2])
        cv2.rectangle(view, (x - 18, y - 40), (x + 18, y + 12), (36, 36, 36), -1)
        observations.append((fixed.release_count, fixed_vision.observed_slots(view, cfg)[0]["state"]))
        return view, cfg, board, quality

    def unused(*args, **kwargs):
        pytest.fail("unexpected overhead landing or projected withdrawal check")

    monkeypatch.setattr(table_vision, "prepare_front", obscure)
    monkeypatch.setattr(fixed_vision, "require_empty", unused)
    monkeypatch.setattr(fixed_vision, "landed_center", unused)
    monkeypatch.setattr(table_evidence, "require_clear_view", unused)
    fixed.scenario = scenario
    _approve(rig, fixed, [STONES[0]], colors=["green"])
    state = _wait(rig)
    assert observations and set(observations) == {(0, "unknown")}
    assert fixed.grasp_attempts == fixed.release_count == 1, state["message"]
    proof = state["verification"]
    assert proof["source"] == "wrist" and proof["jaw_open"]
    assert proof["empty_frames"] == 0 and not state["possible_load"]
    if scenario == "normal":
        assert state["phase"] == "completed", state["message"]
        assert state["batch"]["items"][0]["rechecks"] == 0
        assert proof["cleared"] and proof["tray_frames"] == 2
        assert math.dist(proof["landed_xy"], fixed.releases[0][2]) < 1
    else:
        assert state["phase"] == "error" and "人工复核" in state["message"]
        assert "landed_xy" not in proof and not proof["cleared"]
        assert state["batch"]["items"][0]["state"] == "interrupted"


@pytest.mark.parametrize("defect", ["missing", "other_color", "cancel", "moved"])
def test_no_success_on_unverified_wrist_result(defect: str) -> None:
    sim = TableSimulation(fixed_template())
    near = []

    def render():
        image = sim.render_wrist()
        if sim.result["step"] == "夹爪复核落点":
            near.append(image.copy())
            if len(near) == 2:
                if defect in ("missing", "other_color"):
                    image[np.all(image == sim.paint, axis=2)] = (
                        PAINT["red"] if defect == "other_color" else (175, 175, 175)
                    )
                elif defect == "cancel":
                    sim.cancel.set()
                elif defect == "moved":
                    return np.roll(image, 36, axis=1)
        return image

    sim.wrist.render = render
    result = sim.run()
    assert len(near) == 2 and sim.release_count == 1, result["message"]
    assert result["phase"] == "error" and "人工复核" in result["message"]
    assert not result["possible_load"] and result["verification"]["jaw_open"]
    assert not result["verification"]["cleared"] and "landed_xy" not in result["verification"]
    assert math.dist(sim.planner.tcp(sim.q)[:2], sim.destination) < 10


def test_open_jaws_only_need_the_two_landing_views() -> None:
    sim = TableSimulation(fixed_template())
    post_release = []

    def render():
        if sim.release_count:
            post_release.append(sim.result["step"])
        return sim.render_wrist()

    sim.wrist.render = render
    result = sim.run()
    assert result["phase"] == "completed", result["message"]
    assert sim.grasp_attempts == sim.release_count == 1
    assert post_release == ["夹爪复核落点"] * 2
    proof = result["verification"]
    assert proof["tray_frames"] == 2 and proof["empty_frames"] == 0
    assert proof["jaw_open"] and proof["cleared"] and not result["possible_load"]
    assert math.dist(proof["landed_xy"], sim.drop) < 1


@pytest.mark.parametrize("yaw", [0, 75, -115])
def test_wrist_landing_uses_feedback_and_yaw(yaw: int) -> None:
    cfg = fixed_template()
    target = cfg["table"]["fixed_drop"]["xy"]
    tcp = [target[0] + 2, target[1] - 1, 45]
    stone = {"radius_mm": 18, "color": "red"}
    image = np.full((480, 640, 3), 128, np.uint8)
    cv2.circle(image, (360, 220), 90, PAINT["red"], -1)
    center, _ = table_evidence.wrist_landing(image, cfg, stone, tcp, yaw)
    theta = math.radians(yaw)
    c, s = math.cos(theta), math.sin(theta)
    assert center == pytest.approx([tcp[0] + 8 * c + 4 * s, tcp[1] - 8 * s + 4 * c], abs=0.1)
