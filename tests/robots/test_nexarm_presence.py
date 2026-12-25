"""Positive pre-pick occupancy observations on synthetic rectified images."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from studio.backend import fixed_vision, table_vision
from studio.backend.table_config import fixed_template
from studio.backend.table_sim import TableSimulation
from tests.robots.test_nexarm_contest_vision import numbered_layout

pytestmark = pytest.mark.base


def _scene(numbered: bool, scenario: str = "normal") -> tuple[np.ndarray, dict]:
    cfg = numbered_layout(fixed_template()) if numbered else fixed_template()
    sim = TableSimulation(cfg, scenario=scenario)
    return table_vision.prepare_front(sim.render_front(), cfg)[:2]


@pytest.mark.parametrize("numbered", [False, True])
def test_unpainted_object_has_positive_evidence_before_pick(numbered: bool) -> None:
    image, runtime = _scene(numbered, "occupied")
    slots = fixed_vision.observed_slots(image, runtime)
    assert len(slots) == (3 if numbered else 1)
    assert slots[0]["id"] == 1 and slots[0]["state"] == "occupied"
    assert slots[0]["observed_xy"] == pytest.approx(runtime["table"]["fixed_drop"]["xy"], abs=1.5)
    assert slots[0]["radius_mm"] == pytest.approx(15, abs=2)
    assert "color" not in slots[0]
    assert all(slot["state"] == "empty" for slot in slots[1:])


@pytest.mark.parametrize("numbered", [False, True])
@pytest.mark.parametrize("fault", ["arm", "shadow", "cover", "unverified"])
def test_unknown_is_not_positive_occupancy_or_vacancy(numbered: bool, fault: str) -> None:
    image, runtime = _scene(numbered)
    x, y = map(round, runtime["place"][4][:2])
    if fault == "arm":
        cv2.rectangle(image, (x - 9, y - 43), (x + 9, y + 8), (30, 30, 30), -1)
    elif fault == "shadow":
        shade = np.zeros(image.shape[:2], np.uint8)
        cv2.circle(shade, (x, y), 15, 75, -1)
        image = cv2.subtract(image, cv2.cvtColor(cv2.GaussianBlur(shade, (25, 25), 5), cv2.COLOR_GRAY2BGR))
    elif fault == "cover":
        cv2.circle(image, (x, y), 40, (22, 22, 22), -1)
    else:
        runtime["unverified_slots"] = {1: "局部过曝"}
    slots = fixed_vision.observed_slots(image, runtime)
    assert slots[0]["state"] == "unknown" and "observed_xy" not in slots[0]
    assert all(slot["state"] == "empty" for slot in slots[1:])


def test_other_slot_still_reports_a_stone_during_occlusion() -> None:
    cfg = numbered_layout(fixed_template())
    sim = TableSimulation(cfg)
    sim.set_stones([("green", [144, -90]), ("brown", [18, -283])])
    image, runtime, *_ = table_vision.prepare_front(sim.render_front(), cfg)
    runtime["unverified_slots"] = {1: "局部过曝"}
    rows = fixed_vision.observed_slots(image, runtime)
    assert [row["state"] for row in rows] == ["unknown", "empty", "occupied"]
    assert rows[2]["color"] == "brown"
    assert rows[2]["observed_xy"] == pytest.approx([18, -283], abs=1.5)
