"""Opt-in R1 model exercise against the OEM C++ simulator and synthetic cameras."""

from __future__ import annotations

import math
import os
from pathlib import Path

import pytest

from studio.backend import fixed_vision, table_vision
from studio.backend.bus_manager import qt
from tests.robots.test_nexarm_contest_joint import _approve, _wait
from tests.robots.test_nexarm_fixed_joint import fixed, rig  # noqa: F401

pytestmark = pytest.mark.base


@pytest.mark.skipif(
    not os.getenv("NEXARM_TEST_SEG_PACKAGE"), reason="Requires a synthetic R1 ONNX test package"
)
@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
def test_segmented_three_colour_round(rig, fixed):  # noqa: F811
    """The test fixture owns a temporary model registry, fake cameras and simulated serial line."""
    models = rig.task.segmenter.models
    model = models.import_model(Path(os.environ["NEXARM_TEST_SEG_PACKAGE"]).read_bytes())
    models.activate(model["id"])
    stones = [("green", [140.3, -80]), ("red", [230.3, -80]), ("brown", [185.3, -175])]
    slots = _approve(rig, fixed, stones)
    result = _wait(rig)
    report = result["batch"]["items"]
    assert result["phase"] == "completed", (result["message"], report)
    assert all(item["state"] == "completed" for item in report), report
    assert fixed.release_count == fixed.grasp_attempts == 3
    assert len({color for color, _, _ in fixed.releases}) == 3
    for color, source, actual in fixed.releases:
        slot = next(s for s in slots if s["color"] == color)
        assert source == dict(stones)[color]
        assert math.dist(actual, slot["xy"]) + fixed.table["stone_radius_mm"] < 45
    image, runtime, *_ = table_vision.prepare_front(fixed.render_front(), fixed.cfg)
    assert [(p["state"], p.get("color")) for p in fixed_vision.inspect_slots(image, runtime)] == [
        ("occupied", slot["color"]) for slot in slots
    ]
    models.activate("opencv")


@pytest.mark.skipif(
    not os.getenv("NEXARM_TEST_SEG_PACKAGE"), reason="Requires a synthetic R1 ONNX test package"
)
@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
def test_touching_pair_reobserved_after_manual_separation(rig, fixed, tmp_path):  # noqa: F811
    """A paused setup is changed only in the simulator. The brown delivery stays in place."""
    models = rig.task.segmenter.models
    model = models.import_model(Path(os.environ["NEXARM_TEST_SEG_PACKAGE"]).read_bytes())
    models.activate(model["id"])
    home = fixed.table["start_ticks"]
    assert rig.mgr.config_path.parent == tmp_path
    qt.save_sorting_config({"poses": {"home": home}}, rig.mgr.config_path)
    stones = [("green", [142, -173]), ("red", [188, -173]), ("brown", [220, -84])]
    _approve(rig, fixed, stones)
    first = _wait(rig)
    assert first["phase"] == "completed", first["message"]
    assert first["batch"]["can_resume"]
    assert [color for color, _, _ in fixed.releases] == ["brown"], first["batch"]
    body = {
        "resume_id": first["batch"]["id"],
        "colors": ["green", "red", "brown"],
        "confirmed": True,
        "calibration_id": first["calibration_id"],
    }
    assert rig.post("auto", **body).status_code == 409
    # Simulate a separate, already completed operator intervention. This is not an arm command.
    fixed.stones[1]["xy"][:] = [232, -162]
    fixed.q = list(home)
    rig.sim.step("POSE " + " ".join(map(str, fixed.q)))
    accepted = rig.post("auto", **body, confirmed_empty=True)
    assert accepted.status_code == 200, accepted.text[:300]
    final = _wait(rig)
    assert final["phase"] == "completed", final["message"]
    assert final["batch"]["id"] == first["batch"]["id"]
    assert all(item["state"] == "completed" for item in final["batch"]["items"]), final["batch"]
    assert sorted(color for color, _, _ in fixed.releases) == ["brown", "green", "red"]
    assert rig.post("auto", **body, confirmed_empty=True).status_code == 409
    models.activate("opencv")
