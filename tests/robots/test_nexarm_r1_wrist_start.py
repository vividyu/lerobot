"""R1 startup checks the live stream before the wrist can see the pickup area."""

from __future__ import annotations

import numpy as np
import pytest

from lerobot.motors.nexarm.nexarm import CMD_WRITE_POS
from studio.backend import table_vision
from studio.backend.table_config import fixed_template
from studio.backend.table_sim import TableSimulation
from tests.robots.test_nexarm_contest_joint import _approve, _wait
from tests.robots.test_nexarm_fixed_joint import fixed, rig  # noqa: F401

pytestmark = pytest.mark.base


def _room_view(sim: TableSimulation) -> np.ndarray:
    # At high standby the calibrated reference fell on a dark edge of the room.
    raw = sim.render_wrist()
    x, y, width, height = sim.table["profiles"]["wrist_pick"]["gray_roi"]
    raw[y : y + height, x : x + width] = (4, 0, 6)
    return raw


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
def test_parked_view_is_never_used_for_alignment_or_lighting(rig, fixed, monkeypatch) -> None:  # noqa: F811
    raw = _room_view(fixed)
    with pytest.raises(ValueError, match="光照不足"):
        table_vision.prepare_wrist(raw, fixed.cfg, "wrist_pick")
    render = fixed.render_wrist
    stages: list[str] = []

    def expose() -> np.ndarray:
        if CMD_WRITE_POS not in rig.sim.history:
            stages.append("待命")
            return raw
        stages.append(fixed.result["step"])
        return render()

    monkeypatch.setattr(fixed, "render_wrist", expose)
    _approve(rig, fixed, [("green", [219.4, -96.8])], colors=["green"])
    result = _wait(rig)
    assert result["phase"] == "completed", result["message"]
    assert stages[:2] == ["待命", "夹爪视觉纠偏"] and stages.count("夹爪视觉纠偏") == 1
    assert {"下降至观察高度", "近距复核", "下降抓取"}.isdisjoint(stages)
    assert fixed.grasp_attempts == fixed.release_count == 1


def test_reference_still_required_at_pickup_before_descent() -> None:
    sim = TableSimulation(fixed_template("r1"))
    sim.wrist.render = lambda: _room_view(sim)
    result = sim.run()
    assert result["phase"] == "error" and "光照不足" in result["message"]
    assert result["step"] == "夹爪视觉纠偏" and sim.writes > 0
    assert not sim.grasp_attempts and not sim.release_count


@pytest.mark.parametrize("fault", ["missing", "size", "dtype", "solid", "stale", "stopped"])
def test_invalid_wrist_feed_still_blocks_every_write(fault: str) -> None:
    sim = TableSimulation(fixed_template("r1"))
    if fault == "missing":
        sim.wrist.render = lambda: None
    elif fault == "size":
        sim.wrist.render = lambda: sim.render_wrist()[:240]
    elif fault == "dtype":
        sim.wrist.render = lambda: sim.render_wrist().astype(np.float32)
    elif fault == "solid":
        sim.wrist.render = lambda: np.full((480, 640, 3), (4, 0, 6), dtype=np.uint8)
    elif fault == "stale":
        sim.wrist.next_frame = lambda after: (after, sim.render_wrist())
    else:
        sim.wrist.stopped.set()
    result = sim.run()
    assert result["phase"] == "error" and "画面" in result["message"], result["message"]
    assert not sim.writes
