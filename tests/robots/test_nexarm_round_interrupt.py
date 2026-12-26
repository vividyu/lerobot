"""Interrupt a numbered round at critical boundaries on the OEM simulator only."""

import os
import struct
from pathlib import Path

import cv2
import pytest

from lerobot.motors.nexarm.nexarm import CMD_READ_POS, CMD_WRITE_POS
from tests.robots import test_nexarm_v1 as v1
from tests.robots.test_nexarm_color_joint import PREFIX
from tests.robots.test_nexarm_contest_joint import STONES, _approve, _wait, fixed, rig  # noqa: F401

pytestmark = pytest.mark.base


def _interrupted(rig, scene, step, writes, *, recheck=False):  # noqa: F811
    """Check the worker has actually exited before examining final packet counts."""
    worker = rig.mgr._motion_thread
    worker.join(5)
    assert not worker.is_alive()
    result = rig.task.status()
    assert result["phase"] in {"error", "stopped"}, result["message"]
    assert result["step"] == step and not result["plan_id"]
    batch = result["batch"]
    assert batch["current"] is None
    assert [item["state"] for item in batch["items"]] == ["interrupted"] * 3
    assert [item["rechecks"] for item in batch["items"]] == [int(recheck), 0, 0]
    assert not scene.release_count and not scene.releases
    goals = [struct.unpack("<6h", data) for cmd, data in rig.sim.payloads if cmd == CMD_WRITE_POS]
    assert len(goals) == writes == rig.sim.history.count(CMD_WRITE_POS)
    assert result["possible_load"] is (not recheck)
    if not recheck:
        again = rig.post("auto", confirmed=True, colors=["green"], calibration_id=result["calibration_id"])
        assert again.status_code == 409
        assert ("急停" if rig.mgr.get_snapshot()["estop"] else "空爪") in again.json()["detail"]
        assert rig.sim.history.count(CMD_WRITE_POS) == writes
    if recheck:
        assert not goals and not scene.grasp_attempts
    else:
        assert scene.grasped and scene.grasp_attempts == 1
        assert goals[-1][5] == result["contact"]["hold"]
        assert scene.q[5] == scene.contact_tick
    return result


@pytest.mark.parametrize("step", ["试提核验", "轮末复查"])
def test_stop_during_observation_never_resumes_the_round(rig, fixed, monkeypatch, step):  # noqa: F811
    """Stop during trial-lift evidence or latch E-stop as a missing stone returns."""
    recheck = step == "轮末复查"
    render = rig.render
    sim = rig.sim

    def pause_frame(front):
        if front == recheck and rig.task.state["step"] == step and not sim.paused.is_set():
            if recheck:
                # All colours were absent on the first pass. Now the first
                # target really is available, so a resumed retry could move.
                fixed.set_stones([STONES[0]])
            frame = render(front)
            sim.paused.set()
            assert sim.resume.wait(5)
            return frame
        return render(front)

    monkeypatch.setattr(rig, "render", pause_frame)
    try:
        _approve(rig, fixed, [("blue", STONES[0][1])] if recheck else STONES)
        _wait(rig, until_pause=True)
        assert sim.paused.is_set(), rig.task.status()["message"]
        writes = sim.history.count(CMD_WRITE_POS)
        response = rig.api.post(v1.STOP) if recheck else rig.api.post(PREFIX + "/stop", json={})
        assert response.status_code == 200
        assert rig.task.cancel.is_set()
    finally:
        sim.resume.set()
    _interrupted(rig, fixed, step, writes, recheck=recheck)
    assert bool(rig.mgr.get_snapshot()["estop"]) == recheck


def test_loaded_transfer_loses_first_encoder_reply_after_writing(rig, fixed, monkeypatch):  # noqa: F811
    """Drop a genuine CMD 96 reply, leaving the initial pose read and the USB write intact."""
    step = "搬运至 B 点"
    sim = rig.sim
    write = sim.write
    transfer_writes = []
    lost = []

    def drop_reply(data):
        cmd = data[4]
        if rig.task.state["step"] == step:
            if cmd == CMD_WRITE_POS:
                transfer_writes.append(sim.history.count(CMD_WRITE_POS) + 1)
            elif cmd == CMD_READ_POS and transfer_writes and not lost:
                lost.append(sim.history.count(CMD_WRITE_POS))
                sim.drop = CMD_READ_POS
                try:
                    return write(data)
                finally:
                    sim.drop = None
        return write(data)

    monkeypatch.setattr(sim, "write", drop_reply)
    _approve(rig, fixed, STONES)
    _wait(rig)
    assert len(lost) == 1 and transfer_writes == lost
    _interrupted(rig, fixed, step, lost[0])
    assert rig.mgr.get_snapshot()["estop"]


def test_stale_second_wrist_exposure_blocks_first_release_and_remaining_colours(rig, fixed, monkeypatch):  # noqa: F811
    """One valid wrist exposure cannot substitute for the missing confirmation."""
    step = "松爪前复核"
    render = rig.render
    observations = []

    def stale_second_frame(front):
        image = render(front)
        if not front and rig.task.state["step"] == step:
            observations.append(rig.sim.history.count(CMD_WRITE_POS))
            if len(observations) == 2:
                # Scene.acquire returns this frame with a timestamp before the request.
                rig.fail = "stale"
        return image

    monkeypatch.setattr(rig, "render", stale_second_frame)
    _approve(rig, fixed, STONES)
    _wait(rig)
    assert len(observations) == 2 and observations[0] == observations[1]
    result = _interrupted(rig, fixed, step, observations[-1])
    assert "过期" in result["message"]


@pytest.mark.parametrize(
    "fixed, state, reason", [("corner", "occupied", "占用"), ("r1", "unknown", "空闲")], indirect=["fixed"]
)
def test_last_prewrite_occupancy_enters_recheck_without_moving(rig, fixed, monkeypatch, state, reason):  # noqa: F811
    from backend import color_task

    original = color_task.ColorCycle._review_target
    checks = []

    def occupy(cycle):
        checks.append(len(checks))
        if len(checks) % 3:
            return original(cycle)
        with monkeypatch.context() as patch:
            def busy(image, cfg):
                return [{"id": 1, "state": state, "xy": cfg["table"]["fixed_drop"]["xy"]}]

            patch.setattr(color_task.fixed_vision, "observed_slots", busy)
            return original(cycle)

    monkeypatch.setattr(color_task.ColorCycle, "_review_target", occupy)
    stones = [("green", [140.3, -80])] if fixed.table.get("board_model") == "u_r1" else STONES
    _approve(rig, fixed, stones, colors=["green"])
    result = _wait(rig)
    assert len(checks) == 6
    assert result["phase"] == "completed"
    item, = result["batch"]["items"]
    assert (item["state"], item["rechecks"]) == ("skipped", 1)
    assert reason in item["reason"]
    assert CMD_WRITE_POS not in rig.sim.history


def test_r1_requires_one_matching_number_and_position():
    from studio.backend import fixed_vision
    from studio.backend.table_config import fixed_template

    table = fixed_template("r1")["table"]
    active, other, _ = table["destinations"]
    table["fixed_drop"]["xy"] = active["xy"]
    empty = {**active, "state": "empty"}
    assert not fixed_vision.target_issue(table, [empty, {**other, "state": "unknown"}])
    for slots in ([], [empty, empty], [{**empty, "id": other["id"]}], [{**empty, "xy": other["xy"]}]):
        assert "空闲" in fixed_vision.target_issue(table, slots)


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
@pytest.mark.parametrize("phase", ["scan", "scan_yolo", "lift", "over_drop"])
def test_r1_requires_a_clear_target_until_transfer(rig, fixed, monkeypatch, phase):  # noqa: F811
    """A new obstruction at B while still over A must prevent any transfer."""
    from backend import fixed_vision, table_vision

    if phase == "scan_yolo":
        if not os.getenv("NEXARM_TEST_SEG_PACKAGE"):
            pytest.skip("Requires a synthetic R1 ONNX test package")
        models = rig.task.segmenter.models
        model = models.import_model(Path(os.environ["NEXARM_TEST_SEG_PACKAGE"]).read_bytes())
        models.activate(model["id"])

    prepare = table_vision.prepare_front
    covered = []

    def obscure(*args, **kwargs):
        image, cfg, board, quality = prepare(*args, **kwargs)
        step = rig.task.state["step"]
        if (
            phase in ("scan", "scan_yolo")
            or phase == "lift" and step == "提起核验" and fixed.grasped
            or phase == "over_drop" and step in ("搬运至 B 点", "释放前缓降", "下降至释放高度", "松爪前复核")
        ):
            x, y = map(round, cfg["place"][4][:2])
            cv2.rectangle(image, (x - 9, y - 43), (x + 9, y + 8), (30, 30, 30), -1)
            assert fixed_vision.observed_slots(image, cfg)[0]["state"] == "unknown"
            covered.append(rig.sim.history.count(CMD_WRITE_POS))
        return image, cfg, board, quality

    monkeypatch.setattr(table_vision, "prepare_front", obscure)
    _approve(rig, fixed, [("green", [140.3, -80])], colors=["green"])
    result = _wait(rig)
    assert covered, result["message"]
    item, = result["batch"]["items"]
    if phase == "over_drop":
        assert item["state"] == "completed", result["message"]
        assert fixed.release_count == 1 and result["verification"]["cleared"]
    elif phase == "lift":
        assert result["phase"] == "error" and result["possible_load"]
        assert "空闲" in result["message"] and item["state"] == "interrupted"
        assert not fixed.release_count and rig.sim.history.count(CMD_WRITE_POS) == covered[0]
    else:
        assert (item["state"], item["rechecks"]) == ("skipped", 1)
        assert "空闲" in item["reason"] and CMD_WRITE_POS not in rig.sim.history
