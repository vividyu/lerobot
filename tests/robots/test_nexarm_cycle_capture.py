"""Training samples must not change visual, simulated servo or recovery decisions."""

import numpy as np
import pytest

from studio.backend import table_sim
from studio.backend.color_task import fresh_front
from studio.backend.table_config import template

pytestmark = pytest.mark.base


def _rehearsal(monkeypatch, *, scenario="normal", cache=False, fault="", sink_error=False, enabled=True):
    """Observe real cycle call sites with independent image and feedback generators."""
    sim = table_sim.TableSimulation(template("r1"), scenario=scenario)
    cycle = table_sim.ColorCycle
    counts = {"front": 0, "wrist": 0}
    latest, events, writes = {}, [], []
    cached = np.full((480, 640, 3), 73, np.uint8)

    def observe(camera, render):
        def take():
            counts[camera] += 1
            raw = render()
            if fault == camera:
                if camera == "front" and hasattr(sim, "planner"):
                    raw.fill(counts[camera])
                if camera == "wrist" and sim.result["step"] == "夹爪视觉纠偏":
                    x, y, w, h = sim.table["profiles"]["wrist_pick"]["gray_roi"]
                    raw[y : y + h, x : x + w] = (4, 0, 6)
            if fault == "missing" and camera == "wrist" and sim.result["step"] == "夹爪视觉纠偏":
                raw[(raw == sim.paint).all(axis=2)] = 175
            latest[camera] = raw
            return raw

        return take

    sim.front.render = observe("front", sim.render_front)
    sim.wrist.render = observe("wrist", sim.render_wrist)
    if cache:
        sim.front.latest_before = lambda now, **_: (now, cached)

    def capture(event, camera, raw, **meta):
        expected = cached if cache and event == "after_pick" else latest[camera]
        events.append(
            {
                "event": event,
                "camera": camera,
                "writes": sim.writes,
                "original": np.array_equal(expected, raw),
                "released": sim.release_count,
                "verified": bool((sim.result.get("verification") or {}).get("cleared")),
                **meta,
            }
        )
        if sink_error:
            raw.fill(0)
            if "board" in meta:
                meta["board"].clear()
            raise RuntimeError("模拟留样队列故障")

    def make_cycle(*args, **kwargs):
        return cycle(*args, **kwargs, capture=capture if enabled else None)

    actuate = sim.sort_segment

    def move(frames, guard, feedback):
        if fault == "transfer" and sim.result["step"] == "搬运至 B 点":
            writes.append(sim.writes)
            raise RuntimeError("模拟搬运时通信中断")
        actuate(frames, guard, feedback)

    sim.sort_segment = move
    with monkeypatch.context() as patch:
        patch.setattr(table_sim, "ColorCycle", make_cycle)
        sim.run()
    return sim, counts, events, writes


@pytest.mark.parametrize("scenario,cache", [("normal", True), ("miss_once", False)])
def test_cycle_captures_only_raw_images_at_stable_boundaries(monkeypatch, scenario, cache):
    sim, _, events, _ = _rehearsal(monkeypatch, scenario=scenario, cache=cache)
    assert sim.result["phase"] == "completed", sim.result["message"]
    attempts = 2 if scenario == "miss_once" else 1
    assert [(e["event"], e["camera"]) for e in events] == [
        ("before_pick", "front"),
        ("wrist", "wrist"),
    ] * attempts + [("after_pick", "front")]
    assert all(e["original"] for e in events)
    assert events[0]["writes"] == 0
    assert all("ids" in e["board"] for e in events if e["event"] == "before_pick")
    assert all("board" not in e for e in events if e["camera"] == "wrist")
    if attempts == 2:
        assert events[2]["step"] == "重新观察 A 点" and events[2]["writes"] > 0
    last = events[-1]
    assert last["verified"] and last["released"] == 1
    if cache:
        assert "board" not in last and last["step"] == "复核落点"
    else:
        # R1 does not acquire another registered front image after opening.
        assert last["step"] == "松爪前复核" and "ids" in last["board"]


def test_front_observer_cannot_cancel_a_burst_or_request_additional_frames():
    sim = table_sim.TableSimulation(template("r1"))
    frames, guards = [], []

    def reject(frame):
        frames.append(frame)
        raise OSError("模拟缓存不可用")

    sample = fresh_front(sim.front, sim.cfg, lambda: guards.append(True), on_frame=reject)
    assert len(frames) == sample.total and sample.frame is frames[-1]
    assert len(guards) == 2 * sample.total


def test_capture_failure_cannot_mutate_evidence_or_change_frame_and_motion_counts(monkeypatch):
    baseline, normal, _, _ = _rehearsal(monkeypatch, enabled=False)
    sim, counts, events, _ = _rehearsal(monkeypatch, sink_error=True)
    assert len(events) == 3 and sim.result["phase"] == "completed", sim.result["message"]
    assert counts == normal and sim.result["simulation"] == baseline.result["simulation"]
    assert sim.result["verification"] == baseline.result["verification"]


def test_missing_wrist_target_keeps_raw_exposure_and_global_pick(monkeypatch):
    sim, _, events, _ = _rehearsal(monkeypatch, fault="missing")
    assert sim.result["phase"] == "completed" and sim.release_count == sim.grasp_attempts == 1
    assert [e["event"] for e in events] == ["before_pick", "wrist", "after_pick"]
    assert events[1]["original"] and events[1]["camera"] == "wrist"


@pytest.mark.parametrize("camera", ["front", "wrist"])
def test_rejected_capture_keeps_the_actual_failed_raw_frame(monkeypatch, camera):
    sim, _, events, _ = _rehearsal(monkeypatch, fault=camera)
    assert sim.result["phase"] == "error"
    failures = [e for e in events if e["event"] == "failure"]
    assert failures[0]["camera"] == camera and failures[0]["original"]
    assert failures[0]["reason"] in sim.result["message"]
    if camera == "front":
        assert "board" not in failures[0] and not sim.writes
    else:
        assert failures[0]["step"] == "夹爪视觉纠偏"
    assert not any(e["event"] == "after_pick" for e in events)
    assert not sim.grasp_attempts and not sim.release_count


def test_transport_fault_preserves_the_original_error_and_never_resumes(monkeypatch):
    sim, _, events, writes = _rehearsal(monkeypatch, fault="transfer", sink_error=True)
    assert sim.result["phase"] == "error" and "模拟搬运时通信中断" in sim.result["message"]
    assert sim.grasped and not sim.release_count and writes == [sim.writes]
    failures = [e for e in events if e["event"] == "failure"]
    assert {e["camera"] for e in failures} == {"front", "wrist"}
    assert all(e["original"] and e["step"] == "搬运至 B 点" for e in failures)
    assert not any(e["event"] == "after_pick" for e in events)


def test_segmentation_failure_captures_the_matched_board_before_motion(monkeypatch):
    registrations = []

    def reject_model(segmenter, sample, image, cfg, board, quality):
        registrations.append(board)
        if len(registrations) > 1:  # The first belongs to the simulator's independent initial scan.
            raise RuntimeError("模拟推理失败")

    monkeypatch.setattr(table_sim.seg_perception, "apply", reject_model)
    sim, _, events, _ = _rehearsal(monkeypatch)
    assert not sim.writes and sim.result["phase"] == "error"
    front = events[0]
    assert (front["event"], front["camera"], front["reason"]) == ("failure", "front", "模拟推理失败")
    assert front["original"] and front["board"] == registrations[-1]
