"""Audit the R1 competition trajectory at the simulated USB boundary, after quantisation."""

from __future__ import annotations

import json
import math
import os
import struct
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

from lerobot.motors.nexarm.nexarm import CMD_READ_POS, CMD_WRITE_POS, parse_frame
from studio.backend.bus_manager import BASE_RIGHT_MID_X_MM, ticks_to_urdf_joints
from studio.backend.color_planner import FPS
from studio.backend.photo_planner import mj
from studio.backend.photo_pose import MOTION_LIMITS
from studio.backend.table_geometry import tool_offset
from studio.backend.table_sim import TableSimulation
from studio.backend.wrist_servo import MAX_CORRECTIONS
from tests.robots import test_nexarm_v1 as v1
from tests.robots.test_nexarm_collision_only_mode import _configure_relaxed_sim
from tests.robots.test_nexarm_color_joint import Scene
from tests.robots.test_nexarm_contest_joint import _wait
from tests.robots.test_nexarm_fixed_joint import fixed, rig  # noqa: F401
from tests.robots.test_nexarm_folded_open import _standby
from tests.robots.test_nexarm_recovery_joint import _Capture

pytestmark = [pytest.mark.base, pytest.mark.parametrize("fixed", ["r1"], indirect=True)]

STONES = [("green", [164.0, -180.0]), ("red", [188.0, -140.0]), ("brown", [219.0, -95.0])]
LIFTS = {"移至预抓高度", "下降抓取", "提起核验", "下降至释放高度", "垂直撤离"}
HELD = {"提起核验", "搬运至 B 点", "下降至释放高度"}


def _trace(rig: Scene, fixed: TableSimulation, monkeypatch: pytest.MonkeyPatch) -> dict:  # noqa: F811
    """Log packets without consuming any of the controller's replies or advancing its clock."""
    stream, write, render = rig.mgr.sort_segment, rig.sim.write, fixed.render_wrist
    segments, feedback, exposures = [], [], []
    start = time.perf_counter()

    def elapsed() -> float:
        return round(time.perf_counter() - start, 5)

    def segment(frames: list[list[int]], guard: Callable, check: Callable) -> None:
        state = rig.task.state
        # A comparison run against the old planner can export its unconstrained
        # path before failing the mandatory leg checks below.
        legs = getattr(rig.task.planner, "last_legs", []) if state["step"] in ("接近玉石", "搬运至 B 点") else []
        record = dict(step=state["step"], color=state["color"], start=frames[0], legs=legs.copy(), goals=[])
        segments.append(record)
        stream(frames, guard, check)
        assert [goal["q"] for goal in record["goals"]] == frames[1:]

    def record_packet(packet: bytes) -> int:
        sent = write(packet)
        if packet[4] == CMD_WRITE_POS:
            q = list(struct.unpack("<6h", packet[5:-1]))
            segments[-1]["goals"].append(dict(q=q, actual=fixed.q.copy(), t=elapsed(), held=fixed.grasped))
        elif packet[4] == CMD_READ_POS:
            response = parse_frame(bytes(rig.sim.rx), strict=True)
            assert response and response[1] == CMD_READ_POS
            q = list(struct.unpack("<6h", response[2]))
            feedback.append(dict(q=q, t=elapsed()))
            assert q == fixed.q
        return sent

    def wrist() -> np.ndarray:
        exposures.append(dict(step=rig.task.state["step"], color=rig.task.state["color"], t=elapsed()))
        return render()

    monkeypatch.setattr(rig.mgr, "sort_segment", segment)
    monkeypatch.setattr(rig.sim, "write", record_packet)
    monkeypatch.setattr(fixed, "render_wrist", wrist)
    return dict(segments=segments, feedback=feedback, wrist=exposures)


class _Replay:
    """Independent MuJoCo FK, without rounding the tool path for Studio display."""

    def __init__(self, scene: TableSimulation) -> None:
        self.model = model = scene.planner.world.model
        self.data = mj.MjData(model)
        self.keys = [model.joint(i).name for i in range(model.njnt)]
        self.cal = scene.cal
        self.offset = np.array(tool_offset(scene.table))
        self.link = model.body("link5").id
        self.jaws = {}
        for jaw in ("left_jaw_link_0", "right_jaw_link_0"):
            g = model.geom(jaw).id
            mesh = model.geom_dataid[g]
            start = model.mesh_vertadr[mesh]
            self.jaws[g] = model.mesh_vert[start : start + model.mesh_vertnum[mesh]]
        self.surface = scene.table["corner"]["surface_z_mm"]

    def pose(self, q: list[int]) -> list[float]:
        joints = ticks_to_urdf_joints(q, self.cal)
        self.data.qpos[:] = [joints[k] for k in self.keys]
        mj.mj_fwdPosition(self.model, self.data)
        rotation = self.data.xmat[self.link].reshape(3, 3)
        xyz = 1000 * (self.data.xpos[self.link] + rotation @ self.offset) - [BASE_RIGHT_MID_X_MM, 0, 0]
        angle = math.degrees(math.acos(np.clip(-rotation[2, 0], -1.0, 1.0)))
        tips = [
            1000 * ((vertices @ self.data.geom_xmat[g, 6:]).min() + self.data.geom_xpos[g, 2]) - self.surface
            for g, vertices in self.jaws.items()
        ]
        return [*xyz, angle, *tips]


@pytest.mark.parametrize("count", [2, 3])
def test_vertical_commands_reach_each_bowl(
    rig: Scene, fixed: TableSimulation, monkeypatch: pytest.MonkeyPatch, count: int  # noqa: F811
) -> None:
    """The original CJ07 scene must stay upright after staging, including the second approach."""
    _standby(rig, fixed)
    _configure_relaxed_sim(fixed)
    fixed.set_stones(STONES[:count])
    saved = rig.post("calibrate", config=fixed.cfg, confirmed=True)
    assert saved.status_code == 200
    trace = _trace(rig, fixed, monkeypatch)
    start = time.perf_counter()
    response = rig.post(
        "auto", colors=[color for color, _ in STONES[:count]], confirmed=True,
        calibration_id=saved.json()["calibration_id"], allow_folded_open=True,
    )
    assert response.status_code == 200, response.text[:300]
    result = _wait(rig)
    if destination := os.getenv("NEXARM_VERTICAL_TRACE"):
        directory = Path(destination)
        directory.mkdir(exist_ok=True, parents=True)
        trace.update(duration=time.perf_counter() - start, releases=fixed.release_events, cfg=fixed.cfg)
        (directory / f"r1-{count}.json").write_text(json.dumps(trace, ensure_ascii=False), encoding="utf-8")
    assert result["phase"] == "completed", (result["message"], result["batch"])
    assert fixed.grasp_attempts == fixed.release_count == count
    assert [e["slot_id"] for e in fixed.release_events] == list(range(1, count + 1))
    assert all(
        e["detached"] and e["independent_contained"] and e["independent_rim_clearance_mm"] > 0
        for e in fixed.release_events
    )
    views = [view["step"] for view in trace["wrist"]]
    # One initial view, then a new view only after a real horizontal correction.
    # No exposure follows the last permitted correction.
    for color, _ in STONES[:count]:
        moves = [s for s in trace["segments"] if s["color"] == color and s["step"] == "夹爪视觉纠偏"]
        shots = [v for v in trace["wrist"] if v["color"] == color and v["step"] == "夹爪视觉纠偏"]
        assert len(moves) <= MAX_CORRECTIONS
        assert len(shots) == min(1 + len(moves), MAX_CORRECTIONS)
        for shot, move in zip(shots[1:], moves, strict=False):
            assert shot["t"] > move["goals"][-1]["t"]
    assert {"下降至观察高度", "近距复核", "下降抓取", "合爪前预检"}.isdisjoint(views)
    assert len(views) - views.count("夹爪视觉纠偏") <= count
    assert len(trace["feedback"]) > 0
    assert sum(len(s["goals"]) for s in trace["segments"]) == rig.sim.history.count(CMD_WRITE_POS)

    replay = _Replay(fixed)
    for color, _ in STONES[:count]:
        seen = set()
        holds = set()
        for segment in trace["segments"]:
            step = segment["step"]
            if segment["color"] != color or not segment["goals"]:
                continue
            seen.add(step)
            goals = segment["goals"]
            poses = np.array([replay.pose(segment["start"]), *(replay.pose(g["q"]) for g in goals)])
            assert poses[:, 4:].min() > MOTION_LIMITS["margin_mm"]
            if step in HELD:
                holds.update(g["q"][5] for g in goals)
                assert all(g["held"] and g["actual"][5] == fixed.contact_tick for g in goals)
            if step in LIFTS:
                assert np.linalg.norm(poses[:, :2] - poses[0, :2], axis=1).max() <= 1, step
                if step == "下降抓取":
                    assert poses[0, 2] == pytest.approx(45, abs=1)
                    assert poses[-1, 2] == pytest.approx(fixed.cfg["pick_z"], abs=1)
            elif step == "夹爪视觉纠偏":
                assert np.ptp(poses[:, 2]) <= 1, step
            elif step in ("接近玉石", "搬运至 B 点"):
                legs = segment["legs"]
                assert legs and any(leg["kind"] == "level" for leg in legs), step
                previous = 0
                for leg in legs:
                    assert previous == leg["start"]
                    previous = leg["end"]
                    path = poses[leg["start"] : previous + 1]
                    if leg["kind"] == "orient":
                        assert step == "接近玉石" and leg["start"] == 0
                        assert path[:, 2].min() >= fixed.cfg["transit_z"] - 1
                        continue
                    assert path[:, 3].max() <= 1, step
                    if leg["kind"] == "level":
                        assert np.ptp(path[:, 2]) <= 1, step
                    else:
                        assert leg["kind"] == "vertical"
                        assert np.linalg.norm(path[:, :2] - path[0, :2], axis=1).max() <= 1, step
                assert previous == len(poses) - 1
                continue
            elif step in ("合爪", "松爪"):
                assert all(g["q"][:5] == segment["start"][:5] for g in segment["goals"])
            else:
                continue
            assert poses[:, 3].max() <= 1, step
        assert seen >= LIFTS | {"接近玉石", "合爪", "搬运至 B 点", "松爪"}
        assert {"下降至观察高度", "近距复核"}.isdisjoint(seen)
        assert len(holds) == 1 and fixed.contact_tick < next(iter(holds)) == fixed.cfg["close_tick"]


@pytest.mark.parametrize(
    ("step", "stop_at"),
    [("接近玉石", 48), ("下降抓取", 27), ("搬运至 B 点", 22), ("下降至释放高度", 10), ("垂直撤离", 10)],
)
def test_pause_and_reanchor_from_measured_pose(
    rig: Scene, fixed: TableSimulation, monkeypatch: pytest.MonkeyPatch, step: str, stop_at: int  # noqa: F811
) -> None:
    """Freeze the cameras during a stroke, change the encoder, and inspect all post-resume writes."""
    _standby(rig, fixed)
    _configure_relaxed_sim(fixed)
    detour = step == "搬运至 B 点"
    if detour:
        # Force a two-leg traverse around a pillar between the stone and tray.
        fixed.table["obstacles"] = [[110.8, -186.75, 0, 120.8, -174.75, 150]]
        fixed.set_stones([("green", [185.3, -127.5])])
    else:
        fixed.set_stones(STONES[:1])
    saved = rig.post("calibrate", config=fixed.cfg, confirmed=True)
    assert saved.status_code == 200
    front, wrist = _Capture(lambda: rig.render(True)), _Capture(lambda: rig.render(False))
    sim = rig.sim
    write, publish = sim.write, rig.task.publish
    loaded = step in ("搬运至 B 点", "下降至释放高度")
    sent = []

    @contextmanager
    def acquire(idx: int) -> Iterator[_Capture]:
        yield {rig.hw.front_cam: front, rig.hw.wrist_cam: wrist}[idx]

    def interrupt(packet: bytes) -> int:
        count = write(packet)
        current = rig.task.state["step"]
        # Include the empty-jaw withdrawal after a low interruption.
        retreat = step == "下降抓取" and len(sent) >= stop_at and current == "空夹撤离"
        if packet[4] == CMD_WRITE_POS and (current == step or retreat):
            sent.append((list(struct.unpack("<6h", packet[5:-1])), len(sim.history) - 1))
            if len(sent) == stop_at:
                wrist.frozen = time.perf_counter() - 1
        return count

    def notice(**values) -> None:
        publish(**values)
        if wrist.frozen and "暂停" in str(values.get("message", "")):
            sim.paused.set()

    monkeypatch.setattr(rig, "acquire", acquire)
    monkeypatch.setattr(sim, "write", interrupt)
    monkeypatch.setattr(rig.task, "publish", notice)
    response = rig.post(
        "auto", colors=["green"], confirmed=True, allow_folded_open=True,
        calibration_id=saved.json()["calibration_id"],
    )
    assert response.status_code == 200
    early = _wait(rig, until_pause=True)
    assert early is None, early.get("message")
    if detour:
        assert [leg["kind"] for leg in rig.task.planner.last_legs] == ["level", "level"]
    assert sim.paused.is_set() and len(sent) == stop_at and fixed.grasped == loaded
    last, stopped = sent[-1]
    sim.step(v1.LEADER)
    measured = sim.step("STEP 0")["pos"]
    assert measured[:5] == last[:5]
    measured[0] += 10
    fixed.q = measured.copy()
    sim.step("POSE " + " ".join(map(str, measured)))
    restart = len(sim.history)
    front.resumed = wrist.resumed = time.perf_counter()
    wrist.frozen = 0.0
    result = _wait(rig)
    assert result["phase"] == "completed", result["message"]
    assert fixed.grasp_attempts == 1
    if step == "下降抓取":
        # The J1 shift puts the stone outside the open jaw. A low lateral
        # recovery would chase it between the fingers. Withdraw empty instead.
        item = result["batch"]["items"][0]
        assert item["state"] == "skipped" and item["delivery_status"] == "empty_grip"
        assert not fixed.release_count and not result["possible_load"]
    else:
        assert fixed.release_count == 1 and fixed.release_events[0]["independent_contained"]
    assert min(len(front.exposures), len(wrist.exposures)) >= 3
    resumed = sent[stop_at:]
    assert resumed and CMD_WRITE_POS not in sim.history[stopped + 1 : resumed[0][1]]
    assert CMD_READ_POS in sim.history[restart : resumed[0][1]]
    assert all(goal[5] == last[5] for goal, _ in resumed)
    commands = np.array([measured, *(goal for goal, _ in resumed)])
    assert np.abs(np.diff(commands[:, :5], axis=0)).max() <= math.ceil(MOTION_LIMITS["speed"] / FPS) + 1
    replay = _Replay(fixed)
    poses = np.array([replay.pose(q) for q in commands])
    assert poses[:, 4:].min() > MOTION_LIMITS["margin_mm"]
    if step == "下降抓取":
        assert poses[:, 3].max() <= 1
        assert poses[0, 2] < fixed.table["stone_height_mm"]
        assert poses[:, 2].min() == pytest.approx(fixed.cfg["pick_z"], abs=1)
        assert poses[-1, 2] == pytest.approx(fixed.cfg["transit_z"], abs=1)
        assert np.linalg.norm(poses[:, :2] - poses[0, :2], axis=1).max() <= 1
    elif detour:
        assert poses[:, 3].max() <= 1 and np.ptp(poses[:, 2]) <= 1
        # The resumed motion must itself avoid the pillar, not cut across the old corner.
        delta = poses[-1, :2] - poses[0, :2]
        normal = np.array([-delta[1], delta[0]]) / np.linalg.norm(delta)
        assert np.abs((poses[:, :2] - poses[0, :2]) @ normal).max() > 30
    elif step != "接近玉石":
        assert poses[:, 3].max() <= 1
        assert np.linalg.norm(poses[:, :2] - poses[0, :2], axis=1).max() <= 1
    else:
        assert poses[:, 2].min() >= fixed.cfg["transit_z"] - 1
        assert poses[-1, 3] <= 1
