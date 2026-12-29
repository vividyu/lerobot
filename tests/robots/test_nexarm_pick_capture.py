"""Offline joint acceptance tests J1–J6: Studio -> simulated periodic leader + C++ OEM follower simulator -> rolling chunks -> PyAV -> LeRobot."""

from __future__ import annotations

import json
import struct
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest
from filelock import FileLock
from lerobot.datasets import LeRobotDataset

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "studio")]
from backend import pick_capture, pick_recording, server, vision  # noqa: E402
from backend.bus_manager import NexArmBusManager, map_leader_to_follower  # noqa: E402
from backend.pick_capture import CausalSampler  # noqa: E402
from backend.pick_dataset import RECORD_SHAPE  # noqa: E402
from backend.pick_recording import SegmentReader, SegmentWriter  # noqa: E402
from tests.robots import test_nexarm_v1 as v1  # noqa: E402
from tests.robots.test_nexarm_studio_backend import _FakeBus  # noqa: E402

pytestmark = pytest.mark.dataset
REPO = "local/jade_pick_place_v1"
START = "/api/pick/start"
SEGMENT = "/api/pick/segment"
STATUS = "/api/pick/status"
STOP = "/api/pick/stop"
EXPORT = "/api/pick/export"


def _patterned_bgr(role: str, count: int) -> np.ndarray:
    """Textured, corner-marked, role-distinct 640x480 BGR frame with moving target."""
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    # Front is red-dominant (BGR: low B, high R); wrist is blue-dominant (BGR: high B, low R).
    img[:, :] = (20, (count * 5) % 120 + 20, 225) if role == "front" else (225, (count * 5) % 120 + 20, 20)
    img[:48, :64] = (0, 0, 250)  # TL red
    img[:48, -64:] = (0, 250, 0)  # TR green
    img[-48:, :64] = (250, 0, 0)  # BL blue
    img[-48:, -64:] = (0, 250, 250)  # BR yellow
    mx = 100 + (count * 17) % 400
    my = 120 + (count * 11) % 200
    img[my : my + 36, mx : mx + 36] = (240, 240, 240)
    return img


class Leader(_FakeBus):
    """Bounded periodic reciprocating leader trajectory with reversals and gripper open/close cycles."""

    def __init__(self):
        super().__init__("LEADER", is_leader=True)
        self.releases = 0
        self.samples = 0
        self.read_log: list[tuple[float, list[int]]] = []
        self.positions = [978, 952, 1160, 2013, 2120, 1989]

    def reset_trajectory(self):
        self.samples = 0
        self.read_log.clear()
        self.positions = [978, 952, 1160, 2013, 2120, 1989]

    def set_torque(self, enable):
        assert enable is False
        self.releases += 1
        super().set_torque(enable)

    def read_positions(self, retries=1):
        self.samples += 1
        phase = self.samples % 120
        tri = phase if phase <= 60 else (120 - phase)  # 0..60..0 bounded reversal
        g_phase = self.samples % 80
        g_tri = g_phase if g_phase <= 40 else (80 - g_phase)  # 0..40..0 gripper cycle
        self.positions = [
            978 + tri,
            952 + tri,
            1160 + 2 * tri,
            2013 + (tri // 2),
            2120,
            1989 - g_tri,
        ]
        res = super().read_positions(retries)
        if res is not None:
            self.read_log.append((time.perf_counter(), list(res)))
        return res


class SyntheticCamera:
    def __init__(self, index, _backend, *, interval_s: float | None = None, fail_open: bool = False):
        self.index = index
        self.role = "front" if index == 1 else "wrist"
        self.interval_s = interval_s if interval_s is not None else (1.0 / 30.0)
        self.fail_open = fail_open
        self.released = False
        self.stalled = False
        self.count = 0
        self._base_cache = [_patterned_bgr(self.role, k) for k in range(32)]

    def isOpened(self):
        return not self.fail_open

    def set(self, *_):
        return True

    def get(self, *_):
        return 0.0

    def grab(self):
        return not self.released

    def retrieve(self):
        time.sleep(self.interval_s)
        self.count += 1
        if self.stalled:
            return False, None
        return True, self._base_cache[self.count % len(self._base_cache)]

    def release(self):
        self.released = True


@pytest.fixture
def pair(monkeypatch, tmp_path):
    with paired_studio(monkeypatch, tmp_path) as rig:
        yield rig


@contextmanager
def paired_studio(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, fast: bool = False
) -> Iterator[SimpleNamespace]:
    """Isolate the gateway from the local .env and from physical camera enumeration."""
    if not v1.OEM_SIM.is_file():
        pytest.fail(f"OEM-compatible C++ follower simulator missing: {v1.OEM_SIM}")
    monkeypatch.setenv("NEXARM_TEACH_FAST_MODE", "true" if fast else "false")
    monkeypatch.setattr(vision, "_camera_paths", lambda: {1: "mockFront", 2: "mockWrist"}, raising=False)
    cameras: dict[int, SyntheticCamera] = {}
    cam_config: dict[int, dict] = {}
    hw = SimpleNamespace(front_cam="1", wrist_cam="2", follower_port="SIM", leader_port="LEADER", fps="30")

    def camera(index, backend):
        opts = cam_config.get(index, {})
        cameras[index] = SyntheticCamera(index, backend, **opts)
        return cameras[index]

    monkeypatch.setattr(vision.cv2, "VideoCapture", camera)
    monkeypatch.setattr(server.launcher_core, "HF_LEROBOT_CACHE", tmp_path / "datasets")
    monkeypatch.setattr(server.launcher_core, "read_nexarm_yaml", lambda *_: hw)
    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "torch"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")
    with v1.controller(v1.OEM_SIM) as sim, v1.gateway(tmp_path, monkeypatch, sim) as rig:
        api, mgr, _ = rig
        v1.oem_unlock(rig)
        assert v1.control(api, mgr, "pc").status_code == 200
        leader = Leader()

        def factory(port, **kwargs):
            assert port == "LEADER"
            return leader

        mgr._bus_factory = factory
        page = mgr.open_page(v1.PAGE)

        def identity():
            snap = mgr.get_snapshot(page)
            return {"session": snap["firmware"]["session"], "page_id": v1.PAGE, "pulse_token": snap["pulse_token"]}

        assert v1.page_power(api, identity()).status_code == 200
        NexArmBusManager.start_background_poll(mgr)
        headers = lambda: {"X-NexArm-Page": v1.PAGE, "X-NexArm-Session": str(v1.session(mgr))}

        # Record timestamped CMD 97 stream without touching FastAPI app state from the serial thread.
        cmd97_events: list[tuple[float, tuple[int, ...], str]] = []
        phase_ref = {"phase": "idle"}
        orig_sim_write = sim.write

        def tracked_write(data):
            if len(data) >= 18 and data[4] == 97:
                cmd97_events.append((time.perf_counter(), struct.unpack("<6h", data[5:17]), phase_ref["phase"]))
            return orig_sim_write(data)

        sim.write = tracked_write

        def pulse():
            if not mgr.get_snapshot()["estop"]:
                ident = identity()
                mgr.follower_pulse(session=ident["session"], page_id=ident["page_id"], token=ident["pulse_token"])

        def start(**overrides):
            phase_ref["phase"] = "preparing"
            settings = {"fast_mode": True} if fast else {"repo_id": REPO, "fps": 10, "task": "夹起白玉并放到垫上"}
            body = {**identity(), "confirmed": True, **settings}
            return api.post(START, json={**body, **overrides}, headers=headers())

        def segment(rid=None, seg_id=None, request_id=None):
            st = api.get(STATUS).json()
            phase_ref["phase"] = st["phase"]
            ident = identity()
            body = {
                "recording_id": rid or st["recording_id"],
                "segment_id": seg_id or st["segment_id"],
                "request_id": request_id or uuid4().hex,
                "session": ident["session"],
                "page_id": ident["page_id"],
            }
            return api.post(SEGMENT, json=body, headers=headers())

        def wait(*phases, minimum=0, timeout=25, allow_error=False):
            end = time.perf_counter() + timeout
            while time.perf_counter() < end:
                status = api.get(STATUS).json()
                phase_ref["phase"] = status["phase"]
                if status["phase"] in phases and status["frames"] >= minimum:
                    return status
                if not allow_error and "error" not in phases:
                    assert status["phase"] != "error", f"error={status.get('error')!r} msg={status.get('message')!r}"
                pulse()
                time.sleep(0.03)
            pytest.fail(f"waiting for {phases} (min={minimum}): {api.get(STATUS).json()}")

        def stop(save=True, rid=None, seg_id="__auto__"):
            st = api.get(STATUS).json()
            body = {"recording_id": rid or st["recording_id"], "save": save}
            if seg_id == "__auto__":
                if st.get("segment_id"):
                    body["segment_id"] = st["segment_id"]
            elif seg_id is not None:
                body["segment_id"] = seg_id
            return api.post(STOP, json=body)

        def export(segment_id=None):
            return api.post(EXPORT, json={"segment_id": segment_id}, headers=headers())

        def wait_seals(timeout=15):
            end = time.perf_counter() + timeout
            while time.perf_counter() < end:
                st = api.get(STATUS).json()
                if st["saving_segments"] == 0 and not st["exporting"]:
                    return st
                pulse()
                time.sleep(0.03)
            pytest.fail(f"seals/exports did not finish: {api.get(STATUS).json()}")

        yield SimpleNamespace(
            api=api, mgr=mgr, sim=sim, leader=leader, cameras=cameras, cam_config=cam_config,
            hw=hw, headers=headers, identity=identity, root=tmp_path / "datasets" / REPO,
            base=tmp_path / "datasets", start=start, segment=segment, stop=stop, export=export,
            wait=wait, wait_seals=wait_seals, pulse=pulse, cmd97_events=cmd97_events,
        )


def test_pick_joint_teleoperation_to_real_dataset(pair, monkeypatch):
    p = pair
    assert p.start().status_code == 200
    p.wait("recording", minimum=1)
    assert p.start().status_code == 409
    assert p.stop(False, "1" * 32).status_code == 409
    assert p.api.post("/api/jobs/start", json={"kind": "train"}, headers=p.headers()).status_code == 409
    assert p.api.post("/api/motion/gripper", json={"action": "open"}, headers=p.headers()).status_code == 409
    assert p.api.post("/api/trajectories/record/stop").status_code == 409
    p.wait("recording", minimum=12)
    assert p.stop().status_code == 200
    status = p.wait("saved", timeout=40)
    assert status["frames"] == status["total_frames"] >= 12
    assert status["episodes"] == 1 and status["max_skew_ms"] < 100
    assert status["record_shape"] == list(RECORD_SHAPE)
    assert all(c.released for c in p.cameras.values())
    assert not p.leader.connected and p.leader.releases == 1
    assert p.sim.history.count(98) == 1 and 0xE4 not in p.sim.history and 0xE5 in p.sim.history
    goals = [struct.unpack("<6h", data) for cmd, data in p.sim.payloads if cmd == 97]
    assert len(goals) > status["frames"] * 2

    ds = LeRobotDataset(REPO, root=p.root, video_backend="pyav")
    assert ds.num_frames == status["frames"] and ds.fps == 10
    stamps = [json.loads(row) for row in (p.root / "timing/episode-000000.jsonl").read_text().splitlines()]
    assert len(stamps) == len(ds)
    for i in range(len(ds)):
        s = stamps[i]
        assert max(s["front_time"], s["wrist_time"]) <= s["state_time"] <= s["action_time"]
        assert s["action_time"] - min(s["front_time"], s["wrist_time"]) <= 0.1 + 1e-9
        frame = ds[i]
        front, wrist = (frame["observation.images." + cam] for cam in ("front", "wrist"))
        assert tuple(front.shape) == (3, 240, 320) and tuple(wrist.shape) == (3, 240, 320)
        assert front[0].mean() > front[2].mean() and wrist[0].mean() < wrist[2].mean()
        action = tuple(int(v) for v in frame["action"].tolist())
        state = tuple(int(v) for v in frame["observation.state"].tolist())
        assert action in goals and state != action

    datasets = p.api.get("/api/health").json()["datasets"]
    assert any(
        row["repo_id"] == REPO and row["pick_fps"] == 10 and row["pick_task"] == status["task"]
        and row.get("pick_shape") == [240, 320, 3]
        for row in datasets
    )
    monkeypatch.setattr(server.ExternalJobManager, "start", lambda self, kind, cmd: {"cmd": cmd})
    params = {"repo_id": REPO, "policy": "act", "pick_fps": 10}
    res = p.api.post("/api/jobs/start", json={"kind": "train", "params": params}, headers=p.headers())
    assert res.status_code == 200, res.text
    assert {
        "--policy.chunk_size=20", "--policy.n_action_steps=1", "--dataset.video_backend=pyav",
        "--num_workers=0", "--policy.pretrained_backbone_weights=null", f"--dataset.root={p.root}",
    } <= set(res.json()["cmd"])


def test_pick_requires_session_and_explicit_confirmation(pair):
    p = pair
    assert p.start(confirmed=False).status_code == 409
    assert p.start(repo_id="../outside").status_code == 422
    assert p.start(fps=12).status_code == 409
    assert p.start(page_id="b" * 32).status_code == 409
    assert p.start(session=0).status_code == 409
    assert p.start(pulse_token="expired").status_code == 409
    p.hw.wrist_cam = p.hw.front_cam
    assert p.start().status_code == 409
    assert not p.cameras and p.leader.releases == 0 and 97 not in p.sim.history


def test_camera_unavailable_precedes_leader_release_and_slow_camera_degrades_not_aborts(pair):
    p = pair
    # 1. Broken/unopenable wrist camera at start fails BEFORE leader torque release and offers follow_only!
    p.cam_config[2] = {"fail_open": True}
    assert p.start().status_code == 200
    st_err = p.wait("error")
    assert st_err["can_follow_only"] is True
    assert p.leader.releases == 0 and 97 not in p.sim.history
    assert not p.root.exists()

    # 2. Slow camera (22 Hz wrist while requesting 30 Hz) MUST NOT kill following — degrades gracefully!
    p.cam_config[2] = {"interval_s": 0.045}
    assert p.start(fps=30).status_code == 200
    p.wait("recording", minimum=3, timeout=15)
    assert p.leader.releases == 1
    assert p.stop(False).status_code == 200
    p.wait("discarded")


def test_camera_at_one_hz_blocks_teaching_before_leader_release(pair):
    p = pair
    assert p.api.get(STATUS).json()["streams"] == {}
    assert not p.cameras
    p.cam_config[1] = {"interval_s": 1.0}
    assert p.start(fps=10).status_code == 200
    st = p.wait("error")
    assert st["can_follow_only"] and "全局摄像头实测仅" in st["error"]
    assert p.leader.releases == 0 and not p.cmd97_events and not p.root.exists()


def test_cancel_during_alignment_never_resumes(pair, monkeypatch):
    seen = []
    write = pair.mgr._follower_bus.write_positions

    def capture(goal):
        write(goal)
        seen.append(goal)

    monkeypatch.setattr(pair.mgr._follower_bus, "write_positions", capture)
    assert pair.start().status_code == 200
    deadline = time.perf_counter() + 3
    while not seen and time.perf_counter() < deadline:
        pair.wait("preparing")
        time.sleep(0.01)
    assert seen
    assert pair.stop(False).status_code == 200
    count = len(seen)
    pair.wait("discarded")
    assert len(seen) == count and not pair.root.exists()


def test_j1_follow_only_vs_record_vs_record_and_save_equivalence(pair):
    """J1: Follow-only, normal record, and record+segment-save all faithfully track periodic leader reversals."""
    p = pair
    results = {}
    for mode in ("follow_only", "record", "record_save"):
        p.leader.reset_trajectory()
        p.cmd97_events.clear()
        assert p.start(follow_only=(mode == "follow_only"), repo_id=f"local/j1_{mode}_v1").status_code == 200
        p.wait("recording")
        t_start = time.perf_counter()
        cut_done = False
        # Run 2.6 s (>1 full 120-sample reversal cycle + gripper open/close cycle)
        while time.perf_counter() - t_start < 2.6:
            p.pulse()
            if mode == "record_save" and not cut_done and time.perf_counter() - t_start >= 1.3:
                res = p.segment()
                assert res.status_code == 200, res.text
                cut_done = True
            time.sleep(0.03)
        st_rec = p.api.get(STATUS).json()
        assert st_rec["follow_state"] == "following"
        assert p.stop(mode != "follow_only").status_code == 200
        p.wait("saved" if mode != "follow_only" else "discarded", timeout=40)
        p.wait_seals()

        steady = [g for _, g, ph in p.cmd97_events if ph == "recording"]
        assert len(steady) >= 80, (mode, len(steady))
        # Verify genuine trajectory reversals (not stuck repeating one old target!) on J3 & gripper J6.
        j3 = [g[2] for g in steady]
        j6 = [g[5] for g in steady]
        assert max(j3) - min(j3) >= 80, (mode, min(j3), max(j3))
        assert max(j6) - min(j6) >= 80, (mode, min(j6), max(j6))
        # Check directional reversal happened (goes up then comes back down).
        peak_i = j3.index(max(j3))
        assert 0 < peak_i < len(j3) - 1 and j3[-1] != max(j3) or min(j3[peak_i:]) < max(j3) - 10
        # Verify every CMD 97 lies within mapped leader envelope (using same mapping rule).
        mapped_j2 = [map_leader_to_follower(pos)[1] for _, pos in p.leader.read_log]
        assert min(mapped_j2) - 40 <= min(g[1] for g in steady)
        assert max(g[1] for g in steady) <= max(mapped_j2) + 40
        results[mode] = len(steady)

        if mode == "record_save":
            st = p.api.get(STATUS).json()
            committed = [s for s in st["segments"] if s["repo_id"] == "local/j1_record_save_v1"]
            assert len(committed) == 2
            for seg in committed:
                reader = SegmentReader(Path(seg["root"]))
                assert len(reader) >= 8
                for f in reader:
                    assert tuple(f.action) in steady and f.state != f.action

    # Record & record+save keep >= 85% of follow-only command count under CI variance.
    assert results["record"] >= results["follow_only"] * 0.85
    assert results["record_save"] >= results["follow_only"] * 0.85


def test_j2_fault_isolation_window89_outages_sampler_error_and_blocked_disk(pair, monkeypatch):
    """J2: Camera outages, sampler exception, and 5s blocked writer produce ZERO follow stops or re-aligns."""
    p = pair
    assert p.start(repo_id="local/j2_faults_v1").status_code == 200
    p.wait("recording", minimum=5)
    fw_session_0 = v1.session(p.mgr)
    releases_0 = p.leader.releases
    torque_98_0 = p.sim.history.count(98)

    def assert_following_moves(label: str, duration_s: float) -> None:
        start_idx = len(p.cmd97_events)
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < duration_s:
            p.pulse()
            st = p.api.get(STATUS).json()
            assert st["follow_state"] == "following", (label, st)
            assert not p.mgr.get_snapshot()["estop"], label
            time.sleep(0.03)
        window = [g for _, g, _ in p.cmd97_events[start_idx:]]
        assert len(window) >= max(5, int(duration_s * 30)), (label, len(window))
        assert len(set(window)) >= 3, (label, "follower stopped tracking new leader inputs!")

    # Fault 1: 180 ms wrist outage (Window-89 analog) -> follow continues unaffected
    p.cameras[2].stalled = True
    assert_following_moves("wrist_gap_180ms", 0.22)
    p.cameras[2].stalled = False
    assert_following_moves("wrist_recovered", 0.35)

    # Fault 2: Dual-camera outage -> follow continues, degrades record_state, then recovers
    p.cameras[1].stalled = True
    p.cameras[2].stalled = True
    assert_following_moves("dual_outage", 0.45)
    p.cameras[1].stalled = False
    p.cameras[2].stalled = False
    assert_following_moves("dual_recovered", 0.45)

    # Fault 3: Injected exception inside CausalSampler.observe -> follow continues, capture thread survives!
    orig_observe = CausalSampler.observe
    fail_once = {"n": 3}

    def flaky_observe(self_s, rec):
        if fail_once["n"] > 0:
            fail_once["n"] -= 1
            raise RuntimeError("injected sampler failure")
        return orig_observe(self_s, rec)

    monkeypatch.setattr(CausalSampler, "observe", flaky_observe)
    assert_following_moves("sampler_exc", 0.35)
    monkeypatch.setattr(CausalSampler, "observe", orig_observe)

    # Fault 4: 5-second blocked disk write in SegmentWriter.append_pair -> control loop MUST keep moving!
    orig_append = SegmentWriter.append_pair
    blocked_once = {"done": False}
    unblock = threading.Event()

    def slow_append(self_w, **kwargs):
        if not blocked_once["done"]:
            blocked_once["done"] = True
            unblock.wait(timeout=5.0)
        return orig_append(self_w, **kwargs)

    monkeypatch.setattr(SegmentWriter, "append_pair", slow_append)
    # Wait ~1.5s while writer is completely blocked (simulating 5s disk stall; release right after checking!)
    assert_following_moves("disk_blocked", 1.5)
    unblock.set()
    monkeypatch.setattr(SegmentWriter, "append_pair", orig_append)
    frames_before_recovery = p.api.get(STATUS).json()["frames"]
    assert_following_moves("post_disk_recovery", 0.6)
    st_after = p.api.get(STATUS).json()
    assert st_after["frames"] > frames_before_recovery

    # Zero follow exits, zero re-alignments, zero false E-stops, zero unexpected torque releases!
    assert v1.session(p.mgr) == fw_session_0
    assert p.leader.releases == releases_0 == 1
    assert p.sim.history.count(98) == torque_98_0 == 1
    assert 0xE1 not in p.sim.history

    assert p.stop(True).status_code == 200
    st_end = p.wait("saved", timeout=30)
    p.wait_seals()
    assert st_end["frames"] >= 10
    # Must NOT have silently entered training dataset because segment had faults/gaps!
    assert not (p.base / "local" / "j2_faults_v1").exists()


def test_j3_multi_segment_20_cuts_single_alignment_and_reopen(pair):
    """J3: 20 consecutive segment cuts (including overlapping seals) with single alignment & zero overlap."""
    p = pair
    assert p.start(repo_id="local/j3_20seg_v1").status_code == 200
    p.wait("recording", minimum=3)
    assert p.leader.releases == 1

    cut_ack_ms: list[float] = []
    for k in range(20):
        # Record ~0.45s per segment (~4–5 frames) then cut immediately while previous may still be sealing!
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 0.45:
            p.pulse()
            time.sleep(0.03)
        t_req = time.perf_counter()
        res = p.segment()
        cut_ack_ms.append((time.perf_counter() - t_req) * 1000.0)
        assert res.status_code == 200, (k, res.text)
        body = res.json()
        assert body["segment_index"] == k + 2
        assert body["follow_state"] == "following"

    # Let final segment 21 collect a few frames, then stop & save.
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 0.45:
        p.pulse()
        time.sleep(0.03)
    assert p.stop(True).status_code == 200
    p.wait("saved", timeout=30)
    final = p.wait_seals(timeout=30)

    # Single alignment & single torque-off across ALL 21 segments!
    assert p.leader.releases == 1
    assert p.sim.history.count(98) == 1
    assert 0xE4 not in p.sim.history

    segs = [s for s in final["segments"] if s["repo_id"] == "local/j3_20seg_v1"]
    assert len(segs) == 21
    segs_sorted = sorted(segs, key=lambda row: row["segment_index"])
    assert [s["segment_index"] for s in segs_sorted] == list(range(1, 22))
    assert len({s["segment_id"] for s in segs_sorted}) == 21

    # Independently reopen EVERY segment and verify zero cross-segment timestamp overlap
    # AND strict R2 control sequence boundaries: old end_seq <= cutoff_seq < new start_seq!
    prev_last_f = prev_last_w = prev_last_s = 0.0
    prev_cutoff_seq: int | None = None
    for seg in segs_sorted:
        assert seg["status"] == "committed", seg
        manifest = json.loads((Path(seg["root"]) / "manifest.json").read_text(encoding="utf-8"))
        cutoff = manifest.get("cutoff_seq")
        if cutoff is not None and manifest.get("end_seq") is not None:
            assert manifest["end_seq"] <= cutoff, (seg["segment_index"], manifest["end_seq"], cutoff)
        if prev_cutoff_seq is not None and manifest.get("start_seq") is not None:
            assert manifest["start_seq"] > prev_cutoff_seq, (seg["segment_index"], manifest["start_seq"], prev_cutoff_seq)
        prev_cutoff_seq = cutoff
        reader = SegmentReader(Path(seg["root"]))
        assert len(reader) == seg["frames"] >= 2
        first, last = reader[0], reader[-1]
        assert first.front_time > prev_last_f
        assert first.wrist_time > prev_last_w
        assert first.state_time > prev_last_s
        prev_last_f, prev_last_w, prev_last_s = last.front_time, last.wrist_time, last.state_time

    # Button ACK P95 well under 100 ms.
    assert sorted(cut_ack_ms)[int(0.95 * len(cut_ack_ms))] <= 100.0


def test_j4_high_load_save_slow_export_lock_low_disk_and_concurrency_guard(pair, monkeypatch):
    """J4: Slow export / FileLock / low disk only affect their own segment; passive saving does not block next start."""
    p = pair
    assert p.start(repo_id="local/j4_load_v1").status_code == 200
    p.wait("recording", minimum=12)
    # Cut segment 1 (trainable, >= 12 frames)
    cut_res = p.segment()
    assert cut_res.status_code == 200
    seg2_id = cut_res.json()["segment_id"]
    seg1_id = cut_res.json()["segments"][0]["segment_id"]
    # Simulate low disk scoped strictly to segment 2 only -> segment 2 degrades/fails without affecting seg 1 or stopping follow!
    orig_free = pick_recording._check_free_space

    def fail_seg2_free(directory, min_free_bytes):
        if seg2_id in str(directory):
            raise OSError("磁盘剩余空间不足（注入）")
        return orig_free(directory, min_free_bytes)

    monkeypatch.setattr(pick_recording, "_check_free_space", fail_seg2_free)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 0.5:
        p.pulse()
        time.sleep(0.03)
    assert p.api.get(STATUS).json()["follow_state"] == "following"
    # Concurrent motion & hardware endpoints MUST remain rejected during active following!
    assert p.api.post("/api/motion/gripper", json={"action": "open"}, headers=p.headers()).status_code == 409
    assert p.api.post("/api/pick/export", json={}).status_code == 409

    # Restore disk space, cut segment 2 -> segment 3 records cleanly!
    monkeypatch.setattr(pick_recording, "_check_free_space", orig_free)
    assert p.segment().status_code == 200
    p.wait("recording", minimum=12)
    assert p.stop(True).status_code == 200
    p.wait("saved", timeout=30)
    st = p.wait_seals()

    by_idx = {s["segment_index"]: s for s in st["segments"] if s["repo_id"] == "local/j4_load_v1"}
    assert by_idx[1]["status"] == "committed" and by_idx[1]["trainable"] is True
    assert by_idx[2]["status"] == "failed" and by_idx[2]["trainable"] is False
    assert by_idx[3]["status"] == "committed" and by_idx[3]["trainable"] is True

    # Hold dataset lock during export -> export fails cleanly while keeping local segments intact,
    # and retry after lock release exports BOTH trainable segments cleanly!
    lock_file = p.base / "local" / ".j4_load_v1.lock"
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(lock_file):
        monkeypatch.setattr(
            pick_recording,
            "save_episode",
            lambda *a, **k: pick_recording.save_episode(*a, **{**k, "lock_timeout": 0.05})
            if False else server.pick_dataset_save(*a, **k) if hasattr(server, "pick_dataset_save") else __import__("backend.pick_dataset", fromlist=["save_episode"]).save_episode(*a, **{**k, "lock_timeout": 0.05}),
        )
        assert p.export(seg1_id).status_code == 200
        st_fail = p.wait_seals()
    assert next(s for s in st_fail["segments"] if s["segment_id"] == seg1_id)["export_state"] == "failed"

    # Restore save_episode and retry full export -> both seg 1 and seg 3 export cleanly!
    from backend import pick_dataset as pd_mod
    monkeypatch.setattr(pick_recording, "save_episode", pd_mod.save_episode)
    assert p.export().status_code == 200
    st_ok = p.wait_seals(timeout=45)
    assert st_ok["episodes"] == 2


@pytest.mark.parametrize("when", ["align", "record", "outage", "blocked_disk"])
def test_j5_estop_halts_immediately_without_waiting_on_disk(pair, monkeypatch, when):
    """J5: E-stop during align/record/outage/blocked-disk halts immediately, latches, never marks trainable."""
    p = pair
    unblock = threading.Event()
    if when == "blocked_disk":
        orig_append = SegmentWriter.append_pair

        def block_append(self_w, **kwargs):
            unblock.wait(timeout=6.0)
            return orig_append(self_w, **kwargs)

        monkeypatch.setattr(SegmentWriter, "append_pair", block_append)

    try:
        assert p.start(repo_id=f"local/j5_{when}_v1").status_code == 200
        if when == "align":
            # Wait briefly for preparing/alignment to begin
            time.sleep(0.15)
        else:
            p.wait("recording", minimum=1 if when != "blocked_disk" else 0)
            if when == "outage":
                p.cameras[1].stalled = True
                p.cameras[2].stalled = True
                time.sleep(0.25)
            elif when == "blocked_disk":
                time.sleep(0.35)

        t_estop = time.perf_counter()
        assert p.api.post(v1.STOP).status_code == 200
        st = p.wait("error", timeout=3.0)
        elapsed_halt = time.perf_counter() - t_estop
        # Must NEVER wait for the 6s blocked disk write!
        assert elapsed_halt < 2.0, (when, elapsed_halt)
        assert p.mgr.get_snapshot()["estop"] is True
        assert 0xE1 in p.sim.history
        assert 97 not in p.sim.history[p.sim.history.index(0xE1) + 1 :]
        assert not (p.base / "local" / f"j5_{when}_v1").exists()
        assert all(not s["trainable"] for s in st["segments"] if s["repo_id"] == f"local/j5_{when}_v1")
    finally:
        unblock.set()


def test_j6_explicit_stop_save_discard_stale_stop_and_restart_reconfirm(pair):
    """J6: Stop/discard protects prior segments; stale stop cannot stop new session; restart requires confirmation."""
    p = pair
    assert p.start(repo_id="local/j6_v1").status_code == 200
    p.wait("recording", minimum=12)
    rid1 = p.api.get(STATUS).json()["recording_id"]
    # Cut segment 1, verify R1 (stale seg1_id & ambiguous segment_id=None stops rejected while seg2 keeps following!),
    # then discard segment 2 -> segment 1 must remain intact!
    cut_res = p.segment()
    assert cut_res.status_code == 200
    seg2_id = cut_res.json()["segment_id"]
    seg1_id = cut_res.json()["segments"][0]["segment_id"]
    time.sleep(0.35)
    assert p.stop(False, rid=rid1, seg_id=seg1_id).status_code == 409
    assert p.stop(True, rid=rid1, seg_id=seg1_id).status_code == 409
    assert p.stop(False, rid=rid1, seg_id=None).status_code == 409
    assert p.api.get(STATUS).json()["follow_state"] == "following"
    assert p.api.get(STATUS).json()["segment_id"] == seg2_id

    torque_98_before = p.sim.history.count(98)
    assert p.stop(False, rid=rid1, seg_id=seg2_id).status_code == 200
    p.wait("discarded")
    st1 = p.wait_seals()
    assert p.sim.history.count(98) == torque_98_before  # No extra torque command on stop!
    seg1_row = next(s for s in st1["segments"] if s["segment_id"] == seg1_id)
    assert seg1_row["status"] == "committed" and len(SegmentReader(Path(seg1_row["root"]))) >= 10

    # Restart requires explicit confirmed=True!
    assert p.start(confirmed=False, repo_id="local/j6_v1").status_code == 409
    assert p.start(confirmed=True, repo_id="local/j6_v1").status_code == 200
    p.wait("recording", minimum=12)
    rid2 = p.api.get(STATUS).json()["recording_id"]
    assert rid2 != rid1

    # Replaying stale stop from session 1 MUST return 409 and NOT stop session 2!
    assert p.stop(False, rid=rid1).status_code == 409
    assert p.api.get(STATUS).json()["follow_state"] == "following"
    assert p.stop(True, rid=rid2).status_code == 200
    p.wait("saved", timeout=40)


@pytest.mark.parametrize(
    "reply,reason",
    [
        (b"", "等待有效位置回复超时"),
        (OSError("simulated I/O failure"), "串口读写异常 · simulated I/O failure"),
        (v1.build_frame(0xFF, 0xE0, bytes([1, 2, 9]) + bytes(7)), "从臂忙碌"),
        (v1.build_frame(0xFF, 0xE0, bytes([1, 2, 6]) + bytes(7)), "数据异常（状态码 6）"),
        (v1.build_frame(0xFF, 96, bytes(10)), "位置回复长度异常"),
        (v1.build_frame(0xFF, 96, bytes(12)), "位置回复超出编码范围"),
        (v1.build_frame(0xFF, 96, struct.pack("<6h", 978, 5, 1180, 4090, 2120, 1989)), "J2=5，J4=4090"),
    ],
)
def test_pick_feedback_failure_stops_without_retry_and_reports_read(
    pair: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, reply: bytes | OSError, reason: str
) -> None:
    """Inject a bad wire response into a live simulated pick, after alignment."""
    p = pair
    assert p.start().status_code == 200
    p.wait("recording", minimum=1)
    write = p.sim.write
    failed_reads: list[int] = []

    def fail_position_read(data: bytes) -> int:
        written = write(data)
        if data[4] == 96:
            failed_reads.append(len(p.sim.history) - 1)
            if isinstance(reply, OSError):
                raise reply
            p.sim.rx[:] = reply
        return written

    monkeypatch.setattr(p.sim, "write", fail_position_read)
    status = p.wait("error", timeout=4)
    assert len(failed_reads) == 1
    after_failure = p.sim.history[failed_reads[0] + 1 :]
    assert 0xE1 in after_failure and 97 not in after_failure
    snapshot = p.mgr.get_snapshot()
    assert snapshot["estop"] and not p.root.exists()
    for detail in (snapshot["error"], status["error"]):
        assert "运动中失去从臂位置反馈，已停止写入" in detail
        assert "从臂 SIM CMD 96" in detail and " ms" in detail and reason in detail


@pytest.mark.parametrize("fault", ["cancel", "discard", "estop", "leader", "feedback", "lease", "short"])
def test_pick_incomplete_episodes_do_not_enter_dataset(pair, monkeypatch, fault):
    """Original safety assertions preserved: real control faults & incomplete runs never enter training dataset."""
    p = pair
    assert p.start().status_code == 200
    if fault == "cancel":
        assert p.stop(False).status_code == 200
        p.wait("discarded")
        assert p.leader.releases == 0 and 97 not in p.sim.history
    else:
        p.wait("recording", minimum=1)
        if fault in ("discard", "short"):
            assert p.stop(fault == "short").status_code == 200
        elif fault == "estop":
            assert p.api.post(v1.STOP).status_code == 200
        elif fault == "leader":
            monkeypatch.setattr(p.leader, "read_positions", lambda *_: None)
        elif fault == "feedback":
            monkeypatch.setattr(p.mgr._follower_bus, "read_positions", lambda **_: None)
        elif fault == "lease":
            p.mgr._v1.pulse_at -= v1.UI_TIMEOUT + 1
            v1.service(p.mgr)
        p.wait("discarded" if fault == "discard" else "error")
        if fault in ("estop", "feedback", "lease"):
            assert p.mgr.get_snapshot()["estop"]
            assert 97 not in p.sim.history[p.sim.history.index(0xE1) + 1 :]
    assert not p.root.exists() and not p.leader.connected
    assert all(camera.released for camera in p.cameras.values())


def test_pick_camera_degrades_without_stopping_and_over_60s_continues(pair):
    """Section 5 replacement for old camera/timeout cases: camera outage degrades only; >60 s never aborts."""
    p = pair
    assert not hasattr(pick_capture, "MAX_SECONDS")
    # 1. Camera stall degrades recording while follow continues uninterrupted, and does NOT enter training dataset.
    assert p.start(repo_id="local/cam_degrade_v1").status_code == 200
    p.wait("recording", minimum=3)
    p.cameras[2].stalled = True
    t0 = time.perf_counter()
    before_cmds = len(p.cmd97_events)
    while time.perf_counter() - t0 < 0.6:
        p.pulse()
        assert p.api.get(STATUS).json()["follow_state"] == "following"
        time.sleep(0.03)
    assert len(p.cmd97_events) - before_cmds >= 15
    assert p.stop(True).status_code == 200
    st = p.wait("saved", timeout=30)
    p.wait_seals()
    assert st["gaps"] >= 1 or any(s["status"] == "partial" for s in st["segments"])
    assert not (p.base / "local" / "cam_degrade_v1").exists()
