"""Offline measurement through Studio, a simulated radio leader and the OEM C++ follower."""

from __future__ import annotations

import sys
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "studio")]
from backend.follower_v1 import PulseWindow  # noqa: E402
from tests.robots import test_nexarm_v1 as v1  # noqa: E402

BASE = "/api/calibration/mechanical"
SAMPLE = BASE + "/sample"


@dataclass
class Trial:
    api: TestClient
    mgr: v1.NexArmBusManager
    sim: v1.Simulator
    page: PulseWindow
    body: dict

    def identity(self) -> dict:
        snap = self.mgr.get_snapshot(self.page)
        return {
            "session": snap["firmware"]["session"],
            "page_id": v1.PAGE,
            "pulse_token": snap["pulse_token"],
        }

    def headers(self) -> dict[str, str]:
        return {"X-NexArm-Session": str(v1.session(self.mgr)), "X-NexArm-Page": v1.PAGE}

    def read(self) -> dict:
        result = self.api.get(BASE, params={"run_id": self.body["run_id"]}, headers=self.headers())
        assert result.status_code == 200, result.text
        return result.json()

    def jog(self, start: list[int], target: list[int]) -> None:
        assert self.api.post(v1.PULSE, json=self.identity()).json()["ok"]
        before = len(self.sim.history)
        move = self.api.post("/api/motion/jog", json={"ticks": target}, headers=self.headers())
        assert move.status_code == 200, move.text
        worker = self.mgr._motion_thread
        assert worker is not None
        worker.join(timeout=3)
        assert not worker.is_alive() and 97 in self.sim.history[before:]
        assert self.mgr.get_snapshot()["last_motion_report"]["ok"]
        assert self.api.post(v1.PULSE, json=self.identity()).json()["ok"]
        time.sleep(0.52)  # Independent post-motion settling interval.
        assert self.api.post(v1.PULSE, json=self.identity()).json()["ok"]
        arrival = self.read()["arrival"]
        assert arrival and arrival["start"] == start and arrival["target"] == arrival["actual"] == target
        self.body["arrival_id"] = arrival["id"]

    def expect_blocked(self) -> None:
        start = len(self.sim.history)
        result = self.api.post(SAMPLE, json=self.body, headers=self.headers())
        assert result.status_code == 409, result.text
        current = self.read()
        assert current["arrival"] is None and current["run"]["samples"] == []
        assert self.sim.history[start:] == []


@pytest.fixture
def trial(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> Iterator[Trial]:
    if not v1.OEM_SIM.is_file():
        pytest.skip("Build the OEM-compatible simulator or set NEXARM_OEM_SIMULATOR")
    # Any calibration rewrite, including normalizing a partial file, must be observable.
    cal = tmp_path / "cal.json"
    original = b'{"zero_ticks":[1024,2048,1026,2048,2048,2833]}'
    cal.write_bytes(original)
    kind = getattr(request, "param", "repeatability")
    axis = 6 if kind == "gripper" else 3
    external = {"gripper": [9.5], "gravity": [64.8]}.get(kind, [251.0, -19.6, 64.8])
    with v1.controller(v1.OEM_SIM) as sim, v1.gateway(tmp_path, monkeypatch, sim) as rig:
        api, mgr, _ = rig
        calibration = mgr.get_calibration()
        assert api.post("/api/follower/pairing", json={"confirmed": True, "mac": v1.MAC}).status_code == 200
        v1.oem_unlock(rig)
        assert v1.control(api, mgr, "pc").status_code == 200
        run = Trial(api, mgr, sim, mgr.open_page(v1.PAGE), {"load_g": 0, "external_mm": external})
        assert v1.page_power(api, run.identity()).status_code == 200
        before = len(sim.history)
        spec = {"kind": kind, "axis": axis, "name": f"J{axis} test", "reference": "bench"}
        created = api.post(BASE + "/runs", json=spec, headers=run.headers())
        assert created.status_code == 200, created.text
        run.body["run_id"] = created.json()["run"]["id"]
        assert run.read()["arrival"] is None and len(sim.history) == before

        target = v1.START.copy()
        target[axis - 1] += -60 if axis == 6 else 60
        run.jog(v1.START, target)
        yield run
        assert mgr.get_calibration() == calibration
    assert cal.read_bytes() == original


@pytest.mark.parametrize("trial", ["repeatability", "backlash", "gravity", "gripper"], indirect=True)
def test_measurement_reads_fresh_encoder_values_only(trial: Trial) -> None:
    api, sim = trial.api, trial.sim
    start = len(sim.history)
    headers = trial.headers()
    for bad_headers in ({"X-NexArm-Page": v1.OTHER_PAGE}, {"X-NexArm-Session": "0"}):
        assert api.post(SAMPLE, json=trial.body, headers=headers | bad_headers).status_code == 409
    assert len(sim.history) == start
    # Change only the AT32 readback *after* the arrival. Cached telemetry would miss this.
    arrival = trial.read()["arrival"]
    before = sim.step("BIAS 0 0 -2 0 0 1")
    result = api.post(SAMPLE, json=trial.body, headers=headers)
    assert result.status_code == 200, result.text
    assert sim.history[start:] == [96] * 7
    after = sim.step("STEP 0")
    for key in ("mode", "moves", "on", "off", "pos"):
        assert after[key] == before[key]
    expected = arrival["target"].copy()
    expected[2] -= 2
    expected[5] += 1
    (sample,) = result.json()["run"]["samples"]
    assert sample["ticks"] == expected and sample["target"] == arrival["target"]
    assert [reading["ticks"] for reading in sample["reads"]] == [expected] * 7
    assert sample["error_ticks"] == [0, 0, -2, 0, 0, 1]
    assert sample["external_mm"] == trial.body["external_mm"]
    assert sample["spread"] == [0] * 6
    assert sample["direction"] == ("decreasing" if result.json()["run"]["axis"] == 6 else "increasing")
    assert api.post(SAMPLE, json=trial.body, headers=headers).status_code == 409
    assert trial.read()["run"]["samples"] == [sample]
    assert set(sim.history[start:]) == {96}


@pytest.mark.parametrize("trial", ["gripper"], indirect=True)
def test_gripper_curve_requires_measured_widths_at_two_stops(trial: Trial) -> None:
    api, sim = trial.api, trial.sim
    first = trial.read()["arrival"]["target"]
    trial.body["external_mm"] = None
    one = api.post(SAMPLE, json=trial.body, headers=trial.headers())
    assert one.status_code == 200, one.text
    run = one.json()["run"]
    assert not run["summary"]["curve"] and run["samples"][0]["external_mm"] is None
    second = first.copy()
    second[5] -= 60
    trial.jog(first, second)
    before = len(sim.history)
    trial.body["external_mm"] = [11.2]
    two = api.post(SAMPLE, json=trial.body, headers=trial.headers())
    assert two.status_code == 200 and not two.json()["run"]["summary"]["ready"]
    width = {"run_id": run["id"], "sample_id": run["samples"][0]["id"], "external_mm": [9.5]}
    saved = api.post(BASE + "/external", json=width, headers=trial.headers())
    assert saved.status_code == 200, saved.text
    summary = trial.read()["run"]["summary"]
    assert summary["ready"]
    assert [(p["tick"], p["width_mm"]) for p in summary["curve"]] == [(second[5], 11.2), (first[5], 9.5)]
    assert sim.history[before:] == [96] * 7


def test_radio_handover_and_return_discard_pc_arrival(trial: Trial) -> None:
    api, mgr, sim = trial.api, trial.mgr, trial.sim

    def handover() -> dict:
        return {**trial.identity(), "handover_id": "c" * 32}

    assert v1.control(api, mgr, "listen", **handover()).json()["handover_pending"]
    trial.expect_blocked()
    sim.step(v1.LEADER)
    sim.step("STEP 20")
    v1.service(mgr)
    assert v1.page_power(api, handover()).status_code == 200
    assert v1.control(api, mgr, "follow", **handover()).json()["firmware"]["mode"] == "following"
    sim.step(v1.LEADER.replace("1180", "1310"))
    assert sim.step("STEP 20")["pos"][2] == 1310
    trial.expect_blocked()
    assert v1.control(api, mgr, "pc", **trial.identity()).status_code == 200
    assert v1.page_power(api, trial.identity()).status_code == 200
    trial.expect_blocked()  # Fresh session, old arrival.
    assert api.post(v1.STOP).json()["estop"]
    trial.expect_blocked()


@pytest.mark.parametrize("failure", ["lost_feedback", "unstable", "page_expired", "estop"])
def test_interrupted_sample_does_not_commit(trial: Trial, failure: str) -> None:
    api, mgr, sim = trial.api, trial.mgr, trial.sim
    history = mgr.cal_path.parent / "mechanical_measurements" / "history.json"
    baseline = history.read_bytes()
    start = len(sim.history)
    if failure == "lost_feedback":
        sim.drop = 96
        result = api.post(SAMPLE, json=trial.body, headers=trial.headers())
    else:
        sim.pause = 96
        with ThreadPoolExecutor(max_workers=2) as workers:
            pending = workers.submit(api.post, SAMPLE, json=trial.body, headers=trial.headers())
            try:
                assert sim.paused.wait(2)
                if failure == "estop":
                    stop = workers.submit(api.post, v1.STOP)
                    assert mgr._estop_requested.wait(2)
                elif failure == "page_expired":
                    mgr._v1.pulse_at -= v1.UI_TIMEOUT + 1
                else:
                    jog = api.post("/api/motion/jog", json={"ticks": v1.START}, headers=trial.headers())
                    assert jog.status_code == 409
                    # First feedback is already queued. The following six differ by nine ticks.
                    sim.step("BIAS 0 0 -9 0 0 0")
            finally:
                sim.resume.set()
            if failure == "estop":
                assert stop.result(timeout=3).json()["estop"]
                assert sim.history[-1] == 0xE1
            result = pending.result(timeout=3)
    assert result.status_code == 409, result.text
    assert 96 in sim.history[start:] and set(sim.history[start:]) <= {96, 0xE1}
    assert trial.read()["run"]["samples"] == []
    assert history.read_bytes() == baseline
