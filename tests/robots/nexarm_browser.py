"""Run the Studio control UI against an isolated FastAPI/C++ follower.

Build the simulator and web bundle first. In robot/finsh, with locally installed
Playwright 1.62.1 (Node, set NODE_PATH if necessary), run e.g.:

    python -B tests/robots/nexarm_browser.py --browser edge --dist <dist> --out <trace>

Use --browser chrome for Chrome. No launcher, production settings or devices.
--check only verifies the disconnected page, WebSocket and sandbox.
--oem uses the separate NEXARM_OEM_SIMULATOR and exercises independent following.
"""

import argparse
import asyncio
import hashlib
import json
import os
import runpy
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from functools import partialmethod
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import serial
import uvicorn
from serial.tools import list_ports

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser", choices=("chrome", "edge"), required=True)
    parser.add_argument("--dist", type=Path, default=ROOT / "studio/frontend/dist")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--oem", action="store_true")
    args = parser.parse_args()
    if not __debug__ or not (args.dist / "index.html").is_file() or not shutil.which("node"):
        parser.error("Requires assertions enabled, a built --dist and Node.js")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=f"{args.browser}-", dir=args.out))
    print(f"Trace: {out}", flush=True)
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "studio")]
    blocked = []

    def forbidden(*_args, **_kwargs):
        blocked.append("device or external connection")
        raise AssertionError("Unexpected device or outbound connection")

    serial.Serial.open = serial.Serial.write = list_ports.comports = cv2.VideoCapture = forbidden

    def audit(event, values):
        if event == "socket.connect":
            # Windows asyncio may create a private loopback socket pair for its event loop.
            if sys._getframe(1).f_code.co_name == "_fallback_socketpair" and values[1][0] == "127.0.0.1":
                return
            forbidden()

    sys.addaudithook(audit)
    # Synthetic USB names only. Even failed UI actions cannot invoke port discovery or write YAML.
    from backend import bus_manager

    ports = dict(follower_port="SIM", leader_port="LEADER", baudrate=1_000_000)
    bus_manager.qt.resolve_ports_from_yaml = lambda: ports.copy()
    paths = dict(
        config_path=out / "config.json",
        cal_path=out / "calibration.json",
        traj_dir=out / "trajectories",
        lightbox_path=out / "lightbox.json",
    )
    # server also constructs a default ASGI app on import. Isolate its settings too.
    cls = bus_manager.NexArmBusManager
    with patch.object(cls, "__init__", partialmethod(cls.__init__, **paths)):
        from backend import server

    rig = runpy.run_path(str(Path(__file__).with_name("test_nexarm_v1.py")))
    binary = rig["OEM_SIM"] if args.oem else rig["SIM"]
    server.FRONTEND_DIST = args.dist.resolve()
    core = server.launcher_core
    core.auto_probe_nexarm_ports = core.sync_hardware_to_all_yamls = forbidden
    core.discover_local_datasets = core.discover_trained_policies = lambda: []
    core.read_nexarm_yaml = lambda _: SimpleNamespace(**ports, front_cam="0", wrist_cam="1", fps=30)
    server.ExternalJobManager.start = forbidden

    class Wire(rig["Simulator"]):
        previews = 0
        disconnected = None
        resumed = None

        def close(self):
            if args.oem and len(self.opened) == 1 and self.is_open:
                # Change the simulated leader only after the host has released the port.
                self.disconnected = self.step("STEP 0")
                self.step(rig["LEADER"].replace("1180", "1860"))
            super().close()

        def write(self, data):
            # The second E1 reaches the board, but its acknowledgement is lost once.
            self.drop = 0xE1 if data[4] == 0xE1 and self.history.count(0xE1) == 1 else None
            size = super().write(data)
            if data[4] == 0xE3 and self.history.count(0xE3) == 2:
                # First listen gets no radio. The second receives real-format samples.
                # Only a UI request can unlock, listen, power or authorize motion.
                self.step(rig["LEADER"].replace("1180", "1450"))
            if data[4] == 0xE3 and self.history.count(0xE3) == 7:
                # With J3 at 1450 the next transfer exceeds the ±512 limit by one tick.
                self.step(rig["LEADER"].replace("1180", "1963"))
            if data[4] == 0xE3 and self.history.count(0xE3) in (8, 9):
                # Present the same folded leader at the beginning of the monitor
                # and again just after the operator clicks follow on a clear preview.
                self.step(rig["_leader_for"]([978, 3144, 1004, 2048, 2120, 2597]))
            if data[4] == 0xE6 and self.history.count(0xE3) == 8:
                self.previews += 1
                if self.previews == 5:
                    self.step(rig["LEADER"].replace("1180", "1450"))
            return size

    class MemoryBus(rig["NexArmMotorsBus"]):
        def connect(self):
            if self.port != "SIM":
                forbidden()
            if args.oem and wire.disconnected:
                wire.resumed = wire.step("STEP 0")
            wire.is_open = True
            wire.opened.append(self.port)
            self._serial = wire

    manager = cls(bus_factory=MemoryBus, **paths)
    app = server.create_app(
        bus_manager=manager, auto_connect_on_startup=False, audit_log_path=None, pairing_path=out / "pairing.json"
    )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        assert port > 1024 and port not in (8765, 18765)
        api = uvicorn.Server(uvicorn.Config(app, log_level="warning", timeout_graceful_shutdown=3))

        def serve():
            # Keep Windows' proactor teardown of abandoned HTTP responses out of the test server.
            asyncio.run(api.serve(sockets=[sock]), loop_factory=asyncio.SelectorEventLoop)

        http = threading.Thread(target=serve, daemon=True)
        stop = threading.Event()
        wire = Wire(binary)

        def clock():
            while not stop.wait(0.01):
                wire.step("STEP 10")

        ticker = threading.Thread(target=clock, daemon=True)
        try:
            ticker.start()
            http.start()
            deadline = time.monotonic() + 10
            while not api.started and http.is_alive() and time.monotonic() < deadline:
                time.sleep(0.02)
            assert api.started and not wire.history and not wire.opened
            env = dict(os.environ, TEMP=str(out), TMP=str(out), TMPDIR=str(out))
            cmd = ["node", str(Path(__file__).with_suffix(".cjs")), args.browser, str(port), str(out)]
            if args.check:
                cmd.append("--check")
            try:
                result = subprocess.run(cmd, env=env, timeout=100, check=False)
            finally:
                end = wire.step("STEP 0")
                snap = manager.get_snapshot()
                frames = list(wire.history)
                stats = {
                    "attempts": blocked,
                    "opened": wire.opened,
                    "gateway": snap["state"],
                    "direct_follow": (snap.get("firmware") or {}).get("direct_follow"),
                    "gradual_supported": (snap.get("firmware") or {}).get("gradual_supported"),
                    "autonomous_follow": (snap.get("firmware") or {}).get("autonomous_follow"),
                    "released": wire.disconnected,
                    "resumed": wire.resumed,
                    "error": snap["error"],
                    "board": end,
                    "frames": Counter(map(hex, frames)),
                    "transitions": [hex(c) for c in frames if c not in (96, 0xE0, 0xE5)],
                }
                (out / "wire.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
                print(stats, flush=True)
            assert not blocked and ticker.is_alive() and result.returncode == 0
            if args.check:
                assert not wire.opened and not frames and not end["on"] and not end["moves"]
                return
            if args.oem:
                assert wire.opened == ["SIM", "SIM"] and frames[0] == 0xE0
                assert set(frames[:frames.index(0xE2)]) == {0xE0}
            else:
                assert wire.opened == ["SIM"] and frames[:2] == [0xE0, 96]
            assert server.read_pairing(out / "pairing.json") == rig["MAC"]
            # Every command except read-only queries and lease refresh must be accounted for.
            assert args.oem or wire.previews >= 6
            assert args.oem == snap["firmware"]["autonomous_follow"]
            direct = snap["firmware"]["direct_follow"]
            approvals = [struct.unpack("<12h", data) for cmd, data in wire.payloads if cmd == 0xE4]
            assert len(approvals) == (6 if direct and not args.oem else 4)
            # Each transfer samples the live target three times. The interrupted
            # transfer samples it once. Guarded firmware also blocks two previews.
            assert frames.count(0xE6) >= len(approvals) * 3 + 1 + wire.previews + (0 if direct else 2)
            assert approvals[0][8] == 1450 and approvals[0][8] - approvals[0][2] > 80
            if args.oem:
                assert wire.disconnected["mode"] == wire.resumed["mode"] == 5
                assert wire.disconnected["pos"][2] == 1450 and wire.resumed["pos"][2] == 1860
                assert wire.disconnected["moves"] < wire.resumed["moves"]
                assert wire.disconnected["on"] == wire.resumed["on"]
                assert wire.resumed["now"] - wire.disconnected["now"] > 600
                # Every completed wireless session is independent, including
                # the one which outlives page closure and serial reconnection.
                active = False
                for command in frames:
                    if command == 0xE4:
                        active = True
                    elif command in (68, 0xE1):
                        active = False
                    elif active:
                        assert command in (0xE0, 96)
                tail = [0xE3, 98, 0xE4, 68, 0xE3, 98, 0xE4, 0xE1]
            elif direct:
                assert approvals[-2][2::6] == (1450, 1963)
                assert approvals[-1][2::6] == (1963, 1004)
                if not snap["firmware"]["gradual_supported"]:
                    assert end["pos"][2] == 1004 and end["reads"] == frames.count(96)
                tail = [0xE3, 98, 0xE4, 68, 0xE3, 0xE3, 98, 0xE4, 0xE1]
            else:
                tail = [0xE3, 68, 0xE3, 0xE3, 68, 0xE1]
            if not args.oem:
                tail = [
                    0xE3, 98, 0xE4, 0xE1,  # accepted follow but HTTP response never reached UI
                    0xE2, 68,            # explicit recovery
                    0xE3, 98, 0xE4, 0xE1,  # follow, then lose page lease
                    0xE2, 68, *tail,       # large gap, monitor, changed goal, operator stops
                ]
            transitions = [c for c in frames if c not in (96, 0xE0, 0xE5, 0xE6, 0xE7)]
            jog = [97] * frames.count(97)
            assert jog
            assert transitions == [
                0xE2, 68, 98,        # unlock and deliberate power
                *jog, 98,            # all position writes scoped to the explicit PC slider gesture
                0xE3, 68,            # radio silence, back to PC without power
                0xE3, 98, 0xE4,      # follow
                68, 98,              # PC handoff with power
                0xE3, 98, 0xE4, 68,  # follow, stop only
                0xE3, 0xE1,          # interrupt before power
                0xE2, 68,            # explicit recovery
                0xE1, 0xE1,          # lost stop response, operator retries
                0xE2, 68,
                *tail,
            ]
            locked = True
            for cmd in frames:
                if cmd == 0xE1:
                    locked = True
                elif cmd == 0xE2:
                    locked = False
                elif locked:
                    assert cmd in (96, 0xE0, 0xE7)
            assert frames.count(0xE5) >= 5 and end["moves"] > len(jog) and end["off"] == 1
            assert end["on"] == len(approvals) + 2
            assert snap["estop"] and end["mode"] == 0
            assert frames[-1] == 0xE1
            # Write the exact UI and simulator fingerprints only after both layers pass.
            files = [args.dist / "index.html", *(args.dist / "assets").glob("*"), binary]
            hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.is_file()}
            (out / "passed.sha256.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
        finally:
            # End idle log streams before asking Uvicorn to drain open WebSockets.
            app.state.shutdown_flag.set()
            api.should_exit = True
            http.join(5)
            stop.set()
            ticker.join(2)
            wire.process.stdin.close()
            wire.process.wait(timeout=5)
            wire.process.stdout.close()


if __name__ == "__main__":
    main()
