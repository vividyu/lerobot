"""Fast preview. No hardware, no production gateway, no control connection."""

from __future__ import annotations

import asyncio
import ctypes
import hashlib
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from fastapi import HTTPException

from studio.backend import dshow_paths, fast_preview, vision

pytestmark = pytest.mark.base


@pytest.mark.parametrize("end_code", [1, -1])
def test_directshow_path_order_and_incomplete_enumeration(monkeypatch, end_code):
    """Use only fake COM objects, including on Windows. Never load a system enumerator."""
    names = [ctypes.create_unicode_buffer(s) for s in ("MockVideo-B", "MockVideo-A")]
    entries = iter(enumerate(names, start=10))
    released = []

    def assign(out, value):
        ctypes.cast(out, ctypes.POINTER(ctypes.c_void_p))[0] = value
        return 0

    def next_device(_obj, _count, dst, _fetched):
        entry = next(entries, None)
        return end_code if entry is None else assign(dst, entry[0])

    def method(obj, slot, *_args):
        if slot == 2:
            return lambda item: released.append(item.value)
        if slot == 20:
            return lambda item, ctx, left, dst: assign(dst, ctypes.addressof(names[item.value - 10]))
        assert slot == 3
        if obj.value == 1:
            return lambda obj, category, dst, flags: assign(dst, 2)
        return next_device

    ole = Mock()
    ole.CoInitializeEx.return_value = 0
    ole.CoCreateInstance.side_effect = lambda *args: assign(args[-1], 1)
    ole.CreateBindCtx.side_effect = lambda flags, out: assign(out, 3)
    monkeypatch.setattr(dshow_paths, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(dshow_paths, "_method", method)
    monkeypatch.setattr(ctypes, "WinDLL", lambda name: ole, raising=False)
    expected = {i: hashlib.sha256(s.value.casefold().encode()).hexdigest()[:16] for i, s in enumerate(names)}
    assert dshow_paths.video_inputs() == (expected if end_code == 1 else {})
    assert released == [10, 11, 3, 2, 1]
    assert ole.CoTaskMemFree.call_count == 2
    ole.CoUninitialize.assert_called_once()


@pytest.fixture
def rig(monkeypatch):
    hw = SimpleNamespace(front_cam="1", wrist_cam="2")
    r = SimpleNamespace(
        hw=hw, paths={1: "A", 2: "B"}, opened=[], blocked=threading.Event(), resume=threading.Event(),
        fault="", reject=False, conflict=[], delays=[],
    )

    class Camera:
        def __init__(self, index: int, backend: int) -> None:
            self.owner = threading.get_ident()
            self.index = index
            self.identity = r.paths[index]
            self.properties = {}
            self.released = False
            self.stamp = time.perf_counter()
            if any(not c.released and c.identity == self.identity for c in r.opened):
                r.conflict.append(self.identity)
            r.opened.append(self)

        def isOpened(self) -> bool:
            return r.fault != "busy"

        def set(self, key: int, value: float) -> bool:
            if r.reject and key == cv2.CAP_PROP_FRAME_WIDTH:
                self.properties[key] = 640
                return False
            self.properties[key] = value
            return True

        def get(self, key: int) -> float:
            return self.properties.get(key, 0)

        def grab(self) -> bool:
            return True

        def retrieve(self) -> tuple[bool, np.ndarray]:
            assert threading.get_ident() == self.owner
            fault = r.fault
            if fault == "blocked" and self.identity == "A":
                r.blocked.set()
                r.resume.wait(5)
                return True, np.full((240, 320, 3), 252, np.uint8)  # late frame from the retiring handle
            shape = (480, 640, 3) if r.reject else (240, 320, 3)
            if fault == "black" or (fault == "one-black" and self.identity == "B"):
                return True, np.zeros(shape, np.uint8)
            color = (10, 40, 200) if self.identity == "A" or fault in ("same", "still") else (200, 40, 10)
            frame = np.full(shape, color, np.uint8)
            counter = 6 if fault == "still" else int(time.perf_counter() * 5) % 20
            frame[:80, :80] = counter * 10
            return True, frame

        def release(self) -> None:
            assert threading.get_ident() == self.owner and not self.released
            self.released = True

    monkeypatch.setattr(vision.cv2, "VideoCapture", Camera)
    monkeypatch.setattr(vision, "_camera_paths", lambda: dict(r.paths))
    pool = vision.CameraPool(lambda: False, read_hardware=lambda: hw, teach_fast=True)
    router = vision.vision_router(pool, lambda: hw, None, None)
    r.stream = next(route.endpoint for route in router.routes if route.name == "stream")
    r.pool = pool
    r.open = lambda role: r.stream(role, teach_fast=True).body_iterator
    try:
        yield r
    finally:
        r.resume.set()
        pool.release()
        assert not r.conflict
        assert all(c.released for c in r.opened)


async def until(predicate, timeout: float = 4) -> None:
    end = time.perf_counter() + timeout
    while not predicate():
        assert time.perf_counter() < end
        await asyncio.sleep(0.025)


async def read(source, role: str, timeout: float = 4) -> tuple[int, int]:
    packet = await asyncio.wait_for(anext(source), timeout)
    header, jpeg = packet.split(b"\r\n\r\n", 1)
    values = dict(t.split(": ", 1) for t in header.decode("ascii").split("\r\n")[1:])
    assert values["X-Role"] == role
    assert int(values["Content-Length"]) == len(jpeg) - 2
    frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert frame is not None
    b, _, red = map(int, frame[120, 120])
    assert red - b > 140 if role == "front" else b - red > 140
    return int(values["X-Generation"]), int(values["X-Seq"])


def test_status_and_gate_never_open_a_device(rig):
    assert all(item["state"] == "idle" for item in rig.pool.fast_status().values())
    rig.hw.wrist_cam = rig.hw.front_cam
    with pytest.raises(HTTPException, match="不同"):
        rig.open("front")
    pool = vision.CameraPool(lambda: False)
    ordinary = vision.vision_router(pool, lambda: rig.hw, None, None)
    stream = next(route.endpoint for route in ordinary.routes if route.name == "stream")
    with pytest.raises(HTTPException, match="未启用"):
        stream("wrist", teach_fast=True)
    assert not rig.opened


def test_clients_share_latest_low_load_frame_and_release(rig):
    async def run():
        a, b = rig.open("front"), rig.open("front")
        gen, first = await read(a, "front")
        assert await read(b, "front") >= (gen, first)
        assert len(rig.opened) == 1
        status = rig.pool.fast_status()["front"]
        assert (status["width"], status["height"]) == (320, 240)
        assert (status["format"], status["driver_fps"]) == ("MJPG", 15)
        with pytest.raises(HTTPException, match="快速示教"), rig.pool.acquire(1):
            pass
        await a.aclose()
        await asyncio.sleep(0.3)
        new_gen, seq = await read(b, "front")
        assert new_gen == gen and seq - first >= 3
        await b.aclose()
        await until(lambda: rig.opened[0].released)
        rig.reject = True
        a = rig.open("front")
        assert (await read(a, "front"))[0] > gen
        assert rig.pool.fast_status()["front"]["width"] == 640
        assert rig.opened[-1].get(cv2.CAP_PROP_FPS) == 15
        await a.aclose()

    asyncio.run(run())


def test_one_black_reopens_only_faulted_camera(rig):
    async def run():
        front, wrist = rig.open("front"), rig.open("wrist")
        first, second = await asyncio.gather(read(front, "front"), read(wrist, "wrist"))
        rig.fault = "one-black"
        await until(lambda: rig.pool.fast_status()["wrist"]["state"] == "recovering")
        assert (await read(front, "front"))[0] == first[0]
        await until(lambda: len(rig.opened) > 2)
        rig.fault = ""
        assert (await read(wrist, "wrist"))[0] > second[0]
        assert len([c for c in rig.opened if c.identity == "A"]) == 1
        await front.aclose()
        await wrist.aclose()

    asyncio.run(run())


def test_usb_reorder_does_not_swap_roles_or_allow_parallel_reopen(rig):
    async def run():
        front, wrist = rig.open("front"), rig.open("wrist")
        await asyncio.gather(read(front, "front"), read(wrist, "wrist"))
        rig.fault = "black"
        rig.paths = {1: "B", 2: "A"}
        await until(lambda: len(rig.opened) >= 4)
        rig.fault = ""
        await asyncio.gather(read(front, "front"), read(wrist, "wrist"))
        assert all(b.stamp - a.stamp >= 0.1 for a, b in zip(rig.opened, rig.opened[1:]))
        assert rig.pool.fast_status()["front"]["index"] == 2
        assert rig.pool.fast_status()["wrist"]["index"] == 1
        await front.aclose()
        await wrist.aclose()

    asyncio.run(run())


def test_distinguish_static_scene_from_duplicated_dynamic_frames(rig):
    async def run():
        front, wrist = rig.open("front"), rig.open("wrist")
        await asyncio.gather(read(front, "front"), read(wrist, "wrist"))
        rig.fault = "still"
        await asyncio.sleep(0.9)
        assert all(v["state"] == "live" for v in rig.pool.fast_status().values())
        rig.fault = "same"
        await until(lambda: all(v["state"] == "uncertain" for v in rig.pool.fast_status().values()))
        rig.fault = ""
        await until(lambda: all(v["state"] == "live" for v in rig.pool.fast_status().values()))
        await asyncio.gather(read(front, "front"), read(wrist, "wrist"))
        assert len(rig.opened) == 2
        await front.aclose()
        await wrist.aclose()

    asyncio.run(run())


def test_blocked_capture_stop_is_nonblocking_and_old_packet_never_returns(rig):
    async def run():
        stale = rig.open("front")
        front = rig.open("front")
        await read(front, "front")
        rig.fault = "blocked"
        await until(rig.blocked.is_set)
        await until(lambda: rig.pool.fast_status()["front"]["state"] == "recovering")
        start = time.perf_counter()
        rig.pool.stop_fast()
        assert time.perf_counter() - start < 0.1
        assert rig.pool.fast_status()["front"]["state"] == "idle"
        assert rig.pool.fast_status()["front"]["releasing"] is True
        assert rig.pool.diagnostics(rig.hw)["front"]["state"] == "releasing"
        for old in (stale, front):
            with pytest.raises(StopAsyncIteration):
                await asyncio.wait_for(anext(old), 0.3)
        with pytest.raises(HTTPException) as exc:
            rig.pool.acquire_fast("front", {"front": 1, "wrist": 2}, timeout=0.15)
        assert exc.value.status_code == 503 and "释放" in exc.value.detail
        assert len(rig.opened) == 1
        rig.fault = ""
        rig.resume.set()
        await until(lambda: rig.opened[0].released)
        assert rig.pool.diagnostics(rig.hw)["front"]["state"] == "idle"
        fresh = rig.open("front")
        assert (await read(fresh, "front"))[0] > 1
        await fresh.aclose()

    asyncio.run(run())


def test_first_open_pins_both_sources_and_switches_order_only_by_identity(rig):
    async def run():
        front = rig.open("front")
        await read(front, "front")
        rig.paths = {1: "B", 2: "A"}
        wrist = rig.open("wrist")
        await read(wrist, "wrist")
        assert len(rig.opened) == 2
        assert [c.identity for c in rig.opened] == ["A", "B"]
        await front.aclose()
        await wrist.aclose()

    asyncio.run(run())


def test_only_duplicate_channel_with_proven_source_change_reopens(rig):
    async def run():
        front, wrist = rig.open("front"), rig.open("wrist")
        await asyncio.gather(read(front, "front"), read(wrist, "wrist"))
        rig.paths = {1: "A", 2: "unknown", 4: "B"}
        rig.fault = "same"
        await until(lambda: len(rig.opened) >= 3)
        assert rig.opened[-1].index == 4
        assert len([c for c in rig.opened if c.identity == "A"]) == 1
        rig.fault = ""
        await asyncio.gather(read(front, "front"), read(wrist, "wrist"))
        assert rig.pool.fast_status()["wrist"]["requested"] == "320x240@15 MJPG"
        await front.aclose()
        await wrist.aclose()

    asyncio.run(run())


def test_ten_restarts_never_replay_generation_or_leave_workers(rig, monkeypatch):
    async def run():
        monkeypatch.setattr(fast_preview, "_STAGGER", 0.01)
        previous = 0
        for _ in range(10):
            front = rig.open("front")
            generation, _ = await read(front, "front")
            assert generation > previous
            previous = generation
            rig.pool.stop_fast()
            await front.aclose()
            await until(lambda: not rig.pool.fast.active())
        assert len(rig.opened) == 10
        assert all(c.released for c in rig.opened)

    asyncio.run(run())


def test_missing_camera_waits_for_its_own_slot_without_touching_the_peer(rig):
    async def run():
        rig.paths = {1: "A"}
        front, wrist = rig.open("front"), rig.open("wrist")
        await read(front, "front")
        waiting = asyncio.create_task(read(wrist, "wrist"))
        await until(lambda: rig.pool.fast_status()["wrist"]["state"] == "uncertain")
        assert len(rig.opened) == 1
        assert rig.pool.fast_status()["front"]["state"] == "live"
        rig.paths = {1: "A", 2: "B"}
        await waiting
        assert [c.identity for c in rig.opened] == ["A", "B"]
        await front.aclose()
        await wrist.aclose()

    asyncio.run(run())


def test_stop_during_queued_open_never_accesses_device(rig):
    async def run():
        front = rig.open("front")
        with vision._OPEN_LOCK:
            pending = asyncio.create_task(anext(front))
            await until(lambda: rig.pool.fast.active())
            rig.pool.stop_fast()
        with pytest.raises(StopAsyncIteration):
            await asyncio.wait_for(pending, 0.3)
        await until(lambda: not rig.pool.fast.active())
        assert not rig.opened

    asyncio.run(run())
