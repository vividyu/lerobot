"""Regression tests for Studio camera streaming, mode transitions, and error handling."""

from __future__ import annotations

import asyncio
import threading
import time
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from studio.backend import camera_identity, color_task, vision
from tests.robots.test_nexarm_fast_camera import read, rig, until  # noqa: F401

pytestmark = pytest.mark.base


def test_standard_stream_aclose_releases_stalled_camera_immediately(rig):
    """Closing a stalled standard preview must drop cap.users promptly, never wait 4-10s."""
    async def run():
        rig.reject = True
        stream = rig.stream("front", framed=True).body_iterator
        await read(stream, "front")
        cap = rig.pool.devices[1]
        assert cap.users == 1
        rig.fault = "blocked"
        await until(rig.blocked.is_set)
        pending = asyncio.create_task(anext(stream))
        await asyncio.sleep(0.06)
        assert not pending.done()

        # Verify cancelling a stalled read drops cap.users and signals cap.stop()
        # within ~20ms even while the native driver grab is still blocked.
        started = time.perf_counter()
        pending.cancel()
        await until(lambda: cap.users == 0 and cap.stopped.is_set(), timeout=0.5)
        drop_elapsed = time.perf_counter() - started
        assert drop_elapsed < 0.25

        # Unblock the fake driver so cm.__exit__'s thread join finishes cleanly without hitting 1s cap.
        rig.resume.set()
        with pytest.raises(asyncio.CancelledError):
            await pending
        await stream.aclose()
        assert time.perf_counter() - started < 0.6
        await until(lambda: all(c.released for c in rig.opened))

    asyncio.run(run())


def test_acquire_waits_for_retiring_fast_reader_but_still_rejects_active_subscriber(rig):
    """Active fast teaching still blocks acquire with 409, but a retiring reader is awaited cleanly."""
    async def run():
        fast = rig.open("front")
        await read(fast, "front")
        t0 = time.perf_counter()
        with pytest.raises(HTTPException, match="快速示教"), rig.pool.acquire(1):
            pass
        assert time.perf_counter() - t0 < 0.3

        # Simulate a brief native teardown (0.2s) right after leaving Fast Teaching.
        rig.fault = "blocked"
        await until(rig.blocked.is_set)
        await fast.aclose()
        assert rig.pool.fast.active() and not rig.pool.fast.has_subscribers()
        rig.fault = ""
        threading.Timer(0.2, rig.resume.set).start()
        rig.reject = True
        with rig.pool.acquire(1, preview=True) as cap:
            stamp, frame = cap.next_frame(0)
            assert stamp > 0 and frame.shape == (480, 640, 3)

    asyncio.run(run())


def test_fast_stream_waits_for_retiring_standard_capture(rig):
    """Entering Fast Teaching while a standard capture is still unwinding must not return empty 200."""
    async def run():
        rig.reject = True
        with rig.pool.acquire(1, preview=True) as cap:
            cap.next_frame(0)
        done = threading.Event()
        cap.thread = SimpleNamespace(is_alive=lambda: not done.is_set(), join=lambda _: done.wait(1))
        assert cap.users == 0 and cap.stopped.is_set() and cap.thread.is_alive()
        threading.Timer(0.15, done.set).start()
        rig.reject = False
        fast = rig.open("front")
        try:
            gen, seq = await read(fast, "front", timeout=3.0)
            assert gen >= 1 and seq >= 1
        finally:
            await fast.aclose()

    asyncio.run(run())


def test_standard_stream_preflight_returns_http_409_on_active_fast_or_wide_conflict(rig, monkeypatch):
    """Conflicts known upfront must raise HTTP 409 before returning StreamingResponse."""
    async def run():
        fast = rig.open("front")
        await read(fast, "front")
        try:
            with pytest.raises(HTTPException) as exc:
                rig.stream("front", framed=True)
            assert exc.value.status_code == 409 and "快速示教" in exc.value.detail
        finally:
            await fast.aclose()
            await until(lambda: not rig.pool.fast.active())

    asyncio.run(run())

    # Incompatible wide_left view currently held on front must also return HTTP 409 upfront.
    fake_cap = SimpleNamespace(
        users=1,
        preview_users=0,
        wide_left=True,
        stopped=threading.Event(),
    )
    rig.pool.devices[1] = fake_cap
    try:
        with pytest.raises(HTTPException) as exc:
            rig.stream("front", wide_left=False, framed=True)
        assert exc.value.status_code == 409 and "另一种取景" in exc.value.detail
    finally:
        rig.pool.devices.pop(1, None)


def test_color_task_fresh_translates_http_exception_to_runtime_error():
    """Sorting tasks should receive RuntimeError with clean detail, never raw FastAPI HTTPException."""
    class _StalledCamera:
        def next_frame(self, _after: float):
            raise HTTPException(503, "相机已释放或获取新画面超时")

    with pytest.raises(RuntimeError) as exc:
        color_task.fresh(_StalledCamera())
    assert "503" not in str(exc.value)
    assert "获取新画面超时" in str(exc.value)


def test_camera_identity_error_guides_usb_rebind(tmp_path, monkeypatch):
    """Unmatched or reconfigured USB identities should clearly point operators to USB Diagnostics rebind."""
    monkeypatch.setattr(camera_identity, "_directshow", lambda: True)
    paths = {1: r"\\?\usb#vid_2bdf&pid_029a#a", 2: r"\\?\usb#vid_32e6&pid_9005#b"}
    ident = camera_identity.CameraIdentity(tmp_path / "cam_id.json", lambda: dict(paths))
    assert ident.resolve("front", {"front": 1, "wrist": 2}) == 1

    # Missing/moved wrist camera error points to USB Diagnostics rebind.
    paths.pop(2)
    with pytest.raises(RuntimeError) as missing:
        ident.resolve("wrist", {"front": 1, "wrist": 2})
    assert "夹爪" in str(missing.value)
    assert "USB 诊断" in str(missing.value) and "重新绑定" in str(missing.value)

    # Changed index configuration error still matches "配置已变更" and guides rebind.
    with pytest.raises(RuntimeError) as changed:
        ident.resolve("front", {"front": 3, "wrist": 2})
    assert "配置已变更" in str(changed.value) and "USB 诊断" in str(changed.value)


def test_pool_stop_all_ends_standard_and_fast_streams_promptly(rig):
    """Signalling shutdown (reserved + stop_all) must finish active MJPEG generators before Uvicorn timeout."""
    async def run():
        reserved = threading.Event()
        rig.pool.reserved = reserved.is_set

        # 1) Active standard stream exits promptly on stop_all + reserved.
        rig.reject = True
        std = rig.stream("front", framed=True).body_iterator
        await read(std, "front")
        started = time.perf_counter()
        reserved.set()
        rig.pool.stop_all()
        with pytest.raises(StopAsyncIteration):
            await asyncio.wait_for(anext(std), 0.5)
        assert time.perf_counter() - started < 0.4
        await until(lambda: all(c.released for c in rig.opened))

        # 2) Active fast-teaching stream exits promptly on stop_all + reserved.
        reserved.clear()
        rig.reject = False
        fast = rig.open("front")
        await read(fast, "front")
        started = time.perf_counter()
        reserved.set()
        rig.pool.stop_all()
        with pytest.raises(StopAsyncIteration):
            await asyncio.wait_for(anext(fast), 0.5)
        assert time.perf_counter() - started < 0.4
        await until(lambda: not rig.pool.fast.active() and all(c.released for c in rig.opened))

    asyncio.run(run())


def test_lifespan_shutdown_completes_even_if_camera_release_raises(monkeypatch):
    """A wedged DirectShow driver on shutdown must never skip pick/auto_capture cleanup."""
    from fastapi.testclient import TestClient

    from studio.backend import server

    cleaned: list[str] = []

    def failing_release(_pool):
        raise RuntimeError("模拟相机释放超时")

    monkeypatch.setattr(server.CameraPool, "release", failing_release)
    monkeypatch.setattr(server.PickRecorder, "shutdown", lambda self, timeout=5.0: cleaned.append("pick"))
    monkeypatch.setattr(server.ColorSort, "stop", lambda self: cleaned.append("sort"))
    orig_create = server.create_app

    app = orig_create(auto_connect_on_startup=False, audit_log_path=None)
    with TestClient(app) as client:
        assert client.post("/api/shutdown").status_code == 200
    assert "sort" in cleaned and "pick" in cleaned

