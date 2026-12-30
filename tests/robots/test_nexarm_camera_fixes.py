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


def test_c01_fast_to_fast_immediate_reopen_waits_and_never_returns_empty_200(rig):
    """Closing fast preview and reopening immediately must wait for teardown and deliver frames, never empty 200."""
    async def run():
        fast = rig.open("front")
        gen1, _ = await read(fast, "front")
        rig.fault = "blocked"
        await until(rig.blocked.is_set)
        await fast.aclose()
        assert rig.pool.diagnostics(rig.hw)["front"]["state"] == "releasing"
        rig.fault = ""
        threading.Timer(0.15, rig.resume.set).start()
        reopened = rig.open("front")
        try:
            gen2, seq2 = await read(reopened, "front", timeout=3.0)
            assert gen2 > gen1 and seq2 >= 1
        finally:
            await reopened.aclose()
        await until(lambda: not rig.pool.fast.active())
        assert rig.pool.diagnostics(rig.hw)["front"]["state"] == "idle"

    asyncio.run(run())


def test_c01_c02_stalled_standard_front_reports_releasing_allows_healthy_wrist_and_returns_503_not_empty_200(rig):
    """A stalled retiring standard front must show releasing, not block healthy wrist fast, and return 503 on front."""
    async def run():
        rig.reject = True
        std = rig.stream("front", framed=True).body_iterator
        await read(std, "front")
        cap = rig.pool.devices[1]
        rig.fault = "blocked"
        await until(rig.blocked.is_set)
        await std.aclose()
        assert cap.users == 0 and cap.stopped.is_set() and cap.thread.is_alive()
        assert rig.pool.diagnostics(rig.hw)["front"]["state"] == "releasing"

        # Healthy peer wrist can still start fast preview independently while front is retiring.
        rig.reject = False
        wrist_fast = rig.open("wrist")
        try:
            wgen, wseq = await read(wrist_fast, "wrist", timeout=3.0)
            assert wgen >= 1 and wseq >= 1
            # Reopening the blocked front in fast mode must fail upfront with 503, never empty 200.
            with pytest.raises(HTTPException) as fast_exc:
                rig.pool.acquire_fast("front", {"front": 1, "wrist": 2}, timeout=0.15)
            assert fast_exc.value.status_code == 503 and "全局" in fast_exc.value.detail
        finally:
            await wrist_fast.aclose()
        await until(lambda: not rig.pool.fast.active())

        # Reopening the blocked front in standard mode must also fail upfront with 503, never empty 200.
        rig.reject = True
        with pytest.raises(HTTPException) as std_exc:
            rig.stream("front", framed=True)
        assert std_exc.value.status_code == 503 and "全局" in std_exc.value.detail

        # Once unblocked, front recovers cleanly without rebind.
        rig.fault = ""
        rig.resume.set()
        await until(lambda: not cap.thread.is_alive())
        assert rig.pool.diagnostics(rig.hw)["front"]["state"] == "idle"
        recovered = rig.stream("front", framed=True).body_iterator
        try:
            fgen, fseq = await read(recovered, "front", timeout=3.0)
            assert fgen >= 1 and fseq >= 1
        finally:
            await recovered.aclose()

    asyncio.run(run())


def test_c01_share_view_pip_shares_active_standard_capture_without_409(rig):
    """Display-only PiP with share_view=True must share an active 640x480 capture without 409 or altering it."""
    async def run():
        rig.reject = True
        with rig.pool.acquire(1, wide_left=False) as owner:
            owner.next_frame(0)
            # Strict wide_left request without share_view still rejects with 409 naming occupant.
            with pytest.raises(HTTPException) as strict_exc:
                rig.stream("front", wide_left=True, framed=True)
            assert strict_exc.value.status_code == 409 and "标准 640×480" in strict_exc.value.detail

            # Display-only PiP with share_view=True shares the active capture cleanly.
            pip = rig.stream("front", wide_left=True, framed=True, share_view=True).body_iterator
            try:
                gen, seq = await read(pip, "front", timeout=3.0)
                assert gen >= 1 and seq >= 1
                assert not owner.wide_left and not owner.stopped.is_set()
            finally:
                await pip.aclose()

    asyncio.run(run())


def test_c05_usb_auto_rediscover_preserves_preferred_models_and_never_binds_builtin(tmp_path, monkeypatch):
    """Auto rediscover (manual=False) after port move keeps preferred USB matching; manual=True binds indices."""
    monkeypatch.setattr(camera_identity, "_directshow", lambda: True)
    builtin = r"@device:pnp:\\?\USB#VID_3277&PID_0096&MI_00#builtin"
    front_a = r"@device:pnp:\\?\USB#VID_2BDF&PID_029A&MI_00#port1"
    wrist_a = r"@device:pnp:\\?\USB#VID_32E6&PID_9005&MI_00#port2"
    wrist_moved = r"@device:pnp:\\?\USB#VID_32E6&PID_9005&MI_00#port9"
    saved_indices = {"front": 2, "wrist": 0}
    models = {"front": "2bdf:029a", "wrist": "32e6:9005"}

    paths = {0: builtin, 1: front_a, 2: wrist_a}
    ident = camera_identity.CameraIdentity(tmp_path / "id.json", lambda: dict(paths), preferred_usb=models)
    assert ident.resolve("front", saved_indices) == 1
    assert ident.resolve("wrist", saved_indices) == 2

    # Move wrist camera to another USB port: old digest fails to match.
    paths = {0: builtin, 1: front_a, 2: wrist_moved}
    with pytest.raises(RuntimeError, match="夹爪"):
        ident.resolve("wrist", saved_indices)

    # Auto rediscover (manual=False) finds both by expected VID:PID, never built-in at index 0.
    ident.reset(saved_indices, manual=False)
    assert ident.resolve("front", saved_indices) == 1
    assert ident.resolve("wrist", saved_indices) == 2

    # Two identical wrist models must stay unbound rather than guessing.
    paths = {0: builtin, 1: front_a, 2: wrist_a, 3: wrist_moved}
    ident.reset(saved_indices, manual=False)
    assert ident.resolve("front", saved_indices) == 1
    with pytest.raises(RuntimeError, match="夹爪"):
        ident.resolve("wrist", saved_indices)

    # Missing wrist device must stay unbound and never fall back to index 0 built-in camera.
    paths = {0: builtin, 1: front_a}
    ident.reset(saved_indices, manual=False)
    assert ident.resolve("front", saved_indices) == 1
    with pytest.raises(RuntimeError, match="夹爪"):
        ident.resolve("wrist", saved_indices)

    # Explicit manual reset honors saved indices.
    paths = {0: builtin, 1: front_a, 2: wrist_moved}
    ident.reset(saved_indices, manual=True)
    assert ident.resolve("front", saved_indices) == 2
    assert ident.resolve("wrist", saved_indices) == 0


def test_c06_pool_release_does_not_block_stop_all_and_keeps_stuck_device_marked_releasing():
    """CameraPool.release() must join outside pool.lock so stop_all() never waits on wedged drivers."""
    pool = vision.CameraPool(lambda: False)
    release_gate = threading.Event()
    stuck_thread = threading.Thread(target=release_gate.wait, args=(5.0,), daemon=True)
    stuck_thread.start()
    try:
        fake_cap = SimpleNamespace(
            role="front",
            users=0,
            preview_users=0,
            wide_left=False,
            preview=True,
            width=640,
            height=480,
            format="MJPG",
            open_index=1,
            timestamp=0.0,
            error="",
            generation=1,
            close_reason="",
            stopped_at=None,
            cv=threading.Condition(),
            stopped=threading.Event(),
            thread=stuck_thread,
        )

        def _stop(reason: str = "") -> None:
            if not fake_cap.stopped.is_set():
                fake_cap.stopped_at = time.perf_counter()
                fake_cap.close_reason = reason
                fake_cap.stopped.set()

        fake_cap.stop = _stop
        pool.devices[1] = fake_cap

        rel_errors: list[Exception] = []

        def _run_release() -> None:
            try:
                pool.release(timeout=0.4)
            except Exception as exc:
                rel_errors.append(exc)

        t = threading.Thread(target=_run_release, daemon=True)
        t.start()
        time.sleep(0.05)

        t0 = time.perf_counter()
        pool.stop_all()
        stop_elapsed = time.perf_counter() - t0
        assert stop_elapsed < 0.1

        t.join(2.0)
        assert rel_errors and "尚未释放" in str(rel_errors[0])
        assert 1 in pool.devices and stuck_thread.is_alive()
        hw = SimpleNamespace(front_cam="1", wrist_cam="2")
        assert pool.diagnostics(hw)["front"]["state"] == "releasing"
    finally:
        release_gate.set()
        stuck_thread.join(1.0)


def test_c06_isolated_camera_bounded_teardown_on_stubborn_process_and_pipe(monkeypatch):
    """isolated_camera must return within bounded time even if process.wait and pipe reader hang."""
    from studio.backend import fast_camera_worker as worker_mod

    pipe_gate = threading.Event()

    class _StuckStdout:
        def readline(self, _n: int = -1) -> bytes:
            pipe_gate.wait(5.0)
            return b""

        def close(self) -> None:
            pass

    class _FakeStdin:
        def close(self) -> None:
            pass

    class _StubbornProcess:
        pid = 99999
        stdin = _FakeStdin()
        stdout = _StuckStdout()
        killed = False

        def wait(self, timeout: float | None = None) -> int:
            assert timeout is not None
            raise __import__("subprocess").TimeoutExpired("fake", timeout)

        def kill(self) -> None:
            self.killed = True

        def poll(self) -> None:
            return None

    proc = _StubbornProcess()
    monkeypatch.setattr(worker_mod, "_spawn", lambda: proc)
    monkeypatch.setattr(worker_mod, "KILL_WAIT_TIMEOUT", 0.1)
    monkeypatch.setattr(worker_mod, "PIPE_JOIN_TIMEOUT", 0.1)

    stop = threading.Event()
    stop.set()
    t0 = time.perf_counter()
    try:
        with worker_mod.isolated_camera(stop):
            pass
        elapsed = time.perf_counter() - t0
        assert proc.killed is True
        assert elapsed < 1.2
    finally:
        pipe_gate.set()


def test_c06_shutdown_calls_prepare_shutdown_before_camera_stop_all(monkeypatch):
    """Explicit shutdown must trigger bus.prepare_shutdown before touching CameraPool.stop_all."""
    from fastapi.testclient import TestClient

    from studio.backend import server

    order: list[str] = []
    orig_prepare = server.NexArmBusManager.prepare_shutdown
    orig_stop_all = server.CameraPool.stop_all

    def tracked_prepare(self):
        order.append("bus.prepare_shutdown")
        return orig_prepare(self)

    def tracked_stop_all(self, reason: str = "网关停机"):
        order.append("pool.stop_all")
        return orig_stop_all(self, reason)

    monkeypatch.setattr(server.NexArmBusManager, "prepare_shutdown", tracked_prepare)
    monkeypatch.setattr(server.CameraPool, "stop_all", tracked_stop_all)

    app = server.create_app(auto_connect_on_startup=False, audit_log_path=None)
    with TestClient(app) as client:
        assert client.post("/api/shutdown").status_code == 200
    assert order[:2] == ["bus.prepare_shutdown", "pool.stop_all"]


def test_c01_twenty_round_mode_switch_matrix_zero_empty_200(rig, monkeypatch):
    """C01: 20 rounds each of fast->fast, std->fast, fast->std across 0/50/200ms reopen delays."""
    from studio.backend import fast_preview

    monkeypatch.setattr(fast_preview, "_STAGGER", 0.005)
    delays = (0.0, 0.05, 0.2)

    async def run():
        prev_gen = 0
        # 20 rounds fast -> fast
        for i in range(20):
            rig.reject = False
            s = rig.open("front")
            gen, seq = await read(s, "front", timeout=3.0)
            assert gen > prev_gen and seq >= 1
            prev_gen = gen
            await s.aclose()
            d = delays[i % len(delays)]
            if d:
                await asyncio.sleep(d)
        await until(lambda: not rig.pool.fast.active())

        # 20 rounds std <-> fast (10 std->fast + 10 fast->std, plus reverse pairs = 20 switches each)
        for i in range(20):
            rig.reject = True
            std = rig.stream("front", framed=True).body_iterator
            s_gen, s_seq = await read(std, "front", timeout=3.0)
            assert s_gen >= 1 and s_seq >= 1
            await std.aclose()
            d = delays[i % len(delays)]
            if d:
                await asyncio.sleep(d)
            rig.reject = False
            fast = rig.open("front")
            f_gen, f_seq = await read(fast, "front", timeout=3.0)
            assert f_gen > prev_gen and f_seq >= 1
            prev_gen = f_gen
            await fast.aclose()
            if d:
                await asyncio.sleep(d)
        await until(lambda: not rig.pool.fast.active())
        assert not rig.conflict
        assert all(c.released for c in rig.opened)
        assert rig.pool.diagnostics(rig.hw)["front"]["state"] == "idle"

    asyncio.run(run())


def test_c05_usb_rebind_api_auto_vs_manual_modes(monkeypatch, tmp_path):
    """POST /api/usb/rebind separates auto (manual=False) from explicit manual (manual=True) and clears observations."""
    from fastapi.testclient import TestClient

    from studio.backend import server

    calls: list[tuple[dict[str, int], bool]] = []
    cleared: list[str] = []

    orig_rebind = server.CameraPool.rebind
    orig_clear = server.ColorSort.clear_observation

    def spy_rebind(self, indices, *, manual=True):
        calls.append((dict(indices), manual))
        return orig_rebind(self, indices, manual=manual)

    def spy_clear(self, message, **updates):
        cleared.append(message)
        return orig_clear(self, message, **updates)

    monkeypatch.setattr(server.CameraPool, "rebind", spy_rebind)
    monkeypatch.setattr(server.ColorSort, "clear_observation", spy_clear)

    app = server.create_app(auto_connect_on_startup=False, audit_log_path=None)
    with TestClient(app) as client:
        r_default = client.post("/api/usb/rebind")
        assert r_default.status_code == 200 and r_default.json()["mode"] == "auto"
        r_auto = client.post("/api/usb/rebind", json={"mode": "auto"})
        assert r_auto.status_code == 200 and r_auto.json()["mode"] == "auto"
        r_manual = client.post("/api/usb/rebind", json={"mode": "manual"})
        assert r_manual.status_code == 200 and r_manual.json()["mode"] == "manual"
    assert [m for _, m in calls] == [False, False, True]
    assert len(cleared) == 3

