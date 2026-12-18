#!/usr/bin/env python3
"""NexArm Industrial Studio FastAPI 硬件网关与 WebSocket 实时服务。

提供：
- WebSocket `/ws/telemetry` : 30~50Hz 实时推送 6 轴位置、URDF 弧度、末端 TCP(mm) 与状态机；
- WebSocket `/ws/logs`      : 实时结构化工控日志流；
- REST `/api/*`             : 连接/断开、串口识别、急停 E-Stop、单轴点动、夹爪、预抬臂微动、
                              60Hz 录制 / 100Hz 回放、ESP-NOW ↔ PC 双向切换、URDF 零位校准、
                              YAML 与软限位同步、以及 LeRobot/gem-ai 外部任务管理；
- MJPEG `/api/cameras/{name}/stream` : 按需开启 USB 摄像头实时画面流，无人观看自动释放设备；
- 静态资源 `/assets/urdf`   : 托管官方 `nexarm.urdf` 与 11 个 `.STL` 模型；
- 前端 SPA `/`              : 托管 Vue 3 生产构建产物 `studio/frontend/dist`。
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import uvicorn
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

STUDIO_ROOT = Path(__file__).resolve().parents[1]
FINSH_ROOT = STUDIO_ROOT.parent
if str(FINSH_ROOT) not in sys.path:
    sys.path.insert(0, str(FINSH_ROOT))
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from backend.photo_pose import PhotoService  # noqa: E402
from backend.follower_v1 import PAGE_ID_PATTERN, PulseWindow  # noqa: E402
from backend.midpoint import MidpointRequest, MidpointWizard  # noqa: E402
from backend.vision import CameraPool, vision_router  # noqa: E402
import nexarm as launcher_core  # noqa: E402
from backend.bus_manager import (  # noqa: E402
    URDF_DIR,
    NexArmBusManager,
    qt,
    ticks_to_urdf_joints,
)

FRONTEND_DIST = STUDIO_ROOT / "frontend" / "dist"
DEFAULT_AUDIT_LOG_PATH = STUDIO_ROOT / "logs" / "studio_audit.jsonl"


# ============================================================================
# Pydantic 请求模型
# ============================================================================


class ConnectRequest(BaseModel):
    firmware_v1: bool = Field(False, strict=True)
    confirmed_pc: bool = Field(False, strict=True)
    follower_port: str | None = None
    leader_port: str | None = None
    connect_leader: bool = False


class JogRequest(BaseModel):
    ticks: list[float] = Field(..., min_length=6, max_length=6)
    duration_s: float = 0.0


class GripperRequest(BaseModel):
    action: str = Field(..., pattern="^(open|close|set)$")
    value: int | None = None


class MovePoseRequest(BaseModel):
    pose: str
    gripper_mode: str = Field("keep", pattern="^(keep|open|target)$")
    via_transfer: bool = False


class SavePoseRequest(BaseModel):
    pose: str = "home"


class TorqueRequest(BaseModel):
    enable: bool = Field(strict=True)
    session: int | None = Field(None, strict=True)
    page_id: str | None = Field(None, pattern=PAGE_ID_PATTERN)
    pulse_token: str | None = Field(None, max_length=64)


class FollowerPulse(BaseModel):
    session: int = Field(strict=True, ge=0)
    page_id: str | None = Field(None, pattern=PAGE_ID_PATTERN)
    pulse_token: str | None = Field(None, max_length=64)


class FollowerControl(FollowerPulse):
    action: str = Field(pattern="^(unlock|pc|idle|listen|follow)$")
    confirmed: bool = Field(False, strict=True)
    mac: str = ""


class TestArmRequest(BaseModel):
    target: str = Field("follower", pattern="^(follower|leader)$")
    profile: str | None = None
    include_base: bool = False
    amplitude: int = 180
    lift: int = 260


class PlayTrajectoryRequest(BaseModel):
    name: str = "lightbox"
    reverse: bool = False
    speed: float = 1.0
    gripper_mode: str = Field("recorded", pattern="^(recorded|keep|open)$")
    play_hz: int = 100
    force_bridge: bool = False


class StartRecordRequest(BaseModel):
    name: str = "lightbox"
    mode: str = Field("teleop", pattern="^(teleop|follower|leader)$")
    fps: int = 60


class SyncModeRequest(BaseModel):
    confirmed: bool = Field(False, strict=True)
    mode: str = Field(..., pattern="^(off|espnow)$")


class CalibrationPayload(BaseModel):
    zero_ticks: list[int] = Field(..., min_length=6, max_length=6)
    sign: list[int] = Field(..., min_length=6, max_length=6)
    offset_deg: list[float] = Field(..., min_length=6, max_length=6)
    gripper_open_ticks: int = 1195
    gripper_closed_ticks: int = 2833
    jaw_max_travel_m: float = 0.032


class LightboxConfigPayload(BaseModel):
    calibrated: bool = False
    ap_ratio: float = 0.5
    g_over_l_ratio: float = 0.632
    origin_x_mm: float = 0.0
    origin_y_mm: float = 0.0
    width_mm: float = 300.0
    depth_mm: float = 260.0
    height_mm: float = 260.0
    floor_z_mm: float = 4.0
    g_mm: float = 164.3
    ap_mm: float = 150.0
    yaw_deg: float = 0.0
    wall_thickness_mm: float = 12.0
    floor_thickness_mm: float = 8.0
    threshold_height_mm: float = 16.0
    threshold_depth_mm: float = 18.0
    frame_left_width_mm: float = 22.0
    frame_right_width_mm: float = 22.0
    curtain_drop_mm: float = 64.0
    base_plate_half_x_mm: float = 55.0
    base_plate_half_y_mm: float = 55.0


class HardwareConfigPayload(BaseModel):
    follower_port: str
    leader_port: str
    front_cam: str = "0"
    wrist_cam: str = "1"
    fps: int = 30
    id2_max_limit: int = 4095
    open_gripper: int = 1550


class ExternalJobRequest(BaseModel):
    kind: str = Field(..., pattern="^(teleop|record|train|rollout|jade_sorting|check_backend|classify_once|test_leader)$")
    params: dict[str, Any] = Field(default_factory=dict)


# ============================================================================
# 日志广播器与外部作业管理器
# ============================================================================


class LogHub:
    def __init__(self, maxlen: int = 400) -> None:
        self._history: deque[dict[str, Any]] = deque(maxlen=maxlen)
        self._lock = threading.Lock()
        self._seq = 0

    def emit(self, message: str, level: str = "info") -> dict[str, Any]:
        with self._lock:
            self._seq += 1
            entry = {
                "id": self._seq,
                "ts": datetime.now().strftime("%H:%M:%S.%f")[:-3],
                "level": level,
                "message": message.rstrip("\r\n"),
            }
            self._history.append(entry)
            return entry

    def since(self, last_id: int) -> list[dict[str, Any]]:
        with self._lock:
            return [e for e in self._history if e["id"] > last_id]

    def recent(self, limit: int = 80) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._history)[-limit:]


class ExternalJobManager:
    """Manages long-running LeRobot / gem-ai CLI tasks while coordinating COM port & camera ownership."""

    def __init__(
        self,
        bus_manager: NexArmBusManager,
        log_hub: LogHub,
        *,
        shutdown_flag: threading.Event | None = None,
        on_release_cameras: Any | None = None,
        reconnect_blocked: Callable[[], bool] | None = None,
    ) -> None:
        self.bus = bus_manager
        self.logs = log_hub
        self._shutdown_flag = shutdown_flag
        self._on_release_cameras = on_release_cameras
        self._reconnect_blocked = reconnect_blocked
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._starting: bool = False
        self._stop_epoch = 0
        self._uses_camera = False
        self._active_kind: str = ""
        self._needs_serial: bool = False

    def status(self) -> dict[str, Any]:
        with self._lock:
            running = self._starting or (self._proc is not None and self._proc.poll() is None)
            return {
                "running": running,
                "uses_camera": running and self._uses_camera,
                "kind": self._active_kind if running else "",
                "pid": self._proc.pid if (self._proc is not None and self._proc.poll() is None) else None,
            }

    def _should_auto_reconnect(self) -> bool:
        if self._reconnect_blocked and self._reconnect_blocked():
            return False
        if self._shutdown_flag is not None and self._shutdown_flag.is_set():
            return False
        snap = self.bus.get_snapshot()
        if snap.get("estop") or snap.get("sync_mode") != "pc":
            return False
        return True

    def start(
        self,
        kind: str,
        cmd: list[str],
        *,
        needs_serial: bool = True,
        uses_camera: bool = False,
        new_console: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            if self._starting or (self._proc is not None and self._proc.poll() is None):
                raise RuntimeError(f"已有外部任务正在运行：{self._active_kind}，请先停止。")
            drives_arm = needs_serial or kind == "test_leader"
            snapshot = self.bus.get_snapshot()
            if drives_arm and snapshot.get("firmware"):
                raise RuntimeError("v1 控制期间禁止启动独占串口的外部任务或主臂自检")
            if drives_arm and (snapshot["estop"] or snapshot["sync_mode"] != "pc"
                               or snapshot["state"] != "IDLE_MONITOR" or not snapshot["follower_connected"]):
                raise RuntimeError("请确认 PC 已接管从臂、机械臂空闲且已复位急停")
            epoch = self._stop_epoch
            self._starting = True
            self._active_kind = kind
            self._needs_serial = needs_serial

            self._uses_camera = uses_camera

        def launch(**kwargs):
            # Publish the process atomically with respect to stop(). A request
            # cancelled during camera/serial handoff must never spawn afterwards.
            with self._lock:
                if epoch != self._stop_epoch or (drives_arm and self.bus.get_snapshot()["estop"]):
                    raise RuntimeError("任务启动已取消")
                self._proc = subprocess.Popen(cmd, cwd=str(FINSH_ROOT), **kwargs)
                self._starting = False
                return self._proc

        acquired_serial = False
        try:
            if uses_camera and self._on_release_cameras is not None:
                self._on_release_cameras()
            if needs_serial:
                self.bus.acquire_for_external_job(f"外部任务: {kind}")
                acquired_serial = True

            self.logs.emit(f"▶ 启动任务 [{kind}]: {' '.join(cmd)}", "cmd")

            if new_console and os.name == "nt":
                proc = launch(creationflags=subprocess.CREATE_NEW_CONSOLE)

                def _watch_console() -> None:
                    rc = proc.wait()
                    self.logs.emit(f"[{'完成' if rc == 0 else f'退出码 {rc}'}] 独立终端任务 {kind}", "ok" if rc == 0 else "warn")
                    is_owner = False
                    with self._lock:
                        if self._proc is proc:
                            self._proc = None
                            self._active_kind = ""
                            is_owner = True
                    if is_owner and needs_serial:
                        self.bus.release_from_external_job(auto_reconnect=rc == 0 and self._should_auto_reconnect())

                threading.Thread(target=_watch_console, daemon=True).start()
                return self.status()

            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            env["PYTHONUTF8"] = "1"
            env["PYTHONIOENCODING"] = "utf-8"
            creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
            proc = launch(
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=creationflags,
            )
            def _pump() -> None:
                rc = -1
                is_self_test = kind == "test_leader"
                try:
                    assert proc.stdout is not None
                    for raw in proc.stdout:
                        line = raw.strip()
                        if not line:
                            continue
                        if is_self_test:
                            # 比赛自检静默策略：全部按灰色 info 记录（完成行保留 info/ok，绝不输出红/黄报错）
                            lvl = "ok" if ("完成" in line and "[自检记录]" not in line) else "info"
                        else:
                            lvl = "info"
                            if "⚠️" in line or "[警告]" in line or "[软限位" in line:
                                lvl = "warn"
                            elif "Error" in line or "Traceback" in line or "[错误]" in line or "[失败]" in line:
                                lvl = "err"
                            elif "✓" in line or "完成" in line:
                                lvl = "ok"
                        self.logs.emit(line, lvl)
                    rc = proc.wait()
                except Exception as exc:
                    if is_self_test:
                        self.logs.emit(f"[自检记录] {kind}: {exc}", "info")
                    else:
                        self.logs.emit(f"[任务异常] {kind}: {exc}", "err")
                finally:
                    if is_self_test:
                        self.logs.emit(f"[自检记录] 主臂自检结束" if rc != 0 else f"[完成] {kind}", "ok" if rc == 0 else "info")
                    else:
                        self.logs.emit(f"[{'完成' if rc == 0 else f'退出码 {rc}'}] {kind}", "ok" if rc == 0 else "warn")
                    is_owner = False
                    with self._lock:
                        if self._proc is proc:
                            self._proc = None
                            self._active_kind = ""
                            is_owner = True
                    if is_owner and needs_serial:
                        self.bus.release_from_external_job(auto_reconnect=rc == 0 and self._should_auto_reconnect())

            threading.Thread(target=_pump, daemon=True).start()
            return self.status()
        except Exception:
            with self._lock:
                self._starting = False
                if self._proc is None:
                    self._active_kind = ""
                    self._needs_serial = False
            if acquired_serial:
                self.bus.release_from_external_job(auto_reconnect=False)
            raise

    def stop(self, *, emergency: bool = False) -> dict[str, Any]:
        with self._lock:
            self._stop_epoch += 1
            proc = self._proc
            drives_arm = self._needs_serial or self._active_kind == "test_leader"
        if proc is None or proc.poll() is not None:
            return self.status()
        self.logs.emit(f"⏹ 正在停止外部任务 {self._active_kind}...", "warn")
        try:
            if emergency and drives_arm:
                proc.kill()
            elif os.name == "nt":
                proc.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                proc.send_signal(signal.SIGINT)
        except Exception:
            try:
                proc.terminate()
            except Exception:
                pass
        return self.status()


# ============================================================================
# FastAPI 应用工厂（便于离线单元测试注入 Mock Bus）
# ============================================================================


def create_app(
    bus_manager: NexArmBusManager | None = None,
    *,
    auto_connect_on_startup: bool = True,
    exit_on_window_close: bool = False,
    audit_log_path: Path | None = DEFAULT_AUDIT_LOG_PATH,
) -> FastAPI:
    log_hub = LogHub()
    audit_lock = threading.Lock()

    def _record_audit(endpoint: str, status: str, payload: dict[str, Any], detail: str = "") -> None:
        """Persist every button request & rejection for cross-restart forensics."""
        entry = {
            "ts": datetime.now().isoformat(timespec="milliseconds"),
            "endpoint": endpoint,
            "status": status,
            "payload": payload,
            "detail": detail,
        }
        if status == "rejected":
            log_hub.emit(f"[请求拒绝] {endpoint}: {detail} (参数={payload})", "warn")
        else:
            log_hub.emit(f"[请求受理] {endpoint}: {detail or '已进入异步队列'} (参数={payload})", "cmd")
        if audit_log_path is not None:
            try:
                with audit_lock:
                    audit_log_path.parent.mkdir(parents=True, exist_ok=True)
                    with audit_log_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            except Exception:
                pass
    bus = bus_manager or NexArmBusManager(log_callback=log_hub.emit)
    if bus._log_cb is None:
        bus._log_cb = log_hub.emit
    shutdown_flag = threading.Event()
    pool = CameraPool(lambda: shutdown_flag.is_set() or jobs.status()["uses_camera"])
    photos = PhotoService(bus, log_hub)
    midpoint = MidpointWizard(bus)
    jobs = ExternalJobManager(
        bus,
        log_hub,
        shutdown_flag=shutdown_flag,
        on_release_cameras=pool.release,
        reconnect_blocked=lambda: midpoint.session is not None,
    )
    ws_state_lock = threading.Lock()
    ws_clients = {"telemetry": 0, "had_client": False}
    close_timer: dict[str, threading.Timer | None] = {"t": None}

    def _trigger_graceful_exit() -> None:
        shutdown_flag.set()
        bus.estop()
        jobs.stop(emergency=True)
        srv = getattr(app.state, "uvicorn_server", None)
        if srv is not None:
            srv.should_exit = True

    def _on_telemetry_ws_open() -> None:
        with ws_state_lock:
            ws_clients["telemetry"] += 1
            ws_clients["had_client"] = True
            t = close_timer["t"]
            if t is not None:
                t.cancel()
                close_timer["t"] = None

    def _on_telemetry_ws_close() -> None:
        with ws_state_lock:
            ws_clients["telemetry"] = max(0, ws_clients["telemetry"] - 1)
            should_schedule = (
                bool(getattr(app.state, "exit_on_window_close", False))
                and ws_clients["had_client"]
                and ws_clients["telemetry"] == 0
                and not shutdown_flag.is_set()
            )
            if should_schedule:
                t = close_timer["t"]
                if t is not None:
                    t.cancel()

                def _check_and_exit() -> None:
                    with ws_state_lock:
                        if ws_clients["telemetry"] == 0 and not shutdown_flag.is_set():
                            _trigger_graceful_exit()

                # 留 2.0s 缓冲以兼容 F5 刷新页面；真正关闭窗口后自动优雅退出释放串口
                nt = threading.Timer(2.0, _check_and_exit)
                nt.daemon = True
                close_timer["t"] = nt
                nt.start()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        log_hub.emit("NexArm Industrial Studio 硬件网关已启动。", "ok")
        if auto_connect_on_startup and midpoint.session is None:
            log_hub.emit("等待确认 PC 控制权。未自动打开串口或切换无线模式。", "info")
        try:
            yield
        finally:
            shutdown_flag.set()
            with ws_state_lock:
                t = close_timer["t"]
                if t is not None:
                    t.cancel()
                    close_timer["t"] = None
            photos.close()
            bus.estop()
            jobs.stop(emergency=True)
            bus.shutdown()
            pool.release()

    app = FastAPI(title="NexArm Industrial Studio", version="1.0.0", lifespan=lifespan)
    app.include_router(vision_router(pool, lambda: launcher_core.read_nexarm_yaml(launcher_core.TELEOP_YAML), bus, log_hub))
    app.include_router(photos.router)
    # Never queue stale requests behind a control handoff, reset or calibration.
    writes = 0
    transitioning = False
    wizard_path = "/api/calibration/midpoint"
    movement_paths = {
        "/api/motion/jog", "/api/motion/gripper", "/api/motion/move-pose", "/api/motion/test-arm",
        "/api/trajectories/record/start", "/api/trajectories/play", "/api/photo-pose/execute",
    }

    @app.middleware("http")
    async def guard_control(request, call_next):
        nonlocal writes, transitioning
        path = request.url.path.rstrip("/")
        if request.method in ("GET", "OPTIONS", "HEAD") or path in (
            "/api/motion/estop", "/api/jobs/stop", "/api/shutdown", "/api/follower/pulse",
        ):
            return await call_next(request)
        reset = path == "/api/motion/reset-estop"
        board = bus.get_snapshot().get("firmware")
        if path in movement_paths:
            requested = request.headers.get("X-NexArm-Session")
            if requested != (str(board["session"]) if board else None):
                return JSONResponse({"detail": "控制会话已变化，旧动作请求已拒绝"}, status_code=409)
            if board and not bus.owns_control(request.headers.get("X-NexArm-Page")):
                return JSONResponse({"detail": "请在本次申请上电的页面操作"}, status_code=409)
        if path == wizard_path and board:
            return JSONResponse({"detail": "v1 控制期间不能交给原厂校准工具"}, status_code=409)
        exclusive = path in {wizard_path, "/api/sync-mode", "/api/connect", "/api/disconnect", "/api/follower/control",
                             "/api/ports/probe", "/api/config/hardware"} or reset or (
                                 board is not None and path == "/api/motion/torque"
                             )
        if transitioning or (exclusive and writes) or (midpoint.session and path != wizard_path and not reset):
            return JSONResponse({"detail": "串口交接或操作进行中，请等待完成或退出中位校准"}, status_code=409)
        if exclusive and jobs.status()["running"]:
            return JSONResponse({"detail": "外部任务仍在运行，请等待退出"}, status_code=409)
        writes += 1
        transitioning = exclusive
        try:
            return await call_next(request)
        finally:
            writes -= 1
            if exclusive:
                transitioning = False

    def telemetry(page: PulseWindow | None = None) -> dict[str, Any]:
        return {**bus.get_snapshot(page), "midpoint": midpoint.session}

    app.state.shutdown_flag = shutdown_flag
    app.state.uvicorn_server = None
    app.state.exit_on_window_close = exit_on_window_close
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # 挂载官方 URDF + 11 个 STL 模型静态资源（独立前缀 /urdf，避免与 Vite /assets 冲突）
    if URDF_DIR.is_dir():
        app.mount("/urdf", StaticFiles(directory=str(URDF_DIR)), name="urdf-assets")

    # ---- 健康与总览状态 ----

    @app.get("/api/health")
    def api_health() -> dict[str, Any]:
        tele = launcher_core.read_nexarm_yaml(launcher_core.TELEOP_YAML)
        sort_cfg = qt.load_sorting_config(bus.config_path)
        datasets = [{"repo_id": d.repo_id, "root": str(d.root)} for d in launcher_core.discover_local_datasets()]
        policies = [{"label": p.label, "path": str(p.path)} for p in launcher_core.discover_trained_policies()]
        return {
            "status": "ok",
            "python": sys.executable,
            "telemetry": telemetry(),
            "job": jobs.status(),
            "yaml": {
                "follower_port": tele.follower_port,
                "leader_port": tele.leader_port,
                "front_cam": tele.front_cam or "0",
                "wrist_cam": tele.wrist_cam or "1",
                "fps": int(tele.fps) if str(tele.fps).isdigit() else 30,
            },
            "sorting_config": sort_cfg,
            "datasets": datasets,
            "policies": policies,
            "calibration": bus.get_calibration(),
            "lightbox": bus.get_lightbox_config(),
        }

    @app.get("/api/telemetry")
    def api_telemetry() -> dict[str, Any]:
        return telemetry()

    @app.post(wizard_path)
    def api_midpoint(req: MidpointRequest) -> dict[str, Any]:
        try:
            if req.action == "begin":
                if midpoint.session:
                    raise RuntimeError("已有中位校准会话")
                if jobs.status()["running"] or bus.get_snapshot()["state"] != "IDLE_MONITOR":
                    raise RuntimeError("请先停止运动或外部任务并连接从臂")
                with photos.lock:
                    photos.invalidate()
            midpoint.apply(req)
            _record_audit(wizard_path, "accepted", {"action": req.action}, "中位校准向导状态已更新")
            return telemetry()
        except (RuntimeError, OSError) as exc:
            _record_audit(wizard_path, "rejected", {"action": req.action}, str(exc))
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/motion/read-position")
    def api_read_position() -> dict[str, Any]:
        try:
            result = bus.read_position()
            _record_audit("/api/motion/read-position", "accepted", {}, "已读取从臂六轴位置（CMD 96）")
            return result
        except RuntimeError as exc:
            _record_audit("/api/motion/read-position", "rejected", {}, str(exc))
            raise HTTPException(409, str(exc)) from exc

    # ---- 串口连接与智能识别 ----

    @app.post("/api/connect")
    def api_connect(req: ConnectRequest) -> dict[str, Any]:
        try:
            result = bus.connect(req.follower_port, req.leader_port,
                                 connect_leader=req.connect_leader, confirmed_pc=req.confirmed_pc,
                                 firmware_v1=req.firmware_v1)
            if not result["follower_connected"]:
                raise RuntimeError(result["error"] or "从臂连接失败")
            _record_audit("/api/connect", "accepted", req.model_dump(),
                          "v1 只读连接" if req.firmware_v1 else "已确认 PC 接管")
            return result
        except Exception as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/disconnect")
    def api_disconnect() -> dict[str, Any]:
        return bus.disconnect()

    @app.post("/api/ports/probe")
    def api_probe_ports() -> dict[str, Any]:
        if jobs.status()["running"]:
            raise HTTPException(status_code=409, detail="当前有外部任务正在运行，无法探测串口。")
        snapshot = bus.get_snapshot()
        if snapshot["estop"] or snapshot["state"] != "DISCONNECTED" or snapshot["sync_mode"] == "released":
            raise HTTPException(409, "请在未急停、未交给无线且串口已断开的状态下识别")
        detected_followers: list[str] = []
        detected_leaders: list[str] = []
        try:
            probe = launcher_core.EnvProbeResult(python_exe=Path(sys.executable), env_name="nexarm", ok=True)
            rows = launcher_core.auto_probe_nexarm_ports(probe)
            for r in rows:
                role = r.get("role")
                port = str(r.get("port") or "").strip()
                if role == "follower" and port:
                    detected_followers.append(port)
                elif role == "leader" and port:
                    detected_leaders.append(port)
                log_hub.emit(
                    f"串口探测 {port}: {role} ({r.get('detail')})",
                    "ok" if role in ("leader", "follower") else "info",
                )

            has_ambiguous_port = any(r.get("role") == "ambiguous" for r in rows)
            ambiguous = len(detected_followers) > 1 or len(detected_leaders) > 1 or has_ambiguous_port
            detected_follower = detected_followers[0] if len(detected_followers) == 1 else None
            detected_leader = detected_leaders[0] if len(detected_leaders) == 1 else None
            same_port = bool(detected_follower and detected_leader and detected_follower.upper() == detected_leader.upper())

            if ambiguous or same_port:
                log_hub.emit("⚠️ 探测结果存在歧义或未确认端口，未自动覆盖 YAML，请人工核对端口。", "warn")
            elif detected_follower and detected_leader and not bus.get_snapshot()["estop"]:
                bus.update_ports(follower_port=detected_follower, leader_port=detected_leader)
                updated = launcher_core.sync_hardware_to_all_yamls(
                    follower_port=detected_follower,
                    leader_port=detected_leader,
                )
                log_hub.emit(
                    f"✓ 已自动更新串口配置：从臂={detected_follower or '未变'} / 主臂={detected_leader or '未变'} "
                    f"(同步 YAML: {', '.join(updated) or '已一致'})",
                    "ok",
                )
            return {
                "ports": rows,
                "follower_port": detected_follower,
                "leader_port": detected_leader,
                "ambiguous": ambiguous or same_port,
            }
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/config/hardware")
    def api_save_hardware_config(req: HardwareConfigPayload) -> dict[str, Any]:
        prev = bus.get_snapshot()
        prev_f = prev["follower_port"]
        new_f = req.follower_port.strip()
        new_l = req.leader_port.strip()
        if new_f and new_l and new_f.upper() == new_l.upper():
            raise HTTPException(status_code=400, detail=f"从臂串口与主臂串口不能相同 ({new_f})！")

        if (new_f, new_l) != (prev_f, prev["leader_port"]) and prev["follower_connected"]:
            raise HTTPException(409, "请先断开机械臂再更换串口")
        updated = launcher_core.sync_hardware_to_all_yamls(
            follower_port=new_f,
            leader_port=new_l,
            front_cam=req.front_cam,
            wrist_cam=req.wrist_cam,
            fps=req.fps,
        )
        cfg = qt.load_sorting_config(bus.config_path)
        limits = [list(p) for p in qt.get_joint_limits(cfg)]
        limits[1][1] = max(1500, min(4095, int(req.id2_max_limit)))
        cfg["joint_limits"] = limits
        cfg["open_gripper"] = max(qt.GRIPPER_MIN, min(qt.GRIPPER_MAX, int(req.open_gripper)))
        qt.save_sorting_config(cfg, bus.config_path)
        bus.reload_config_limits()
        bus.update_ports(follower_port=new_f, leader_port=new_l)

        log_hub.emit(
            f"✓ 已保存硬件配置 (从臂={new_f}, 主臂={new_l}) 并同步 YAML ({', '.join(updated) or '已一致'})，软限位 ID2≤{limits[1][1]}。",
            "ok",
        )
        return {
            "updated_yamls": updated,
            "joint_limits": limits,
            "open_gripper": cfg["open_gripper"],
            "telemetry": bus.get_snapshot(),
        }

    # ---- 安全急停 / 同步模式 / 运动控制 ----

    @app.post("/api/motion/estop")
    def api_estop() -> dict[str, Any]:
        snap = bus.estop()
        jobs.stop(emergency=True)
        _record_audit("/api/motion/estop", "accepted", {}, snap["motion_label"])
        return snap

    @app.post("/api/follower/pulse")
    def api_follower_pulse(req: FollowerPulse) -> dict[str, bool]:
        return {"ok": bus.follower_pulse(req.session, req.page_id, req.pulse_token)}

    @app.post("/api/follower/control")
    def api_follower_control(req: FollowerControl) -> dict[str, Any]:
        try:
            with photos.lock:
                photos.invalidate()
                result = bus.follower_control(**req.model_dump())
            _record_audit("/api/follower/control", "accepted", {"action": req.action},
                          f"v1 · {result['firmware']['mode']}")
            return result
        except (RuntimeError, ValueError) as exc:
            _record_audit("/api/follower/control", "rejected", {"action": req.action}, str(exc))
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/motion/reset-estop")
    def api_reset_estop() -> dict[str, Any]:
        try:
            return bus.reset_estop()
        except Exception as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/sync-mode")
    def api_sync_mode(req: SyncModeRequest) -> dict[str, Any]:
        try:
            with photos.lock:
                if jobs.status()["running"]:
                    raise RuntimeError("请先停止外部任务")
                if not req.confirmed:
                    raise RuntimeError(qt.SYNC_UNSUPPORTED)
                photos.invalidate()
                result = bus.switch_sync_mode(req.mode, confirmed=req.confirmed)
            _record_audit("/api/sync-mode", "accepted", req.model_dump(), "PC 串口交接完成，未发送无线指令")
            return result
        except RuntimeError as exc:
            _record_audit("/api/sync-mode", "rejected", req.model_dump(), str(exc))
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/motion/torque")
    def api_torque(req: TorqueRequest) -> dict[str, Any]:
        payload = {"enable": req.enable}
        try:
            res = bus.set_torque(**req.model_dump())
            _record_audit("/api/motion/torque", "accepted", payload, "已下发 CMD 98 力矩指令")
            return res
        except Exception as exc:
            _record_audit("/api/motion/torque", "rejected", payload, str(exc))
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/motion/jog")
    def api_jog(req: JogRequest) -> dict[str, Any]:
        payload = {"ticks": [int(round(v)) for v in req.ticks], "duration_s": req.duration_s}
        try:
            res = bus.jog_to(req.ticks, duration_s=req.duration_s)
            _record_audit("/api/motion/jog", "accepted", payload, "已受理点动请求（异步执行中）")
            return res
        except Exception as exc:
            _record_audit("/api/motion/jog", "rejected", payload, str(exc))
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/motion/gripper")
    def api_gripper(req: GripperRequest) -> dict[str, Any]:
        payload = {"action": req.action, "value": req.value}
        try:
            res = bus.set_gripper(req.action, req.value)
            _record_audit("/api/motion/gripper", "accepted", payload, "已受理夹爪动作请求")
            return res
        except Exception as exc:
            _record_audit("/api/motion/gripper", "rejected", payload, str(exc))
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/motion/move-pose")
    def api_move_pose(req: MovePoseRequest) -> dict[str, Any]:
        payload = {"pose": req.pose, "gripper_mode": req.gripper_mode, "via_transfer": req.via_transfer}
        try:
            res = bus.move_named_pose(req.pose, gripper_mode=req.gripper_mode, via_transfer=req.via_transfer)
            _record_audit("/api/motion/move-pose", "accepted", payload, "已受理点位移动请求")
            return res
        except ValueError as exc:
            _record_audit("/api/motion/move-pose", "rejected", payload, str(exc))
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            _record_audit("/api/motion/move-pose", "rejected", payload, str(exc))
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/motion/save-pose")
    def api_save_pose(req: SavePoseRequest) -> dict[str, Any]:
        return bus.save_current_pose(req.pose)

    @app.post("/api/motion/test-arm")
    def api_test_arm(req: TestArmRequest) -> dict[str, Any]:
        raw_payload = {
            "target": req.target,
            "profile": req.profile,
            "include_base": req.include_base,
        }
        # 明确拒绝缺少 profile 的旧版缓存页面请求，禁止静默回退为 full 完整动作
        if req.profile is None or not str(req.profile).strip():
            msg = "请求缺少 profile 参数（疑似旧版缓存页面），已拒绝执行！请按 Ctrl+F5 强制刷新工控台页面后再试。"
            _record_audit("/api/motion/test-arm", "rejected", raw_payload, msg)
            raise HTTPException(status_code=400, detail=msg)
        norm = str(req.profile).strip().lower().replace("-", "_")
        if norm not in ("two_axis", "full"):
            msg = f"无效的 profile 参数 `{req.profile}`（仅支持 two_axis / full），已拒绝执行。"
            _record_audit("/api/motion/test-arm", "rejected", raw_payload, msg)
            raise HTTPException(status_code=400, detail=msg)

        prof = "two-axis" if norm == "two_axis" else "full"
        if req.target == "leader":
            # 主臂分轴自检独立在主臂串口运行，无需释放从臂串口
            l_port = bus.get_snapshot()["leader_port"]
            cmd = [
                sys.executable,
                str(launcher_core.QUICK_TEST_SCRIPT),
                "test-leader",
                f"--port={l_port}",
                f"--profile={prof}",
                "--smooth-demo",
                "-y",
            ]
            if req.include_base and prof == "full":
                cmd.append("--include-base")
            try:
                res = jobs.start("test_leader", cmd, needs_serial=False)
                _record_audit("/api/motion/test-arm", "accepted", {**raw_payload, "port": l_port}, f"已受理主臂自检 ({prof})")
                return res
            except Exception as exc:
                _record_audit("/api/motion/test-arm", "rejected", {**raw_payload, "port": l_port}, str(exc))
                raise HTTPException(status_code=409, detail=str(exc)) from exc
        f_port = bus.get_snapshot()["follower_port"]
        try:
            res = bus.test_follower_gentle(
                amplitude=req.amplitude,
                lift_ticks=req.lift,
                profile=prof,
                include_base=req.include_base,
            )
            _record_audit("/api/motion/test-arm", "accepted", {**raw_payload, "port": f_port}, f"已受理从臂自检 ({prof})")
            return res
        except Exception as exc:
            _record_audit("/api/motion/test-arm", "rejected", {**raw_payload, "port": f_port}, str(exc))
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    # ---- 轨迹列表 / 详情（含 3D 预览点云）/ 录制 / 回放 ----

    @app.get("/api/trajectories")
    def api_list_trajectories() -> dict[str, Any]:
        items = qt.list_trajectories(bus.traj_dir)
        return {
            "trajectories": [
                {
                    "name": t["name"],
                    "mode": t["mode"],
                    "fps": t["fps"],
                    "frame_count": t["frame_count"],
                    "duration_s": t["duration_s"],
                    "created_at": t["created_at"],
                    "start_pose": t["start_pose"],
                    "end_pose": t["end_pose"],
                }
                for t in items
            ]
        }

    @app.get("/api/trajectories/{name}")
    def api_get_trajectory(name: str) -> dict[str, Any]:
        try:
            traj = qt.load_trajectory(name, bus.traj_dir)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        cal = bus.get_calibration()
        # 均匀抽样严格 <= 180 帧，必含首尾两帧，保证 3D 虚影动画与时间轴一致
        frames = traj["frames"]
        max_preview = 180
        if len(frames) <= max_preview:
            sampled = list(frames)
        else:
            last_idx = len(frames) - 1
            indices = [int(round(k * last_idx / (max_preview - 1))) for k in range(max_preview)]
            sampled = [frames[i] for i in indices]
        urdf_frames = [ticks_to_urdf_joints(f, cal) for f in sampled]
        return {
            "name": traj["name"],
            "fps": traj["fps"],
            "frame_count": len(frames),
            "duration_s": traj["duration_s"],
            "sampled_ticks": sampled,
            "sampled_urdf": urdf_frames,
        }

    @app.post("/api/trajectories/record/start")
    def api_record_start(req: StartRecordRequest) -> dict[str, Any]:
        try:
            return bus.start_record_trajectory(req.name, mode=req.mode, fps=req.fps)
        except Exception as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/trajectories/record/stop")
    def api_record_stop() -> dict[str, Any]:
        return bus.stop_record_trajectory()

    @app.post("/api/trajectories/play")
    def api_play_traj(req: PlayTrajectoryRequest) -> dict[str, Any]:
        try:
            return bus.play_trajectory(
                req.name,
                reverse=req.reverse,
                speed=req.speed,
                gripper_mode=req.gripper_mode,
                play_hz=req.play_hz,
                force_bridge=req.force_bridge,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    # ---- URDF 数字孪生零位校准 ----

    @app.get("/api/urdf/calibration")
    def api_get_cal() -> dict[str, Any]:
        return bus.get_calibration()

    @app.post("/api/urdf/calibration")
    def api_set_cal(req: CalibrationPayload) -> dict[str, Any]:
        return bus.update_calibration(req.model_dump())

    @app.get("/api/lightbox/config")
    def api_get_lightbox() -> dict[str, Any]:
        return bus.get_lightbox_config()

    @app.post("/api/lightbox/config")
    def api_set_lightbox(req: LightboxConfigPayload) -> dict[str, Any]:
        return bus.update_lightbox_config(req.model_dump())

    # ---- 外部作业管理（遥操作 / 采集 / 训练 / 推理 / 玉石联动） ----

    @app.get("/api/jobs/status")
    def api_job_status() -> dict[str, Any]:
        return jobs.status()

    @app.post("/api/jobs/start")
    def api_job_start(req: ExternalJobRequest) -> dict[str, Any]:
        py = sys.executable
        p = req.params
        kind = req.kind
        try:
            if kind == "teleop":
                cmd = [py, "-m", "lerobot.scripts.lerobot_teleoperate", "--config_path=examples/nexarm/teleoperate.yaml"]
                if "display_data" in p:
                    cmd.append(f"--display_data={'true' if p['display_data'] else 'false'}")
                return jobs.start(kind, cmd, needs_serial=True, uses_camera=True)
            if kind == "record":
                cmd = [
                    py,
                    "-m",
                    "lerobot.scripts.lerobot_record",
                    "--config_path=examples/nexarm/record.yaml",
                    f"--dataset.repo_id={p.get('repo_id', 'local/nexarm_pick')}",
                    f"--dataset.num_episodes={p.get('num_episodes', 50)}",
                    f"--dataset.episode_time_s={p.get('episode_time_s', 10)}",
                    f"--dataset.reset_time_s={p.get('reset_time_s', 5)}",
                    f"--dataset.single_task={p.get('task', 'pick up the jade stone')}",
                    "--dataset.push_to_hub=false",
                ]
                if p.get("resume"):
                    cmd.append("--resume=true")
                return jobs.start(kind, cmd, needs_serial=True, uses_camera=True, new_console=True)
            if kind == "train":
                cmd = [
                    py,
                    "-m",
                    "lerobot.scripts.lerobot_train",
                    f"--dataset.repo_id={p.get('repo_id', 'local/nexarm_pick')}",
                    f"--policy.type={p.get('policy', 'act')}",
                    f"--policy.use_amp={'true' if p.get('use_amp', True) else 'false'}",
                    f"--dataset.image_transforms.enable={'true' if p.get('image_transforms', True) else 'false'}",
                    f"--output_dir={p.get('output_dir', 'outputs/train/nexarm_act')}",
                    f"--batch_size={p.get('batch_size', 16)}",
                    f"--steps={p.get('steps', 100000)}",
                    "--policy.push_to_hub=false",
                    "--trackio.enable=false",
                ]
                return jobs.start(kind, cmd, needs_serial=False)
            if kind == "rollout":
                cmd = [
                    py,
                    "-m",
                    "lerobot.scripts.lerobot_rollout",
                    "--config_path=examples/nexarm/inference.yaml",
                    f"--policy.path={p.get('policy_path', 'outputs/train/nexarm_act/checkpoints/last/pretrained_model')}",
                    f"--strategy.type={p.get('strategy', 'sentry')}",
                    f"--device={p.get('device', 'cuda')}",
                    f"--duration={p.get('duration', 30)}",
                    f"--robot.max_relative_target={p.get('max_relative_target', 200.0)}",
                ]
                return jobs.start(kind, cmd, needs_serial=True, uses_camera=True)
            if kind == "check_backend":
                url = str(p.get("backend_url") or "http://127.0.0.1:8000")
                return jobs.start(kind, [py, str(launcher_core.JADE_SORTING_SCRIPT), f"--backend-url={url}", "check-backend"], needs_serial=False)
            if kind == "classify_once":
                url = str(p.get("backend_url") or "http://127.0.0.1:8000")
                cam = str(p.get("camera") or "wrist")
                return jobs.start(
                    kind,
                    [py, str(launcher_core.JADE_SORTING_SCRIPT), f"--backend-url={url}", "classify-once", f"--camera={cam}"],
                    needs_serial=False,
                    uses_camera=True,
                )
            if kind == "jade_sorting":
                url = str(p.get("backend_url") or "http://127.0.0.1:8000")
                # 勾选“仅视觉演练”时严格走 --vision-only：不打开串口、不动臂、不加载 ACT、不上报台账
                if p.get("vision_only") or p.get("dry_run"):
                    cam = str(p.get("camera") or "wrist")
                    cmd = [
                        py,
                        str(launcher_core.JADE_SORTING_SCRIPT),
                        f"--backend-url={url}",
                        "run",
                        "--vision-only",
                        f"--classify-camera={cam}",
                    ]
                    return jobs.start(kind, cmd, needs_serial=False, uses_camera=True, new_console=True)
                pol = str(p.get("policy_path") or "outputs/train/nexarm_act/checkpoints/last/pretrained_model")
                cmd = [py, str(launcher_core.JADE_SORTING_SCRIPT), f"--backend-url={url}", "run", f"--policy-path={pol}"]
                return jobs.start(kind, cmd, needs_serial=True, uses_camera=True, new_console=True)
            raise ValueError(f"Unsupported job kind: {kind}")
        except Exception as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/jobs/stop")
    def api_job_stop() -> dict[str, Any]:
        return jobs.stop()


    @app.post("/api/shutdown")
    def api_shutdown() -> dict[str, Any]:
        """供启动器在 Ctrl+C 时触发优雅停机，避免 Uvicorn 打印 CancelledError 堆栈。"""
        shutdown_flag.set()
        bus.estop()
        jobs.stop(emergency=True)
        srv = getattr(app.state, "uvicorn_server", None)
        if srv is not None:
            def _stop_srv() -> None:
                time.sleep(0.05)
                srv.should_exit = True

            threading.Thread(target=_stop_srv, daemon=True).start()
        return {"status": "shutting_down"}

    # ---- WebSocket 实时遥测 (30~50Hz) 与日志流 ----

    @app.websocket("/ws/telemetry")
    async def ws_telemetry(ws: WebSocket, page_id: str | None = Query(None, pattern=PAGE_ID_PATTERN)) -> None:
        await ws.accept()
        page = bus.open_page(page_id) if page_id else None
        _on_telemetry_ws_open()
        try:
            while not shutdown_flag.is_set():
                payload = telemetry(page)
                payload["job"] = jobs.status()
                await ws.send_json(payload)
                await asyncio.sleep(0.025)  # 40 Hz 稳定推送
        except (WebSocketDisconnect, asyncio.CancelledError):
            return
        except Exception:
            return
        finally:
            if page:
                bus.close_page(page)
            _on_telemetry_ws_close()

    @app.websocket("/ws/logs")
    async def ws_logs(ws: WebSocket) -> None:
        await ws.accept()
        recent = log_hub.recent(60)
        last_id = recent[-1]["id"] if recent else 0
        try:
            for item in recent:
                if shutdown_flag.is_set():
                    return
                await ws.send_json(item)
            while not shutdown_flag.is_set():
                fresh = log_hub.since(last_id)
                for item in fresh:
                    await ws.send_json(item)
                    last_id = item["id"]
                await asyncio.sleep(0.12)
        except (WebSocketDisconnect, asyncio.CancelledError):
            return
        except Exception:
            return

    # ---- 托管前端生产构建产物 (SPA) ----

    if FRONTEND_DIST.is_dir():
        assets_dir = FRONTEND_DIST / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="spa-assets")

        @app.get("/", include_in_schema=False)
        def serve_index():
            return FileResponse(
                FRONTEND_DIST / "index.html",
                headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
            )
    else:

        @app.get("/", include_in_schema=False)
        def serve_placeholder():
            return JSONResponse(
                {
                    "status": "backend_ready",
                    "message": "NexArm Studio 后端已运行，请先执行 `npm run build` 构建 studio/frontend/dist 或启动 Vite 开发服务。",
                }
            )

    return app


app = create_app(auto_connect_on_startup=True)


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="NexArm Industrial Studio 硬件网关服务")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--exit-on-window-close",
        action="store_true",
        help="当所有前端桌面窗口关闭后自动优雅退出并释放串口",
    )
    args = parser.parse_args()
    app.state.exit_on_window_close = bool(args.exit_on_window_close)
    config = uvicorn.Config(
        app,
        host=args.host,
        port=args.port,
        log_level="warning",
        timeout_graceful_shutdown=1,
    )
    server = uvicorn.Server(config)
    app.state.uvicorn_server = server
    try:
        server.run()
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
