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
import logging
import os
import secrets
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime
from logging.handlers import QueueHandler, QueueListener
from pathlib import Path
from queue import SimpleQueue
from typing import Any, Callable, Literal

import uvicorn
from dotenv import dotenv_values
from fastapi import Body, FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

STUDIO_ROOT = Path(__file__).resolve().parents[1]
FINSH_ROOT = STUDIO_ROOT.parent
if str(FINSH_ROOT) not in sys.path:
    sys.path.insert(0, str(FINSH_ROOT))
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from backend import seg_data, seg_runtime, seg_train  # noqa: E402
from backend.photo_pose import PhotoService  # noqa: E402
from backend.follower_v1 import MODE_LABELS, PAGE_ID_PATTERN, PulseWindow, device_error, parse_mac  # noqa: E402
from backend.instance import TITLE, gateway_lock  # noqa: E402
from backend.mechanical import PREFIX as MECHANICAL_PREFIX, mechanical_router  # noqa: E402
from backend.color_sort import PREFIX as SORT_PREFIX, ColorSort, SceneType  # noqa: E402
from backend.board_model import PrintedLayout  # noqa: E402
from backend.pairing import read_pairing, write_pairing  # noqa: E402
from backend.vision import CameraPool, vision_router  # noqa: E402
from backend.pick_capture import (  # noqa: E402
    BUSY as PICK_BUSY,
    FastPickStart,
    PickExport,
    PickRecorder,
    PickSegment,
    PickStart,
    PickStop,
)
from backend.pick_dataset import inspect_dataset  # noqa: E402
import nexarm as launcher_core  # noqa: E402
from backend.bus_manager import (  # noqa: E402
    MOUNT_HALF_X_MM,
    MOUNT_HALF_Y_MM,
    URDF_DIR,
    NexArmBusManager,
    TakeoverBlocked,
    qt,
    ticks_to_urdf_joints,
)

FRONTEND_DIST = STUDIO_ROOT / "frontend" / "dist"
PROJECT_ENV = (FINSH_ROOT.parent.parent if FINSH_ROOT.parent.name == "robot" else FINSH_ROOT) / ".env"
DEFAULT_AUDIT_LOG_PATH = STUDIO_ROOT / "logs" / "studio_audit.jsonl"
DEFAULT_PAIRING_PATH = STUDIO_ROOT / "data" / "follower_pairing.json"
_LOG = logging.getLogger(__name__)
_CAMERA_LOG = logging.getLogger("nexarm.camera")


def _gateway_notice(message: str) -> None:
    """Keep lifecycle events visible after the window and its in-memory log are gone."""
    _LOG.warning("%s [Studio 网关] %s", datetime.now().isoformat(timespec="milliseconds"), message)


# ============================================================================
# Pydantic 请求模型
# ============================================================================


class PortProbeRequest(BaseModel):
    query_status: bool = Field(False, strict=True)
    confirmed_nexarm_only: bool = Field(False, strict=True)


class ConnectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    firmware_v1: bool = Field(True, strict=True, json_schema_extra={"const": True})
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
    handover_id: str | None = Field(None, pattern=PAGE_ID_PATTERN)


class FollowerPulse(BaseModel):
    session: int = Field(strict=True, ge=0)
    page_id: str | None = Field(None, pattern=PAGE_ID_PATTERN)
    pulse_token: str | None = Field(None, max_length=64)


class FollowerControl(FollowerPulse):
    action: str = Field(pattern="^(unlock|pc|idle|listen|follow)$")
    confirmed: bool = Field(False, strict=True)
    mac: str = ""
    handover_id: str | None = Field(None, pattern=PAGE_ID_PATTERN)


class FollowerPreflight(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session: int = Field(strict=True, ge=0)
    page_id: str = Field(pattern=PAGE_ID_PATTERN)
    pulse_token: str = Field(min_length=1, max_length=64)
    handover_id: str | None = Field(None, pattern=PAGE_ID_PATTERN)


class CancelHandover(BaseModel):
    handover_id: str = Field(pattern=PAGE_ID_PATTERN)
    page_id: str = Field(pattern=PAGE_ID_PATTERN)


class PairingRequest(BaseModel):
    mac: str
    confirmed: bool = Field(False, strict=True)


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
    mode: str = Field("teleop", pattern="^(teleop|leader)$")
    fps: int = 60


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
    base_plate_half_x_mm: float = MOUNT_HALF_X_MM
    base_plate_half_y_mm: float = MOUNT_HALF_Y_MM


class HardwareConfigPayload(BaseModel):
    follower_port: str
    leader_port: str
    front_cam: str = "0"
    wrist_cam: str = "1"
    fps: int = 30
    id2_max_limit: int = 4095
    open_gripper: int = 1550


class UsbRebindPayload(BaseModel):
    mode: Literal["auto", "manual"] = "auto"


def camera_id(value: str, name: str) -> str:
    """Canonical OpenCV device number for all three hardware YAML files."""
    value = value.strip()
    if not value.isascii() or not value.isdigit() or len(value) > 10 or int(value) > 2**31 - 1:
        raise HTTPException(400, f"{name}摄像头 ID 必须是非负整数")
    return str(int(value))


def hardware_yaml(tele: launcher_core.NexArmYamlSummary) -> dict[str, Any]:
    """Expose the same persisted settings on startup and after saving."""
    return {
        "follower_port": tele.follower_port,
        "leader_port": tele.leader_port,
        "front_cam": tele.front_cam or "0",
        "wrist_cam": tele.wrist_cam or "1",
        "fps": int(tele.fps) if str(tele.fps).isdigit() else 30,
    }


class ExternalJobRequest(BaseModel):
    kind: str = Field(..., pattern="^(train|yolo_train|jade_sorting|check_backend|classify_once)$")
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
    """Runs training and vision jobs only. Studio never hands off the arm ports."""

    def __init__(self, log_hub: LogHub, *, on_release_cameras: Any | None = None) -> None:
        self.logs = log_hub
        self._on_release_cameras = on_release_cameras
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._starting: bool = False
        self._stop_epoch = 0
        self._uses_camera = False
        self._active_kind: str = ""

    def status(self) -> dict[str, Any]:
        with self._lock:
            running = self._starting or self._proc is not None
            return {
                "running": running,
                "uses_camera": running and self._uses_camera,
                "kind": self._active_kind if running else "",
                "pid": self._proc.pid if (self._proc is not None and self._proc.poll() is None) else None,
            }

    def start(
        self,
        kind: str,
        cmd: list[str],
        *,
        uses_camera: bool = False,
        new_console: bool = False,
        on_exit: Callable[[int, bool], None] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if self._starting or self._proc is not None:
                raise RuntimeError(f"已有外部任务正在运行：{self._active_kind}，请先停止。")
            if kind not in {"train", "yolo_train", "check_backend", "classify_once", "jade_sorting"}:
                raise RuntimeError("当前模式禁止外部任务直接控制机械臂")
            if kind == "jade_sorting" and "--vision-only" not in cmd:
                raise RuntimeError("当前模式外部分拣任务仅支持视觉演练")
            epoch = self._stop_epoch
            self._starting = True
            self._active_kind = kind

            self._uses_camera = uses_camera

        def launch(**kwargs):
            # Publish the process atomically with respect to stop(). A request
            # cancelled during camera handoff must never spawn afterwards.
            with self._lock:
                if epoch != self._stop_epoch:
                    raise RuntimeError("任务启动已取消")
                self._proc = subprocess.Popen(cmd, cwd=str(FINSH_ROOT), **kwargs)
                self._starting = False
                return self._proc

        try:
            if uses_camera and self._on_release_cameras is not None:
                self._on_release_cameras()
            self.logs.emit(f"▶ 启动任务 [{kind}]: {' '.join(cmd)}", "cmd")

            if new_console and os.name == "nt":
                proc = launch(creationflags=subprocess.CREATE_NEW_CONSOLE)

                def _watch_console() -> None:
                    rc = proc.wait()
                    self.logs.emit(f"[{'完成' if rc == 0 else f'退出码 {rc}'}] 独立终端任务 {kind}", "ok" if rc == 0 else "warn")
                    with self._lock:
                        if self._proc is proc:
                            self._proc = None
                            self._active_kind = ""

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
                try:
                    assert proc.stdout is not None
                    for raw in proc.stdout:
                        line = raw.strip()
                        if not line:
                            continue
                        lvl = "info"
                        if "⚠️" in line or "[警告]" in line:
                            lvl = "warn"
                        elif "Error" in line or "Traceback" in line or "[错误]" in line or "[失败]" in line:
                            lvl = "err"
                        elif "✓" in line or "完成" in line:
                            lvl = "ok"
                        self.logs.emit(line, lvl)
                    rc = proc.wait()
                except Exception as exc:
                    self.logs.emit(f"[任务异常] {kind}: {exc}", "err")
                finally:
                    # Keep the exclusive slot through model verification and registration.
                    if on_exit is not None:
                        try:
                            on_exit(rc, epoch != self._stop_epoch)
                        except Exception as exc:
                            rc = -1
                            self.logs.emit(f"分割模型登记失败：{exc}", "err")
                    self.logs.emit(f"[{'完成' if rc == 0 else f'退出码 {rc}'}] {kind}", "ok" if rc == 0 else "warn")
                    with self._lock:
                        if self._proc is proc:
                            self._proc = None
                            self._active_kind = ""

            threading.Thread(target=_pump, daemon=True).start()
            return self.status()
        except Exception:
            with self._lock:
                self._starting = False
                if self._proc is None:
                    self._active_kind = ""
            raise

    def stop(self) -> dict[str, Any]:
        with self._lock:
            self._stop_epoch += 1
            proc = self._proc
            kind = self._active_kind
        if proc is None or proc.poll() is not None:
            return self.status()
        self.logs.emit(f"⏹ 正在停止外部任务 {kind}...", "warn")
        if os.name == "nt" and kind == "yolo_train":
            # The Windows venv redirector launches a second Python process. During
            # native imports CTRL_BREAK may strand both processes and the stdout pipe.
            # Stop just this owned worker tree. The pump still finalizes the run.
            try:
                if proc.poll() is None:
                    subprocess.run(
                        [str(Path(os.environ["SystemRoot"]) / "System32" / "taskkill.exe"),
                         "/T", "/F", "/PID", str(proc.pid)],
                        timeout=5, capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW,
                        check=True,
                    )
                return self.status()
            except (KeyError, OSError, subprocess.SubprocessError) as exc:
                if proc.poll() is not None:
                    return self.status()
                self.logs.emit(f"分割训练进程未退出，尝试中断：{exc}", "warn")
        try:
            if os.name == "nt":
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


def read_default_scene(logs: LogHub) -> SceneType | None:
    """Resolve the startup preference once, without changing the process environment."""
    key = "NEXARM_DEFAULT_SCENE"
    value = os.environ.get(key)
    if value is None:
        try:
            value = dotenv_values(PROJECT_ENV, encoding="utf-8-sig", interpolate=False).get(key)
        except (OSError, UnicodeError):
            logs.emit("无法读取 .env，沿用已保存场景，无标定时显示灯箱。", "warn")
            return None
    value = (value or "").strip().lower()
    if value in ("lightbox", "灯箱"):
        return "lightbox"
    if value in ("open_table", "开放桌面"):
        return "open_table"
    if value:
        logs.emit(f"{key} 应为 lightbox 或 open_table，沿用已保存场景，无标定时显示灯箱。", "warn")
    return None


def read_default_board(logs: LogHub) -> PrintedLayout | None:
    """Apply a board preference only on startup. Never migrate a calibrated survey by renaming it."""
    key = "NEXARM_DEFAULT_BOARD"
    value = os.environ.get(key)
    if value is None:
        try:
            value = dotenv_values(PROJECT_ENV, encoding="utf-8-sig", interpolate=False).get(key)
        except (OSError, UnicodeError):
            logs.emit("无法读取底板版本，请核对工位，按 R1 加载预览。", "warn")
            return "r1"
    value = (value or "").strip().lower()
    if value in ("r1", "r2"):
        return value
    if value:
        logs.emit(f"{key} 应为 r1 或 r2，请核对工位，按 R1 加载预览。", "warn")
        return "r1"
    return None


def _usb_models(logs: LogHub) -> dict[str, str]:
    """Model hints apply only on initial setup. Physical identity wins on subsequent starts."""
    try:
        project = dotenv_values(PROJECT_ENV, encoding="utf-8-sig", interpolate=False)
    except (OSError, UnicodeError):
        logs.emit("无法读取 .env，请核对双摄设备绑定。", "warn")
        project = {}
    models = {}
    for role in ("front", "wrist"):
        key = f"NEXARM_{role.upper()}_USB_ID"
        value = os.environ.get(key, project.get(key))
        if value:
            models[role] = value.strip()
    return models


def _read_opt_in(logs: LogHub, key: str, fallback: str) -> bool:
    """Only an explicit true in the process or project .env enables an alternate workflow."""
    value = os.environ.get(key)
    if value is None:
        try:
            value = dotenv_values(PROJECT_ENV, encoding="utf-8-sig", interpolate=False).get(key)
        except (OSError, UnicodeError):
            logs.emit(f"无法读取 .env，{fallback}", "warn")
            return False
    normalized = (value or "").strip().lower()
    if normalized not in ("", "true", "false"):
        logs.emit(f"{key} 应为 true 或 false，{fallback}", "warn")
    return normalized == "true"


def read_teach_fast_mode(logs: LogHub) -> bool:
    """A missing or invalid setting must never silently discard a demonstration."""
    return _read_opt_in(logs, "NEXARM_TEACH_FAST_MODE", "抓取示教使用普通录制模式。")


def read_fault_diagnostics_mode(logs: LogHub) -> bool:
    """Detailed pre-fault trajectory snapshots are opt-in so fast teaching writes nothing by default."""
    return _read_opt_in(logs, "NEXARM_FAULT_DIAGNOSTICS", "反馈故障仅输出日志摘要，不落盘轨迹快照。")


def create_app(
    bus_manager: NexArmBusManager | None = None,
    *,
    auto_connect_on_startup: bool = True,
    exit_on_window_close: bool = False,
    audit_log_path: Path | None = DEFAULT_AUDIT_LOG_PATH,
    pairing_path: Path = DEFAULT_PAIRING_PATH,
    seg_root: Path | None = None,
) -> FastAPI:
    log_hub = LogHub()
    audit_lock = threading.Lock()

    def _record_audit(
        endpoint: str, status: str, payload: dict[str, Any], detail: str = "", *, visible: bool = True,
    ) -> None:
        """Persist every button request & rejection for cross-restart forensics."""
        entry = {
            "ts": datetime.now().isoformat(timespec="milliseconds"),
            "endpoint": endpoint,
            "status": status,
            "payload": payload,
            "detail": detail,
        }
        if visible:
            if status == "rejected":
                log_hub.emit(f"操作未完成 · {detail}", "warn")
            else:
                log_hub.emit(detail or "操作已受理", "cmd")
        if audit_log_path is not None:
            try:
                with audit_lock:
                    audit_log_path.parent.mkdir(parents=True, exist_ok=True)
                    with audit_log_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            except Exception:
                pass
    fault_diagnostics = read_fault_diagnostics_mode(log_hub)
    fault_log_dir = audit_log_path.parent if audit_log_path is not None else None
    bus = bus_manager or NexArmBusManager(
        log_callback=log_hub.emit,
        fault_log_dir=fault_log_dir,
        save_fault_snapshots=fault_diagnostics,
    )
    if bus._log_cb is None:
        bus._log_cb = log_hub.emit
    if bus_manager is not None:
        # Reusing a manager must not carry a previous gateway's opt-in or log directory forward.
        bus._fault_log_dir = fault_log_dir
        bus._save_fault_snapshots = fault_diagnostics and fault_log_dir is not None
    shutdown_flag = threading.Event()
    teach_fast = read_teach_fast_mode(log_hub)

    def camera_log(message: str, level: str) -> None:
        log_hub.emit(message, level)
        _CAMERA_LOG.log(logging.WARNING if level == "warn" else logging.INFO, message)

    pool = CameraPool(
        lambda: shutdown_flag.is_set() or jobs.status()["uses_camera"],
        read_hardware=lambda: launcher_core.read_nexarm_yaml(launcher_core.TELEOP_YAML),
        teach_fast=teach_fast,
        identity_path=STUDIO_ROOT / "data" / "camera_identity.json" if bus_manager is None else None,
        preferred_usb=_usb_models(log_hub) if bus_manager is None else None,
        camera_log=camera_log,
    )
    jobs = ExternalJobManager(log_hub, on_release_cameras=pool.release)
    sorting = ColorSort(
        bus, pool, lambda: launcher_core.read_nexarm_yaml(launcher_core.TELEOP_YAML), log_hub,
        default_scene=read_default_scene(log_hub),
        default_board=read_default_board(log_hub),
        record_feedback=lambda data: _record_audit(SORT_PREFIX, "motion_feedback", data, visible=False),
    )
    photos = PhotoService(bus, log_hub, sorting)
    seg_root = seg_root or sorting.path.parent / "seg"
    data = seg_data.SegData(seg_root)
    sorting.auto_capture.bind(data)
    training = seg_train.SegTrain(seg_root, launcher_core.vision_training_python(),
                                  version_sha256=data.version_sha256)
    sorting.segmenter = seg_runtime.Segmenter(training)
    pick = PickRecorder(bus, pool, lambda: launcher_core.read_nexarm_yaml(launcher_core.TELEOP_YAML),
                        launcher_core.HF_LEROBOT_CACHE, fast_mode=teach_fast)
    ws_state_lock = threading.Lock()
    ws_clients = {"telemetry": 0, "had_client": False}
    close_timer: dict[str, threading.Timer | None] = {"t": None}

    def _trigger_graceful_exit() -> None:
        shutdown_flag.set()
        bus.prepare_shutdown()
        pool.stop_all()
        jobs.stop()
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
                _gateway_notice("遥测连接已恢复，取消自动退出计时")

    def _on_telemetry_ws_close(reason: str) -> None:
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
                            _gateway_notice("自动退出 · 最后一路遥测连接断开 2 秒后仍未恢复")
                            _trigger_graceful_exit()

                # 留 2.0s 缓冲以兼容 F5 刷新页面；真正关闭窗口后自动优雅退出释放串口
                nt = threading.Timer(2.0, _check_and_exit)
                nt.daemon = True
                close_timer["t"] = nt
                nt.start()
                _gateway_notice(f"最后一路遥测连接断开（{reason}），开始 2 秒退出计时")

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        log_hub.emit("NexArm Industrial Studio 硬件网关已启动。", "ok")
        if teach_fast:
            log_hub.emit("抓取示教采集模块已就绪。", "info")
        if auto_connect_on_startup:
            log_hub.emit("请先识别或连接从臂。", "info")
        try:
            yield
        finally:
            shutdown_flag.set()
            t0 = time.perf_counter()
            try:
                bus.prepare_shutdown()
                _gateway_notice(f"停机控制准备完成（{(time.perf_counter() - t0) * 1000:.0f} ms）")
            except Exception as exc:
                _gateway_notice(f"停机控制准备告警 · {exc}")
            try:
                pool.stop_all()
            except Exception as exc:
                _gateway_notice(f"停机停止相机信号告警 · {exc}")
            with ws_state_lock:
                t = close_timer["t"]
                if t is not None:
                    t.cancel()
                    close_timer["t"] = None
            for label, fn in (
                ("pick.stop_for_shutdown", pick.stop_for_shutdown),
                ("photos.close", photos.close),
                ("sorting.stop", sorting.stop),
                ("sorting.reach.stop", sorting.reach.stop),
                ("sorting.stress.stop", sorting.stress.stop),
                ("jobs.stop", jobs.stop),
                ("bus.shutdown", bus.shutdown),
            ):
                try:
                    fn()
                except Exception as exc:
                    _gateway_notice(f"停机清理告警 · {label}: {exc}")
            t_cam = time.perf_counter()
            try:
                await asyncio.to_thread(pool.release)
                _gateway_notice(f"停机相机释放完成（{(time.perf_counter() - t_cam) * 1000:.0f} ms）")
            except Exception as exc:
                _gateway_notice(f"停机释放相机告警（{(time.perf_counter() - t_cam) * 1000:.0f} ms）· {exc}")
            for label, call in (
                ("pick.shutdown", lambda: pick.shutdown(5.0)),
                ("sorting.auto_capture.close", sorting.auto_capture.close),
            ):
                try:
                    await asyncio.to_thread(call)
                except Exception as exc:
                    _gateway_notice(f"停机异步清理告警 · {label}: {exc}")
            _gateway_notice(f"网关停机收尾完成（总计 {(time.perf_counter() - t0) * 1000:.0f} ms）")

    app = FastAPI(title=TITLE, version="1.0.0", lifespan=lifespan)
    # A previous window may still be retrying its WebSockets on this same port.
    gateway_id = secrets.token_hex(16)

    def stale_window(headers, supplied: str | None) -> bool:
        if supplied is not None:
            return supplied != gateway_id
        # Pre-upgrade desktop pages have an Origin but no gateway ID. Keep CLI clients usable.
        return app.state.exit_on_window_close and "origin" in headers

    app.include_router(vision_router(pool, lambda: launcher_core.read_nexarm_yaml(launcher_core.TELEOP_YAML), bus, log_hub))
    app.include_router(photos.router)
    app.include_router(mechanical_router(bus))
    app.include_router(sorting.router)
    app.include_router(seg_data.router(data))
    app.include_router(
        seg_train.router(training, sorting.segmenter.prepare_loaded, sorting.segmenter.prepare_loaded_wrist)
    )
    app.include_router(seg_runtime.router(data, sorting))
    # Never queue stale requests behind a control handoff, reset or firmware transition.
    writes = 0
    transitioning = False
    sample_path = MECHANICAL_PREFIX + "/sample"
    session_paths = {
        sample_path,
        SORT_PREFIX + "/plan", SORT_PREFIX + "/start", SORT_PREFIX + "/auto",
        SORT_PREFIX + "/fixed/teach", SORT_PREFIX + "/fixed/start",
        "/api/motion/jog", "/api/motion/gripper", "/api/motion/move-pose", "/api/motion/test-arm",
        "/api/trajectories/record/start", "/api/trajectories/play", "/api/photo-pose/execute",
        "/api/pick/start", "/api/pick/segment",
    }

    @app.middleware("http")
    async def guard_control(request, call_next):
        nonlocal writes, transitioning
        path = request.url.path.rstrip("/")
        if path.startswith("/api/cameras/") and path.endswith("/stream"):
            supplied = request.query_params.get("gateway_id", request.headers.get("X-NexArm-Gateway"))
            legacy_browser = app.state.exit_on_window_close and "sec-fetch-site" in request.headers
            if stale_window(request.headers, supplied) or (supplied is None and legacy_browser):
                return JSONResponse({"detail": "网关已重启，请刷新页面后重新预览"}, status_code=410)
        if request.method in ("GET", "OPTIONS", "HEAD") or path in (
            "/api/motion/estop", "/api/jobs/stop",
        ):
            return await call_next(request)
        if stale_window(request.headers, request.headers.get("X-NexArm-Gateway")):
            return JSONResponse({"detail": "网关已重启，请关闭旧窗口或刷新页面"}, status_code=409)
        if path == "/api/shutdown":
            return await call_next(request)
        if shutdown_flag.is_set():
            return JSONResponse({"detail": "网关正在退出，已拒绝新的控制请求"}, status_code=409)
        if path in (
            "/api/follower/pulse", "/api/follower/cancel-handover", "/api/pick/stop",
            "/api/photo-pose/cancel", SORT_PREFIX + "/stop", SORT_PREFIX + "/fixed/cancel",
        ):
            return await call_next(request)
        if path in (SORT_PREFIX + "/auto-capture", SORT_PREFIX + "/auto-capture/open"):
            # Local preferences and the fixed archive folder never acquire a device lease.
            return await call_next(request)
        if path.startswith(SORT_PREFIX + "/stress/") and path.endswith("/stop"):
            return await call_next(request)
        if sorting.stress.running() and path in session_paths | {
            SORT_PREFIX + "/fixed/plan", SORT_PREFIX + "/fixed/preset",
            "/api/jobs/start", "/api/photo-pose/plan", SORT_PREFIX + "/stress", SORT_PREFIX + "/reachability/build",
        }:
            return JSONResponse({"detail": "请先结束分拣压力测试。"}, status_code=409)
        if path.startswith(SORT_PREFIX + "/reachability/") and path.endswith("/cancel"):
            return await call_next(request)
        sort_request = path.startswith((SORT_PREFIX + "/", "/api/seg/"))
        if path in session_paths or path == "/api/photo-pose/plan":
            job = jobs.status()
            if job["running"] and job.get("kind") == "yolo_train":
                return JSONResponse({"detail": "玉石识别训练中，请先停止训练再操作设备。"}, status_code=409)
        if path == "/api/seg/activate" and sorting.load_marker.exists():
            return JSONResponse({"detail": "请先核实夹爪已卸料再切换模型"}, status_code=409)
        if sorting.busy():
            return JSONResponse({"detail": "正在分拣，请先停止当前任务。"}, status_code=409)
        if (sort_request or path == "/api/jobs/start") and photos.plan.get("state") in ("planning", "executing"):
            return JSONResponse({"detail": "请先结束当前轨迹规划或运动。"}, status_code=409)
        if pick.is_following_busy() and (
            sort_request
            or (path in session_paths and path != "/api/pick/segment")
            or path in {"/api/jobs/start", "/api/config/hardware", "/api/usb/rebind",
                        "/api/trajectories/record/stop", "/api/pick/export"}
        ):
            return JSONResponse({"detail": "请先结束当前抓取示教"}, status_code=409)
        reset = path == "/api/motion/reset-estop"
        snapshot = bus.get_snapshot()
        board = snapshot.get("firmware")
        # Control and torque bind to the page in their request body. Keep
        # position reads and stop actions available to other windows.
        if path not in {
            "/api/follower/control", "/api/follower/preflight", "/api/motion/torque", "/api/motion/read-position",
            "/api/trajectories/record/stop",
        }:
            if snapshot.get("handover_pending"):
                return JSONResponse({"detail": "正在切换控制方式，请等待完成或取消切换"}, status_code=409)
            if board and board["authorized"] and not bus.owns_control(request.headers.get("X-NexArm-Page")):
                return JSONResponse({"detail": "请在本次申请上电的页面操作"}, status_code=409)
        if path in ("/api/jobs/start", "/api/seg/activate", "/api/seg/capture", SORT_PREFIX + "/stress") and (
            snapshot["state"] not in ("IDLE_MONITOR", "DISCONNECTED")
            or (board and board["mode"] not in ("pc", "idle"))
        ):
            return JSONResponse({"detail": "请先结束运动并返回电脑控制，再启动训练或视觉任务"}, status_code=409)
        if path in session_paths:
            requested = request.headers.get("X-NexArm-Session")
            if not board or requested != str(board["session"]):
                return JSONResponse({"detail": "控制方式已变化，请重新确认动作"}, status_code=409)
        # The two same-image comparisons are read-only and can run together. They still
        # count towards writes, excluding model activation, job start and camera handover.
        comparison = path.startswith("/api/seg/samples/") and path.endswith("/suggest")
        exclusive = (sort_request and not comparison) or path in {
            sample_path,
            "/api/connect", "/api/disconnect", "/api/follower/control", "/api/follower/preflight", "/api/ports/probe",
            "/api/usb/rebind", "/api/config/hardware", "/api/motion/torque", "/api/jobs/start",
            "/api/follower/pairing", "/api/pick/start",
        } or reset
        if transitioning or (exclusive and writes):
            return JSONResponse({"detail": "串口交接或操作进行中，请等待完成"}, status_code=409)
        if (exclusive or comparison) and jobs.status()["running"]:
            return JSONResponse({"detail": "外部任务仍在运行，请等待退出"}, status_code=409)
        if path in ("/api/follower/control", "/api/follower/preflight", "/api/motion/torque"):
            # Reject at arrival, even when the worker would finish before the
            # request body is parsed or a serial transaction could be acquired.
            if snapshot["state"] not in ("IDLE_MONITOR", "ESTOP"):
                return JSONResponse({"detail": "请先连接从臂并结束当前运动或录制"}, status_code=409)
            if photos.plan.get("state") in ("planning", "executing"):
                return JSONResponse({"detail": "请先取消当前规划或运动"}, status_code=409)
        writes += 1
        transitioning = exclusive
        try:
            return await call_next(request)
        finally:
            writes -= 1
            if exclusive:
                transitioning = False

    def telemetry(page: PulseWindow | None = None) -> dict[str, Any]:
        snapshot = bus.get_snapshot(page)
        if teach_fast and snapshot["state"] == "TELEOP_RECORD" and pick.is_following_busy():
            snapshot["demo_following"] = True
        return snapshot

    app.state.shutdown_flag = shutdown_flag
    app.state.color_sort = sorting
    app.state.seg_training = training
    app.state.seg_data = data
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

    @app.get("/api/instance")
    def api_instance() -> dict[str, Any]:
        return {"app": TITLE, "pid": os.getpid()}

    @app.get("/api/health")
    def api_health() -> dict[str, Any]:
        tele = launcher_core.read_nexarm_yaml(launcher_core.TELEOP_YAML)
        sort_cfg = qt.load_sorting_config(bus.config_path)
        datasets = []
        for item in launcher_core.discover_local_datasets():
            entry: dict[str, Any] = {"repo_id": item.repo_id, "root": str(item.root)}
            if (item.root / "meta/nexarm_pick.json").is_file():
                try:
                    task = json.loads((item.root / "meta/nexarm_pick.json").read_text(encoding="utf-8"))["task"]
                    info = json.loads((item.root / "meta/info.json").read_text(encoding="utf-8"))
                    fps = info["fps"]
                    shape = info.get("features", {}).get("observation.images.front", {}).get("shape")
                    entry.update(pick_task=task, pick_fps=fps)
                    if isinstance(shape, list) and len(shape) == 3:
                        entry["pick_shape"] = shape
                except (OSError, ValueError, TypeError, KeyError):
                    pass
            datasets.append(entry)
        policies = [{"label": p.label, "path": str(p.path)} for p in launcher_core.discover_trained_policies()]
        return {
            "status": "ok",
            "python": sys.executable,
            "telemetry": telemetry(),
            "job": jobs.status(),
            "yaml": hardware_yaml(tele),
            "sorting_config": sort_cfg,
            **sorting.scene_info(),
            "datasets": datasets,
            "policies": policies,
            "calibration": bus.get_calibration(),
            "lightbox": bus.get_lightbox_config(),
        }

    @app.get("/api/telemetry")
    def api_telemetry() -> dict[str, Any]:
        return telemetry()

    @app.post("/api/motion/read-position")
    def api_read_position() -> dict[str, Any]:
        try:
            result = bus.read_position()
            _record_audit("/api/motion/read-position", "accepted", {}, "已读取从臂六轴位置")
            return result
        except RuntimeError as exc:
            _record_audit("/api/motion/read-position", "rejected", {}, str(exc))
            raise HTTPException(409, str(exc)) from exc

    # ---- 串口连接与智能识别 ----

    # Failed attempts also change the bus snapshot. Remember only a verified
    # connection, and use it to order probes, never to select a device.
    last_connected_follower: str | None = None

    @app.post("/api/connect")
    def api_connect(req: ConnectRequest) -> dict[str, Any]:
        nonlocal last_connected_follower
        try:
            if not req.firmware_v1:
                raise RuntimeError("从臂与工控台不兼容，请检查设备")
            result = bus.connect(req.follower_port, req.leader_port, connect_leader=req.connect_leader)
            if not result["follower_connected"]:
                raise RuntimeError(result["error"] or "从臂连接失败")
            last_connected_follower = result["follower_port"]
            _record_audit("/api/connect", "accepted", req.model_dump(),
                          "已连接从臂，尚未改变力矩")
            return result
        except Exception as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/disconnect")
    def api_disconnect() -> dict[str, Any]:
        return bus.disconnect()

    @app.post("/api/ports/probe")
    def api_probe_ports(req: PortProbeRequest | None = None) -> dict[str, Any]:
        if jobs.status()["running"]:
            raise HTTPException(409, "当前有外部任务正在运行，无法探测串口。")
        try:
            bus.begin_port_probe()
            probe = launcher_core.EnvProbeResult(python_exe=Path(sys.executable), env_name="nexarm", ok=True)
            query = bool(req and req.query_status)
            confirmed = bool(req and req.query_status and req.confirmed_nexarm_only)
            preferred = None
            if confirmed:
                preferred = last_connected_follower or launcher_core.configured_follower_port()
            rows = launcher_core.auto_probe_nexarm_ports(
                probe, query_status=query, confirmed_nexarm_only=confirmed, preferred_follower=preferred,
            )
            for row in rows:
                if row.get("role") == "follower" and row.get("firmware") != "v1":
                    row.update(role="unsupported", detail="从臂与工控台不兼容，未连接")
            selection = launcher_core.resolve_probed_ports(rows)
            for row in rows:
                log_hub.emit(
                    f"串口探测 {row.get('port')} · {row.get('detail')}",
                    "ok" if row.get("role") in ("leader", "follower") else "warn",
                )

            # E-stop bypasses the normal single-writer guard and can race discovery.
            snapshot = bus.get_snapshot()
            if snapshot["estop"] or snapshot["state"] != "DISCONNECTED":
                raise HTTPException(409, "探测期间设备状态已改变，已丢弃识别结果")
            follower, leader = selection["follower_port"], selection["leader_port"]
            synced = False
            if selection["ambiguous"]:
                log_hub.emit("端口存在歧义或未确认，保留原配置。", "warn")
            elif follower and leader:
                updated = launcher_core.sync_hardware_to_all_yamls(follower_port=follower, leader_port=leader)
                bus.update_ports(follower_port=follower, leader_port=leader)
                synced = True
                log_hub.emit(
                    f"已识别从臂 {follower} / 主臂 {leader} · YAML {', '.join(updated) or '已一致'}", "ok"
                )
            elif follower:
                log_hub.emit(f"已识别从臂 {follower}，可单独连接。未确认主臂，保留原配置。", "ok")
            return {"ports": rows, **selection, "synced": synced}
        except (RuntimeError, OSError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/api/usb/diagnostics")
    def usb_diagnostics() -> dict:
        hw = launcher_core.read_nexarm_yaml(launcher_core.TELEOP_YAML)
        return {"cameras": pool.diagnostics(hw), "serial": bus.usb_diagnostics()}

    def rebind_cameras(front: str, wrist: str, *, manual: bool = True) -> None:
        try:
            pool.rebind({"front": int(front), "wrist": int(wrist)}, manual=manual)
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(409, str(exc)) from exc
        sorting.clear_observation("双摄绑定已更改，请复核双摄标定并重新识别。")

    @app.post("/api/usb/rebind")
    def usb_rebind(req: UsbRebindPayload | None = Body(default=None)) -> dict:
        if bus.get_snapshot()["state"] not in ("DISCONNECTED", "IDLE_MONITOR", "ESTOP"):
            raise HTTPException(409, "请先结束运动再重新绑定双摄。")
        hw = launcher_core.read_nexarm_yaml(launcher_core.TELEOP_YAML)
        mode = req.mode if req is not None else "auto"
        manual = mode == "manual"
        rebind_cameras(camera_id(str(hw.front_cam), "全局"), camera_id(str(hw.wrist_cam), "夹爪"), manual=manual)
        if manual:
            return {
                "ok": True,
                "mode": "manual",
                "message": "双摄绑定已更新，将在下次预览时按已保存编号手动绑定，请并排核对两路画面和标定。",
            }
        return {
            "ok": True,
            "mode": "auto",
            "message": "双摄绑定已更新，将在下次预览时优先按原 USB 型号重新查找原设备，无唯一匹配时保持未绑定。",
        }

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
        front = camera_id(req.front_cam, "全局")
        wrist = camera_id(req.wrist_cam, "夹爪")
        if front == wrist:
            raise HTTPException(400, "请为全局和夹爪设置不同的摄像头编号。")
        previous = launcher_core.read_nexarm_yaml(launcher_core.TELEOP_YAML)
        updated = launcher_core.sync_hardware_to_all_yamls(
            follower_port=new_f,
            leader_port=new_l,
            front_cam=front,
            wrist_cam=wrist,
            fps=req.fps,
        )
        saved = launcher_core.read_nexarm_yaml(launcher_core.TELEOP_YAML)
        if (previous.front_cam, previous.wrist_cam) != (saved.front_cam, saved.wrist_cam):
            rebind_cameras(saved.front_cam, saved.wrist_cam, manual=True)
        if (saved.front_cam, saved.wrist_cam) != (front, wrist):
            raise HTTPException(409, "摄像头 ID 写入后校验失败，请检查 teleoperate.yaml 的相机配置。")
        cfg = qt.load_sorting_config(bus.config_path)
        limits = [list(p) for p in qt.get_joint_limits(cfg)]
        limits[1][1] = max(1500, min(4095, int(req.id2_max_limit)))
        cfg["joint_limits"] = limits
        cfg["open_gripper"] = max(qt.GRIPPER_MIN, min(qt.GRIPPER_MAX, int(req.open_gripper)))
        qt.save_sorting_config(cfg, bus.config_path)
        bus.reload_config_limits()
        bus.update_ports(follower_port=new_f, leader_port=new_l)

        log_hub.emit(
            f"✓ 已保存硬件配置 (从臂={new_f}, 主臂={new_l}, 全局摄像头={front}, 夹爪摄像头={wrist}) "
            f"并同步 YAML ({', '.join(updated) or '已一致'})，软限位 ID2≤{limits[1][1]}。",
            "ok",
        )
        return {
            "yaml": hardware_yaml(saved),
            "updated_yamls": updated,
            "joint_limits": limits,
            "open_gripper": cfg["open_gripper"],
            "telemetry": bus.get_snapshot(),
        }

    # ---- 安全急停 / 同步模式 / 运动控制 ----

    @app.post("/api/motion/estop")
    def api_estop() -> dict[str, Any]:
        snap = bus.estop()
        sorting.stop()
        sorting.stress.stop()
        jobs.stop()
        _record_audit("/api/motion/estop", "accepted", {}, snap["motion_label"])
        return snap

    @app.post("/api/follower/pulse")
    def api_follower_pulse(req: FollowerPulse) -> dict[str, bool]:
        return {"ok": bus.follower_pulse(req.session, req.page_id, req.pulse_token)}

    last_preview_warning: tuple[int, str, float] | None = None

    @app.post("/api/follower/preflight")
    def api_follower_preflight(req: FollowerPreflight) -> dict[str, Any]:
        nonlocal last_preview_warning
        try:
            report = bus.preview_takeover(**req.model_dump())
        except (RuntimeError, ValueError, OSError) as exc:
            raise HTTPException(status_code=409, detail=device_error(exc)) from exc
        # Preview is polled. Record the first obstruction and rate-limit reminders.
        # Every power/follow rejection below is independently logged in full.
        if not report["ok"]:
            now = time.monotonic()
            if (not last_preview_warning or last_preview_warning[0] != req.session
                    or (last_preview_warning[1] != report["stage"] and now - last_preview_warning[2] >= 2)
                    or now - last_preview_warning[2] >= 30):
                _record_audit("/api/follower/preflight", "rejected", report, report["message"])
                last_preview_warning = (req.session, report["stage"], now)
        return {**report, "session": req.session}

    @app.get("/api/follower/pairing")
    def api_get_pairing() -> dict[str, str]:
        try:
            return {"mac": read_pairing(pairing_path)}
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/follower/pairing")
    def api_save_pairing(req: PairingRequest) -> dict[str, str]:
        if not req.confirmed:
            raise HTTPException(409, "请核对并确认主臂无线地址")
        snapshot = bus.get_snapshot()
        board = snapshot.get("firmware")
        if (snapshot["state"] not in {"DISCONNECTED", "IDLE_MONITOR", "ESTOP"}
                or (board and (board["authorized"] or board["mode"] not in {"idle", "pc", "locked"}))):
            raise HTTPException(409, "请在未上电且已退出主从控制时更改配对")
        try:
            return {"mac": write_pairing(pairing_path, req.mac)}
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except OSError as exc:
            raise HTTPException(409, "主臂地址保存失败，请检查本地文件权限") from exc

    @app.post("/api/follower/cancel-handover")
    def api_cancel_handover(req: CancelHandover) -> dict[str, bool]:
        try:
            bus.cancel_handover(req.handover_id, req.page_id)
            return {"ok": True}
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/follower/control")
    def api_follower_control(req: FollowerControl) -> dict[str, Any]:
        try:
            if req.action == "listen":
                paired = read_pairing(pairing_path)
                if not paired and (req.handover_id or req.page_id):
                    raise RuntimeError("请先确认并保存主臂无线地址")
                if paired and req.mac and parse_mac(req.mac) != parse_mac(paired):
                    raise RuntimeError("主臂地址已改变，请重新核对")
                req.mac = paired or req.mac
            if not photos.lock.acquire(blocking=False):
                raise RuntimeError("正在更新拍照或返程任务，请稍后再试")
            try:
                if photos.plan.get("state") in ("planning", "executing"):
                    raise RuntimeError("请先取消当前规划或运动")
                result = bus.follower_control(**req.model_dump())
                photos.invalidate()
            finally:
                photos.lock.release()
            _record_audit("/api/follower/control", "accepted", {"action": req.action},
                          MODE_LABELS.get(result["firmware"]["mode"], "状态未确认"))
            return result
        except (RuntimeError, ValueError) as exc:
            bus.fail_handover(req.handover_id, req.page_id, req.session, str(exc))
            payload: dict[str, Any] = {"action": req.action}
            if isinstance(exc.__cause__, TakeoverBlocked):
                payload["preflight"] = exc.__cause__.report
            _record_audit("/api/follower/control", "rejected", payload, str(exc))
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/motion/reset-estop")
    def api_reset_estop() -> dict[str, Any]:
        try:
            return bus.reset_estop()
        except Exception as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/motion/torque")
    def api_torque(req: TorqueRequest) -> dict[str, Any]:
        payload: dict[str, Any] = {"enable": req.enable}
        try:
            res = bus.set_torque(**req.model_dump())
            _record_audit("/api/motion/torque", "accepted", payload, "已发送力矩请求")
            return res
        except Exception as exc:
            bus.fail_handover(req.handover_id, req.page_id, req.session, str(exc))
            if isinstance(exc.__cause__, TakeoverBlocked):
                payload["preflight"] = exc.__cause__.report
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
            raise HTTPException(409, "当前模式不支持外部主臂自检，请使用主臂遥测")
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

    @app.get("/api/pick/status")
    def api_pick_status() -> dict[str, Any]:
        result = pick.snapshot()
        result["streams"] = pool.stream_status()
        if teach_fast:
            result["demo_streams"] = pool.fast_status()
        return result

    @app.get("/api/pick/recordings")
    def api_pick_recordings() -> dict[str, Any]:
        return {"recordings": pick.list_recordings()}

    @app.post("/api/pick/start")
    def api_pick_start(req: PickStart | FastPickStart) -> dict[str, Any]:
        try:
            if photos.plan.get("state") in ("planning", "executing"):
                raise RuntimeError("请先结束当前规划或运动")
            result = pick.start(req)
            if isinstance(req, FastPickStart):
                # Demo events are display-only. Never queue an audit file write.
                log_hub.emit("已受理抓取示教 · 主从跟随采集已启动", "cmd")
                return result
            _record_audit(
                "/api/pick/start",
                "accepted",
                {
                    "repo_id": req.repo_id,
                    "fps": req.fps,
                    "follow_only": req.follow_only,
                    "record_shape": result.get("record_shape"),
                },
                "已受理抓取示教",
            )
            return result
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/pick/segment")
    def api_pick_segment(req: PickSegment) -> dict[str, Any]:
        try:
            result = pick.segment(req)
            _record_audit(
                "/api/pick/segment",
                "accepted",
                {
                    "recording_id": req.recording_id,
                    "segment_id": req.segment_id,
                    "request_id": req.request_id,
                    "next_segment_id": result.get("segment_id"),
                },
                "已受理保存本段并继续",
            )
            return result
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/pick/stop")
    def api_pick_stop(req: PickStop) -> dict[str, Any]:
        try:
            return pick.stop(req)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/pick/export")
    def api_pick_export(req: PickExport | None = None) -> dict[str, Any]:
        try:
            return pick.export_segments(req)
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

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
            if kind == "yolo_train":
                cmd = training.command(p)
                try:
                    return jobs.start(kind, cmd, on_exit=training.finish)
                except Exception:
                    training.finish(-1, False)
                    raise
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
                if p.get("pick_fps") is not None:
                    repo, fps = p.get("repo_id"), p["pick_fps"]
                    if p.get("policy", "act") != "act" or not isinstance(repo, str):
                        raise ValueError("抓取示教训练需要选择本地 ACT 数据集")
                    entry = next((d for d in launcher_core.discover_local_datasets() if d.repo_id == repo), None)
                    if entry is None or not (entry.root / "meta/nexarm_pick.json").is_file():
                        raise ValueError("未找到已完成的抓取示教数据集")
                    marker = json.loads((entry.root / "meta/nexarm_pick.json").read_text(encoding="utf-8"))
                    inspect_dataset(repo, marker["task"], fps, base_dir=entry.root.parent.parent)
                    cmd.extend([f"--dataset.root={entry.root}", "--dataset.video_backend=pyav", "--num_workers=0",
                                f"--policy.chunk_size={2 * fps}", "--policy.n_action_steps=1"])
                    cache = Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache"))
                    hub = Path(os.getenv("TORCH_HOME", cache / "torch")).expanduser() / "hub"
                    if not (hub / "checkpoints/resnet18-f37072fd.pth").is_file():
                        cmd.append("--policy.pretrained_backbone_weights=null")
                        log_hub.emit("本机未缓存 ResNet18 预训练权重，将离线从头训练视觉骨干。", "warn")
                return jobs.start(kind, cmd)
            if kind == "check_backend":
                url = str(p.get("backend_url") or "http://127.0.0.1:8000")
                return jobs.start(kind, [py, str(launcher_core.JADE_SORTING_SCRIPT), f"--backend-url={url}", "check-backend"])
            if kind in ("classify_once", "jade_sorting"):
                if kind == "jade_sorting" and p.get("vision_only") is not True and p.get("dry_run") is not True:
                    raise RuntimeError("当前模式分拣仅支持视觉演练，不能将串口交给外部任务")
                url = str(p.get("backend_url") or "http://127.0.0.1:8000")
                cam = p.get("camera", "wrist")
                if cam not in ("front", "wrist"):
                    raise ValueError("请选择全局或夹爪摄像头")
                # The child resolves the physical role only after the camera
                # handoff. Never pin a transient numeric index at job launch.
                cmd = [
                    py, "-m", "examples.nexarm.jade_sorting", f"--backend-url={url}",
                    f"--inference-config={launcher_core.TELEOP_YAML}",
                    f"--studio-camera-file={STUDIO_ROOT / 'data' / 'camera_identity.json'}",
                ]
                cmd.extend(f"--studio-{r}-usb={v}" for r, v in _usb_models(log_hub).items())
                if kind == "classify_once":
                    cmd.extend(["classify-once", f"--camera={cam}"])
                    return jobs.start(kind, cmd, uses_camera=True)
                cmd.extend(["run", "--vision-only", f"--classify-camera={cam}"])
                return jobs.start(kind, cmd, uses_camera=True, new_console=True)
            raise ValueError(f"Unsupported job kind: {kind}")
        except Exception as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/jobs/stop")
    def api_job_stop() -> dict[str, Any]:
        return jobs.stop()


    @app.post("/api/shutdown")
    def api_shutdown() -> dict[str, Any]:
        """供启动器交接或 Ctrl+C 时触发优雅停机。"""
        _gateway_notice("收到显式退出请求 · POST /api/shutdown")
        shutdown_flag.set()
        bus.prepare_shutdown()
        pool.stop_all()
        jobs.stop()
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
        if stale_window(ws.headers, ws.query_params.get("gateway")):
            await ws.close(code=4001, reason="Gateway replaced")
            return
        page = bus.open_page(page_id) if page_id else None
        _on_telemetry_ws_open()
        reason = "遥测服务结束"
        try:
            while not shutdown_flag.is_set():
                payload = telemetry(page)
                payload["job"] = jobs.status()
                await ws.send_json(payload)
                await asyncio.sleep(0.025)  # 40 Hz 稳定推送
        except WebSocketDisconnect as exc:
            reason = f"WebSocket 断开码 {exc.code}"
            return
        except asyncio.CancelledError:
            reason = "遥测任务取消"
            return
        except Exception as exc:
            # Do not log exception text, page IDs, query strings or control tokens.
            reason = type(exc).__name__
            _gateway_notice(f"遥测 WebSocket 中断 · {reason}")
            return
        finally:
            if page:
                bus.close_page(page)
            _on_telemetry_ws_close(reason)

    @app.websocket("/ws/logs")
    async def ws_logs(ws: WebSocket) -> None:
        await ws.accept()
        if stale_window(ws.headers, ws.query_params.get("gateway")):
            await ws.close(code=4001, reason="Gateway replaced")
            return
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
        except Exception as exc:
            _gateway_notice(f"日志 WebSocket 中断 · {type(exc).__name__}")
            return

    # ---- 托管前端生产构建产物 (SPA) ----

    if FRONTEND_DIST.is_dir():
        assets_dir = FRONTEND_DIST / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="spa-assets")

        @app.get("/", include_in_schema=False)
        def serve_index():
            html = (FRONTEND_DIST / "index.html").read_text(encoding="utf-8")
            return HTMLResponse(
                html.replace("<head>", f'<head><meta name="nexarm-gateway" content="{gateway_id}">', 1),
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
    # Console I/O must not block the camera reader or a sorting recovery.
    # Keep camera events separate from the request audit and teaching data.
    queue: SimpleQueue[logging.LogRecord] = SimpleQueue()
    handler = QueueHandler(queue)
    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter("%(asctime)s [双摄] %(levelname)s %(message)s"))
    listener = QueueListener(queue, console)
    old_level, old_propagate = _CAMERA_LOG.level, _CAMERA_LOG.propagate
    _CAMERA_LOG.setLevel(logging.INFO)
    _CAMERA_LOG.propagate = False
    _CAMERA_LOG.addHandler(handler)
    listener.start()
    try:
        with gateway_lock(STUDIO_ROOT / "logs", "running"):
            server.run()
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        _CAMERA_LOG.removeHandler(handler)
        _CAMERA_LOG.setLevel(old_level)
        _CAMERA_LOG.propagate = old_propagate
        listener.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
