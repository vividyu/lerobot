"""Session-bound, reviewed single-colour sorting on the existing Studio hardware gateway."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from copy import deepcopy
from typing import Annotated, Any, Literal
from uuid import uuid4

from fastapi import APIRouter, HTTPException
from pydantic import Field

from . import color_vision as vision
from .bus_manager import STUDIO_ROOT, URDF_CALIBRATION_PATH, NexArmBusManager, qt, v1_joint_limits
from .color_planner import ColorPlanner
from .color_task import STEPS, ColorCycle, check_scene, encode, fresh, preflight
from .photo_pose import StrictModel, fingerprint, read, store
from .vision import CameraPool

PREFIX = "/api/color-sort"
Id = Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]


class Snapshot(StrictModel):
    camera: Literal["front", "wrist"]


class WristCalibration(StrictModel):
    center: list[float]
    matrix: list[list[float]]
    yaw_deg: float
    hold_box: list[float]


class SortConfig(StrictModel):
    pick: list[list[float]]
    place: list[list[float]]
    wrist: WristCalibration
    pick_z: float = Field(ge=5, le=200)
    place_z: float = Field(ge=5, le=200)
    hover_mm: float = Field(ge=10, le=150)
    transit_z: float = Field(ge=30, le=400)
    roll_tick: int = Field(ge=1, le=4094)
    open_tick: int = Field(ge=qt.GRIPPER_MIN, le=qt.GRIPPER_MAX)
    close_tick: int = Field(ge=qt.GRIPPER_MIN, le=qt.GRIPPER_MAX)


class Calibration(StrictModel):
    config: SortConfig
    confirmed: bool


class Scan(StrictModel):
    color: Literal["green", "red", "blue", "yellow", "white"]


class Plan(StrictModel):
    scan_id: Id


class Start(StrictModel):
    plan_id: Id
    confirmed: bool


@contextmanager
def checked():
    try:
        yield
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(409, str(exc)) from exc
    except OSError as exc:
        raise HTTPException(500, "读写分拣标定失败，请检查本地配置。") from exc


def validate_config(data: SortConfig) -> dict:
    cfg = data.model_dump()
    vision.validate(cfg)
    if data.close_tick - data.open_tick < 60:
        raise ValueError("请核对夹爪开合方向和行程，合爪值应比张开值至少大 60 ticks。")
    if data.transit_z < max(data.pick_z + data.hover_mm, data.place_z + 10):
        raise ValueError("搬运高度须覆盖预抓高度，并高于释放位置至少 10 mm。")
    return cfg


class ColorSort:
    def __init__(self, bus: NexArmBusManager, cameras: CameraPool, hardware: Callable, logs: Any):
        self.bus, self.cameras, self.hardware, self.logs = bus, cameras, hardware, logs
        folder = STUDIO_ROOT / "data" if bus.cal_path == URDF_CALIBRATION_PATH else bus.cal_path.parent
        self.path = folder / "color_sort.json"
        self.lock = threading.RLock()
        self.cancel = threading.Event()
        self.expires = 0.0
        self.state = dict(
            phase="idle",
            message="请先完成双摄标定。",
            config=None,
            color="green",
            scan_id="",
            plan_id="",
            scene=None,
            image="",
            wrist_image="",
            steps=STEPS,
            corrections=[],
            step="",
        )
        try:
            saved = read(self.path)
            if saved:
                cfg = validate_config(SortConfig.model_validate(saved["config"]))
                self.state.update(config=cfg, message="已读取分拣标定，请确认相机和工作面未移动。")
        except (KeyError, TypeError, ValueError, OSError):
            self.state.update(message="分拣标定文件异常，请重新核对标定。")
        self.router = router = APIRouter(prefix=PREFIX)
        router.get("/status")(self.status)
        for endpoint in ("snapshot", "calibrate", "scan", "plan", "start", "stop"):
            router.post("/" + endpoint)(getattr(self, endpoint))

    def busy(self) -> bool:
        with self.lock:
            return self.state["phase"] in ("planning", "running")

    def status(self) -> dict:
        with self.lock:
            if self.state["phase"] == "ready" and time.monotonic() > self.expires:
                self.state.update(phase="error", plan_id="", message="预检已过期，请重新识别。")
            return dict(self.state)

    def publish(self, **values) -> None:
        with self.lock:
            self.state.update(values)

    def indices(self) -> dict:
        hw = self.hardware()
        indices = {}
        for key in ("front", "wrist"):
            value = str(getattr(hw, key + "_cam", ""))
            if not value.isdigit() or not getattr(hw, key + "_enabled", True):
                raise ValueError("请在设置中配置并启用全局和夹爪摄像头。")
            indices[key] = int(value)
        if indices["front"] == indices["wrist"]:
            raise ValueError("全局和夹爪摄像头不能使用同一设备。")
        return indices

    def environment(self) -> dict:
        return dict(
            cal=self.bus.get_calibration(),
            lamp=self.bus.get_lightbox_config(),
            limits=v1_joint_limits(qt.load_sorting_config(self.bus.config_path)),
        )

    def signature(self) -> str:
        return fingerprint(
            {"devices": self.indices(), "environment": self.environment(), "saved": read(self.path)}
        )

    def snapshot(self, req: Snapshot) -> dict:
        with checked(), self.cameras.acquire(self.indices()[req.camera]) as camera:
            return {"image": encode(fresh(camera))}

    def calibrate(self, req: Calibration) -> dict:
        with checked():
            if not req.confirmed:
                raise ValueError("请确认已核对双摄标定和抓放高度。")
            config = validate_config(req.config)
            saved = {
                "config": config,
                "devices": self.indices(),
                "calibration": fingerprint(self.bus.get_calibration()),
            }
            store(self.path, saved)
            self.publish(
                phase="idle",
                message="标定已保存，请选择颜色并识别。",
                config=config,
                image="",
                wrist_image="",
                scene=None,
                scan_id="",
                plan_id="",
                corrections=[],
                step="",
            )
            return self.status()

    def scan(self, req: Scan) -> dict:
        with checked():
            self.publish(
                phase="idle",
                scan_id="",
                plan_id="",
                scene=None,
                image="",
                wrist_image="",
                step="",
                message="请重新识别。",
                color=req.color,
                corrections=[],
            )
            saved = read(self.path)
            if not saved or not self.state["config"]:
                raise ValueError("请先完成分拣双摄标定。")
            if (
                saved.get("config") != self.state["config"]
                or saved.get("devices") != self.indices()
                or saved.get("calibration") != fingerprint(self.bus.get_calibration())
            ):
                raise ValueError("双摄设备、零位或分拣标定已改变，请复核并保存标定。")
            self.stamp = self.signature()
            with self.cameras.acquire(self.indices()["front"]) as camera:
                frame = fresh(camera)
            scene = vision.scan(frame, self.state["config"], req.color)
            try:
                check_scene(scene)
            except ValueError as error:
                scene["reason"] = str(error)
            self.publish(
                phase="scanned",
                scan_id="" if scene["reason"] else uuid4().hex,
                image=encode(frame),
                scene=scene,
                message=scene["reason"] or "已匹配同色玉石和盘子，请核对标记后预检。",
            )
            return self.status()

    def validate(self) -> None:
        if self.cancel.is_set():
            raise RuntimeError("已停止分拣。")
        if self.signature() != self.stamp:
            raise RuntimeError("双摄、灯箱、关节或分拣标定已变化，请重新识别。")

    def plan(self, req: Plan) -> dict:
        with checked(), self.lock:
            if self.state["phase"] != "scanned" or self.state["scan_id"] != req.scan_id:
                raise ValueError("请重新识别并核对玉石和盘子。")
            self.cancel = threading.Event()
            self.validate()
            self.source = self.bus.sort_source()
            self.state.update(phase="planning", message="正在检查抓取、搬运和撤离路径。")
            threading.Thread(target=self._plan, name="color-preflight", daemon=True).start()
            return dict(self.state)

    def _plan(self) -> None:
        try:
            config = self.state["config"]
            self.start_ticks = self.bus.read_position()["follower_ticks"]
            self.planner = ColorPlanner(**self.environment(), cfg=config)

            def guard():
                if self.cancel.is_set() or self.bus.sort_source() != self.source:
                    raise RuntimeError("预检已取消，或控制权已改变。")

            preflight(self.planner, config, self.start_ticks, self.state["scene"], guard)
            self.validate()
            with self.lock:
                guard()
                self.expires = time.monotonic() + 60
                self.state.update(
                    phase="ready", plan_id=uuid4().hex, message="轨迹预检通过。请核对场景并在 60 秒内确认。"
                )
        except Exception as exc:
            self._failed(exc)

    def _failed(self, exc: Exception) -> None:
        text = str(exc.detail) if isinstance(exc, HTTPException) else str(exc) or "分拣未完成。"
        phase = "stopped" if self.cancel.is_set() else "error"
        self.publish(phase=phase, message=text, plan_id="", scan_id="")
        self.logs.emit("按颜色分拣 · " + text, "warn" if phase == "stopped" else "err")

    def start(self, req: Start) -> dict:
        with checked(), self.lock:
            if not req.confirmed or self.status()["phase"] != "ready" or self.state["plan_id"] != req.plan_id:
                raise ValueError("请核对并确认当前有效的分拣预检。")
            self.validate()
            self.state.update(
                phase="running", message="执行前重新核对双摄画面和起姿。", scan_id="", plan_id=""
            )
            try:
                self.bus.launch_sort(self.source, self.cancel, self._run)
            except Exception as exc:
                self._failed(exc)
                raise
            return dict(self.state)

    def _run(self) -> None:
        try:
            indices = self.indices()
            with (
                self.cameras.acquire(indices["front"]) as front,
                self.cameras.acquire(indices["wrist"]) as wrist,
            ):
                cycle = ColorCycle(
                    self.bus,
                    self.planner,
                    self.state["config"],
                    deepcopy(self.state["scene"]),
                    self.state["color"],
                    self.cancel,
                    self.publish,
                    self.validate,
                    front,
                    wrist,
                )
                cycle.run(self.start_ticks)
            with self.lock:
                if self.cancel.is_set() or not self.bus.pick_valid(self.cancel):
                    raise RuntimeError("分拣已中断，请现场复核。")
                self.state.update(phase="completed", message="已完成单次抓放，检测到盘内变化，请核对画面。")
            self.logs.emit("按颜色分拣 · 已完成单次抓放，检测到盘内变化。", "ok")
        except Exception as exc:
            self._failed(exc)

    def stop(self) -> dict:
        with self.lock:
            self.cancel.set()
            if self.busy():
                self.state.update(message="正在停止分拣，不自动松爪或回位。")
            elif self.state["phase"] in ("ready", "scanned"):
                self.state.update(phase="stopped", message="已取消，需重新识别。", plan_id="", scan_id="")
            return dict(self.state)
