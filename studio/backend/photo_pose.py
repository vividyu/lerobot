"""Independent photo teaching and single-use, gateway-owned motion plans."""

from __future__ import annotations

import hashlib
import json
import math
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from . import photo_planner as physics
from .bus_manager import NexArmBusManager, compute_tcp_pose, qt, ticks_to_urdf_joints

# These examples have no hardware authority, including after reconnect.
DEMO_START = [1024, 2400, 1200, 2048, 2048, 1790]
DEMO_GOAL = [1100, 1828, 1241, 1511, 2048, 1790]
DEMO_PROFILE = {"speed": 130, "acceleration": 180, "margin_mm": 5}


class StrictModel(BaseModel):
    """Reject unexpected inputs such as client-supplied waypoint lists."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)


class Zone(StrictModel):
    """Measured stone envelope in lightbox-local millimetres."""

    depth_start: float = Field(ge=0)
    left: float
    depth: float = Field(gt=0)
    width: float = Field(gt=0)
    height: float = Field(gt=0)


class Profile(StrictModel):
    """Site-validated motion settings. No implicit physical defaults."""

    zone: Zone
    speed: float = Field(gt=0, le=qt.SAFE_TICKS_PER_SEC)
    acceleration: float = Field(gt=0)
    tracking_ticks: int = Field(gt=0)
    margin_mm: float = Field(gt=0)


class PlanId(StrictModel):
    """Reference to the sole plan owned by this gateway."""

    plan_id: str


def fingerprint(data: Any) -> str:
    """Get a stable calibration or configuration identifier."""
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read(path: Path) -> dict | None:
    """Read local optional teaching data."""
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def store(path: Path, data: dict) -> None:
    """Replace only a fully serialized file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


class PhotoService:
    """Coordinate one planning or execution task per arm."""

    def __init__(self, bus: NexArmBusManager, logs: Any) -> None:
        """Bind local state, routes and the hardware gateway."""
        self.bus, self.logs = bus, logs
        self.pose_path = bus.config_path.with_name("photo_pose.json")
        self.profile_path = bus.config_path.with_name("photo_limits.json")
        self.lock = threading.RLock()
        self.cancelled = threading.Event()
        self.plan: dict = {}
        self.frames: list = []
        self.router = r = APIRouter(prefix="/api/photo-pose")
        r.get("")(self.status)
        r.post("/config")(self.configure)
        r.post("/save")(self.save)
        r.post("/plan")(self.begin)
        r.get("/plan/{plan_id}")(self.get)
        r.post("/execute")(self.execute)
        r.post("/cancel")(self.cancel)

    def info(self) -> dict:
        """Return teaching metadata and offline display posture."""
        with self.lock:
            return {
                "pose": read(self.pose_path),
                "settings": read(self.profile_path),
                "available": physics.mj is not None,
                "reference": ticks_to_urdf_joints(DEMO_START, self.bus.get_calibration()),
            }

    def status(self) -> dict:
        """Let a reloaded client observe or cancel a running task, never auto-resume it."""
        with self.lock:
            active = self.plan.get("state") in ("executing", "planning")
            return {**self.info(), "active": dict(self.plan) if active else None}

    def environment(self) -> dict:
        """Capture all calibration and limit inputs to the collision model."""
        limits = qt.get_joint_limits(qt.load_sorting_config(self.bus.config_path))
        return {
            "cal": self.bus.get_calibration(),
            "lamp": self.bus.get_lightbox_config(),
            "port": self.bus.get_snapshot()["follower_port"],
            "limits": limits,
        }

    def signature(self) -> tuple:
        """Bind the plan to active configuration and detect external file edits."""
        paths = [
            self.bus.cal_path,
            self.bus.lightbox_path,
            self.bus.config_path,
            self.pose_path,
            self.profile_path,
        ]
        return (
            fingerprint(self.environment()),
            fingerprint(self.info()),
            tuple(p.stat().st_mtime_ns if p.exists() else None for p in paths),
        )

    def invalidate(self) -> None:
        """Discard only inactive plans."""
        if self.plan.get("state") in ("planning", "executing"):
            raise HTTPException(409, "请先取消当前规划或运动")
        self.plan = {}
        self.frames = []

    def configure(self, profile: Profile) -> dict:
        """Store a measured exclusion volume and its motion limits."""
        with self.lock:
            env = self.environment()
            try:
                physics.obstacles(env["lamp"], profile.zone.model_dump())
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            self.invalidate()
            store(self.profile_path, {**profile.model_dump(), "version": fingerprint(env)})
            self.logs.emit("已保存拍照位禁入区及运动参数", "ok")
            return self.info()

    def save(self) -> dict:
        """Teach an independent target from stable hardware feedback."""
        with self.lock:
            self.invalidate()
            env = self.environment()
            try:
                source = self.bus.photo_source()
                ticks = self.bus.read_photo_pose(source)
                if env != self.environment() or any(
                    not lo <= t <= hi for t, (lo, hi) in zip(ticks, env["limits"], strict=True)
                ):
                    raise RuntimeError("标定已变更或姿态超出软限位")
            except Exception as exc:
                raise HTTPException(409, str(exc)) from exc
            store(
                self.pose_path,
                {
                    "ticks": ticks,
                    "tcp": compute_tcp_pose(ticks_to_urdf_joints(ticks, env["cal"])),
                    "calibration": fingerprint(env["cal"]),
                    "port": env["port"],
                    "saved_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                },
            )
            self.logs.emit("已保存独立拍照位", "ok")
            return self.info()

    def begin(self) -> dict:
        """Start planning, making fallback paths permanently preview-only."""
        with self.lock:
            if physics.mj is None:
                raise HTTPException(503, "请先运行 python nexarm.py --setup-planner")
            self.invalidate()
            self.stamp = self.signature()
            env, info = self.environment(), self.info()
            pose, settings = info["pose"], info["settings"]
            reasons = []
            self.source = None
            try:
                source = self.bus.photo_source()
                start = self.bus.read_photo_pose(source)
                self.source = source
                if not self.bus.get_snapshot()["torque_enabled"]:
                    reasons.append("力矩已关闭")
            except Exception as exc:
                start = DEMO_START.copy()
                reasons.append(str(exc) if self.bus.get_snapshot()["follower_connected"] else "从臂离线")
            if not pose:
                reasons.append("未示教，使用示例目标")
            elif pose["calibration"] != fingerprint(env["cal"]) or pose["port"] != env["port"]:
                reasons.append("设备或标定已改变，请重新示教")
            if not env["lamp"]["calibrated"]:
                reasons.append("灯箱未标定")
            if not settings:
                reasons.append("未配置原石区及运动参数")
            elif settings["version"] != fingerprint(env):
                reasons.append("请复核禁入区及运动参数并重新保存")
            if settings:
                settings = Profile.model_validate(
                    {k: v for k, v in settings.items() if k != "version"}
                ).model_dump()
            self.profile = settings or DEMO_PROFILE
            self.cancelled = threading.Event()
            target = (pose["ticks"] if pose else DEMO_GOAL)[:5] + [start[5]]
            self.plan = {
                "plan_id": uuid4().hex,
                "state": "planning",
                "reasons": reasons,
                "executable": False,
                "example_start": self.source is None,
                "target": ticks_to_urdf_joints(target, env["cal"]),
            }
            threading.Thread(
                target=self.compute, args=(env, start, target), daemon=True, name="photo-plan"
            ).start()
            return dict(self.plan)

    def compute(self, env: dict, start: list, target: list) -> None:
        """Validate the path and publish a decimated copy for visualization."""
        begin = time.monotonic()
        try:
            world = physics.CollisionWorld(env["cal"], env["lamp"], self.profile.get("zone"))
            settings = dict(self.profile)
            # Enlarge the clearance budget for all five axes' simultaneous tracking
            # error and the sliding jaw. Demo-only paths have no tracking allowance.
            settings["margin_mm"] += 6 * settings.get("tracking_ticks", 0)
            result = physics.plan_motion(world, start, target, env["limits"], settings, self.cancelled)
            frames = result.pop("frames")
            count = len(frames)
            samples = min(241, count)
            ticks = [frames[round(i * (count - 1) / (samples - 1))] for i in range(samples)]
            joints = [ticks_to_urdf_joints(t, env["cal"]) for t in ticks]
            points = [compute_tcp_pose(j) for j in joints]
            coords = [[p[k + "_mm"] for k in "xyz"] for p in points]
            length = sum(math.dist(a, b) for a, b in zip(coords, coords[1:], strict=False))
            trajectory = {
                "name": "拍照位避障",
                "fps": result["fps"],
                "duration_s": result["duration_s"],
                "frame_count": count,
                "sampled_ticks": ticks,
                "sampled_urdf": joints,
            }
            with self.lock:
                if self.cancelled.is_set():
                    raise InterruptedError("已取消")
                if self.signature() != self.stamp:
                    raise RuntimeError("配置已更新，请重新规划")
                self.frames = frames
                self.deadline = time.monotonic() + max(120, result["duration_s"] + 60)
                self.plan.update(
                    **result,
                    state="ready",
                    trajectory=trajectory,
                    length_mm=round(length, 1),
                    planning_ms=round((time.monotonic() - begin) * 1000),
                    executable=not self.plan["reasons"],
                )
                self.logs.emit(
                    "拍照位轨迹已验证 · " + ("仅供预演" if self.plan["reasons"] else "等待确认"), "ok"
                )
        except Exception as exc:
            with self.lock:
                collision = getattr(exc, "collision", None)
                self.plan.update(collision=collision[1:] if collision else None)
                self.finish(str(exc) or "规划失败")

    def finish(self, error: str) -> None:
        """Latch the terminal state and consume execution permission."""
        with self.lock:
            if self.cancelled.is_set():
                state, message = "cancelled", "拍照位任务已取消"
            elif error:
                state, message = "failed", error
            else:
                state, message = "completed", "已到达拍照位，请手动拍照"
            self.plan.update(state=state, message=message, executable=False)
            self.logs.emit(
                message, "ok" if state == "completed" else "warn" if state == "cancelled" else "err"
            )

    def get(self, plan_id: str) -> dict:
        """Return a snapshot only for the current opaque plan ID."""
        with self.lock:
            if plan_id != self.plan.get("plan_id"):
                raise HTTPException(404, "规划已失效")
            if (
                self.plan["state"] == "ready"
                and self.plan["executable"]
                and (time.monotonic() > self.deadline or self.signature() != self.stamp)
            ):
                self.finish("规划已超时或配置改变，请重新计算")
            return dict(self.plan)

    def execute(self, request: PlanId) -> dict:
        """Validate identity, calibration and start before handing off to the bus."""
        with self.lock:
            plan = self.get(request.plan_id)
            if plan["state"] != "ready" or not plan["executable"] or not self.source:
                raise HTTPException(409, "此规划不可执行")

            def validate() -> None:
                if self.signature() != self.stamp:
                    raise RuntimeError("标定或配置已改变，请重新规划")

            try:
                validate()
                if (
                    time.monotonic() > self.deadline
                    or self.bus.read_photo_pose(self.source) != self.frames[0]
                ):
                    raise RuntimeError("规划超时、起姿或夹爪开度已改变，请重新规划")
                self.plan.update(state="executing", executable=False)
                self.bus.launch_photo_motion(
                    self.source,
                    self.frames,
                    plan["fps"],
                    self.profile["tracking_ticks"],
                    self.cancelled,
                    validate,
                    self.finish,
                )
            except Exception as exc:
                self.finish(str(exc))
                raise HTTPException(409, str(exc)) from exc
            return dict(self.plan)

    def close(self) -> None:
        """Signal the current planner or motion worker to stop."""
        self.cancelled.set()

    def cancel(self, request: PlanId) -> dict:
        """Stop only the referenced photo task."""
        with self.lock:
            plan = self.get(request.plan_id)
            if plan["state"] in ("executing", "planning", "ready"):
                self.close()
                if plan["state"] == "ready":
                    self.finish("")
            return dict(self.plan)
