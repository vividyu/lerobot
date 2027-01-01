"""Independent photo teaching and single-use, gateway-owned motion plans."""

from __future__ import annotations

import hashlib
import json
import math
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict

from . import photo_planner as physics
from .board_model import board_label
from .bus_manager import NexArmBusManager, compute_tcp_pose, qt, ticks_to_urdf_joints, v1_joint_limits

if TYPE_CHECKING:
    from .color_sort import ColorSort

# These examples have no hardware authority, including after reconnect.
DEMO_START = [1024, 2400, 1200, 2048, 2048, 1790]
DEMO_GOAL = [1100, 1828, 1241, 1511, 2048, 1790]
DEMO_PROFILE = {"speed": 130, "acceleration": 180, "margin_mm": 5}
HIGH_HOME_J3_OFFSET = 160
DESTINATIONS = {"photo": "拍照位", "home": "待命位", "high_home": "高位待命"}
MOTION_LIMITS = {"speed": 240, "acceleration": 300, "margin_mm": 5}


def high_home_target(home: list[int], grip: int, cal: dict, limits) -> list[int]:
    """Resolve the same taught pose and live jaw aperture for both desktop entry points."""
    target = [*home[:5], grip]
    original = compute_tcp_pose(ticks_to_urdf_joints(target, cal))
    target[2] += HIGH_HOME_J3_OFFSET
    if target[2] > limits[2][1]:
        raise ValueError("高位待命超出 J3 限位，请复核待命位")
    if compute_tcp_pose(ticks_to_urdf_joints(target, cal))["z_mm"] <= original["z_mm"]:
        raise ValueError("当前待命位不适用抬高方案，请重新示教")
    return target


class StrictModel(BaseModel):
    """Reject unexpected inputs such as client-supplied waypoint lists."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)


class PlanId(StrictModel):
    """Reference to the sole plan owned by this gateway."""

    plan_id: str


class ExecutePlan(PlanId):
    """Accept the legacy confirmation flag for older Studio clients."""

    confirmed_pick_exit: bool = False


class ReturnRequest(StrictModel):
    """Choose a named destination. The client never supplies servo commands."""

    destination: Literal["home", "high_home"]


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

    def __init__(self, bus: NexArmBusManager, logs: Any, sorting: ColorSort | None = None) -> None:
        """Bind local state, routes and the hardware gateway."""
        self.bus, self.logs = bus, logs
        self.sorting = sorting
        self.pose_path = bus.config_path.with_name("photo_pose.json")
        self.lock = threading.RLock()
        self.cancelled = threading.Event()
        self.plan: dict = {}
        self.frames: list = []
        self.router = r = APIRouter(prefix="/api/photo-pose")
        r.get("")(self.status)
        r.post("/save")(self.save)
        r.post("/plan")(self.begin)
        r.post("/plan-return")(self.plan_return)
        r.get("/plan/{plan_id}")(self.get)
        r.post("/execute")(self.execute)
        r.post("/cancel")(self.cancel)

    def info(self) -> dict:
        """Return teaching metadata and offline display posture."""
        with self.lock:
            return {
                "pose": read(self.pose_path),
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
        sorting_cfg = qt.load_sorting_config(self.bus.config_path)
        limits = v1_joint_limits(sorting_cfg)
        return {
            "cal": self.bus.get_calibration(),
            "lamp": self.bus.get_lightbox_config(),
            # Only the in-flight plan is connection-specific. USB port names can change.
            "port": self.bus.get_snapshot()["follower_port"],
            "limits": limits,
            "home": sorting_cfg.get("poses", {}).get("home"),
        }

    def signature(self) -> tuple:
        """Bind the plan to active configuration and detect external file edits."""
        paths = [
            self.bus.cal_path,
            self.bus.lightbox_path,
            self.bus.config_path,
            self.pose_path,
        ]
        return (
            fingerprint(self.environment()),
            fingerprint(self.info()),
            tuple(p.stat().st_mtime_ns if p.exists() else None for p in paths),
        )

    def _validate_plan(self) -> None:
        """Only taught photo moves depend on photo/config file identities."""
        if self.plan["destination"] == "photo" and self.signature() != self.stamp:
            raise RuntimeError("标定或配置已改变，请重新规划")

    def _manual_environment(self, warnings: list[str]) -> dict:
        env = self.environment()
        if self.sorting:
            env["survey"], env["possible_load"] = self.sorting.manual_return_scene(warnings)
        return env

    @staticmethod
    def _return_start(actual: list[int], env: dict, warnings: list[str]) -> list[int]:
        start = list(actual)
        lo, hi = env["limits"][5]
        start[5] = min(hi, max(lo, actual[5]))
        if abs(start[5] - actual[5]) > 20:
            raise ValueError("J6 读数超出关节软限位，请核对实际开度。")
        if start[5] != actual[5]:
            warnings.append(f"夹爪读数 {actual[5]} 略超限，返程将保持在限位 {start[5]}。")
        return start

    def invalidate(self) -> None:
        """Discard only inactive plans."""
        if self.plan.get("state") in ("planning", "executing"):
            raise HTTPException(409, "请先取消当前规划或运动")
        self.plan = {}
        self.frames = []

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
                    "saved_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                },
            )
            self.logs.emit("已保存独立拍照位", "ok")
            return self.info()

    def begin(self) -> dict:
        """Keep the existing photo endpoint separate from return requests."""
        return self._begin("photo")

    def plan_return(self, request: ReturnRequest) -> dict:
        """Plan a return from the current arm, independently of the taught photo pose."""
        return self._begin(request.destination)

    def _resolve_nearby_home(self, target: list[int], env: dict) -> list[int]:
        """If saved folded home has <margin clearance, autonomously pick the closest safe pose nearby."""
        world = physics.CollisionWorld(env["cal"], env["lamp"])
        margin = MOTION_LIMITS["margin_mm"] / 1000
        if world.clearance(target)[0] > margin:
            return target
        limits = env["limits"]

        def _in_limits(q: list[int]) -> bool:
            return all(lo <= v <= hi for v, (lo, hi) in zip(q, limits, strict=True))

        # 优先仅微抬 J3（肘部），以最小改动脱离折叠贴近（如 link4/link2 净距不足）
        fallback: list[int] | None = None
        for dz in range(10, 261, 10):
            cand = [*target[:2], target[2] + dz, *target[3:]]
            if not _in_limits(cand):
                break
            d = world.clearance(cand)[0]
            if d > margin:
                if fallback is None:
                    fallback = cand
                if d >= margin + 0.002:
                    return cand
        if fallback is not None:
            return fallback

        # 若仅抬 J3 仍不足（例如腕部或肩部偏折），在待命位小邻域内按距离由近及远搜索最近安全点
        candidates: list[tuple[int, list[int]]] = []
        for dj3 in (0, 30, 60, 100, 140, 180, 220):
            for dj2 in (0, -40, 40, -80, 80, -120, 120):
                for dj4 in (0, -60, 60, -120, 120):
                    if dj3 == 0 and dj2 == 0 and dj4 == 0:
                        continue
                    cand = [
                        target[0],
                        target[1] + dj2,
                        target[2] + dj3,
                        target[3] + dj4,
                        target[4],
                        target[5],
                    ]
                    if _in_limits(cand):
                        candidates.append((abs(dj3) + abs(dj2) + abs(dj4), cand))
        candidates.sort(key=lambda item: item[0])
        for _cost, cand in candidates:
            d = world.clearance(cand)[0]
            if d > margin:
                if fallback is None:
                    fallback = cand
                if d >= margin + 0.002:
                    return cand
        return fallback if fallback is not None else target

    def _return_target(self, destination: str, grip: int, env: dict, warnings: list[str]) -> list[int]:
        home = env["home"]
        if not isinstance(home, list) or len(home) != 6 or any(type(x) is not int for x in home):
            raise HTTPException(409, "未保存有效待命位，请先在控制页示教待命位")
        target = [*home[:5], grip]
        if any(not lo <= t <= hi for t, (lo, hi) in zip(target, env["limits"], strict=True)):
            raise HTTPException(409, "待命位或当前夹爪开度超出关节限位")
        if destination == "high_home":
            requested = home[2] + HIGH_HOME_J3_OFFSET
            # qt.is_pose_sane treats 4090+ as a feedback spike, even if the
            # generic V1 write range would accept a command up to 4094.
            target[2] = min(requested, env["limits"][2][1], 4089)
            if target[2] != requested:
                warnings.append(f"高位待命 J3 已按软限位调整到 {target[2]} ticks。")
        elif destination == "home" and not env.get("survey"):
            adjusted = self._resolve_nearby_home(target, env)
            if adjusted != target:
                delta = [adjusted[i] - target[i] for i in range(6)]
                self.logs.emit(f"待命位原姿态净距不足，已自动微调至附近安全位（Δ={delta} ticks）", "info")
                target = adjusted
        return target

    def _begin(self, destination: str) -> dict:
        """Plan in one shared slot so a return cannot race a photo move."""
        with self.lock:
            if physics.mj is None:
                raise HTTPException(503, "请先运行 python nexarm.py --setup-planner")
            self.invalidate()
            warnings = []
            if destination == "photo":
                self.stamp = self.signature()
                env, pose = self.environment(), self.info()["pose"]
            else:
                try:
                    env = self._manual_environment(warnings)
                except (ValueError, OSError, KeyError, TypeError, AttributeError) as exc:
                    raise HTTPException(409, f"无法核对返程工位：{exc}") from exc
            reasons = []
            self.source = None
            try:
                source = self.bus.photo_source()
                start = self.bus.read_photo_pose(source)
                self.source = source
                if not self.bus.get_snapshot()["torque_enabled"]:
                    reasons.append("力矩已关闭")
            except Exception as exc:
                if destination != "photo":
                    raise HTTPException(409, f"无法读取返程起姿：{exc}") from exc
                start = DEMO_START.copy()
                reasons.append(str(exc) if self.bus.get_snapshot()["follower_connected"] else "从臂离线")
            if destination == "photo":
                if not pose:
                    reasons.append("未示教，使用示例目标")
                elif pose["calibration"] != fingerprint(env["cal"]):
                    reasons.append("关节标定已改变，请重新示教拍照位")
                target = (pose["ticks"] if pose else DEMO_GOAL)[:5] + [start[5]]
            else:
                try:
                    start = self._return_start(start, env, warnings)
                except ValueError as exc:
                    raise HTTPException(409, str(exc)) from exc
                target = self._return_target(destination, start[5], env, warnings)
                self.return_env = env
            self.cancelled = threading.Event()
            self.plan = {
                "plan_id": uuid4().hex,
                "destination": destination,
                "destination_label": DESTINATIONS[destination],
                "target_ticks": target,
                "state": "planning",
                "reasons": reasons,
                "warnings": warnings,
                "executable": False,
                "example_start": self.source is None,
                "target": ticks_to_urdf_joints(target, env["cal"]),
            }
            if env.get("survey"):
                table = env["survey"]["table"]
                self.plan["return_scene"] = board_label(table)
            threading.Thread(
                target=self.compute, args=(env, start, target), daemon=True, name="photo-plan"
            ).start()
            return dict(self.plan)

    def _route(self, env: dict, start: list[int], target: list[int]) -> dict:
        if env.get("survey"):
            from .table_return import TableReturn

            motion = TableReturn(env, env["survey"], manual=True)
            return motion.plan_manual(
                start, target, self.cancelled, high_home=self.plan["destination"] == "high_home",
            )
        world = physics.CollisionWorld(env["cal"], env["lamp"])
        settings = MOTION_LIMITS if self.source is not None else DEMO_PROFILE
        try:
            return physics.plan_motion(world, start, target, env["limits"], settings, self.cancelled)
        except physics.PlanningError:
            if self.plan["destination"] == "photo":
                raise
            from .table_return import direct_retry

            return direct_retry(world, start, target, env["limits"], self.cancelled, fps=physics.PLAN_HZ)

    def _warnings(self, warnings: list[str], result: dict) -> None:
        if result.get("direct_retry"):
            warnings.append("已切换平滑直达轨迹，按较小净距复核了实体路径。")
        if result.get("vertical_retry"):
            warnings.append("夹爪靠近底板，已按较小净距规划原地垂直退出。")
        for message in dict.fromkeys(warnings):
            self.logs.emit(message, "warn")

    def _trajectory(self, env: dict, frames: list, result: dict) -> dict:
        """Describe the route actually used, including a changed execution start."""
        count = len(frames)
        samples = min(241, count)
        ticks = [frames[0]] if count <= 1 else [
            frames[round(i * (count - 1) / (samples - 1))] for i in range(samples)
        ]
        joints = [ticks_to_urdf_joints(t, env["cal"]) for t in ticks]
        points = [compute_tcp_pose(j) for j in joints]
        coords = [[p[k + "_mm"] for k in "xyz"] for p in points]
        length = sum(math.dist(a, b) for a, b in zip(coords, coords[1:], strict=False))
        trajectory = {
            "name": self.plan["destination_label"] + "避障",
            "fps": result["fps"],
            "duration_s": result["duration_s"],
            "frame_count": count,
            "sampled_ticks": ticks,
            "sampled_urdf": joints,
        }
        return {"trajectory": trajectory, "length_mm": round(length, 1)}

    def compute(self, env: dict, start: list, target: list) -> None:
        """Validate the path and publish a decimated copy for visualization."""
        begin = time.monotonic()
        try:
            result = self._route(env, start, target)
            frames = result.pop("frames")
            summary = self._trajectory(env, frames, result)
            with self.lock:
                if self.cancelled.is_set():
                    raise InterruptedError("已取消")
                self._validate_plan()
                self._warnings(self.plan["warnings"], result)
                self.frames = frames
                if self.plan["destination"] == "photo":
                    self.deadline = time.monotonic() + max(120, result["duration_s"] + 60)
                already_there = bool(result.get("already_there"))
                self.plan.update(
                    **result,
                    state="ready",
                    **summary,
                    planning_ms=round((time.monotonic() - begin) * 1000),
                    executable=not self.plan["reasons"],
                    message="已在目标位置，无需移动" if already_there else "",
                )
                self.logs.emit(
                    self.plan["destination_label"] + "轨迹已验证 · " + ("仅供预演" if self.plan["reasons"] else "等待确认"), "ok"
                )
        except Exception as exc:
            with self.lock:
                collision = getattr(exc, "collision", None)
                self.plan.update(collision=collision[1:] if collision else None)
                self.finish(str(exc) or "规划失败")

    def finish(self, error: str) -> None:
        """Latch the terminal state and consume execution permission."""
        with self.lock:
            label = self.plan["destination_label"]
            if self.cancelled.is_set():
                state, message = "cancelled", f"{label}任务已取消"
            elif error:
                state, message = "failed", error
            else:
                state = "completed"
                message = "已到达拍照位，请手动拍照" if self.plan["destination"] == "photo" else f"{label}返程指令已发完"
                if self.plan.get("already_there"):
                    message = f"已在{label}附近，无需移动"
                report = self.bus.get_snapshot()["last_motion_report"]
                if report and report.get("diffs"):
                    if self.plan["destination"] != "photo" and not report.get("precision_ok"):
                        message = f"{label}返程指令已发完，未确认到位，后续从实测位置规划"
                    message += f" · 实测偏差 {report['diffs']} ticks"
            self.plan.update(state=state, message=message, executable=False)
            self.logs.emit(
                message, "ok" if state == "completed" else "warn" if state == "cancelled" else "err"
            )

    def get(self, plan_id: str) -> dict:
        """Return a snapshot only for the current opaque plan ID."""
        with self.lock:
            if plan_id != self.plan.get("plan_id"):
                raise HTTPException(404, "规划已失效")
            if self.plan["destination"] == "photo" and self.plan["state"] == "ready" and self.plan["executable"]:
                try:
                    if time.monotonic() > self.deadline:
                        raise RuntimeError("规划已超时，请重新计算")
                    self._validate_plan()
                except Exception as exc:
                    self.finish(str(exc) or "配置改变，请重新计算")
            return dict(self.plan)

    def _refresh_return(self, plan: dict) -> None:
        """Rebase a single accepted return without holding the cancellation lock during planning."""
        warnings: list[str] = []
        env = self._manual_environment(warnings)
        # Joint drift can be rebased, but the operator reviewed one specific
        # board. Never silently transfer that approval to a different print.
        previous = (self.return_env.get("survey") or {}).get("table") or {}
        current = (env.get("survey") or {}).get("table") or {}
        if previous.get("board_model") != current.get("board_model"):
            raise RuntimeError("底板版本已切换，请重新规划返程。")
        if not isinstance(env["home"], list) or env["home"][:5] != self.return_env["home"][:5]:
            raise RuntimeError("待命位坐标已修改，请重新选择返程目标。")
        actual = self._return_start(self.bus.read_photo_pose(self.source), env, warnings)
        if actual == self.frames[0] and env == self.return_env:
            return
        target = [*plan["target_ticks"][:5], actual[5]]
        result = self._route(env, actual, target)
        frames = result.pop("frames")
        summary = self._trajectory(env, frames, result)
        with self.lock:
            if self.cancelled.is_set():
                raise InterruptedError("已取消")
            self._warnings(warnings, result)
            self.frames = frames
            for key in ("pick_exit", "elbow_departure", "direct_retry", "vertical_retry", "already_there"):
                self.plan.pop(key, None)
            self.plan.update(
                **result, **summary, message="", target_ticks=target, target=ticks_to_urdf_joints(target, env["cal"]),
                warnings=list(dict.fromkeys([*plan["warnings"], *warnings])), rebased=True,
                execution_start=actual, execution_frame_count=len(frames),
            )
            self.logs.emit("已从最新实测姿态衔接返程，保持当前夹爪开度。", "info")

    def execute(self, request: ExecutePlan) -> dict:
        """Consume confirmation once. A manual return is independent of the photo preview."""
        with self.lock:
            plan = self.get(request.plan_id)
            if plan["state"] != "ready" or not plan["executable"] or not self.source:
                raise HTTPException(409, "此规划不可执行")
            manual = plan["destination"] != "photo"
            self.plan.update(state="executing", executable=False)
        try:
            if manual:
                # Publish the stop button immediately, including during a new RRT search.
                with self.lock:
                    threading.Thread(
                        target=self._dispatch_return, args=(plan,), daemon=True, name="manual-return",
                    ).start()
                    return dict(self.plan)
            self._validate_plan()
            if time.monotonic() > self.deadline:
                raise RuntimeError("规划超时，请重新规划")
            self.bus.read_photo_pose(self.source)
            return self._launch(plan)
        except Exception as exc:
            self.finish(str(exc))
            raise HTTPException(409, str(exc)) from exc

    def _dispatch_return(self, plan: dict) -> None:
        try:
            self._refresh_return(plan)
            if self.sorting and self.sorting.busy():
                raise RuntimeError("分拣任务进行中，无法返程。")
            self._launch(plan)
        except Exception as exc:
            self.finish(str(exc) or "返程未执行")

    def _launch(self, plan: dict) -> dict:
        with self.lock:
            if self.cancelled.is_set():
                raise InterruptedError("已取消")
            self.bus.launch_photo_motion(
                self.source, self.frames, self.plan["fps"], self.cancelled, self._validate_plan,
                self.finish, destination=plan["destination_label"], manual_return=plan["destination"] != "photo",
            )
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
