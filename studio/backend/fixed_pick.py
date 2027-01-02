"""Server-owned R1/R2 preset, optional teaching records and motion plans. No frame input from HTTP clients."""

from __future__ import annotations

import threading
import time
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

import cv2
import numpy as np
from pydantic import Field

from . import (
    color_vision,
    fixed_pick_motion,
    fixed_vision,
    photo_planner,
    r1_tray,
    seg_perception,
    table_unfold,
    table_vision,
)
from .board_model import is_printed
from .color_task import encode, fresh, fresh_front
from .photo_pose import MOTION_LIMITS, StrictModel, fingerprint, read, store
from .sort_round import SortRound, for_color

if TYPE_CHECKING:
    from .color_sort import ColorSort

# Keep compatible taught poses when changing the motion planner or replay semantics.
_FORMAT = 1
_REPLAY_VERSION = 2
_OBSERVE = "识别玉石与落点"


class FixedRequest(StrictModel):
    """Bind a read-only operation on the follower to the currently displayed station."""

    calibration_id: str = Field(pattern=r"^[a-f0-9]{32}$")


class FixedPlanRequest(FixedRequest):
    """Bind the operation before dispatch so cancellation can overtake the request."""

    planning_token: str = Field(pattern=r"^[a-f0-9]{32}$")


class FixedPlanCancel(StrictModel):
    """Cancel a single compilation, never a motion or a visual preflight."""

    planning_token: str = Field(pattern=r"^[a-f0-9]{32}$")


class FixedStart(StrictModel):
    """Require an explicit server-issued plan, station calibration, control version and safety confirmations."""

    calibration_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    fixed_plan_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    control_version: int = Field(ge=0)
    confirmed: bool
    confirmed_empty: bool = False
    allow_folded_open: bool = Field(default=False, strict=True)
    seg_model_id: str | None = Field(default=None, pattern=r"^(opencv|[a-f0-9]{32})$")
    wrist_seg_model_id: str | None = Field(default=None, pattern=r"^(opencv|[a-f0-9]{32})$")


def _save(path: Path, fields: dict) -> None:
    data = {**fields, "version": _FORMAT, "saved_at": datetime.now().astimezone().isoformat()}
    store(path, {**data, "checksum": fingerprint(data)})


def _load(path: Path, name: str) -> dict:
    try:
        data = read(path)
        if not isinstance(data, dict) or data.get("version") != _FORMAT:
            raise ValueError
        expected = data.pop("checksum", None)
        if expected != fingerprint(data):
            raise ValueError
    except (ValueError, TypeError, RecursionError) as exc:
        raise ValueError(f"{name}文件无效或版本已改变，请重新准备。") from exc
    return data


def _geometry_cfg(cfg: dict) -> dict:
    """Ignore visual-sorting mode policy when fingerprinting station geometry."""
    return {k: v for k, v in cfg.items() if k != "collision_only_mode"}


def _station_fingerprints(cfg: dict) -> set[str]:
    """Accept both policy-independent and legacy collision_only_mode station fingerprints."""
    base = _geometry_cfg(cfg)
    return {
        fingerprint(base),
        fingerprint(cfg),
        fingerprint({**base, "collision_only_mode": False}),
        fingerprint({**base, "collision_only_mode": True}),
    }


def _context(cfg: dict, env: dict) -> str:
    return fingerprint({
        "config": _geometry_cfg(cfg),
        "environment": env,
        "motion": MOTION_LIMITS,
        "replay": _REPLAY_VERSION,
        "version": _FORMAT,
    })


class FixedPick:
    """One on-demand colour, one independent teaching record and one immutable route per station."""

    def __init__(self, owner: ColorSort) -> None:
        """Keep machine-local coordinates separate from automatic sorting and photo poses."""
        self.owner = owner
        self.planning = False
        self.planning_token = uuid4().hex
        self._plan_cancel = threading.Event()
        self._cache: tuple | None = None

    def cancel_plan(self, token: str | None = None) -> None:
        """Under the owner lock, ignore late cancels and invalidate a request still in transit."""
        if token is not None and token != self.planning_token:
            return
        if self.planning:
            self._plan_cancel.set()
        else:
            self._retire_plan_request()

    def _retire_plan_request(self) -> None:
        self.planning = False
        self.planning_token = uuid4().hex
        self._cache = None

    def _record(self, kind: str) -> Path:
        # Keep the existing R1 files intact when a new R2 station is taught.
        table = (self.owner.state["config"] or {}).get("table") or {}
        prefix = "fixed_pick_r2" if table.get("board_model") == "u_r2" else "fixed_pick"
        return self.owner.path.with_name(f"{prefix}_{kind}.json")

    @property
    def pose_path(self) -> Path:
        """Return the teaching record for the active board."""
        return self._record("pose")

    @property
    def plan_path(self) -> Path:
        """Return the trajectory for the active board."""
        return self._record("plan")

    def _station(self, calibration_id: str) -> tuple[dict, dict]:
        sort = self.owner
        if sort.busy() or sort.stress.running():
            raise ValueError("请先结束当前分拣任务或压力测试。")
        cfg = sort.state["config"]
        if not calibration_id or calibration_id != sort.state["calibration_id"]:
            raise ValueError("工位标定已变化，请刷新后重新核对。")
        sort.require_saved(cfg)
        if sort.state["possible_load"] or sort.load_marker.exists():
            raise ValueError("上轮可能仍持物，请先处理并人工确认空爪。")
        return self._inputs()

    def _inputs(self) -> tuple[dict, dict]:
        cfg = self.owner.state["config"]
        table = (cfg or {}).get("table") or {}
        if self.owner.state.get("needs_review") or not is_printed(table) or not table.get("surveyed"):
            raise ValueError("请先保存已实测的 R1/R2 比赛工位。")
        if photo_planner.mj is None:
            raise ValueError("当前环境缺少 MuJoCo，请先在 nexarm 环境安装规划依赖。")
        if sum(s["color"] == "green" for s in table.get("destinations") or []) != 1:
            raise ValueError("请先设置唯一的绿色玉石落点。")
        if r1_tray.enabled(table):
            r1_tray.resolve_trays(table, require_confirmed=True)
        return for_color(cfg, "green"), self.owner.environment()

    def _use_model(self) -> bool:
        return self._record("preset").exists() or not self.pose_path.exists()

    def _pose(self, cfg: dict, env: dict) -> dict:
        if self._use_model():
            # The default needs no pose file or synthetic encoder readings.
            # Explicitly restoring the preset also invalidates prior plan IDs.
            choice = self._record("preset")
            key = _load(choice, "预设点")["pose_id"] if choice.exists() else "preset"
            return {"pose_id": key, "ticks": None, "pick_xy": fixed_pick_motion.preset_xy(cfg["table"])}
        pose = _load(self.pose_path, "抓取位")
        if pose.get("calibration") != fingerprint(env["cal"]) or pose.get("station") not in _station_fingerprints(cfg):
            raise ValueError("工位或机械臂零位已改变，请改用右下预设点或重新示教。")
        return pose

    def _route(self, cfg: dict, env: dict, pose: dict) -> dict:
        if not self.plan_path.exists():
            raise ValueError("请先生成并预演抓放路径。")
        plan = _load(self.plan_path, "抓放路径")
        if (
            plan.get("pose_id") != pose["pose_id"]
            or plan.get("context") != _context(cfg, env)
            or plan.get("taught_ticks") != pose["ticks"]
            or plan.get("pick_xy") != pose["pick_xy"]
        ):
            raise ValueError("抓取点、工位、待命位、关节参数或规划版本已改变，请重新生成路径。")
        return plan

    def status(self) -> dict:
        """Report readiness without granting motion authority."""
        # Polling /status must not deserialize an entire trajectory every time.
        # Motion and preview always reload and verify both records independently.
        info = {
            "available": False,
            "ready": False,
            "taught": False,
            "reason": "",
            "plan_id": "",
            "planning": self.planning,
            "planning_token": self.planning_token,
        }
        cfg_raw = self.owner.state["config"]
        table_raw = (cfg_raw or {}).get("table") or {}
        if self.owner.state.get("needs_review") or not is_printed(table_raw) or not table_raw.get("surveyed"):
            return info
        try:
            cfg, env = self._inputs()
            info["available"] = True
            files = (self.pose_path, self.plan_path, self._record("preset"))
            info["source"] = "preset" if self._use_model() else "taught"
            key = (
                _context(cfg, env),
                self.planning,
                *(p.stat().st_mtime_ns if p.exists() else None for p in files),
            )
            if self._cache and self._cache[0] == key:
                return self._cache[1].copy()
            pose = self._pose(cfg, env)
            table = cfg["table"]
            slot = next(s for s in table["destinations"] if s["color"] == "green")
            info.update(
                taught=pose["ticks"] is not None, pick_xy=pose["pick_xy"],
                number=slot["id"], place_xy=slot["xy"],
            )
            if info["source"] == "preset":
                x, y = pose["pick_xy"]
                left, _, _, top = table["board_bounds"]
                _, bottom, right, _ = table["pick_bounds"]
                info.update(
                    board_xy=[round(x - left, 3), round(top - y, 3)],
                    inset_mm=[round(right - x, 3), round(y - bottom, 3)],
                )
            if self.planning:
                info["reason"] = "正在规划抓放及返程。"
            else:
                plan = self._route(cfg, env, pose)
                for k in ("plan_id", "number", "place_xy", "pick_xy", "duration_s", "min_clearance_mm"):
                    info[k] = plan[k]
                info["ready"] = True
            self._cache = (key, info.copy())
        except (ValueError, OSError, RuntimeError, TypeError, KeyError) as exc:
            info["reason"] = str(exc) or "请重新检查示教数据。"
        return info

    def use_preset(self, calibration_id: str) -> dict:
        """Persist the choice by board while leaving any prior hand-taught pose and visual batch intact."""
        self._station(calibration_id)
        _save(self._record("preset"), {"pose_id": uuid4().hex})
        self._cache = None
        self.owner.logs.emit("定点抓放 · 已选用取料框右下预设点，请重新生成路径。", "info")
        return self.status()

    def teach(self, calibration_id: str) -> dict:
        """Only a verified stationary follower measurement can replace the taught point."""
        cfg, env = self._station(calibration_id)
        bus = self.owner.bus
        ticks = bus.read_photo_pose(bus.photo_source())
        xy = fixed_pick_motion.teach_xy(cfg, env, ticks)
        if _context(*self._station(calibration_id)) != _context(cfg, env):
            raise ValueError("读取时工位参数已变化，请重新示教。")
        _save(
            self.pose_path,
            {
                "pose_id": uuid4().hex,
                "ticks": ticks,
                "pick_xy": xy,
                "calibration": fingerprint(env["cal"]),
                "station": fingerprint(_geometry_cfg(cfg)),
            },
        )
        self._record("preset").unlink(missing_ok=True)
        self._cache = None
        self.owner.logs.emit("定点抓放 · 已读取抓取位，请生成路径。", "info")
        return self.status()

    def plan(self, calibration_id: str, planning_token: str) -> dict:
        """Compile outside the status lock without disturbing any existing visual sorting round."""
        sort = self.owner
        with sort.lock:
            if planning_token != self.planning_token:
                raise ValueError("本次定点规划已取消或已结束，请重新规划。")
            cfg, env = self._station(calibration_id)
            pose = self._pose(cfg, env)
            context = _context(cfg, env)
            sort.reach.stop()
            self._plan_cancel = cancel = threading.Event()
            self.planning = True
            self._cache = None
        try:
            plan = fixed_pick_motion.build_plan(cfg, env, pose["ticks"], cancel)
            with sort.lock:
                sort.require_saved(sort.state["config"])
                if cancel.is_set():
                    raise ValueError("已取消规划。")
                if context != _context(*self._inputs()) or self._pose(cfg, env) != pose:
                    raise ValueError("工位或抓取点在规划期间发生变化，请重新生成。")
                _save(
                    self.plan_path, dict(plan, plan_id=uuid4().hex, pose_id=pose["pose_id"], context=context)
                )
                self._retire_plan_request()
                sort.logs.emit("定点抓放 · 已生成抓取、搬运及返程轨迹。", "info")
                return self.status()
        except Exception as exc:
            with sort.lock:
                if self.planning and self._plan_cancel is cancel:
                    self._retire_plan_request()
            text = "已取消规划。" if isinstance(exc, InterruptedError) else (str(exc) or "固定轨迹规划失败。")
            sort.logs.emit("定点抓放 · " + text, "warn" if cancel.is_set() else "err")
            if isinstance(exc, InterruptedError):
                raise ValueError("已取消规划。") from exc
            raise

    def preview(self) -> dict:
        """Concatenate the nominal frames for animation without any hardware calls."""
        if self.planning:
            raise ValueError("正在规划固定抓放路径，请稍候。")
        cfg, env = self._inputs()
        plan = self._route(cfg, env, self._pose(cfg, env))
        frames = []
        for segment in plan["segments"]:
            part = segment["frames"]
            frames.extend(part[1:] if frames and frames[-1] == part[0] else part)
        return {"plan_id": plan["plan_id"], "fps": plan["fps"], "frames": frames}

    def start(self, req: FixedStart) -> dict:
        """Reserve exactly one green transfer in the normal PC motion slot."""
        sort = self.owner
        sort.check_control_version(req.control_version)
        if not req.confirmed or not req.confirmed_empty:
            raise ValueError("请确认启动定点抓取，并核对空爪、摆位和目标盘。")
        cfg, env = self._station(req.calibration_id)
        if req.seg_model_id and req.seg_model_id != sort._seg_model():
            raise ValueError("分拣识别版本已变化，请重新确认本轮操作。")
        if req.wrist_seg_model_id and req.wrist_seg_model_id != sort._wrist_seg_model():
            raise ValueError("夹爪识别版本已变化，请重新确认本轮操作。")
        plan = self._route(cfg, env, self._pose(cfg, env))
        if req.fixed_plan_id != plan["plan_id"]:
            raise ValueError("抓放路径已变化，请重新核对。")
        if not req.allow_folded_open and plan["segments"][0]["step"] in (
            table_unfold.ESCAPE_STEP,
            table_unfold.OPEN_STEP,
        ):
            raise ValueError("请先核实空爪及展开空间，再确认本轮抓放。")
        source = sort.bus.sort_source()
        sort.stamp = sort.signature()
        sort.reach.stop()
        sort.cancel = threading.Event()
        steps = [_OBSERVE, *dict.fromkeys(segment["step"] for segment in plan["segments"])]
        sort.clear_observation("正在核对双摄和工位。", color="green", steps=steps, fixed_pick_run=True)
        sort.round = SortRound(cfg, ["green"])
        sort.publish(phase="planning", auto_run=True, fixed_pick_run=True, batch=sort.round.snapshot(), step=_OBSERVE)
        sort.launch(source, lambda: self._run(cfg, env, plan))
        return sort.status()

    def _publish_raw_mask(self, cfg: dict, frame: np.ndarray) -> None:
        """Keep image-space obstacle checks even when pickup segmentation is unavailable."""
        sort = self.owner
        model = sort._seg_model()
        obstacle = False
        if model == "opencv":
            mask = color_vision.target_pixels(frame, "green", cfg).astype(np.uint8) * 255
        else:
            mask = np.zeros(frame.shape[:2], dtype=np.uint8)
            for item in sort.segmenter.predict(frame, model):
                if item["color"] == "obstacle":
                    obstacle = True
                elif item["color"] in (None, "green"):
                    cv2.fillPoly(mask, [np.int32(item["points"])], 255)
        sort.publish(mask_image=encode(mask))
        if obstacle:
            raise ValueError("全景图中检测到障碍物，请核对工作区。")

    def _observe(self, cfg: dict, plan: dict, front, wrist) -> None:
        """Acquire a real pair before moving. Detection coordinates never enter the saved trajectory."""
        from .color_sort import _describe

        sort = self.owner
        capture = sort._capture_run(cfg)
        if capture:
            capture.context.update(scope="pick", number=plan["number"], color="green", rechecks=0)
        wrist_raw = fresh(wrist, cancel=sort.cancel)
        report = color_vision.inspect_wrist(
            wrist_raw,
            "green",
            cfg=cfg,
            raw_frame=wrist_raw,
            segmenter=sort.segmenter,
            pick_align=True,
            pregrasp=True,
        )
        sort.publish(wrist_image=encode(wrist_raw), wrist_observation=report["outcome"])
        last = None

        def remember(frame: np.ndarray) -> None:
            nonlocal last
            last = frame
            if capture:
                capture.remember(frame)

        try:
            sample = fresh_front(front, cfg, sort._guard_auto, cancel=sort.cancel, on_frame=remember)
        except table_vision.MissingMarks as exc:
            if last is None:
                raise
            sort._guard_auto()
            if capture:
                capture.reject(exc)
            raw = encode(last)
            sort.publish(raw_image=raw, image=raw, scene=None)
            self._publish_raw_mask(cfg, last)
            sort.emit_warning("front_view", f"全景图缺少定位码，未核对目标盘。{exc}", _OBSERVE)
            return
        try:
            image, runtime, board, quality = table_vision.prepare_front(sample, cfg, defer_pick_quality=True)
        except ValueError as exc:
            # Calibration, pose, reference and destination errors cannot authorise raw fallback.
            if capture:
                capture.reject(exc)
            raise
        # Check destination tray presence/vacancy independently of pick-zone segmentation.
        # A transient YOLO miss in the pick zone must never bypass a registered drop-slot check.
        slot_cfg = for_color(runtime, "green")
        if slot_cfg["table"].get("destinations"):
            number = next(s["id"] for s in slot_cfg["table"]["destinations"] if s["color"] == "green")
            slot_cfg["place"] = slot_cfg["drop_zones"][number]
            quality["front_place"] = slot_cfg["drop_quality"][number]
        slots = fixed_vision.observed_slots(image, slot_cfg)
        issue = fixed_vision.target_issue(slot_cfg["table"], slots)
        target = slot_cfg["table"]["fixed_drop"]["xy"]
        # Continuous visual sorting can tolerate a focus warning. Fixed playback
        # has no later visual correction and must use the selected tray's own report.
        place = quality["front_place"]
        if not issue and not place["ok"]:
            issue = place["reason"] or "目标落点画面不可用，无法确认空闲。"
        if not issue and not any(row["xy"] == target and row["state"] == "empty" for row in slots):
            issue = "目标落点画面不可用，无法确认空闲。"
        # Only pickup failures may downgrade to image-space detection, and only
        # once the destination has been positively verified as empty.
        reason = ValueError(issue) if issue else None
        pick = quality["front_pick"]
        if reason is None and not pick["ok"] and not pick.get("bypassed"):
            reason = ValueError(pick["reason"])
        if reason is None:
            try:
                seg_perception.apply(sort.segmenter, sample, image, runtime, board, quality)
            except (table_vision.FocusError, table_vision.ExposureError) as exc:
                reason = exc
        if reason is not None:
            raw = table_vision.raw_frame(sample)
            sort.publish(
                board=board,
                quality=quality,
                raw_image=encode(raw),
                image=encode(image),
                scene={"slots": slots, "items": [], "stone": None, "tray": None, "reason": str(reason)},
            )
            if capture:
                capture.reject(reason)
            if issue:
                raise reason
            self._publish_raw_mask(cfg, raw)
            sort.emit_warning("front_view", f"目标盘已核对，取料区按固定坐标执行。{reason}", _OBSERVE)
            return
        scene, view = _describe(sample, image, runtime, board, quality, "green", slots=slots)
        if capture:
            capture.observe(table_vision.raw_frame(sample), view.get("board"))
        scene.pop("occlusion_note", None)
        sort.publish(scene=scene, **view)
        if issue := fixed_vision.target_issue(slot_cfg["table"], scene.get("slots", [])):
            raise ValueError(issue)
        if any(s.get("obstacle") for s in scene.get("items", [])):
            raise ValueError("取料区检测到障碍物，请检查工位后重新开始。")
        if scene.get("reason"):
            sort.emit_warning("front_view", scene["reason"], _OBSERVE)

    def _show_wrist(self, wrist) -> None:
        """A preview failure at the taught point must not stall the arm's command stream."""
        sort = self.owner
        try:
            if hasattr(wrist, "latest_before"):
                now = time.perf_counter()
                latest = wrist.latest_before(now)
                if not latest or not 0 <= now - latest[0] < 0.4:
                    raise RuntimeError("画面过期")
                frame = latest[1]
            else:
                frame = fresh(wrist, cancel=sort.cancel)
            sort.publish(wrist_image=encode(frame))
        except Exception as exc:
            sort.publish(wrist_image="")
            sort.emit_warning("wrist_view", f"未取得当前夹爪画面，{exc}")

    def _run(self, cfg: dict, env: dict, plan: dict) -> None:
        sort = self.owner
        batch = sort.round
        item = batch.items[0]
        batch.current = item["number"]
        item["state"] = "running"

        def guard():
            if sort.cancel.is_set() or not sort.bus.pick_valid(sort.cancel):
                raise RuntimeError("分拣已停止或电脑控制已失效。")

        def mark_load(holding: bool):
            # Persist strict load protection across mode switches and restarts even if interrupted before contact feedback.
            sort.publish(possible_load=holding, **({"load_jammed": True} if holding else {}))

        def publish(**values):
            step = values.get("step")
            if step and step != sort.state["step"]:
                guard()
                sort.validate()
                if step in ("下降抓取", "合爪"):
                    self._show_wrist(wrist)
            sort.publish(**values)

        try:
            sort.publish(batch=batch.snapshot(), message="正在识别绿色玉石和落点。")
            sort._prepare_vision(cfg)
            with sort._capture_pair(sort.indices(), cfg["table"]) as (front, wrist):
                self._observe(cfg, plan, front, wrist)
                sort._guard_auto()
                if _context(*self._inputs()) != plan["context"]:
                    raise RuntimeError("工位或待命位已发生变化，请重新规划。")
                sort.publish(phase="running")
                sort.logs.emit(f"绿色玉石 · 双摄识别结束，开始执行固定轨迹 {plan['plan_id'][:8]}。", "info")
                fixed_pick_motion.execute_plan(
                    plan,
                    cfg,
                    env,
                    sort.bus,
                    guard,
                    publish,
                    mark_load,
                    cameras=(front, wrist),
                    cancel=sort.cancel,
                )
            with sort.lock:
                guard()
                if sort.state["possible_load"] or sort.load_marker.exists():
                    raise RuntimeError("夹爪状态未确认，请核对实物。")
                item.update(state="completed", delivery_status="unverified")
                batch.current = None
                message = "抓放动作已完成，已回待命位。请核对实际落盘情况。"
                sort.publish(
                    phase="completed",
                    message=message,
                    batch=batch.snapshot(),
                    verification={"source": "fixed_pick", "delivery_status": "unverified", "cleared": False},
                )
            sort.logs.emit(message, "ok")
        except Exception as exc:
            sort._failed(exc)
