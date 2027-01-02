"""Session-bound, reviewed sorting on the existing Studio hardware gateway."""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from secrets import randbits
from typing import Annotated, Any, Literal
from uuid import uuid4

from fastapi import APIRouter, HTTPException
from pydantic import Field

from . import color_vision as vision, fixed_vision, r1_tray, seg_perception, sort_policy, table_unfold, table_vision
from . import wrist_servo
from .auto_capture import AutoCapture, CaptureRun, CaptureSettings
from .board_model import PRINTED_MODELS, PrintedLayout, board_label, is_printed
from .bus_manager import (
    STUDIO_ROOT,
    URDF_CALIBRATION_PATH,
    NexArmBusManager,
    default_urdf_calibration,
    qt,
    v1_joint_limits,
)
from .color_planner import ColorPlanner
from .fixed_pick import FixedPick, FixedPlanCancel, FixedPlanRequest, FixedRequest, FixedStart
from .grasp_angles import choose, enabled
from .color_task import (
    OPEN_STEPS, STEPS, ColorCycle, check_neighbors, check_scene, encode, fixed_steps, fresh,
    fresh_front, observe_at_rest, preflight,
)
from .photo_pose import StrictModel, fingerprint, read, store
from .sort_round import ClearedMiss, PickMiss, SortRound, Unavailable, for_color, plan_order
from .sort_stress import StressJob
from .table_config import (
    OpenTable, SortColor, legacy_fixed_vision, legacy_r1, restore_fixed_vision, restore_r1, template, validate_open,
)
from .table_jobs import ReachJob
from .table_sim import TableSimulation
from .vision import CameraPool, Capture
from .vision_samples import VisionSampleStore

PREFIX = "/api/color-sort"
REVIEW_VISION = "已从旧示例恢复实测九码和全局摄像头内参。请复核双摄、固定障碍物和抓放高度后保存标定。"
REVIEW_R1 = "旧 R1 草稿已按 U 型卡口恢复左定位翼。请复核工位、双摄和抓放参数后重新保存。"
Id = Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]
Plane = Literal["pick", "place"]
SceneType = Literal["lightbox", "open_table"]


class Snapshot(StrictModel):
    """Select a camera for a read-only calibration frame."""

    camera: Literal["front", "wrist"]


class PlaneDraft(StrictModel):
    points: list[list[float]]


class WristCalibration(StrictModel):
    """Describe the empty-jaw alignment plane and the in-hand image region."""

    center: list[float]
    contact_center: list[float] | None = Field(default=None, min_length=2, max_length=2)
    matrix: list[list[float]]
    yaw_deg: float
    hold_box: list[float]


class GraspProfile(StrictModel):
    """A discrete wrist setting with its own field-verified hold region."""

    roll_tick: int = Field(ge=1, le=4094)
    hold_box: list[int] = Field(min_length=4, max_length=4)
    verified: bool


class SortConfig(StrictModel):
    """Keep legacy planar points and optional surveyed table settings distinct."""

    table: OpenTable | None = None
    pick: list[list[float]]
    place: list[list[float]]
    wrist: WristCalibration
    pick_z: float = Field(ge=5, le=200)
    place_z: float = Field(ge=5, le=200)
    hover_mm: float = Field(ge=10, le=150)
    transit_z: float = Field(ge=30, le=400)
    roll_tick: int = Field(ge=1, le=4094)
    adaptive_pick: bool | None = None
    collision_only_mode: bool | None = None
    grasp_profiles: list[GraspProfile] | None = Field(default=None, min_length=1, max_length=4)
    open_tick: int = Field(ge=qt.GRIPPER_MIN, le=qt.GRIPPER_MAX)
    close_tick: int = Field(ge=qt.GRIPPER_MIN, le=qt.GRIPPER_MAX)


class Calibration(StrictModel):
    """Require an explicit operator acknowledgement before replacing the survey."""

    config: SortConfig
    confirmed: bool


class Scan(StrictModel):
    """Select one colour for a single cycle."""

    color: SortColor


class EmptyCheck(StrictModel):
    """Bind manual recovery to one specific interruption, without starting a task."""

    load_id: Id
    confirmed_empty: bool


class ModeSwitch(StrictModel):
    """Toggle collision-only competition mode vs strict audit mode."""

    collision_only_mode: bool


class Automatic(StrictModel):
    """One confirmed round, or a legacy single-colour request."""

    color: SortColor | None = None
    colors: list[SortColor] | None = Field(default=None, min_length=1, max_length=6)
    resume_id: str | None = Field(default=None, pattern="^[a-f0-9]{32}$")
    seg_model_id: str | None = Field(default=None, pattern="^(opencv|[a-f0-9]{32})$")
    wrist_seg_model_id: str | None = Field(default=None, pattern="^(opencv|[a-f0-9]{32})$")
    confirmed: bool
    confirmed_empty: bool = False
    load_id: Id | None = None
    control_version: int = Field(ge=0)
    allow_folded_open: bool = Field(default=False, strict=True)
    calibration_id: str


class Plan(StrictModel):
    """Refer to a reviewed observation by its server-issued ID."""

    scan_id: Id


class Start(StrictModel):
    """Consume one confirmed, unexpired plan."""

    plan_id: Id
    confirmed: bool
    confirmed_empty: bool = False
    load_id: Id | None = None
    control_version: int = Field(ge=0)
    allow_folded_open: bool = Field(default=False, strict=True)


@contextmanager
def checked():
    """Translate calibration and device errors for the operator."""
    try:
        yield
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(409, str(exc)) from exc
    except OSError as exc:
        raise HTTPException(500, "读写分拣标定失败，请检查本地配置。") from exc


def validate_config(data: SortConfig) -> dict:
    """Validate geometry, camera parameters and the order of motion heights."""
    cfg = data.model_dump(exclude_none=True)
    if (uv := data.wrist.contact_center) is not None:
        if not (0 <= uv[0] < 640 and 0 <= uv[1] < 480):
            raise ValueError("合爪瞄准点必须在 640 × 480 画面内。")
    if data.table:
        validate_open(cfg)
        vision._wrist(cfg)
    else:
        vision.validate(cfg)
    if data.close_tick - data.open_tick < 60:
        raise ValueError("请核对夹爪开合方向和行程，合爪值应比张开值至少大 60 ticks。")
    if data.transit_z < max(data.pick_z + data.hover_mm, data.place_z + 10):
        raise ValueError("搬运高度须覆盖预抓高度，并高于释放位置至少 10 mm。")
    if data.adaptive_pick and not (
        data.table and is_printed(cfg.get("table")) and data.table.destinations and data.table.fixed_drop
    ):
        raise ValueError("多抓点优化仅适用于已配置三色落点的 R1/R2 工位。")
    if data.grasp_profiles:
        if not data.table or not is_printed(cfg.get("table")) or not data.table.destinations:
            raise ValueError("多角度抓取仅适用于 R1/R2 实体板。")
        used = {data.roll_tick}
        for profile in data.grasp_profiles:
            if not profile.verified or profile.roll_tick in used:
                raise ValueError("备用 J5 档位须逐一实测核验，不能重复或与原档位相同。")
            used.add(profile.roll_tick)
            vision._wrist({"wrist": {**cfg["wrist"], "hold_box": profile.hold_box}})
    return cfg


class Inspection(StrictModel):
    """Choose the source explicitly so a draft cannot implicitly open a camera."""

    config: SortConfig
    simulate: bool


class LightCheck(Inspection):
    """Select one combination of camera and lighting region."""

    context: Literal["front_pick", "front_place", "wrist_pick", "wrist_place"]


class MapRequest(Inspection):
    """Use zero for a coarse grid or a positive spacing in millimetres."""

    step_mm: int = Field(ge=0, le=50)


class StressRequest(StrictModel):
    """A private virtual board. No real actuator, camera or model selectors."""

    config: SortConfig
    scenario: Literal["normal", "shadow", "shift", "near", "combined", "mixed"]
    mode: Literal["screen", "full"]
    rounds: int = Field(ge=1, le=1000)
    seed: int = Field(ge=0, le=2147483647)


class Simulation(Scan):
    """Describe one virtual cycle, optionally with a reproducible random seed."""

    config: SortConfig
    scenario: Literal[
        "normal", "shift", "dark", "occluded", "slip", "random",
        "loaded", "sticky", "outside", "rim", "covered", "occupied", "miss_once", "empty", "blocked", "unfold", "angle",
    ] = "normal"
    seed: int | None = Field(default=None, ge=0, le=4294967295)


def open_config(data: SortConfig) -> dict:
    """Reject a legacy calibration on open-table endpoints."""
    if not data.table:
        raise ValueError("请先选择开放桌面配置。")
    return validate_config(data)


def _read_survey(saved: dict) -> tuple[dict, str]:
    """Review old examples in memory. No file writes or calibration ID until confirmed."""
    parsed = SortConfig.model_validate(saved.get("config"))
    draft = parsed.model_dump(exclude_none=True)
    if restore_r1(draft):
        return validate_config(SortConfig.model_validate(draft)), REVIEW_R1
    cfg = validate_config(parsed)
    if cfg.get("table") and r1_tray.enabled(cfg["table"]):
        issues = r1_tray.unconfirmed_issues(cfg["table"])
        if issues:
            return cfg, f"彩色实体盘尺寸未确认（{'；'.join(issues)}），可先预览和标注，请补充盘底承料面高度与允许落差后再规划。"
    if cfg.get("table") and cfg["table"].get("contest_stones") and not cfg["table"]["surveyed"]:
        return cfg, f"已切换到 {board_label(cfg['table'])}，请复核双摄、工位和抓放高度后保存。"
    return cfg, REVIEW_VISION if restore_fixed_vision(cfg) else ""


def _layout_key(config: dict) -> str:
    """Keep the last saved survey for each mounting arrangement on this machine."""
    if not config.get("table"):
        return "legacy"
    if is_printed(config["table"]):
        return PRINTED_MODELS[config["table"]["board_model"]] + "_fixed"
    if legacy_r1(config["table"]):
        return "r1_fixed"
    layout = "corner" if config["table"].get("corner") else "table"
    return layout + ("_fixed" if config["table"].get("fixed_drop") else "")


def _steps(config: dict) -> list[str]:
    if not config.get("table"):
        return STEPS
    if config["table"].get("fixed_drop"):
        return fixed_steps(config)
    return OPEN_STEPS


def _scene_type(config: dict) -> SceneType:
    return "open_table" if config.get("table") else "lightbox"


def preview(frame, cfg, color, reference=None, *, stone=None, segmenter=None):
    """Return detections and the matching operator views from one exposure."""
    if not cfg.get("table"):
        return vision.scan(frame, cfg, color), {"image": encode(frame)}
    image, runtime, board, quality = table_vision.prepare_front(frame, cfg, reference)
    seg_perception.apply(segmenter, frame, image, runtime, board, quality)
    return _describe(frame, image, runtime, board, quality, color, stone=stone)


def _describe(frame, image, runtime, board, quality, color, *, stone=None, slots=None):
    """Bind the mask, destination plane and quality to the actual colour of this cycle."""
    cfg = for_color(runtime, color)
    if cfg["table"].get("destinations"):
        number = next(s["id"] for s in cfg["table"]["destinations"] if s["color"] == color)
        cfg["place"] = cfg["drop_zones"][number]
        quality = {**quality, "front_place": cfg["drop_quality"][number]}
    mask = vision.pick_pixels(image, color, cfg)
    scene = vision.scan(image, cfg, color, reference=stone)
    if cfg["table"].get("fixed_drop"):
        if slots is None:
            slots = fixed_vision.observed_slots(image, cfg)
        target = cfg["table"]["fixed_drop"]["xy"]
        if cfg["table"].get("destinations"):
            scene["slots"] = slots
            scene["occupied_slots"] = [
                slot for slot in slots if slot["xy"] != target and (
                    slot["state"] == "occupied"
                    or (is_printed(cfg["table"]) and slot["state"] == "unknown"
                        and not fixed_vision.lighting_only(slot))
                )
            ]
        if issue := fixed_vision.target_issue(cfg["table"], slots):
            if sort_policy.collision_only(cfg):
                sort_policy.add_note(scene.setdefault("warnings", []), f"{issue}（已记录提示，继续投放）")
            else:
                scene["reason"] = issue
        elif any(s["xy"] == target and fixed_vision.lighting_only(s) for s in slots):
            scene["occlusion_note"] = "落点有反光或阴影，按编号坐标放置。松爪后请核对落点。"
    if sort_policy.collision_only(cfg) and runtime.get("_vision_warnings"):
        for msg in runtime["_vision_warnings"]:
            sort_policy.add_note(scene.setdefault("warnings", []), msg)
    return scene, {
        "board": board,
        "quality": quality,
        "raw_image": encode(table_vision.raw_frame(frame)),
        "image": encode(image),
        "mask_image": encode(mask.astype("uint8") * 255),
    }


@dataclass(frozen=True)
class _RankedPick:
    """One stationary burst, for the immediately following preflight only."""

    number: int
    color: str
    sampled_at: float
    scene: dict
    view: dict
    stone_xy: list | None


class ColorSort:
    """Manage the single reviewed scene and its session-bound execution."""

    def __init__(
        self, bus: NexArmBusManager, cameras: CameraPool, hardware: Callable, logs: Any,
        *, default_scene: SceneType | None = None,
        default_board: PrintedLayout | None = None,
        record_feedback: Callable[[dict], None] | None = None,
        samples: VisionSampleStore | None = None,
    ) -> None:
        """Load the local survey and mount the sorting routes."""
        self.bus, self.cameras, self.hardware, self.logs = bus, cameras, hardware, logs
        self.preview_layout: PrintedLayout = default_board or "r1"
        folder = STUDIO_ROOT / "data" if bus.cal_path == URDF_CALIBRATION_PATH else bus.cal_path.parent
        self.path = folder / "color_sort.json"
        self.segmenter = None
        self.record_feedback = record_feedback
        self.samples = samples if samples is not None else VisionSampleStore(folder / "vision_samples")
        self.auto_capture = AutoCapture(folder)
        self.load_marker = folder / "color_sort_pending_load.flag"
        self.lock = threading.RLock()
        self.cancel = threading.Event()
        self.expires = 0.0
        self.round: SortRound | None = None
        self._warning_keys: set[str | tuple[str, str]] = set()
        self.reach = ReachJob()
        self.stress = StressJob()
        pending_load = self.load_marker.exists()
        pending_jam = pending_load and self._load_marker_jammed()
        self.state = {
            "phase": "idle",
            "scene_type": default_scene or "lightbox",
            "message": "请先完成开放桌面标定。" if default_scene == "open_table" else "请先完成灯箱双摄标定。",
            "config": None,
            "calibration_id": "",
            "needs_review": False,
            "color": "green",
            "scan_id": "",
            "plan_id": "",
            "scene": None,
            "image": "",
            "wrist_image": "",
            "steps": OPEN_STEPS if default_scene == "open_table" else STEPS,
            "corrections": [],
            "wrist_servo": None,
            "auto_run": False,
            "fixed_pick_run": False,
            # Start a new sequence on every gateway boot, within JavaScript's safe integer range.
            "control_version": randbits(48),
            "possible_load": pending_load,
            "load_jammed": pending_jam,
            "load_id": uuid4().hex if pending_load else "",
            "batch": None,
            "risk": None,
            "contact": None,
            "grasp_plan": None,
            "recovery_count": 0,
            "recovery_message": "",
            "warnings": [],
            "collision_only_mode": False,
            "step": "",
        }
        try:
            saved = read(self.path)
            if saved:
                if not isinstance(saved, dict):
                    raise ValueError("分拣标定文件格式异常。")
                cfg, review = _read_survey(saved)
                if default_scene and _scene_type(cfg) != default_scene:
                    self.state["message"] = "已有标定属于另一场景，已保留原文件。请先标定当前工位。"
                elif default_board and cfg.get("table") and cfg["table"].get("board_model") != f"u_{default_board}":
                    # The two prints share all tag centres. A valid homography cannot prove
                    # the physical board revision or the height and location of its trays.
                    self.state.update(
                        scene_type="open_table", steps=OPEN_STEPS,
                        message=f"已保留原工位标定。请核对并保存 {default_board.upper()} 实体板后再分拣。",
                    )
                elif review:
                    self.state.update(
                        config=cfg, needs_review=True, scene_type="open_table", steps=_steps(cfg),
                        collision_only_mode=sort_policy.collision_only(cfg),
                        message=review,
                    )
                elif cfg.get("table") and not cfg["table"]["surveyed"]:
                    self.state.update(scene_type="open_table", steps=OPEN_STEPS, message="请先完成开放桌面实测标定。")
                else:
                    self.state.update(
                        config=cfg,
                        calibration_id=fingerprint(saved)[:32],
                        scene_type=_scene_type(cfg),
                        steps=_steps(cfg),
                        collision_only_mode=sort_policy.collision_only(cfg),
                        message="已读取分拣标定，请确认相机和工作面未移动。",
                    )
        except (KeyError, TypeError, ValueError, OSError):
            self.state.update(message="分拣标定文件异常，请重新核对标定。")
        self.fixed_pick = FixedPick(self)
        self.router = router = APIRouter(prefix=PREFIX)
        router.post("/fixed/preset")(self.preset_fixed)
        router.post("/fixed/teach")(self.teach_fixed)
        router.post("/fixed/plan")(self.plan_fixed)
        router.post("/fixed/cancel")(self.cancel_fixed)
        router.get("/fixed/preview")(self.preview_fixed)
        router.post("/fixed/start")(self.start_fixed)
        router.get("/status")(self.status)
        router.post("/mode")(self.set_mode)
        router.get("/template")(template)
        router.get("/auto-capture")(self.auto_capture.status)
        router.post("/auto-capture")(self.configure_capture)
        router.post("/auto-capture/open")(self.open_capture)
        router.get("/saved-layout")(self.saved_layout)
        router.post("/board/check")(self.board_check)
        router.post("/lighting/check")(self.lighting_check)
        router.post("/simulate")(self.simulate)
        router.get("/stress")(self.stress.current)
        router.post("/stress")(self.start_stress)
        router.get("/stress/{job_id}")(self.stress_status)
        router.post("/stress/{job_id}/stop")(self.stop_stress)
        router.post("/confirm-empty")(self.confirm_empty)
        router.post("/reachability/build")(self.map_build)
        router.get("/reachability/{job_id}")(self.map_status)
        router.post("/reachability/{job_id}/cancel")(self.map_cancel)
        router.get("/draft/{plane}")(self.load_draft)
        router.post("/draft/{plane}")(self.save_draft)
        router.post("/stop")(self.request_stop)
        for endpoint in ("snapshot", "calibrate", "scan", "plan", "start", "auto"):
            router.post("/" + endpoint)(getattr(self, endpoint))

    def preset_fixed(self, req: FixedRequest) -> dict:
        """Select the board preset without reading or moving the arm."""
        with checked(), self.lock:
            return self.fixed_pick.use_preset(req.calibration_id)

    def teach_fixed(self, req: FixedRequest) -> dict:
        """Capture the observed grab axis, without a servo write."""
        with checked(), self.lock:
            return self.fixed_pick.teach(req.calibration_id)

    def plan_fixed(self, req: FixedPlanRequest) -> dict:
        """Prepare the entire route while leaving status and stop available."""
        with checked():
            return self.fixed_pick.plan(req.calibration_id, req.planning_token)

    def cancel_fixed(self, req: FixedPlanCancel) -> dict:
        """Cancel only the requested compilation, even if the response crossed a new operation."""
        with self.lock:
            self.fixed_pick.cancel_plan(req.planning_token)
            return self.status()

    def preview_fixed(self) -> dict:
        """Read only the stored nominal trajectory."""
        with checked(), self.lock:
            return self.fixed_pick.preview()

    def start_fixed(self, req: FixedStart) -> dict:
        """Start one verified fixed-trajectory green pick-place-return task."""
        with checked(), self.lock:
            return self.fixed_pick.start(req)

    def emit_warning(
        self, code: str, message: str, step: str = "", *, color: str | None = None, number: int | None = None,
    ) -> None:
        """Suppress repeats for the entire run, even after a warning leaves the status list."""
        text = str(message).strip()
        if not text:
            return
        with self.lock:
            step = step or self.state["step"]
            if text in self._warning_keys or (code, step) in self._warning_keys:
                return
            self._warning_keys.update((text, (code, step)))
            entry = sort_policy.make_warning(
                code, text, step=step,
                color=color if color is not None else self.state.get("color"),
                number=number if number is not None else (self.round.current if self.round else None),
            )
            self.state["warnings"] = [*self.state["warnings"], entry][-sort_policy.MAX_WARNINGS :]
        prefix = f"{step} · " if step else ""
        self.logs.emit(f"按颜色分拣 · [警报] {prefix}{text}", "warn")

    def set_mode(self, req: ModeSwitch) -> dict:
        """Switch between collision-only competition mode and strict audit mode."""
        with checked(), self.lock:
            if self.busy():
                raise ValueError("分拣任务进行中，请结束后再切换运行模式。")
            bus_state = self.bus.get_snapshot().get("state")
            if bus_state not in ("IDLE_MONITOR", "DISCONNECTED", "ESTOP"):
                raise ValueError("机械臂正在执行运动或返程，请等待完全静止后再切换运行模式。")
            enabled_mode = bool(req.collision_only_mode)
            cfg = self.state.get("config")
            new_cfg = None
            new_cal_id = None
            if isinstance(cfg, dict):
                saved = read(self.path)
                if saved is not None:
                    if not isinstance(saved, dict) or not isinstance(saved.get("config"), dict):
                        raise ValueError("磁盘分拣标定格式异常，已取消模式切换。")
                    if saved.get("config") != cfg:
                        raise ValueError("磁盘分拣标定已发生变化，请先重新加载或保存标定后再切换模式。")
                    new_cfg = {**cfg, "collision_only_mode": enabled_mode}
                    updated_saved = {**saved, "config": new_cfg}
                    # Persist atomically FIRST; if writing fails, keep memory & calibration_id unchanged.
                    store(self.path, updated_saved)
                    new_cal_id = fingerprint(updated_saved)[:32]
                else:
                    new_cfg = {**cfg, "collision_only_mode": enabled_mode}
            self.state["collision_only_mode"] = enabled_mode
            if new_cfg is not None:
                self.state["config"] = new_cfg
            if new_cal_id is not None:
                self.state["calibration_id"] = new_cal_id
            if self.state.get("phase") == "ready":
                self.state.update(phase="scanned", plan_id="", message="运行模式已切换，请重新预检。")
            label = "连续运行模式" if enabled_mode else "严格复核模式"
            self.logs.emit(f"按颜色分拣 · 已切换为{label}", "info")
            return self.status()

    def configure_capture(self, settings: CaptureSettings) -> dict:
        """Change capture preferences only between operations."""
        with self.lock:
            if self.busy():
                raise HTTPException(409, "请等待本轮结束后再更改采集设置。")
            try:
                return self.auto_capture.configure(settings)
            except ValueError as exc:
                raise HTTPException(409, str(exc)) from exc
            except OSError as exc:
                raise HTTPException(500, "无法保存自动采集设置，请检查目录权限与磁盘空间。") from exc

    def open_capture(self) -> dict:
        """Open the local archive even during a read-only inspection."""
        try:
            return self.auto_capture.open_folder()
        except OSError as exc:
            raise HTTPException(500, "无法打开采集目录，请按面板中的路径手动访问。") from exc

    def saved_layout(self, layout: Literal["corner", "rect", "r1", "r2"], fixed: bool) -> dict:
        """Recover only a draft. Never adopt a saved survey or issue approval IDs on read."""
        key = ("table" if layout == "rect" else layout) + ("_fixed" if fixed else "")
        with checked(), self.lock:
            paths = [self.path, self.path.with_name(f"color_sort_{key}.json")]
            if key == "r1_fixed":
                # Older gateways archived R1 under the generic L-shaped layout.
                paths.append(self.path.with_name("color_sort_corner_fixed.json"))
            for path in paths:
                saved = read(path)
                if not saved:
                    continue
                if not isinstance(saved, dict):
                    raise ValueError("标定文件格式异常，请核对保存的标定。")
                config, review = _read_survey(saved)
                if _layout_key(config) == key:
                    if review:
                        return {"config": config, "needs_review": True, "message": review}
                    return {"config": config}
        return {"config": None}

    def _reader(self, index: int, name: str, table: dict | None):
        if name == "front" and table and table.get("camera", {}).get("wide_left") is True:
            return self.cameras.acquire(index, wide_left=True)
        return self.cameras.acquire(index)

    def _test_frame(
        self, cfg: dict, simulate: bool, name: str, *, allow_card: bool = False, on_frame: Callable | None = None,
    ):
        def read(camera: Any) -> Any:
            if name == "front":
                return fresh_front(camera, cfg, allow_card=allow_card, on_frame=on_frame)
            return fresh(camera)

        if simulate:
            sim = TableSimulation(cfg)
            frame = read(sim.front) if name == "front" else sim.render_wrist()
            return frame, {"mode": "simulated", "values": {}}
        with self._reader(self.indices()[name], name, cfg["table"]) as cam:
            controls = table_vision.configure_camera(cam, cfg["table"], name)
            return read(cam), controls

    def board_check(self, req: Inspection) -> dict:
        """Check board pose and independent witnesses without granting motion."""
        with checked():
            cfg = open_config(req.config)
            # An inspection is never a movement review. Retain only the latest image
            # from this request, including when the burst lacks enough witness marks.
            latest = deque(maxlen=1)
            cfg["collision_only_mode"] = False
            try:
                frame, controls = self._test_frame(cfg, req.simulate, "front", on_frame=latest.append)
                view, runtime, board, quality = table_vision.prepare_front(frame, cfg, inspection=True)
            except ValueError as exc:
                if not latest:
                    raise
                raw = encode(latest[0])
                return {
                    "geometry_ok": False, "geometry_error": str(exc), "lighting_ok": False,
                    "image": raw, "raw_image": raw, "simulated": req.simulate, "all_slots": [],
                }
            warnings = quality.get("warnings", [])
            destinations = cfg["table"].get("destinations") or []
            if warnings:
                # Never claim vacancy from a diagnostic image with unreliable colour.
                slots = [{"id": s["id"], "xy": s["xy"], "state": "unknown"} for s in destinations]
            else:
                slots = fixed_vision.observed_slots(view, runtime) if destinations else []
            for slot in slots:
                slot["uv"] = runtime["drop_zones"][slot["id"]][-1][:2]
            return {
                "all_slots": slots,
                "geometry_ok": True,
                "lighting_ok": not warnings,
                "lighting_warnings": warnings,
                "board": board,
                "quality": quality,
                "image": encode(view),
                "raw_image": encode(table_vision.raw_frame(frame)),
                "controls": controls,
                "simulated": req.simulate,
            }

    def lighting_check(self, req: LightCheck) -> dict:
        """Measure light quality and report any requested camera control readbacks."""
        with checked():
            cfg = open_config(req.config)
            frame, controls = self._test_frame(cfg, req.simulate, req.context.split("_")[0], allow_card=True)
            quality = table_vision.lighting_check(frame, cfg["table"], req.context)
            frame = table_vision.raw_frame(frame)
            return {
                "quality": quality,
                "lighting_ok": quality["ok"],
                "lighting_warnings": [] if quality["ok"] else [quality["reason"]],
                "image": encode(table_vision.corrected_preview(frame, quality)),
                "raw_image": encode(frame),
                "controls": controls,
                "simulated": req.simulate,
            }

    def simulate(self, req: Simulation) -> dict:
        """Run an isolated virtual cycle without touching live state."""
        with checked():
            cfg = open_config(req.config)
            if req.scenario == "occupied" and not cfg["table"].get("fixed_drop"):
                raise ValueError("B 点占用演练仅适用于定点抓放。")
            if req.scenario in ("miss_once", "empty", "blocked") and not cfg["table"].get("fixed_drop"):
                raise ValueError("夹爪接触与空夹恢复演练仅适用于定点抓放。")
            if req.scenario == "unfold" and _layout_key(cfg) not in ("corner_fixed", "r1_fixed", "r2_fixed"):
                raise ValueError("折叠起姿展开演练仅适用于缺口底板的定点抓放。")
            # Simulation has no reference to the camera pool, active job, or a real bus.
            trial = TableSimulation(for_color(cfg, req.color), req.color, req.scenario, req.seed)
            trial.segmenter = self.segmenter
            self._prepare_vision(cfg)
            return trial.run()

    def start_stress(self, req: StressRequest) -> dict:
        """Create isolated simulated instances. Never attach the active bus or camera pool."""
        with checked():
            cfg = open_config(req.config)
            if (not is_printed(cfg["table"]) or not cfg["table"].get("fixed_drop")
                    or len(cfg["table"].get("destinations", [])) != 3):
                raise ValueError("压力测试需要 R1/R2 三色落点工位。")
            return self.stress.start(cfg, req.mode, req.scenario, req.seed, req.rounds)

    def stress_status(self, job_id: Id) -> dict:
        """Read progress for this exact batch."""
        return self.stress.get(job_id)

    def stop_stress(self, job_id: Id) -> dict:
        """Request a stop for this exact batch."""
        return self.stress.get(job_id, stop=True)

    def _map_environment(self) -> dict:
        config = qt.load_sorting_config(self.bus.config_path)
        return {
            "cal": self.bus.get_calibration(),
            "limits": v1_joint_limits(config),
            "home": config.get("poses", {}).get("home"),
            "config_id": fingerprint(self.state["config"]),
            "saved": fingerprint(read(self.path)),
        }

    def map_build(self, req: MapRequest) -> dict:
        """Start a draft or saved-survey map without requesting motor control."""
        with checked():
            cfg = open_config(req.config)
            if 0 < req.step_mm < 5:
                raise ValueError("组合图步长应为 0 或 5～50 mm。")
            if req.simulate:
                env = {"cal": default_urdf_calibration(), "limits": v1_joint_limits({})}
                if is_printed(cfg["table"]):
                    env["home"] = qt.load_sorting_config()["poses"].get("home")
            else:
                self.require_saved(cfg)
                env = self._map_environment()
            return self.reach.start(cfg, env, req.step_mm, req.simulate)

    def map_status(self, job_id: Id) -> dict:
        """Invalidate saved maps when their calibration changes."""
        with checked():
            return self.reach.get(job_id, environment=self._map_environment)

    def map_cancel(self, job_id: Id) -> dict:
        """Cancel only the specified map."""
        return self.reach.get(job_id, stop=True)

    def scene_info(self) -> dict:
        """The example board is for display only, never a source for planning."""
        with self.lock:
            scene = self.state["scene_type"]
            table = (self.state["config"] or {}).get("table")
            if self.state["needs_review"]:
                return {"scene_type": scene, "sort_table": None, "scene_preview": table}
            return {
                "scene_type": scene,
                "sort_table": table,
                "scene_preview": template(self.preview_layout)["table"] if scene == "open_table" and table is None else None,
            }

    def manual_return_scene(self, warnings: list[str]) -> tuple[dict | None, bool]:
        """Snapshot known physical geometry without consuming a sorting interruption."""
        with self.lock:
            if self.busy():
                raise ValueError("分拣任务进行中，无法返程。")
            pending = bool(self.state.get("load_jammed") or self.state["possible_load"] or self.load_marker.exists())
            if pending:
                warnings.append("上次夹持结果未确认，返程保持夹爪开度，不清除持物记录。")
            cfg = self.state["config"]
            table = (cfg or {}).get("table")
            is_table = self.state["scene_type"] == "open_table"
            if table and not is_table:
                warnings.append("工位与当前场景不一致，返程只使用已有的实体模型。")
            elif is_table and not table:
                warnings.append("开放桌面未保存，无法复核底板、盘壁和固定障碍，请确认返程空间。")
            elif is_table and (not table.get("surveyed") or self.state["needs_review"]):
                warnings.append("开放桌面尚未完成复核，返程只使用已有的实体模型。")
            return (deepcopy(cfg) if table else None), pending

    def return_scene(self, *, verify: bool) -> tuple[dict | None, tuple]:
        """Snapshot the active survey for empty-arm returns, never the preview or a draft."""
        with self.lock:
            if self.busy():
                raise ValueError("分拣任务进行中，无法返程。")
            if self.state["possible_load"] or self.load_marker.exists():
                if self.state.get("load_jammed") or self._load_marker_jammed():
                    raise ValueError("上轮夹持后未确认释放，请先人工处理并在分拣页确认空爪后再返程。")
                if sort_policy.collision_only(self.state.get("config")):
                    # Read-only return query must NEVER clear/consume load_marker.
                    self.emit_warning("pending_load_return", "检测到残留持物标记，已放行返程（保留标记待下轮清理）")
                else:
                    raise ValueError("分拣后夹爪可能持物，请先在分拣页核实空爪。")
            scene = self.state["scene_type"]
            cfg = self.state["config"]
            modified = self.path.stat().st_mtime_ns if self.path.exists() else None
            stamp = (scene, self.state["calibration_id"], modified)
            if scene != "open_table":
                if (cfg or {}).get("table") or (modified is not None and not cfg):
                    raise ValueError("当前场景与已保存的工位不一致，请先核对分拣标定。")
                return None, stamp
            if not (cfg or {}).get("table") or self.state["needs_review"] or not cfg["table"]["surveyed"]:
                raise ValueError("请先在分拣页复核并保存开放桌面实测标定，不能用示例底板返程。")
            if verify:
                self.require_saved(cfg)
            # Motion guards only need the identity, without opening cameras or
            # re-reading YAML on every serial write.
            return (deepcopy(cfg) if verify else None), (*stamp, fingerprint(cfg))

    def busy(self) -> bool:
        """Return whether a plan or execution owns the sorting workspace."""
        with self.lock:
            return self.state["phase"] in ("planning", "running") or self.fixed_pick.planning

    def status(self) -> dict:
        """Report remaining server time and retire expired approvals."""
        with self.lock:
            if self.state["phase"] == "ready" and time.monotonic() > self.expires:
                self.state.update(phase="error", plan_id="", message="预检已过期，请重新识别。")
            remaining = (
                max(0, int((self.expires - time.monotonic()) * 1000)) if self.state["phase"] == "ready" else 0
            )
            status = dict(self.state, expires_in_ms=remaining, auto_capture=self.auto_capture.indicator())
            status["fixed_pick"] = self.fixed_pick.status()
            if is_printed((self.state.get("config") or {}).get("table")):
                status["wrist_contact_uv"] = wrist_servo.contact_aim(self.state["config"])
                try:
                    status["seg_model_id"] = self._seg_model()
                    wrist_id = self._wrist_seg_model()
                    status["wrist_seg_model_id"] = wrist_id
                    if wrist_id != "opencv" and hasattr(self.segmenter, "wrist_pick_colors"):
                        status["wrist_pick_colors"] = list(self.segmenter.wrist_pick_colors(wrist_id)) or None
                except (ValueError, OSError) as exc:
                    status["review_reason"] = str(exc)
            if (self.state["config"] or {}).get("table") and not self.busy() and not self.state["needs_review"]:
                try:
                    self.require_saved(self.state["config"])
                except (ValueError, RuntimeError, OSError) as exc:
                    status["review_reason"] = str(exc)
            return status

    def _load_marker_jammed(self) -> bool:
        try:
            return self.load_marker.exists() and self.load_marker.read_text(encoding="utf-8").strip() in {
                "jammed", "holding",
            }
        except OSError:
            return True

    def publish(self, **values) -> None:
        """Update related operator fields atomically."""
        with self.lock:
            # Track a possible load across restarts until the jaws have opened
            # or an operator clears the marker. Landing has separate evidence.
            contact = values.get("contact")
            # Full closure does not measure grip force. Unknown contact still
            # requires the load interlock until release is verified.
            if self.state["possible_load"] and contact and contact.get("contact_detected") is not False:
                self.load_marker.write_text("holding\n", encoding="utf-8")
            if "possible_load" in values:
                if values["possible_load"]:
                    jammed = bool(values.get("load_jammed") or self.state.get("load_jammed"))
                    self.load_marker.parent.mkdir(parents=True, exist_ok=True)
                    if jammed:
                        self.load_marker.write_text("jammed\n", encoding="utf-8")
                        values["load_jammed"] = True
                    elif values["possible_load"] != self.state["possible_load"]:
                        self.load_marker.touch()
                    if values["possible_load"] != self.state["possible_load"] or not self.state.get("load_id"):
                        values["load_id"] = uuid4().hex
                else:
                    self.load_marker.unlink(missing_ok=True)
                    values["load_jammed"] = False
                    if values["possible_load"] != self.state["possible_load"]:
                        values["load_id"] = ""
            self.state.update(values)
            if self.record_feedback and values.get("motion_feedback"):
                self.record_feedback({
                    "round": self.round.id if self.round else None,
                    "number": self.round.current if self.round else None,
                    "color": self.state["color"],
                    "possible_load": self.state["possible_load"],
                    **values["motion_feedback"][-1],
                })

    def confirm_empty(self, req: EmptyCheck) -> dict:
        """Acknowledge an unloaded gripper after manual recovery. Never move the arm."""
        with checked(), self.lock:
            if self.busy() or self.bus.get_snapshot()["state"] not in ("IDLE_MONITOR", "DISCONNECTED", "ESTOP"):
                raise ValueError("请等待机械臂停止并核实夹爪状态。")
            self._confirm_empty(req.confirmed_empty, req.load_id)
            self.state["control_version"] += 1
            if self.state["phase"] in ("ready", "scanned"):
                self.clear_observation("已人工确认空爪，请重新识别。")
            return self.status()

    def _confirm_empty(self, confirmed: bool, load_id: str | None = None) -> bool:
        """Clear pending load flag; returns True when cleared automatically by collision-only policy."""
        if load_id is not None:
            if not confirmed or not self.state["possible_load"] or load_id != self.state["load_id"]:
                raise ValueError("夹持状态已变化，请刷新后重新核实空爪。")
            self.publish(possible_load=False)
            return False
        if not self.state["possible_load"] and not self.load_marker.exists():
            return False
        if confirmed or self.state.get("load_jammed") or self._load_marker_jammed():
            raise ValueError("上轮夹持后未确认释放，请人工核实空爪并绑定当前中断编号确认后再启动。")
        if not sort_policy.collision_only(self.state.get("config")):
            raise ValueError("上次抓放中断，夹爪可能仍持物。请人工处理并确认空爪后启动。")
        self.publish(possible_load=False)
        return True

    def clear_observation(self, message: str, **updates: Any) -> None:
        """Forget camera-dependent images and approvals, keeping the saved survey."""
        self.round = None
        self._warning_keys.clear()
        updates.update(batch=None, risk=None, motion_feedback=None, order_plan=None, path_summary=None)
        updates.setdefault("fixed_pick_run", False)
        if self.state.get("config"):
            updates.setdefault("steps", _steps(self.state["config"]))
        self.publish(
            phase="idle",
            message=message,
            raw_image="",
            board=None,
            quality=None,
            alignment=None,
            verification=None,
            wrist_quality=None,
            wrist_servo=None,
            drop_corrections=[],
            mask_image="",
            image="",
            wrist_image="",
            wrist_observation=None,
            scene=None,
            scan_id="",
            plan_id="",
            corrections=[],
            auto_run=False,
            contact=None,
            grasp_plan=None,
            recovery_count=0,
            recovery_message="",
            warnings=[],
            step="",
            **updates,
        )

    def indices(self) -> dict:
        """Require different enabled devices for the two views."""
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
        """Select the active collision environment and calibrated limits."""
        config = qt.load_sorting_config(self.bus.config_path)
        table = (self.state["config"] or {}).get("table")
        return {
            "cal": self.bus.get_calibration(),
            "lamp": None if table else self.bus.get_lightbox_config(),
            "limits": v1_joint_limits(config),
            "home": config["poses"].get("home") if is_printed(table) else None,
        }

    def _prepare_vision(self, cfg: dict) -> None:
        """Keep ONNX initialization outside the fresh-frame interval and all motion."""
        table = cfg.get("table") or {}
        if is_printed(table) and table.get("destinations") and self.segmenter:
            self.segmenter.prepare_active()

    def _seg_model(self) -> str:
        table = (self.state.get("config") or {}).get("table") or {}
        if self.segmenter and is_printed(table) and table.get("destinations"):
            return self.segmenter.active()
        return "opencv"

    def _wrist_seg_model(self) -> str:
        table = (self.state.get("config") or {}).get("table") or {}
        if (
            self.segmenter
            and hasattr(self.segmenter, "active_wrist")
            and is_printed(table)
            and table.get("destinations")
        ):
            return self.segmenter.active_wrist()
        return "opencv"

    def signature(self) -> str:
        """Bind the reviewed scene to its hardware and survey."""
        payload = {
            "devices": self.indices(),
            "environment": self.environment(),
            "saved": read(self.path),
            "segmentation": self._seg_model(),
        }
        wrist_model = self._wrist_seg_model()
        if wrist_model != "opencv":
            payload["wrist_segmentation"] = wrist_model
        return fingerprint(payload)

    def snapshot(self, req: Snapshot) -> dict:
        """Read one fresh frame from the shared camera pool."""
        table = (self.state.get("config") or {}).get("table")
        with checked(), self._reader(self.indices()[req.camera], req.camera, table) as camera:
            return {"image": encode(fresh(camera))}

    def _draft_context(self, plane: Plane) -> dict:
        return {
            "plane": plane,
            "front": self.indices()["front"],
            "resolution": [640, 480],
            "calibration": fingerprint(self.bus.get_calibration()),
        }

    def load_draft(self, plane: Plane) -> dict:
        """Drafts never enter the active configuration, scan or plan."""
        with checked(), self.lock:
            saved = read(self.path.with_name(f"color_sort_{plane}_draft.json"))
            if saved is None:
                raise ValueError("还没有这个平面的草稿。")
            if not isinstance(saved, dict) or saved.get("context") != self._draft_context(plane):
                raise ValueError("草稿无效，或全局摄像头、关节零位已变化，请重新标定。")
            _, _, error = vision.check_plane(saved.get("points"), plane)
            return {"points": saved["points"], "error_mm": error, "note": saved.get("note", "")}

    def save_draft(self, plane: Plane, req: PlaneDraft) -> dict:
        with checked(), self.lock:
            _, _, error = vision.check_plane(req.points, plane)
            saved = {"context": self._draft_context(plane), "points": req.points, "error_mm": error}
            store(self.path.with_name(f"color_sort_{plane}_draft.json"), saved)
            return {"points": req.points, "error_mm": error}

    def calibrate(self, req: Calibration) -> dict:
        """Replace the active survey and invalidate old reviews and maps."""
        with checked(), self.lock:
            if self.busy():
                raise ValueError("分拣期间不能更改工位。")
            if not req.confirmed:
                raise ValueError("请确认已核对双摄标定和抓放高度。")
            config = validate_config(req.config)
            if legacy_fixed_vision(config.get("table")):
                raise ValueError("检测到旧示例九码及全局焦距，请恢复定点默认参数，核实现场标定后再保存。")
            if config.get("table") and not config["table"]["surveyed"]:
                raise ValueError("模拟模板不能作为现场标定，请先实测并核对底板、镜头、两处高度及带载误差。")
            saved = {
                "config": config,
                "devices": self.indices(),
                "calibration": fingerprint(self.bus.get_calibration()),
            }
            # The active scene may be uncalibrated even with a different survey on disk.
            previous = read(self.path)
            if previous is not None:
                old_config = previous.get("config") if isinstance(previous, dict) else None
                if not isinstance(old_config, dict) or not isinstance(old_config.get("table") or {}, dict):
                    raise ValueError("原分拣标定格式异常，请检查 color_sort.json，原文件未改动。")
                old_layout = _layout_key(old_config)
                if legacy_r1(old_config.get("table")):
                    original = self.path.with_name("color_sort_r1_before_upgrade.json")
                    if not original.exists():
                        store(original, previous)
                if (old_config.get("table") or {}).get("fixed_drop") and not (
                    old_config["table"].get("destinations")
                ) and (config.get("table") or {}).get("destinations"):
                    original = self.path.with_name(f"color_sort_{old_layout}_before_numbered.json")
                    if not original.exists():
                        store(original, previous)
                if old_layout != _layout_key(config):
                    backup = self.path.with_name(f"color_sort_{old_layout}.json")
                    # An unreviewed legacy example must not displace a previous field survey.
                    if not backup.exists() or not (
                        legacy_fixed_vision(old_config.get("table")) or legacy_r1(old_config.get("table"))
                    ):
                        store(backup, previous)
            store(self.path, saved)
            self.reach.invalidate()
            self.clear_observation(
                "标定已保存，请选择颜色并识别。",
                config=config,
                calibration_id=fingerprint(saved)[:32],
                needs_review=False,
                scene_type=_scene_type(config),
                steps=_steps(config),
                collision_only_mode=sort_policy.collision_only(config),
            )
            return self.status()

    def require_saved(self, cfg):
        """Verify that the selected devices and zero calibration still match disk."""
        if self.state["needs_review"]:
            if (self.state["config"].get("table") or {}).get("contest_stones"):
                raise ValueError(f"请复核 {board_label(self.state['config']['table'])}、双摄和抓放高度后保存。")
            raise ValueError(self.state["message"] or REVIEW_VISION)
        saved = read(self.path)
        if not saved or not cfg:
            raise ValueError("请先完成分拣双摄标定。")
        if cfg.get("table") and not cfg["table"]["surveyed"]:
            raise ValueError("请先实测开放桌面。")
        if cfg != self.state["config"] or saved.get("config") != cfg:
            raise ValueError("分拣标定已改变，请重新加载并核对工位。")
        if saved.get("devices") != self.indices():
            raise ValueError("双摄设备已改变，请在设置向导第一步核对两个摄像头。")
        if saved.get("calibration") != fingerprint(self.bus.get_calibration()):
            raise ValueError("机械臂零位已改变，请复核底座和落点后保存标定。")

    def seg_image(self, camera: Literal["front", "wrist"] = "front"):
        """Capture a raw front or wrist sample without requiring arm control."""
        hardware = self.hardware()
        if camera == "wrist":
            device = str(hardware.wrist_cam)
            if not device.isdigit() or not getattr(hardware, "wrist_enabled", True):
                raise ValueError("请在设置中启用夹爪相机。")
        else:
            device = str(hardware.front_cam)
            if not device.isdigit() or not getattr(hardware, "front_enabled", True):
                raise ValueError("请在设置中启用全景相机。")
        table = (self.state.get("config") or {}).get("table")
        with self._reader(int(device), camera, table) as cap:
            return device, fresh(cap)

    def _capture_run(self, cfg: dict) -> CaptureRun | None:
        try:
            capture = self.auto_capture.begin(cfg, self.state["calibration_id"])
            if capture:
                capture.context["color"] = self.state["color"]
            return capture
        except Exception as exc:
            self.auto_capture.error(f"本轮采集已跳过 · {exc}")
            return None

    def capture_front(self, cfg, capture=None):
        """Apply table camera controls before sampling the overhead view."""
        with self._reader(self.indices()["front"], "front", cfg.get("table")) as camera:
            if cfg.get("table"):
                table_vision.configure_camera(camera, cfg["table"], "front")
            return fresh_front(camera, cfg, on_frame=capture.remember if capture else None)

    def scan(self, req: Scan) -> dict:
        """Revoke previous approvals and identify a unique matching pair."""
        with checked(), self.lock:
            if self.busy():
                raise ValueError("抓放中，不能替换本轮画面。")
            self.clear_observation("请重新识别。", color=req.color)
            cfg = self.state["config"]
            self.require_saved(cfg)
            self.stamp = self.signature()
            cfg = for_color(cfg, req.color)
            capture = self._capture_run(cfg)
            try:
                self._prepare_vision(cfg)
                frame = self.capture_front(cfg, capture)
                scene, view = preview(frame, cfg, req.color, segmenter=self.segmenter)
                if capture:
                    capture.observe(table_vision.raw_frame(frame), view.get("board"))
            except Exception as exc:
                if capture:
                    capture.reject(exc)
                raise
            try:
                scan_warnings: list[str] = []
                check_scene(scene, cfg=cfg, warnings=scan_warnings)
                for msg in scan_warnings:
                    self.emit_warning("scan", msg, step="识别玉石与落点", color=req.color)
                for msg in scene.get("warnings") or ():
                    self.emit_warning("scan", msg, step="识别玉石与落点", color=req.color)
            except ValueError as error:
                scene["reason"] = str(error)
                if capture:
                    capture.reject(error)
            self.publish(
                phase="scanned",
                scan_id="" if scene["reason"] else uuid4().hex,
                **view,
                scene=scene,
                message=scene["reason"] or (
                    "已识别 A 点玉石，请确认 B 点空置后预检。"
                    if scene.get("destination") else "已匹配同色玉石和盘子，请核对标记后预检。"
                ),
            )
            return self.status()

    def validate(self) -> None:
        """Check cancellation and calibration drift before continuing."""
        if self.cancel.is_set():
            raise RuntimeError("已停止分拣。")
        try:
            if self.signature() != self.stamp:
                raise RuntimeError("双摄、工位、关节或分拣标定已变化，请重新识别。")
        except (ValueError, RuntimeError, OSError):
            with self.lock:
                if self.state["phase"] in ("scanned", "ready"):
                    self.state.update(
                        phase="error", scan_id="", plan_id="", message="工位配置已变化，请重新识别。"
                    )
            raise

    def plan(self, req: Plan) -> dict:
        """Begin read-only preflight against the reviewed scene."""
        with checked(), self.lock:
            if self.state["phase"] != "scanned" or self.state["scan_id"] != req.scan_id:
                raise ValueError("请重新识别并核对玉石和落点。")
            self.cancel = threading.Event()
            self.validate()
            self.source = self.bus.sort_source()
            self.reach.stop()
            self.state.update(phase="planning", message="正在检查抓取、搬运和撤离路径。")
            threading.Thread(target=self._plan, name="color-preflight", daemon=True).start()
            return dict(self.state)

    def _plan(self) -> None:
        capture = None
        try:
            config = for_color(self.state["config"], self.state["color"])
            if config.get("table"):
                self._prepare_vision(config)
                capture = self._capture_run(config)
                frame = self.capture_front(config, capture)
                scene, view = preview(
                    frame, config, self.state["color"], self.state["board"],
                    stone=self.state["scene"]["stone"], segmenter=self.segmenter,
                )
                if capture:
                    capture.remember(table_vision.raw_frame(frame))
                    capture.board = view.get("board")
                plan_warnings: list[str] = []
                check_scene(scene, self.state["scene"], cfg=config, warnings=plan_warnings)
                check_neighbors(self.state["scene"], scene, config, warnings=plan_warnings)
                for msg in plan_warnings:
                    self.emit_warning("plan", msg, step="路径预检")
                self.validate()
            self.start_ticks = self.bus.read_position()["follower_ticks"]
            self.planner = self._planner(config)

            def guard():
                if self.cancel.is_set() or self.bus.sort_source() != self.source:
                    raise RuntimeError("预检已取消，或控制权已改变。")

            self.planner, departure = choose(
                self.planner, self.start_ticks, self.state["scene"], guard, self.state.get("board"), preflight,
            )
            self.validate()
            with self.lock:
                guard()
                self.expires = time.monotonic() + 60
                self.state.update(
                    phase="ready", plan_id=uuid4().hex,
                    grasp_plan=self.planner.grasp_plan,
                    path_summary=self.planner.path_summary,
                    steps=[*departure.steps, *_steps(config)] if departure else _steps(config),
                    message=(
                        "将先单独抬肘，经高位待命张爪后重新识别。" if departure and departure.via_high
                        else "将先从左侧展开。" if departure else ""
                    ) + "轨迹预检通过。高位摆直、等高横移、垂直抓放。请在 60 秒内核对并确认。",
                )
        except Exception as exc:
            if capture:
                capture.reject(exc)
            self._failed(exc)

    def _failed(self, exc: Exception) -> None:
        text = str(exc.detail) if isinstance(exc, HTTPException) else str(exc) or "分拣未完成。"
        phase = "stopped" if self.cancel.is_set() else "error"
        self.publish(
            phase=phase, message=text, plan_id="", scan_id="",
            batch=self.round.interrupt(text) if self.round else None,
        )
        self.logs.emit("按颜色分拣 · " + text, "warn" if phase == "stopped" else "err")

    def check_control_version(self, version: int) -> None:
        """Called under the same lock as stop, manual load recovery and worker launch."""
        if version != self.state["control_version"]:
            raise ValueError("分拣控制状态已变化，本次启动请求已失效，请重新确认。")

    def start(self, req: Start) -> dict:
        """Recheck ownership and consume the approval before launching motion."""
        with checked(), self.lock:
            self.check_control_version(req.control_version)
            if not req.confirmed or self.status()["phase"] != "ready" or self.state["plan_id"] != req.plan_id:
                raise ValueError("请核对并确认当前有效的分拣预检。")
            self.validate()
            auto_cleared = self._confirm_empty(req.confirmed_empty, req.load_id)
            self.state.update(phase="running", message="执行前重新核对双摄画面和起姿。", scan_id="", plan_id="")
            if auto_cleared:
                self.emit_warning("pending_load_cleared", "检测到上轮残留持物标记，已自动重置状态", step="启动复核")
            self.launch(self.source, lambda: self._run(req.allow_folded_open))
            return dict(self.state)

    def auto(self, req: Automatic) -> dict:
        """Reserve the same exclusive PC worker for scanning, preflight and motion."""
        with checked(), self.lock:
            self.check_control_version(req.control_version)
            if not req.confirmed or self.busy():
                raise ValueError("请确认本轮抓放，或等待当前任务结束。")
            cfg = self.state["config"]
            self.require_saved(cfg)
            if not (cfg.get("table") or {}).get("fixed_drop"):
                raise ValueError("一键抓放仅适用于已标定的定点抓放 A → B。")
            if not req.calibration_id or req.calibration_id != self.state["calibration_id"]:
                raise ValueError("定点抓放标定或 B 点已变化，请核对落点后重新确认。")
            if (req.color is None) == (req.colors is None):
                raise ValueError("请选择单个颜色或提交本轮颜色列表。")
            if req.seg_model_id and req.seg_model_id != self._seg_model():
                raise ValueError("分拣识别版本已变化，请重新确认本轮操作。")
            if req.wrist_seg_model_id and req.wrist_seg_model_id != self._wrist_seg_model():
                raise ValueError("夹爪识别版本已变化，请重新确认本轮操作。")
            if req.resume_id:
                relaxed = sort_policy.collision_only(cfg)
                if (not self.round or self.round.id != req.resume_id or self.state["phase"] != "completed"
                        or (not relaxed and (not req.confirmed_empty or self.state["possible_load"] or self.load_marker.exists()))
                        or not req.colors or self.stamp != self.signature()):
                    raise ValueError("请核对本轮记录、空爪与工位配置后再继续。")
                batch = self.round.resume(req.colors)
            else:
                batch = SortRound(cfg, req.colors) if req.colors is not None else None
            color = next(i["color"] for i in batch.items if i["state"] == "pending") if batch else req.color
            for_color(cfg, color)
            self.source = self.bus.sort_source()
            self.stamp = self.signature()
            auto_cleared = self._confirm_empty(req.confirmed_empty, req.load_id)
            self.reach.stop()
            self.cancel = threading.Event()
            self.clear_observation("正在重新识别玉石和落点。", color=color)
            if auto_cleared:
                self.emit_warning("pending_load_cleared", "检测到上轮残留持物标记，已自动重置状态", step="启动复核")
            self.round = batch
            self.state.update(phase="planning", auto_run=True, batch=batch.snapshot() if batch else None)
            self.launch(self.source, lambda: self._run(req.allow_folded_open))
            return dict(self.state)

    def launch(self, source: tuple[int, Any], worker: Callable[[], None]) -> None:
        """Consume the confirmation before any worker can run, including one that fails preflight."""
        self.state["control_version"] += 1
        try:
            self.bus.launch_sort(source, self.cancel, worker)
        except Exception as exc:
            self._failed(exc)
            raise

    def _planner(self, cfg: dict) -> ColorPlanner:
        planner = ColorPlanner(**self.environment(), cfg=cfg)

        def warn(risk):
            # Keep the diagnostics bound to this pose. The model view never
            # replaces the current hardware telemetry or triggers movement.
            self.publish(risk={**risk, "color": self.state["color"],
                               "number": self.round.current if self.round else None})

        planner.on_risk = warn
        return planner

    def _guard_auto(self) -> None:
        self.validate()
        if not self.bus.pick_valid(self.cancel):
            raise RuntimeError("电脑控制已失效，已停止分拣。")

    @contextmanager
    def _capture_pair(self, indices: dict[str, int], table: dict | None) -> Iterator[tuple[Capture, Capture]]:
        """Keep the overhead reader alive while the wrist negotiates its transport."""
        fixed = bool(table and table.get("fixed_drop"))
        with self._reader(indices["front"], "front", table) as front:
            if table:
                table_vision.configure_camera(front, table, "front")
            deadline = None
            if fixed:
                self._guard_auto()
                # Wide MJPG has one fixed transport, so the wrist can wake
                # while it warms up. The default YUY2 reader must establish
                # its format before a raw wrist can trigger a fallback.
                if not front.timestamp and not getattr(front, "wide_left", False):
                    deadline = time.perf_counter() + getattr(front, "first_frame_timeout", 4.0)
                    self._wait_for_first_frames(front, deadline=deadline)
            with self.cameras.acquire(indices["wrist"]) as wrist:
                if table:
                    table_vision.configure_camera(wrist, table, "wrist")
                if fixed:
                    self._wait_for_first_frames(front, wrist, deadline=deadline)
                yield front, wrist

    def _wait_for_first_frames(
        self, front: Capture, wrist: Capture | None = None, *, deadline: float | None = None,
    ) -> None:
        """Share the cold-start deadline across both opens, never extending the running-stream grace."""
        readers = [("全局", front)]
        if wrist is not None:
            readers.append(("夹爪", wrist))
        if deadline is None:
            cold = [getattr(cam, "first_frame_timeout", 4.0) for _, cam in readers if not cam.timestamp]
            deadline = time.perf_counter() + max([4.0, *cold])
        # Require progress on both USB streams after they coexist. The very
        # first frames can come from a driver queue even on a saturated hub.
        paired_at = None
        while True:
            self._guard_auto()
            pending = []
            for name, camera in readers:
                stamp = camera.timestamp
                if camera.stopped.is_set() or (stamp and time.perf_counter() - stamp > 0.65):
                    raise RuntimeError(f"{name}摄像头画面已中断，停止分拣。")
                if stamp == 0:
                    reason = getattr(camera, "error", "")
                    pending.append(f"{name}（{reason}）" if reason else name)
            if not pending:
                if wrist is None or not isinstance(front, Capture) or not isinstance(wrist, Capture):
                    return
                if paired_at is None:
                    paired_at = time.perf_counter()
                if min(front.timestamp, wrist.timestamp) >= paired_at + 0.25:
                    return
                pending.append("双路")
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                raise RuntimeError(f"{'、'.join(pending)}摄像头首帧等待超时，未启动抓放。")
            # Capture publishes timestamps asynchronously. Do not consume or reuse
            # a startup frame as the actual wrist or overhead observation.
            self.cancel.wait(min(0.05, remaining))

    def _auto_view(self, front, cfg, color, capture):
        frame = fresh_front(front, cfg, self._guard_auto, on_frame=capture.remember if capture else None)
        scene, view = preview(frame, cfg, color, segmenter=self.segmenter)
        if capture:
            capture.observe(table_vision.raw_frame(frame), view.get("board"))
        return scene, view

    def _round_view(self, front, capture, *, pending=None):
        """Acquire one registered view for a resume check or a fresh order decision."""
        color = pending[0]["color"] if pending else self.state["color"]
        cfg = for_color(self.state["config"], color)
        if capture:
            capture.latest = None
            capture.context.update(scope="round", color=None, number=None, rechecks=None)

        def observe():
            frame = fresh_front(front, cfg, self._guard_auto, on_frame=capture.remember if capture else None)
            sampled_at = time.perf_counter()
            image, runtime, board, quality = table_vision.prepare_front(frame, cfg)
            seg_perception.apply(self.segmenter, frame, image, runtime, board, quality)
            slots = fixed_vision.observed_slots(image, runtime)
            if capture:
                capture.observe(table_vision.raw_frame(frame), board)
            return frame, sampled_at, image, runtime, board, quality, slots

        try:
            frame, sampled_at, image, runtime, board, quality, slots = observe_at_rest(
                observe, self.cancel, self._guard_auto,
            )
            if pending is None:
                resume_warnings: list[str] = []
                self.round.verify_delivered(slots, cfg["table"]["uncertainty_mm"], warnings=resume_warnings)
                for msg in resume_warnings:
                    self.emit_warning("resume", msg, step="续跑复核")
                return None
            scene = vision.scan(image, runtime, color)
            scene["slots"] = slots
            self.round.include_delivered(scene)
            self._guard_auto()
            arm = self._planner(cfg)
            actual = self.bus.sort_read()
            suggestion = plan_order(
                pending, scene, cfg, start_xy=arm.tcp(actual)[:2], start_roll=actual[4], planner=arm,
            )
            self._guard_auto()
            self.publish(order_plan=suggestion)
            first = suggestion["steps"][0]
            item = next(i for i in pending if i["number"] == first["number"])
            scene, view = _describe(frame, image, runtime, board, quality, item["color"], slots=slots)
            return _RankedPick(item["number"], item["color"], sampled_at, scene, view, first.get("stone_xy"))
        except Exception as exc:
            if capture:
                capture.reject(exc)
            raise

    def _check_resume(self, front, capture) -> None:
        self._guard_auto()
        actual = self.bus.sort_read()
        # Only R1 rounds support resuming. _prepare_auto re-reads the arm and
        # checks the entire departure and pick against the new scene.
        self._planner(self.state["config"])._check_limits(actual)
        self._round_view(front, capture)
        self._guard_auto()

    def _prepare_auto(self, front, cfg: dict, capture, ranked: _RankedPick | None = None) -> None:
        """Use the current ranking burst at most once. Motion always needs independent fresh checks."""
        self._guard_auto()
        color = self.state["color"]
        if ranked and (ranked.color != color or not self.round or self.round.current != ranked.number):
            raise RuntimeError("排序结果与当前颜色或落点不符，请重新识别。")
        preferred = None
        if ranked and 0 <= time.perf_counter() - ranked.sampled_at <= 0.65:
            scene, view, preferred = ranked.scene, ranked.view, ranked.stone_xy
        else:
            if capture:
                capture.latest = None
            scene, view = observe_at_rest(
                lambda: self._auto_view(front, cfg, color, capture),
                self.cancel, self._guard_auto,
            )
        if self.round:
            self.round.include_delivered(scene)
        self.publish(scene=deepcopy(scene), **view)
        self.start_ticks = self.bus.sort_read()
        self._guard_auto()
        multiple = (
            is_printed(cfg["table"])
            and len(scene.get("candidates", [])) > 1
        )
        if multiple and preferred is None and (cfg.get("adaptive_pick") or self._seg_model() != "opencv"):
            # Single-colour requests and the last remaining colour skip the
            # permutation step, but still need to compare same-colour stones.
            number = next(s["id"] for s in cfg["table"]["destinations"] if s["color"] == color)
            arm = self._planner(cfg)
            suggestion = plan_order(
                [{"color": color, "number": number}], scene, cfg,
                start_xy=arm.tcp(self.start_ticks)[:2], start_roll=self.start_ticks[4], planner=arm,
            )
            preferred = suggestion["steps"][0].get("stone_xy")
            self.publish(order_plan=suggestion)
        if not self.round and not multiple:
            prep_warnings: list[str] = []
            check_scene(scene, cfg=cfg, warnings=prep_warnings)
            for msg in prep_warnings:
                self.emit_warning("prepare", msg, step="识别玉石与落点")
            for msg in scene.get("warnings") or ():
                self.emit_warning("prepare", msg, step="识别玉石与落点")
            self.planner = self._planner(cfg)
            if enabled(cfg):
                self.planner, _ = choose(
                    self.planner, self.start_ticks, scene, self._guard_auto, view["board"], preflight,
                )
        else:
            self._select_feasible(cfg, scene, view["board"], preferred)
        if self.planner.grasp_plan:
            for msg in self.planner.grasp_plan.get("warnings") or ():
                self.emit_warning("grasp_angle", msg, step="选角预检")
        for msg in getattr(self.planner, "warnings", ()):
            self.emit_warning("planner", msg, step="路径预检")
        self.planner.warnings.clear()
        self.publish(message="正在复核双摄、抓取、带载搬运和撤离路径。", grasp_plan=self.planner.grasp_plan)

    def _select_feasible(self, cfg, scene, board, preferred=None) -> None:
        """Only target-local failures here may enter the one-pass recheck queue."""
        if not scene.get("stone") or (scene["reason"] and not sort_policy.collision_only(cfg)):
            raise Unavailable(scene["reason"] or "没有找到可抓取的玉石。")
        for msg in scene.get("warnings") or ():
            self.emit_warning("scan", msg, step="识别玉石与落点")
        reason = ""
        candidates = scene["candidates"]
        if preferred is not None:
            # Same pixels and same plane. A nearest-neighbour guess can bind
            # the other stone of this colour after an ambiguous detection.
            matches = [c for c in candidates if c["xy"] == preferred]
            if len(matches) == 1:
                candidates = [matches[0], *(c for c in candidates if c is not matches[0])]
            elif not sort_policy.collision_only(cfg):
                raise Unavailable("无法将排序抓点对应到唯一玉石，请重新识别。")
            else:
                self.emit_warning("order_match", "排序抓点与最新帧略有偏移，按当前帧候选顺序继续")
        for candidate in candidates:
            self._guard_auto()
            vision.select_candidate(scene, candidate)
            planner = self._planner(cfg)
            try:
                cand_warnings: list[str] = []
                check_scene(scene, cfg=cfg, warnings=cand_warnings)
                for msg in cand_warnings:
                    self.emit_warning("prepare", msg, step="识别玉石与落点")
                planner, _ = choose(planner, self.start_ticks, scene, self._guard_auto, board, preflight)
            except table_unfold.UnsafeStart:
                raise
            except ValueError as problem:
                reason = str(problem)
                continue
            self.planner = planner
            self.publish(scene=scene, risk=self.state["risk"] if planner.risk else None)
            return
        raise Unavailable(reason or "未找到可行的抓放路径。")

    def _clear_miss(self, cycle: ColorCycle, *, after_release: bool = False) -> None:
        """Withdraw vertically from an abandoned alignment. Never retry a close or a release."""
        cfg = cycle.cfg

        def observe() -> list[float]:
            self._guard_auto()
            cycle.guard()
            if cycle.planner.contact or self.state.get("load_jammed") or self._load_marker_jammed():
                raise RuntimeError("尚不能排除夹持或卡爪，已停止分拣。")
            if after_release:
                if not (self.state.get("verification") or {}).get("cleared") or (
                    self.state.get("contact") or {}
                ).get("contact_detected") is not False:
                    raise RuntimeError("未核实空夹和释放状态，已停止分拣。")
            elif self.state["possible_load"] or self.load_marker.exists() or self.state.get("contact"):
                raise RuntimeError("无法确认空爪，未启动自动撤离。")
            actual = self.bus.sort_read()
            cycle.guard()
            cycle.planner.check(actual)
            if abs(actual[5] - cfg["open_tick"]) > table_unfold.OPEN_TOLERANCE:
                raise RuntimeError("夹爪未保持张开，已停止分拣。")
            return cycle.planner.tcp(actual)

        tcp = observe()
        # A completed empty-grip cycle has already withdrawn from the plate.
        # Its evidence never authorises a second attempt to open or move.
        if not after_release and tcp[2] < cfg["transit_z"]:
            cycle.move("空夹撤离", [*tcp[:2], cfg["transit_z"]])
            tcp = observe()
        floor = cycle.planner._transfer_floor() - cfg["table"]["uncertainty_mm"]
        if tcp[2] < floor or not wrist_servo.above_stone(cfg, tcp[2]):
            raise RuntimeError(f"空爪撤离后实测高度 {tcp[2]:.1f} mm 仍不足，未启动横移。")
        self._guard_auto()

    def _perform(
        self, front, wrist, capture, item=None, ranked: _RankedPick | None = None,
        *, allow_folded_open: bool = False,
    ) -> ClearedMiss | None:
        color = self.state["color"]
        cfg = for_color(self.state["config"], color)
        if item:
            self.publish(
                phase="planning", step="轮末复查" if item["rechecks"] else "识别玉石与落点",
                risk=None, scene=None, contact=None, verification=None, recovery_count=0, grasp_plan=None,
                recovery_message="", drop_corrections=[], corrections=[], motion_feedback=None, wrist_servo=None,
                path_summary=None,
                steps=_steps(cfg), wrist_image="", message=f"正在核对 {item['number']} 号落点。",
            )
        if capture:
            capture.context.update(scope="pick", color=color, number=item["number"] if item else None,
                                   rechecks=item["rechecks"] if item else 0)
            if ranked is None:
                capture.latest = None
        if self.state["auto_run"]:
            try:
                self._prepare_auto(front, cfg, capture, ranked)
            except Exception as exc:
                if capture:
                    capture.reject(exc)
                raise
        if self.planner.grasp_plan:
            # The approved roll and its wrist ROI travel together for this cycle only.
            cfg = self.planner.cfg
        self._guard_auto()
        self.publish(phase="running")
        round_info = (
            {"id": self.round.id, "number": item["number"], "rechecks": item["rechecks"]}
            if self.round and item
            else None
        )
        cycle = ColorCycle(
            self.bus, self.planner, cfg, deepcopy(self.state["scene"]), color, self.cancel,
            self.publish, self.validate, front, wrist, self.state.get("board"),
            samples=self.samples, capture=capture,
            calibration_id=self.state.get("calibration_id", ""),
            round_info=round_info,
            camera_log=self.logs.emit,
            on_warning=lambda code, msg, step: self.emit_warning(
                code, msg, step=step, color=color, number=item["number"] if item else None,
            ),
            allow_folded_open=allow_folded_open,
        )
        cycle.segmenter = self.segmenter
        try:
            cycle.run(self.start_ticks)
        except PickMiss as exc:
            if not (self.state["auto_run"] and cycle.fast):
                raise
            self._clear_miss(cycle)
            reason = f"{str(exc).rstrip('。，')}，空爪已撤离。"
            if not item:
                raise RuntimeError(reason) from exc
            empty = (self.state.get("verification") or {}).get("delivery_status") == "empty_grip"
            return ClearedMiss(reason, delivery_status="empty_grip" if empty else "")
        except Exception:
            # A failed transfer or lost release feedback is just as uncertain as a jammed jaw.
            if self.state["possible_load"] and self._load_marker_jammed():
                self.publish(possible_load=True, load_jammed=True)
            raise
        if item and cycle.fast and (self.state["verification"] or {}).get("delivery_status") == "empty_grip":
            self._clear_miss(cycle, after_release=True)
            self.publish(possible_load=False)
            return ClearedMiss("全闭后检测到空夹，已空爪撤离。", delivery_status="empty_grip")
        self.publish(possible_load=False)
        if item:
            table = cfg["table"]
            slot = next(s for s in table["destinations"] if s["id"] == item["number"])
            radius = max(table["stone_radius_mm"], cycle.reviewed["stone"]["radius_mm"])
            self.round.remember(slot, self.state["verification"], radius)
        return None

    def _run(self, allow_folded_open: bool = False) -> None:
        try:
            self._prepare_vision(self.state["config"])
            capture = self._capture_run(self.state["config"])
            indices = self.indices()
            table = self.state["config"].get("table")
            with self._capture_pair(indices, table) as (front, wrist):
                if self.round:
                    if self.round.resuming:
                        self._check_resume(front, capture)
                    ranked = None

                    def perform(item):
                        nonlocal ranked, allow_folded_open
                        current, ranked = ranked, None
                        result = self._perform(front, wrist, capture, item, current, allow_folded_open=allow_folded_open)
                        allow_folded_open = False
                        return result

                    choose = None
                    cfg = self.state["config"]
                    if self.round.r1 and (
                        cfg.get("adaptive_pick") or self._seg_model() != "opencv"
                    ):
                        def choose(pending):
                            nonlocal ranked
                            ranked = self._round_view(front, capture, pending=pending)
                            return next(item for item in pending if item["number"] == ranked.number)

                    message = self.round.run(
                        perform, self._guard_auto, self.publish,
                        choose=choose,
                        on_warning=lambda code, msg: self.emit_warning(code, msg),
                    )
                else:
                    self._perform(front, wrist, capture, allow_folded_open=allow_folded_open)
                    message = "已完成单次抓放，检测到盘内变化，请核对画面。"
                    if table and table.get("fixed_drop"):
                        if sort_policy.collision_only(self.state.get("config")):
                            ver = self.state.get("verification") or {}
                            if ver.get("delivery_status") == "empty_grip":
                                message = "已完成单次直抓动作（全闭后疑似空夹，未确认落盘，请现场核对）。"
                            elif ver.get("delivery_status") == "confirmed":
                                message = "已确认玉石离开 A 点，夹爪摄像头复核通过，估算落点在 B 点范围内。"
                            else:
                                message = "已完成单次直抓投放，请核对落盘。"
                        else:
                            message = "已确认玉石离开 A 点，夹爪摄像头复核通过，估算落点在 B 点范围内。"
            with self.lock:
                if self.cancel.is_set() or not self.bus.pick_valid(self.cancel):
                    raise RuntimeError("分拣已中断，请现场复核。")
                warn_count = len(self.state.get("warnings") or [])
                if warn_count and sort_policy.collision_only(self.state.get("config")):
                    message = f"{message}（运行期间记录 {warn_count} 条提示）"
                self.state.update(phase="completed", message=message)
            self.logs.emit(f"按颜色分拣 · {message}", "ok")
        except Exception as exc:
            self._failed(exc)

    def request_stop(self) -> dict:
        """Return fresh control and planning tokens without making emergency stop load a route."""
        with self.lock:
            self.stop()
            return self.status()

    def stop(self) -> None:
        """Cancel without requesting further movement or a release."""
        with self.lock:
            self.state["control_version"] += 1
            self.fixed_pick.cancel_plan()
            if self.fixed_pick.planning and self.state["phase"] not in ("planning", "running"):
                return
            self.cancel.set()
            if self.busy():
                self.state.update(message="正在停止分拣，不自动松爪或回位。")
            elif self.state["phase"] in ("ready", "scanned"):
                self.state.update(phase="stopped", message="已取消，需重新识别。", plan_id="", scan_id="")
