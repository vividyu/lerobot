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

from . import color_vision as vision, fixed_vision, table_unfold, table_vision
from .bus_manager import (
    STUDIO_ROOT,
    URDF_CALIBRATION_PATH,
    NexArmBusManager,
    default_urdf_calibration,
    qt,
    v1_joint_limits,
)
from .color_planner import ColorPlanner
from .color_task import (
    FIXED_STEPS, OPEN_STEPS, STEPS, ColorCycle, check_neighbors, check_scene, encode, fresh, observe_at_rest, preflight,
)
from .photo_pose import StrictModel, fingerprint, read, store
from .table_config import OpenTable, legacy_fixed_vision, restore_fixed_vision, template, validate_open
from .table_jobs import ReachJob
from .table_sim import TableSimulation
from .vision import CameraPool

PREFIX = "/api/color-sort"
REVIEW_VISION = "已从旧示例恢复实测九码和全局摄像头内参。请复核双摄、固定障碍物和抓放高度后保存标定。"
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
    matrix: list[list[float]]
    yaw_deg: float
    hold_box: list[float]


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
    open_tick: int = Field(ge=qt.GRIPPER_MIN, le=qt.GRIPPER_MAX)
    close_tick: int = Field(ge=qt.GRIPPER_MIN, le=qt.GRIPPER_MAX)


class Calibration(StrictModel):
    """Require an explicit operator acknowledgement before replacing the survey."""

    config: SortConfig
    confirmed: bool


class Scan(StrictModel):
    """Select one colour for a single cycle."""

    color: Literal["green", "red", "blue", "yellow", "white"]


class Automatic(Scan):
    """One explicit approval for one fresh fixed-point cycle."""

    confirmed: bool
    calibration_id: str


class Plan(StrictModel):
    """Refer to a reviewed observation by its server-issued ID."""

    scan_id: Id


class Start(StrictModel):
    """Consume one confirmed, unexpired plan."""

    plan_id: Id
    confirmed: bool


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
    if data.table:
        validate_open(cfg)
        vision._wrist(cfg)
    else:
        vision.validate(cfg)
    if data.close_tick - data.open_tick < 60:
        raise ValueError("请核对夹爪开合方向和行程，合爪值应比张开值至少大 60 ticks。")
    if data.transit_z < max(data.pick_z + data.hover_mm, data.place_z + 10):
        raise ValueError("搬运高度须覆盖预抓高度，并高于释放位置至少 10 mm。")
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


class Simulation(Scan):
    """Describe one virtual cycle, optionally with a reproducible random seed."""

    config: SortConfig
    scenario: Literal[
        "normal", "shift", "dark", "occluded", "slip", "random",
        "loaded", "sticky", "outside", "rim", "covered", "occupied", "miss_once", "empty", "blocked", "unfold",
    ] = "normal"
    seed: int | None = Field(default=None, ge=0, le=4294967295)


def open_config(data: SortConfig) -> dict:
    """Reject a legacy calibration on open-table endpoints."""
    if not data.table:
        raise ValueError("请先选择开放桌面配置。")
    return validate_config(data)


def _layout_key(config: dict) -> str:
    """Keep the last saved survey for each mounting arrangement on this machine."""
    if not config.get("table"):
        return "legacy"
    layout = "corner" if config["table"].get("corner") else "table"
    return layout + ("_fixed" if config["table"].get("fixed_drop") else "")


def _steps(config: dict) -> list[str]:
    if not config.get("table"):
        return STEPS
    return FIXED_STEPS if config["table"].get("fixed_drop") else OPEN_STEPS


def _scene_type(config: dict) -> SceneType:
    return "open_table" if config.get("table") else "lightbox"


def preview(frame, cfg, color, reference=None):
    """Return detections and the matching operator views from one exposure."""
    if not cfg.get("table"):
        return vision.scan(frame, cfg, color), {"image": encode(frame)}
    image, runtime, board, quality = table_vision.prepare_front(frame, cfg, reference)
    mask = vision.target_pixels(image, color, runtime)
    scene = vision.scan(image, runtime, color)
    if cfg["table"].get("fixed_drop"):
        try:
            fixed_vision.require_empty(image, runtime)
        except ValueError as exc:
            scene["reason"] = str(exc)
    return scene, {
        "board": board,
        "quality": quality,
        "raw_image": encode(frame),
        "image": encode(image),
        "mask_image": encode(mask.astype("uint8") * 255),
    }


class ColorSort:
    """Manage the single reviewed scene and its session-bound execution."""

    def __init__(
        self, bus: NexArmBusManager, cameras: CameraPool, hardware: Callable, logs: Any,
        *, default_scene: SceneType | None = None,
    ) -> None:
        """Load the local survey and mount the sorting routes."""
        self.bus, self.cameras, self.hardware, self.logs = bus, cameras, hardware, logs
        folder = STUDIO_ROOT / "data" if bus.cal_path == URDF_CALIBRATION_PATH else bus.cal_path.parent
        self.path = folder / "color_sort.json"
        self.lock = threading.RLock()
        self.cancel = threading.Event()
        self.expires = 0.0
        self.reach = ReachJob()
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
            "auto_run": False,
            "contact": None,
            "recovery_count": 0,
            "recovery_message": "",
            "step": "",
        }
        try:
            saved = read(self.path)
            if saved:
                cfg = validate_config(SortConfig.model_validate(saved["config"]))
                if default_scene and _scene_type(cfg) != default_scene:
                    self.state["message"] = "已有标定属于另一场景，已保留原文件。请先标定当前工位。"
                elif restore_fixed_vision(cfg):
                    self.state.update(
                        config=cfg, needs_review=True, scene_type="open_table", steps=_steps(cfg),
                        message=REVIEW_VISION,
                    )
                elif cfg.get("table") and not cfg["table"]["surveyed"]:
                    self.state.update(scene_type="open_table", steps=OPEN_STEPS, message="请先完成开放桌面实测标定。")
                else:
                    self.state.update(
                        config=cfg,
                        calibration_id=fingerprint(saved)[:32],
                        scene_type=_scene_type(cfg),
                        steps=_steps(cfg),
                        message="已读取分拣标定，请确认相机和工作面未移动。",
                    )
        except (KeyError, TypeError, ValueError, OSError):
            self.state.update(message="分拣标定文件异常，请重新核对标定。")
        self.router = router = APIRouter(prefix=PREFIX)
        router.get("/status")(self.status)
        router.get("/template")(template)
        router.get("/saved-layout")(self.saved_layout)
        router.post("/board/check")(self.board_check)
        router.post("/lighting/check")(self.lighting_check)
        router.post("/simulate")(self.simulate)
        router.post("/reachability/build")(self.map_build)
        router.get("/reachability/{job_id}")(self.map_status)
        router.post("/reachability/{job_id}/cancel")(self.map_cancel)
        router.get("/draft/{plane}")(self.load_draft)
        router.post("/draft/{plane}")(self.save_draft)
        for endpoint in ("snapshot", "calibrate", "scan", "plan", "start", "auto", "stop"):
            router.post("/" + endpoint)(getattr(self, endpoint))

    def saved_layout(self, layout: Literal["corner", "rect"], fixed: bool) -> dict:
        """Recover only a draft. Never adopt a saved survey or issue approval IDs on read."""
        key = ("corner" if layout == "corner" else "table") + ("_fixed" if fixed else "")
        with checked(), self.lock:
            for path in (self.path, self.path.with_name(f"color_sort_{key}.json")):
                saved = read(path)
                if not saved:
                    continue
                if not isinstance(saved, dict):
                    raise ValueError("标定文件格式异常，请核对保存的标定。")
                config = validate_config(SortConfig.model_validate(saved.get("config")))
                if _layout_key(config) == key:
                    if restore_fixed_vision(config):
                        return {"config": config, "needs_review": True, "message": REVIEW_VISION}
                    return {"config": config}
        return {"config": None}

    def _test_frame(self, cfg, simulate, name):
        if simulate:
            sim = TableSimulation(cfg)
            return (sim.render_front() if name == "front" else sim.render_wrist()), {
                "mode": "simulated",
                "values": {},
            }
        with self.cameras.acquire(self.indices()[name]) as cam:
            controls = table_vision.configure_camera(cam, cfg["table"], name)
            return fresh(cam), controls

    def board_check(self, req: Inspection) -> dict:
        """Check board pose and independent witnesses without granting motion."""
        with checked():
            cfg = open_config(req.config)
            frame, controls = self._test_frame(cfg, req.simulate, "front")
            view, _rt, board, quality = table_vision.prepare_front(frame, cfg)
            return {
                "board": board,
                "quality": quality,
                "image": encode(view),
                "raw_image": encode(frame),
                "controls": controls,
                "simulated": req.simulate,
            }

    def lighting_check(self, req: LightCheck) -> dict:
        """Measure light quality and report any requested camera control readbacks."""
        with checked():
            cfg = open_config(req.config)
            frame, controls = self._test_frame(cfg, req.simulate, req.context.split("_")[0])
            quality = table_vision.lighting_check(frame, cfg["table"], req.context)
            return {
                "quality": quality,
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
            if req.scenario == "unfold" and _layout_key(cfg) != "corner_fixed":
                raise ValueError("折叠起姿展开演练仅适用于左上角开口底板的定点抓放。")
            # Simulation has no reference to the camera pool, active job, or a real bus.
            return TableSimulation(cfg, req.color, req.scenario, req.seed).run()

    def _map_environment(self) -> dict:
        return {
            "cal": self.bus.get_calibration(),
            "limits": v1_joint_limits(qt.load_sorting_config(self.bus.config_path)),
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
                "scene_preview": template("corner")["table"] if scene == "open_table" and table is None else None,
            }

    def busy(self) -> bool:
        """Return whether a plan or execution owns the sorting workspace."""
        with self.lock:
            return self.state["phase"] in ("planning", "running")

    def status(self) -> dict:
        """Report remaining server time and retire expired approvals."""
        with self.lock:
            if self.state["phase"] == "ready" and time.monotonic() > self.expires:
                self.state.update(phase="error", plan_id="", message="预检已过期，请重新识别。")
            remaining = (
                max(0, int((self.expires - time.monotonic()) * 1000)) if self.state["phase"] == "ready" else 0
            )
            return dict(self.state, expires_in_ms=remaining)

    def publish(self, **values) -> None:
        """Update related operator fields atomically."""
        with self.lock:
            self.state.update(values)

    def clear_observation(self, message: str, **updates: Any) -> None:
        """Forget camera-dependent images and approvals, keeping the saved survey."""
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
            drop_corrections=[],
            mask_image="",
            image="",
            wrist_image="",
            scene=None,
            scan_id="",
            plan_id="",
            corrections=[],
            auto_run=False,
            contact=None,
            recovery_count=0,
            recovery_message="",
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
        return {
            "cal": self.bus.get_calibration(),
            "lamp": None if (self.state["config"] or {}).get("table") else self.bus.get_lightbox_config(),
            "limits": v1_joint_limits(qt.load_sorting_config(self.bus.config_path)),
        }

    def signature(self) -> str:
        """Bind the reviewed scene to its hardware and survey."""
        return fingerprint(
            {"devices": self.indices(), "environment": self.environment(), "saved": read(self.path)}
        )

    def snapshot(self, req: Snapshot) -> dict:
        """Read one fresh frame from the shared camera pool."""
        with checked(), self.cameras.acquire(self.indices()[req.camera]) as camera:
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
        with checked():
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
                if old_layout != _layout_key(config):
                    backup = self.path.with_name(f"color_sort_{old_layout}.json")
                    # An unreviewed legacy example must not displace a previous field survey.
                    if not backup.exists() or not legacy_fixed_vision(old_config.get("table")):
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
            )
            return self.status()

    def require_saved(self, cfg):
        """Verify that the selected devices and zero calibration still match disk."""
        if self.state["needs_review"]:
            raise ValueError(REVIEW_VISION)
        saved = read(self.path)
        if not saved or not cfg:
            raise ValueError("请先完成分拣双摄标定。")
        if cfg.get("table") and not cfg["table"]["surveyed"]:
            raise ValueError("请先实测开放桌面。")
        if (
            cfg != self.state["config"]
            or saved.get("config") != cfg
            or saved.get("devices") != self.indices()
            or saved.get("calibration") != fingerprint(self.bus.get_calibration())
        ):
            raise ValueError("双摄设备、零位或分拣标定已改变，请复核并保存标定。")

    def capture_front(self, cfg):
        """Apply table camera controls before sampling the overhead view."""
        with self.cameras.acquire(self.indices()["front"]) as camera:
            if cfg.get("table"):
                table_vision.configure_camera(camera, cfg["table"], "front")
            return fresh(camera)

    def scan(self, req: Scan) -> dict:
        """Revoke previous approvals and identify a unique matching pair."""
        with checked():
            self.clear_observation("请重新识别。", color=req.color)
            cfg = self.state["config"]
            self.require_saved(cfg)
            self.stamp = self.signature()
            scene, view = preview(self.capture_front(cfg), cfg, req.color)
            try:
                check_scene(scene)
            except ValueError as error:
                scene["reason"] = str(error)
            self.publish(
                phase="scanned",
                scan_id="" if scene["reason"] else uuid4().hex,
                **view,
                scene=scene,
                message=scene["reason"] or (
                    "已识别 A 点玉石，B 点为空，请核对后预检。"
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
        try:
            config = self.state["config"]
            if config.get("table"):
                scene, _ = preview(
                    self.capture_front(config), config, self.state["color"], self.state["board"]
                )
                check_scene(scene, self.state["scene"])
                check_neighbors(self.state["scene"], scene)
                self.validate()
            self.start_ticks = self.bus.read_position()["follower_ticks"]
            self.planner = ColorPlanner(**self.environment(), cfg=config)

            def guard():
                if self.cancel.is_set() or self.bus.sort_source() != self.source:
                    raise RuntimeError("预检已取消，或控制权已改变。")

            departure = preflight(
                self.planner, config, self.start_ticks, self.state["scene"], guard,
                board=self.state.get("board"),
            )
            self.validate()
            with self.lock:
                guard()
                self.expires = time.monotonic() + 60
                self.state.update(
                    phase="ready", plan_id=uuid4().hex,
                    steps=[*table_unfold.STEPS, *FIXED_STEPS] if departure else _steps(config),
                    message=("将先从左侧展开。" if departure else "") + "轨迹预检通过。请核对场景并在 60 秒内确认。",
                )
        except Exception as exc:
            self._failed(exc)

    def _failed(self, exc: Exception) -> None:
        text = str(exc.detail) if isinstance(exc, HTTPException) else str(exc) or "分拣未完成。"
        phase = "stopped" if self.cancel.is_set() else "error"
        self.publish(phase=phase, message=text, plan_id="", scan_id="")
        self.logs.emit("按颜色分拣 · " + text, "warn" if phase == "stopped" else "err")

    def start(self, req: Start) -> dict:
        """Recheck ownership and consume the approval before launching motion."""
        with checked(), self.lock:
            if not req.confirmed or self.status()["phase"] != "ready" or self.state["plan_id"] != req.plan_id:
                raise ValueError("请核对并确认当前有效的分拣预检。")
            self.validate()
            self.state.update(phase="running", message="执行前重新核对双摄画面和起姿。", scan_id="", plan_id="")
            return self._launch()

    def auto(self, req: Automatic) -> dict:
        """Reserve the same exclusive PC worker for scanning, preflight and motion."""
        with checked(), self.lock:
            if not req.confirmed or self.busy():
                raise ValueError("请确认单次抓放，或等待当前任务结束。")
            cfg = self.state["config"]
            self.require_saved(cfg)
            if not (cfg.get("table") or {}).get("fixed_drop"):
                raise ValueError("一键抓放仅适用于已标定的定点抓放 A → B。")
            if not req.calibration_id or req.calibration_id != self.state["calibration_id"]:
                raise ValueError("定点抓放标定或 B 点已变化，请核对落点后重新确认。")
            self.source = self.bus.sort_source()
            self.stamp = self.signature()
            self.reach.stop()
            self.cancel = threading.Event()
            self.clear_observation("正在重新识别 A 点玉石和 B 点空白区。", color=req.color)
            self.state.update(phase="planning", auto_run=True)
            return self._launch()

    def _launch(self) -> dict:
        try:
            self.bus.launch_sort(self.source, self.cancel, self._run)
        except Exception as exc:
            self._failed(exc)
            raise
        return dict(self.state)

    def _prepare_auto(self, front) -> None:
        """Use fresh data exclusively. ColorCycle then repeats observations and checks the full route."""
        def guard():
            self.validate()
            if not self.bus.pick_valid(self.cancel):
                raise RuntimeError("电脑控制已失效，未启动抓放。")

        guard()
        cfg = self.state["config"]
        scene, view = observe_at_rest(lambda: preview(fresh(front), cfg, self.state["color"]), self.cancel, guard)
        self.publish(scene=scene, **view)
        check_scene(scene)
        self.start_ticks = self.bus.sort_read()
        self.planner = ColorPlanner(**self.environment(), cfg=cfg)
        self.validate()
        self.publish(message="正在复核双摄、抓取、带载搬运和撤离路径。")

    def _run(self) -> None:
        try:
            indices = self.indices()
            with (
                self.cameras.acquire(indices["front"]) as front,
                self.cameras.acquire(indices["wrist"]) as wrist,
            ):
                table = self.state["config"].get("table")
                if table:
                    table_vision.configure_camera(front, table, "front")
                    table_vision.configure_camera(wrist, table, "wrist")
                if self.state["auto_run"]:
                    self._prepare_auto(front)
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
                    self.state.get("board"),
                )
                cycle.run(self.start_ticks)
            with self.lock:
                if self.cancel.is_set() or not self.bus.pick_valid(self.cancel):
                    raise RuntimeError("分拣已中断，请现场复核。")
                message = "已确认脱爪和落盘，请核对画面。" if table else "已完成单次抓放，检测到盘内变化，请核对画面。"
                if table and table.get("fixed_drop"):
                    message = "已确认玉石离开 A 点、夹爪已松开，玉石落在 B 点范围内。"
                self.state.update(phase="completed", message=message)
            self.logs.emit(f"按颜色分拣 · {message}", "ok")
        except Exception as exc:
            self._failed(exc)

    def stop(self) -> dict:
        """Cancel without requesting further movement or a release."""
        with self.lock:
            self.cancel.set()
            if self.busy():
                self.state.update(message="正在停止分拣，不自动松爪或回位。")
            elif self.state["phase"] in ("ready", "scanned"):
                self.state.update(phase="stopped", message="已取消，需重新识别。", plan_id="", scan_id="")
            return dict(self.state)
