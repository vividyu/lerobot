"""Single-object pick and place. All feedback is acquired after the preceding motion."""

from __future__ import annotations

import base64
import math
import threading
import time
from collections.abc import Callable
from contextlib import suppress
from copy import deepcopy
from typing import Any
from uuid import uuid4

import cv2
import numpy as np
from fastapi import HTTPException

from . import (
    color_vision as vision,
    fixed_recovery,
    fixed_vision,
    grasp_angles,
    r1_tray,
    seg_perception,
    seg_wrist,
    sort_camera,
    sort_policy,
    table_evidence,
    table_unfold,
    table_vision,
    wrist_servo,
)
from .bus_manager import NexArmBusManager, ticks_to_urdf_joints
from .color_planner import ColorPlanner
from .grip_contact import EmptyGrip, GripCloseInterruptedError, close_until_contact
from .hover_load import HoverLoad
from .motion_feedback import MotionFeedback, MotionStallError
from .sort_paths import ClearanceError
from .sort_round import PickMiss, Unavailable
from .table_geometry import DROP_RADIUS_MM, destination, obstacle_clear, too_high_to_close
from .table_release import measure_release
from .wrist_clearance import _BlockedRollError, check_roll_sweep

STEPS = [
    "张开夹爪",
    "接近玉石",
    "移至预抓高度",
    "夹爪视觉纠偏",
    "下降抓取",
    "合爪",
    "提起核验",
    "搬运至同色盘",
    "下降至释放高度",
    "松爪",
    "垂直撤离",
    "复核落点",
]


OPEN_STEPS = [
    *STEPS[:5], "合爪前预检", *STEPS[5:8], "带载视觉纠偏", STEPS[8], "松爪前复核",
    *STEPS[9:11], "确认脱爪", "移出盘面", STEPS[11],
]

FIXED_STEPS = [
    *STEPS[:4], "下降至观察高度", "近距复核", STEPS[4], "合爪前预检", "合爪",
    "试提核验", "提起核验", "搬运至 B 点", "释放前缓降", STEPS[8], "松爪前复核",
    "松爪", "夹爪复核落点", "垂直撤离", "确认脱爪", "移出落点", STEPS[11],
]

FAST_FIXED_STEPS = [
    "张开夹爪",
    "接近玉石",
    "移至预抓高度",
    "夹爪视觉纠偏",
    "下降至观察高度",
    "下降抓取",
    "合爪前预检",
    "合爪",
    "提起核验",
    "搬运至 B 点",
    "下降至释放高度",
    "松爪",
    "垂直撤离",
]


def fixed_steps(cfg: dict) -> list[str]:
    if not sort_policy.collision_only(cfg):
        return FIXED_STEPS
    if cfg["table"].get("board_model") == "u_r1":
        return FAST_FIXED_STEPS
    return [step for step in FAST_FIXED_STEPS if step != wrist_servo.STAGES[0]]


_RESUME_EMPTY = {
    *table_unfold.STEPS, table_unfold.HIGH_STEP, table_unfold.OPEN_STEP, "张开夹爪", "接近玉石", "移至预抓高度",
    *wrist_servo.STAGES, wrist_servo.RESTORE_HOVER, "高位对中", "垂直撤离",
}
_RESUME_LOADED = {"提起核验", "搬运至 B 点", "释放前缓降", "下降至释放高度"}


class NeighborChanged(ValueError):
    """The observation is valid but the object layout needs a fresh plan."""


class CameraRecoveryFailedError(RuntimeError):
    """Unrecoverable camera outage or pose shift during recovery; never downgrade to visual warning."""


def check_neighbors(
    reference: dict, measured: dict, cfg: dict | None = None, *, warnings: list[str] | None = None,
) -> None:
    """A path checked with one set of stationary obstacles cannot be replayed with another."""
    relaxed = sort_policy.collision_only(cfg)

    def others(scene):
        # A second stone of the selected colour is still a physical obstacle.
        # Legacy frames may have no selected flag, or have been JSON round-tripped.
        for item in scene["items"]:
            target = scene.get(item["kind"])
            if item.get("selected") or item is target:
                continue
            if (
                target and not item.get("unverified") and not item.get("obstacle")
                and item.get("color") == target.get("color")
                and item.get("uv") is not None and item["uv"] == target.get("uv")
            ):
                continue
            yield item

    def same_envelope(before, after):
        # An elongated neighbour may rotate into a jaw with no change in
        # centroid or enclosing radius. Keep its measured shape inside the
        # previously budgeted envelope throughout approach and carrying.
        if (
            bool(before.get("obstacle")) != bool(after.get("obstacle"))
            or bool(before.get("clipped")) != bool(after.get("clipped"))
            or (not before.get("unverified") and after.get("unverified"))
        ):
            return False
        table = (cfg or {}).get("table") or {}
        if not cfg or not before.get("outline_mm") or not (
            cfg.get("adaptive_pick") or table.get("board_model") == "u_r1"
        ):
            return True
        if not after.get("outline_mm"):
            return False
        hull = cv2.convexHull(np.float32(before["outline_mm"]))
        return all(cv2.pointPolygonTest(hull, tuple(p), True) >= -cfg["table"]["uncertainty_mm"]
                   for p in after["outline_mm"])

    unmatched = list(others(measured))
    for before in others(reference):
        match = next(
            (
                obj
                for obj in unmatched
                if obj["kind"] == before["kind"]
                # A previously unclassified obstacle can become identifiable after a lift.
                # Its envelope must still match. Loss of a known identity remains a stop.
                and (obj["color"] == before["color"] or (
                    before.get("unverified") and before["color"] == "unknown" and not obj.get("unverified")
                ))
                and math.dist(obj["xy"], before["xy"]) <= 2
                and abs(obj["outer_radius_mm"] - before["outer_radius_mm"]) <= 2
                and same_envelope(before, obj)
            ),
            None,
        )
        if match is None:
            if relaxed:
                sort_policy.add_note(warnings, "邻近物体位置、尺寸或遮挡有变化，将按复核画面检查路径")
                return
            raise NeighborChanged("邻近物体位置、尺寸或遮挡已变化，已停止。")
        unmatched.remove(match)
    if unmatched:
        if relaxed:
            sort_policy.add_note(warnings, "检测到新增轮廓或物体变化，将按复核画面检查路径")
            return
        raise NeighborChanged("检测到新增物体，请清理工作区后重新识别。")


def encode(frame: np.ndarray) -> str:
    """Encode a captured image as a JPEG data URL."""
    ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 86])
    if not ok:
        raise RuntimeError("相机图像编码失败")
    return "data:image/jpeg;base64," + base64.b64encode(jpg).decode("ascii")


def _call_next_frame(
    camera: Any, after: float, cancel: threading.Event | None = None,
) -> tuple[float, np.ndarray]:
    if cancel is not None:
        try:
            return camera.next_frame(after, cancel=cancel)
        except TypeError:
            pass
    return camera.next_frame(after)


def fresh(camera: Any, *, cancel: threading.Event | None = None) -> np.ndarray:
    """Require a new exposure at the calibrated resolution.

    Only a live capture temporarily missing a frame becomes CameraGap; explicit stop,
    cancellation, incompatible format or bad shape raise a terminal RuntimeError.
    """
    after = time.perf_counter()
    try:
        stamp, frame = _call_next_frame(camera, after, cancel)
    except HTTPException as exc:
        if cancel is not None and cancel.is_set():
            raise RuntimeError("分拣已取消。") from exc
        detail = str(exc.detail or "相机已释放或获取新画面超时")
        if sort_camera.is_recoverable_stall(camera, exc):
            raise sort_camera.CameraGap(detail) from exc
        raise RuntimeError(detail) from exc
    if (
        stamp <= after or not 0 <= time.perf_counter() - stamp < 0.4
        or not isinstance(frame, np.ndarray) or frame.shape != (480, 640, 3)
    ):
        raise RuntimeError("摄像头画面过期或尺寸错误，请核对双路 640 × 480 标定。")
    return frame


def fresh_front(
    camera: Any, cfg: dict, guard: Callable[[], None] | None = None, *, allow_card: bool = False,
    on_frame: Callable[[np.ndarray], None] | None = None, cancel: threading.Event | None = None,
) -> np.ndarray | table_vision.FrontSample:
    """Start a new burst after each stop, never using frames from the preceding movement."""
    def remember(frame: np.ndarray) -> np.ndarray:
        if on_frame is not None:
            # Keep only a reference. Even an unsuccessful autofocus burst
            # can provide a useful example without another camera request.
            with suppress(Exception):
                on_frame(frame)
        return frame

    if not cfg.get("table"):
        return remember(fresh(camera, cancel=cancel))

    def read() -> np.ndarray:
        if guard:
            guard()
        frame = fresh(camera, cancel=cancel)
        if guard:
            guard()
        return remember(frame)

    return table_vision.sample_front(
        read, cfg["table"], allow_card=allow_card, relaxed=sort_policy.collision_only(cfg),
    )


def observe_at_rest(
    observe: Callable,
    cancel: threading.Event,
    guard: Callable,
    *,
    recover: Callable[[sort_camera.CameraGap], None] | None = None,
):
    """Wait for auto-exposure after a pose change. Never retry motion or reuse a rejected image."""
    exposure_attempts = 0
    while True:
        try:
            return observe()
        except table_vision.ExposureError:
            exposure_attempts += 1
            if exposure_attempts >= 3:
                raise
            guard()
            cancel.wait(0.12)
            guard()
        except sort_camera.CameraGap as exc:
            if recover is None:
                raise
            recover(exc)


def check_scene(
    scene: dict, reference: dict | None = None, *, cfg: dict | None = None, warnings: list[str] | None = None,
) -> None:
    """Check target uniqueness, physical room and agreement with a previous scan."""
    relaxed = sort_policy.collision_only(cfg)
    stone, tray = scene["stone"], destination(scene)
    fixed = scene.get("destination") is not None
    if not stone or not tray:
        raise ValueError(scene["reason"] or ("请核对玉石和 B 点。" if fixed else "未找到唯一的同色玉石和盘子。"))
    if scene["reason"]:
        if relaxed:
            sort_policy.add_note(warnings, scene["reason"])
        else:
            raise ValueError(scene["reason"])
    if fixed and (scene.get("tray") is not None or tray.get("kind") != "fixed"):
        raise ValueError("指定 B 点与盘子检测冲突。")
    if not fixed and tray["radius_mm"] < stone["radius_mm"] + 12:
        if relaxed:
            sort_policy.add_note(warnings, "盘内可用半径偏紧，继续执行")
        else:
            raise ValueError("盘内可用半径不足，请换用更大的盘子。")
    for item in scene["items"]:
        if (
            item["kind"] == "stone"
            and (item.get("unverified") or item["uv"] != stone["uv"])
            and (
                not obstacle_clear(cfg["table"], item, stone["xy"], 45)
                if item.get("unverified") and cfg and cfg.get("table")
                else math.dist(item["xy"], stone["xy"]) < 45 + item["radius_mm"]
            )
            and (item.get("unverified") or not grasp_angles.can_check_close_pair(cfg, stone, item))
        ):
            if item.get("unverified") and item.get("clipped") and item.get("color") == "white":
                msg = "夹指与未核实的白色轮廓间距不足。轮廓被取料区边缘截断，请检查反光或白色物体。"
            else:
                msg = "玉石间距不足，请分开摆放，给两指留出空间。"
            if relaxed:
                sort_policy.add_note(warnings, f"邻石间距较近（{msg.rstrip('。')}），继续抓取")
                break
            raise ValueError(msg)
    if reference:
        if fixed != bool(reference.get("destination")) or (fixed and destination(reference)["xy"] != tray["xy"]):
            raise ValueError("指定 B 点已变化，请重新识别。")
        checks = (("stone", "玉石"),) if fixed else (("tray", "盘子"), ("stone", "玉石"))
        for key, label in checks:
            a, b = scene[key], reference[key]
            if math.dist(a["xy"], b["xy"]) > 4 or abs(a["radius_mm"] - b["radius_mm"]) > 4:
                if relaxed:
                    sort_policy.add_note(warnings, f"{label}位置或尺寸有变化，使用复核坐标重新规划")
                else:
                    raise ValueError(f"{label}位置或尺寸已改变，请重新识别。")


def route(cfg: dict, pick: list, place: list, *, grasp_z: float | None = None) -> dict[str, tuple]:
    """Build ordered TCP waypoints and gripper setpoints for one transfer."""
    opened, closed = cfg["open_tick"], cfg["close_tick"]
    table = cfg.get("table") or {}
    fixed = table.get("fixed_drop")
    fast = bool(fixed and sort_policy.collision_only(cfg))
    tray = r1_tray.resolve_tray(table, xy=place, require_confirmed=True) if r1_tray.enabled(table) else None
    high, z = cfg["transit_z"], cfg["pick_z"]
    release_z = (
        r1_tray.resolve_release_z(cfg, table, tray, grasp_z=grasp_z)
        if tray is not None
        else cfg["place_z"]
    )
    stages = {
        "张开夹爪": (None, opened, False),
        "接近玉石": ([*pick, high], opened, False),
        "移至预抓高度": ([*pick, z + cfg["hover_mm"]], opened, True),
    }
    if fixed and (not fast or table.get("board_model") == "u_r1"):
        # Keep an observation plane with room to correct even in a fast R1 round.
        hover = cfg["hover_mm"]
        middle = z + min(21, hover * 0.525)
        if table.get("board_model") == "u_r1":
            middle = min(z + hover, max(middle, wrist_servo.clearance_z(cfg) + wrist_servo.HOVER_SAG_MM + 1))
        stages["下降至观察高度"] = ([*pick, middle], opened, True)
        if not fast:
            stages["近距复核"] = ([*pick, z + min(9, hover * 0.225)], opened, True)
    stages["下降抓取"] = ([*pick, z], opened, True)
    stages["合爪"] = (None, closed, False)
    if fixed and not fast and high > z + 21:
        stages["试提核验"] = ([*pick, z + 21], closed, True)
    stages["提起核验"] = ([*pick, high], closed, True)
    stages["搬运至 B 点" if fixed else "搬运至同色盘"] = ([*place, high], closed, False)
    if fixed and not fast:
        intermediate = release_z + min(16, (high - release_z) / 2)
        stages["释放前缓降"] = ([*place, intermediate], closed, True)
    stages["下降至释放高度"] = ([*place, release_z], closed, True)
    stages["松爪"] = (None, opened, False)
    if fixed and not fast:
        # Observe B at the calibrated pickup standoff above the resting surface on the way up,
        # never descend again or apply the wrist map to an image taken at transit height.
        survey_z = r1_tray.wrist_survey_z(cfg, tray)
        if not release_z < survey_z < high:
            raise ValueError("夹爪复核高度必须在松爪和搬运高度之间。")
        stages["夹爪复核落点"] = ([*place, survey_z], opened, True)
    elif fast and not release_z < high:
        raise ValueError("释放高度必须低于搬运高度。")
    stages["垂直撤离"] = ([*place, high], opened, True)
    if cfg.get("table") and not fast:
        # Retrace part of the transport line at transit height, now with open jaws.
        # Include this swept path in the map, the initial plan and every replan.
        direction = np.subtract(pick, place)
        length = math.hypot(*direction)
        if length < 1:
            raise ValueError("取放点过近，无法规划移出盘面的路径。")
        outer = tray.outer_radius_mm if tray is not None else (DROP_RADIUS_MM if fixed else table["tray_radius_mm"])
        offset = outer + 70
        clear = (place + direction * (offset / length)).tolist()
        stages["移出落点" if fixed else "移出盘面"] = ([*clear, high], opened, True)
    return stages


def preflight(
    planner: ColorPlanner,
    cfg: dict,
    start: list,
    scene: dict,
    guard: Callable,
    first: str = "张开夹爪",
    *,
    release_xy: list | None = None,
    board: dict | None = None,
    allow_departure: bool = True,
) -> table_unfold.Departure | None:
    """Check the entire remaining route before committing to a new pick or drop point."""
    check_roll_sweep(planner.cal, start[4], planner.roll)
    pick, tray = scene["stone"]["xy"], destination(scene)
    grasp_z = scene["stone"].get("grasp_z_mm", cfg["pick_z"])
    stages = route(cfg, pick, release_xy or tray["xy"], grasp_z=grasp_z)
    release_z = stages["下降至释放高度"][0][2]
    if cfg.get("table"):
        planner.set_scene(scene)
        planner.check_release_target(release_xy or tray["xy"], scene, release_z=release_z)
    planner.validate_scene(
        scene["stone"].get("source_xy", pick), tray["xy"], tray["outer_radius_mm"],
        observed_xy=scene["stone"].get("observed_xy"),
    )
    departure = None
    if allow_departure and first == "张开夹爪" and (cfg.get("table") or {}).get("fixed_drop"):
        departure = table_unfold.plan_departure(planner, start, scene, guard)
    current = departure.targets[-1] if departure else start
    saved_mode = planner.world._mode if (cfg.get("table") and planner.world is not None) else None
    path_summary = []
    try:
        for step in list(stages)[list(stages).index(first) :]:
            guard()
            xyz, grip, straight = stages[step]
            try:
                current = planner.segment(current, xyz, grip, vertical=straight, step=step)[-1]
                path_summary.append({"step": step, "legs": planner.last_legs})
                if planner.contact and xyz is not None and grip == cfg["close_tick"]:
                    # Next segment (especially opening) starts at the obstructed encoder reading.
                    current = [*current[:5], planner.contact["actual"]]
                if step == "移出盘面" and board is not None:
                    table_evidence.require_clear_view(planner.tcp(current), board, cfg["table"], tray)
            except ClearanceError:
                raise
            except ValueError as exc:
                raise ValueError(f"{step} · {exc}") from exc
    finally:
        if saved_mode is not None and planner.world is not None:
            planner.world.carry(saved_mode > 0, lifting=(saved_mode == 1))
    guard()
    planner.path_summary = path_summary
    return departure


def drop_change(before: np.ndarray, after: np.ndarray, tray: dict, stone: dict) -> bool:
    """Require a new compact visual feature inside the tray, not a global illumination change."""
    x, y, w, h = tray["box"]
    a = before[y : y + h, x : x + w].astype(np.int16)
    b = after[y : y + h, x : x + w].astype(np.int16)
    cx, cy = tray["uv"][0] - x, tray["uv"][1] - y
    yy, xx = np.ogrid[:h, :w]
    radius = min(w, h) / 2
    dist = np.hypot(xx - cx, yy - cy)
    mask = np.max(np.abs(a - b), axis=2) > 28
    if np.mean(mask[dist < radius * 0.9]) > 0.42:
        return False
    same_color = vision.target_pixels(after, stone["color"])[y : y + h, x : x + w]
    changed = np.uint8(mask & same_color & (dist < radius * 0.82))
    _, _, stats, centers = cv2.connectedComponentsWithStats(changed)
    size = radius * stone["radius_mm"] / tray["radius_mm"]
    return any(
        max(12, 0.22 * size**2) <= s[-1] <= 6 * size**2 and math.dist(c, [cx, cy]) + size < radius * 0.82
        for s, c in zip(stats[1:], centers[1:], strict=True)
    )


class _WristFeedbackOutlier(ValueError):
    """Abort the open-jaw correction stream before any read-only revalidation."""


class _RestageWrist(RuntimeError):
    """The measured hand is still tilted at the end of the high turn."""


class _AlignmentRejected(RuntimeError):
    """The optical offset cannot be used to update the grasp point."""


class ColorCycle:
    """Execute one preflighted single-colour pick and placement."""

    def __init__(
        self,
        bus: NexArmBusManager,
        planner: ColorPlanner,
        cfg: dict,
        scene: dict,
        color: str,
        cancel: threading.Event,
        publish: Callable,
        validate: Callable,
        front: Any,
        wrist: Any,
        board: dict | None = None,
        *,
        samples: Any = None,
        calibration_id: str = "",
        round_info: dict | None = None,
        capture: Callable | None = None,
        allow_folded_open: bool = False,
        camera_log: Callable[[str, str], Any] | None = None,
        on_warning: Callable[[str, str, str], Any] | None = None,
    ):
        """Keep the reviewed scene separate from later observed poses."""
        self.bus, self.planner, self.cfg = bus, planner, cfg
        self.relaxed = sort_policy.collision_only(cfg)
        self.on_warning = on_warning
        self.scene, self.color = grasp_angles.planned_scene(scene, planner.grasp_plan), color
        self.cancel, self.publish, self.validate = cancel, publish, validate
        self.front, self.wrist = front, wrist
        self.corrections: list[list[float]] = []
        self.table = cfg.get("table")
        self.fixed = (self.table or {}).get("fixed_drop")
        self.fast = bool(self.relaxed and self.fixed)
        self.servo_enabled = bool(self.fixed and self.table.get("board_model") == "u_r1")
        self._reference: wrist_servo.Reference | None = None
        self._hover_uv: list[float] | None = None
        self._hover_z: float | None = None
        self._hover_tilt = 0.0
        self._hover_area: float | None = None
        self._hover_estimate: list[float] | None = None
        self._hover_plane = cfg["pick_z"] + cfg["hover_mm"]
        self._descent_plane: float | None = None
        self._hover_lifts = 0
        self._load_recheck = False
        self._confirm_hover = False
        self._snapshot_aim: dict = {}
        self._servo_stage = ""
        self._servo_pose: list | None = None
        self._watching_descent = False
        self.board = board
        self.latest_board = board
        self.reviewed = deepcopy(scene)
        self.release_xy = None
        self.drop_steps: list[list[float]] = []
        self.runtime_cfg = cfg
        self._source_view: np.ndarray | None = None
        self.segmenter = None
        self.recovered = False
        self._camera_pauses = 0
        self.camera_log = camera_log
        self.motion_history: list[dict] = []
        self.samples = samples
        self._wrist_pair: str | None = None
        self.calibration_id = calibration_id
        self.round_info = round_info
        self.allow_folded_open = allow_folded_open
        self.latest_wrist_raw: np.ndarray | None = None
        self.latest_wrist_quality: dict | None = None
        self.front_context: dict | None = None
        self.capture = capture
        self._capture_step = "抓取前复核"
        self._last_camera = "front"
        self._front_raw: np.ndarray | None = None
        self._front_board: dict | None = None
        self._front_step = ""
        self._captured_before_pick = False
        self._released_at: float | None = None
        self._last_contact_detected: bool | None = None

    def warn(self, code: str, message: str, *, step: str | None = None) -> None:
        """Record a non-blocking competition warning without stopping motion."""
        text = str(message).strip()
        if not text:
            return
        where = self._capture_step if step is None else step
        if self.on_warning is not None:
            self.on_warning(code, text, where)
        elif self.camera_log is not None:
            prefix = f"{where} · " if where else ""
            self.camera_log(f"按颜色分拣 · [警报] {prefix}{text}", "warn")

    def _flush_planner_warnings(self) -> None:
        if getattr(self.planner, "warnings", None):
            for msg in self.planner.warnings:
                self.warn("planner", msg)
            self.planner.warnings.clear()

    def _is_hard_fault(self, exc: Exception) -> bool:
        return (
            isinstance(
                exc,
                (
                    ClearanceError,
                    MotionStallError,
                    GripCloseInterruptedError,
                    CameraRecoveryFailedError,
                    _BlockedRollError,
                    _WristFeedbackOutlier,
                    table_unfold.UnsafeStart,
                    sort_camera.CameraGap,
                ),
            )
            or self.cancel.is_set()
            or not self.bus.pick_valid(self.cancel)
        )

    def _remember_front(self, raw: np.ndarray, board: dict | None = None) -> None:
        # Keep failed registration independent of latest_raw/latest_board,
        # which are reserved for successfully registered motion evidence.
        self._last_camera = "front"
        self._front_raw, self._front_board, self._front_step = raw, board, self._capture_step

    def _capture(self, event: str, camera: str, reason: str = "") -> None:
        """Offer one raw exposure to a nonblocking queue, never request another frame."""
        if self.capture is None or (event == "before_pick" and self._captured_before_pick):
            return
        with suppress(Exception):
            step = self._capture_step
            raw, board = self.latest_wrist_raw, None
            if camera == "front":
                raw, board = self._front_raw, self._front_board
                if event == "after_pick":
                    # Fixed B verification uses the wrist alone. Prefer a newer
                    # buffered exposure, without applying an older registration.
                    step = self._front_step
                    if self._released_at is not None and hasattr(self.front, "latest_before"):
                        with suppress(Exception):
                            now = time.perf_counter()
                            cached = self.front.latest_before(now, raise_on_stop=False)
                            if (
                                cached is not None and self._released_at <= cached[0] <= now
                                and cached[1] is not raw and cached[1].shape == (480, 640, 3)
                            ):
                                raw, board, step = cached[1], None, self._capture_step
            if raw is not None:
                # The sink must not be able to change the images or board
                # retained by the verifier, even if it rejects this sample.
                meta = {"step": step, "reason": reason}
                if board is not None:
                    meta["board"] = deepcopy(board)
                if event == "before_pick":
                    self._captured_before_pick = True
                self.capture(event, camera, raw.copy(), **meta)

    def _record_wrist(
        self,
        *,
        step: str,
        frame_role: str,
        raw_frame: np.ndarray | None,
        norm_frame: np.ndarray | None,
        report: dict | None = None,
        outcome: str = "ok",
        reject_code: str = "",
        reject_reason: str = "",
        confirm_captured: bool | None = None,
        delta_mm: list[float] | None = None,
        iteration: int = 0,
        wrist_quality: dict | None = None,
        extra: dict | None = None,
    ) -> None:
        """Archive one wrist alignment or descent event without blocking or affecting control."""
        if self.samples is None:
            return
        with suppress(Exception):
            projection = {}
            if self._servo_pose is not None and self._snapshot_aim and self.servo_enabled:
                pose = list(self._servo_pose)
                xyz = self.planner.tcp(pose)
                view = self._pick_view(xyz[2], pose)
                yaw = math.degrees(ticks_to_urdf_joints(pose, self.bus.get_calibration())["joint1"])
                projection = {
                    "ticks": pose, "pad_xyz_mm": xyz, "yaw_deg": yaw,
                    "tilt_deg": math.degrees(self._wrist_tilt(pose)),
                    "base_mm_per_px_before_zoom": vision.wrist_plane(view, yaw)[1].tolist(),
                    "hover_area_px": self._hover_area,
                }
            self.samples.record_wrist(
                step=step,
                frame_role=frame_role,
                color=self.color,
                raw_frame=raw_frame,
                norm_frame=norm_frame,
                report=report,
                outcome=outcome,
                reject_code=reject_code,
                reject_reason=reject_reason,
                confirm_captured=confirm_captured,
                delta_mm=delta_mm,
                iteration=iteration,
                round_info=self.round_info,
                calibration_id=self.calibration_id,
                cfg=self.cfg,
                wrist_quality=wrist_quality,
                extra={"pair_id": self._wrist_pair, **self._snapshot_aim, **projection, **(extra or {})},
                front_frame=self.latest_raw if self.front_context else None,
                front_context=self.front_context,
            )

    def record_motion(self, report: dict) -> None:
        """Retain per-leg measurements through restarts of the empty-grip approach."""
        self.motion_history.append(report)
        self.publish(motion_feedback=list(self.motion_history))

    def update_slots(self, image: np.ndarray, result: dict) -> None:
        """Keep prior deliveries and reserve obscured neighbouring circles on R1."""
        if not self.fixed:
            return
        observations = fixed_vision.observed_slots(image, self.runtime_cfg)
        result["slots"] = observations
        if not self.table.get("destinations"):
            return
        known = {slot["id"]: slot for slot in self.scene.get("occupied_slots", [])}
        for slot in observations:
            if slot["xy"] == self.fixed["xy"] or fixed_vision.lighting_only(slot):
                continue
            if self.table.get("board_model") == "u_r1" and slot["state"] == "unknown":
                known[slot["id"]] = slot
                continue
            if slot["state"] != "occupied":
                continue
            # An obscured neighbouring space cannot erase a previously observed load.
            saved = known.get(slot["id"])
            if saved is None or slot.get("observed_xy") and (
                not saved.get("observed_xy")
                or math.dist(saved["observed_xy"], slot["observed_xy"]) > self.table["uncertainty_mm"]
                or slot["radius_mm"] > max(saved.get("radius_mm", 0), self.table["stone_radius_mm"])
            ):
                known[slot["id"]] = slot
        result["occupied_slots"] = list(known.values())
        if result["occupied_slots"] != self.scene.get("occupied_slots", []):
            self.scene["occupied_slots"] = result["occupied_slots"]
            self.planner.set_scene(self.scene)

    def front_frame(self, *, over_pick: list | None = None, lifted_at: list | None = None, before_pick: bool = False):
        """Register the latest overhead image and check stationary neighbours."""
        self._last_camera = "front"
        if not self.table:
            raw = fresh(self.front, cancel=self.cancel)
            if self.capture is not None:
                self._remember_front(raw)
            return raw, vision.scan(raw, self.cfg, self.color)

        def observe():
            sample = fresh_front(
                self.front, self.cfg, self.guard,
                on_frame=self._remember_front if self.capture is not None else None,
                cancel=self.cancel,
            )
            prepared = table_vision.prepare_front(sample, self.cfg, self.board)
            if self.capture is not None:
                self._remember_front(table_vision.raw_frame(sample), prepared[2])
            # Neighbour comparisons must use the same detector on both exposures.
            if self.segmenter is not None and over_pick is not None:
                seg_perception.apply(
                    self.segmenter, sample, *prepared, tool=(self.planner.world, over_pick, self.reviewed)
                )
            else:
                seg_perception.apply(self.segmenter, sample, *prepared)
            return table_vision.raw_frame(sample), *prepared

        raw, image, cfg, board, quality = observe_at_rest(observe, self.cancel, self.guard) if self.fixed else observe()
        self.runtime_cfg = cfg
        self.latest_raw, self.latest_board = raw, board
        if self.table.get("board_model") == "u_r1":
            # This is the last registered overhead view, not a synchronised camera pair.
            self.front_context = {
                "observed_at": time.time(), "board": board, "quality": quality,
                "source": "last_registered_front",
            }
        projection = None
        if self.fixed and lifted_at is not None and self.planner.contact:
            projection = table_evidence.project_tool(
                self.planner.tcp(lifted_at), board, self.table, self.table["stone_height_mm"],
            )
        result = vision.scan(
            image, cfg, self.color, held_projection=projection, reference=self.reviewed["stone"],
        )
        neighbors = result
        if before_pick:
            self.update_slots(image, result)
        elif "_seg_masks" in cfg:
            # A model miss under the gripper is never proof that A is empty.
            # Retain the original optical occlusion, lift and release evidence.
            independent = {k: v for k, v in cfg.items() if not k.startswith("_seg_")}
            result = vision.scan(
                image, independent, self.color, held_projection=projection, reference=self.reviewed["stone"],
            )
        mask = vision.pick_pixels(image, self.color, cfg)
        self.publish(
            board=board,
            quality=quality,
            raw_image=encode(raw),
            image=encode(image),
            scene=result,
            mask_image=encode(mask.astype("uint8") * 255),
        )
        if self.relaxed:
            for msg in cfg.get("_vision_warnings") or ():
                self.warn("front_vision", msg)
            for msg in result.get("warnings") or ():
                self.warn("front_scan", msg)
        nbr_warnings: list[str] = []
        check_neighbors(self.reviewed, neighbors, self.cfg, warnings=nbr_warnings)
        for msg in nbr_warnings:
            self.warn("neighbors", msg)
        if self.relaxed and self.table:
            self._merge_explicit_obstacles(neighbors)
        return image, result

    def _merge_explicit_obstacles(self, latest_scene: dict) -> bool:
        """Merge newly observed rigid obstacles into planning scene and rebuild TableWorld safely."""
        if not self.table or not isinstance(latest_scene, dict):
            return False
        incoming = [
            o for o in latest_scene.get("items", [])
            if o.get("obstacle") or o.get("color") == "obstacle"
        ]
        # Also keep previously reviewed explicit obstacles that may now be occluded by the tool.
        prior = [
            o for o in self.reviewed.get("items", [])
            if o.get("obstacle") or o.get("color") == "obstacle"
        ]
        existing = self.scene.setdefault("items", [])
        reviewed = self.reviewed.setdefault("items", [])
        changed = False
        for obs in (*prior, *incoming):
            if obs not in reviewed:
                reviewed.append(deepcopy(obs))
            if obs not in existing:
                existing.append(deepcopy(obs))
                changed = True
        if changed:
            saved_mode = self.planner.world._mode if self.planner.world is not None else 0
            self.planner.set_scene(self.scene)
            if self.planner.departure is not None:
                self.planner.departure.refresh(self.planner, self.scene)
            if self.planner.world is not None:
                self.planner.world.carry(saved_mode > 0, lifting=(saved_mode == 1))
        return changed

    def wrist_frame(self, context="wrist_pick", *, released=False):
        """Sample the wrist using the profile for the current phase."""
        self._last_camera = "wrist"
        self.latest_wrist_raw = self.latest_wrist_quality = None
        if not self.table:
            raw = fresh(self.wrist, cancel=self.cancel)
            self.latest_wrist_raw = raw
            return raw
        # Keep the last measured release alignment available for review.
        reset = {} if released else {"alignment": None}

        def observe():
            # Never attach an earlier exposure to a failed retry.
            self.latest_wrist_raw = None
            raw = fresh(self.wrist, cancel=self.cancel)
            self.latest_wrist_raw = raw
            try:
                norm, quality = table_vision.prepare_wrist(raw, self.cfg, context)
                return raw, norm, quality
            except ValueError as exc:
                profile = self.table["profiles"][context]
                if (
                    context in ("wrist_pick", "wrist_place")
                    and seg_wrist.active_model(self.segmenter) != "opencv"
                    and profile.get("board_neutral")
                    and not isinstance(exc, (table_vision.FocusError, table_vision.ExposureError))
                    and table_vision._sharpness(raw) >= profile["min_sharpness"]
                    and table_vision._clip_pct(raw) <= profile["max_clip_pct"]
                    and float(raw.mean()) >= 20.0
                ):
                    quality = {
                        "context": context,
                        "ok": True,
                        "reason": "",
                        "reference_source": "wrist_yolo_raw",
                        "bypass_reason": str(exc),
                        "clip_pct": round(table_vision._clip_pct(raw), 3),
                        "sharpness": round(table_vision._sharpness(raw), 2),
                    }
                    return raw, raw, quality
                self.latest_wrist_quality = None
                self._snapshot_aim = {}
                if self.servo_enabled and context == "wrist_pick":
                    reset["wrist_servo"] = {
                        "stage": self._servo_stage, "state": "retry", "message": "重新取景",
                    }
                self.publish(wrist_quality=None, wrist_image=encode(raw), **reset)
                raise

        raw, image, quality = observe_at_rest(observe, self.cancel, self.guard) if self.fixed else observe()
        self.latest_wrist_raw = raw
        self.latest_wrist_quality = quality
        if self.relaxed and isinstance(quality, dict):
            for msg in quality.get("warnings") or ():
                self.warn("wrist_vision", msg)
        if self.servo_enabled and context == "wrist_pick" and self._servo_pose is not None and (
            self._servo_stage in wrist_servo.STAGES or self._servo_stage == "夹爪视觉纠偏"
        ):
            reset["wrist_servo"] = self._snapshot_status(self._servo_stage, self._servo_pose)
        self.publish(wrist_quality=quality, wrist_image=encode(image), **reset)
        return image

    def _control(self) -> None:
        """Cancellation, a stale lease or an emergency stop always end recovery."""
        if self.cancel.is_set() or not self.bus.pick_valid(self.cancel):
            hint = "已松爪，请人工复核夹爪与落点。" if self._released_at is not None else ""
            raise RuntimeError(f"分拣已停止或电脑控制已失效。{hint}")

    def guard(self) -> None:
        """Unwind the stream before waiting, so old waypoints cannot be sent in a burst."""
        self._control()
        sort_camera.check_pair(self.front, self.wrist)

    def _camera_message(self, message: str, *, details: str = "") -> None:
        """Keep transient pause and replan messages in the gateway log after the step changes."""
        self.publish(message=message)
        if self.camera_log:
            self.camera_log(f"按颜色分拣 · {message} {details}".rstrip(), "warn" if "暂停" in message else "info")

    def _recover_at_rest(
        self, step: str, exc: sort_camera.CameraGap, *, post_action: bool = False,
    ) -> None:
        """Bounded read-only camera recovery while stationary. Never replays any motion or gripper write."""
        self._control()
        self.validate()
        if not self.table:
            raise CameraRecoveryFailedError(f"{step} · {exc}，当前模式无法自动恢复。") from exc
        if self._camera_pauses >= 2:
            raise CameraRecoveryFailedError(f"{step} · {exc}，同一块玉石已恢复两次，请检查相机连接。") from exc
        loaded = bool(self.planner.contact) and not post_action
        self._camera_pauses += 1
        self._camera_message(f"{step} · {exc}，机械臂保持静止，等待双摄恢复。")

        def observe_pose() -> list[int]:
            self._control()
            actual = self.bus.sort_read()
            self._control()
            self.planner.check(actual)
            if loaded:
                self.check_grip(actual)
            return actual

        old_guard = self.planner.guard
        self.planner.guard = self._control
        try:
            before_pose = observe_pose()
            sort_camera.wait_for_pair(
                self.front, self.wrist, self.cancel, self._control, observe_pose, self._camera_message,
            )
        finally:
            self.planner.guard = old_guard
        # Discard all cached pre-outage frames before re-acquiring post-recovery evidence.
        self.latest_wrist_raw = None
        self.latest_wrist_quality = None
        self._front_raw = None
        self._front_board = None
        self.guard()
        self.validate()
        after_pose = self.settled_read(before_pose)
        if max(abs(a - b) for a, b in zip(after_pose, before_pose, strict=True)) > 6:
            if post_action:
                raise CameraRecoveryFailedError(f"{step} · 双摄恢复期间机械臂姿态变化，请人工复核落点。")
            if loaded:
                raise CameraRecoveryFailedError(f"{step} · 双摄恢复期间持物姿态变化，已停止抓放。")
            if self.servo_enabled and self._servo_pose is not None:
                raise wrist_servo.ReobserveError("双摄恢复期间机械臂姿态变化")
        if loaded:
            self.check_grip(after_pose)
        self._camera_message(f"{step} · 双摄已恢复，正在重新获取最新静止画面。")

    def _run_at_rest(
        self, step: str, fn: Callable[[], Any], *, post_action: bool = False,
    ) -> Any:
        """Retry only a stationary read-only observation after bounded camera recovery."""
        while True:
            try:
                return fn()
            except sort_camera.CameraGap as exc:
                try:
                    self._recover_at_rest(step, exc, post_action=post_action)
                except wrist_servo.ReobserveError:
                    raise
                except (ValueError, RuntimeError) as failure:
                    # A failed recovery can include a bad encoder or a camera
                    # timeout. Neither is a missing visual observation.
                    if self._is_hard_fault(failure):
                        raise
                    raise CameraRecoveryFailedError(f"{step} · {failure}") from failure

    def _resume_leg(
        self, step: str, goal: list[int], xyz: list | None, observe: Callable[[], list[int]],
    ) -> list[list[int]]:
        """Validate the current scene and rebuild only the interrupted leg, never a gripper event."""
        self._control()
        self.validate()
        # Collision checks also call a guard. While parked, only the read-only
        # pose observer may check geometry without requiring live video.
        old_guard = self.planner.guard
        self.planner.guard = self._control
        try:
            sort_camera.wait_for_pair(self.front, self.wrist, self.cancel, self._control, observe, self._camera_message)
        finally:
            self.planner.guard = old_guard
        self.guard()
        self.validate()
        self._camera_message("双摄已恢复，正在复核工位和六轴实测姿态。")
        loaded = step in _RESUME_LOADED
        actual = observe()
        # Let a one-off shift settle. Re-observe the scene from the new pose
        # instead of comparing arrival error to the old paused command.
        for _ in range(2):
            if loaded:
                self.verify_hold()
            if step in ("释放前缓降", "下降至释放高度"):
                self.tray_frame()
                rel_z = xyz[2] if (step == "下降至释放高度" and xyz is not None) else None
                self.planner.check_release_target(self.planner.tcp(actual)[:2], self.scene, release_z=rel_z)
            else:
                self.tray_frame(update=loaded, over_pick=actual)
            self.guard()
            self.validate()
            start = observe()
            if max(abs(a - b) for a, b in zip(start, actual, strict=True)) <= 6:
                break
            actual = self.settled_read(start)
        else:
            raise RuntimeError("双摄复核期间机械臂持续移动，已停止抓放。")
        if step in wrist_servo.STAGES:
            # The old observation no longer authorises a descent at the new
            # measured XY. Return control to the stationary wrist loop first.
            if not getattr(self, "_watching_descent", False) or self._reference is None:
                raise CameraRecoveryFailedError("下降中断后缺少腕摄参考，无法恢复。")
            self.guard()
            self.validate()
            self._camera_message(f"{step} · 双摄已恢复，重新观察实测位置。")
            raise wrist_servo.PauseDescent("双摄恢复后须重新对准")
        if step == table_unfold.HIGH_STEP:
            frames = table_unfold.plan_table_leg(self.planner, start, goal, cancel=self.cancel)["frames"]
        elif step in table_unfold.STEPS:
            target = table_unfold.anchored_target(step, start, goal, relaxed=self.relaxed)
            frames = table_unfold.segment(self.planner, start, target)
        else:
            if step not in ("张开夹爪", table_unfold.OPEN_STEP, "接近玉石") and self.planner.grasp_plan:
                if abs(start[4] - self.planner.roll) > 20:
                    raise RuntimeError("恢复时 J5 已偏离选定档位，已停止。")
            # segment() selects the support-contact exception only for a measured vertical pickup.
            grip = self.cfg["close_tick" if loaded else "open_tick"]
            vertical = step not in ("接近玉石", "搬运至 B 点") and xyz is not None
            if step == wrist_servo.RESTORE_HOVER:
                if loaded or self.planner.contact or abs(start[5] - grip) > table_unfold.OPEN_TOLERANCE:
                    raise CameraRecoveryFailedError("双摄恢复后无法确认夹爪张开。")
                source = self.planner.tcp(start)
                grip = start[5]
                xyz = [*source[:2], max(source[2], xyz[2])]
            frames = self.planner.segment(start, xyz, grip, vertical=vertical, step=step, replan=True)
        self.guard()
        self.validate()
        self._camera_message(f"{step} · 已从实测姿态重新规划，继续抓放。", details=f"起点 {start}")
        return frames

    def report(self, step: str, **data) -> None:
        """Publish a step only while the cycle still owns the arm."""
        self._capture_step = step
        self.guard()
        self.publish(step=step, message=step, **data)

    def feedback(self, target: list, actual: list, *, check_grip: bool = True) -> None:
        """Check measured geometry and tracking error during a segment."""
        self.planner.check(actual)
        if not self.table and max(abs(a - b) for a, b in zip(target[:5], actual[:5], strict=True)) > 110:
            raise RuntimeError("机械臂未跟上分拣轨迹，请检查路径和关节受阻情况。")
        if check_grip:
            self.check_grip(actual)

    def execute_segment(
        self, step: str, frames: list[list[int]], xyz: list | None = None, *, unfolding: bool = False,
        escape: table_unfold.ElbowEscape | None = None,
    ) -> list[int]:
        """Validate measured poses and the intervening sweep independently of setpoint error."""
        previous = frames[0]
        last_target = previous
        recheck_wrist = (
            self.fast and step == "夹爪视觉纠偏" and xyz is not None and not self.planner.contact
            and self._released_at is None and frames[-1][5] == self.cfg["open_tick"]
            and not unfolding and escape is None
        )
        peak = [0] * 5
        restaged = False

        def measured(target: list[int], actual: list[int], *, final: bool = False) -> None:
            nonlocal last_target
            last_target = target
            self.guard()
            assess(target, actual, final=final)
            if turn_exit and target in turn_exit and not self.planner.can_traverse(actual):
                raise _RestageWrist("高位摆直尚未完成")
            if not unfolding and escape is None and step in wrist_servo.STAGES and self.servo_enabled:
                self._watch_descent(step, target, actual, final=final)

        def observe() -> list[int]:
            self._control()
            actual = self.bus.sort_read()
            self._control()
            assess(last_target, actual)
            return actual

        def assess(target: list[int], actual: list[int], *, final: bool = False) -> None:
            nonlocal previous
            if escape is None:
                # Only an isolated wrist-axis limit violation is eligible. Never
                # retry a malformed pose, a model collision or a transport error.
                if recheck_wrist and len(actual) == 6 and actual[4:] != previous[4:]:
                    try:
                        self.planner._check_limits(actual)
                    except ValueError as exc:
                        self.planner._check_limits([*actual[:4], *previous[4:]])
                        if any(type(q) is not int for q in actual[4:]):
                            raise
                        raise _WristFeedbackOutlier(str(exc)) from exc
                self.feedback(target, actual, check_grip=(step != "松爪"))
            else:
                escape.check(actual, measured=True, final=final)
                self.check_grip(actual)
            if final and self.planner.grasp_plan and abs(target[4] - actual[4]) > 20:
                if self.relaxed:
                    self.warn("j5_offset", f"J5 实测偏差 {abs(target[4] - actual[4])} ticks，继续执行")
                else:
                    raise RuntimeError("J5 实测未到达核验档位，已停止。")
            if actual[4] != previous[4]:
                try:
                    check_roll_sweep(self.planner.cal, previous[4], actual[4])
                except _BlockedRollError as exc:
                    if not recheck_wrist:
                        raise
                    raise _WristFeedbackOutlier(str(exc)) from exc
            for i in range(5):
                peak[i] = max(peak[i], abs(actual[i] - target[i]))
            if escape is None and actual != previous and (monitor or self.relaxed):
                self.planner._sweep(np.asarray(previous), np.asarray(actual))
            if monitor:
                if unfolding and abs(target[5] - actual[5]) > 20:
                    if self.relaxed:
                        self.warn("unfold_jaw", f"展开时夹爪开度略有变化（J6={actual[5]}），继续执行")
                    else:
                        raise RuntimeError("展开时夹爪开度已变化，已停止。")
                if not self.relaxed:
                    try:
                        monitor.sample(target, actual, final=final)
                    except RuntimeError:
                        self.record_motion(monitor.report(target, actual))
                        raise
            previous = list(actual)

        def load_status(z: float, lead: list[int]) -> None:
            self.validate()
            self._snapshot_aim = {}
            message = "垂直恢复预抓高度" if control.lift else "按肩肘负载平滑横移"
            self._servo(step, "correcting", message, z_mm=z,
                        target_z_mm=control.plane, compensation_ticks=lead)

        def settle_tail() -> list[int]:
            """Read-only handoff. Never resume the discarded XY path during recovery."""
            self.guard()
            self.validate()
            samples = []
            for _ in range(5):
                if samples:
                    self.cancel.wait(0.05)
                self.guard()
                pose = observe()
                z = self.planner.tcp(pose)[2]
                if (
                    abs(pose[5] - self.cfg["open_tick"]) > table_unfold.OPEN_TOLERANCE
                    or not wrist_servo.above_stone(self.cfg, z)
                    or z > self._hover_plane + 4
                ):
                    raise MotionStallError("横移末段复读时高度或夹爪状态异常，未继续纠偏。")
                samples.append(pose)
                if len(samples) >= 3 and max(np.ptp(samples[-3:], axis=0)) <= 6:
                    return pose
            raise MotionStallError("横移停止后姿态仍未稳定，未继续纠偏。")

        while True:
            # Studio and the simulator sample every third waypoint. Check the
            # last feedback window of the turn before sending the next leg.
            turn_exit = []
            if step == "接近玉石" and self.table:
                for leg in self.planner.last_legs:
                    if leg["kind"] == "orient":
                        end = leg["end"]
                        turn_exit = frames[max(leg["start"] + 1, end - 2) : end + 1]
            rolls = [q[4] for q in frames]
            check_roll_sweep(self.planner.cal, min(rolls), max(rolls))
            monitor = MotionFeedback(step, previous, relaxed=self.relaxed) if self.table else None
            try:
                lift = step == wrist_servo.RESTORE_HOVER
                side = step == "夹爪视觉纠偏" or (
                    step in wrist_servo.STAGES and not self._watching_descent
                    and self.planner.last_legs and self.planner.last_legs[-1]["kind"] == "level"
                )
                control = None
                if (
                    self.servo_enabled and (lift or side) and xyz is not None
                    and not self.planner.contact and self._released_at is None and not unfolding
                    and abs(frames[0][5] - self.cfg["open_tick"]) <= table_unfold.OPEN_TOLERANCE
                ):
                    plane = xyz[2] if lift else (
                        self._hover_plane if step == "夹爪视觉纠偏" else self._descent_plane or xyz[2]
                    )
                    control = HoverLoad(self.planner, lift, plane, prior=self.motion_history[-4:])
                    final_command = control.run(
                        frames, self.bus.sort_segment, self.guard, measured, load_status,
                        pregrasp=self.fast and step == "夹爪视觉纠偏",
                    )
                    if side and (control.interrupted or control.tail_recheck):
                        self._load_recheck = True
                else:
                    self.bus.sort_segment(frames, self.guard, measured)
                    final_command = frames[-1]
                self.cancel.wait(0.18)
                if control and control.tail_recheck:
                    # Disable the outlier handler that would re-issue the old XY goal.
                    recheck_wrist = False
                    self._servo_pose = None
                    self._servo(step, "retry", "横移结束，静止后重新拍摄两帧")
                    actual = self._run_at_rest(step, settle_tail)
                    measured(final_command, actual, final=True)
                    break
                self.guard()
                actual = self.bus.sort_read()
                measured(final_command, actual, final=True)
                break
            except _RestageWrist as exc:
                self.guard()
                self.cancel.wait(0.18)
                self.guard()
                start = observe()
                if restaged and not self.planner.can_traverse(start):
                    raise MotionStallError("夹爪仍未摆直，已暂停在准备区，未横移。") from exc
                if restaged:
                    raise MotionStallError("高位摆直时姿态反复变化，已暂停在准备区。") from exc
                restaged = True
                self.warn("restage", "夹爪尚未摆直，从实测姿态重新规划高位接近")
                frames = self.planner.segment(start, xyz, self.cfg["open_tick"], step=step, replan=True)
                last_target = frames[0]
                self.guard()
                self.validate()
            except _WristFeedbackOutlier as exc:
                # The previous stream has unwound. Check two fresh readings and
                # both sweeps from the last valid pose before rebuilding this leg.
                recheck_wrist = False
                self.guard()
                self.validate()
                self.warn("wrist_feedback", f"{step}回读异常（{exc}），已暂停下发并复核实测姿态")
                observe()
                self.cancel.wait(0.05)
                self.guard()
                start = observe()
                if xyz is None or not wrist_servo.above_stone(self.cfg, min(self.planner.tcp(start)[2], xyz[2])):
                    raise RuntimeError("回读复核时预抓高度不足，不能横向纠偏。") from exc
                frames = self.planner.segment(
                    start, xyz, self.cfg["open_tick"], vertical=True, step=step, replan=True,
                )
                self.guard()
                self.validate()
                last_target = frames[0]
            except sort_camera.CameraGap as exc:
                # Never restart an uncertain close, release, contact probe or
                # the one-shot elbow escape. Preserve the possible-load marker.
                if control and not control.lift:
                    self._load_recheck = True
                resumable = _RESUME_LOADED if self.planner.contact else _RESUME_EMPTY
                if not self.fixed or escape is not None or step not in resumable:
                    raise CameraRecoveryFailedError(f"{step} · {exc}，当前阶段无法自动续跑。") from exc
                if self._camera_pauses >= 2:
                    raise CameraRecoveryFailedError(f"{step} · {exc}，同一块玉石已恢复两次，请检查相机连接。") from exc
                self._control()
                self._camera_pauses += 1
                self._camera_message(f"{step} · {exc}，已暂停下发，等待双摄恢复。")
                frames = self._resume_leg(step, frames[-1], xyz, observe)
                last_target = frames[0]
        if monitor:
            report = monitor.report(final_command, actual)
            if control and (control.history or control.interrupted):
                report.update(load_feedback=control.history, nominal_ticks=frames[-1])
                if control.tail_recheck:
                    report["tail_recheck"] = True
            if self.relaxed:
                report["peak_arm_error_ticks"] = list(peak)
            if xyz is not None:
                pos = self.planner.tcp(actual)
                planned = self.planner.tcp(frames[-1])
                report.update(
                    xy_error_mm=math.dist(pos[:2], planned[:2]), z_error_mm=pos[2] - planned[2],
                    nominal_xyz_mm=list(xyz), planned_xyz_mm=planned, measured_xyz_mm=pos,
                    legs=self.planner.last_legs,
                )
            elif step in ("张开夹爪", "合爪", "松爪", "空夹张开") and not unfolding:
                report.update(legs=self.planner.last_legs, measured_xyz_mm=self.planner.tcp(actual))
            for msg in monitor.warnings:
                self.warn("motion_drift", msg)
            self.record_motion(report)
        return actual

    def check_grip(self, actual: list) -> None:
        """A slipping object or a jam must not trigger the empty-grasp retry."""
        contact = self.planner.contact
        if not contact:
            return
        if self.relaxed and contact.get("contact_detected") is False:
            return
        if abs(actual[5] - contact["actual"]) > 40 or contact["hold"] - actual[5] < 25:
            msg = f"夹持开度变化，接触时 J6 {contact['actual']}，当前 {actual[5]}"
            if self.relaxed:
                self.warn("grip_drift", msg + "，继续执行")
                return
            raise RuntimeError(msg + "，请检查是否滑脱。")

    def contact_close(self, frames: list[list[int]]) -> list[int]:
        """Limit only the fixed-point grasp and bind the checked aperture to this cycle."""
        if self.relaxed:
            previous = frames[0]
            peak = [0] * 5
            check_roll_sweep(self.planner.cal, previous[4], previous[4])

            def stationary_relaxed(target: list[int], actual: list[int]) -> None:
                nonlocal previous
                self.guard()
                self.feedback(target, actual)
                check_roll_sweep(self.planner.cal, previous[4], actual[4])
                if previous != actual:
                    self.planner._sweep(np.asarray(previous), np.asarray(actual))
                    previous = list(actual)
                for i in range(5):
                    peak[i] = max(peak[i], abs(actual[i] - target[i]))

            contact = close_until_contact(
                self.bus,
                frames,
                self.guard,
                stationary_relaxed,
                pause=self.cancel.wait,
                allow_empty=True,
            )
            self.planner.contact = contact
            self._last_contact_detected = contact.get("contact_detected", True)
            if self.fast and self.servo_enabled and contact.get("free_travel"):
                contact["warning"] = "合爪试探全程未检测到接触，复核后在原位张爪。"
            if contact.get("warning") or contact.get("contact_detected") is False:
                note = contact.get("warning") or "达到合爪上限仍未检测到明显接触，继续执行。"
                self.warn("empty_grip", note)
                self.publish(contact=contact, message=note)
            else:
                self.publish(contact=contact, message="已检测到夹爪受阻，保持当前目标，准备提起。")
            self.guard()
            actual = self.bus.sort_read()
            target = [*frames[0][:5], contact["hold"]]
            stationary_relaxed(target, actual)
            self.record_motion({
                "step": "合爪",
                "target": list(target),
                "actual": list(actual),
                "error_ticks": [a - t for a, t in zip(actual, target, strict=True)],
                "peak_arm_error_ticks": list(peak),
            })
            if self.fast and self.servo_enabled and contact.get("free_travel"):
                if abs(actual[5] - contact["actual"]) > 6:
                    raise GripCloseInterruptedError("合爪试探后夹爪开度仍在变化，无法确认空夹。")
                raise EmptyGrip("合爪试探未检测到接触。")
            return actual
        monitor = MotionFeedback("合爪", frames[0], relaxed=self.relaxed)
        previous = frames[0]
        # The contact probe moves only J6, but its entire travel must clear the camera.
        check_roll_sweep(self.planner.cal, previous[4], previous[4])

        def stationary(target, actual):
            nonlocal previous
            self.feedback(target, actual)
            if self.planner.grasp_plan and abs(actual[4] - self.planner.roll) > 20:
                if self.relaxed:
                    self.warn("j5_offset", f"合爪时 J5 偏离选定档位（{actual[4]} vs {self.planner.roll}），继续执行")
                else:
                    raise RuntimeError("合爪时 J5 偏离选定档位，已停止。")
            check_roll_sweep(self.planner.cal, previous[4], actual[4])
            if previous != actual:
                self.planner._sweep(np.asarray(previous), np.asarray(actual))
                previous = list(actual)
            monitor.sample(target, actual)

        contact = close_until_contact(
            self.bus, frames, self.guard, stationary, pause=self.cancel.wait, allow_empty=self.relaxed,
        )
        self.planner.contact = contact
        self._last_contact_detected = contact.get("contact_detected", True)
        if contact.get("warning") or contact.get("contact_detected") is False:
            note = contact.get("warning") or "达到合爪上限仍未检测到明显接触，继续执行。"
            self.warn("empty_grip", note)
            self.publish(contact=contact, message=note)
        else:
            self.publish(contact=contact, message="已检测到夹爪受阻，保持当前目标，等待试提核验。")
        self.guard()
        actual = self.bus.sort_read()
        target = [*frames[0][:5], contact["hold"]]
        stationary(target, actual)
        for msg in monitor.warnings:
            self.warn("motion_drift", msg)
        self.record_motion(monitor.report(target, actual))
        return actual

    def settled_read(self, previous: list[int]) -> list[int]:
        """Accept any stable new position. Never close or open while the arm keeps moving."""
        if self.relaxed:
            self._control()
            return self.bus.sort_read()
        self.guard()
        actual = self.bus.sort_read()
        self.check_grip(actual)
        self.planner.check(actual)
        if actual == previous:
            return actual
        samples = [actual]
        for _ in range(4):
            self.cancel.wait(0.05)
            self.guard()
            actual = self.bus.sort_read()
            self.check_grip(actual)
            self.planner.check(actual)
            samples.append(actual)
            if len(samples) >= 3 and max(np.ptp(samples[-3:], axis=0)) <= 6:
                return actual
        if self.relaxed:
            self.warn("settle_drift", "机械臂复核期间存在轻微晃动，采用最新实测姿态继续")
            return actual
        raise RuntimeError("机械臂在复核期间持续移动，无法确认稳定的操作姿态。")

    def move(self, step: str, correction: list | None = None, *, level: bool = False) -> list[int]:
        """Validate the segment against current feedback and verify its endpoint."""
        before = {"合爪": "合爪前预检"} if self.fast else {"合爪": "合爪前预检", "松爪": "松爪前复核"}
        post_release = self._released_at is not None

        def _prepare() -> tuple[list | None, int, list[list[int]]]:
            self.report(before.get(step, step) if self.table else step)
            self.validate()
            p = self.scene["stone"]["xy"]
            t = self.release_xy or destination(self.scene)["xy"]
            if correction is not None:
                if step not in ("高位对中", "夹爪视觉纠偏", "带载视觉纠偏", "空夹撤离", "重新观察 A 点") and not (
                    self.servo_enabled and (step in wrist_servo.STAGES or step == wrist_servo.RESTORE_HOVER)
                ):
                    raise RuntimeError("纠偏阶段不匹配。")
                grip = self.cfg["close_tick" if step == "带载视觉纠偏" else "open_tick"]
                xyz, straight = correction, True
            elif step == "空夹张开":
                xyz, grip, straight = None, self.cfg["open_tick"], False
            else:
                grasp_z = self.scene["stone"].get("grasp_z_mm", self.cfg["pick_z"])
                xyz, grip, straight = route(self.cfg, p, t, grasp_z=grasp_z)[step]
            start = self.bus.sort_read()
            self.check_grip(start)
            if self.servo_enabled and step in wrist_servo.STAGES and correction is None and self._servo_pose is not None:
                # The vertical planner intentionally uses the newest measured XY.
                # Do not silently move the verified line after the last exposure.
                try:
                    self._check_servo_pose(start)
                    if step == wrist_servo.STAGES[-1] and math.dist(self.planner.tcp(start)[:2], p) > wrist_servo.ALIGN_MM:
                        raise wrist_servo.ReobserveError("下探前实测位置已偏离抓点")
                except wrist_servo.ReobserveError as exc:
                    if self._watching_descent:
                        raise wrist_servo.PauseDescent(str(exc)) from exc
                    raise
            if step in wrist_servo.STAGES and correction is not None:
                self._check_servo_pose(start)
                if self.planner.contact or abs(start[5] - grip) > table_unfold.OPEN_TOLERANCE:
                    raise RuntimeError("下降纠偏需要张开的空爪。")
                if not level:
                    # Only the measured vertical is allowed between the fingers.
                    source = self.planner.tcp(start)
                    if source[2] >= xyz[2]:
                        raise wrist_servo.ReobserveError("撤回前高度已改变，请重新观察。")
                    xyz, grip = [*source[:2], xyz[2]], start[5]
            if step in (wrist_servo.RESTORE_HOVER, "空夹撤离"):
                if self.planner.contact or abs(start[5] - grip) > table_unfold.OPEN_TOLERANCE:
                    raise RuntimeError("恢复预抓高度需要张开的空爪。")
                source = self.planner.tcp(start)
                # Never descend to a stored height if the arm just rebounded.
                xyz = [*source[:2], max(source[2], xyz[2])]
                grip = start[5]
            if self.planner.grasp_plan and step not in ("张开夹爪", "接近玉石") and abs(start[4] - self.planner.roll) > 20:
                if self.relaxed:
                    self.warn("j5_offset", f"{step} 前 J5 略有偏差（{start[4]} vs {self.planner.roll}），继续执行")
                else:
                    raise RuntimeError("当前 J5 已偏离选定档位，已停止。")
            recheck_warnings: list[str] = []
            if self.planner.grasp_plan and step in wrist_servo.STAGES:
                grasp_angles.recheck(
                    self.planner, self.reviewed["stone"], pick=p, actual=start, warnings=recheck_warnings,
                )
            if not self.relaxed and self.servo_enabled and (step in wrist_servo.STAGES or step in ("夹爪视觉纠偏", "合爪")):
                self._check_servo_pose(start)
                if step != "合爪":
                    source = self.planner.tcp(start)
                    if not wrist_servo.above_stone(self.cfg, min(source[2], xyz[2])):
                        # Keep the measured XY throughout the low part of the stroke.
                        xyz = [*source[:2], xyz[2]]
            if self.table and step == "合爪":
                if self.servo_enabled:
                    self._check_servo_pose(start)
                    self._verify_final_read(start)
                # Decide whether the actual pickup can be lifted before taking the load.
                measured = self.planner.measured_pick(start, self.scene)
                centers = self.scene["stone"].get("wrist_centers_xy")
                grasp_angles.recheck(
                    self.planner, self.reviewed["stone"], pick=p, actual=start,
                    before_close=True, centers=centers, warnings=recheck_warnings,
                )
                preflight(self.planner, self.cfg, start, measured, self.guard, "合爪", board=self.latest_board)
                now = self.settled_read(start)
                if now != start:
                    if self.servo_enabled:
                        self._check_servo_pose(now)
                        self._verify_final_read(now)
                    measured = self.planner.measured_pick(now, self.scene)
                    grasp_angles.recheck(
                        self.planner, self.reviewed["stone"], pick=p, actual=now,
                        before_close=True, centers=centers, warnings=recheck_warnings,
                    )
                    preflight(self.planner, self.cfg, now, measured, self.guard, "合爪", board=self.latest_board)
                self.scene = measured
                start = now
                self.report(step)
            for msg in recheck_warnings:
                self.warn("grasp_angle", msg)
            self._flush_planner_warnings()
            if self.table and step == "松爪":
                start = self.final_release_check(start)
            frames = self.planner.segment(start, xyz, grip, vertical=straight, step=step, level=level)
            if self.table and step == "带载视觉纠偏":
                preflight(
                    self.planner,
                    self.cfg,
                    frames[-1],
                    self.scene,
                    self.guard,
                    "下降至释放高度",
                    release_xy=self.release_xy,
                    board=self.latest_board,
                )
                # Dry-running the retreat leaves the world unloaded. Restore the carried
                # object for all subsequent feedback checks during this correction.
                start = self.bus.sort_read()
                self.check_grip(start)
                frames = self.planner.segment(start, xyz, grip, vertical=straight, step=step)
            self.guard()
            self.validate()
            return xyz, grip, frames

        xyz, grip, frames = self._run_at_rest(
            before.get(step, step) if self.table else step, _prepare, post_action=post_release,
        )
        if step == "合爪":
            self.publish(possible_load=True)
        if self.fixed and step == "合爪":
            try:
                closed = self.contact_close(frames)
            except sort_camera.CameraGap as exc:
                raise GripCloseInterruptedError(f"合爪 · {exc}，当前阶段无法自动续跑。") from exc
            self.scene = self.planner.measured_pick(closed, self.scene, require_open=False)
            self._flush_planner_warnings()
            self.planner.set_scene(self.scene)
            return closed
        releasing = self.fixed and step == "松爪"
        prior_contact = self.planner.contact if releasing else None
        if releasing and not self.relaxed:
            self.planner.contact = None
        actual = self.execute_segment(step, frames, xyz)
        if releasing and self.relaxed:
            if prior_contact and prior_contact.get("contact_detected", True) is not False:
                contact_j6 = int(prior_contact["actual"])
                stroke = max(0, contact_j6 - int(self.cfg["open_tick"]))
                required_j6 = contact_j6 - max(80, round(0.35 * stroke))
                # A single false "open" sample must not authorise retreat or the next empty-arm return.
                consecutive = int(actual[5] <= required_j6)
                for _ in range(2):
                    self.cancel.wait(0.06)
                    self.guard()
                    sample = self.bus.sort_read()
                    self.guard()
                    self.planner.check(sample)
                    check_roll_sweep(self.planner.cal, actual[4], sample[4])
                    if sample != actual:
                        self.planner._sweep(np.asarray(actual), np.asarray(sample))
                    actual = sample
                    consecutive = consecutive + 1 if actual[5] <= required_j6 else 0
                    if consecutive >= 2:
                        break
                if consecutive < 2:
                    raise MotionStallError(
                        f"松爪后 J6 仍为 {actual[5]} ticks（接触值 {contact_j6}，需张开至 ≤{required_j6}），"
                        "疑似卡爪，未确认释放，已停止并保留持物标记。"
                    )
            self.planner.contact = None
        if not self.table and xyz is not None:
            pos = self.planner.tcp(actual)
            if abs(pos[2] - xyz[2]) > 9 or math.dist(pos[:2], xyz[:2]) > 16:
                if self.relaxed:
                    self.warn("arrival_tol", f"{step} 到位存在偏差，继续执行")
                else:
                    raise RuntimeError(f"{step}未到达预期范围，请检查载荷和关节。")
        if grip == self.cfg["open_tick"] and abs(actual[5] - grip) > table_unfold.OPEN_TOLERANCE:
            if self.relaxed:
                self.warn("jaw_open", f"夹爪开度偏差（J6 实测 {actual[5]}，目标 {grip}），继续执行")
            else:
                raise RuntimeError(f"夹爪未打开至标定开度，J6 实测 {actual[5]}。")
        if grip == self.cfg["close_tick"] and actual[5] <= self.cfg["open_tick"] + 15:
            if self.relaxed:
                self.warn("jaw_close", f"夹爪未明显合拢（J6 实测 {actual[5]}），继续执行")
            else:
                raise RuntimeError("夹爪未有效合拢，请检查夹持情况。")
        if self.table and step == "合爪":
            self.scene = self.planner.measured_pick(actual, self.scene, require_open=False)
            self._flush_planner_warnings()
            self.planner.set_scene(self.scene)
        return actual

    def _snapshot_status(self, step: str, pose: list[int]) -> dict:
        """Bind the overlay to the feedback at exposure, not the next command."""
        z = self.planner.tcp(pose)[2]
        view = self._pick_view(z, pose)
        self._snapshot_aim = {"aim_uv": view["wrist"]["center"], "z_mm": z}
        return {"stage": step, "state": "observing", "message": "腕摄实测位置", **self._snapshot_aim}

    def _servo(self, step: str, state: str, message: str, **values) -> None:
        if step != self._servo_stage or state == "observing":
            self._snapshot_aim = {}
        self._servo_stage = step
        self.publish(wrist_servo={"stage": step, "state": state, "message": message, **values, **self._snapshot_aim})

    def _check_servo_pose(self, actual: list) -> None:
        """Never use observations acquired before a new settled displacement."""
        self.guard()
        self.planner.check(actual)
        if abs(actual[5] - self.cfg["open_tick"]) > table_unfold.OPEN_TOLERANCE:
            if self.relaxed and not self._confirm_hover:
                self.warn("servo_jaw", f"纠偏时夹爪开度变化（J6={actual[5]}），继续执行")
            else:
                raise RuntimeError("纠偏时夹爪开度发生变化。")
        if self._servo_pose is not None:
            near = self.planner.tcp(self._servo_pose)
            measured = self.planner.tcp(actual)
            if self.relaxed:
                # Minor encoder drift is expected. Do not apply a correction
                # measured at a different lateral position or camera scale.
                if math.dist(near[:2], measured[:2]) > wrist_servo.PAIR_SPREAD_MM or (
                    abs(near[2] - measured[2]) > max(2.0, self.table["uncertainty_mm"])
                ):
                    raise wrist_servo.ReobserveError("腕摄观察后实测姿态已变化")
            elif math.dist(near, measured) > 0.8 or abs(actual[0] - self._servo_pose[0]) > 4:
                raise wrist_servo.ReobserveError("双帧观察后实测姿态已变化")

    def _verify_final_read(self, actual: list) -> None:
        """Re-observe a new drift across the grasp boundary before a close is armed."""
        x, y, z = self.planner.tcp(actual)
        if math.dist([x, y], self.scene["stone"]["xy"]) > wrist_servo.ALIGN_MM or (
            self._servo_pose is not None
            and too_high_to_close(self.table, z)
            and not too_high_to_close(self.table, self.planner.tcp(self._servo_pose)[2])
        ):
            raise wrist_servo.ReobserveError("合爪前姿态发生变化")

    def _retake(self, step: str, exc: Exception, attempt: int) -> None:
        if not self.servo_enabled:
            raise exc
        if attempt > wrist_servo.MAX_RETAKES:
            raise wrist_servo.AlignmentLimit(f"{exc}，连续复测未能确认对准。") from exc
        if isinstance(exc, vision.WristVisionError):
            code = exc.report["reject_code"]
            if code != "blur" and not (self.fast and code in {"missing", "shape_solidity"}):
                raise exc
        self.guard()
        self._servo(step, "retry", f"{exc}，保持姿态重新拍摄", attempt=attempt + 1)
        self.cancel.wait(0.08)
        self.guard()
        self.validate()

    def _restore_plane(self, actual: list, plane_z: float) -> list:
        """Recover lost height on the measured vertical, never as part of XY motion."""
        while plane_z - self.planner.tcp(actual)[2] > wrist_servo.HOVER_SAG_MM:
            self.guard()
            self.validate()
            self.planner.check(actual)
            if self._hover_lifts >= wrist_servo.MAX_RETREATS:
                raise RuntimeError("垂直复位后仍持续下沉，未继续横移或合爪。")
            self._servo_pose = None
            self._descent_watch = None
            self._confirm_hover = True
            self._hover_lifts += 1
            x, y, z = self.planner.tcp(actual)
            self._servo(wrist_servo.RESTORE_HOVER, "correcting", "横移时下沉，垂直恢复后重新观察",
                        z_mm=z, attempt=self._hover_lifts)
            actual = self.move(wrist_servo.RESTORE_HOVER, [x, y, plane_z])
            self.guard()
            actual = self.settled_read(actual)
            self.planner.check(actual)
        return actual

    def _after_horizontal(
        self, start: list, actual: list, delta: list, plane_z: float, step: str,
    ) -> list:
        """Measure the response to one side step before accepting another observation."""
        self.guard()
        self.validate()
        actual = self.settled_read(actual)
        self.planner.check(actual)
        source, end = self.planner.tcp(start), self.planner.tcp(actual)
        if self._load_recheck:
            self._confirm_hover = True
            self._load_recheck = False
        if wrist_servo.reversed_xy(source, end, delta):
            self._confirm_hover = True
            self._servo(step, "retry", "横移回读方向相反，暂停纠偏并重新观察")
        elif (math.hypot(*delta) >= 1.0
              and math.dist(end[:2], np.add(source[:2], delta)) >= math.hypot(*delta) - 0.2):
            # Orthogonal drift and a small reversal can increase the
            # residual even when neither trips the direction test.
            self._confirm_hover = True
            self._servo(step, "retry", "横移后实测偏差未缩小，重新核对双帧")
        return self._restore_plane(actual, plane_z)

    def align(self, actual: list, *, origin: list | None = None, global_steps: int = 0) -> None:
        """Retry only observations. Motion and its feedback never enter a visual fallback."""
        if origin is None:
            origin = self.scene["stone"]["xy"].copy()
        self._reference = self._servo_pose = None
        self._hover_uv = None
        self._hover_z = None
        self._hover_tilt = 0.0
        self._hover_area = None
        self._hover_estimate = None
        if not global_steps:
            self._hover_lifts = 0
            self._confirm_hover = False
        self._descent_watch: wrist_servo.DescentWatch | None = None
        self._watching_descent = False
        self._last_hover_error = math.inf
        max_attempts = wrist_servo.MAX_RETAKES + 1
        name = "夹爪视觉纠偏"
        if self.servo_enabled:
            # Even a fixed-direction grasp needs an immutable pre-correction
            # centre. Keep the observed contour in that same reference frame.
            self.scene["stone"].setdefault("observed_xy", list(self.reviewed["stone"]["xy"]))
            x, y, height = self.planner.tcp(actual)
            if not wrist_servo.above_stone(self.cfg, height):
                raised = self.cfg["pick_z"] + self.cfg["hover_mm"]
                if not wrist_servo.above_stone(self.cfg, raised):
                    raise RuntimeError("预抓净空不足，不能横移。")
                actual = self.move(wrist_servo.STAGES[-1], [x, y, raised])
        attempt = 1
        while True:
            if self.servo_enabled:
                actual = self._restore_plane(actual, self._hover_plane)
            try:
                proposal = self._align(actual, origin, global_steps)
            except sort_camera.CameraGap as exc:
                # Discard the old empty-jaw exposure and its pose together. The
                # bounded camera pause budget is independent of valid exposures.
                self._servo_pose = None
                self._recover_at_rest(name, exc)
                actual = self.settled_read(actual)
                continue
            except (
                wrist_servo.ReobserveError, vision.WristVisionError, table_vision.FocusError,
                table_vision.ExposureError, _AlignmentRejected,
            ) as exc:
                self._control()
                retryable = (
                    self.servo_enabled and not isinstance(exc, (table_vision.ExposureError, _AlignmentRejected))
                )
                if retryable and (not self.relaxed or attempt < max_attempts):
                    self._retake(name, exc, attempt)
                    actual = self.settled_read(actual)
                    attempt += 1
                    continue
                if (
                    not self.relaxed or (global_steps and self._confirm_hover)
                    or len(self.corrections) != global_steps
                    or isinstance(exc, (_AlignmentRejected, wrist_servo.ReobserveError))
                ):
                    raise
                if isinstance(exc, vision.WristVisionError) and (
                    exc.report.get("pregrasp_only") or exc.report["reject_code"] not in {"missing", "blur"}
                ):
                    raise
                self.warn("wrist_align", f"夹爪未建立参考（{exc}），改用全局定位与实测姿态对中")
                self._servo(name, "retry", "先复核横向偏差，再预检垂直下降")
                return
            if proposal is None:
                return
            planned, d, error, z = proposal
            candidate = planned["stone"]["xy"]
            before = self._servo_pose or actual
            actual = self.move(name, [*candidate, self.planner.tcp(actual)[2] if z is None else z])
            self._last_hover_error = error
            self.corrections.append(d)
            self.publish(corrections=list(self.corrections))
            if self.servo_enabled:
                self._confirm_hover = False
                # A commanded pick is a proposal, not a new observation of the stone.
                actual = self._after_horizontal(before, actual, d, self._hover_plane, name)
                if self.fast:
                    self._confirm_hover = True
                if self._confirm_hover:
                    self.planner.set_scene(self.scene)
                else:
                    self.scene = planned
            else:
                self.scene = planned
            self._run_at_rest(name, lambda: self.report(name, corrections=list(self.corrections)))
            if self.fast and not self.servo_enabled:
                return

    def _align(
        self, actual: list, origin: list, global_steps: int = 0,
    ) -> tuple[dict, list, float, float | None] | None:
        """Measure and preflight a correction without issuing any commands."""
        name = "夹爪视觉纠偏"
        pick = self.scene["stone"]["xy"]
        offset = self.scene["stone"].get("pick_offset_mm", [0.0, 0.0])

        def aim(delta):
            # The wrist observes the centroid. Keep the approved displacement
            # in base coordinates so alignment does not undo the chosen grasp.
            return [d + shift for d, shift in zip(delta, offset, strict=True)]

        def check_correction(planned: dict, candidate: list) -> None:
            # A vertical descent deliberately ignores the old requested XY.
            # Simulate the horizontal correction first or the payload would
            # appear to leave the support at the pre-correction coordinates.
            start = self.bus.sort_read()
            if self.servo_enabled:
                self._check_servo_pose(start)
            height = self.planner.tcp(start)[2]
            if self.table and not wrist_servo.above_stone(self.cfg, height):
                raise RuntimeError("预抓净空已改变，不能横移。")
            self.planner.set_scene(planned)
            end = self.planner.segment(
                start, [*candidate, height], self.cfg["open_tick"], vertical=True, step=name,
            )[-1]
            first = wrist_servo.STAGES[-1] if self.fast and not self.servo_enabled else wrist_servo.STAGES[0]
            preflight(self.planner, self.cfg, end, planned, self.guard, first, board=self.latest_board)

        last = self._last_hover_error
        pick_align = bool(self.fixed)
        r1 = self.servo_enabled
        z = None
        self.report(name)
        if r1:
            actual = self.settled_read(actual)
            self._servo_pose = actual
            self._check_servo_pose(actual)
            z = self.planner.tcp(actual)[2]
            if self._hover_plane - z > wrist_servo.HOVER_SAG_MM:
                raise wrist_servo.ReobserveError("观察前预抓高度已变化")
            if not wrist_servo.above_stone(self.cfg, z):
                raise RuntimeError("预抓高度不足，不能横向纠偏。")
            self._servo(name, "observing", "正在采集腕摄画面" if self.fast else "正在建立双帧参考", z_mm=z)
        self._wrist_pair = uuid4().hex
        iteration = len(self.corrections) + 1
        yaw = math.degrees(ticks_to_urdf_joints(actual, self.bus.get_calibration())["joint1"])
        try:
            image = self.wrist_frame()
        except sort_camera.CameraGap:
            raise
        except (ValueError, RuntimeError) as exc:
            self._record_wrist(
                step=name,
                frame_role="first",
                raw_frame=self.latest_wrist_raw,
                norm_frame=None,
                outcome="error",
                reject_code="wrist_quality" if self.latest_wrist_raw is not None else "wrist_capture",
                reject_reason=str(exc),
                confirm_captured=False,
                iteration=iteration,
            )
            raise
        first_raw, first_quality = self.latest_wrist_raw, self.latest_wrist_quality
        if iteration == 1:
            self._capture("wrist", "wrist")
        self.report(name, wrist_image=encode(image))
        hover_view = self._pick_view(z, actual) if r1 else self.cfg
        prior_area = self._hover_area if r1 and self.fast and self._confirm_hover else None
        try:
            obs, report = vision.correction_report(
                image, hover_view, self.color, yaw, pick_align=pick_align,
                raw_frame=first_raw, segmenter=self.segmenter, hover_reference_area=prior_area,
            )
        except vision.WristVisionError as exc:
            self._record_wrist(
                step=name,
                frame_role="first",
                raw_frame=first_raw,
                norm_frame=image,
                report=exc.report,
                outcome="error",
                reject_code=exc.report.get("reject_code", ""),
                reject_reason=str(exc),
                confirm_captured=False,
                iteration=iteration,
                wrist_quality=first_quality,
            )
            raise

        def confirm_hover() -> tuple[np.ndarray, dict, dict]:
            # Both parallax calibration and a subsequent correction need a new
            # exposure at this pose. Keep the pair even if inference rejects it.
            self.guard()
            frame = self.wrist_frame()
            try:
                observation, check = vision.correction_report(
                    frame, hover_view, self.color, yaw, pick_align=True,
                    raw_frame=self.latest_wrist_raw, segmenter=self.segmenter, hover_reference_area=prior_area,
                )
            except vision.WristVisionError as exc:
                self._record_wrist(
                    step=name, frame_role="first", raw_frame=first_raw, norm_frame=image, report=report,
                    confirm_captured=True, iteration=iteration, wrist_quality=first_quality,
                )
                self._record_wrist(
                    step=name, frame_role="confirm", raw_frame=self.latest_wrist_raw, norm_frame=frame,
                    report=exc.report, outcome="error", reject_code=exc.report["reject_code"],
                    reject_reason=str(exc), confirm_captured=True, iteration=iteration,
                    wrist_quality=self.latest_wrist_quality,
                )
                raise
            self.guard()
            if check.get("model_id") != report.get("model_id"):
                raise RuntimeError("夹爪识别模型在双帧复核期间发生变化。")
            return frame, observation, check

        def rejected_pair(reason: str) -> wrist_servo.ReobserveError:
            # Both frames may have valid masks yet disagree in world space.
            # Retain both before retrying, under the same sampling policy.
            for role, raw, frame, result, quality in (
                ("first", first_raw, image, report, first_quality),
                ("confirm", self.latest_wrist_raw, second, confirmation, self.latest_wrist_quality),
            ):
                self._record_wrist(
                    step=name, frame_role=role, raw_frame=raw, norm_frame=frame, report=result,
                    outcome="error", reject_code="wrist_pair", reject_reason=reason,
                    confirm_captured=True, iteration=iteration, wrist_quality=quality,
                    extra={"global_pick_mm": origin, "previous_pick_mm": self._hover_estimate},
                )
            return wrist_servo.ReobserveError(reason)

        confirmation = None
        if r1 and self._hover_area:
            scale = math.sqrt(cv2.contourArea(report["selected"][1]) / self._hover_area)
            if not 0.80 <= scale <= 2.2:
                raise wrist_servo.ReobserveError("预抓轮廓尺度突变")
            obs["delta"] = (np.asarray(obs["delta"]) / scale).tolist()
        if (r1 and self.fast and self._hover_uv is None and len(self.corrections) == global_steps
                and vision.r1_stock_mount(self.cfg)):
            # The old factory image centre was not a measured hover plane.
            # Infer a per-pick anchor from the registered stone and FK, only
            # after an unambiguous detection in the original 18 mm search area.
            # Never shift the actual world target to match a pixel landmark.
            xy = self.planner.tcp(actual)[:2]
            expected = np.subtract(pick, xy) - offset
            # Even a correctly oriented optical centre can demand a full
            # stroke because it is not the pad sightline. Cross-register
            # before moving if that estimate fails the pair consistency test.
            discrepancy = math.dist(expected, obs["delta"])
            if discrepancy > wrist_servo.GLOBAL_POSITION_MM or (
                math.hypot(*obs["delta"]) > wrist_servo.HOVER_STEP_MM
                and discrepancy > wrist_servo.PAIR_POSITION_MM
            ):
                second, _, confirmation = confirm_hover()
                if not vision.consistent_wrist_contours(
                    report["selected"][1], confirmation["selected"][1], max_shift_px=6,
                ):
                    raise rejected_pair("预抓目标位置不稳定")
                _, matrix = vision.wrist_plane(hover_view, yaw)
                anchor = np.mean([obs["uv"], confirmation["selected"][0]], axis=0) - np.linalg.solve(matrix, expected)
                if (not np.isfinite(anchor).all() or not (0 <= anchor[0] < 640 and 0 <= anchor[1] < 480)
                        or math.hypot(*expected) > wrist_servo.MAX_TRAVEL_MM):
                    raise _AlignmentRejected("预抓观察与全局定位不一致，请检查腕摄标定。")
                self._servo_pose = actual
                self._check_servo_pose(self.settled_read(actual))
                self._hover_uv = anchor.tolist()
                self._hover_z = z
                self._hover_tilt = self._wrist_tilt(actual)
                self._hover_area = float(cv2.contourArea(confirmation["selected"][1]))
                self.publish(wrist_servo=self._snapshot_status(name, actual))
                obs["delta"] = expected.tolist()
                self.warn("wrist_anchor", "预抓画面存在视差，按全局定位与实测姿态建立本次参考")
        delta = aim(obs["delta"])
        error = math.hypot(*delta)
        if not math.isfinite(error):
            self._record_wrist(
                step=name,
                frame_role="first",
                raw_frame=first_raw,
                norm_frame=image,
                report=report,
                outcome="error",
                reject_code="invalid_delta",
                reject_reason="夹爪视觉纠偏结果无效，已停止下降。",
                confirm_captured=False,
                delta_mm=delta,
                iteration=iteration,
                wrist_quality=first_quality,
            )
            raise _AlignmentRejected("夹爪视觉纠偏结果无效。")
        need_confirm = False if self.fast else bool(self.table or error <= 2.0)
        if r1 and self.fast and confirmation is None:
            expected = np.subtract(origin, self.planner.tcp(actual)[:2]).tolist()
            conflict = self._hover_uv is not None and wrist_servo.contradicts(delta, expected)
            if (self._confirm_hover or conflict or report.get("pregrasp_only")
                    or (error <= wrist_servo.ALIGN_MM and math.hypot(*expected) > wrist_servo.PAIR_SPREAD_MM)
                    or report["selected"][2].get("enclosed_texture")
                    or (error > last + 1 and error > wrist_servo.ALIGN_MM)):
                if report.get("pregrasp_only"):
                    self._servo(name, "observing", "YOLO 正在复核两帧预抓轮廓")
                else:
                    self._servo(name, "retry", "纠偏偏差扩大或方向异常，重新核对双帧")
                second, obs2, confirmation = confirm_hover()
                self._check_servo_pose(self.settled_read(actual))
                if not vision.consistent_wrist_contours(
                    report["selected"][1], confirmation["selected"][1], max_shift_px=6,
                ):
                    raise rejected_pair("纠偏后两张腕摄画面不一致")
                scale2 = (math.sqrt(cv2.contourArea(confirmation["selected"][1]) / self._hover_area)
                          if self._hover_area else 1.0)
                if not 0.80 <= scale2 <= 2.2:
                    raise rejected_pair("复核轮廓尺度突变")
                second_delta = np.asarray(obs2["delta"]) / scale2
                if math.dist(obs["delta"], second_delta) > wrist_servo.PAIR_SPREAD_MM:
                    raise rejected_pair("纠偏后两帧方向或距离不一致")
                obs["delta"] = np.mean([obs["delta"], second_delta], axis=0).tolist()
                delta = aim(obs["delta"])
                error = math.hypot(*delta)
                if self._hover_uv is not None and wrist_servo.contradicts(delta, expected):
                    raise rejected_pair("腕摄与全局定位方向不一致")
                # Fresh, mutually consistent frames supersede the earlier FK
                # estimate, but may not switch to a distant target.
                estimate = np.add(self.planner.tcp(actual)[:2], delta)
                if math.dist(estimate, origin) > wrist_servo.MAX_TRAVEL_MM:
                    raise rejected_pair("复测目标与前一观察位置不一致")
                if error > last + 1 and error > wrist_servo.ALIGN_MM and not self._confirm_hover:
                    raise rejected_pair("水平纠偏后偏差持续扩大")
        # Store both sides of the same stationary check with the actual
        # capture outcome. A requested exposure can be stale or absent.
        try:
            confirm = self.wrist_frame() if need_confirm else None
        except sort_camera.CameraGap:
            raise
        except (ValueError, RuntimeError) as exc:
            captured = self.latest_wrist_raw is not None
            self._record_wrist(
                step=name, frame_role="first", raw_frame=first_raw, norm_frame=image, report=report,
                confirm_captured=captured, delta_mm=delta, iteration=iteration, wrist_quality=first_quality,
                extra={"confirm_requested": True},
            )
            self._record_wrist(
                step=name, frame_role="confirm", raw_frame=self.latest_wrist_raw, norm_frame=None,
                outcome="error", reject_code="wrist_quality" if captured else "wrist_capture",
                reject_reason=str(exc), confirm_captured=captured, iteration=iteration,
                extra={"first_delta_mm": delta},
            )
            raise
        self._record_wrist(
            step=name, frame_role="first", raw_frame=first_raw, norm_frame=image, report=report,
            confirm_captured=confirm is not None or confirmation is not None, delta_mm=delta, iteration=iteration,
            wrist_quality=first_quality, extra={"confirm_requested": need_confirm or confirmation is not None},
        )
        if confirmation is not None:
            self._record_wrist(
                step=name, frame_role="confirm", raw_frame=self.latest_wrist_raw, norm_frame=second,
                report=confirmation, confirm_captured=True, delta_mm=delta, iteration=iteration,
                wrist_quality=self.latest_wrist_quality, extra={"hover_uv": self._hover_uv},
            )
            report = confirmation
        if self.fast:
            if r1:
                self._servo_pose = actual
                self._check_servo_pose(self.settled_read(actual))
            if error <= wrist_servo.ALIGN_MM:
                if r1:
                    measured_xy = self.planner.tcp(actual)[:2]
                    center = np.add(measured_xy, obs["delta"]).tolist()
                    if confirmation is not None:
                        # The lift must start on the very same vertical as the
                        # descent, including when the first pair needed no XY move.
                        # Keep observed_xy unchanged for independent scene checks.
                        wrist_servo.check_budget(origin, self.corrections, measured_xy, [0.0, 0.0])
                        fresh = deepcopy(self.scene)
                        fresh["stone"]["xy"] = measured_xy
                        check_scene(fresh, cfg=self.cfg)
                        grasp_angles.recheck(self.planner, self.reviewed["stone"], pick=measured_xy, actual=actual)
                        self.planner.set_scene(fresh)
                        self.scene = fresh
                        self._confirm_hover = False
                    self._reference = wrist_servo.Reference.at_hover((report["selected"],), [center], origin)
                    if self._hover_z is None:
                        self._hover_z = z
                    self._anchor_watch(report["selected"][1], yaw)
                    self._servo(name, "aligned", "预抓已对准，下降中跟踪玉石", error_mm=error, z_mm=z)
                return
            gain = min(0.85, wrist_servo.HOVER_STEP_MM / max(error, 1e-9))
            if r1 and self._hover_uv is not None and self.corrections:
                # This sightline came from global XY and FK, not an
                # independently calibrated wrist. Do not chase the wrist
                # past the closest approach to the original grasp point.
                expected = np.subtract(origin, self.planner.tcp(actual)[:2])
                if math.hypot(*expected) > wrist_servo.ALIGN_MM:
                    gain = min(gain, float(expected @ delta) / error**2)
                    if gain * error < 0.5:
                        raise wrist_servo.ReobserveError("腕摄修正无法缩小实测偏差，重新观察")
            d = [math.trunc(v * gain * 100) / 100 if r1 else round(v * gain, 2) for v in delta]
            base = self.planner.tcp(actual)[:2] if self.table else pick
            candidate = [x + dx for x, dx in zip(base, d, strict=True)]
            if error > 18 or math.dist(candidate, origin) > 18:
                raise _AlignmentRejected("夹爪视觉纠偏超限。")
            if r1:
                wrist_servo.check_budget(origin, self.corrections, candidate, d)
            goal = destination(self.scene)
            self.planner.validate_scene(
                candidate, goal["xy"], goal["outer_radius_mm"],
                observed_xy=self.scene["stone"].get("observed_xy"),
            )
            planned = deepcopy(self.scene)
            planned["stone"]["xy"][:] = candidate
            align_warnings: list[str] = []
            check_scene(planned, cfg=self.cfg, warnings=align_warnings)
            grasp_angles.recheck(self.planner, self.reviewed["stone"], pick=candidate, warnings=align_warnings)
            for msg in align_warnings:
                self.warn("wrist_align", msg)
            check_correction(planned, candidate)
            if r1:
                self._hover_estimate = np.add(base, delta).tolist()
                self._servo(name, "correcting", f"水平纠偏 {iteration}/{wrist_servo.MAX_CORRECTIONS}",
                            error_mm=error, delta_mm=d, z_mm=z)
            return planned, d, error, z
        if confirm is not None:
            confirm_raw, confirm_quality = self.latest_wrist_raw, self.latest_wrist_quality
            try:
                obs2, report2 = vision.correction_report(
                    confirm, hover_view, self.color, yaw, pick_align=pick_align,
                    raw_frame=confirm_raw, segmenter=self.segmenter,
                )
            except vision.WristVisionError as exc:
                self._record_wrist(
                    step=name,
                    frame_role="confirm",
                    raw_frame=confirm_raw,
                    norm_frame=confirm,
                    report=exc.report,
                    outcome="error",
                    reject_code=exc.report.get("reject_code", ""),
                    reject_reason=str(exc),
                    confirm_captured=True,
                    iteration=iteration,
                    wrist_quality=confirm_quality,
                    extra={"first_delta_mm": delta},
                )
                raise
            residual = aim(obs2["delta"])
            mismatch = self.table and (
                not math.isfinite(math.hypot(*residual)) or math.dist(residual, delta) > 2
            )
            if mismatch or not vision.consistent_wrist_contours(report["selected"][1], report2["selected"][1]):
                reason = (
                    "夹爪连续两帧纠偏方向或距离不一致，已停止。" if mismatch
                    else "夹爪连续两帧目标尺寸或轮廓不一致，已停止。"
                )
                self._record_wrist(
                    step=name,
                    frame_role="confirm",
                    raw_frame=confirm_raw,
                    norm_frame=confirm,
                    report=report2,
                    outcome="error",
                    reject_code="frame_mismatch" if mismatch else "shape_mismatch",
                    reject_reason=reason,
                    confirm_captured=True,
                    delta_mm=residual,
                    iteration=iteration,
                    wrist_quality=confirm_quality,
                    extra={
                        "first_delta_mm": delta,
                        "frame_diff_mm": round(math.dist(residual, delta), 3)
                        if math.isfinite(math.hypot(*residual)) else None,
                    },
                )
                if r1 and mismatch and math.dist(residual, delta) <= 4 and vision.consistent_wrist_contours(
                    report["selected"][1], report2["selected"][1],
                ):
                    raise wrist_servo.ReobserveError("夹爪连续两帧纠偏方向或距离不一致")
                raise _AlignmentRejected(reason)
            self._record_wrist(
                step=name,
                frame_role="confirm",
                raw_frame=confirm_raw,
                norm_frame=confirm,
                report=report2,
                outcome="ok",
                confirm_captured=True,
                delta_mm=residual,
                iteration=iteration,
                wrist_quality=confirm_quality,
                extra={"first_delta_mm": delta},
            )
            if r1:
                self._check_servo_pose(self.settled_read(actual))
                # Fuse only observations of this same stationary hover. The worse
                # reading controls acceptance and limits, never the average.
                error = max(error, math.hypot(*residual))
                delta = [(a + b) / 2 for a, b in zip(delta, residual, strict=True)]
        tolerance = wrist_servo.ALIGN_MM if r1 else 2.0
        fits_tray = True
        if r1 and error <= tolerance and r1_tray.enabled(self.table):
            # A strict physical tray may have less spare room than the grasp
            # window. Centre before descending instead of discovering this
            # at closure. Keep the independent pre-release checks unchanged.
            destination_xy = destination(self.scene)["xy"]
            spec = r1_tray.resolve_tray(self.table, xy=destination_xy, require_confirmed=True)
            radius = max(self.table["stone_radius_mm"], self.scene["stone"]["radius_mm"])
            eccentricity = max(math.hypot(*view["delta"]) for view in (obs, obs2))
            _, clearance = r1_tray.pre_release_radial_margin(
                destination_xy, spec, radius + eccentricity,
                self.table["uncertainty_mm"], reserve_mm=self.planner.reserve,
            )
            # A nominally centred pinch cannot benefit from another move.
            # Leave any remaining risk to the unchanged physical preflight.
            fits_tray = clearance > 0 or math.hypot(*delta) < 0.1 or eccentricity <= math.hypot(*offset)
        if fits_tray and error <= tolerance and (not self.table or math.hypot(*residual) <= tolerance):
            if math.hypot(*residual) > tolerance:
                raise _AlignmentRejected("连续两帧未对准玉石，已停止下降。")
            if r1:
                # Both readings refer to the same measured hover. The raw
                # correction points at the stone centre, before aim() adds
                # the selected intentional displacement.
                hover = self.planner.tcp(actual)[:2]
                self.scene["stone"]["wrist_centers_xy"] = [
                    np.add(hover, observation["delta"]).tolist() for observation in (obs, obs2)
                ]
                self._reference = wrist_servo.Reference.at_hover(
                    (report["selected"], report2["selected"]), self.scene["stone"]["wrist_centers_xy"], origin,
                )
                self._hover_z = z
                self._anchor_watch(report2["selected"][1], yaw)
                self._servo(name, "aligned", "预抓参考已确认", error_mm=error, z_mm=z)
            self.report(name, wrist_image=encode(confirm))
            return
        gain = min(0.85, 8 / max(error, 1e-9))
        # Round towards zero on R1 so a diagonal step cannot exceed 8 mm.
        d = [math.trunc(v * gain * 100) / 100 if r1 else round(v * gain, 2) for v in delta]
        base = self.planner.tcp(actual)[:2] if self.table else pick
        candidate = [x + dx for x, dx in zip(base, d, strict=True)]
        if r1:
            wrist_servo.check_budget(origin, self.corrections, candidate, d)
            if last + 1 < error <= last + 3 and error <= 18:
                raise wrist_servo.ReobserveError("夹爪视觉纠偏暂未收敛")
        if (
            error > 18 or (not r1 and len(self.corrections) >= 4) or error > last + 1
            or math.dist(candidate, origin) > 18
        ):
            if self.table and not r1:
                # Exhausting a correction budget is not a failed grasp. Both
                # observations must fit inside the measured open jaws and
                # leave the pad centre over the selected object.
                stone = self.scene["stone"]
                cal = self.planner.cal
                opening = ticks_to_urdf_joints(actual, cal)["gripper_open_pct"] / 100
                gap = opening * cal["jaw_max_travel_m"] * 1000
                room = min(stone["radius_mm"], gap - stone["outer_radius_mm"])
                if max(error, math.hypot(*residual)) + self.table["uncertainty_mm"] < room:
                    self.report(name, wrist_image=encode(confirm))
                    return
                raise _AlignmentRejected("玉石无法可靠落在两指之间，已停止下降。")
            raise _AlignmentRejected("夹爪视觉纠偏超限或未收敛，请检查手眼标定和目标位置。")
        goal = destination(self.scene)
        self.planner.validate_scene(
            candidate, goal["xy"], goal["outer_radius_mm"],
            observed_xy=self.scene["stone"].get("observed_xy"),
        )
        planned = deepcopy(self.scene)
        planned["stone"]["xy"][:] = candidate
        check_scene(planned, cfg=self.cfg)
        grasp_angles.recheck(self.planner, self.reviewed["stone"], pick=candidate)
        if self.fixed:
            check_correction(planned, candidate)
        if r1:
            self._check_servo_pose(self.bus.sort_read())
            self._servo(name, "correcting", "按实测姿态调整预抓点", error_mm=error, delta_mm=d, z_mm=z)
        return planned, d, error, z

    def verify_hold(self) -> None:
        """Require two consecutive positive observations after lifting."""
        def _check() -> None:
            previous = None
            for _ in range(2):
                self.guard()
                if self.fixed:
                    self.check_grip(self.bus.sort_read())
                frame = self.wrist_frame("wrist_place")
                self.publish(wrist_image=encode(frame))
                held = vision.held_contour(
                    frame, self.cfg, self.color, raw_frame=self.latest_wrist_raw, segmenter=self.segmenter,
                )
                if held is None:
                    raise RuntimeError("夹爪画面未确认夹住目标，已停止。请检查夹持情况。")
                if previous is not None and not vision.consistent_wrist_contours(previous, held, max_shift_px=6):
                    raise RuntimeError("夹持框内两帧目标位置、尺寸或轮廓不稳定，请检查夹持情况。")
                previous = held

        try:
            self._run_at_rest("持物核验", _check)
        except (ValueError, RuntimeError) as exc:
            if not self.relaxed or self._is_hard_fault(exc):
                raise
            self.warn("verify_hold", f"持物核验告警（{exc}），继续搬运")

    def check_occupancy(self, scene: dict) -> None:
        """The initial review can defer the target. Later failures stop the cycle."""
        if issue := fixed_vision.target_issue(self.table, scene["slots"]):
            if self.relaxed:
                self.warn("tray_occupancy", f"{issue}（已记录提示，继续投放）")
                return
            raise ValueError(issue)

    def fixed_frame(self, frame, scene, *, update, over_pick):
        """Keep registration and pickup checks independent of the overhead view of B."""
        if not scene.get("destination") or destination(scene)["xy"] != self.fixed["xy"]:
            raise RuntimeError("B 点与预检不一致。")
        original = self.reviewed["stone"]
        try:
            if over_pick is not None:
                occluded = table_evidence.check_pick_view(
                    scene, original, self.planner.tcp(over_pick), self.latest_board, self.table, lifted=update
                )
                if occluded:
                    self.publish(scene={**scene, "reason": "", "occlusion_note": "全局视角受夹爪遮挡，已转夹爪复核"})
                elif not update and scene["stone"] is not None:
                    warnings: list[str] = []
                    check_scene(scene, self.reviewed, cfg=self.cfg, warnings=warnings)
                    grasp_angles.recheck(self.planner, scene["stone"], warnings=warnings)
                    for msg in warnings:
                        self.warn("overhead_check", msg)
            elif not scene.get("stone_missing") or not vision.source_empty(
                frame, self.runtime_cfg, self.color, original, before=self._source_view,
            ):
                raise RuntimeError("A 点仍有目标或视线受阻，请检查夹持状态。")
        except (ValueError, RuntimeError) as exc:
            if not self.relaxed or self._is_hard_fault(exc):
                raise
            self.warn("overhead_check", f"全景复核告警（{exc}），继续执行")
        return frame

    def tray_frame(self, *, update: bool = False, over_pick: list | None = None) -> np.ndarray:
        """Require a matching plate within the permitted drift."""
        frame, scene = self.front_frame(over_pick=over_pick, lifted_at=over_pick if update else None)
        # R1 can still inspect B over A, including the last exposure before
        # transfer. Once above B the gripper itself covers the footprint.
        # No vacancy inference there: rely on the existing wrist and TCP checks.
        if self.fixed and over_pick is not None and self.table.get("board_model") == "u_r1":
            scene["slots"] = fixed_vision.observed_slots(frame, self.runtime_cfg)
            self.check_occupancy(scene)
        self.publish(image=encode(frame), scene=scene)
        if self.fixed:
            return self.fixed_frame(frame, scene, update=update, over_pick=over_pick)
        tray, ref = scene["tray"], self.scene["tray"]
        try:
            if not tray or abs(tray["radius_mm"] - ref["radius_mm"]) > 4:
                raise RuntimeError("同色盘被遮挡或尺寸改变，请检查落点。")
            if math.dist(tray["xy"], ref["xy"]) > (8 if update else 4):
                raise RuntimeError("同色盘已移出确认范围，停止放置。")
            if self.table and (
                math.dist(tray["xy"], self.reviewed["tray"]["xy"]) > self.table["drift_tol_mm"]
                or abs(tray["outer_radius_mm"] - ref["outer_radius_mm"]) > 2
            ):
                raise RuntimeError("盘子偏离已确认的位置或尺寸，已停止。")
            if self.table:
                others = [obj for obj in scene["items"] if obj["color"] == self.color and obj["kind"] == "stone"]
                if over_pick is not None:
                    occluded = table_evidence.check_pick_view(
                        scene, self.reviewed["stone"], self.planner.tcp(over_pick),
                        self.latest_board, self.table, lifted=update,
                    )
                    if occluded:
                        self.publish(scene={**scene, "reason": "", "occlusion_note": "全局视角受夹爪遮挡，已转夹爪复核"})
                    elif not update and scene["stone"] is not None:
                        check_scene(scene, self.reviewed, cfg=self.cfg)
                elif update or self.release_xy is not None:
                    if others or not scene.get("stone_missing"):
                        raise RuntimeError("提起后取料区仍有同色原石或轮廓不清，已停止。")
                else:
                    check_scene(scene, self.reviewed, cfg=self.cfg)
            if update or self.table:
                self.scene["tray"] = tray
                check_scene(self.scene, cfg=self.cfg)
        except (ValueError, RuntimeError) as exc:
            if not self.relaxed or self._is_hard_fault(exc):
                raise
            self.warn("tray_frame", f"落点全景复核告警（{exc}），继续执行")
        return frame

    def measure(self, mode, actual):
        """Measure the held object relative to the latest plate observation."""
        self.guard()
        self.validate()
        image = self.wrist_frame("wrist_place")
        yaw = math.degrees(ticks_to_urdf_joints(actual, self.planner.cal)["joint1"])
        observation = measure_release(
            image, self.cfg, self.scene, yaw, mode, raw=self.latest_raw, board=self.latest_board
        )
        self.publish(alignment=observation)
        self.guard()
        return observation

    def align_loaded(self) -> None:
        """Correct at travel height while keeping the jaws closed."""
        spec = self.table["release"]
        last = math.inf
        ref = self.scene["tray"]["xy"].copy()
        self.release_xy = ref.copy()
        actual = self.bus.sort_read()
        while True:
            def _observe_loaded() -> tuple[list[int], dict | None]:
                self.report("带载视觉纠偏")
                self.tray_frame()
                cur = self.bus.sort_read()
                try:
                    return cur, self.measure("hover", cur)
                except ValueError as exc:
                    if not self.relaxed or self._is_hard_fault(exc):
                        raise
                    self.warn("align_loaded", f"带载视觉纠偏告警（{exc}），沿用当前盘心坐标继续释放")
                    return cur, None

            actual, obs = self._run_at_rest("带载视觉纠偏", _observe_loaded)
            if obs is None:
                break
            error = obs["error_mm"]
            # Leave room for tick quantisation and lateral drift during descent.
            if error <= spec["tolerance_mm"] * 0.55 or (
                spec["max_steps"] == 0 and error <= spec["tolerance_mm"]
            ):
                break
            d = [float(v * min(0.85, spec["max_step_mm"] / error)) for v in obs["delta"]]
            xy = [x + dx for x, dx in zip(self.planner.tcp(actual)[:2], d, strict=True)]
            if (
                error > spec["max_total_mm"]
                or error >= last
                or len(self.drop_steps) >= spec["max_steps"]
                or math.dist(xy, ref) > spec["max_total_mm"]
                or sum(math.hypot(*x) for x in self.drop_steps) + math.hypot(*d) > spec["max_total_mm"] + 1e-8
            ):
                if obs["margin_mm"] <= 0:
                    if self.relaxed:
                        self.warn("align_loaded", "带载纠偏后盘内余量偏紧，继续下降释放")
                        self.release_xy = self.planner.tcp(actual)[:2]
                        break
                    raise RuntimeError("带载纠偏后盘内余量不足，已停止，保持夹持。")
                # Keep the measured XY through descent. Recheck the actual
                # projected stone twice at release height before opening.
                self.release_xy = self.planner.tcp(actual)[:2]
                self.planner.check_release_target(self.release_xy, self.scene)
                break
            last = error
            self.planner.check_release_target(xy, self.scene)
            self.planner.set_scene(self.scene)
            self.release_xy = xy
            self.move("带载视觉纠偏", [*xy, self.cfg["transit_z"]])
            self.drop_steps.append(d)
            self.publish(drop_corrections=list(self.drop_steps))
        preflight(
            self.planner,
            self.cfg,
            actual,
            self.scene,
            self.guard,
            "下降至释放高度",
            release_xy=self.release_xy,
            board=self.latest_board,
        )

    def final_release_check(self, start: list[int]) -> list[int]:
        """Require two aligned observations and a stable pose before opening."""
        if self.fast:
            start_tcp = self.planner.tcp(start)
            self.planner.check_release_target(start_tcp[:2], self.scene, release_z=start_tcp[2])
            self._flush_planner_warnings()
            preflight(
                self.planner, self.cfg, start, self.scene, self.guard, "松爪",
                release_xy=self.release_xy, board=self.latest_board,
            )
            self.planner.world.carry(True)
            actual = self.settled_read(start)
            actual_tcp = self.planner.tcp(actual)
            self.planner.check_release_target(actual_tcp[:2], self.scene, release_z=actual_tcp[2])
            self._flush_planner_warnings()
            if actual != start:
                preflight(
                    self.planner, self.cfg, actual, self.scene, self.guard, "松爪",
                    release_xy=self.release_xy, board=self.latest_board,
                )
            self.report("松爪")
            return actual
        self.report("松爪前复核")
        previous = None
        for i in range(2):
            try:
                self.tray_frame()
            except (ValueError, RuntimeError) as exc:
                if not self.relaxed or self._is_hard_fault(exc):
                    raise
                self.warn("pre_release", f"松爪前全景复核告警（{exc}），继续松爪")
            start_tcp = self.planner.tcp(start)
            self.planner.check_release_target(start_tcp[:2], self.scene, release_z=start_tcp[2])
            self._flush_planner_warnings()
            if i == 0:
                preflight(
                    self.planner, self.cfg, start, self.scene, self.guard, "松爪",
                    release_xy=self.release_xy, board=self.latest_board,
                )
            try:
                if self.fixed:
                    image = self.wrist_frame("wrist_place")
                    held = vision.held_contour(
                        image, self.cfg, self.color, raw_frame=self.latest_wrist_raw, segmenter=self.segmenter,
                    )
                    if held is None:
                        raise RuntimeError("B 点松爪前未确认持物，请检查夹爪。")
                    if previous is not None and not vision.consistent_wrist_contours(previous, held, max_shift_px=6):
                        raise RuntimeError("B 点松爪前两帧持物不一致，已禁止松爪。")
                    previous = held
                else:
                    result = self.measure("lower", start)
                    if result["margin_mm"] <= 0:
                        raise RuntimeError("预计落点余量不足，已禁止松爪。")
            except (ValueError, RuntimeError) as exc:
                if not self.relaxed or self._is_hard_fault(exc):
                    raise
                self.warn("pre_release", f"松爪前持物/落点复核告警（{exc}），继续松爪")
                break
        # The dry run ends unloaded. Check the still-held object at the actual
        # release pose, then rebuild the opening stroke from this exact sample.
        self.planner.world.carry(True)
        actual = self.settled_read(start)
        actual_tcp = self.planner.tcp(actual)
        self.planner.check_release_target(actual_tcp[:2], self.scene, release_z=actual_tcp[2])
        self._flush_planner_warnings()
        if actual != start:
            preflight(
                self.planner, self.cfg, actual, self.scene, self.guard, "松爪",
                release_xy=self.release_xy, board=self.latest_board,
            )
            try:
                self.tray_frame()
                if self.fixed:
                    if not vision.holding(
                        self.wrist_frame("wrist_place"), self.cfg, self.color,
                        raw_frame=self.latest_wrist_raw, segmenter=self.segmenter,
                    ):
                        raise RuntimeError("松爪前未确认持物，禁止松爪。")
                else:
                    result = self.measure("lower", actual)
                    if result["margin_mm"] <= 0:
                        raise RuntimeError("预计落点余量不足，禁止松爪。")
            except (ValueError, RuntimeError) as exc:
                if not self.relaxed or self._is_hard_fault(exc):
                    raise
                self.warn("pre_release", f"松爪前复核告警（{exc}），继续松爪")
        self.report("松爪")
        return actual

    def verify_fixed_delivery(self, original: dict) -> None:
        """Observe the released stone at B, then confirm separation before moving sideways."""
        if self.fast:
            place_z = self.planner.tcp(self.bus.sort_read())[2]
            # Vertical retreat is a real motion leg with sticky_guard collision protection.
            high = self.move("垂直撤离")
            if self.planner.tcp(high)[2] <= place_z + 1.0:
                raise MotionStallError("垂直撤离未有效抬升，已停止后续动作。")
            self.validate()
            delivery_status = "empty_grip" if self._last_contact_detected is False else "unverified"
            proof: dict[str, Any] = {
                "source": "fast_direct",
                "empty_frames": 0,
                "cleared": True,
                "tray_frames": 0,
                "landed_xy": list(destination(self.scene)["xy"]),
                "landed_source": "planned",
                "delivery_status": delivery_status,
            }
            self.publish(verification=proof)
            return
        proof = {
            "source": "wrist",
            "empty_frames": 0,
            "cleared": False,
            "tray_frames": 0,
        }
        self._run_at_rest(
            "夹爪复核落点", lambda: self.report("夹爪复核落点", verification=proof.copy()), post_action=True,
        )
        near = self.move("夹爪复核落点")
        centers: list = []
        contours: list = []
        landed_ok = True
        detach_ok = True

        def _observe_landing() -> tuple[list, list]:
            pair_centers, pair_contours = [], []
            proof["tray_frames"] = 0
            for i in range(2):
                self.guard()
                self.validate()
                image = self.wrist_frame("wrist_place", released=True)
                actual = self.bus.sort_read()
                self.planner.check(actual)
                yaw = math.degrees(ticks_to_urdf_joints(actual, self.bus.get_calibration())["joint1"])
                center, contour = table_evidence.wrist_landing(
                    image, self.cfg, original, self.planner.tcp(actual), yaw,
                    raw_frame=self.latest_wrist_raw, segmenter=self.segmenter,
                )
                if pair_centers and math.dist(pair_centers[0], center) > self.table["drift_tol_mm"]:
                    raise ValueError("连续两帧的落点不稳定。")
                if pair_contours and not vision.consistent_wrist_contours(pair_contours[0], contour):
                    raise ValueError("落点复核时目标尺寸或轮廓发生变化。")
                pair_centers.append(center)
                pair_contours.append(contour)
                proof["tray_frames"] = i + 1
                self.report("夹爪复核落点", verification=proof.copy())
            return pair_centers, pair_contours

        try:
            centers, contours = self._run_at_rest("夹爪复核落点", _observe_landing, post_action=True)
        except (ValueError, RuntimeError, cv2.error) as exc:
            if self._is_hard_fault(exc):
                raise
            if not self.relaxed:
                raise ValueError(f"B 点夹爪复核失败 · {exc}") from exc
            self.warn("post_release_landing", f"B 点落点复核告警（{exc}），继续撤离")
            landed_ok = False
            centers = [list(destination(self.scene)["xy"])]
            contours = []

        # Vertical retreat is a real motion leg; never swallow collision or stall faults here.
        high = self.move("垂直撤离")
        if self.planner.tcp(high)[2] <= self.planner.tcp(near)[2]:
            if self.relaxed:
                raise MotionStallError("垂直撤离未有效抬升，已禁止横向移出落点。")
            raise ValueError("B 点夹爪复核失败 · 夹爪尚未抬高，无法确认脱爪。")

        def _observe_detached() -> None:
            self.report("确认脱爪")
            previous = None
            proof["empty_frames"] = 0
            for i in range(2):
                self.guard()
                self.validate()
                image = self.wrist_frame("wrist_place", released=True)
                detached = table_evidence.wrist_detached(
                    image, self.cfg, self.color, min(contours, key=cv2.contourArea),
                    raw_frame=self.latest_wrist_raw, segmenter=self.segmenter,
                )
                if previous is not None and not vision.consistent_wrist_contours(previous, detached, max_shift_px=6):
                    raise ValueError("撤离后两帧目标位置、尺寸或轮廓不稳定。")
                previous = detached
                proof["empty_frames"] = i + 1
                self.report("确认脱爪", verification=proof.copy())

        if contours:
            try:
                self._run_at_rest("确认脱爪", _observe_detached, post_action=True)
            except (ValueError, RuntimeError, cv2.error) as exc:
                if self._is_hard_fault(exc):
                    raise
                if not self.relaxed:
                    raise ValueError(f"B 点夹爪复核失败 · {exc}") from exc
                self.warn("post_release_detach", f"脱爪复核告警（{exc}），继续移出落点")
                detach_ok = False
        elif not self.relaxed:
            raise ValueError("B 点夹爪复核失败 · 缺少落点轮廓。")
        else:
            detach_ok = False

        self.move("移出落点")
        self.validate()
        delivery_status = (
            "empty_grip"
            if self._last_contact_detected is False
            else ("confirmed" if landed_ok and detach_ok else "unverified")
        )
        proof.update(
            cleared=True,
            landed_xy=np.mean(centers, axis=0).round(2).tolist(),
            landed_source="wrist" if landed_ok else "planned",
            delivery_status=delivery_status,
        )
        self._run_at_rest(
            "复核落点", lambda: self.report("复核落点", verification=proof.copy()), post_action=True,
        )

    def verify_delivery(self, before: np.ndarray, original: dict) -> None:
        """After opening, verify detachment, clear the tray and check two unobstructed frames."""
        proof = {"empty_frames": 0, "cleared": False, "tray_frames": 0}

        def _observe_empty() -> None:
            proof["empty_frames"] = 0
            self.report("确认脱爪", verification=proof.copy())
            for i in range(2):
                self.guard()
                self.validate()
                image = self.wrist_frame("wrist_place", released=True)
                table_evidence.require_empty_jaws(
                    image, self.cfg, self.color, raw_frame=self.latest_wrist_raw, segmenter=self.segmenter,
                )
                proof["empty_frames"] = i + 1
                self.report("确认脱爪", verification=proof.copy())

        try:
            self._run_at_rest("确认脱爪", _observe_empty, post_action=True)
        except (ValueError, RuntimeError, cv2.error) as exc:
            if not self.relaxed or self._is_hard_fault(exc):
                raise
            self.warn("post_release_detach", f"脱爪复核告警（{exc}），继续移出盘面")

        self.move("移出盘面")

        def _observe_tray() -> None:
            self.report("复核落点")
            last = None
            proof["tray_frames"] = 0
            for i in range(2):
                self.guard()
                self.validate()
                after = self.tray_frame()
                tray = destination(self.scene)
                actual = self.bus.sort_read()
                self.planner.check(actual)
                table_evidence.require_clear_view(self.planner.tcp(actual), self.latest_board, self.table, tray)
                proof["cleared"] = True
                self.report("复核落点", verification=proof.copy())
                if not drop_change(before, after, tray, original):
                    raise RuntimeError("盘内变化不足或落点不在可用范围。")
                center = table_evidence.landed_center(
                    before, after, tray, original, self.table, self.latest_board
                )
                if last is not None and math.dist(last, center) > self.table["drift_tol_mm"]:
                    raise RuntimeError("连续两帧的落点不稳定。")
                last = center
                proof["tray_frames"] = i + 1
                self.report("复核落点", verification=proof.copy())

        try:
            self._run_at_rest("复核落点", _observe_tray, post_action=True)
        except (ValueError, RuntimeError, cv2.error) as exc:
            if not self.relaxed or self._is_hard_fault(exc):
                raise
            self.warn("post_release_tray", f"落盘复核告警（{exc}），继续执行")
            proof["cleared"] = True
            self.report("复核落点", verification=proof.copy())
        self.validate()

    def _wrist_tilt(self, pose: list[int]) -> float:
        joints = ticks_to_urdf_joints(pose, self.bus.get_calibration())
        return joints["joint2"] + joints["joint3"] + joints["joint4"] - math.pi / 2

    def _pick_view(self, z: float, pose: list[int] | None = None) -> dict:
        pose = self._servo_pose if pose is None else pose
        tilt = 0.0
        if pose is not None and wrist_servo.contact_aim(self.cfg) is not None:
            tilt = self._wrist_tilt(pose)
        return wrist_servo.pick_view(
            self.cfg, z, self._hover_uv, self._hover_z, tilt=tilt,
            anchor_tilt=self._hover_tilt,
        )

    def _anchor_watch(self, contour: np.ndarray, yaw: float) -> None:
        """Bind the motion-only tracker to the same fresh image as the segmentation."""
        self._descent_watch = None
        if self.latest_wrist_raw is not None and hasattr(self.wrist, "latest_causal"):
            self._descent_watch = wrist_servo.DescentWatch.anchored(
                self.latest_wrist_raw, contour, self._pick_view(self.planner.tcp(self._servo_pose)[2]),
                yaw, time.perf_counter(),
            )

    def _watch_descent(self, step: str, target: list, actual: list, *, final: bool) -> None:
        """Never block the command stream for an exposure or run the segmenter on a moving frame."""
        if final or step not in wrist_servo.STAGES or not getattr(self, "_watching_descent", False):
            return
        # Allow servo lag along Z. A lateral deviation is a request to
        # re-observe from rest, never an instruction to chase the old line.
        xy = self.planner.tcp(actual)[:2]
        if math.dist(xy, self.planner.tcp(target)[:2]) > wrist_servo.ALIGN_MM:
            raise wrist_servo.PauseDescent("下降时横向位置变化")
        watch = self._descent_watch
        if watch is None:
            return
        now = time.perf_counter()
        sample, _, stopped, _, _ = self.wrist.latest_causal(now)
        if stopped:
            raise RuntimeError("下降期间夹爪摄像头已停止。")
        aim_uv = self._pick_view(self.planner.tcp(actual)[2], actual)["wrist"]["center"]
        if sample is not None and watch.shifted(*sample, now, aim_uv=aim_uv):
            raise wrist_servo.PauseDescent("腕摄连续观察到目标偏移")

    def observe_descent(self, step: str = "近距复核", *, exposures: list | None = None) -> tuple:
        """Use a stationary pair at each observation plane, including fast R1 rounds."""
        def _observe() -> tuple:
            self._wrist_pair = uuid4().hex
            first = None
            for role in ("descent_first", "descent_confirm"):
                self.guard()
                frame = report = None
                code = "wrist_capture"
                extra = {}
                try:
                    frame = self.wrist_frame()
                    view = self._pick_view(self.planner.tcp(self._servo_pose)[2]) if self._servo_pose else self.cfg
                    report = vision.inspect_wrist(
                        frame, self.color, cfg=view, pick_align=bool(self.fixed),
                        descent_reference_area=self._reference.area if self._reference else None,
                        raw_frame=self.latest_wrist_raw, segmenter=self.segmenter,
                    )
                    # A wide stone can cross the bottom edge at the intermediate
                    # stop already. Use the same two-image fit at either stop.
                    near_offset = min(9, self.cfg["hover_mm"] * 0.225) if step == "近距复核" else 0
                    if (not report["ok"] and step in {"近距复核", "下降抓取"} and self._reference and self._servo_pose
                            and self.planner.tcp(self._servo_pose)[2] <= self.cfg["pick_z"] + near_offset + 2
                            and (contact := wrist_servo.contact_aim(self.cfg)) is not None and contact[1] >= 360):
                        self._reference.match_lower_edge(report, view)
                    if not report["ok"]:
                        code = report["reject_code"]
                        raise vision.WristVisionError(report["error"], report)
                    center, contour, _ = report["selected"]
                    if first is None:
                        first = (self.latest_wrist_raw, frame, report, self.latest_wrist_quality)
                        continue
                    earlier, prior, _ = first[2]["selected"]
                    shift = math.dist(earlier, center)
                    extra["pixel_shift"] = round(shift, 2)
                    if shift > 6:
                        code = "descent_drift"
                        raise wrist_servo.ReobserveError("下降时两帧玉石中心不稳定，已停止靠近。")
                    if not vision.consistent_wrist_contours(prior, contour):
                        code = "descent_shape"
                        raise wrist_servo.ReobserveError("下降时两帧玉石尺寸或轮廓不稳定，已停止靠近。")
                except sort_camera.CameraGap:
                    raise
                except (ValueError, RuntimeError) as exc:
                    captured = first is not None and self.latest_wrist_raw is not None
                    if first is not None:
                        self._record_wrist(
                            step=step, frame_role="descent_first", raw_frame=first[0], norm_frame=first[1],
                            report=first[2], wrist_quality=first[3], confirm_captured=captured,
                        )
                    if frame is None and self.latest_wrist_raw is not None:
                        code = "wrist_quality"
                    self._record_wrist(
                        step=step, frame_role=role, raw_frame=self.latest_wrist_raw, norm_frame=frame,
                        report=report, outcome="error", reject_code=code, reject_reason=str(exc),
                        confirm_captured=captured, wrist_quality=self.latest_wrist_quality, extra=extra,
                    )
                    raise

            if exposures is not None:
                exposures.extend((first, (self.latest_wrist_raw, frame, report, self.latest_wrist_quality)))
            return first[2]["selected"], report["selected"]

        return self._run_at_rest(step, _observe)

    def _measure_descent(self, step: str, actual: list) -> tuple[list, wrist_servo.Observation]:
        """Bracket each pair with feedback so neither image predates its pose."""
        conflict = None
        clipped = False
        for attempt in range(1, wrist_servo.MAX_RETAKES + 2):
            def _bracket() -> tuple[list, wrist_servo.Observation]:
                nonlocal actual
                self.guard()
                self.validate()
                actual = self.settled_read(actual)
                self._servo_pose = actual
                self._check_servo_pose(actual)
                x, y, z = self.planner.tcp(actual)
                self.report(step)
                self._servo(step, "observing", "重新测量玉石与夹指的相对位置", z_mm=z, attempt=attempt)
                exposures = [] if self.samples is not None else None
                pair = self.observe_descent(step, exposures=exposures)
                self._check_servo_pose(self.settled_read(actual))
                yaw = math.degrees(ticks_to_urdf_joints(actual, self.planner.cal)["joint1"])
                offset = self.scene["stone"].get("pick_offset_mm", [0.0, 0.0])
                # Preserve both unmarked images even when valid masks fail the
                # geometry check. Respect the existing opt-in, bounded sample queue.
                measurement, reason = None, ""
                try:
                    measurement = self._reference.observe(self._pick_view(z), yaw, [x, y], pair, offset)
                except wrist_servo.ReobserveError as exc:
                    reason = str(exc)
                    raise
                finally:
                    if exposures and (measurement is not None or reason):
                        for role, (raw, image, report, quality) in zip(
                            ("descent_first", "descent_confirm"), exposures, strict=True,
                        ):
                            self._record_wrist(
                                step=step, frame_role=role, raw_frame=raw, norm_frame=image, report=report,
                                wrist_quality=quality, confirm_captured=True, iteration=attempt,
                                delta_mm=measurement.delta if measurement else None,
                                outcome="ok" if measurement else "error",
                                reject_code="" if measurement else "descent_projection",
                                reject_reason=reason,
                            )
                if measurement.error <= wrist_servo.ALIGN_MM:
                    self._anchor_watch(pair[-1][1], yaw)
                return actual, measurement

            try:
                return self._run_at_rest(step, _bracket)
            except wrist_servo.ReferenceMismatch as exc:
                clipped = False
                # Only a persistent, stable low-plane conflict permits a vertical
                # withdrawal. The rejected XY estimates never authorise motion.
                if (conflict is not None and math.dist(conflict, exc.center) <= wrist_servo.PAIR_SPREAD_MM
                        and not wrist_servo.above_stone(self.cfg, self.planner.tcp(actual)[2])):
                    raise
                conflict = exc.center
                self._retake(step, exc, attempt)
            except (wrist_servo.ReobserveError, vision.WristVisionError, table_vision.FocusError) as exc:
                conflict = None
                if (
                    isinstance(exc, vision.WristVisionError)
                    and exc.report.get("reject_code") == "clipped_or_large"
                    and not wrist_servo.above_stone(self.cfg, self.planner.tcp(actual)[2])
                ):
                    if clipped:
                        # Never infer a horizontal move or close from a cut-off silhouette.
                        raise wrist_servo.ClippedLowView("低位连续两次未看全玉石") from exc
                    clipped = True
                    self.guard()
                    self._servo(step, "retry", "低位目标切边，保持姿态复拍")
                    self.cancel.wait(0.08)
                    continue
                clipped = False
                self._retake(step, exc, attempt)
        raise wrist_servo.AlignmentLimit("无法取得稳定的夹爪画面。")

    def _adjust_pick(
        self, step: str, actual: list, obs: wrist_servo.Observation, *, needs_room: bool = False,
    ) -> list:
        """Adjust above the stone only. Preflight the entire revised route before moving."""
        x, y, z = self.planner.tcp(actual)
        centered = obs.error <= wrist_servo.ALIGN_MM and not needs_room
        if needs_room and obs.error < 0.5:
            raise wrist_servo.AlignmentLimit("已对中但夹持余量不足，未合爪。")
        if not centered and not wrist_servo.above_stone(self.cfg, z):
            raise RuntimeError("指尖仍在玉石两侧，不能横向调整。")
        command = np.subtract(self.scene["stone"]["xy"], [x, y])
        if (math.hypot(*command) > wrist_servo.ALIGN_MM and obs.error > wrist_servo.ALIGN_MM
                and command @ obs.delta <= 0):
            raise wrist_servo.ReobserveError("实测姿态与视觉修正方向不一致")
        # Both repeated observations can verify an already centred grasp
        # despite an offset from the *old* command. Replan without a dummy move.
        gain = 0.0 if centered else min(0.85, wrist_servo.HOVER_STEP_MM / obs.error)
        delta = [math.trunc(value * gain * 100) / 100 for value in obs.delta]
        candidate = [x + delta[0], y + delta[1]]
        wrist_servo.check_budget(self._reference.origin, self.corrections, candidate, delta)
        planned = deepcopy(self.scene)
        planned["stone"].update(xy=candidate, wrist_centers_xy=obs.centers)
        check_scene(planned, cfg=self.cfg)
        grasp_angles.recheck(self.planner, self.reviewed["stone"], pick=candidate, actual=actual)
        self.planner.set_scene(planned)
        end = actual
        if not centered:
            end = self.planner.segment(
                actual, [*candidate, z], self.cfg["open_tick"], vertical=True, step=step, level=True,
            )[-1]
        next_stage = wrist_servo.STAGES[-1] if self.fast or step != wrist_servo.STAGES[0] else wrist_servo.STAGES[1]
        preflight(self.planner, self.cfg, end, planned, self.guard, next_stage, board=self.latest_board)
        self._check_servo_pose(self.bus.sort_read())
        if centered:
            grasp_angles.recheck(
                self.planner, self.reviewed["stone"], pick=candidate, actual=actual, before_close=True,
                centers=obs.centers,
            )
            self._servo(step, "aligned", "已按双帧和实测位置更新抓点", z_mm=z, error_mm=obs.error)
            self.scene = planned
            return actual
        self._servo(step, "correcting", "夹持余量不足，重新对中" if needs_room else "已复核余下路径，按实测姿态微调",
                    z_mm=z, error_mm=obs.error, delta_mm=delta, needs_room=needs_room)
        # A deliberate pause partway down has its own level. Keep it fixed
        # across repeated side steps until the next vertical move.
        if self._descent_plane is None:
            self._descent_plane = z
        self._confirm_hover = False
        updated = self.move(step, [*candidate, z], level=True)
        self.corrections.append(delta)
        self.publish(corrections=list(self.corrections))
        updated = self._after_horizontal(actual, updated, delta, self._descent_plane, step)
        if self._confirm_hover:
            self.planner.set_scene(self.scene)
        else:
            self.scene = planned
        return updated

    def _center_from_global(self, *, middle: bool = False) -> None:
        """Recover a missing first observation, never a lost lock or a failed move."""
        if (not self.fast or not self.servo_enabled or self._reference is not None
                or (self.corrections and not middle) or self.planner.contact):
            raise RuntimeError("当前抓取状态不允许改用全局对中。")
        step = wrist_servo.STAGES[0] if middle else "夹爪视觉纠偏"
        # The approved point includes any selected non-central grasp offset.
        # Do not move the stone in the model to agree with a drifting TCP.
        goal = list(self.scene["stone"]["xy"])
        for attempt in range(wrist_servo.MAX_CORRECTIONS + 1):
            def prepare() -> tuple[list, list, float, list]:
                self.guard()
                self.validate()
                actual = self.settled_read(self.bus.sort_read())
                self.planner.set_scene(self.scene)
                self.planner.check(actual)
                x, y, z = self.planner.tcp(actual)
                if not wrist_servo.above_stone(self.cfg, z):
                    raise RuntimeError("全局对中前夹爪过低，不允许横移。")
                if abs(actual[5] - self.cfg["open_tick"]) > table_unfold.OPEN_TOLERANCE:
                    raise RuntimeError("全局对中需要张开的空爪。")
                error = math.dist([x, y], goal)
                if not math.isfinite(error) or error > wrist_servo.MAX_TRAVEL_MM:
                    raise RuntimeError("预抓位超出全局对中范围，请重新识别。")
                if error <= wrist_servo.ALIGN_MM:
                    return [], [], error, actual
                if attempt == wrist_servo.MAX_CORRECTIONS:
                    raise wrist_servo.AlignmentLimit("全局对中未收敛，未下降。")
                delta = [math.trunc((g - v) * min(1.0, 8 / error) * 100) / 100
                         for g, v in zip(goal, [x, y], strict=True)]
                target = [x + delta[0], y + delta[1], z]
                wrist_servo.check_budget(goal, self.corrections, target[:2], delta)
                grasp_angles.recheck(self.planner, self.reviewed["stone"], pick=goal, actual=actual)
                # Validate the entire remaining route before each correction,
                # including the pickup support, carry, release and retreat.
                end = self.planner.segment(
                    actual, target, self.cfg["open_tick"], level=True, step=step,
                )[-1]
                if error > 8:
                    end = self.planner.segment(
                        end, [*goal, z], self.cfg["open_tick"], level=True, step=step,
                    )[-1]
                following = "下降抓取" if middle else wrist_servo.STAGES[0]
                preflight(self.planner, self.cfg, end, self.scene, self.guard, following, board=self.latest_board)
                return target, delta, error, actual

            target, delta, error, before = self._run_at_rest(step, prepare)
            if not target:
                self._servo_pose = before
                self._servo(step, "aligned", "全局坐标与实测位置已对齐", error_mm=error)
                return
            if middle:
                self._servo_pose = before
                if self._descent_plane is None:
                    self._descent_plane = target[2]
            self._servo(step, "correcting", "腕摄漏检，按实测姿态水平对中", z_mm=target[2],
                        error_mm=error, delta_mm=delta, attempt=attempt + 1)
            updated = self.move(step, target, level=True)
            self.corrections.append(delta)
            self.publish(corrections=list(self.corrections))
            plane = self._descent_plane if middle else self._hover_plane
            settled = self._after_horizontal(before, updated, delta, plane, step)
            if not middle:
                # Return to the camera before any further blind XY correction.
                return
            # Without a wrist lock only a fresh measured position can confirm
            # convergence. Never treat the end of a smooth leg as a failure.
            remaining = math.dist(self.planner.tcp(settled)[:2], goal)
            if remaining > wrist_servo.ALIGN_MM and remaining >= error:
                raise wrist_servo.AlignmentLimit("中途横移未收敛，缺少腕摄参考，未继续下降。")

    def _global_descent(self) -> list:
        """Keep the existing no-lock fallback on the same checked, two-leg R1 path."""
        mid, low = wrist_servo.STAGES[0], wrist_servo.STAGES[-1]
        pick = self.scene["stone"]["xy"]
        clear_z = route(self.cfg, pick, destination(self.scene)["xy"])[mid][0][2]
        self._servo_pose = None
        self._run_at_rest(mid, lambda: preflight(
            self.planner, self.cfg, self.bus.sort_read(), self.scene, self.guard, mid, board=self.latest_board,
        ))
        self.move(mid)
        retreats = retries = 0
        while True:
            self._descent_plane = self._servo_pose = None
            self._confirm_hover = False
            self._center_from_global(middle=True)
            self._run_at_rest(low, lambda: preflight(
                self.planner, self.cfg, self.bus.sort_read(), self.scene, self.guard, low, board=self.latest_board,
            ))
            self._confirm_hover = True
            try:
                lowered = self.move(low)
            except wrist_servo.ReobserveError as exc:
                retries += 1
                self._retake(mid, exc, retries)
                continue
            self._servo_pose = None
            actual = self.settled_read(lowered)
            self._check_servo_pose(actual)
            x, y, z = self.planner.tcp(actual)
            if math.dist([x, y], pick) <= wrist_servo.ALIGN_MM:
                if too_high_to_close(self.table, z):
                    raise RuntimeError("未下降至可夹持高度，未合爪。")
                self._servo_pose = actual
                try:
                    return self.move("合爪")
                except wrist_servo.ReobserveError as exc:
                    # The close was never armed. Withdraw from the new measured
                    # location rather than reusing the pose before the drift.
                    retries += 1
                    self._retake(low, exc, retries)
                    self._servo_pose = None
            self._withdraw_for_recheck(low, clear_z, retreats, "实测位置偏离全局抓点")
            retreats += 1

    def _direct_descend_and_close(self) -> list:
        """Preflight from the current measured pose before descending directly to close."""
        self._servo_pose = None
        cur = self.bus.sort_read()
        if self.planner.tcp(cur)[2] > self.cfg["pick_z"] + 2.0:
            self._run_at_rest(
                "下降抓取",
                lambda: preflight(
                    self.planner, self.cfg, self.bus.sort_read(), self.scene, self.guard,
                    "下降抓取", board=self.latest_board,
                ),
            )
            self.move("下降抓取")
        return self.move("合爪")

    def _withdraw_for_recheck(self, step: str, clear_z: float, retreats: int, reason: str) -> list[int]:
        """Leave a low, unresolved observation on the actual vertical with empty, open jaws."""
        self.guard()
        self.validate()
        if retreats >= wrist_servo.MAX_RETREATS:
            raise wrist_servo.AlignmentLimit("低位重复观察仍未对准，请检查夹爪标定或玉石位置。")
        if len(self.corrections) >= wrist_servo.MAX_CORRECTIONS:
            raise wrist_servo.AlignmentLimit("已用完本块纠偏次数，低位仍未对准。")
        actual = self.settled_read(self.bus.sort_read())
        self._confirm_hover = True
        self._check_servo_pose(actual)
        x, y, z = self.planner.tcp(actual)
        if self.planner.contact or z >= clear_z or not wrist_servo.above_stone(self.cfg, clear_z):
            raise RuntimeError("无法确认空爪或撤回净空，未继续抓取。")
        self._servo(step, "correcting", f"{reason}，沿实测位置垂直抬升后复测",
                    z_mm=z, attempt=retreats + 1)
        self._descent_watch = self._descent_plane = None
        self.scene["stone"].pop("wrist_centers_xy", None)
        actual = self.move(wrist_servo.STAGES[0], [x, y, clear_z])
        self._servo_pose = None
        actual = self.settled_read(actual)
        self._check_servo_pose(actual)
        if not wrist_servo.above_stone(self.cfg, self.planner.tcp(actual)[2]):
            raise RuntimeError("抬升后指尖仍未离开玉石，未横移或合爪。")
        return actual

    def _servo_grasp(self) -> list:
        """Reobserve on drift. Never replay a gripper command or a failed movement."""
        if self._reference is None:
            if not self.relaxed or self.corrections:
                raise RuntimeError("缺少预抓参考。")
            self._center_from_global()
            # A new viewpoint can resolve a shadow. A fresh lock resumes the
            # normal servo loop. Never restart the global correction budget.
            if self.corrections:
                self.align(self.bus.sort_read(), global_steps=len(self.corrections))
            if self._reference is None:
                now = self.bus.sort_read()
                self._check_servo_pose(now)
                if math.dist(self.planner.tcp(now)[:2], self.scene["stone"]["xy"]) > wrist_servo.ALIGN_MM:
                    raise wrist_servo.AlignmentLimit("重新取景后仍未确认全局对中，未下降。")
                self.warn("wrist_servo", "未建立腕摄参考，已按全局定位对中，复读后再垂直下降")
                return self._global_descent()
        start = self.bus.sort_read()
        plan = route(self.cfg, self.scene["stone"]["xy"], destination(self.scene)["xy"])
        steps = tuple(name for name in wrist_servo.STAGES if name in plan)
        clear_z = plan[steps[0]][0][2]
        if not wrist_servo.above_stone(self.cfg, clear_z):
            clear_z = self.cfg["pick_z"] + self.cfg["hover_mm"]
        self._run_at_rest(
            steps[0],
            lambda: preflight(self.planner, self.cfg, start, self.scene, self.guard, steps[0], board=self.latest_board),
        )
        retreats = retakes = rebases = depth_retries = pauses = 0
        index = 0
        actual = start
        descend = True
        interrupted = False
        while True:
            step = steps[index]
            if descend:
                self._descent_plane = None
                if self._descent_watch is not None:
                    self._descent_watch.timestamp = time.perf_counter()
                    self._descent_watch.suspect = 0
                self._watching_descent = True
                try:
                    actual = self.move(step)
                    interrupted = False
                except wrist_servo.PauseDescent as exc:
                    # The bus stream has unwound. Discard its remaining frames
                    # and let the last issued waypoint settle before observation.
                    pauses += 1
                    if pauses > wrist_servo.MAX_DESCENT_PAUSES:
                        raise wrist_servo.AlignmentLimit("下降时反复偏移，无法稳定对准玉石。") from exc
                    self.guard()
                    self._servo(step, "retry", f"{exc}，暂停下降并复测", attempt=pauses)
                    self.cancel.wait(0.18)
                    self.guard()
                    actual = self.settled_read(actual)
                    interrupted = True
                finally:
                    self._watching_descent = False
                descend = False
            try:
                actual, obs = self._measure_descent(step, actual)
                self._confirm_hover = False
                x, y, z = self.planner.tcp(actual)
                error = math.dist([x, y], self.scene["stone"]["xy"])
                if max(obs.error, error) > wrist_servo.ALIGN_MM:
                    self._servo(step, "retry", "复测偏差，暂不继续下降", error_mm=max(obs.error, error),
                                z_mm=z, attempt=2)
                    previous = np.mean(obs.centers, axis=0)
                    actual, obs = self._measure_descent(step, actual)
                    if math.dist(previous, np.mean(obs.centers, axis=0)) > wrist_servo.PAIR_SPREAD_MM:
                        raise wrist_servo.ReobserveError("两组观察的玉石中心不一致")
                    x, y, z = self.planner.tcp(actual)
                    error = math.dist([x, y], self.scene["stone"]["xy"])
            except (wrist_servo.ReferenceMismatch, wrist_servo.ClippedLowView) as exc:
                # A stable cross-height disagreement is not a horizontal command.
                actual = self._withdraw_for_recheck(step, clear_z, retreats, str(exc))
                retreats += 1
                index, interrupted = 0, True
                continue
            except wrist_servo.ReobserveError as exc:
                retakes += 1
                self._retake(step, exc, retakes)
                actual = self.settled_read(actual)
                continue

            needs_room = False
            if obs.error <= wrist_servo.ALIGN_MM and (index == 0 or not self.relaxed):
                # Alignment alone cannot guarantee room for the observed contour.
                # Use the same correction budget and lift clear before any side step.
                recheck_warnings: list[str] = []
                try:
                    grasp_angles.recheck(
                        self.planner, self.reviewed["stone"], pick=self.scene["stone"]["xy"],
                        actual=actual, before_close=True, centers=obs.centers, warnings=recheck_warnings,
                    )
                except grasp_angles.InsufficientJawRoom:
                    needs_room = True
                for msg in recheck_warnings:
                    self.warn("grasp_angle", msg)
            if needs_room or max(obs.error, error) > wrist_servo.ALIGN_MM:
                rebase = not needs_room and obs.error <= wrist_servo.ALIGN_MM
                if rebase or wrist_servo.above_stone(self.cfg, z):
                    if rebase:
                        if rebases:
                            raise RuntimeError("夹爪实测位置重复变化，请检查关节或目标。")
                        rebases += 1
                    try:
                        actual = self._adjust_pick(step, actual, obs, needs_room=needs_room)
                    except wrist_servo.ReobserveError as exc:
                        retakes += 1
                        self._retake(step, exc, retakes)
                        self.planner.set_scene(self.scene)
                        actual = self.settled_read(actual)
                    continue
                reason = "夹持余量不足" if needs_room else "低位偏差过大"
                actual = self._withdraw_for_recheck(step, clear_z, retreats, reason)
                retreats += 1
                index, interrupted = 0, True
                continue

            self.scene["stone"]["wrist_centers_xy"] = obs.centers
            self._servo(step, "aligned", "腕摄与实测姿态已核对", z_mm=z, error_mm=obs.error)
            if interrupted and z > plan[step][0][2] + 1:
                descend = True
                continue
            if index < len(steps) - 1:
                index += 1
                descend = True
                continue
            short = z > self.cfg["pick_z"] + self.table["uncertainty_mm"]
            if (short or too_high_to_close(self.table, z)) and depth_retries < 1:
                depth_retries += 1
                self._servo(step, "correcting", "指尖仍偏高，按实测位置垂直补降", z_mm=z)
                descend = True
                continue
            if too_high_to_close(self.table, z):
                raise RuntimeError("垂直补降后仍未到达可夹持高度。")
            try:
                return self.move("合爪")
            except wrist_servo.ReobserveError as exc:
                # Only the still-open, pre-write pose checks can raise this.
                # Transport, contact, camera and emergency errors propagate.
                retakes += 1
                self._retake(step, exc, retakes)
                actual = self.settled_read(actual)

    def descend(self, original: dict) -> None:
        """Replan from the aligned pose, then check feedback at every approach height."""
        steps = wrist_servo.STAGES if self.fixed else ("下降抓取",)
        start = self.bus.sort_read()
        preflight(
            self.planner, self.cfg, start, self.scene, self.guard, steps[0],
            board=self.latest_board if self.fixed else None,
        )
        for step in steps:
            lowered = self.move(step)
            if not self.table and math.dist(self.planner.tcp(start)[:2], self.planner.tcp(lowered)[:2]) > min(
                6, original["radius_mm"] * 0.65
            ):
                if self.relaxed:
                    self.warn("descent_drift", "下降时夹爪存在轻微横向偏移，继续抓取")
                else:
                    raise RuntimeError("下降时夹爪横向偏移，请核对实际抓取高度和夹爪方向。")
            if self.fixed:
                try:
                    self.observe_descent(step)
                except (ValueError, RuntimeError) as exc:
                    if not self.relaxed or self._is_hard_fault(exc):
                        raise
                    self.warn("observe_descent", f"近距观察告警（{exc}），继续下降")

    def recover_empty(self) -> None:
        """Only a settled, unobstructed probe may reach here. Never resume after a safety fault."""
        self.guard()
        self.validate()
        if self.recovered:
            raise RuntimeError("重抓仍未检测到接触，已停止。请检查玉石位置、宽度和抓取高度。")
        self.report("空夹撤离", recovery_message="首次合爪未检测到接触，正在预检撤离路径。")
        lift, view = fixed_recovery.retreat(
            self.planner, self.cfg, self.scene, self.latest_board, self.bus.sort_read(), self.guard,
        )
        opened = self.move("空夹张开")
        lift[:2] = self.planner.tcp(opened)[:2]
        self.move("空夹撤离", lift)
        self.move("重新观察 A 点", view)
        old = self.reviewed["stone"]

        def _reobserve_a():
            previous = None
            frame = scene = actual = None
            for _ in range(2):
                self.guard()
                self.validate()
                table_evidence.require_empty_jaws(
                    self.wrist_frame("wrist_place"), self.cfg, self.color,
                    raw_frame=self.latest_wrist_raw, segmenter=self.segmenter,
                )
                frame, scene = self.front_frame(before_pick=True)
                check_scene(scene, previous, cfg=self.cfg)
                grasp_angles.recheck(self.planner, scene["stone"])
                self.check_occupancy(scene)
                stone = scene["stone"]
                if (math.dist(stone["xy"], old["xy"]) > 18
                        or abs(stone["radius_mm"] - old["radius_mm"]) > 4
                        or destination(scene)["xy"] != self.fixed["xy"]):
                    raise RuntimeError("空夹后玉石位置、尺寸或 B 点超出原范围，已停止。")
                actual = self.bus.sort_read()
                self.planner.check(actual)
                fixed_recovery.require_view(self.planner.tcp(actual), self.latest_board, self.table, scene)
                previous = scene
            planned = grasp_angles.planned_scene(scene, self.planner.grasp_plan)
            preflight(
                self.planner, self.cfg, actual, planned, self.guard, board=self.latest_board, allow_departure=False,
            )
            return frame, scene, planned

        frame, scene, planned = self._run_at_rest("重新观察 A 点", _reobserve_a)
        self.reviewed, self.scene = deepcopy(scene), deepcopy(planned)
        self._source_view = frame
        if not self.servo_enabled:
            self.corrections.clear()
        self.recovered = True
        self._captured_before_pick = False
        self.report(
            "重新观察 A 点", corrections=list(self.corrections), recovery_count=1,
            recovery_message="已复核空爪、新 A 点和 B 点，重新规划后仅重抓一次。",
        )
        self._capture("before_pick", "front")

    def proof_lift(self, closed: list[int]) -> list[int]:
        """Check the loaded clearance and new XY before committing to a long transfer."""
        if self.fast:
            self._run_at_rest(
                "提起核验",
                lambda: preflight(
                    self.planner, self.cfg, closed, self.scene, self.guard, "提起核验", board=self.latest_board,
                ),
            )
            raised = self.move("提起核验")
            self.scene = self.planner.measured_lift(raised, self.scene)
            self._flush_planner_warnings()
            return raised
        trial = self.cfg["transit_z"] > self.cfg["pick_z"] + 21
        step = "试提核验" if trial else "提起核验"
        self._run_at_rest(
            step,
            lambda: preflight(self.planner, self.cfg, closed, self.scene, self.guard, step, board=self.latest_board),
        )
        lifted = self.move(step)
        measured = self.planner.measured_lift(lifted, self.scene)
        self._flush_planner_warnings()
        self.verify_hold()
        self.scene = measured
        if not trial:
            return lifted
        self._run_at_rest(
            "提起核验",
            lambda: preflight(
                self.planner, self.cfg, lifted, self.scene, self.guard, "提起核验", board=self.latest_board,
            ),
        )
        raised = self.move("提起核验")
        self.verify_hold()
        return raised

    def pick(self) -> tuple[list, dict]:
        """Approach, close and lift one stone, with at most one independently re-observed retry."""
        while True:
            self.move("张开夹爪")
            if self.servo_enabled:
                # Only the stationary observation can be retried. The open
                # command and elbow departure must never be replayed.
                self._run_at_rest("张爪后重新识别", self._observe_after_open)
            original = deepcopy(self.reviewed["stone"])
            arrival = self.move("接近玉石")
            if self.table:
                # A large tracking offset can put the stone outside the wrist
                # field of view at hover. Recenter once at travel height, then
                # start a separate vertical stroke from fresh feedback.
                tcp = self.planner.tcp(arrival)
                pick = self.scene["stone"]["xy"]
                if math.dist(tcp[:2], pick) > wrist_servo.MAX_TRAVEL_MM:
                    self.move("高位对中", [*pick, tcp[2]])
            hover = self.move("移至预抓高度")
            if self.table and not self.fast:
                self._run_at_rest("预抓复核", lambda: self.tray_frame(over_pick=hover))
            try:
                self.align(hover)
                if self.servo_enabled:
                    closed = self._servo_grasp()
                elif self.fast:
                    closed = self._direct_descend_and_close()
                else:
                    self.descend(original)
                    closed = self.move("合爪")
            except EmptyGrip as exc:
                if not self.fixed:
                    raise
                if self.fast and self.servo_enabled:
                    # Keep the persistent load marker through every opening
                    # command. Hand off only after fresh open-jaw feedback.
                    if not (self.planner.contact or {}).get("free_travel"):
                        raise
                    self.guard()
                    self.planner.contact = None
                    opened = self.move("空夹张开")
                    for pose in (opened, self.bus.sort_read()):
                        self.guard()
                        self.planner.check(pose)
                        if abs(pose[5] - self.cfg["open_tick"]) > table_unfold.OPEN_TOLERANCE:
                            self.publish(possible_load=True, load_jammed=True)
                            raise GripCloseInterruptedError("空夹后未确认夹爪已张开。") from exc
                    self.publish(contact=None, possible_load=False,
                                 verification={"delivery_status": "empty_grip", "cleared": True})
                    raise PickMiss("空夹，已在取料点张爪") from exc
                self.recover_empty()
                continue
            except (ValueError, RuntimeError) as exc:
                if self.servo_enabled and self._servo_stage:
                    self._servo(self._servo_stage, "blocked", str(exc))
                # Only an identified visual miss with an open, empty gripper
                # can be recovered by the round coordinator. Planner, bus and
                # contact faults retain their original type and stop the round.
                if (
                    self.fast and self.servo_enabled and not self.planner.contact
                    and isinstance(exc, (
                        wrist_servo.AlignmentLimit, wrist_servo.ReobserveError, vision.WristVisionError,
                        table_vision.FocusError, table_vision.ExposureError, _AlignmentRejected,
                    ))
                    and not self._is_hard_fault(exc)
                ):
                    raise PickMiss(str(exc)) from exc
                raise
            break
        if self.fixed:
            return self.proof_lift(closed), original
        raised = self.move("提起核验")
        self.verify_hold()
        return raised, original

    def _observe_after_open(self) -> None:
        """Use fresh R1 pixels and measured joints before committing to an approach."""
        self.report("张爪后重新识别")
        self.validate()
        self._review_target()
        self.guard()
        actual = self.bus.sort_read()
        self.guard()
        self.planner.check(actual)
        if actual[5] > self.cfg["open_tick"] + table_unfold.OPEN_TOLERANCE:
            # A small servo bias is normal. A physically closed jaw cannot
            # be used as the open-jaw geometry for an approach.
            _, room = grasp_angles.measure(
                self.planner, self.reviewed["stone"], actual=actual,
                offset=(self.planner.grasp_plan or {}).get("offset_mm"),
            )
            if room <= 0:
                raise RuntimeError(f"J6 实测 {actual[5]}，夹爪开度不足以容纳当前玉石，未开始接近。")
        preflight(
            self.planner, self.cfg, actual, self.scene, self.guard, "接近玉石",
            board=self.latest_board, allow_departure=False,
        )
        self.validate()
        self.guard()
        self._capture("before_pick", "front")

    def _via_high(self, departure: table_unfold.Departure) -> list[int]:
        """Use fresh measured geometry at both handovers, with the jaws unchanged."""
        if not self.allow_folded_open or self.planner.contact:
            raise table_unfold.UnsafeStart("经高位待命展开前，请核实空爪后重新确认抓放。")
        self.allow_folded_open = False
        self.report(table_unfold.ESCAPE_STEP)
        self.validate()
        with departure.checking(self.planner, self.guard):
            if not departure.lift_frames or departure.lift_frames[0] != departure.start:
                raise table_unfold.UnsafeStart("缺少与起姿匹配的单轴抬肘预检。")
            actual = self.bus.sort_read()
            self.guard()
            monitor = None
            high = departure.targets[-1]
            if self.relaxed:
                frames = table_unfold.escape_segment(self.planner, actual)
            else:
                frames, monitor, _ = table_unfold.anchor_lift(self.planner, departure.lift_frames, actual, high)
            self.guard()
            self.validate()
            lifted = self.execute_segment(table_unfold.ESCAPE_STEP, frames, unfolding=True, escape=monitor)
            if self.relaxed and not table_unfold.elbow_lifted(self.planner, actual, lifted, goal=frames[-1]):
                lifted = self._recheck_departure(lifted)
                if not table_unfold.elbow_lifted(self.planner, actual, lifted, goal=frames[-1]):
                    raise table_unfold.UnsafeStart(
                        f"单轴抬肘未检测到有效上升位移（J3 {actual[2]} → {lifted[2]}），已停止，禁止进入高位待命或张爪。"
                    )

            self.report(table_unfold.HIGH_STEP)
            # Discard the preview suffix. The measured handover is the only start of this new search.
            path = table_unfold.plan_table_leg(self.planner, lifted, high, cancel=self.cancel)["frames"]
            self.guard()
            self.validate()
            previous = self.execute_segment(table_unfold.HIGH_STEP, path, unfolding=True)
            if self.relaxed:
                if not table_unfold.leg_moved(lifted, high, previous):
                    previous = self._recheck_departure(previous)
                    if not table_unfold.leg_moved(lifted, high, previous):
                        raise table_unfold.UnsafeStart(
                            f"高位待命段未检测到有效运动位移（{lifted[:5]} → {previous[:5]}，目标 {high[:5]}），禁止张开夹爪。"
                        )
                if table_unfold.relaxed_folded(self.planner, previous):
                    raise table_unfold.UnsafeStart("高位待命后仍处于折叠区，禁止张开夹爪。")
        self.guard()
        self.validate()
        self.planner.check(previous)
        return previous

    def _recheck_departure(self, previous: list[int]) -> list[int]:
        """A second handover sample must pass the same geometry checks as streamed feedback."""
        self.cancel.wait(0.06)
        self.guard()
        actual = self.bus.sort_read()
        self.guard()
        self.planner.check(actual)
        check_roll_sweep(self.planner.cal, previous[4], actual[4])
        self.planner._sweep(np.asarray(previous), np.asarray(actual))
        return actual

    def unfold(self, departure: table_unfold.Departure) -> None:
        """Recheck every leg against live feedback, including an approved J6-only opening."""
        previous = self.bus.sort_read()
        if not self.relaxed and previous != departure.start:
            # A different folded pose needs fresh elbow and shoulder targets.
            departure = preflight(
                self.planner, self.cfg, previous, self.scene, self.guard, board=self.latest_board,
            )
            if departure is None:
                return
        base_steps = fixed_steps(self.cfg)
        self.publish(steps=[*departure.steps, *base_steps])
        if departure.via_high:
            previous = self._via_high(departure)
            if self.relaxed:
                self.validate()
                return
            # Gravity may leave the encoder inside the ordinary fold window.
            # Revalidate the measured clearance, never request a second lift.
            if table_unfold.needs_high(self.planner, previous, departure.world):
                raise table_unfold.UnsafeStart("高位段结束后仍未脱离折叠区，未重复抬肘。")
            preflight(
                self.planner, self.cfg, previous, self.scene, self.guard,
                board=self.latest_board, allow_departure=False,
            )
            self.validate()
            return
        if departure.open_first:
            if not self.allow_folded_open:
                raise table_unfold.UnsafeStart("待命位需要先张开夹爪，请核实空爪后重新确认抓放。")
            self.allow_folded_open = False
            self.report(table_unfold.OPEN_STEP)
            self.validate()
            with departure.checking(self.planner, self.guard):
                frames = departure.opening(self.planner)
                self.guard()
                self.validate()
                previous = self.execute_segment(table_unfold.OPEN_STEP, frames)
            self.guard()
            self.validate()
            if abs(previous[5] - self.cfg["open_tick"]) > table_unfold.OPEN_TOLERANCE:
                if self.relaxed:
                    self.warn("unfold_open", f"待命位张爪略有偏差（J6 实测 {previous[5]}），继续展开")
                else:
                    raise RuntimeError(f"待命位张爪未完成，J6 实测 {previous[5]}，已停止，未抬肘。")
            # J6 may settle a few ticks short. Anchor the remaining five legs to
            # that actual aperture. Do not repeat the opening on a failed check.
            departure = preflight(
                self.planner, self.cfg, previous, self.scene, self.guard, board=self.latest_board,
            )
            if departure is None or departure.open_first or departure.via_high:
                if self.relaxed and departure is None:
                    self.planner.check(previous)
                    return
                raise RuntimeError("张爪后起姿已变化，未抬肘，请重新预检。")
        anchor = previous
        for i, target in enumerate(departure.targets):
            step = table_unfold.STEPS[i]
            self.report(step)
            self.validate()
            with departure.checking(self.planner, self.guard):
                self.planner.step = step
                start = previous if i == 0 else self.bus.sort_read()
                # Anchor stationary joints to the latest sample before any write.
                # Encoder jitter must not turn the elbow probe into a six-axis jog.
                target = table_unfold.anchored_target(step, start, [*target[:5], anchor[5]])
                frames = table_unfold.segment(self.planner, start, target)
                self.guard()
                self.validate()
                previous = self.execute_segment(step, frames, unfolding=True)
                if i == 0 and self.planner.tcp(previous)[2] <= self.planner.tcp(start)[2]:
                    if self.relaxed:
                        self.warn("unfold_lift", "抬肘高度变化较小，继续展开")
                    else:
                        raise RuntimeError("抬肘高度不足，未启动肩部或底座。")
        self.planner.check(previous)
        if not self.fast:
            self.tray_frame(over_pick=previous)
        self.verify_opening_end(previous)

    def verify_opening_end(self, previous: list[int]) -> None:
        """Preflight the ordinary route again from the measured upright pose."""
        preflight(
            self.planner, self.cfg, previous, self.scene, self.guard, board=self.latest_board, allow_departure=False,
        )
        if not self.fast:
            self.tray_frame(over_pick=previous)
        self.validate()

    def _review_target(self) -> None:
        # Only local changes before any writes can defer this target. Camera,
        # board registration and control failures must reach the round owner.
        try:
            frame, scene = self.front_frame(before_pick=True)
        except NeighborChanged as exc:
            raise Unavailable(str(exc)) from exc
        self.publish(image=encode(frame), scene=scene)
        try:
            warnings: list[str] = []
            check_scene(scene, self.reviewed, cfg=self.cfg, warnings=warnings)
            grasp_angles.recheck(self.planner, scene["stone"], warnings=warnings)
            for msg in warnings:
                self.warn("review_target", msg)
            if self.fixed:
                self.check_occupancy(scene)
                # Keep the registered image of this verified target only. A
                # retry replaces it, and it never crosses a cycle boundary.
                self._source_view = frame
            if self.servo_enabled:
                # The optical observation and the offset applied to the motion
                # target must stay separate across successive reviews. Retain
                # explicit physical obstacles even when the tool occludes one.
                old_obstacles = [
                    o for o in self.reviewed["items"] if o.get("obstacle") or o.get("color") == "obstacle"
                ]
                for obstacle in old_obstacles:
                    if obstacle not in scene["items"]:
                        scene["items"].append(deepcopy(obstacle))
                self.reviewed = deepcopy(scene)
                self.scene = grasp_angles.planned_scene(deepcopy(scene), self.planner.grasp_plan)
                self.publish(scene=deepcopy(scene), board=self.latest_board)
        except ValueError as exc:
            raise Unavailable(str(exc)) from exc

    def _review_path(self, start, board):
        try:
            return preflight(self.planner, self.cfg, start, self.scene, self.guard, board=board)
        except table_unfold.UnsafeStart:
            raise
        except ValueError as exc:
            raise Unavailable(str(exc)) from exc

    def _ensure_release_pose(self, place: list[int]) -> list[int]:
        """Verify measured release TCP is inside bowl/drop bounds before opening; attempt 1 recovery if off."""
        tray = destination(self.scene)
        tx, ty = tray["xy"]
        grasp_z = self.scene["stone"].get("grasp_z_mm", self.cfg["pick_z"])
        release_z = route(self.cfg, self.scene["stone"]["xy"], tray["xy"], grasp_z=grasp_z)["下降至释放高度"][0][2]
        if self.table and r1_tray.enabled(self.table):
            spec = r1_tray.resolve_tray(self.table, xy=tray["xy"], require_confirmed=True)
            max_xy_err = max(spec.inner_radius_mm - 5.0, 22.0)
        else:
            max_xy_err = max(DROP_RADIUS_MM - 5.0, 22.0)
        max_z = release_z + 25.0

        def _err(pose: list[int]) -> tuple[float, float]:
            tcp = self.planner.tcp(pose)
            return math.hypot(tcp[0] - tx, tcp[1] - ty), tcp[2]

        radial, rz = _err(place)
        if radial <= max_xy_err and rz <= max_z:
            return place
        # Re-read once before triggering recovery.
        self._control()
        place = self.bus.sort_read()
        self.planner.check(place)
        radial, rz = _err(place)
        if radial <= max_xy_err and rz <= max_z:
            return place
        self.warn(
            "release_replan",
            f"松爪前实测位置偏离落点（横向 {radial:.1f} mm，高度 {rz:.1f} mm），正在尝试单次自动修正",
        )
        # Attempt at most 1 corrective transfer/descent from live pose.
        if radial > max_xy_err:
            if rz < self.cfg["transit_z"] - 15.0:
                cur_tcp = self.planner.tcp(place)
                lift_frames = self.planner.segment(
                    place, [cur_tcp[0], cur_tcp[1], self.cfg["transit_z"]], self.cfg["close_tick"],
                    vertical=True, step="提起核验", replan=True,
                )
                self.execute_segment("提起核验", lift_frames, [cur_tcp[0], cur_tcp[1], self.cfg["transit_z"]])
            self.move("搬运至 B 点")
        place = self.move("下降至释放高度")
        radial, rz = _err(place)
        if radial > max_xy_err or rz > max_z:
            self.publish(possible_load=True)
            raise MotionStallError(
                f"松爪前实测位置仍偏离目标盘（横向 {radial:.1f} mm / 允许 {max_xy_err:.1f} mm，高度 {rz:.1f} mm / 目标 {release_z:.1f} mm），已保持持物停止，未松爪。"
            )
        return place

    def run(self, start: list) -> None:
        """Revalidate the reviewed scene and verify the visible result after retreat."""
        try:
            self._run(start)
        except Exception as exc:
            if self.capture is not None:
                other = "wrist" if self._last_camera == "front" else "front"
                for camera in (self._last_camera, other):
                    self._capture("failure", camera, str(exc))
            raise
        self._capture("after_pick", "front")

    def _run(self, start: list) -> None:
        def _initial_observe() -> None:
            if self.fixed and self.table.get("board_model") == "u_r1":
                # The parked wrist faces the room. Only an exposure taken over
                # the stone in align() can validate the pickup lighting profile.
                self.guard()
                self._last_camera = "wrist"
                raw = fresh(self.wrist, cancel=self.cancel)
                table_vision._check_frame(raw)
                self.latest_wrist_raw = raw
                if np.all(raw == raw[0, 0]):
                    if self.relaxed:
                        self.warn("wrist_signal", "夹爪摄像头初始画面异常（纯色），继续执行")
                    else:
                        raise RuntimeError("夹爪摄像头画面为纯色，请检查视频信号。")
                self.guard()
            elif self.fixed:
                self.wrist_frame()
            elif self.capture is not None:
                self.latest_wrist_raw = fresh(self.wrist, cancel=self.cancel)
                self._last_camera = "wrist"
            else:
                fresh(self.wrist, cancel=self.cancel)
            if not self.fast:
                if self.capture is not None:
                    self._remember_front(fresh(self.front, cancel=self.cancel))
                else:
                    fresh(self.front, cancel=self.cancel)
            for _ in range(1 if self.fast else 2):
                self.guard()
                self._review_target()

        self._run_at_rest("抓取前复核", _initial_observe)
        actual = self.bus.sort_read()
        if self.table:
            self.record_motion(MotionFeedback("起姿复核", start, relaxed=self.relaxed).report(start, actual))
        elif max(abs(x - y) for x, y in zip(actual, start, strict=True)) > 18:
            if self.relaxed:
                self.warn("start_shift", "起姿与预检略有偏差，沿用最新实测起姿继续")
            else:
                raise RuntimeError("起姿已改变，请重新规划。")
        slots = self.scene.get("occupied_slots", [])
        departure = self._run_at_rest(
            "抓取前复核", lambda: self._review_path(actual, self.latest_board if self.table else self.board),
        )
        if self.table:
            if not self.fast:
                self._run_at_rest("抓取前复核", self._review_target)
            latest = self.bus.sort_read()
            if (self.servo_enabled and not self.fast) or latest != actual or slots != self.scene.get("occupied_slots", []):
                departure = self._run_at_rest("抓取前复核", lambda: self._review_path(latest, self.latest_board))
        self._run_at_rest("抓取前复核", self.guard)
        self.validate()
        # Keep the unobstructed frame before motion. For folded R1 starts
        # the first unobstructed capture is the mandatory post-open rescan.
        if not self.servo_enabled or not departure:
            self._capture("before_pick", "front")
        self.publish(phase="running")
        if departure:
            self.unfold(departure)
        raised, original = self.pick()
        transport = "搬运至 B 点" if self.fixed else "搬运至同色盘"
        if self.fast:
            self._run_at_rest(
                transport,
                lambda: preflight(
                    self.planner, self.cfg, raised, self.scene, self.guard, transport, board=self.latest_board,
                ),
            )
            arrival = self.move(transport)
            self.planner.check_release_target(self.planner.tcp(arrival)[:2], self.scene)
            self._flush_planner_warnings()
            self._run_at_rest(
                "下降至释放高度",
                lambda: preflight(
                    self.planner, self.cfg, arrival, self.scene, self.guard, "下降至释放高度",
                    board=self.latest_board,
                ),
            )
            place = self.move("下降至释放高度")
            place = self._ensure_release_pose(place)
            place_tcp = self.planner.tcp(place)
            self.planner.check_release_target(place_tcp[:2], self.scene, release_z=place_tcp[2])
            self._flush_planner_warnings()
            self.move("松爪")
            self._released_at = time.perf_counter()
            try:
                self.verify_fixed_delivery(original)
            except (
                ClearanceError,
                MotionStallError,
                GripCloseInterruptedError,
                CameraRecoveryFailedError,
                table_unfold.UnsafeStart,
                sort_camera.CameraGap,
            ):
                raise
            except (ValueError, RuntimeError, cv2.error) as exc:
                if self._is_hard_fault(exc):
                    raise
                raise RuntimeError(f"已松爪，{exc} 请人工复核夹爪与落点。") from exc
            return
        before = self._run_at_rest("提起核验", lambda: self.tray_frame(update=True, over_pick=raised))
        self._run_at_rest(
            transport,
            lambda: preflight(
                self.planner, self.cfg, raised, self.scene, self.guard, transport,
                board=self.latest_board if self.fixed else None,
            ),
        )
        if self.fixed:
            before = self._run_at_rest("提起核验", lambda: self.tray_frame(update=True, over_pick=raised))
        arrival = self.move(transport)
        if self.fixed:
            self.planner.check_release_target(self.planner.tcp(arrival)[:2], self.scene)
            self.verify_hold()
            self._run_at_rest(
                "释放前缓降",
                lambda: preflight(
                    self.planner, self.cfg, arrival, self.scene, self.guard, "释放前缓降", board=self.latest_board,
                ),
            )
        elif self.table:
            self.align_loaded()
        else:
            self.verify_hold()
        observed = self._run_at_rest("带载复核", self.tray_frame)
        if not vision.source_empty(observed, self.runtime_cfg, self.color, original, before=self._source_view):
            if self.relaxed:
                self.warn("source_not_empty", "原位仍检测到目标颜色（疑似未夹起或阴影），继续完成投放")
            else:
                raise RuntimeError("原位仍有目标颜色，无法确认玉石已取走。")
        if self.fixed:
            partial = self.move("释放前缓降")
            self.planner.check_release_target(self.planner.tcp(partial)[:2], self.scene)
            self._flush_planner_warnings()
            self.verify_hold()
            self._run_at_rest("释放前缓降", self.tray_frame)
        place = self.move("下降至释放高度")
        self._run_at_rest("松爪前复核", self.tray_frame)
        if self.table:
            place_tcp = self.planner.tcp(place)
            self.planner.check_release_target(place_tcp[:2], self.scene, release_z=place_tcp[2])
            self._flush_planner_warnings()
        else:
            tray = destination(self.scene)
            offset = math.dist(self.planner.tcp(place)[:2], tray["xy"])
            if offset + original["radius_mm"] + 5 >= tray["radius_mm"]:
                if self.relaxed:
                    self.warn("release_offset", "落点偏离盘内中心区，继续松爪")
                else:
                    raise RuntimeError("落点偏离盘内安全区，已停止松爪。")
        self.move("松爪")
        self._released_at = time.perf_counter()
        if self.table:
            try:
                if self.fixed:
                    self.verify_fixed_delivery(original)
                else:
                    self.move("垂直撤离")
                    self.verify_delivery(before, original)
            except (
                ClearanceError,
                MotionStallError,
                GripCloseInterruptedError,
                CameraRecoveryFailedError,
                table_unfold.UnsafeStart,
                sort_camera.CameraGap,
            ):
                raise
            except (ValueError, RuntimeError, cv2.error) as exc:
                if self._is_hard_fault(exc):
                    raise
                raise RuntimeError(f"已松爪，{exc} 请人工复核夹爪与落点。") from exc
            return
        self.move("垂直撤离")
        self.report("复核落点")
        for _ in range(2):
            after = self.tray_frame()
            if not drop_change(before, after, tray, original):
                if self.relaxed:
                    self.warn("post_release_drop", "盘内视觉变化不明确，继续执行")
                    break
                raise RuntimeError("已松爪，盘内变化不够明确，请人工复核落点。")
        self.guard()
