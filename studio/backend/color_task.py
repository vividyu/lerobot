"""Single-object pick and place. All feedback is acquired after the preceding motion."""

from __future__ import annotations

import base64
import math
import threading
import time
from collections.abc import Callable
from copy import deepcopy
from typing import Any

import cv2
import numpy as np

from . import color_vision as vision, fixed_vision, table_evidence, table_vision
from .bus_manager import NexArmBusManager, ticks_to_urdf_joints
from .color_planner import ColorPlanner
from .table_geometry import DROP_RADIUS_MM, destination
from .table_release import measure_release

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
    *STEPS[:5], "合爪前预检", *STEPS[5:7], "搬运至 B 点", STEPS[8], "松爪前复核",
    *STEPS[9:11], "确认脱爪", "移出落点", STEPS[11],
]


def check_neighbors(reference: dict, measured: dict) -> None:
    """A path checked with one set of stationary obstacles cannot be replayed with another."""

    def others(scene):
        return [item for item in scene["items"] if item["color"] != reference["stone"]["color"]]

    unmatched = others(measured)
    for before in others(reference):
        match = next(
            (
                obj
                for obj in unmatched
                if obj["kind"] == before["kind"]
                and obj["color"] == before["color"]
                and math.dist(obj["xy"], before["xy"]) <= 2
                and abs(obj["outer_radius_mm"] - before["outer_radius_mm"]) <= 2
            ),
            None,
        )
        if match is None:
            raise ValueError("邻近物体位置、尺寸或遮挡已变化，已停止。")
        unmatched.remove(match)
    if unmatched:
        raise ValueError("检测到新增物体，请清理工作区后重新识别。")


def encode(frame: np.ndarray) -> str:
    """Encode a captured image as a JPEG data URL."""
    ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 86])
    if not ok:
        raise RuntimeError("相机图像编码失败")
    return "data:image/jpeg;base64," + base64.b64encode(jpg).decode("ascii")


def fresh(camera: Any) -> np.ndarray:
    """Require a new exposure at the calibrated resolution."""
    after = time.perf_counter()
    stamp, frame = camera.next_frame(after)
    if stamp <= after or not 0 <= time.perf_counter() - stamp < 0.4 or frame.shape != (480, 640, 3):
        raise RuntimeError("摄像头画面过期或尺寸错误，请核对双路 640 × 480 标定。")
    return frame


def check_scene(scene: dict, reference: dict | None = None) -> None:
    """Check target uniqueness, physical room and agreement with a previous scan."""
    stone, tray = scene["stone"], destination(scene)
    fixed = scene.get("destination") is not None
    if scene["reason"] or not stone or not tray:
        raise ValueError(scene["reason"] or ("请核对玉石和 B 点。" if fixed else "未找到唯一的同色玉石和盘子。"))
    if fixed and (scene.get("tray") is not None or tray.get("kind") != "fixed"):
        raise ValueError("指定 B 点与盘子检测冲突。")
    if not fixed and tray["radius_mm"] < stone["radius_mm"] + 12:
        raise ValueError("盘内可用半径不足，请换用更大的盘子。")
    for item in scene["items"]:
        if (
            item["kind"] == "stone"
            and item["uv"] != stone["uv"]
            and math.dist(item["xy"], stone["xy"]) < 45 + item["radius_mm"]
        ):
            raise ValueError("玉石间距不足，请分开摆放，给两指留出空间。")
    if reference:
        if fixed != bool(reference.get("destination")) or (fixed and destination(reference)["xy"] != tray["xy"]):
            raise ValueError("指定 B 点已变化，请重新识别。")
        checks = (("stone", "玉石"),) if fixed else (("tray", "盘子"), ("stone", "玉石"))
        for key, label in checks:
            a, b = scene[key], reference[key]
            if math.dist(a["xy"], b["xy"]) > 4 or abs(a["radius_mm"] - b["radius_mm"]) > 4:
                raise ValueError(f"{label}位置或尺寸已改变，请重新识别。")


def route(cfg: dict, pick: list, place: list) -> dict[str, tuple]:
    """Build ordered TCP waypoints and gripper setpoints for one transfer."""
    opened, closed = cfg["open_tick"], cfg["close_tick"]
    fixed = (cfg.get("table") or {}).get("fixed_drop")
    high, z = cfg["transit_z"], cfg["pick_z"]
    stages = {
        "张开夹爪": (None, opened, False),
        "接近玉石": ([*pick, high], opened, False),
        "移至预抓高度": ([*pick, z + cfg["hover_mm"]], opened, True),
        "下降抓取": ([*pick, z], opened, True),
        "合爪": (None, closed, False),
        "提起核验": ([*pick, high], closed, True),
        "搬运至 B 点" if fixed else "搬运至同色盘": ([*place, high], closed, False),
        "下降至释放高度": ([*place, cfg["place_z"]], closed, True),
        "松爪": (None, opened, False),
        "垂直撤离": ([*place, high], opened, True),
    }
    if cfg.get("table"):
        # Retrace part of the transport line at transit height, now with open jaws.
        # Include this swept path in the map, the initial plan and every replan.
        direction = np.subtract(pick, place)
        length = math.hypot(*direction)
        if length < 1:
            raise ValueError("取放点过近，无法规划移出盘面的路径。")
        offset = (DROP_RADIUS_MM if fixed else cfg["table"]["tray_radius_mm"]) + 70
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
) -> None:
    """Check the entire remaining route before committing to a new pick or drop point."""
    pick, tray = scene["stone"]["xy"], destination(scene)
    if cfg.get("table"):
        planner.set_scene(scene)
        planner.check_release_target(release_xy or tray["xy"], scene)
    planner.validate_scene(pick, tray["xy"], tray["outer_radius_mm"])
    stages = route(cfg, pick, release_xy or tray["xy"])
    current = start
    for step in list(stages)[list(stages).index(first) :]:
        guard()
        xyz, grip, straight = stages[step]
        try:
            current = planner.segment(current, xyz, grip, vertical=straight)[-1]
            if step in ("移出盘面", "移出落点") and board is not None:
                table_evidence.require_clear_view(planner.tcp(current), board, cfg["table"], tray)
        except ValueError as exc:
            raise ValueError(f"{step} · {exc}") from exc
    guard()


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
    ):
        """Keep the reviewed scene separate from later observed poses."""
        self.bus, self.planner, self.cfg = bus, planner, cfg
        self.scene, self.color = scene, color
        self.cancel, self.publish, self.validate = cancel, publish, validate
        self.front, self.wrist = front, wrist
        self.corrections: list[list[float]] = []
        self.table = cfg.get("table")
        self.fixed = (self.table or {}).get("fixed_drop")
        self.board = board
        self.reviewed = deepcopy(scene)
        self.release_xy = None
        self.drop_steps: list[list[float]] = []
        self.runtime_cfg = cfg

    def front_frame(self):
        """Register the latest overhead image and check stationary neighbours."""
        raw = fresh(self.front)
        if not self.table:
            return raw, vision.scan(raw, self.cfg, self.color)
        image, cfg, board, quality = table_vision.prepare_front(raw, self.cfg, self.board)
        self.runtime_cfg = cfg
        self.latest_raw, self.latest_board = raw, board
        result = vision.scan(image, cfg, self.color)
        mask = vision.target_pixels(image, self.color, cfg)
        self.publish(
            board=board,
            quality=quality,
            raw_image=encode(raw),
            image=encode(image),
            scene=result,
            mask_image=encode(mask.astype("uint8") * 255),
        )
        check_neighbors(self.reviewed, result)
        return image, result

    def wrist_frame(self, context="wrist_pick", *, released=False):
        """Sample the wrist using the profile for the current phase."""
        image = fresh(self.wrist)
        if self.table:
            # Keep the last measured release alignment available for review.
            reset = {} if released else {"alignment": None}
            try:
                image, quality = table_vision.prepare_wrist(image, self.cfg, context)
            except ValueError:
                self.publish(wrist_quality=None, wrist_image=encode(image), **reset)
                raise
            self.publish(wrist_quality=quality, wrist_image=encode(image), **reset)
        return image

    def guard(self) -> None:
        """Abort on cancellation, loss of control or a stalled camera."""
        if self.cancel.is_set() or not self.bus.pick_valid(self.cancel):
            raise RuntimeError("分拣已停止或电脑控制已失效。")
        for camera in (self.front, self.wrist):
            if camera.stopped.is_set() or time.perf_counter() - camera.timestamp > 0.65:
                raise RuntimeError("双摄画面已中断，停止分拣。")

    def report(self, step: str, **data) -> None:
        """Publish a step only while the cycle still owns the arm."""
        self.guard()
        self.publish(step=step, message=step, **data)

    def feedback(self, target: list, actual: list) -> None:
        """Check measured geometry and tracking error during a segment."""
        self.planner.check(actual)
        if max(abs(a - b) for a, b in zip(target[:5], actual[:5], strict=True)) > 110:
            raise RuntimeError("机械臂未跟上分拣轨迹，请检查路径和关节受阻情况。")

    def move(self, step: str, correction: list | None = None) -> list[int]:
        """Validate the segment against current feedback and verify its endpoint."""
        before = {"合爪": "合爪前预检", "松爪": "松爪前复核"}
        self.report(before.get(step, step) if self.table else step)
        self.validate()
        p = self.scene["stone"]["xy"]
        t = self.release_xy or destination(self.scene)["xy"]
        if correction is not None:
            if step not in ("夹爪视觉纠偏", "带载视觉纠偏"):
                raise RuntimeError("纠偏阶段不匹配。")
            grip = self.cfg["close_tick" if step == "带载视觉纠偏" else "open_tick"]
            xyz, straight = correction, True
        else:
            xyz, grip, straight = route(self.cfg, p, t)[step]
        start = self.bus.sort_read()
        if self.table and step == "合爪":
            # Decide whether the actual pickup can be lifted before taking the load.
            measured = self.planner.measured_pick(start, self.scene)
            preflight(self.planner, self.cfg, start, measured, self.guard, "合爪", board=self.latest_board)
            now = self.bus.sort_read()
            self.planner.check(now)
            if (
                math.dist(self.planner.tcp(start), self.planner.tcp(now)) > 2
                or max(abs(i - j) for i, j in zip(start, now, strict=True)) > 5
            ):
                raise RuntimeError("合爪前预检期间夹爪移动，请重新定位。")
            self.scene = measured
            self.report(step)
        frames = self.planner.segment(start, xyz, grip, vertical=straight)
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
            frames = self.planner.segment(start, xyz, grip, vertical=straight)
        if self.table and step == "松爪":
            # Final observation must follow all planning, and precede the first release command.
            self.final_release_check(start)
        self.guard()
        self.validate()
        self.bus.sort_segment(frames, self.guard, self.feedback)
        self.cancel.wait(0.18)
        self.guard()
        actual = self.bus.sort_read()
        self.feedback(frames[-1], actual)
        if xyz is not None:
            pos = self.planner.tcp(actual)
            if abs(pos[2] - xyz[2]) > 9 or math.dist(pos[:2], xyz[:2]) > 16:
                raise RuntimeError(f"{step}未到达预期范围，请检查载荷和关节。")
        if grip == self.cfg["open_tick"] and abs(actual[5] - grip) > 65:
            raise RuntimeError("夹爪未打开至标定开度。")
        if grip == self.cfg["close_tick"] and actual[5] <= self.cfg["open_tick"] + 15:
            raise RuntimeError("夹爪未有效合拢，请检查夹持情况。")
        return actual

    def align(self, actual: list) -> None:
        """Correct the empty gripper using the pre-grasp plane."""
        name = "夹爪视觉纠偏"
        pick = self.scene["stone"]["xy"]
        origin = pick.copy()
        last = math.inf
        while True:
            self.report(name)
            yaw = math.degrees(ticks_to_urdf_joints(actual, self.bus.get_calibration())["joint1"])
            image = self.wrist_frame()
            self.report(name, wrist_image=encode(image))
            delta = vision.correction(image, self.cfg, self.color, yaw)["delta"]
            error = math.hypot(*delta)
            if error <= 2.0:
                confirm = self.wrist_frame()
                residual = vision.correction(confirm, self.cfg, self.color, yaw)["delta"]
                if math.hypot(*residual) > 2.0:
                    raise RuntimeError("连续两帧未对准玉石，已停止下降。")
                self.report(name, wrist_image=encode(confirm))
                return
            if not math.isfinite(error) or error > 18 or len(self.corrections) >= 4 or error > last + 1:
                raise RuntimeError("夹爪视觉纠偏超限或未收敛，请检查手眼标定和目标位置。")
            last = error
            d = [round(v * min(0.85, 8 / error), 2) for v in delta]
            candidate = [x + dx for x, dx in zip(pick, d, strict=True)]
            if math.dist(candidate, origin) > 18:
                raise RuntimeError("累计纠偏超出范围，请重新标定。")
            goal = destination(self.scene)
            self.planner.validate_scene(candidate, goal["xy"], goal["outer_radius_mm"])
            pick[:] = candidate
            check_scene(self.scene)
            self.corrections.append(d)
            self.report(name, corrections=list(self.corrections))
            actual = self.move(name, [*pick, self.cfg["pick_z"] + self.cfg["hover_mm"]])

    def verify_hold(self) -> None:
        """Require two consecutive positive observations after lifting."""
        for _ in range(2):
            self.guard()
            frame = self.wrist_frame("wrist_place")
            self.publish(wrist_image=encode(frame))
            if not vision.holding(frame, self.cfg, self.color):
                raise RuntimeError("夹爪画面未确认夹住目标，已停止。请检查夹持情况。")

    def fixed_frame(self, frame, scene, *, update, over_pick):
        """Check the unobstructed destination before transport, and the source after leaving it."""
        if not scene.get("destination") or destination(scene)["xy"] != self.fixed["xy"]:
            raise RuntimeError("B 点与预检不一致。")
        original = self.reviewed["stone"]
        if over_pick is not None:
            fixed_vision.require_empty(frame, self.runtime_cfg)
            table_evidence.check_pick_view(
                scene, original, self.planner.tcp(over_pick), self.latest_board, self.table, lifted=update
            )
            if not update and scene["stone"] is not None:
                check_scene(scene, self.reviewed)
        elif not scene.get("stone_missing") or not vision.source_empty(
            frame, self.runtime_cfg, self.color, original
        ):
            raise RuntimeError("A 点仍有目标或视线受阻，请检查夹持状态。")
        return frame

    def tray_frame(self, *, update: bool = False, over_pick: list | None = None) -> np.ndarray:
        """Require a matching plate within the permitted drift."""
        frame, scene = self.front_frame()
        self.publish(image=encode(frame), scene=scene)
        if self.fixed:
            return self.fixed_frame(frame, scene, update=update, over_pick=over_pick)
        tray, ref = scene["tray"], self.scene["tray"]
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
                table_evidence.check_pick_view(
                    scene, self.reviewed["stone"], self.planner.tcp(over_pick),
                    self.latest_board, self.table, lifted=update,
                )
                if not update and scene["stone"] is not None:
                    check_scene(scene, self.reviewed)
            elif update or self.release_xy is not None:
                if others or not scene.get("stone_missing"):
                    raise RuntimeError("提起后取料区仍有同色原石或轮廓不清，已停止。")
            else:
                check_scene(scene, self.reviewed)
        if update or self.table:
            self.scene["tray"] = tray
            check_scene(self.scene)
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

    def align_loaded(self):
        """Correct at travel height while keeping the jaws closed."""
        spec = self.table["release"]
        last = math.inf
        ref = self.scene["tray"]["xy"].copy()
        self.release_xy = ref.copy()
        while True:
            self.report("带载视觉纠偏")
            self.tray_frame()
            actual = self.bus.sort_read()
            obs = self.measure("hover", actual)
            error = obs["error_mm"]
            # Leave room for tick quantisation and lateral drift during descent.
            if error <= spec["tolerance_mm"] * 0.55 or (
                spec["max_steps"] == 0 and error <= spec["tolerance_mm"]
            ):
                break
            if error > spec["max_total_mm"] or error >= last or len(self.drop_steps) >= spec["max_steps"]:
                raise RuntimeError("带载定位超限或未收敛，已停止，保持夹持。")
            last = error
            d = [float(v * min(0.85, spec["max_step_mm"] / error)) for v in obs["delta"]]
            xy = [x + dx for x, dx in zip(self.planner.tcp(actual)[:2], d, strict=True)]
            if (
                math.dist(xy, ref) > spec["max_total_mm"]
                or sum(math.hypot(*x) for x in self.drop_steps) + math.hypot(*d) > spec["max_total_mm"] + 1e-8
            ):
                raise RuntimeError("带载累计纠偏超限，已停止。")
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

    def final_release_check(self, start):
        """Require two aligned observations and a stable pose before opening."""
        self.report("松爪前复核")
        spec = self.table["release"]
        for i in range(2):
            self.tray_frame()
            self.planner.check_release_target(self.planner.tcp(start)[:2], self.scene)
            if i == 0:
                preflight(
                    self.planner, self.cfg, start, self.scene, self.guard, "松爪",
                    release_xy=self.release_xy, board=self.latest_board,
                )
            if self.fixed:
                image = self.wrist_frame("wrist_place")
                if not vision.holding(image, self.cfg, self.color):
                    raise RuntimeError("B 点松爪前未确认持物，请检查夹爪。")
            else:
                result = self.measure("lower", start)
                if result["error_mm"] > spec["tolerance_mm"] or result["margin_mm"] <= 0:
                    raise RuntimeError("预计落点偏离盘心或余量不足，已禁止松爪。")
        if max(abs(i - j) for i, j in zip(start, self.bus.sort_read(), strict=True)) > 5:
            raise RuntimeError("复核时夹爪位置变化，请检查夹持情况。")
        self.report("松爪")

    def verify_delivery(self, before: np.ndarray, original: dict) -> None:
        """After opening, verify detachment, clear the tray and check two unobstructed frames."""
        proof = {"empty_frames": 0, "cleared": False, "tray_frames": 0}
        self.report("确认脱爪", verification=proof.copy())
        for i in range(2):
            self.guard()
            self.validate()
            image = self.wrist_frame("wrist_place", released=True)
            table_evidence.require_empty_jaws(image, self.cfg, self.color)
            proof["empty_frames"] = i + 1
            self.report("确认脱爪", verification=proof.copy())

        self.move("移出落点" if self.fixed else "移出盘面")
        self.report("复核落点")
        last = None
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
            if self.fixed:
                center = fixed_vision.landed_center(before, after, self.runtime_cfg, original)
                proof["landed_xy"] = [round(float(x), 2) for x in center]
            else:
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
        self.validate()

    def run(self, start: list) -> None:
        # Prime both camera readers before the first write. Check the target twice
        # against the reviewed scene, independently of browser polling.
        """Revalidate the reviewed scene and verify the visible result after retreat."""
        fresh(self.wrist)
        fresh(self.front)
        for _ in range(2):
            self.guard()
            frame, scene = self.front_frame()
            self.publish(image=encode(frame), scene=scene)
            check_scene(scene, self.scene)
            if self.fixed:
                fixed_vision.require_empty(frame, self.runtime_cfg)
        actual = self.bus.sort_read()
        if max(abs(x - y) for x, y in zip(actual, start, strict=True)) > 18:
            raise RuntimeError("起姿已改变，请重新规划。")
        original = deepcopy(self.scene["stone"])
        preflight(self.planner, self.cfg, actual, self.scene, self.guard, board=self.board)
        if self.table:
            frame, review = self.front_frame()
            check_scene(review, self.reviewed)
            if self.fixed:
                fixed_vision.require_empty(frame, self.runtime_cfg)
        self.move("张开夹爪")
        self.move("接近玉石")
        hover = self.move("移至预抓高度")
        if self.table:
            self.tray_frame(over_pick=hover)
        self.align(hover)
        preflight(self.planner, self.cfg, self.bus.sort_read(), self.scene, self.guard, "下降抓取")
        aligned = self.planner.tcp(self.bus.sort_read())
        lowered = self.planner.tcp(self.move("下降抓取"))
        if math.dist(aligned[:2], lowered[:2]) > min(6, original["radius_mm"] * 0.65):
            raise RuntimeError("下降时夹爪横向偏移，请核对实际抓取高度和夹爪方向。")
        self.move("合爪")
        raised = self.move("提起核验")
        self.verify_hold()
        before = self.tray_frame(update=True, over_pick=raised)
        transport = "搬运至 B 点" if self.fixed else "搬运至同色盘"
        preflight(
            self.planner, self.cfg, raised, self.scene, self.guard, transport,
            board=self.latest_board if self.fixed else None,
        )
        if self.fixed:
            before = self.tray_frame(update=True, over_pick=raised)
        arrival = self.move(transport)
        if self.fixed:
            self.planner.check_release_target(self.planner.tcp(arrival)[:2], self.scene)
            self.verify_hold()
            preflight(self.planner, self.cfg, arrival, self.scene, self.guard, "下降至释放高度", board=self.latest_board)
        elif self.table:
            self.align_loaded()
        else:
            self.verify_hold()
        observed = self.tray_frame()
        if not vision.source_empty(observed, self.runtime_cfg, self.color, original):
            raise RuntimeError("原位仍有目标颜色，无法确认玉石已取走。")
        place = self.move("下降至释放高度")
        self.tray_frame()
        tray = destination(self.scene)
        offset = math.dist(self.planner.tcp(place)[:2], tray["xy"])
        if offset + original["radius_mm"] + 5 >= tray["radius_mm"]:
            raise RuntimeError("已偏离 B 点，禁止松爪。" if self.fixed else "落点偏离盘内安全区，已停止松爪。")
        self.move("松爪")
        if self.table:
            try:
                self.move("垂直撤离")
                self.verify_delivery(before, original)
            except (ValueError, RuntimeError, cv2.error) as exc:
                raise RuntimeError(f"已松爪，{exc} 请人工复核夹爪与落点。") from exc
            return
        self.move("垂直撤离")
        self.report("复核落点")
        for _ in range(2):
            after = self.tray_frame()
            if not drop_change(before, after, tray, original):
                raise RuntimeError("已松爪，盘内变化不够明确，请人工复核落点。")
        self.guard()
