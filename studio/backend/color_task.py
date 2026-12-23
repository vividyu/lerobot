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

from . import color_vision as vision
from .bus_manager import NexArmBusManager, ticks_to_urdf_joints
from .color_planner import ColorPlanner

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


def encode(frame: np.ndarray) -> str:
    ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 86])
    if not ok:
        raise RuntimeError("相机图像编码失败")
    return "data:image/jpeg;base64," + base64.b64encode(jpg).decode("ascii")


def fresh(camera: Any) -> np.ndarray:
    after = time.perf_counter()
    stamp, frame = camera.next_frame(after)
    if stamp <= after or not 0 <= time.perf_counter() - stamp < 0.4 or frame.shape != (480, 640, 3):
        raise RuntimeError("摄像头画面过期或尺寸错误，请核对双路 640 × 480 标定。")
    return frame


def check_scene(scene: dict, reference: dict | None = None) -> None:
    stone, tray = scene["stone"], scene["tray"]
    if scene["reason"] or not stone or not tray:
        raise ValueError(scene["reason"] or "未找到唯一的同色玉石和盘子。")
    if tray["radius_mm"] < stone["radius_mm"] + 12:
        raise ValueError("盘内可用半径不足，请换用更大的盘子。")
    for item in scene["items"]:
        if item["kind"] == "stone" and item["uv"] != stone["uv"]:
            if math.dist(item["xy"], stone["xy"]) < 45 + item["radius_mm"]:
                raise ValueError("玉石间距不足，请分开摆放，给两指留出空间。")
    if reference:
        for key, label in (("tray", "盘子"), ("stone", "玉石")):
            a, b = scene[key], reference[key]
            if math.dist(a["xy"], b["xy"]) > 4 or abs(a["radius_mm"] - b["radius_mm"]) > 4:
                raise ValueError(f"{label}位置或尺寸已改变，请重新识别。")


def route(cfg: dict, pick: list, place: list) -> dict[str, tuple]:
    opened, closed = cfg["open_tick"], cfg["close_tick"]
    high, z = cfg["transit_z"], cfg["pick_z"]
    return {
        "张开夹爪": (None, opened, False),
        "接近玉石": ([*pick, high], opened, False),
        "移至预抓高度": ([*pick, z + cfg["hover_mm"]], opened, True),
        "下降抓取": ([*pick, z], opened, True),
        "合爪": (None, closed, False),
        "提起核验": ([*pick, high], closed, True),
        "搬运至同色盘": ([*place, high], closed, False),
        "下降至释放高度": ([*place, cfg["place_z"]], closed, True),
        "松爪": (None, opened, False),
        "垂直撤离": ([*place, high], opened, True),
    }


def preflight(
    planner: ColorPlanner, cfg: dict, start: list, scene: dict, guard: Callable, first: str = "张开夹爪"
) -> None:
    """Check the entire remaining route before committing to a new pick or drop point."""
    pick, tray = scene["stone"]["xy"], scene["tray"]
    planner.validate_scene(pick, tray["xy"], tray["outer_radius_mm"])
    stages = route(cfg, pick, tray["xy"])
    current = start
    for step in list(stages)[list(stages).index(first) :]:
        guard()
        xyz, grip, straight = stages[step]
        current = planner.segment(current, xyz, grip, vertical=straight)[-1]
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
    ):
        self.bus, self.planner, self.cfg = bus, planner, cfg
        self.scene, self.color = scene, color
        self.cancel, self.publish, self.validate = cancel, publish, validate
        self.front, self.wrist = front, wrist
        self.corrections: list[list[float]] = []

    def guard(self) -> None:
        if self.cancel.is_set() or not self.bus.pick_valid(self.cancel):
            raise RuntimeError("分拣已停止或电脑控制已失效。")
        for camera in (self.front, self.wrist):
            if camera.stopped.is_set() or time.perf_counter() - camera.timestamp > 0.65:
                raise RuntimeError("双摄画面已中断，停止分拣。")

    def report(self, step: str, **data) -> None:
        self.guard()
        self.publish(step=step, message=step, **data)

    def feedback(self, target: list, actual: list) -> None:
        self.planner.check(actual)
        if max(abs(a - b) for a, b in zip(target[:5], actual[:5], strict=True)) > 110:
            raise RuntimeError("机械臂未跟上分拣轨迹，请检查路径和关节受阻情况。")

    def move(self, step: str, correction: list | None = None) -> list[int]:
        self.report(step)
        self.validate()
        p, t = self.scene["stone"]["xy"], self.scene["tray"]["xy"]
        xyz, grip, straight = (
            (correction, self.cfg["open_tick"], True)
            if correction is not None
            else route(self.cfg, p, t)[step]
        )
        start = self.bus.sort_read()
        frames = self.planner.segment(start, xyz, grip, vertical=straight)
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
        name = "夹爪视觉纠偏"
        pick = self.scene["stone"]["xy"]
        origin = pick.copy()
        last = math.inf
        while True:
            self.report(name)
            yaw = math.degrees(ticks_to_urdf_joints(actual, self.bus.get_calibration())["joint1"])
            image = fresh(self.wrist)
            self.report(name, wrist_image=encode(image))
            delta = vision.correction(image, self.cfg, self.color, yaw)["delta"]
            error = math.hypot(*delta)
            if error <= 2.0:
                confirm = fresh(self.wrist)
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
            self.planner.validate_scene(
                candidate, self.scene["tray"]["xy"], self.scene["tray"]["outer_radius_mm"]
            )
            pick[:] = candidate
            check_scene(self.scene)
            self.corrections.append(d)
            self.report(name, corrections=list(self.corrections))
            actual = self.move(name, [*pick, self.cfg["pick_z"] + self.cfg["hover_mm"]])

    def verify_hold(self) -> None:
        for _ in range(2):
            self.guard()
            frame = fresh(self.wrist)
            self.publish(wrist_image=encode(frame))
            if not vision.holding(frame, self.cfg, self.color):
                raise RuntimeError("夹爪画面未确认夹住目标，已停止。请检查夹持情况。")

    def tray_frame(self, *, update: bool = False) -> np.ndarray:
        frame = fresh(self.front)
        scene = vision.scan(frame, self.cfg, self.color)
        self.publish(image=encode(frame), scene=scene)
        tray, ref = scene["tray"], self.scene["tray"]
        if not tray or abs(tray["radius_mm"] - ref["radius_mm"]) > 4:
            raise RuntimeError("同色盘被遮挡或尺寸改变，请检查落点。")
        if math.dist(tray["xy"], ref["xy"]) > (8 if update else 4):
            raise RuntimeError("同色盘已移出确认范围，停止放置。")
        if update:
            self.scene["tray"] = tray
            check_scene(self.scene)
        return frame

    def run(self, start: list) -> None:
        # Prime both camera readers before the first write. Check the target twice
        # against the reviewed scene, independently of browser polling.
        fresh(self.wrist)
        fresh(self.front)
        for _ in range(2):
            self.guard()
            frame = fresh(self.front)
            scene = vision.scan(frame, self.cfg, self.color)
            self.publish(image=encode(frame), scene=scene)
            check_scene(scene, self.scene)
        actual = self.bus.sort_read()
        if max(abs(x - y) for x, y in zip(actual, start, strict=True)) > 18:
            raise RuntimeError("起姿已改变，请重新规划。")
        original = deepcopy(self.scene["stone"])
        preflight(self.planner, self.cfg, actual, self.scene, self.guard)
        self.move("张开夹爪")
        self.move("接近玉石")
        self.align(self.move("移至预抓高度"))
        preflight(self.planner, self.cfg, self.bus.sort_read(), self.scene, self.guard, "下降抓取")
        aligned = self.planner.tcp(self.bus.sort_read())
        lowered = self.planner.tcp(self.move("下降抓取"))
        if math.dist(aligned[:2], lowered[:2]) > min(6, original["radius_mm"] * 0.65):
            raise RuntimeError("下降时夹爪横向偏移，请核对实际抓取高度和夹爪方向。")
        self.move("合爪")
        raised = self.move("提起核验")
        self.verify_hold()
        before = self.tray_frame(update=True)
        preflight(self.planner, self.cfg, raised, self.scene, self.guard, "搬运至同色盘")
        self.move("搬运至同色盘")
        self.verify_hold()
        observed = self.tray_frame()
        if not vision.source_empty(observed, self.cfg, self.color, original):
            raise RuntimeError("原位仍有目标颜色，无法确认玉石已取走。")
        place = self.move("下降至释放高度")
        self.tray_frame()
        tray = self.scene["tray"]
        offset = math.dist(self.planner.tcp(place)[:2], tray["xy"])
        if offset + original["radius_mm"] + 5 >= tray["radius_mm"]:
            raise RuntimeError("落点偏离盘内安全区，已停止松爪。")
        self.move("松爪")
        self.move("垂直撤离")
        self.report("复核落点")
        for _ in range(2):
            after = self.tray_frame()
            if not drop_change(before, after, tray, original):
                raise RuntimeError("已松爪，盘内变化不够明确，请人工复核落点。")
        self.guard()
