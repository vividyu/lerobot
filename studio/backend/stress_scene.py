"""Reproducible printed-board scenes. Ground truth evaluates results, never supplies a pick pose."""

from __future__ import annotations

import math
import time
from copy import deepcopy

import cv2
import numpy as np

from . import color_vision, fixed_vision, grasp_angles, table_vision
from .color_planner import ColorPlanner
from .color_task import ColorCycle, check_scene, fresh_front, preflight
from .sort_round import SortRound, Unavailable, for_color, plan_order
from .table_sim import TableSimulation, _Clock
from .table_unfold import UnsafeStart


def _layout(table, rng, near):
    """Generate separated physical ellipses, including closely spaced and tangent pairs."""
    lo, hi = np.array(table["pick_bounds"], dtype=float).reshape(2, 2)
    diameter = 2 * table["stone_radius_mm"]
    for _ in range(500):
        a, b, c = rng.uniform(lo, hi, (3, 2))
        if near:
            angle = rng.uniform(0, math.tau)
            gap = float(rng.choice([0, 6, 10, 14, 18]))
            b = a + (diameter + gap) * np.array([math.cos(angle), math.sin(angle)])
            if (b < lo).any() or (b > hi).any():
                continue
        elif math.dist(a, b) < diameter + 24:
            continue
        if min(math.dist(a, c), math.dist(b, c)) > diameter + 24:
            break
    else:
        raise ValueError("取料范围不足以布置三块模拟玉石，请核对尺寸。")
    colors = rng.permutation([s["color"] for s in table["destinations"]]).tolist()
    widths = {"green": 30.0, "red": 35.0, "brown": 32.0}
    stones = [
        {
            "color": color,
            "xy": xy.round(3).tolist(),
            "angle_deg": int(rng.integers(180)),
            "width_mm": min(diameter, widths.get(color, 32.0)),
        }
        for color, xy in zip(colors, (a, b, c), strict=True)
    ]
    if near and gap == 0:
        # A tangent pair really touches at the long-axis tips, not merely at the bounding circles.
        stones[0]["angle_deg"] = stones[1]["angle_deg"] = round(math.degrees(angle) % 180, 3)
    return stones


class StressScene(TableSimulation):
    """One private set of coloured stones, a stationary background and a drifting optical axis."""

    def __init__(self, config, scenario, seed, cancel):
        """Independently sample the three fixed shapes and external perturbations."""
        cfg = deepcopy(config)
        cfg["adaptive_pick"] = True
        if not cfg.get("grasp_profiles"):
            # Only in this virtual copy. Never publish it as an accepted calibration.
            cfg["grasp_profiles"] = [
                {"roll_tick": cfg["roll_tick"] + d, "hold_box": [164, 242, 307, 215], "verified": True}
                for d in (-683, -341, 341, 683)
                if 1 <= cfg["roll_tick"] + d <= 4094
            ]
        super().__init__(cfg, scenario="stress")
        self.cancel = cancel
        self.base = cfg
        rng = np.random.default_rng(seed)
        self.initial = _layout(self.table, rng, scenario in ("near", "combined"))
        self.set_stones([(s["color"], s["xy"]) for s in self.initial])
        for stone, truth in zip(self.stones, self.initial, strict=True):
            stone.update(angle_deg=truth["angle_deg"], width_mm=truth["width_mm"])
        self._focus(self.stones[0])
        self.translation = [0, 0]
        self.shadow = None
        self.darkening = 0.0
        if scenario in ("shift", "combined"):
            self.translation = [int(rng.choice([-1, 1]) * rng.integers(3, 15)), int(rng.integers(-7, 8))]
        if scenario in ("shadow", "combined"):
            # Anchor R2 shadows to the revised pickup box in the camera image.
            # Keep the original R1 pixel distribution for deterministic seed replay.
            y, x = np.indices((480, 640), dtype=np.float32)
            if self.table.get("board_model") == "u_r2":
                project, _, _ = self._front_projection()
                corners = np.asarray(self.table["pick_bounds"]).reshape(2, 2)
                left, right = project(corners, self.table["stone_height_mm"])
                u = rng.uniform(left[0], right[0])
                v = (left[1] + right[1]) / 2
            else:
                u, v = rng.uniform(326, 404), 242
            d = (x - u) + (y - v) * rng.uniform(-1.3, 1.3)
            self.darkening = round(float(rng.uniform(0.14, 0.52)), 3)
            self.shadow = (1 - self.darkening * np.clip((rng.uniform(28, 75) - abs(d)) / 19, 0, 1))[..., None]

    def render_front(self):
        """Perturb the entire optical image, including the registration markers."""
        frame = super().render_front()
        if self.shadow is not None:
            frame = (frame * self.shadow).astype(np.uint8)
        dx, dy = self.translation
        if dx or dy:
            frame = cv2.warpAffine(
                frame, np.float32([[1, 0, dx], [0, 1, dy]]), (640, 480), borderMode=cv2.BORDER_REPLICATE
            )
        return frame

    def guard(self):
        """Check the stop flag between stages of a virtual trial."""
        if self.cancel.is_set():
            raise RuntimeError("已停止模拟。")

    def observe(self, color: str):
        """Run the normal camera burst, marker registration, lighting and segmentation."""
        cfg = for_color(self.base, color)
        image, rt, board, _ = table_vision.prepare_front(fresh_front(self.front, cfg, self.guard), cfg)
        scene = color_vision.scan(image, rt, color)
        slots = fixed_vision.observed_slots(image, rt)
        scene["slots"] = slots
        if issue := fixed_vision.target_issue(cfg["table"], slots):
            scene["reason"] = issue
        return scene, board

    def order(self, pending, scene):
        """Apply the normal order selection using only observed geometry."""
        arm = ColorPlanner(self.cal, self.limits, None, self.base)
        return plan_order(
            pending, scene, self.base, start_xy=arm.tcp(self.q)[:2], start_roll=self.q[4], planner=arm
        )

    def execute(self, batch, row):
        """Re-observe after every release and count only verified, correct placements."""
        preferred = None

        def choose(pending):
            nonlocal preferred
            scene, _ = self.observe(pending[0]["color"])
            step = self.order(pending, batch.include_delivered(scene))["steps"][0]
            preferred = step.get("stone_xy")
            return next(item for item in pending if item["number"] == step["number"])

        def perform(item):
            nonlocal preferred
            color = item["color"]
            row["order"].append(item["number"])
            self.cfg = for_color(self.base, color)
            self.table = self.cfg["table"]
            self.fixed = self.table["fixed_drop"]
            self.destination = np.array(self.fixed["xy"], dtype=float)
            self._focus(next(s for s in self.stones if s["color"] == color))
            self.result.update(step="", verification=None, recovery_count=0)
            scene, board = self.observe(color)
            batch.include_delivered(scene)
            if preferred is not None:
                same = [s for s in scene["candidates"] if s["xy"] == preferred]
                preferred = None
                if len(same) != 1:
                    raise Unavailable("无法将排序抓点对应到唯一玉石，请重新识别。")
                color_vision.select_candidate(scene, same[0])
            start = self.sort_read()
            try:
                check_scene(scene, cfg=self.cfg)
                original = ColorPlanner(self.cal, self.limits, None, self.cfg)
                self.planner, _ = grasp_angles.choose(original, start, scene, self.guard, board, preflight)
            except UnsafeStart:
                raise
            except ValueError as exc:
                raise Unavailable(str(exc)) from exc

            lifted = False

            def publish(**fields):
                nonlocal lifted
                self.result.update(fields)
                if fields.get("step") == "搬运至 B 点":
                    lifted = True

            cycle = ColorCycle(
                self,
                self.planner,
                self.planner.cfg,
                deepcopy(scene),
                color,
                self.cancel,
                publish,
                self.guard,
                self.front,
                self.wrist,
                board,
            )
            before, releases = self.grasp_attempts, self.release_count
            try:
                cycle.run(start)
            finally:
                tries = self.grasp_attempts - before
                row["attempts"] += int(tries > 0)
                row["retries"] += max(0, tries - 1)
                row["first_ok"] += int(tries == 1 and lifted)
            if self.release_count != releases + 1 or self.releases[-1][0] != color or self.drop is None:
                raise RuntimeError("模拟实物位置或颜色与目标不一致。")
            event = self.release_events[-1]
            if event["slot_id"] is not None:
                # A printed circle only locates a bowl. It is not the bowl's usable interior.
                if (
                    event["slot_id"] != item["number"]
                    or not event["independent_contained"]
                    or event["independent_rim_clearance_mm"] <= 0
                ):
                    raise RuntimeError("模拟玉石未落入指定实体盘，或释放时未越过盘沿。")
            elif (
                math.dist(self.drop, self.destination) + self.table["stone_radius_mm"]
                > color_vision.DROP_RADIUS_MM
            ):
                raise RuntimeError("模拟玉石未落入指定编号区。")
            batch.remember(
                next(s for s in self.table["destinations"] if s["id"] == item["number"]),
                self.result["verification"],
                max(self.table["stone_radius_mm"], scene["stone"]["radius_mm"]),
            )
            row["completed"] += 1

        return batch.run(perform, self.guard, lambda **_: None, choose=choose)


def run_round(cfg, mode, scenario, seed, cancel=None):
    """No measured or guessed real-world success is inferred from a simulation."""
    started = time.monotonic()
    row = {
        "seed": seed,
        "scenario": scenario,
        "completed": 0,
        "recognized": 0,
        "attempts": 0,
        "first_ok": 0,
        "retries": 0,
        "unavailable": False,
        "passed": False,
        "reason": "",
        "order": [],
        "stones": [],
    }
    try:
        sim = StressScene(cfg, scenario, seed, cancel or _Clock())
        row.update(stones=sim.initial, shift_px=sim.translation, shadow_strength=sim.darkening)
        batch = SortRound(sim.base, [slot["color"] for slot in sim.table["destinations"]])
        scene, _ = sim.observe(batch.items[0]["color"])
        for actual in sim.initial:
            matches = [
                item
                for item in scene["items"]
                if item.get("kind") == "stone"
                and item["color"] == actual["color"]
                and not item.get("unverified")
            ]
            if len(matches) == 1 and math.dist(matches[0]["xy"], actual["xy"]) <= color_vision.PICK_CHECK_MM:
                row["recognized"] += 1
        plan = sim.order(batch.items, batch.include_delivered(scene))
        if mode == "screen":
            row.update(order=plan["order"], completed=plan["feasible_count"])
            row["unavailable"] = row["completed"] < 3 and row["recognized"] == 3
            row["reason"] = "、".join(
                dict.fromkeys(s["reason"].rstrip("。") for s in plan["steps"] if not s["feasible"])
            )
            row["passed"] = row["completed"] == row["recognized"] == 3
            if not row["passed"] and not row["reason"]:
                row["reason"] = "三色未全部匹配或定位偏差超限。"
        else:
            summary = sim.execute(batch, row)
            row["passed"] = row["completed"] == 3
            if not row["passed"]:
                row["reason"] = summary
                row["unavailable"] = row["recognized"] == 3
    except (ValueError, RuntimeError, cv2.error) as exc:
        row["reason"] = str(exc)
    row["ms"] = round((time.monotonic() - started) * 1000, 1)
    return row
