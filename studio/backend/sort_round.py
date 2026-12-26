"""One round has a single owner. Colours, destinations and retries stay bound to it."""

from __future__ import annotations

import math
from collections.abc import Callable
from copy import deepcopy
from uuid import uuid4

from .round_order import plan_order as plan_order


class Unavailable(ValueError):
    """Only raised before a target has caused any motion writes."""


def for_color(config: dict, color: str) -> dict:
    """Provide a per-cycle fixed destination without changing the signed survey."""
    table = config.get("table") or {}
    if not table.get("destinations"):
        return config
    for slot in table["destinations"]:
        if slot["color"] == color:
            return {**config, "table": {**table, "fixed_drop": {"xy": list(slot["xy"])}}}
    raise ValueError("所选颜色未配置编号落点，请先设置落点。")


class SortRound:
    """Publish immutable snapshots, retaining completion evidence between cycles."""

    def __init__(self, config: dict, colors: list[str]):
        slots = config["table"].get("destinations") or []
        selected = sorted((s for s in slots if s["color"] in colors), key=lambda slot: slot["id"])
        if not colors or len(colors) != len(set(colors)) or len(colors) != len(selected):
            raise ValueError("请勾选已配置编号落点的颜色，每种颜色只选一次。")
        self.id = uuid4().hex
        self.items = [
            dict(color=s["color"], number=s["id"], state="pending", reason="", rechecks=0)
            for s in selected
        ]
        self.current = None
        self.delivered: dict[int, dict] = {}
        self.r1 = config["table"].get("board_model") == "u_r1"
        self.resuming = False

    def snapshot(self) -> dict:
        snapshot = dict(id=self.id, current=self.current, items=deepcopy(self.items))
        if (self.r1 and any(i["state"] == "skipped" for i in self.items)
                and all(i["state"] in ("completed", "skipped") for i in self.items)):
            snapshot["can_resume"] = True
        return snapshot

    def resume(self, colors: list[str]) -> SortRound:
        """New observations and trajectories only. Carry over confirmed deliveries from this round."""
        if (not self.snapshot().get("can_resume") or sorted(colors) != sorted(i["color"] for i in self.items)
                or set(self.delivered) != {i["number"] for i in self.items if i["state"] == "completed"}):
            raise ValueError("本轮已失效或颜色集合改变，请重新核对桌面。")
        batch = deepcopy(self)
        batch.resuming = True
        for item in batch.items:
            if item["state"] == "skipped":
                item.update(state="pending", reason="", rechecks=0)
        return batch

    def verify_delivered(self, slots: list[dict], tolerance: float) -> None:
        """Do not rely on a remembered obstacle after manual intervention."""
        for i in self.items:
            known = self.delivered.get(i["number"])
            if not known:
                continue
            observed = next((s for s in slots if s["id"] == i["number"]), {})
            if (observed.get("state") != "occupied" or observed.get("color") != i["color"]
                    or not observed.get("observed_xy")
                    or math.dist(observed["observed_xy"], known["observed_xy"]) > tolerance):
                raise ValueError(f"无法复核 {i['number']} 号原有玉石的位置与颜色，已停止继续。")

    @staticmethod
    def prefer(pending: list[dict], scene: dict) -> dict:
        """Rank only. The chosen target still needs a new observation and full preflight."""
        stones = [o for o in scene["items"] if o["kind"] == "stone"]
        clear = {s["id"] for s in scene.get("slots", []) if s["state"] == "empty"}

        def score(item):
            gaps = [
                min((math.dist(s["xy"], t["xy"]) - t["outer_radius_mm"] - s["outer_radius_mm"]
                     for t in stones if t is not s), default=math.inf)
                for s in stones if not s.get("unverified") and s["color"] == item["color"]
            ]
            return (item["number"] in clear and len(gaps) == 1, gaps[0] if len(gaps) == 1 else -math.inf)

        return max(pending, key=score)

    def remember(self, slot: dict, verification: dict, radius: float) -> None:
        if not verification.get("cleared") or not verification.get("landed_xy"):
            raise RuntimeError("落地位置尚未核实，已停止后续抓取。")
        self.delivered[slot["id"]] = dict(
            id=slot["id"], xy=list(slot["xy"]), state="occupied",
            observed_xy=list(verification["landed_xy"]), radius_mm=radius,
        )

    def run(self, perform: Callable, guard: Callable, publish: Callable, *, choose: Callable | None = None) -> str:
        """Only the deferred set gets one more observation. Other faults propagate."""
        for recheck, state in enumerate(("pending", "deferred")):
            while pending := [item for item in self.items if item["state"] == state]:
                guard()
                item = choose(pending) if choose and len(pending) > 1 else pending[0]
                guard()
                self.current = item["number"]
                item.update(state="running", reason="", rechecks=recheck)
                publish(batch=self.snapshot(), color=item["color"])
                try:
                    perform(item)
                    guard()
                except Unavailable as exc:
                    guard()
                    item.update(state="skipped" if recheck else "deferred", reason=str(exc))
                else:
                    item["state"] = "completed"
                self.current = None
                publish(batch=self.snapshot())
        guard()
        skipped = [item for item in self.items if item["state"] == "skipped"]
        failures = " · ".join(f"{i['number']} 号 {i['reason']}" for i in skipped)
        message = f"完成 {len(self.items) - len(skipped)} 项，跳过 {len(skipped)} 项"
        return f"{message} · {failures}" if failures else message

    def interrupt(self, reason: str) -> dict:
        for item in self.items:
            if item["state"] not in ("completed", "skipped"):
                if item["number"] in self.delivered:
                    item.update(state="completed", reason="")
                else:
                    item.update(state="interrupted", reason=reason if item["state"] == "running" else "本轮已中断")
        self.current = None
        return self.snapshot()
