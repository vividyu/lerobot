"""One round has a single owner. Colours, destinations and retries stay bound to it."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from uuid import uuid4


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

    def snapshot(self) -> dict:
        return dict(id=self.id, current=self.current, items=deepcopy(self.items))

    def remember(self, slot: dict, verification: dict, radius: float) -> None:
        if not verification.get("cleared") or not verification.get("landed_xy"):
            raise RuntimeError("落地位置尚未核实，已停止后续抓取。")
        self.delivered[slot["id"]] = dict(
            id=slot["id"], xy=list(slot["xy"]), state="occupied",
            observed_xy=list(verification["landed_xy"]), radius_mm=radius,
        )

    def run(self, perform: Callable, guard: Callable, publish: Callable) -> str:
        """Only the deferred set gets one more observation. Other faults propagate."""
        for recheck, state in enumerate(("pending", "deferred")):
            for item in self.items:
                if item["state"] != state:
                    continue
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
