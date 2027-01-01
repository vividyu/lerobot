"""One round has a single owner. Colours, destinations and retries stay bound to it."""

from __future__ import annotations

import math
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from uuid import uuid4

from . import fixed_vision, sort_policy
from .board_model import is_printed
from .round_order import plan_order as plan_order


class Unavailable(ValueError):
    """Only raised before a target has caused any motion writes."""


class PickMiss(RuntimeError):
    """Alignment failed before closing. The cycle still needs a checked retreat."""


@dataclass(frozen=True)
class ClearedMiss:
    """Only a measured empty, clear arm may hand off to the next colour."""

    reason: str
    delivery_status: str = ""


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
            dict(
                color=s["color"],
                number=s["id"],
                state="pending",
                reason="",
                rechecks=0,
                delivery_status="",
                landed_source="",
            )
            for s in selected
        ]
        self.current = None
        self.delivered: dict[int, dict] = {}
        # The landing receipt is from the wrist. Retain the first matching
        # overhead position for a like-for-like check after a manual pause.
        self._overhead: dict[int, list] = {}
        self._uncertainty = config["table"].get("uncertainty_mm", 0.0)
        self.r1 = is_printed(config["table"])
        self.relaxed = sort_policy.collision_only(config)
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
                item.update(state="pending", reason="", rechecks=0, delivery_status="", landed_source="")
        return batch

    def verify_delivered(self, slots: list[dict], tolerance: float, *, warnings: list[str] | None = None) -> None:
        """Do not rely on a remembered obstacle after manual intervention."""
        for i in self.items:
            known = self.delivered.get(i["number"])
            if not known:
                continue
            matches = [s for s in slots if s["id"] == i["number"]]
            observed = matches[0] if len(matches) == 1 else {}
            if observed.get("state") == "occupied" and not observed.get("color"):
                msg = f"{i['number']} 号检测到物体但颜色未确认，请检查阴影和反光后重新复核。"
                if self.relaxed:
                    sort_policy.add_note(warnings, msg + "（已忽略并继续）")
                    continue
                raise ValueError(msg)
            prior = self._overhead.get(i["number"])
            if (observed.get("state") != "occupied" or observed.get("color") != i["color"]
                    or observed.get("xy") != known["xy"] or not observed.get("observed_xy")
                    or not math.dist(observed["observed_xy"], known["observed_xy"]) <= tolerance + self._uncertainty
                    or (prior is not None and not math.dist(observed["observed_xy"], prior) <= tolerance)):
                msg = f"无法复核 {i['number']} 号原有玉石的位置与颜色"
                if self.relaxed:
                    sort_policy.add_note(warnings, msg + "（已忽略并继续）")
                    continue
                raise ValueError(msg + "，已停止继续。")

    def include_delivered(self, scene: dict) -> dict:
        """Keep the same placement obstacles for ranking and preflight, even under occlusion."""
        known = self.delivered.copy()
        # Do not exclude the current colour here. During ranking another slot
        # may be picked first. The geometry check excludes only its own target.
        for slot in scene.get("slots", scene.get("occupied_slots", [])):
            if slot["state"] == "occupied":
                receipt = self.delivered.get(slot["id"])
                if (
                    receipt and slot.get("color") == receipt["color"] and slot.get("observed_xy")
                    and math.dist(receipt["observed_xy"], slot["observed_xy"]) <= 2 * self._uncertainty
                ):
                    self._overhead.setdefault(slot["id"], list(slot["observed_xy"]))
                if slot["id"] not in known or slot.get("observed_xy"):
                    known[slot["id"]] = slot
            elif self.r1 and slot["state"] == "unknown" and not fixed_vision.lighting_only(slot):
                # Model the entire obscured circle. Keep the original receipt
                # independently in self.delivered for the next verification.
                known[slot["id"]] = slot
        scene["occupied_slots"] = list(known.values())
        return scene

    @staticmethod
    def prefer(pending: list[dict], scene: dict) -> dict:
        """Rank only. The chosen target still needs a new observation and full preflight."""
        stones = [o for o in scene["items"] if o["kind"] == "stone"]
        clear = {s["id"] for s in scene.get("slots", []) if s["state"] == "empty" or fixed_vision.lighting_only(s)}

        def score(item):
            gaps = [
                min((math.dist(s["xy"], t["xy"]) - t["outer_radius_mm"] - s["outer_radius_mm"]
                     for t in stones if t is not s), default=math.inf)
                for s in stones if not s.get("unverified") and s["color"] == item["color"]
            ]
            return (item["number"] in clear and len(gaps) == 1, gaps[0] if len(gaps) == 1 else -math.inf)

        return max(pending, key=score)

    def remember(self, slot: dict, verification: dict | None, radius: float) -> None:
        verification = verification or {}
        has_observed = bool(verification.get("cleared") and verification.get("landed_xy"))
        if not has_observed:
            if not self.relaxed:
                raise RuntimeError("落地位置尚未核实，已停止后续抓取。")
            landed = list(slot["xy"])
            source = "planned"
            status = str(verification.get("delivery_status") or "unverified")
        else:
            landed = list(verification["landed_xy"])
            source = str(verification.get("landed_source") or "wrist")
            status = str(verification.get("delivery_status") or ("unverified" if source == "planned" else "confirmed"))
        self.delivered[slot["id"]] = dict(
            id=slot["id"], xy=list(slot["xy"]), color=slot["color"], state="occupied",
            observed_xy=landed, landed_source=source, delivery_status=status, radius_mm=radius,
        )
        for item in self.items:
            if item["number"] == slot["id"]:
                item["delivery_status"] = status
                item["landed_source"] = source
                break

    def run(
        self,
        perform: Callable,
        guard: Callable,
        publish: Callable,
        *,
        choose: Callable | None = None,
        on_warning: Callable[[str, str], object] | None = None,
    ) -> str:
        """Recheck only pre-motion Unavailable errors. A cleared miss is final for this run.

        Mid-execution collisions, stalls, camera-close interruptions, and safety
        faults MUST propagate immediately and never skip to the next colour while
        the arm may still be carrying a load.
        """
        for recheck, state in enumerate(("pending", "deferred")):
            while pending := [item for item in self.items if item["state"] == state]:
                guard()
                item = choose(pending) if choose and len(pending) > 1 else pending[0]
                guard()
                self.current = item["number"]
                item.update(state="running", reason="", rechecks=recheck)
                publish(batch=self.snapshot(), color=item["color"])
                try:
                    result = perform(item)
                    guard()
                except Unavailable as exc:
                    guard()
                    if self.relaxed and on_warning is not None:
                        on_warning("round_skip", f"{item['number']} 号（{item['color']}）抓前预检跳过：{exc}")
                    item.update(state="skipped" if recheck else "deferred", reason=str(exc))
                else:
                    if isinstance(result, ClearedMiss):
                        item.update(state="skipped", reason=result.reason, delivery_status=result.delivery_status)
                        if on_warning is not None:
                            on_warning("pick_miss", f"{item['number']} 号已跳过，{result.reason}")
                    else:
                        item["state"] = "completed"
                self.current = None
                publish(batch=self.snapshot())
        guard()
        skipped = [item for item in self.items if item["state"] == "skipped"]
        completed = [item for item in self.items if item["state"] == "completed"]
        failures = " · ".join(f"{i['number']} 号 {i['reason']}" for i in skipped)
        message = f"完成 {len(completed)} 项，跳过 {len(skipped)} 项"
        if self.relaxed:
            confirmed = sum(1 for i in completed if i.get("delivery_status") == "confirmed")
            empty_grips = sum(1 for i in skipped if i.get("delivery_status") == "empty_grip")
            unverified = sum(1 for i in completed if i.get("delivery_status") not in ("", "confirmed", "empty_grip"))
            if empty_grips or unverified:
                message += f"（确认落盘 {confirmed}、未核实 {unverified}、空夹 {empty_grips}）"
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
