"""Exclusive serial handoff to the vendor's midpoint calibration utility."""

from __future__ import annotations

import json
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict

from .bus_manager import NexArmBusManager


class MidpointRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    action: Literal["begin", "release", "reconnect", "finish", "cancel"]
    session_id: str | None = None
    confirmed: bool = False


class MidpointWizard:
    """Only the vendor tool writes servo offsets. Studio records positions and owns the handoff."""

    def __init__(self, bus: NexArmBusManager):
        self.bus = bus
        self.path = bus.config_path.with_name(".midpoint-session.json")
        self.session: dict[str, Any] | None = None
        if self.path.exists():
            # A gateway restart must not open the vendor's port, even after a crash.
            try:
                saved = json.loads(self.path.read_text(encoding="utf-8"))
                if (not isinstance(saved["port"], str) or not saved["port"]
                        or not isinstance(saved["session_id"], str) or not saved["session_id"]
                        or not isinstance(saved["leader_port"], str) or not isinstance(saved["leader_connected"], bool)
                        or not isinstance(saved["before"], list) or len(saved["before"]) != 6
                        or not all(isinstance(v, int) for v in saved["before"])):
                    raise ValueError("校准会话不完整")
                self.session = dict(saved, phase="released", after=None)
            except (ValueError, KeyError, TypeError, OSError):
                self.session = dict(phase="invalid", session_id=uuid4().hex, port="", before=[], after=None)

    def _save(self, session: dict[str, Any]) -> None:
        temp = self.path.with_suffix(".json.tmp")
        temp.write_text(json.dumps(session), encoding="utf-8")
        temp.replace(self.path)
        self.session = session

    def apply(self, req: MidpointRequest) -> None:
        session, action = self.session, req.action
        if action == "begin":
            if session:
                raise RuntimeError("已有中位校准会话")
            sample = self.bus.read_position()
            if sample["estop"] or sample["state"] != "IDLE_MONITOR":
                raise RuntimeError("请先确认从臂空闲且急停已复位")
            self._save(dict(
                phase="prepared", session_id=uuid4().hex, port=sample["follower_port"],
                leader_port=sample["leader_port"], leader_connected=sample["leader_connected"],
                before=sample["follower_ticks"], before_ts=sample["ts"], after=None,
            ))
            return
        if not session or req.session_id != session["session_id"]:
            raise RuntimeError("校准会话已变化，请刷新状态")
        phase = session["phase"]
        if action in ("cancel", "finish"):
            if action == "finish" and phase != "verified":
                raise RuntimeError("请先重连并核对位置")
            if phase in ("released", "invalid") and not req.confirmed:
                raise RuntimeError("请确认原厂上位机已断开")
            self.path.unlink(missing_ok=True)
            self.session = None
            return
        if not req.confirmed or self.bus.get_snapshot()["estop"]:
            raise RuntimeError("需要操作确认且急停已复位")
        if action == "release" and phase == "prepared":
            self.bus.disconnect()
            self.session = dict(session, phase="released")
            self._save(self.session)
            return
        if action == "reconnect" and phase == "released":
            # Exactly one explicit attempt, never probe ports or fall back to a different arm.
            try:
                snap = self.bus.connect(session["port"], session["leader_port"],
                                        connect_leader=session["leader_connected"], confirmed_pc=True)
                if not snap["follower_connected"]:
                    raise RuntimeError(snap["error"] or "从臂未连接")
                sample = self.bus.read_position()
                if sample["estop"] or sample["follower_port"] != session["port"]:
                    raise RuntimeError("从臂状态发生变化")
                self._save(dict(session, phase="verified", after=sample["follower_ticks"], after_ts=sample["ts"]))
            except Exception as exc:
                self.bus.disconnect()
                raise RuntimeError(f"{session['port']} 重连或读取失败，请检查串口占用并断开原厂工具 · {exc}") from exc
            return
        raise RuntimeError("当前校准步骤不支持此操作")
