"""NexArm USB discovery. Run in the target Python environment, outside the live bus."""

from contextlib import ExitStack
from typing import Any

from .follower_v1 import BoardStatus, device_error


def _has_late_input(row: dict[str, Any], bus: Any) -> bool:
    try:
        if not bus.has_pending_input:
            return False
        row["detail"] = "收到新的串口数据，暂时无法确认设备，请重新探测"
    except (RuntimeError, OSError) as exc:
        row.update(role="error", detail=f"无法读取串口 · {device_error(exc)}")
    return True


def scan_ports(
    *, query_status: bool = False, confirmed_nexarm_only: bool = False, preferred_follower: str | None = None,
) -> list[dict[str, Any]]:
    from serial.tools import list_ports

    from lerobot.motors.nexarm.nexarm import NexArmMotorsBus, map_leader_to_follower

    rows: list[dict[str, Any]] = []
    candidates = []
    # Keep each candidate open until identification is complete. Reopening a
    # COM number after enumeration could reset the board or target a new device.
    with ExitStack() as opened:
        for port in list_ports.comports():
            desc = port.description or ""
            ch340 = (getattr(port, "vid", None), getattr(port, "pid", None)) == (0x1A86, 0x7523)
            if not ch340 and "1a86:7523" not in (port.hwid or "").lower() and "ch340" not in desc.lower():
                continue
            row = dict(port=port.device, description=desc, role="ambiguous", firmware=None,
                       positions=None, mapped=None, avg_ms=None, detail="未收到有效身份帧")
            rows.append(row)
            try:
                bus = NexArmMotorsBus(port=port.device)
                opened.callback(bus.disconnect)
                bus.connect()
                if query_status and ch340:
                    role, pos = bus.listen_identity(distinguish_silence=True)
                else:
                    role, pos = bus.listen_identity()
                if role == "leader":
                    row.update(role=role, positions=pos, mapped=map_leader_to_follower(pos),
                               detail="已收到主臂位置日志")
                elif role == "follower":
                    row.update(role="unsupported", firmware="factory", positions=pos,
                               detail="此设备与工控台不兼容，请核对从臂和端口")
                    # The factory-based build also broadcasts the OEM CMD 11.
                    if query_status and ch340:
                        candidates.append((row, bus))
                elif role == "silent" and query_status and ch340:
                    candidates.append((row, bus))
                    row["detail"] = "静默设备，候选不唯一或其他端口未确认，未查询状态"
                elif query_status:
                    row["detail"] = "设备身份不明或数据异常，未查询状态"
            except Exception as exc:
                row.update(role="error", detail=f"无法打开或读取串口 · {device_error(exc)}")

        # Both candidates must have exact USB IDs and be silent or broadcasting
        # complete CMD 11 frames. Never use a remembered name as proof of identity.
        paired = len(rows) == 2 and any(r["role"] == "leader" for r in rows)
        if len(rows) == len(candidates) == 2 and confirmed_nexarm_only:
            if rows[0]["port"].upper() == rows[1]["port"].upper():
                return rows
            preferred = (preferred_follower or "").strip().upper()
            candidates.sort(key=lambda item: item[0]["port"].upper() != preferred)
        elif not (len(candidates) == 1 and (len(rows) == 1 or paired)):
            return rows

        # Check both even after the first success: two valid followers conflict.
        silent = []
        for row, bus in candidates:
            broadcasting = row["firmware"] == "factory"
            if not broadcasting and _has_late_input(row, bus):
                continue
            try:
                board = BoardStatus.read(bus, include_fault_detail=False)
                if not broadcasting or board.autonomous_follow:
                    row.update(role="follower", firmware="v1", detail="从臂身份已确认")
            except TimeoutError:
                if not broadcasting:
                    silent.append((row, bus))
            except (RuntimeError, OSError) as exc:
                if not broadcasting:
                    row["detail"] = f"无法确认从臂 · {device_error(exc)}"

        # A late reply on the first port while probing the second is ambiguous.
        for row, bus in silent:
            if not _has_late_input(row, bus):
                row.update(probe_state="silent", detail="未收到串口数据或状态回复，未确认设备身份")
    return rows
