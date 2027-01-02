#!/usr/bin/env python3
"""NexArm Industrial Studio 单宿主硬件总线管理器与运动学引擎。

核心职责：
1. 独占管理从臂与可选主臂的串口连接，避免多子进程抢占串口；
2. 维护工业级状态机（DISCONNECTED / IDLE_MONITOR / JOG_CONTROL / TELEOP_RECORD /
   TRAJ_PLAYBACK / ESTOP），支持毫秒级急停（急停保持从臂力矩不掉臂）；
3. 常驻 40Hz 后台遥测循环，实时计算 URDF 关节弧度、对称双指行程与末端 TCP(x,y,z,rpy)；
4. 复用 examples/nexarm/quick_test.py 的全部安全算法（软限位、防毛刺、先抬臂小幅测试、
   60Hz 双串口并行录制、100Hz 平滑重采样回放与 PC 串口控制权交接）。
"""

from __future__ import annotations

import importlib.util
import json
import math
import re
import struct
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

import numpy as np

from lerobot.motors.nexarm.nexarm import (
    JOINT_COUNT,
    JOINT_NAMES,
    NexArmMotorsBus,
    map_leader_to_follower,
)

from .follower_v1 import (
    HANDOVER_TIMEOUT, HEARTBEAT, HEARTBEAT_INTERVAL, MODE_LABELS, REASONS, STOP,
    BoardStatus, FollowerLink, Handover, PulseWindow, device_error, parse_mac, read_takeover_target,
    takeover_gap_error,
)

STUDIO_ROOT = Path(__file__).resolve().parents[1]
FINSH_ROOT = STUDIO_ROOT.parent
EXAMPLES_DIR = FINSH_ROOT / "examples" / "nexarm"
QUICK_TEST_PATH = EXAMPLES_DIR / "quick_test.py"
URDF_DIR = STUDIO_ROOT / "assets" / "urdf"
URDF_CALIBRATION_PATH = URDF_DIR / "urdf_calibration.json"
LIGHTBOX_CONFIG_PATH = URDF_DIR / "lightbox_config.json"


def _load_quick_test_module():
    spec = importlib.util.spec_from_file_location("nexarm_quick_test_shared", QUICK_TEST_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


qt = _load_quick_test_module()

TICKS_TO_RAD = (2.0 * math.pi) / 4096.0

# 抓取示教正式跟随频率（与平滑对齐 60 Hz 解耦，可集中改回 60 恢复原频率）
PICK_FOLLOW_HZ = 40
FEEDBACK_WINDOW_S = 4
FEEDBACK_TRACE_LEN = PICK_FOLLOW_HZ * FEEDBACK_WINDOW_S
MAX_FAULT_SNAPSHOTS = 30
_FAULT_FILENAME = re.compile(r"feedback_fault_\d{8}_\d{6}_\d{3}(?:_\d+)?\.json")


@dataclass
class _PickSession:
    """Owned by one follow_pick worker. No motion or stop decision depends on this data."""

    generation: int
    port: str
    label: str = "抓取示教"
    last_write_at: float | None = None
    disabled: bool = False


@dataclass(frozen=True)
class ReplannedLift:
    """Vertical replacement only. The bus must still request a measured handover."""

    frames: list[list[int]]


def _jog_failure_log(report: dict[str, Any], *, target_sent: bool) -> str:
    """Explain the post-jog readback without changing the shared motion report."""
    start, target, actual = report["start"], report["target"], report["actual"]
    # A second slider may differ by one encoder tick. Hide its routine note only
    # if both the command and the actual travel are within stationary noise.
    quiet = tuple(
        f"J{i + 1}({qt.JOINT_NAMES[i]})微调未验证"
        for i in report["micro_axes"]
        if max(abs(target[i] - start[i]), abs(actual[i] - start[i])) <= qt.STATIONARY_NOISE_TICKS
    )
    reason = "；".join(note for note in report["reason"].split("; ") if not note.startswith(quiet))
    status = "目标指令已发完" if target_sent else "未发到最终目标"
    return f"❌ 点动移动失败 · {report['port']} · {status} · 执行后回读 | {reason}"


def _feedback_failure_reason(sample: list[int] | None, cause: Exception | None) -> str:
    """Describe a failed CMD 96 read without assuming why the link or servo failed."""
    if isinstance(cause, TimeoutError):
        return "等待有效位置回复超时"
    if cause is not None:
        detail = str(cause)
        if detail == "NexArm v1 position read busy":
            return "从臂忙碌，未完成读位"
        if detail == "Invalid NexArm v1 position length":
            return "位置回复长度异常"
        if detail == "NexArm v1 position out of range":
            return "位置回复超出编码范围"
        if detail.startswith("NexArm v1 position read failed: result "):
            code = detail.rsplit(" ", 1)[-1]
            if code.isdecimal() and len(code) <= 3 and int(code) < len(REASONS):
                return f"从臂报告{REASONS[int(code)]}（状态码 {code}）"
        return f"串口读写异常 · {device_error(cause) or type(cause).__name__}"
    if sample is None:
        return "未收到位置数据"
    if len(sample) != JOINT_COUNT:
        return f"收到 {len(sample)} 个关节位置，预期 {JOINT_COUNT} 个"
    # Report the axes rejected by quick_test.is_pose_sane, never substitute another pose.
    spikes = [f"J{i}={v}" for i, v in enumerate(sample, 1) if v <= 5 or v >= 4090]
    return f"关节读数异常（{'，'.join(spikes)}）"


def _feedback_failure_info(sample: list[int] | None, cause: Exception | None) -> tuple[str, int | None, str]:
    """Classify a failed CMD 96 read objectively without inferring hardware root cause."""
    reason = _feedback_failure_reason(sample, cause)
    if isinstance(cause, TimeoutError):
        return "timeout", None, reason
    if cause is not None:
        detail = str(cause)
        if detail == "NexArm v1 position read busy":
            return "busy", 9, reason
        if detail == "Invalid NexArm v1 position length":
            return "invalid_length", None, reason
        if detail == "NexArm v1 position out of range":
            return "out_of_range", None, reason
        if detail.startswith("NexArm v1 position read failed: result "):
            code = detail.rsplit(" ", 1)[-1]
            if code.isdecimal() and len(code) <= 3:
                num = int(code)
                category = {
                    5: "firmware_timeout",
                    6: "invalid_data",
                    7: "comm_error",
                    9: "busy",
                }.get(num, f"firmware_status_{num}")
                return category, num, reason
        # Arbitrary driver exceptions can contain connection details. Never export their text.
        return "serial_io", None, "串口读写异常"
    if sample is None:
        return "no_data", None, reason
    if len(sample) != JOINT_COUNT:
        return "invalid_length", None, reason
    return "insane_pose", None, reason


def _stats_ms(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"p50": None, "p95": None, "max": None}
    arr = np.asarray(values, dtype=float)
    return {
        "p50": round(float(np.percentile(arr, 50)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "max": round(float(np.max(arr)), 2),
    }


def _format_fault_summary(snapshot: dict[str, Any], snapshot_state: str) -> str:
    """Format an objective multi-line pre-fault diagnostic summary for Studio logs."""
    fault = snapshot["fault"]
    summary = snapshot["summary"]
    read_s = summary["read_ms"]
    gap_s = summary["gap_after_write_ms"]
    err = summary["max_tracking_error"]
    tcp = summary.get("last_tcp")
    header_code = f"状态码 {fault['status_code']}" if fault["status_code"] is not None else fault["reason"]
    duration = f"{summary['duration_s']:.1f} s" if summary["duration_s"] is not None else "—"
    hz = f"{summary['actual_hz']:.1f} Hz" if summary["actual_hz"] is not None else "—"
    hz_label = "实际跟随频率" if summary["stage"] == "正式跟随" else "反馈采样频率"
    if read_s["p50"] is not None:
        read_line = f"P50 {read_s['p50']:.1f} ms / P95 {read_s['p95']:.1f} ms / MAX {read_s['max']:.1f} ms"
    else:
        read_line = "—"
    if fault["elapsed_ms"] is not None:
        read_line += f"（本次 {fault['elapsed_ms']:.1f} ms）"
    min_gap = f"{gap_s['min']:.1f} ms" if gap_s["min"] is not None else "—"
    max_err = f"{err['axis']} {err['abs_ticks']} ticks（{err['signed_ticks']:+d}）" if err is not None else "—"
    tcp_str = (
        f"X{tcp['x_mm']:.1f} Y{tcp['y_mm']:.1f} Z{tcp['z_mm']:.1f} mm"
        if isinstance(tcp, dict) and all(k in tcp for k in ("x_mm", "y_mm", "z_mm"))
        else "—"
    )
    return "\n".join([
        f"[诊断现场] 从臂反馈异常 · CMD 96 · {header_code}",
        f"运行阶段：{summary['stage'] or '—'} | 运行时长：{duration} | {hz_label}：{hz}",
        f"读取耗时：{read_line}",
        f"最小写后读位间隔：{min_gap} | 最大跟踪偏差：{max_err}",
        f"故障前 TCP：{tcp_str} | 故障快照：{snapshot_state}",
    ])


# ============================================================================
# URDF 校准与正运动学（严格对应 studio/assets/urdf/nexarm.urdf）
# ============================================================================


def default_urdf_calibration() -> dict[str, Any]:
    return {
        "zero_ticks": [1024, 2048, 1024, 2048, 2048, 2833],
        "sign": [1, -1, -1, 1, 1, 1],
        # SolidWorks URDF 零位几何补偿（按 STL 铝管法向精确测得）：
        # - J3 (+10.3°): link2 铝管壁法向 0.55° vs link3 铝管壁法向 10.86°，差值 10.31°，补偿后大臂/小臂严格平行；
        # - J4 (+79.0°): link3 (10.86°) 与 link4/gripper (89.62°) 夹角 78.76°，补偿后腕部与小臂严格平齐。
        "offset_deg": [0.0, 0.0, 10.3, 79.0, 0.0, 0.0],
        "gripper_open_ticks": 1195,
        "gripper_closed_ticks": 2833,
        "jaw_max_travel_m": 0.025,
    }


def load_urdf_calibration(path: Path = URDF_CALIBRATION_PATH) -> dict[str, Any]:
    cfg = default_urdf_calibration()
    if not path.is_file():
        return cfg
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            for k in ("zero_ticks", "sign", "offset_deg"):
                if isinstance(raw.get(k), list) and len(raw[k]) == JOINT_COUNT:
                    cfg[k] = raw[k]
            for k in ("gripper_open_ticks", "gripper_closed_ticks", "jaw_max_travel_m"):
                if k in raw:
                    cfg[k] = raw[k]
    except Exception:
        pass
    return cfg


def save_urdf_calibration(cfg: dict[str, Any], path: Path = URDF_CALIBRATION_PATH) -> dict[str, Any]:
    clean = default_urdf_calibration()
    if isinstance(cfg.get("zero_ticks"), list) and len(cfg["zero_ticks"]) == JOINT_COUNT:
        clean["zero_ticks"] = [int(round(float(v))) for v in cfg["zero_ticks"]]
    if isinstance(cfg.get("sign"), list) and len(cfg["sign"]) == JOINT_COUNT:
        clean["sign"] = [1 if float(v) >= 0 else -1 for v in cfg["sign"]]
    if isinstance(cfg.get("offset_deg"), list) and len(cfg["offset_deg"]) == JOINT_COUNT:
        clean["offset_deg"] = [round(float(v), 2) for v in cfg["offset_deg"]]
    for k in ("gripper_open_ticks", "gripper_closed_ticks"):
        if k in cfg:
            clean[k] = max(0, min(4095, int(round(float(cfg[k])))))
    if "jaw_max_travel_m" in cfg:
        clean["jaw_max_travel_m"] = max(0.005, min(0.06, float(cfg["jaw_max_travel_m"])))

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(clean, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return clean


# The mounting plate is concentric with base_link. Its upper face remains Z=0.
# Keep the TCP datum at the original base casting, not at the wider plate edge.
BASE_RIGHT_MID_X_MM = 55.7
MOUNT_HALF_X_MM = 84.0
MOUNT_HALF_Y_MM = 60.0
MOUNT_THICKNESS_MM = 4.0


def default_lightbox_config() -> dict[str, Any]:
    """Default open-front lightbox geometry: transverse midpoint aligns with robot base midpoint (Y=0)."""
    return {
        "calibrated": False,
        "ap_ratio": 0.5,
        "ap_ratio_ci": [0.45, 0.55],
        "g_over_l_ratio": 0.632,
        "g_over_l_ratio_ci": [0.59, 0.68],
        "origin_x_mm": 0.0,
        "origin_y_mm": 0.0,
        "width_mm": 300.0,
        "depth_mm": 260.0,
        "height_mm": 260.0,
        "floor_z_mm": 4.0,
        "g_mm": 164.3,
        "ap_mm": 150.0,
        "yaw_deg": 0.0,
        "wall_thickness_mm": 12.0,
        "floor_thickness_mm": 8.0,
        "threshold_height_mm": 16.0,
        "threshold_depth_mm": 18.0,
        "frame_left_width_mm": 22.0,
        "frame_right_width_mm": 22.0,
        "curtain_drop_mm": 64.0,
        "base_plate_half_x_mm": MOUNT_HALF_X_MM,
        "base_plate_half_y_mm": MOUNT_HALF_Y_MM,
    }


def load_lightbox_config(path: Path = LIGHTBOX_CONFIG_PATH) -> dict[str, Any]:
    cfg = default_lightbox_config()
    if not path.is_file():
        return cfg
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            if "calibrated" in raw:
                cfg["calibrated"] = bool(raw["calibrated"])
            for k in (
                "ap_ratio",
                "g_over_l_ratio",
                "origin_x_mm",
                "origin_y_mm",
                "width_mm",
                "depth_mm",
                "height_mm",
                "floor_z_mm",
                "g_mm",
                "ap_mm",
                "yaw_deg",
                "wall_thickness_mm",
                "floor_thickness_mm",
                "threshold_height_mm",
                "threshold_depth_mm",
                "frame_left_width_mm",
                "frame_right_width_mm",
                "curtain_drop_mm",
                "base_plate_half_x_mm",
                "base_plate_half_y_mm",
            ):
                if k in raw and isinstance(raw[k], (int, float)) and math.isfinite(float(raw[k])):
                    cfg[k] = float(raw[k])
            for k in ("ap_ratio_ci", "g_over_l_ratio_ci"):
                if isinstance(raw.get(k), list) and len(raw[k]) == 2:
                    cfg[k] = [float(raw[k][0]), float(raw[k][1])]
    except Exception:
        pass
    # Older files only measured the upper pedestal. Preserve larger fixtures.
    cfg["base_plate_half_x_mm"] = max(MOUNT_HALF_X_MM, cfg["base_plate_half_x_mm"])
    cfg["base_plate_half_y_mm"] = max(MOUNT_HALF_Y_MM, cfg["base_plate_half_y_mm"])
    return cfg


def save_lightbox_config(cfg: dict[str, Any], path: Path = LIGHTBOX_CONFIG_PATH) -> dict[str, Any]:
    clean = default_lightbox_config()
    clean["calibrated"] = bool(cfg.get("calibrated", False))
    bounds: dict[str, tuple[float, float]] = {
        "ap_ratio": (0.05, 0.95),
        "g_over_l_ratio": (0.05, 3.0),
        "origin_x_mm": (-2000.0, 2000.0),
        "origin_y_mm": (-2000.0, 2000.0),
        "width_mm": (80.0, 2000.0),
        "depth_mm": (80.0, 2000.0),
        "height_mm": (80.0, 2000.0),
        "floor_z_mm": (-500.0, 1000.0),
        "g_mm": (-2000.0, 2000.0),
        "ap_mm": (-2000.0, 2000.0),
        "yaw_deg": (-180.0, 180.0),
        "wall_thickness_mm": (2.0, 80.0),
        "floor_thickness_mm": (2.0, 80.0),
        "threshold_height_mm": (0.0, 120.0),
        "threshold_depth_mm": (2.0, 100.0),
        "frame_left_width_mm": (0.0, 150.0),
        "frame_right_width_mm": (0.0, 150.0),
        "curtain_drop_mm": (0.0, 250.0),
        "base_plate_half_x_mm": (MOUNT_HALF_X_MM, 150.0),
        "base_plate_half_y_mm": (MOUNT_HALF_Y_MM, 150.0),
    }
    for k, (lo, hi) in bounds.items():
        if k in cfg and isinstance(cfg[k], (int, float)) and math.isfinite(float(cfg[k])):
            clean[k] = round(max(lo, min(hi, float(cfg[k]))), 3)
    # 防误标定保护：若勾选 calibrated=True 但宽/深/OP/AP 仍与未标定默认示意值完全一致，强制降级为未标定示意态
    is_unmodified_preview = (
        abs(clean["width_mm"] - 300.0) < 0.05
        and abs(clean["depth_mm"] - 260.0) < 0.05
        and abs(clean["g_mm"] - 164.32) < 0.15
        and (abs(clean["ap_mm"] - 150.0) < 0.15 or abs(clean["ap_mm"] - 79.2) < 0.15)
    )
    if clean["calibrated"] and is_unmodified_preview:
        clean["calibrated"] = False

    if clean["calibrated"]:
        clean["ap_ratio"] = round(clean["ap_mm"] / max(1.0, clean["width_mm"]), 3)
        clean["g_over_l_ratio"] = round(clean["g_mm"] / max(1.0, clean["depth_mm"]), 3)
    else:
        # Uncalibrated preview: derive preview g_mm / ap_mm directly from homography ratios
        clean["ap_mm"] = round(clean["ap_ratio"] * clean["width_mm"], 2)
        clean["g_mm"] = round(clean["g_over_l_ratio"] * clean["depth_mm"], 2)

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(clean, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return clean


def ticks_to_urdf_joints(ticks: list[int | float], cal: dict[str, Any]) -> dict[str, float]:
    """Convert 6 follower servo ticks into URDF revolute radians + symmetric prismatic jaw meters."""
    zeros = cal["zero_ticks"]
    signs = cal["sign"]
    offsets = cal["offset_deg"]

    out: dict[str, float] = {}
    for idx in range(5):
        rad = float(signs[idx]) * (float(ticks[idx]) - float(zeros[idx])) * TICKS_TO_RAD + math.radians(float(offsets[idx]))
        out[f"joint{idx + 1}"] = round(rad, 5)

    g_open = float(cal.get("gripper_open_ticks", 1195))
    g_closed = float(cal.get("gripper_closed_ticks", 2833))
    span = g_closed - g_open if abs(g_closed - g_open) > 1.0 else 1638.0
    # 0.0 = fully open (jaws at URDF default outer position), 1.0 = fully closed (jaws moved inward)
    closed_frac = max(0.0, min(1.0, (float(ticks[5]) - g_open) / span))
    travel = float(cal.get("jaw_max_travel_m", 0.032))
    shift = closed_frac * travel
    # URDF: left_jaw at y=+0.03856 (axis +Y), right_jaw at y=-0.03856 (axis +Y)
    out["left_jaw_joint"] = round(-shift, 5)
    out["right_jaw_joint"] = round(shift, 5)
    out["gripper_open_pct"] = round((1.0 - closed_frac) * 100.0, 1)
    return out


def _rot_axis_matrix(axis: tuple[float, float, float], angle: float) -> np.ndarray:
    ax = np.array(axis, dtype=np.float64)
    norm = float(np.linalg.norm(ax))
    if norm < 1e-12 or abs(angle) < 1e-12:
        return np.eye(4, dtype=np.float64)
    x, y, z = ax / norm
    c = math.cos(angle)
    s = math.sin(angle)
    C = 1.0 - c
    m = np.eye(4, dtype=np.float64)
    m[0, 0] = x * x * C + c
    m[0, 1] = x * y * C - z * s
    m[0, 2] = x * z * C + y * s
    m[1, 0] = y * x * C + z * s
    m[1, 1] = y * y * C + c
    m[1, 2] = y * z * C - x * s
    m[2, 0] = z * x * C - y * s
    m[2, 1] = z * y * C + x * s
    m[2, 2] = z * z * C + c
    return m


def _trans_matrix(xyz: tuple[float, float, float]) -> np.ndarray:
    m = np.eye(4, dtype=np.float64)
    m[0, 3], m[1, 3], m[2, 3] = xyz
    return m


# Exact kinematic chain from studio/assets/urdf/nexarm.urdf (meters, Z-up)
_URDF_CHAIN: tuple[tuple[str, tuple[float, float, float], tuple[float, float, float]], ...] = (
    ("joint1", (0.00042383, 0.0, 0.071003), (0.0, 0.0, -1.0)),
    ("joint2", (-0.00041844, 0.03728, 0.039446), (0.0, 1.0, 0.0)),
    ("joint3", (0.0348, -0.01893, 0.22535), (0.0, 1.0, 0.0)),
    ("joint4", (0.027316, 0.0, -0.14239), (0.0, 1.0, 0.0)),
    ("joint5", (0.049832, -0.018351, -0.00031098), (0.99998, 0.0, -0.0060546)),
)
_GRIPPER_TIP_OFFSET = (0.085, 0.0, -0.013)


def compute_tcp_pose(
    urdf_joints: dict[str, float], *, tool_offset: tuple[float, float, float] = _GRIPPER_TIP_OFFSET
) -> dict[str, float]:
    """Compute exact 3D TCP position (mm, origin at base right-edge midpoint) & orientation (deg)."""
    T = np.eye(4, dtype=np.float64)
    for jname, xyz, axis in _URDF_CHAIN:
        T = T @ _trans_matrix(xyz) @ _rot_axis_matrix(axis, float(urdf_joints.get(jname, 0.0)))
    T = T @ _trans_matrix(tool_offset)

    R = T[:3, :3]
    sy = math.hypot(float(R[0, 0]), float(R[1, 0]))
    if sy > 1e-6:
        roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
        pitch = math.atan2(float(-R[2, 0]), sy)
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    else:
        roll = math.atan2(float(-R[1, 2]), float(R[1, 1]))
        pitch = math.atan2(float(-R[2, 0]), sy)
        yaw = 0.0

    return {
        "x_mm": round(float(T[0, 3]) * 1000.0 - BASE_RIGHT_MID_X_MM, 1),
        "y_mm": round(float(T[1, 3]) * 1000.0, 1),
        "z_mm": round(float(T[2, 3]) * 1000.0, 1),
        "roll_deg": round(math.degrees(roll), 1),
        "pitch_deg": round(math.degrees(pitch), 1),
        "yaw_deg": round(math.degrees(yaw), 1),
    }


def v1_joint_limits(cfg: dict[str, Any]) -> list[tuple[int, int]]:
    """Exclude the V1 protocol's invalid endpoints without rewriting calibration."""
    limits = [(max(1, lo), min(4094, hi)) for lo, hi in qt.get_joint_limits(cfg)]
    if any(lo > hi for lo, hi in limits):
        raise ValueError("关节限位超出从臂可用范围 1–4094")
    return limits


def compute_limit_status(ticks: list[int], joint_limits: list[tuple[int, int]]) -> list[str]:
    """Return per-joint status: 'ok' | 'warn' (within 50 ticks of custom limit) | 'limit' (at/beyond custom limit)."""
    out: list[str] = []
    for idx, (val, (lo, hi)) in enumerate(zip(ticks, joint_limits, strict=False)):
        # 未启用人为软限位（全行程 0~4095）或夹爪物理末端不报软限位告警
        if (idx < 5 and lo <= 0 and hi >= 4095) or idx == 5:
            out.append("ok")
        elif (lo > 0 and val <= lo) or (hi < 4095 and val >= hi):
            out.append("limit")
        elif (lo > 0 and (val - lo) <= 50) or (hi < 4095 and (hi - val) <= 50):
            out.append("warn")
        else:
            out.append("ok")
    return out


# ============================================================================
# 单宿主总线管理器（状态机 + 40Hz 遥测 + 运动执行引擎）
# ============================================================================


@dataclass
class TelemetrySnapshot:
    ts: float = 0.0
    state: str = "DISCONNECTED"
    sync_mode: str = "unknown"
    estop: bool = False
    torque_enabled: bool = False
    torque_verified: bool = False
    torque_requested: bool | None = None
    follower_connected: bool = False
    leader_connected: bool = False
    follower_port: str = ""
    leader_port: str = ""
    poll_hz: float = 0.0
    latency_ms: float = 0.0
    follower_ticks: list[int] = field(default_factory=lambda: [1024, 3120, 1024, 2048, 2048, 2600])
    commanded_ticks: list[int] | None = None
    leader_ticks: list[int] | None = None
    leader_mapped: list[int] | None = None
    urdf_joints: dict[str, float] = field(default_factory=dict)
    commanded_urdf_joints: dict[str, float] | None = None
    tcp: dict[str, float] = field(default_factory=lambda: {"x_mm": 0.0, "y_mm": 0.0, "z_mm": 0.0, "roll_deg": 0.0, "pitch_deg": 0.0, "yaw_deg": 0.0})
    limit_status: list[str] = field(default_factory=lambda: ["ok"] * JOINT_COUNT)
    joint_limits: list[list[int]] = field(default_factory=lambda: [list(p) for p in qt.DEFAULT_FOLLOWER_JOINT_LIMITS])
    motion_label: str = ""
    motion_progress: float = 0.0
    record_frames: int = 0
    record_fps: float = 0.0
    telemetry_stale: bool = False
    consecutive_errors: int = 0
    error: str = ""
    last_motion_report: dict[str, Any] | None = None
    last_test_report: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ts": round(self.ts, 3),
            "state": self.state,
            "sync_mode": self.sync_mode,
            "estop": self.estop,
            "torque_enabled": self.torque_enabled,
            "torque_verified": self.torque_verified,
            "torque_requested": self.torque_requested,
            "follower_connected": self.follower_connected,
            "leader_connected": self.leader_connected,
            "follower_port": self.follower_port,
            "leader_port": self.leader_port,
            "poll_hz": round(self.poll_hz, 1),
            "latency_ms": round(self.latency_ms, 1),
            "follower_ticks": list(self.follower_ticks),
            "commanded_ticks": list(self.commanded_ticks) if self.commanded_ticks is not None else None,
            "leader_ticks": list(self.leader_ticks) if self.leader_ticks is not None else None,
            "leader_mapped": list(self.leader_mapped) if self.leader_mapped is not None else None,
            "urdf_joints": dict(self.urdf_joints),
            "commanded_urdf_joints": dict(self.commanded_urdf_joints) if self.commanded_urdf_joints is not None else None,
            "tcp": dict(self.tcp),
            "limit_status": list(self.limit_status),
            "joint_limits": [list(p) for p in self.joint_limits],
            "motion_label": self.motion_label,
            "motion_progress": round(self.motion_progress, 3),
            "record_frames": self.record_frames,
            "record_fps": round(self.record_fps, 1),
            "telemetry_stale": self.telemetry_stale,
            "consecutive_errors": self.consecutive_errors,
            "error": self.error,
            "last_motion_report": dict(self.last_motion_report) if self.last_motion_report is not None else None,
            "last_test_report": dict(self.last_test_report) if self.last_test_report is not None else None,
        }


@dataclass
class _SerialHealth:
    """A timestamp always records a valid reply, never a successful write or UI push."""

    last_reply: float | None = None
    last_passive_check: float = 0.0
    disconnects: int = 0
    error: str = ""

    def received(self) -> None:
        self.last_reply = time.monotonic()
        self.error = ""

    def lost(self, reason: str) -> None:
        self.disconnects += 1
        self.error = reason

    def public(self, port: str, connected: bool, now: float) -> dict[str, Any]:
        age_ms = None if self.last_reply is None else max(0, int((now - self.last_reply) * 1000))
        if not connected:
            state = "offline"
        elif age_ms is None:
            state = "unknown"
        elif self.error:
            state = "stale"
        elif age_ms > 2000:
            state = "unknown" if now - self.last_passive_check < 2 else "stale"
        else:
            state = "online"
        return dict(port=port, connected=connected, state=state, age_ms=age_ms,
                    disconnects=self.disconnects, error=self.error)


def _serial_removed(exc: Exception) -> bool:
    # NexArmMotorsBus wraps serial exceptions in RuntimeError. A mere missed
    # reply (including a timeout from the AT32) cannot prove unplugging.
    cause: BaseException = exc
    if isinstance(exc.__cause__, OSError):
        cause = exc.__cause__
    return isinstance(cause, OSError) and not isinstance(cause, TimeoutError)


def _check_open_handle(device: Any) -> None:
    """Check the existing OS handle without consuming input or sending any protocol frame."""
    if not getattr(device, "is_connected", True):
        raise ConnectionError("串口句柄已关闭")
    # PySerial's is_open can remain true after unplug. in_waiting invokes the
    # driver's queue query, which raises if the serial handle was removed.
    _ = getattr(device, "has_pending_input", False)


class TakeoverBlocked(RuntimeError):
    """Carry only the rejected sample to the request's audit record."""

    def __init__(self, report: dict[str, Any]) -> None:
        super().__init__(report["message"])
        self.report = report


class NexArmBusManager:
    """Thread-safe single-owner manager for NexArm Follower & Leader serial buses."""

    def __init__(
        self,
        *,
        config_path: Path = qt.DEFAULT_SORTING_CONFIG,
        traj_dir: Path = qt.DEFAULT_TRAJ_DIR,
        cal_path: Path = URDF_CALIBRATION_PATH,
        lightbox_path: Path = LIGHTBOX_CONFIG_PATH,
        bus_factory: Callable[..., Any] = NexArmMotorsBus,
        log_callback: Callable[[str, str], None] | None = None,
        fault_log_dir: Path | None = None,
        save_fault_snapshots: bool = False,
    ) -> None:
        self.config_path = config_path
        self.traj_dir = traj_dir
        self.cal_path = cal_path
        self.lightbox_path = lightbox_path
        self._bus_factory = bus_factory
        self._log_cb = log_callback
        self._fault_log_dir: Path | None = fault_log_dir
        self._save_fault_snapshots: bool = bool(save_fault_snapshots)

        self._lock = threading.RLock()
        self._serial_lock = threading.RLock()
        self._leader_io = threading.Lock()
        self._leader_health = _SerialHealth()
        self._follower_health = _SerialHealth()
        self._v1: FollowerLink | None = None
        self._pages: dict[str, PulseWindow] = {}
        self._handover: Handover | None = None
        self._handover_error = ""
        # A valid position can clear a read failure even while a stop remains latched.
        self._position_error = ""
        self._ended_handovers: deque[tuple[str, str]] = deque(maxlen=64)
        self._stops_pending = 0
        self._link_lock = threading.Lock()
        self._stop_motion_event = threading.Event()
        self._estop_requested = threading.Event()
        self._stop_record_event = threading.Event()
        self._shutdown_event = threading.Event()
        self._motion_gen: int = 0
        self._measurement_arrival: tuple[int, float, dict[str, Any]] | None = None
        self._manual_reads = 0
        self._active_cancel_event: threading.Event | None = None
        self._feedback_trace: deque[dict[str, Any]] = deque(maxlen=FEEDBACK_TRACE_LEN)
        self._last_fault_snapshot: dict[str, Any] | None = None
        self._fault_writer_thread: threading.Thread | None = None
        self._fault_write_lock = threading.Lock()

        self._follower_bus: Any | None = None
        self._leader_bus: Any | None = None
        self._motion_thread: threading.Thread | None = None
        self._poll_thread: threading.Thread | None = None
        self._leader_thread: threading.Thread | None = None
        self._last_record_result: dict[str, Any] = {"saved": False}

        ports = qt.resolve_ports_from_yaml()
        cfg = qt.load_sorting_config(self.config_path)
        self._calibration = load_urdf_calibration(self.cal_path)
        self._lightbox_config = load_lightbox_config(self.lightbox_path)

        self._baudrate: int = int(ports["baudrate"])
        self._snapshot = TelemetrySnapshot(
            ts=time.time(),
            state="DISCONNECTED",
            sync_mode="unknown",
            follower_port=str(ports["follower_port"]),
            leader_port=str(ports["leader_port"]),
            joint_limits=[list(p) for p in v1_joint_limits(cfg)],
        )
        self._refresh_kinematics_unlocked(self._snapshot.follower_ticks)

    # ------------------------------------------------------------------------
    # 日志与配置
    # ------------------------------------------------------------------------

    def _emit_log(self, msg: str, level: str = "info") -> None:
        if self._log_cb is not None:
            try:
                self._log_cb(msg, level)
            except Exception:
                pass

    def open_page(self, page_id: str) -> PulseWindow:
        with self._lock:
            if self._handover and self._handover.page.page_id == page_id:
                self._abort_handover("控制页面已重新连接，本次切换已取消")
            page = PulseWindow(page_id)
            self._pages[page_id] = page
            return page

    def close_page(self, page: PulseWindow) -> None:
        with self._lock:
            if self._pages.get(page.page_id) is page:
                del self._pages[page.page_id]
            if self._handover and self._handover.page is page:
                self._abort_handover("控制页面连接中断，本次切换已取消")

    def _finish_handover(self) -> None:
        """Called under the state lock. Invalidate late continuations before releasing it."""
        operation, self._handover = self._handover, None
        if operation:
            self._ended_handovers.append((operation.page.page_id, operation.key))
            if operation.timer:
                operation.timer.cancel()

    def _abort_handover(self, reason: str) -> None:
        """Caller holds _lock, possibly on the WebSocket loop. Never wait for serial here."""
        operation = self._handover
        if not operation:
            return
        needs_stop = operation.in_flight or (self._v1 and self._v1.status.authorized)
        self._finish_handover()
        self._snapshot.error = self._handover_error = reason
        if needs_stop:
            # Latch synchronously so neither a queued write nor a late reply can resume.
            self._latch_stop(pending=True)
            threading.Thread(target=self._send_latched_stop, name="handover-stop", daemon=True).start()
        self._emit_log(reason, "warn")

    def _expire_handover(self, operation: Handover) -> None:
        with self._lock:
            if self._handover is operation:
                self._abort_handover("切换超时，请核对两臂状态后重新确认")

    def cancel_handover(self, handover_id: str, page_id: str) -> None:
        with self._lock:
            operation = self._handover
            if operation is None:
                # Cancel may reach the server before a delayed initial request.
                self._ended_handovers.append((page_id, handover_id))
                return
            if operation.key != handover_id or operation.page.page_id != page_id:
                raise RuntimeError("只能取消本页发起的这次切换")
            self._abort_handover("已取消切换，请核对当前控制方式")

    def fail_handover(self, handover_id: str | None, page_id: str | None, session: int | None, reason: str) -> None:
        """A rejected owner step after power must not leave an armed listener waiting."""
        with self._lock:
            operation = self._handover
            if (operation and operation.key == handover_id and operation.page.page_id == page_id
                    and self._v1 and session == self._v1.session):
                self._abort_handover(reason)

    def _handover_step(
        self, action: str, link: FollowerLink, handover_id: str | None, page_id: str | None, token: str | None
    ) -> Handover | None:
        """Admit only the owner's next step under _lock. Never hold a serial lock across HTTP calls."""
        operation = self._handover
        if not operation and not handover_id:
            return None
        if not handover_id or not page_id or page_id not in self._pages:
            raise RuntimeError("控制方式正在切换，请在发起切换的页面操作")
        page = self._pages[page_id]
        self._check_page_frame(link, page_id, token)
        if operation:
            if operation.key != handover_id or operation.page is not page or operation.in_flight:
                raise RuntimeError("控制方式正在切换，请勿重复操作")
            expected = "follow" if operation.wireless and link.status.authorized else "power"
            if action != expected or link.status.mode != ("listening" if operation.wireless else "pc"):
                raise RuntimeError("切换步骤已变化，请重新核对")
            if operation.expired(link):
                raise RuntimeError("切换超时，请重新确认")
            operation.in_flight = True
            return operation
        if action not in ("listen", "pc") or (page_id, handover_id) in self._ended_handovers:
            raise RuntimeError("这次切换已结束，请重新确认")
        if (action == "listen" and link.status.mode == "following") or (action == "pc" and link.status.mode == "pc"):
            raise RuntimeError("从臂已在所选控制方式下，请核对当前状态")
        operation = Handover(handover_id, page, wireless=action == "listen")
        operation.timer = threading.Timer(HANDOVER_TIMEOUT, self._expire_handover, args=(operation,))
        operation.timer.daemon = True
        self._handover = operation
        operation.timer.start()
        return operation

    def _check_handover(self, operation: Handover | None, link: FollowerLink) -> None:
        if operation and (self._handover is not operation or operation.expired(link)):
            raise RuntimeError("切换已取消或超时，请重新确认")

    def owns_control(self, page_id: str | None) -> bool:
        with self._lock:
            if self._handover and self._handover.page.page_id != page_id:
                return False
            link = self._v1
            # A board-owned radio session can be stopped from a reconnected
            # page. A new PC lease still belongs to the initiating page only.
            return not link or link.status.independent or not link.status.authorized or link.page_id == page_id

    def _check_page_frame(self, link: FollowerLink, page_id: str | None, token: str | None) -> None:
        """Check command provenance under _lock, without acknowledging a heartbeat."""
        if not self.owns_control(page_id):
            raise RuntimeError("请在本次申请上电的页面操作")
        if page_id is None and token is None:
            return  # Original API clients without a browser session.
        page = self._pages.get(page_id) if page_id else None
        if not page or not token or page.sent_at(link.session, token) is None:
            raise RuntimeError("从臂状态已变化或过期，请等待位置更新后重试")

    def get_snapshot(self, page: PulseWindow | None = None) -> dict[str, Any]:
        with self._lock:
            link = self._v1
            snap = {**self._snapshot.to_dict(), "firmware": link.public() if link else None}
            snap["handover_pending"] = self._handover is not None
            snap["error"] = snap["error"] or self._handover_error or self._position_error
            if page and link and not self._snapshot.estop:
                owner = self._pages.get(page.page_id) is page and self.owns_control(page.page_id)
                snap["pulse_owner"] = owner
                if owner and not link.expired() and not (self._handover and self._handover.expired(link)):
                    snap["pulse_token"] = page.issue(link.session)
            return snap

    def usb_diagnostics(self) -> dict[str, dict[str, Any]]:
        """Read only the cached link state. Never enumerate ports or send a probe."""
        with self._lock:
            now = time.monotonic()
            snap = self._snapshot
            return {
                "leader": self._leader_health.public(snap.leader_port, snap.leader_connected, now),
                "follower": self._follower_health.public(snap.follower_port, snap.follower_connected, now),
            }

    def get_calibration(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._calibration)

    def update_calibration(self, cal: dict[str, Any]) -> dict[str, Any]:
        saved = save_urdf_calibration(cal, self.cal_path)
        with self._lock:
            self._calibration = saved
            self._measurement_arrival = None
            self._refresh_kinematics_unlocked(self._snapshot.follower_ticks)
            if self._snapshot.commanded_ticks is not None:
                self._refresh_commanded_unlocked(self._snapshot.commanded_ticks)
        self._emit_log("已保存 URDF 数字孪生零位校准参数。", "ok")
        return saved

    def get_lightbox_config(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._lightbox_config)

    def update_lightbox_config(self, cfg: dict[str, Any]) -> dict[str, Any]:
        saved = save_lightbox_config(cfg, self.lightbox_path)
        with self._lock:
            self._lightbox_config = saved
        state_lbl = "已实测标定" if saved["calibrated"] else "未标定示意模式"
        self._emit_log(f"已更新 3D 灯箱边界配置（{state_lbl}）。", "ok")
        return saved

    def _refresh_commanded_unlocked(self, ticks: list[int | float] | None) -> None:
        """Update commanded target pose separately from actual measured follower_ticks."""
        if ticks is None:
            self._snapshot.commanded_ticks = None
            self._snapshot.commanded_urdf_joints = None
            return
        clean = [int(round(v)) for v in ticks[:JOINT_COUNT]]
        self._snapshot.commanded_ticks = clean
        self._snapshot.commanded_urdf_joints = ticks_to_urdf_joints(clean, self._calibration)

    def reload_config_limits(self) -> list[tuple[int, int]]:
        cfg = qt.load_sorting_config(self.config_path)
        limits = v1_joint_limits(cfg)
        with self._lock:
            self._snapshot.joint_limits = [list(p) for p in limits]
        return limits

    def begin_port_probe(self) -> None:
        with self._lock:
            if (self._snapshot.state != "DISCONNECTED"
                    or self._estop_requested.is_set() or self._shutdown_event.is_set()):
                raise RuntimeError("请在未急停且串口已断开的状态下识别")

    def update_ports(self, follower_port: str | None = None, leader_port: str | None = None) -> tuple[str, str]:
        """Update configured follower/leader COM ports in manager state."""
        with self._lock:
            if follower_port and follower_port.strip():
                if self._snapshot.follower_port != follower_port.strip():
                    self._follower_health.last_reply = None
                    self._follower_health.error = ""
                self._snapshot.follower_port = follower_port.strip()
            if leader_port and leader_port.strip():
                if self._snapshot.leader_port != leader_port.strip():
                    self._leader_health.last_reply = None
                    self._leader_health.error = ""
                self._snapshot.leader_port = leader_port.strip()
            return self._snapshot.follower_port, self._snapshot.leader_port

    def _refresh_kinematics_unlocked(self, ticks: list[int]) -> None:
        self._snapshot.follower_ticks = [int(v) for v in ticks]
        urdf = ticks_to_urdf_joints(ticks, self._calibration)
        self._snapshot.urdf_joints = urdf
        self._snapshot.tcp = compute_tcp_pose(urdf)
        limits = [(int(p[0]), int(p[1])) for p in self._snapshot.joint_limits]
        self._snapshot.limit_status = compute_limit_status(ticks, limits)

    # ------------------------------------------------------------------------
    # 生命周期：启动/连接/断开/外部任务礼让
    # ------------------------------------------------------------------------

    def start_background_poll(self) -> None:
        if self._leader_bus is not None and (self._leader_thread is None or not self._leader_thread.is_alive()):
            self._leader_thread = threading.Thread(target=self._leader_poll_loop, name="nexarm-leader", daemon=True)
            self._leader_thread.start()
        if self._poll_thread is not None and self._poll_thread.is_alive():
            return
        self._poll_thread = threading.Thread(target=self._poll_loop, name="nexarm-telemetry", daemon=True)
        self._poll_thread.start()

    def prepare_shutdown(self) -> None:
        """Stop host-owned work, leaving the OEM controls and independent follow alone."""
        self._shutdown_event.set()
        with self._lock:
            link = self._v1
            if not link or link.status.mode == "locked" or link.status.independent:
                return
        self.estop()

    def shutdown(self) -> None:
        self._shutdown_event.set()
        self._stop_motion_event.set()
        self._stop_record_event.set()
        if self._motion_thread is not None and self._motion_thread.is_alive():
            self._motion_thread.join(timeout=2.0)
        self.disconnect()

    def connect(
        self,
        follower_port: str | None = None,
        leader_port: str | None = None,
        *,
        connect_leader: bool = False,
        confirmed_pc: bool = False,
        firmware_v1: bool = True,
    ) -> dict[str, Any]:
        """Only a verified V1 follower can acquire a Studio session."""
        if firmware_v1 is not True or confirmed_pc is not False:
            raise RuntimeError("从臂与工控台不兼容，无法连接")
        if not self._link_lock.acquire(blocking=False):
            raise RuntimeError("串口交接中，请勿重复操作")
        try:
            with self._lock:
                if self._snapshot.estop or self._shutdown_event.is_set():
                    raise RuntimeError("急停或关停期间禁止重新连接")
                if self._snapshot.state not in ("DISCONNECTED", "IDLE_MONITOR"):
                    raise RuntimeError("请先停止当前运动或外部任务")
                if self._v1 is not None:
                    raise RuntimeError("请先断开当前从臂")
                f_port = (self._snapshot.follower_port if follower_port is None else follower_port).strip()
                l_port = (self._snapshot.leader_port if leader_port is None else leader_port).strip()
                if not f_port or (connect_leader and not l_port):
                    raise RuntimeError("缺少连接端口，请先智能探测或手动指定串口")
                if f_port.upper() == l_port.upper():
                    raise RuntimeError("请检查主从串口，两个端口不能相同")
                generation = self._motion_gen
            self.disconnect()
            self.reload_config_limits()
            with self._lock:
                self.update_ports(f_port, l_port)
                if not l_port:
                    self._snapshot.leader_port = ""
                    self._leader_health.last_reply = None
                    self._leader_health.error = ""
                self._snapshot.sync_mode = "unknown"

            def check() -> None:
                if self._estop_requested.is_set() or self._shutdown_event.is_set() or generation != self._motion_gen:
                    raise RuntimeError("连接已取消")

            # No reset, torque change, or alignment. A timeout is not a role identifier.
            with self._serial_lock:
                f_bus = l_bus = None
                try:
                    check()
                    f_bus = self._bus_factory(port=f_port, baudrate=self._baudrate)
                    f_bus.connect()
                    check()
                    board = BoardStatus.read(f_bus)
                    check()
                    pos = None
                    if not board.factory_control:
                        try:
                            pos = f_bus.read_positions(retries=1)
                        except (RuntimeError, OSError):
                            # USB-only operation can identify V1 without powered servos.
                            pass
                    if pos is not None and not qt.is_pose_sane(pos):
                        raise RuntimeError(f"从臂 {f_port} 位置数据异常")
                    l_pos = None
                    if connect_leader:
                        check()
                        l_bus = self._bus_factory(port=l_port, baudrate=self._baudrate)
                        l_bus.connect()
                        if l_bus.listen_identity()[0] != "leader":
                            raise RuntimeError(f"{l_port} 未收到示教器位置日志，不能确认为主臂")
                        check()
                        l_pos = l_bus.read_positions(retries=2)
                        if not qt.is_pose_sane(l_pos):
                            raise RuntimeError(f"主臂 {l_port} 位置数据异常")
                    with self._lock:
                        check()
                        if pos is not None:
                            self._refresh_kinematics_unlocked(pos)
                        snap = self._snapshot
                        if l_pos is not None:
                            self._leader_health.received()
                            snap.leader_ticks = [int(v) for v in l_pos]
                            snap.leader_mapped = map_leader_to_follower(l_pos)
                        self._follower_bus, self._leader_bus = f_bus, l_bus
                        snap.follower_connected = True
                        snap.leader_connected = l_bus is not None
                        snap.ts = time.time()
                        snap.telemetry_stale = pos is None
                        snap.consecutive_errors = 0
                        snap.error = ""
                        self._position_error = (
                            "未收到从臂位置，请检查舵机供电和连接" if pos is None and not board.factory_control else ""
                        )
                        # Rejoin an independent radio session read-only. Never
                        # adopt a previous host's PC or pending power lease.
                        if board.mode not in ("locked", "idle") and not board.independent:
                            board = self._unknown_v1()
                            snap.error = "检测到上次控制尚未结束，请先点击急停"
                        self._publish_v1(board)
                except Exception as exc:
                    for dev in (l_bus, f_bus):
                        if dev is not None:
                            try:
                                dev.disconnect()
                            except Exception:
                                pass
                    with self._lock:
                        self._snapshot.error = f"连接 {l_port if l_bus is not None else f_port} 失败 · {device_error(exc)}"
                        failed = self._leader_health if l_bus is not None else self._follower_health
                        failed.error = self._snapshot.error
                    self._emit_log(self._snapshot.error, "err")
                    return self.get_snapshot()
            if board.immediate_follow:
                self._emit_log("主从模式无几何防碰撞，跟随不额外限速。接管后立即跟随主臂，姿态差大时可能突然动作。", "warn")
            elif board.direct_follow:
                self._emit_log("从臂支持直接跟随。主从模式无几何防碰撞，完成渐进接管后跟随不额外限速。", "warn")
            elif board.gradual_supported:
                # Warm the model once outside the serial lock and before accepting a
                # handover. Cold MuJoCo compilation can exceed the UI receipt lease.
                try:
                    from .takeover import warmup_takeover

                    warmup_takeover(self.get_calibration())
                except Exception as exc:
                    self._emit_log(f"暂时无法检查主从接管路径 · {device_error(exc)}", "warn")
            if board.factory_control:
                self._emit_log("原厂控制 · 工控台未接管。连接只查询状态。", "info")
            elif board.independent:
                self._emit_log("已连接正在独立跟随的从臂。关闭页面或断开串口不会停止跟随。", "warn")
            self.start_background_poll()
            self._emit_log(f"已连接从臂 {f_port}，已核对设备，未改变控制方式或力矩。", "ok")
            return self.get_snapshot()
        finally:
            self._link_lock.release()

    def disconnect(self) -> dict[str, Any]:
        link = self._v1
        if link is not None and link.status.mode != "locked" and not link.status.independent:
            self.estop()
        if link is not None and link.status.independent:
            self._emit_log("已请求释放串口，从臂仍独立跟随。断开后无法通过工控台急停。", "warn")
        self._stop_motion_event.set()
        self._stop_record_event.set()
        if self._motion_thread is not None and self._motion_thread.is_alive() and threading.current_thread() is not self._motion_thread:
            self._motion_thread.join(timeout=2.0)

        with self._serial_lock:
            if self._follower_bus is not None:
                try:
                    self._follower_bus.disconnect()
                except Exception:
                    pass
                self._follower_bus = None
        # Never block the follower heartbeat / stop exchange on an idle leader read.
        with self._leader_io:
            if self._leader_bus is not None:
                self._release_leader(self._leader_bus)

        with self._lock:
            if self._v1 is not None:
                self._v1 = None
                self._snapshot.torque_enabled = False
            self._snapshot.follower_connected = False
            self._position_error = ""
            self._snapshot.sync_mode = "unknown"
            self._snapshot.torque_requested = None
            self._snapshot.torque_verified = False
            self._snapshot.last_motion_report = None
            self._snapshot.commanded_ticks = None
            self._snapshot.commanded_urdf_joints = None
            self._snapshot.leader_connected = False
            self._snapshot.leader_ticks = None
            self._snapshot.leader_mapped = None
            self._snapshot.state = "ESTOP" if self._snapshot.estop else "DISCONNECTED"
            if not self._snapshot.estop:
                self._snapshot.motion_label = ""
            self._snapshot.motion_progress = 0.0
        return self.get_snapshot()

    @staticmethod
    def _unknown_v1() -> BoardStatus:
        return BoardStatus("unknown", 7, False, False, False, 2, b"")

    def _publish_v1(self, status: BoardStatus, mac: str = "", *, page_id: str | None = None) -> None:
        """Commit an acknowledged transition under _lock. Invalidate old UI operations."""
        prior = self._v1
        self._measurement_arrival = None
        self._v1 = FollowerLink(status, mac=mac, page_id=page_id)
        if status.mode != "unknown":
            self._follower_health.received()
        # Listening -> following rotates the session, not the page or its deadline.
        if status.authorized and not status.independent and prior and prior.status.authorized:
            self._v1.page_id = prior.page_id
            self._v1.pulse_at = prior.pulse_at
            self._v1.last_page_ack = prior.last_page_ack
        snap = self._snapshot
        snap.sync_mode = {"pc": "pc", "following": "espnow"}.get(status.mode, "unknown")
        snap.estop = status.mode in ("locked", "unknown") and not status.factory_control
        snap.state = "ESTOP" if snap.estop else "IDLE_MONITOR"
        snap.torque_enabled = status.authorized
        snap.torque_requested = True if status.authorized else None
        snap.torque_verified = False
        self._refresh_commanded_unlocked(None)
        if snap.estop:
            self._estop_requested.set()
            if status.detail:
                snap.error = status.detail
            snap.motion_label = ("从臂已锁定 · " + (status.detail or REASONS[status.fault]) if status.mode == "locked"
                                 else "本地已停止发送命令，从臂未确认急停")
        else:
            self._estop_requested.clear()
            self._handover_error = ""
            self._stop_motion_event.clear()
            snap.motion_label = ""
            snap.motion_progress = 0.0

    def follower_pulse(self, session: int, page_id: str | None = None, token: str | None = None) -> bool:
        with self._lock:
            link = self._v1
            if (not link or link.session != session or self._snapshot.estop
                    or self._estop_requested.is_set() or self._shutdown_event.is_set() or link.expired()):
                return False
            if not self.owns_control(page_id):
                return False
            if self._handover and self._handover.expired(link):
                self._abort_handover("切换超时或控制页面已离线，请重新确认")
                return False
            if page_id is not None:
                page = self._pages.get(page_id)
                sent = page.sent_at(session, token) if page and token else None
                # Queueing, a duplicate ACK or an old socket must never extend a lease.
                if sent is None or sent <= link.pulse_at:
                    return False
                link.pulse_at = sent
            elif token is None:
                # Compatibility for API clients that also enabled torque without a page.
                link.pulse_at = time.perf_counter()
            else:
                return False
            link.last_page_ack = link.pulse_at
            return True

    def _retire_follower(self, device: Any, exc: Exception) -> None:
        """Caller holds the serial lock. A dead USB session cannot be reused or unlocked."""
        with self._lock:
            if device is None or device is not self._follower_bus:
                return
            if not self._snapshot.estop:
                self._latch_stop()
            self._v1 = None
            self._follower_bus = None
            snap = self._snapshot
            snap.follower_connected = False
            snap.telemetry_stale = True
            snap.sync_mode = "unknown"
            snap.torque_enabled = snap.torque_verified = False
            snap.torque_requested = None
            snap.poll_hz = 0
            snap.motion_label = "从臂串口已断开，现场确认停止后重新识别"
            snap.error = f"{snap.motion_label} · {device_error(exc)}"
            self._follower_health.lost(snap.error)
        try:
            device.disconnect()
        except Exception:
            pass
        self._emit_log("从臂串口已断开，工控台无法确认急停或停止独立跟随，请现场确认。", "err")

    def _monitor_locked(self, link: FollowerLink) -> None:
        """While latched, never query the board, renew control, or adopt a new session."""
        with self._lock:
            if (self._stops_pending or not self._snapshot.estop
                    or time.monotonic() - self._follower_health.last_passive_check < 0.5):
                return
        with self._serial_lock:
            if (link is not self._v1 or self._link_lock.locked() or self._stops_pending
                    or self._shutdown_event.is_set() or not self._snapshot.estop):
                return
            device = self._follower_bus
            with self._lock:
                self._follower_health.last_passive_check = time.monotonic()
            try:
                _check_open_handle(device)
            except Exception as exc:
                if _serial_removed(exc):
                    self._retire_follower(device, exc)
                    return
                with self._lock:
                    self._follower_health.error = f"从臂串口状态未知 · {device_error(exc)}"
                    self._snapshot.telemetry_stale = True

    def _service_v1(self) -> None:
        """Service the lease during both idle telemetry and active motion."""
        link = self._v1
        if link is None or self._link_lock.locked():
            return
        if self._estop_requested.is_set():
            self._monitor_locked(link)
            return
        with self._lock:
            if link is self._v1 and self._handover and self._handover.expired(link):
                self._abort_handover("切换超时或控制页面已离线，请重新确认")
                return
        if time.monotonic() - link.checked_at < HEARTBEAT_INTERVAL:
            return
        with self._serial_lock:
            if (link is not self._v1 or self._estop_requested.is_set() or self._link_lock.locked()
                    or self._shutdown_event.is_set()):
                return
            try:
                current = link.status
                active = current.authorized and not current.independent and current.mode in ("pc", "following")
                if link.expired():
                    raise RuntimeError("控制页面已失去响应，请检查浏览器和连接")
                device = self._follower_bus
                status = BoardStatus.read(device, HEARTBEAT) if active else BoardStatus.read(device)
                with self._lock:
                    self._follower_health.received()
                if status.factory_control and (current.independent or current.factory_control):
                    # A reboot can return an autonomous follower to the OEM
                    # controls. Do not replay the old session or send a stop.
                    with self._lock:
                        if link is self._v1 and not self._estop_requested.is_set():
                            if status != current:
                                self._publish_v1(status)
                            self._v1.checked_at = time.monotonic()
                            self._snapshot.telemetry_stale = True
                            self._snapshot.error = ""
                            self._position_error = ""
                    return
                if status.mode == "locked" and not status.factory_control:
                    self._latch_stop()
                    with self._lock:
                        self._publish_v1(status)
                    self._emit_log(self._snapshot.motion_label, "err")
                    return
                status.expect(current.mode, current.authorized)
                link.check_capabilities(status)
                with self._lock:
                    if link is self._v1 and not self._estop_requested.is_set():
                        link.status = status
                        link.checked_at = time.monotonic()
                        if active:
                            link.heartbeat_at = link.checked_at
            except Exception as exc:
                if link is self._v1 and not self._estop_requested.is_set():
                    if current.independent or current.factory_control:
                        if _serial_removed(exc):
                            self._retire_follower(self._follower_bus, exc)
                            return
                        # A failed monitoring query cannot stop a board-owned
                        # control session. Keep the serial stop button available.
                        with self._lock:
                            link.checked_at = time.monotonic()
                            self._snapshot.telemetry_stale = True
                            self._snapshot.error = f"从臂状态未更新 · {device_error(exc)}"
                            self._follower_health.error = self._snapshot.error
                    else:
                        self._v1_fail(exc)

    def _v1_fail(self, exc: Exception, context: str = "从臂操作失败") -> None:
        self.estop()
        self._report_v1_failure(exc, context)

    def _report_v1_failure(self, exc: Exception, context: str) -> None:
        with self._lock:
            self._snapshot.error = f"{context} · {device_error(exc)}"
        self._emit_log(self._snapshot.error, "err")

    def _inspect_takeover(self, board: BoardStatus, start: list[int], target: list[int]) -> dict[str, Any]:
        """Only a board capability may select direct follow. No preview is an authorization."""
        sample = {"start": start, "target": target, "sampled_at": time.time()}
        if board.direct_follow:
            if not all(type(tick) is int for tick in start):
                raise RuntimeError("从臂位置编码无效")
            return dict(
                sample, ok=True, direct_follow=True, stage="direct", start_mm=None, target_mm=None,
                unfolding=False, message="仅显示从臂位置和主臂映射目标，未检查碰撞或姿态差。",
            )

        from .takeover import inspect_takeover_path

        gap = takeover_gap_error(start, target)
        if gap:
            return dict(sample, ok=False, stage="limits", message=gap, start_mm=None, target_mm=None, unfolding=False)
        with self._lock:
            calibration = dict(self._calibration)
            limits = [tuple(p) for p in self._snapshot.joint_limits]
        try:
            result = inspect_takeover_path(start, target, calibration, limits=limits)
        except ValueError as exc:
            result = dict(ok=False, stage="path", message=str(exc), start_mm=None, target_mm=None, unfolding=False)
        with self._lock:
            if calibration != self._calibration or limits != [tuple(p) for p in self._snapshot.joint_limits]:
                raise RuntimeError("标定或关节限位已变化，请重新确认接管")
        return {**sample, **result}

    def preview_takeover(
        self, session: int, page_id: str, pulse_token: str, handover_id: str | None = None,
    ) -> dict[str, Any]:
        """Sample the two arms only in unarmed listening mode. Never renew a control lease."""
        with self._lock:
            self._ensure_readable()
            link, device, operation = self._v1, self._follower_bus, self._handover
            if not link or link.session != session or not link.status.samples_target:
                raise RuntimeError("从臂会话已变化或不支持主臂预检")
            if not page_id or not pulse_token or (link.page_id and link.page_id != page_id):
                raise RuntimeError("请在发起主臂监听的页面预检")
            if (operation.key if operation else None) != handover_id:
                raise RuntimeError("切换已变化，请重新确认")

        def guard() -> None:
            with self._lock:
                self._ensure_readable()
                if (self._v1 is not link or self._follower_bus is not device or self._snapshot.estop
                        or self._estop_requested.is_set() or link.status.mode != "listening"
                        or link.status.authorized or not link.status.fresh):
                    raise RuntimeError("请在等待主臂且未授权上电时预检，并保持主臂信号稳定")
                if self._handover is not operation or (operation and (
                    not operation.wireless or operation.in_flight or operation.page is not self._pages.get(page_id)
                )):
                    raise RuntimeError("正在切换控制方式或本次切换已取消")
                self._check_handover(operation, link)
                self._check_page_frame(link, page_id, pulse_token)

        with self._serial_lock:
            guard()
            if not link.check(device).fresh:
                raise RuntimeError("主臂数据已过期")
            guard()
            start = device.read_positions(retries=1)
            if start is None or not qt.is_pose_sane(start):
                raise RuntimeError("预检未取得有效从臂位置")
            guard()
            target = read_takeover_target(device)
        # Geometry can take longer than a serial transaction. Let an emergency
        # stop reach the board immediately and discard anything it interrupts.
        report = self._inspect_takeover(link.status, start, target)
        with self._serial_lock:
            guard()
            if not link.check(device).fresh:
                raise RuntimeError("预检期间主臂信号已过期")
            guard()
        return report

    def _takeover_preflight(
        self, device: Any, board: BoardStatus, measured: list[int] | None = None,
    ) -> bytes:
        """Each power and follow request must independently refresh both endpoints."""
        start = device.read_positions(retries=1) if measured is None else measured
        if start is None or not qt.is_pose_sane(start):
            raise RuntimeError("接管前未取得有效从臂位置")
        target = read_takeover_target(device)
        report = self._inspect_takeover(board, start, target)
        if report["ok"] is not True or report["stage"] != ("direct" if board.direct_follow else "ready"):
            raise TakeoverBlocked(report)
        return struct.pack("<12h", *start, *target)

    def follower_control(
        self, action: str, session: int, *, confirmed: bool, mac: str = "",
        page_id: str | None = None, pulse_token: str | None = None, handover_id: str | None = None,
    ) -> dict[str, Any]:
        if not confirmed or action not in ("unlock", "idle", "pc", "listen", "follow"):
            raise RuntimeError("请明确确认本次从臂操作")
        peer = parse_mac(mac) if action == "listen" else b""
        if not self._link_lock.acquire(blocking=False):
            raise RuntimeError("串口交接中，请勿重复操作")
        try:
            with self._lock:
                link, device = self._v1, self._follower_bus
                generation = self._motion_gen
                if link is None or device is None or link.session != session:
                    raise RuntimeError("从臂状态已变化，请重新确认")
                if self._stops_pending:
                    raise RuntimeError("正在等待从臂确认急停")
                if self._motion_thread is not None and self._motion_thread.is_alive():
                    raise RuntimeError("旧运动线程尚未退出，请稍候")
                status = link.status
                if status.authorized and not self.owns_control(page_id):
                    raise RuntimeError("请在本次申请上电的页面操作")
                if action == "unlock":
                    if status.mode != "locked" or not (self._snapshot.estop or status.factory_control):
                        raise RuntimeError("请先确认从臂已锁定，再解锁")
                elif status.factory_control:
                    raise RuntimeError("原厂控制中，请先由工控台接管")
                elif self._snapshot.estop or self._snapshot.state != "IDLE_MONITOR":
                    raise RuntimeError("从臂忙碌或处于急停状态")
                if action == "listen" and not status.radio_ready and not status.autonomous_follow:
                    raise RuntimeError("从臂无线模块未就绪")
                if action == "follow" and (status.mode != "listening" or not status.authorized
                                           or not status.fresh or self._snapshot.telemetry_stale):
                    raise RuntimeError("请等待两臂位置更新，确认从臂已请求上电后再开始跟随")
                operation = self._handover_step(action, link, handover_id, page_id, pulse_token)

            def guard() -> None:
                self._check_handover(operation, link)
                if (link is not self._v1 or device is not self._follower_bus
                        or self._shutdown_event.is_set() or generation != self._motion_gen
                        or (action != "unlock" and self._estop_requested.is_set())):
                    raise RuntimeError("切换因急停或断开连接已取消")
                if link.expired():
                    raise RuntimeError("控制页面已失去响应，请检查浏览器和连接")

            with self._serial_lock:
                if action == "follow" and not operation and not link.expired():
                    with self._lock:
                        self._check_page_frame(link, page_id, pulse_token)
                try:
                    guard()
                    if operation:
                        with self._lock:
                            self._check_page_frame(link, page_id, pulse_token)
                    result = link.change(
                        device, action, peer, guard, preflight=lambda: self._takeover_preflight(device, link.status)
                    )
                    with self._lock:
                        guard()
                        self._motion_gen += 1
                        self._publish_v1(
                            result, peer.hex(":") if peer else link.mac if action == "follow" else "",
                            page_id=page_id if action == "listen" else None,
                        )
                        if operation:
                            operation.in_flight = False
                            if action == "follow":
                                self._finish_handover()
                        if not self._snapshot.telemetry_stale:
                            self._snapshot.error = ""
                except Exception as exc:
                    if generation == self._motion_gen and link is self._v1:
                        self._v1_fail(exc, "切换失败")
                    raise RuntimeError(f"切换失败 · {device_error(exc)}") from exc
            label = "正在平滑对齐，请保持主臂稳定" if result.aligning else MODE_LABELS[result.mode]
            self._emit_log(f"从臂已确认 · {label}", "ok")
            return self.get_snapshot()
        finally:
            self._link_lock.release()

    def _release_leader(self, device: Any, reason: str = "") -> None:
        """Discard the cached handle and samples together. Re-entry requires an explicit role check."""
        with self._lock:
            if device is not self._leader_bus or device is None:
                return
            self._leader_bus = None
            self._snapshot.leader_connected = False
            self._snapshot.leader_ticks = self._snapshot.leader_mapped = None
            if reason:
                self._leader_health.lost(reason)
        try:
            device.disconnect()
        except Exception:
            pass
        if reason:
            self._emit_log(reason, "err")

    def _read_leader(self, device: Any, *, teaching: bool) -> list[int]:
        try:
            raw = device.read_positions(1)
            if not qt.is_pose_sane(raw):
                raise ValueError("主臂位置无效")
        except Exception as exc:
            reason = f"未取得有效主臂位置，{'示教已中止' if teaching else '已断开主臂'} · {device_error(exc)}"
            if teaching and not self._estop_requested.is_set():
                self.estop()
            self._release_leader(device, reason)
            raise RuntimeError(reason) from exc
        with self._lock:
            if device is not self._leader_bus:
                raise RuntimeError("主臂连接已变化")
            self._leader_health.received()
            self._snapshot.leader_ticks = [int(v) for v in raw]
            self._snapshot.leader_mapped = map_leader_to_follower(raw)
        return raw

    def _leader_poll_loop(self) -> None:
        # The optional USB leader can time out for longer than a heartbeat interval.
        # A separate worker and lock keep those waits off the follower's serial path.
        while not self._shutdown_event.wait(0.05):
            with self._leader_io:
                with self._lock:
                    device = self._leader_bus
                    if device is None or self._link_lock.locked() or self._snapshot.state == "TELEOP_RECORD":
                        continue
                    passive = (self._snapshot.state != "IDLE_MONITOR" or not self._v1
                               or self._v1.status.mode == "following" or self._v1.status.factory_control)
                    if passive:
                        if time.monotonic() - self._leader_health.last_passive_check < 0.5:
                            continue
                        self._leader_health.last_passive_check = time.monotonic()
                if passive:
                    try:
                        _check_open_handle(device)
                    except Exception as exc:
                        self._release_leader(device, f"主臂串口已断开 · {device_error(exc)}")
                    continue
                try:
                    self._read_leader(device, teaching=False)
                except RuntimeError:
                    # Already retired and reported by _read_leader. No auto-reconnect.
                    continue

    def _poll_loop(self) -> None:
        dt = 1.0 / 40.0
        ema_hz = 0.0
        last_ok_t = time.perf_counter()

        while not self._shutdown_event.is_set():
            self._service_v1()
            with self._lock:
                st, current = self._snapshot.state, self._v1
            if (st != "IDLE_MONITOR" or current is None or current.status.factory_control
                    or self._follower_bus is None or self._link_lock.locked()):
                self._shutdown_event.wait(0.02 if self._v1 else 0.05)
                continue

            t0 = time.perf_counter()
            f_pos = None
            try:
                with self._serial_lock:
                    read_generation = self._manual_reads
                    link = self._v1
                    if (self._follower_bus is not None and self._snapshot.state == "IDLE_MONITOR"
                            and not self._link_lock.locked()):
                        device = self._follower_bus
                        f_pos = device.read_positions(retries=1)
                        sampled_at = time.time()
            except Exception as exc:
                with self._lock:
                    if link is not self._v1 or self._manual_reads != read_generation or self._snapshot.estop:
                        continue
                    busy = link is not None and "busy" in str(exc).lower()
                    if busy:
                        if time.time() - self._snapshot.ts > 0.5:
                            self._snapshot.telemetry_stale = True
                    else:
                        self._snapshot.consecutive_errors += 1
                        if self._snapshot.consecutive_errors >= 8:
                            self._snapshot.telemetry_stale = True
                        self._position_error = device_error(exc)
                self._shutdown_event.wait(dt if busy else 0.12)
                continue

            now = time.perf_counter()
            latency_ms = (now - t0) * 1000.0
            if f_pos is not None and qt.is_pose_sane(f_pos):
                step_dt = max(1e-3, now - last_ok_t)
                inst_hz = min(100.0, 1.0 / step_dt)
                ema_hz = inst_hz if ema_hz == 0.0 else (0.85 * ema_hz + 0.15 * inst_hz)
                last_ok_t = now
                with self._lock:
                    # Even a failed manual read supersedes this older sample.
                    if (device is not self._follower_bus or self._snapshot.ts > sampled_at
                            or self._snapshot.estop or self._manual_reads != read_generation or link is not self._v1):
                        continue
                    self._snapshot.ts = sampled_at
                    self._snapshot.poll_hz = ema_hz
                    self._snapshot.latency_ms = latency_ms
                    self._snapshot.consecutive_errors = 0
                    self._snapshot.telemetry_stale = False
                    self._snapshot.error = ""
                    self._position_error = ""
                    self._refresh_kinematics_unlocked(f_pos)
                    self._follower_health.received()

            rem = dt - (time.perf_counter() - t0)
            if rem > 0:
                time.sleep(rem)

    # ------------------------------------------------------------------------
    # 急停 (E-Stop) & 力矩控制
    # ------------------------------------------------------------------------

    def _latch_stop(self, *, pending: bool = False) -> None:
        self._estop_requested.set()
        with self._lock:
            if self._handover:
                self._snapshot.error = "切换已被急停中止，请检查机械臂"
                self._finish_handover()
            if pending:
                self._stops_pending += 1
            self._estop_requested.set()
            self._motion_gen += 1
            self._snapshot.estop = True
            self._snapshot.state = "ESTOP"
            self._snapshot.motion_label = "本地已急停，正在等待从臂确认"
            self._refresh_commanded_unlocked(None)
            cancel_ev = self._active_cancel_event
        self._stop_motion_event.set()
        self._stop_record_event.set()
        if cancel_ev is not None:
            cancel_ev.set()

    def estop(self) -> dict[str, Any]:
        """Cancel locally before waiting for any outstanding serial transaction."""
        self._latch_stop(pending=True)
        return self._send_latched_stop()

    def _send_latched_stop(self) -> dict[str, Any]:
        try:
            if self._v1 is not None:
                with self._serial_lock:
                    if self._v1 is not None and self._follower_bus is not None:
                        try:
                            status = BoardStatus.read(self._follower_bus, STOP)
                            status.expect("locked")
                        except Exception as exc:
                            if _serial_removed(exc):
                                self._retire_follower(self._follower_bus, exc)
                                return self.get_snapshot()
                            status = self._unknown_v1()
                            with self._lock:
                                self._follower_health.error = f"从臂急停未确认 · {device_error(exc)}"
                            self._emit_log(f"从臂急停未确认 · {device_error(exc)}，请核对设备并重试急停", "err")
                        with self._lock:
                            self._publish_v1(status)
                            self._snapshot.telemetry_stale = True
                self._emit_log(f"🛑 {self._snapshot.motion_label}。已下发动作可能仍在执行。", "err")
            else:
                self._emit_log("🛑 [E-STOP] 已在电脑端急停。无法撤回已发指令或停止无线跟随，请确认设备已静止。", "err")
        finally:
            with self._lock:
                self._stops_pending -= 1
        return self.get_snapshot()

    def reset_estop(self) -> dict[str, Any]:
        with self._lock:
            if self._v1 is not None or self._stops_pending:
                raise RuntimeError("请等待急停完成，连接中的从臂请使用“解锁从臂”")
            if not self._snapshot.estop:
                return self.get_snapshot()
            if self._link_lock.locked() or self._shutdown_event.is_set():
                raise RuntimeError("正在交接串口或关停，请等待结束后再复位")
            stopped_gen = self._motion_gen
        # 必须等待旧运动线程彻底退出后才允许解锁，防止旧线程复活继续发指令
        th = self._motion_thread
        if th is not None and th.is_alive() and threading.current_thread() is not th:
            th.join(timeout=2.5)
            if th.is_alive():
                raise RuntimeError("旧运动线程尚未完全退出，暂不能复位急停，请稍候重试。")
        # A failed follower may leave its optional leader handle open. Relinquish
        # that handle before allowing a fresh two-port role probe.
        with self._leader_io:
            if self._follower_bus is None and self._leader_bus is not None:
                self._release_leader(self._leader_bus)
        with self._lock:
            if stopped_gen != self._motion_gen:
                raise RuntimeError("收到新的急停请求，请重新确认")
            self._stop_motion_event.clear()
            self._snapshot.estop = False
            self._estop_requested.clear()
            if self._snapshot.follower_connected:
                self._snapshot.state = "IDLE_MONITOR"
            else:
                self._snapshot.state = "DISCONNECTED"
            self._snapshot.motion_label = ""
            self._snapshot.motion_progress = 0.0
        self._emit_log("✓ 急停状态已复位，恢复实时监控。", "ok")
        return self.get_snapshot()

    def _ensure_readable(self) -> None:
        if self._v1 is None or self._follower_bus is None or not self._snapshot.follower_connected:
            raise RuntimeError("请先连接从臂")
        if self._v1.status.factory_control:
            raise RuntimeError("原厂控制中，请先由工控台接管")
        if (self._v1.status.mode == "unknown" or self._link_lock.locked() or self._stops_pending
              or self._shutdown_event.is_set() or self._snapshot.state not in ("IDLE_MONITOR", "ESTOP")):
            raise RuntimeError("请等待切换完成或从臂确认急停")

    def read_position(self) -> dict[str, Any]:
        """Read one CMD 96 sample without sending a mode, torque or position command."""
        with self._serial_lock:
            with self._lock:
                self._ensure_readable()
                device, gen = self._follower_bus, self._motion_gen
                self._manual_reads += 1
            started = time.perf_counter()
            try:
                positions = device.read_positions(retries=1)
                if not qt.is_pose_sane(positions) or not all(math.isfinite(v) for v in positions):
                    raise ValueError("六轴位置数据异常")
            except Exception as exc:
                reason = f"读取位置失败 · {device_error(exc)}"
                if _serial_removed(exc):
                    self._retire_follower(device, exc)
                with self._lock:
                    if device is self._follower_bus and gen == self._motion_gen:
                        snap = self._snapshot
                        snap.telemetry_stale = True
                        snap.consecutive_errors += 1
                        self._position_error = reason
                raise RuntimeError(reason) from exc
            with self._lock:
                self._ensure_readable()
                if device is not self._follower_bus or gen != self._motion_gen:
                    raise RuntimeError("读取期间从臂状态已改变，请重新读取")
                self._refresh_kinematics_unlocked(positions)
                self._follower_health.received()
                snap = self._snapshot
                snap.ts = time.time()
                snap.latency_ms = (time.perf_counter() - started) * 1000
                snap.telemetry_stale = False
                snap.consecutive_errors = 0
                self._position_error = ""
                if not snap.estop:
                    snap.error = ""
                return {
                    **self.get_snapshot(),
                    "angles_deg": [round(math.degrees(snap.urdf_joints[f"joint{i}"]), 2) for i in range(1, 6)],
                    "gripper_open_pct": snap.urdf_joints["gripper_open_pct"],
                }

    def _check_worker_write(self) -> None:
        # Caller holds _serial_lock. Never enable torque on a worker's behalf.
        with self._lock:
            if (threading.current_thread() is not self._motion_thread
                    or self._active_cancel_event is None or self._stop_motion_event.is_set()
                    or not self._can_write_motion(self._motion_gen, self._active_cancel_event)):
                raise RuntimeError("运动已取消或控制权已失效")

    def _v1_torque(
        self, enable: bool, session: int | None, page_id: str | None, pulse_token: str | None,
        handover_id: str | None,
    ) -> dict[str, Any]:
        with self._serial_lock:
            with self._lock:
                self._ensure_readable()
                link, device, generation = self._v1, self._follower_bus, self._motion_gen
                if not link or session != link.session:
                    raise RuntimeError("从臂状态已变化，请重新确认上电或掉电")
                if not enable and link.status.authorized and not self.owns_control(page_id):
                    raise RuntimeError("请在本次申请上电的页面卸力")
                if enable and (self._estop_requested.is_set() or link.status.mode not in ("pc", "listening")
                               or link.status.authorized):
                    raise RuntimeError("请先选择电脑控制或等待主臂，已请求上电时无需重复操作")
                if enable and link.status.mode == "listening" and not link.status.fresh:
                    raise RuntimeError("等待指定主臂的连续有效样本")
                operation = self._handover_step(
                    "power" if enable else "release", link, handover_id, page_id, pulse_token
                )
                if enable and not operation:
                    self._check_page_frame(link, page_id, pulse_token)
            context = "力矩状态确认失败"
            try:
                if enable:
                    # E0 confirms ESP32 state only. Require live AT32 feedback,
                    # including after a long locked period or a manual adjustment.
                    measured = device.read_positions(retries=1)
                    if not qt.is_pose_sane(measured):
                        raise RuntimeError("上力矩前从臂读位异常")
                    current = link.check(device)
                    if current.mode == "listening":
                        if not current.fresh:
                            raise RuntimeError("主臂数据已过期")
                        if current.samples_target:
                            # Sample here and again before E4, even without a ramp.
                            context = "接管位置读取失败" if current.direct_follow else "接管检查未通过"
                            self._takeover_preflight(device, current, measured)
                            context = "力矩状态确认失败"
                with self._lock:
                    self._check_handover(operation, link)
                    if generation != self._motion_gen or (enable and self._estop_requested.is_set()):
                        raise RuntimeError("力矩操作已取消")
                    if enable:
                        self._check_page_frame(link, page_id, pulse_token)
                        self._refresh_kinematics_unlocked(measured)
                        self._snapshot.ts = time.time()
                        self._snapshot.telemetry_stale = False
                        self._snapshot.consecutive_errors = 0
                        self._position_error = ""
                    device.set_torque(enable)
                result = BoardStatus.read(device)
                result.expect(link.status.mode if enable or link.status.mode == "locked" else "idle", enable)
                link.check_capabilities(result)
                with self._lock:
                    self._check_handover(operation, link)
                    if generation != self._motion_gen or link is not self._v1:
                        raise RuntimeError("力矩操作期间控制权发生变化")
                    self._motion_gen += 1
                    self._publish_v1(result, link.mac if enable else "", page_id=page_id if enable else None)
                    self._snapshot.torque_requested = enable
                    if operation:
                        operation.in_flight = False
                        if not operation.wireless:
                            self._finish_handover()
            except Exception as exc:
                if generation == self._motion_gen and link is self._v1:
                    self._v1_fail(exc, context)
                raise RuntimeError(f"{context} · {device_error(exc)}") from exc
        self._emit_log(f"从臂已请求{'上电' if enable else '掉电'}，舵机实际力矩未经核实。", "info")
        return self.get_snapshot()

    def set_torque(
        self, enable: bool, *, session: int | None = None,
        page_id: str | None = None, pulse_token: str | None = None, handover_id: str | None = None,
    ) -> dict[str, Any]:
        return self._v1_torque(enable, session, page_id, pulse_token, handover_id)

    # ------------------------------------------------------------------------
    # 异步安全运动原语（JOG / 夹爪 / 单点 / 预抬臂小幅测试 / 轨迹录制与 100Hz 回放）
    # ------------------------------------------------------------------------

    def _ensure_ready_for_motion(self) -> None:
        with self._lock:
            if self._handover:
                raise RuntimeError("请先完成控制方式切换")
            if self._snapshot.estop or self._estop_requested.is_set():
                raise RuntimeError("当前处于急停 (E-STOP) 状态，请先点击「复位急停」。")
            if self._link_lock.locked() or self._shutdown_event.is_set():
                raise RuntimeError("串口正在交接或网关正在关停")
            if self._v1 is None or self._v1.status.mode != "pc" or self._snapshot.sync_mode != "pc":
                raise RuntimeError("请先切回电脑控制")
            if self._follower_bus is None or not self._snapshot.follower_connected:
                raise RuntimeError("从臂未连接，请先连接从臂串口。")
            if self._snapshot.state != "IDLE_MONITOR":
                raise RuntimeError(f"机械臂正忙（当前状态：{self._snapshot.state}），请等待完成或点击急停。")

    def _can_write_motion(self, gen: int, cancel_ev: threading.Event | None) -> bool:
        """Must be checked inside _serial_lock right before every hardware write."""
        with self._lock:
            if (self._estop_requested.is_set() or self._snapshot.estop or self._shutdown_event.is_set() or self._stop_motion_event.is_set()
                    or self._snapshot.sync_mode != "pc" or not self._snapshot.follower_connected
                    or self._v1 is None or self._v1.status.mode != "pc"
                    or not self._v1.status.authorized or self._v1.expired()):
                return False
            if gen != self._motion_gen:
                return False
        if cancel_ev is not None and cancel_ev.is_set():
            return False
        return True

    def _safe_write_positions(self, bus: Any, wp: list[int], gen: int, cancel_ev: threading.Event | None) -> bool:
        with self._serial_lock, self._lock:
            if bus is not self._follower_bus or not self._can_write_motion(gen, cancel_ev):
                return False
            try:
                bus.write_positions(wp)
            except Exception as exc:
                self._v1_fail(exc, "从臂运动指令写入失败")
                raise
            return True

    def _observe_pick_frame(self, session: _PickSession, **frame: Any) -> None:
        """Isolate diagnostics only. Device reads, writes and validation stay outside this boundary."""
        if session.disabled:
            return
        try:
            self._record_feedback_trace(motion_gen=session.generation, tcp=self._snapshot.tcp, **frame)
        except Exception:
            session.disabled = True
            self._emit_log("抓取示教 · 反馈记录异常，本轮诊断已停用，跟随继续。", "warn")

    def _record_feedback_trace(
        self,
        *,
        motion_gen: int,
        stage: str,
        actual: list[int],
        previous_command: list[int] | None,
        command: list[int],
        leader_mapped: list[int] | None,
        read_ms: float | None,
        write_ms: float | None,
        gap_after_write_ms: float | None,
        tcp: dict[str, float],
        recorded_at: float,
    ) -> None:
        """Purely observational ring buffer for pre-fault forensics. Never participates in control."""
        tracking_error = (
            [int(previous_command[i]) - int(actual[i]) for i in range(JOINT_COUNT)]
            if previous_command is not None and len(previous_command) == JOINT_COUNT and len(actual) == JOINT_COUNT
            else None
        )
        entry = {
            "t_mono": recorded_at,
            "motion_gen": int(motion_gen),
            "stage": stage,
            "leader_mapped": [int(v) for v in leader_mapped] if leader_mapped is not None else None,
            "actual": [int(v) for v in actual],
            "previous_command": [int(v) for v in previous_command] if previous_command is not None else None,
            "command": [int(v) for v in command],
            "read_ms": round(float(read_ms), 2) if read_ms is not None else None,
            "write_ms": round(float(write_ms), 2) if write_ms is not None else None,
            "gap_after_write_ms": round(float(gap_after_write_ms), 2) if gap_after_write_ms is not None else None,
            "tracking_error": tracking_error,
            "tcp": {k: round(float(v), 2) for k, v in tcp.items()},
        }
        # Only this session's motion worker appends or snapshots frames.
        trace = self._feedback_trace
        while trace and trace[0]["t_mono"] < recorded_at - FEEDBACK_WINDOW_S:
            trace.popleft()
        trace.append(entry)

    def _build_fault_snapshot(
        self,
        *,
        pre_fault_gen: int,
        pre_fault_label: str,
        pre_fault_port: str,
        failed_at: float,
        read_started: float | None,
        sample: list[int] | None,
        cause: Exception | None,
        stage: str,
        started_at: float | None,
        gap_after_write_ms: float | None,
    ) -> dict[str, Any]:
        # The failed read can itself be slow. Trim again relative to the failure, not the last sample.
        trace = [
            row for row in self._feedback_trace
            if row["motion_gen"] == pre_fault_gen and 0 <= failed_at - row["t_mono"] <= FEEDBACK_WINDOW_S
        ]
        category, status_code, reason = _feedback_failure_info(sample, cause)
        elapsed_ms = round((failed_at - read_started) * 1000.0, 2) if read_started is not None else None
        stage_frames = [f for f in trace if f["stage"] == stage]
        duration_s: float | None = None
        if started_at is not None:
            duration_s = round(max(0.0, failed_at - started_at), 3)
        elif len(stage_frames) >= 2:
            duration_s = round(max(0.0, stage_frames[-1]["t_mono"] - stage_frames[0]["t_mono"]), 3)
        actual_hz: float | None = None
        if len(stage_frames) >= 2:
            span = stage_frames[-1]["t_mono"] - stage_frames[0]["t_mono"]
            if span > 0:
                actual_hz = round((len(stage_frames) - 1) / span, 2)
        read_vals = [f["read_ms"] for f in stage_frames if f["read_ms"] is not None]
        write_vals = [f["write_ms"] for f in stage_frames if f["write_ms"] is not None]
        gap_vals = [f["gap_after_write_ms"] for f in stage_frames if f["gap_after_write_ms"] is not None]
        if gap_after_write_ms is not None:
            gap_vals.append(round(float(gap_after_write_ms), 2))
        max_err: dict[str, Any] | None = None
        for row in stage_frames:
            errs = row["tracking_error"]
            if not errs:
                continue
            for idx, val in enumerate(errs):
                mag = abs(int(val))
                if max_err is None or mag > max_err["abs_ticks"]:
                    max_err = {"axis": f"J{idx + 1}", "signed_ticks": int(val), "abs_ticks": mag}
        last_tcp = stage_frames[-1]["tcp"] if stage_frames else None
        exported_frames = [
            {
                "dt_ms": round((row["t_mono"] - failed_at) * 1000.0, 2),
                "t_mono": round(row["t_mono"], 6),
                "stage": row["stage"],
                "leader_mapped": row["leader_mapped"],
                "actual": row["actual"],
                "previous_command": row["previous_command"],
                "command": row["command"],
                "read_ms": row["read_ms"],
                "write_ms": row["write_ms"],
                "gap_after_write_ms": row["gap_after_write_ms"],
                "tracking_error": row["tracking_error"],
                "tcp": row["tcp"],
            }
            for row in trace
        ]
        return {
            "recorded_at": datetime.now().astimezone().isoformat(timespec="milliseconds"),
            "motion_gen": int(pre_fault_gen),
            "motion_label": pre_fault_label,
            "follow_target_hz": PICK_FOLLOW_HZ,
            "fault": {
                "port": pre_fault_port,
                "cmd": 96,
                "elapsed_ms": elapsed_ms,
                "category": category,
                "status_code": status_code,
                "reason": reason,
                "gap_after_write_ms": round(float(gap_after_write_ms), 2) if gap_after_write_ms is not None else None,
            },
            "summary": {
                "stage": stage,
                "frame_count": len(trace),
                "stage_frame_count": len(stage_frames),
                "duration_s": duration_s,
                "actual_hz": actual_hz,
                "read_ms": {**_stats_ms(read_vals), "failed_ms": elapsed_ms},
                "write_ms": _stats_ms(write_vals),
                "gap_after_write_ms": {
                    "min": round(min(gap_vals), 2) if gap_vals else None,
                    "p50": round(float(np.percentile(np.asarray(gap_vals, dtype=float), 50)), 2) if gap_vals else None,
                    "current": round(float(gap_after_write_ms), 2) if gap_after_write_ms is not None else None,
                },
                "max_tracking_error": max_err,
                "last_tcp": last_tcp,
            },
            "frames": exported_frames,
        }

    def _persist_fault_snapshot_async(self, snapshot: dict[str, Any], target: Path) -> None:
        """Write fault snapshot off the serial/control path and cap retention at MAX_FAULT_SNAPSHOTS."""
        payload = dict(snapshot)

        def _write() -> None:
            try:
                with self._fault_write_lock:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    dest = target
                    suffix = 1
                    while dest.exists():
                        dest = target.with_name(f"{target.stem}_{suffix}{target.suffix}")
                        suffix += 1
                    payload["snapshot_file"] = dest.name
                    tmp = dest.with_suffix(f".{uuid4().hex}.tmp")
                    try:
                        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                        tmp.replace(dest)
                    finally:
                        tmp.unlink(missing_ok=True)
                    existing = sorted(
                        p for p in dest.parent.glob("feedback_fault_*.json") if _FAULT_FILENAME.fullmatch(p.name)
                    )
                    for stale in existing[:-MAX_FAULT_SNAPSHOTS]:
                        stale.unlink(missing_ok=True)
                self._emit_log(f"[诊断现场] 故障快照已保存 · {dest.name}", "info")
            except Exception as exc:
                self._emit_log(f"[诊断现场] 故障快照写入失败（已忽略，不影响急停）· {type(exc).__name__}", "warn")

        worker = threading.Thread(target=_write, name="nexarm-fault-dump", daemon=True)
        with self._lock:
            self._fault_writer_thread = worker
        worker.start()

    def _require_v1_feedback(
        self,
        sample: list[int] | None,
        *,
        read_started: float | None = None,
        cause: Exception | None = None,
        pick_session: _PickSession | None = None,
        stage: str = "",
        started_at: float | None = None,
        gap_after_write_ms: float | None = None,
    ) -> None:
        if sample is not None and qt.is_pose_sane(sample):
            with self._lock:
                if self._follower_bus is not None:
                    self._follower_health.received()
            return
        if self._v1 is not None and not self._estop_requested.is_set():
            # No lock, snapshot access or logging before estop sets its local stop event.
            failed_at = time.perf_counter()
            self.estop()
            message = "运动中失去从臂位置反馈，已停止写入"
            if read_started is not None:
                elapsed_ms = (failed_at - read_started) * 1000
                reason = _feedback_failure_reason(sample, cause)
                port = pick_session.port if pick_session is not None else self._snapshot.follower_port
                message += f" · 从臂 {port} CMD 96 · {elapsed_ms:.1f} ms · {reason}"
            error = RuntimeError(message)
            self._report_v1_failure(error, "从臂操作失败")
            if pick_session is None or pick_session.disabled:
                raise error from cause
            try:
                snapshot = self._build_fault_snapshot(
                    pre_fault_gen=pick_session.generation,
                    pre_fault_label=pick_session.label,
                    pre_fault_port=pick_session.port,
                    failed_at=failed_at,
                    read_started=read_started,
                    sample=sample,
                    cause=cause,
                    stage=stage,
                    started_at=started_at,
                    gap_after_write_ms=gap_after_write_ms,
                )
                with self._lock:
                    self._last_fault_snapshot = snapshot
                    fault_dir = self._fault_log_dir if self._save_fault_snapshots else None
                if fault_dir is not None:
                    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                    target = fault_dir / f"feedback_fault_{stamp}.json"
                    snapshot["snapshot_file"] = target.name
                    self._emit_log(_format_fault_summary(snapshot, f"异步保存中（{target.name}）"), "warn")
                    self._persist_fault_snapshot_async(snapshot, target)
                else:
                    self._emit_log(_format_fault_summary(snapshot, "未启用（仅内存摘要）"), "warn")
            except Exception:
                self._emit_log("[诊断现场] 无法生成故障快照，已保留原始故障。", "warn")
            raise error from cause

    def _launch_motion(
        self,
        state: str,
        label: str,
        worker: Callable[[], None],
        *,
        silent_errors: bool = False,
        cancel_event: threading.Event | None = None,
    ) -> None:
        with self._lock:
            self._ensure_ready_for_motion()
            if self._v1 is None or not self._v1.status.authorized or self._v1.expired():
                raise RuntimeError("请保持控制页面在线，并确认从臂已请求上电")
            self._stop_motion_event.clear()
            self._motion_gen += 1
            my_gen = self._motion_gen
            my_cancel = cancel_event if cancel_event is not None else threading.Event()
            self._active_cancel_event = my_cancel
            self._snapshot.state = state
            self._snapshot.motion_label = label
            self._snapshot.motion_progress = 0.0
            self._snapshot.error = ""

        def _release_motion() -> None:
            with self._lock:
                if self._active_cancel_event is my_cancel:
                    self._active_cancel_event = None
                if my_gen != self._motion_gen:
                    return
                if not self._snapshot.estop:
                    if self._snapshot.follower_connected and self._snapshot.state == state:
                        self._snapshot.state = "IDLE_MONITOR"
                    self._snapshot.motion_label = ""
                    self._snapshot.motion_progress = 0.0
                self._refresh_commanded_unlocked(None)

        def _wrapped() -> None:
            try:
                worker()
            except Exception as exc:
                if silent_errors:
                    self._emit_log(f"[自检记录] {label}: {device_error(exc)}", "info")
                else:
                    with self._lock:
                        self._snapshot.error = device_error(exc)
                    self._emit_log(f"[运动异常] {label}: {device_error(exc)}", "err")
            finally:
                _release_motion()

        with self._lock:
            try:
                if not self._can_write_motion(my_gen, my_cancel):
                    raise RuntimeError("运动启动已取消")
                self._motion_thread = threading.Thread(target=_wrapped, name=f"nexarm-{state.lower()}", daemon=True)
                self._motion_thread.start()
            except Exception:
                # A worker that never started cannot run its finally block.
                if self._active_cancel_event is my_cancel:
                    self._motion_thread = None
                    _release_motion()
                raise

    def photo_source(self) -> tuple[int, Any]:
        """Capture device identity and motion generation, never a preview pose."""
        with self._lock:
            self._ensure_ready_for_motion()
            snap = self._snapshot
            if snap.telemetry_stale or snap.consecutive_errors or not -0.01 <= time.time() - snap.ts < 0.5:
                raise RuntimeError("从臂遥测过期或通信异常")
            if snap.sync_mode != "pc":
                raise RuntimeError("请先选择电脑控制")
            return self._motion_gen, self._follower_bus

    def read_photo_pose(self, source: tuple[int, Any]) -> list[int]:
        with self._serial_lock:
            if source != self.photo_source():
                raise RuntimeError("从臂状态已改变")
            result = qt.read_verified_pose(source[1], warmup_discard=False)
            if source != self.photo_source():
                raise RuntimeError("从臂状态已改变")
            return result

    def launch_photo_motion(
        self, source: tuple[int, Any], frames: list[list[int]], fps: int,
        cancelled: threading.Event, validate: Callable[[], None], finish: Callable[[str], None],
        *, destination: str = "拍照位", feedback: Callable[..., list[list[int]] | ReplannedLift | None] | None = None,
        checkpoint: int | None = None,
        relaxed_jaw: bool = False,
        manual_return: bool = False,
    ) -> None:
        generation, device = source
        gen = generation + 1
        label = f"移动至{destination}"

        def check_return_target(target: list[int]) -> None:
            limits = self._snapshot.joint_limits
            if len(target) != JOINT_COUNT or len(limits) != JOINT_COUNT:
                raise RuntimeError("返程指令或关节限位缺少六轴数据")
            for axis, (tick, (lo, hi)) in enumerate(zip(target, limits, strict=True), 1):
                if (not isinstance(tick, (int, np.integer)) or isinstance(tick, bool)
                        or not max(1, lo) <= tick <= min(4094, hi)):
                    raise RuntimeError(f"返程 J{axis} 目标 {tick} 超出关节软限位 [{lo}, {hi}]")

        def work() -> None:
            def bus_cancelled() -> bool:
                # Keep the bus-owned token distinct from the page's cancel event.
                # For example, a transport failure must still be reported as such.
                active = self._active_cancel_event
                return manual_return and (active is None or active.is_set())

            def motion_guard() -> None:
                if (not self._can_write_motion(gen, cancelled) or self._stop_motion_event.is_set() or bus_cancelled()
                    or self._follower_bus is not device or not self._snapshot.follower_connected
                    or self._snapshot.state != "JOG_CONTROL" or self._snapshot.sync_mode != "pc"
                    or not self._snapshot.torque_enabled or self._snapshot.telemetry_stale
                    or (manual_return and (self._v1 is not link or self._snapshot.torque_requested is not True))):
                    raise RuntimeError(f"{destination}运动已中断")

            def guard() -> None:
                if not manual_return:
                    validate()
                motion_guard()

            def write_target(target: list[int]) -> bool:
                if not manual_return:
                    return self._safe_write_positions(device, target, gen, cancelled)
                # Recheck ownership, torque and any reloaded limits after waiting
                # for the heartbeat to release the serial lock.
                with self._serial_lock, self._lock:
                    motion_guard()
                    check_return_target(target)
                    try:
                        _check_open_handle(device)
                    except Exception as exc:
                        self._v1_fail(exc, "从臂串口连接已断开")
                        raise
                    return not bus_cancelled() and self._safe_write_positions(device, target, gen, cancelled)

            def read_feedback(*, final: bool = False, tick: float | None = None) -> list[int]:
                started = time.perf_counter()
                try:
                    with self._serial_lock:
                        if manual_return:
                            motion_guard()
                        sample = (
                            qt.read_verified_pose(device, warmup_discard=False)
                            if final and not manual_return else device.read_positions(retries=1)
                        )
                except Exception as exc:
                    if manual_return:
                        # A cancelled/stale session must not stop a new owner.
                        motion_guard()
                    self._require_v1_feedback(None, read_started=started, cause=exc)
                    raise
                if tick is not None and time.perf_counter() - tick > 0.3:
                    self._require_v1_feedback(None, read_started=started, cause=TimeoutError())
                    raise RuntimeError("回读超时，已停止发送指令")
                self._require_v1_feedback(sample, read_started=started)
                motion_guard()
                return [int(round(v)) for v in sample[:JOINT_COUNT]]

            try:
                guard()

                def wait_until(deadline: float) -> None:
                    while not cancelled.is_set() and not self._stop_motion_event.is_set() and not bus_cancelled():
                        remaining = deadline - time.perf_counter()
                        if remaining <= 0:
                            return
                        time.sleep(min(remaining, 0.004))

                def sample_pose(tick: float) -> list[int]:
                    sample = read_feedback(tick=tick)
                    with self._lock:
                        self._snapshot.ts = time.time()
                        self._refresh_kinematics_unlocked(sample)
                    return sample

                settled_lift: list[int] | None = None

                def settle_lift() -> list[int]:
                    nonlocal settled_lift
                    wait_until(time.perf_counter() + 0.18)
                    guard()
                    settled_lift = sample_pose(time.perf_counter())
                    return settled_lift

                # 合并为 20Hz 宏步长下发（每步 50ms / 约 10~12 ticks），避免 60Hz 逐帧微步抖动与逐帧串口回读阻塞
                stride = max(1, int(round(fps / 20))) if fps > 20 else 1
                exec_frames = frames[::stride]
                if checkpoint is not None and (stride != 1 or not feedback or not 0 < checkpoint < len(frames)):
                    raise RuntimeError("返程抬升反馈检查点无效，已取消返程。")
                if exec_frames[-1] != frames[-1]:
                    exec_frames.append(frames[-1])
                step_dt = stride / fps
                # Match the sorting feedback cadence for surveyed table returns.
                read_every = 3 if feedback else 6

                total_steps = max(1, len(exec_frames) - 1)
                handover = checkpoint
                i = 0
                while i < len(exec_frames) - 1:
                    i += 1
                    target = exec_frames[i]
                    guard()
                    tick = time.perf_counter()
                    if not write_target(target):
                        raise RuntimeError(f"{destination}运动已停止")
                    with self._lock:
                        if not manual_return:
                            self._snapshot.ts = time.time()
                        self._refresh_commanded_unlocked(target)
                        self._snapshot.motion_progress = i / total_steps
                    if i == handover:
                        # Wait for the elbow lift or vertical withdrawal to settle.
                        # Only measured clearance can authorize the second leg.
                        wait_until(tick + 0.18)
                        guard()
                        tick = time.perf_counter()
                    if not manual_return and (i == 1 or i % read_every == 0 or i == handover):
                        actual = sample_pose(tick)
                        if feedback:
                            settled_lift = actual if i == handover else None
                            if handover is not None and i < handover:
                                result = feedback(target, actual, motion_guard=motion_guard, settled_read=settle_lift)
                            elif i == handover:
                                result = feedback(target, actual, checkpoint=True, motion_guard=motion_guard)
                            else:
                                result = feedback(target, actual)
                            if isinstance(result, ReplannedLift):
                                guard()
                                # Even at the previous checkpoint a replacement lift
                                # cannot authorize the use of the old lateral path.
                                prefix = result.frames
                                if (handover is None or i > handover or not prefix or settled_lift is None
                                        or prefix[0] != settled_lift or (i == handover and len(prefix) == 1)
                                        or any(len(q) != JOINT_COUNT or q[0] != settled_lift[0]
                                               or q[4:] != settled_lift[4:] for q in prefix)):
                                    raise RuntimeError("退出取料区时未能从实测位置垂直抬升。")
                                actual = settled_lift
                                exec_frames[i + 1:handover + 1] = prefix[1:]
                                handover = i + len(prefix) - 1
                                total_steps = len(exec_frames) - 1
                                self._emit_log("已复读夹爪位置，按实测姿态重新规划垂直退出。", "info")
                                if i == handover:
                                    result = feedback(target, actual, checkpoint=True, motion_guard=motion_guard)
                            if i == handover:
                                remaining = result
                                guard()
                                # J1–J5 must target the approved pose. Hold the measured
                                # aperture throughout instead of driving J6 back to preview.
                                if (not isinstance(remaining, list) or not remaining or remaining[0] != actual
                                        or remaining[-1][:5] != frames[-1][:5]
                                        or (not relaxed_jaw and abs(actual[5] - frames[-1][5]) > 20)
                                        or any(len(q) != JOINT_COUNT or q[5] != actual[5] for q in remaining)):
                                    raise RuntimeError("抬升后未能从实测姿态保持开度规划至原目标，已停止。")
                                exec_frames[i + 1:] = remaining[1:]
                                total_steps = len(exec_frames) - 1
                    wait_until(tick + step_dt)

                guard()
                wait_until(time.perf_counter() + 0.12)
                guard()
                settled = read_feedback(final=True, tick=time.perf_counter() if manual_return else None)
                guard()
                diffs = [settled[j] - exec_frames[-1][j] for j in range(JOINT_COUNT)]
                error = ""
                if feedback:
                    try:
                        feedback(exec_frames[-1], settled, final=True)
                    except Exception as exc:
                        error = str(exc) or "返程到位复核失败"
                # A manual return records tracking error without making it a
                # condition for completing the command stream.
                precise = not error and ((feedback is None and not manual_return) or max(map(abs, diffs[:5])) <= 20)
                report = {
                    "ok": not error,
                    "outcome": "failed" if error else "passed",
                    "responded": True,
                    "precision_ok": precise,
                    "label": label,
                    "port": self._snapshot.follower_port,
                    "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "start": list(frames[0]),
                    "target": list(exec_frames[-1]),
                    "actual": list(settled),
                    "diffs": diffs,
                    "moved_axes": [j for j in range(JOINT_COUNT) if not manual_return or settled[j] != frames[0][j]],
                    "failed_axes": [i for i, diff in enumerate(diffs) if error and abs(diff) > 20],
                    "feedback_samples": [],
                    "reason": error or ("OK" if precise else "已记录实测姿态，后续动作从实测位置规划"),
                }
                with self._lock:
                    if manual_return:
                        motion_guard()
                        self._snapshot.ts = time.time()
                    self._refresh_kinematics_unlocked(settled)
                    self._snapshot.last_motion_report = report
                if error:
                    raise RuntimeError(error)
                if manual_return:
                    state = "指令已发完" if len(exec_frames) > 1 else "无需移动"
                    if not precise:
                        state += "，未确认到位"
                    self._emit_log(f"{label} · {state} · 实测 {settled}（偏差 {diffs} ticks）", "ok" if precise else "warn")
                else:
                    self._emit_log(
                        f"✓ {label}完成 ({self._snapshot.follower_port}): 实测 {settled}（偏差 {diffs} ticks）",
                        "ok",
                    )
            except Exception as exc:
                finish(str(exc) or "运动中断")
                raise
            finish("")

        with self._lock:
            if source != self.photo_source() or not self._snapshot.torque_enabled:
                raise RuntimeError("从臂状态或力矩已改变，请重新规划")
            link = self._v1
            if manual_return:
                if not frames or len(frames[0]) != JOINT_COUNT or not math.isfinite(fps) or fps <= 0:
                    raise RuntimeError("返程轨迹或帧率无效")
                # Frame zero is measured, never transmitted. Prevent later edits
                # to the preview from changing the validated command stream.
                frames = [list(q) for q in frames]
                for q in frames[1:]:
                    check_return_target(q)
                feedback = checkpoint = None
            self._launch_motion("JOG_CONTROL", label, work)

    def _stream_waypoints(
        self,
        bus: Any,
        start: list[int],
        target: list[int],
        duration_s: float,
        *,
        is_follower: bool = True,
        joint_limits: list[tuple[int, int]] | None = None,
        hz: int = qt.DEFAULT_SMOOTH_HZ,
        progress_range: tuple[float, float] = (0.0, 1.0),
        feedback_log: list[dict[str, Any]] | None = None,
        alignment_leader: Any | None = None,
        pick_session: _PickSession | None = None,
    ) -> list[int]:
        with self._lock:
            gen = self._motion_gen
            cancel_ev = self._active_cancel_event
        steps = max(1, int(round(max(0.05, duration_s) * hz)))
        waypoints = qt.interpolate_poses(start, target, steps, is_follower=is_follower, joint_limits=joint_limits)
        dt = max(0.05, duration_s) / steps
        last = list(start)
        p0, p1 = progress_range
        t_begin = time.perf_counter()
        next_t = t_begin

        for idx, wp in enumerate(waypoints, start=1):
            if self._stop_motion_event.is_set() or self._shutdown_event.is_set():
                return last
            if alignment_leader is not None:
                if not self._can_write_motion(gen, cancel_ev):
                    return last
                # Keep the smooth target fixed, but never advance using a stale
                # leader if its USB connection disappears during alignment.
                self._read_leader(alignment_leader, teaching=True)
            write_started = time.perf_counter() if pick_session is not None else None
            if not self._safe_write_positions(bus, wp, gen, cancel_ev):
                return last
            if pick_session is not None:
                pick_session.last_write_at = time.perf_counter()
            last = wp
            if is_follower:
                with self._lock:
                    self._snapshot.ts = time.time()
                    self._snapshot.motion_progress = p0 + (p1 - p0) * (idx / len(waypoints))
                    self._refresh_commanded_unlocked(wp)
                # 周期性读取真实硬件回读刷新数字孪生实体，绝不用指令值冒充实测值
                if idx == 1 or idx % 8 == 0 or idx == len(waypoints):
                    act = None
                    read_started = None
                    read_exc: Exception | None = None
                    gap_ms: float | None = None
                    measured_at = None
                    try:
                        with self._serial_lock:
                            if self._can_write_motion(gen, cancel_ev):
                                if pick_session is not None:
                                    read_started = time.perf_counter()
                                    gap_ms = (read_started - pick_session.last_write_at) * 1000.0
                                act = bus.read_positions(retries=1)
                                if pick_session is not None:
                                    measured_at = time.perf_counter()
                            elif cancel_ev is not None and cancel_ev.is_set() and self._can_write_motion(gen, None):
                                # A user stop between the write and the read skips feedback.
                                # A read that was attempted and failed still goes through E1.
                                return last
                    except Exception as exc:
                        act = None
                        read_exc = exc
                    if pick_session is None:
                        self._require_v1_feedback(act)
                    else:
                        self._require_v1_feedback(
                            act,
                            read_started=read_started,
                            cause=read_exc,
                            pick_session=pick_session,
                            stage="平滑对齐",
                            started_at=t_begin,
                            gap_after_write_ms=gap_ms,
                        )
                    if act is not None and qt.is_pose_sane(act):
                        act_int = [int(round(v)) for v in act[:JOINT_COUNT]]
                        if feedback_log is not None:
                            feedback_log.append(
                                {
                                    "t_rel_s": round(time.perf_counter() - t_begin, 3),
                                    "commanded": list(wp),
                                    "actual": act_int,
                                }
                            )
                        with self._lock:
                            self._refresh_kinematics_unlocked(act_int)
                        if pick_session is not None:
                            # Alignment writes before reading, unlike the steady follow loop.
                            self._observe_pick_frame(
                                pick_session,
                                stage="平滑对齐",
                                actual=act_int,
                                previous_command=wp,
                                command=wp,
                                leader_mapped=None,
                                read_ms=(measured_at - read_started) * 1000.0,
                                write_ms=(pick_session.last_write_at - write_started) * 1000.0,
                                gap_after_write_ms=gap_ms,
                                recorded_at=measured_at,
                            )
            next_t += dt
            rem = next_t - time.perf_counter()
            if rem > 0:
                time.sleep(rem)
        return last

    def _stream_planned_frames(
        self,
        bus: Any,
        frames: list[list[int]],
        fps: int,
        *,
        progress_range: tuple[float, float] = (0.0, 1.0),
        exec_hz: int = 20,
        read_every: int = 6,
        guard: Callable[[], None] | None = None,
        feedback: Callable[[list[int], list[int]], None] | None = None,
    ) -> list[int]:
        """Stream MuJoCo-planned frames at silky 20Hz macro-steps without per-frame readback blocking."""
        if len(frames) <= 1:
            return list(frames[-1]) if frames else list(self._snapshot.follower_ticks)
        with self._lock:
            gen = self._motion_gen
            cancel_ev = self._active_cancel_event
        stride = max(1, int(round(fps / exec_hz))) if fps > exec_hz else 1
        exec_frames = frames[::stride]
        if exec_frames[-1] != frames[-1]:
            exec_frames.append(frames[-1])
        step_dt = stride / max(1, fps)
        p0, p1 = progress_range
        total = max(1, len(exec_frames) - 1)
        last = list(exec_frames[0])
        next_t = time.perf_counter()

        for i, wp in enumerate(exec_frames[1:], 1):
            if self._stop_motion_event.is_set() or self._shutdown_event.is_set() or self._snapshot.estop:
                return last
            if guard:
                guard()
            if not self._safe_write_positions(bus, wp, gen, cancel_ev):
                return last
            last = list(wp)
            with self._lock:
                self._snapshot.ts = time.time()
                self._snapshot.motion_progress = p0 + (p1 - p0) * (i / total)
                self._refresh_commanded_unlocked(wp)
            if i == 1 or i % read_every == 0 or i == total:
                act = None
                try:
                    with self._serial_lock:
                        if self._can_write_motion(gen, cancel_ev):
                            act = bus.read_positions(retries=1)
                except Exception:
                    act = None
                self._require_v1_feedback(act)
                if act is not None and qt.is_pose_sane(act):
                    act_int = [int(round(v)) for v in act[:JOINT_COUNT]]
                    if feedback:
                        feedback(wp, act_int)
                    with self._lock:
                        self._snapshot.ts = time.time()
                        self._refresh_kinematics_unlocked(act_int)
            next_t += step_dt
            rem = next_t - time.perf_counter()
            if rem > 0:
                time.sleep(rem)
            elif rem < -step_dt * 2:
                next_t = time.perf_counter()
        return last

    def _verify_point_move(
        self,
        *,
        label: str,
        port: str,
        start: list[int],
        target: list[int],
        feedback_samples: list[dict[str, Any]],
        settle_timeout_s: float = 0.5,
        extra_meta: dict[str, Any] | None = None,
        jog_target_sent: bool | None = None,
    ) -> dict[str, Any]:
        """Verify actual hardware displacement and arrival via shared 4-state evaluator (no false pass)."""
        moved_axes = [i for i in range(JOINT_COUNT) if abs(int(target[i]) - int(start[i])) >= qt.MICRO_COMMAND_TICKS]
        max_span = max((abs(int(target[i]) - int(start[i])) for i in moved_axes), default=0)
        settle_tol = 15 if max_span <= 60 else 25
        ts_now = time.strftime("%Y-%m-%dT%H:%M:%S")
        abort_fn = lambda: self._stop_motion_event.is_set() or self._shutdown_event.is_set() or self._snapshot.estop  # noqa: E731
        settle_samples: list[tuple[float, list[int]]] = []

        try:
            with self._serial_lock:
                assert self._follower_bus is not None
                settled, _diffs = qt.wait_and_read_settled_pose(
                    self._follower_bus,
                    target,
                    settle_timeout_s=settle_timeout_s,
                    tolerance_ticks=settle_tol,
                    active_axes=moved_axes or None,
                    require_stable_samples=2,
                    samples_out=settle_samples,
                    reassert_goal=False,
                    should_abort_fn=abort_fn,
                )
        except Exception as exc:
            report = {
                "ok": False,
                "outcome": "stopped",
                "responded": False,
                "precision_ok": False,
                "label": label,
                "port": port,
                "ts": ts_now,
                "start": list(start),
                "target": list(target),
                "actual": None,
                "diffs": None,
                "moved_axes": moved_axes,
                "failed_axes": moved_axes or list(range(JOINT_COUNT)),
                "feedback_samples": list(feedback_samples),
                "reason": f"{label}回读超时或异常: {device_error(exc)}",
            }
            if extra_meta:
                report.update(extra_meta)
            with self._lock:
                self._snapshot.last_motion_report = report
                self._snapshot.error = report["reason"]
            self._emit_log(f"❌ {report['reason']} | 端口={port} | 起点={start} -> 目标={target}", "err")
            return report

        with self._lock:
            self._refresh_kinematics_unlocked(settled)

        report = qt.evaluate_point_move(
            label=label,
            port=port,
            start=start,
            target=target,
            actual=settled,
            samples=settle_samples,
        )
        report["feedback_samples"] = list(feedback_samples)
        if extra_meta:
            report.update(extra_meta)

        with self._lock:
            self._snapshot.last_motion_report = report
            if not report["ok"]:
                self._snapshot.error = report["reason"]

        outcome = report["outcome"]
        max_err_val = max(abs(d) for d in report["diffs"])
        if outcome == "passed":
            self._emit_log(
                f"✓ {label}实测到位 ({port}): {settled}（最大偏差 {max_err_val} ticks）",
                "ok",
            )
        elif outcome == "completed_with_bias":
            self._emit_log(
                f"⚠ {label}带静差完成 ({port}): {settled} | {report['reason']}",
                "warn",
            )
        elif outcome == "unverified":
            self._emit_log(
                f"ℹ {label}未验证 ({port}): {settled} | {report['reason']}",
                "warn",
            )
        else:
            zero_move = moved_axes and all(abs(int(settled[i]) - int(start[i])) <= qt.STATIONARY_NOISE_TICKS for i in moved_axes)
            hint = "（未检测到有效位移，控制来源、供电与舵机实际状态未核实，请结合现场排查）" if zero_move else ""
            if jog_target_sent is not None:
                message = _jog_failure_log(report, target_sent=jog_target_sent)
            else:
                message = (
                    f"❌ {label}失败（{outcome}）| 端口={port} | 起点={start} -> 目标={target} -> 实测={settled} | "
                    f"{report['reason']}"
                )
            self._emit_log(message + hint, "err")
        return report

    def measurement_arrival(self, expected_id: str | None = None) -> dict[str, Any]:
        """A completed PC jog can contribute to at most one measurement."""
        with self._lock:
            self._ensure_ready_for_motion()
            receipt = self._measurement_arrival
            if not receipt or not self._can_write_motion(receipt[0], None):
                raise RuntimeError("请在控制页完成一次实机点动，每次到达只采一次。")
            _, finished, arrival = receipt
            if expected_id is not None and arrival["id"] != expected_id:
                raise RuntimeError("点动记录已变化，请刷新后核对目标。")
            if time.perf_counter() - finished < 0.5:
                raise RuntimeError("正在等待点动稳定，请稍后采样。")
            return dict(arrival)

    def consume_measurement(self, arrival_id: str) -> None:
        with self._lock:
            if self._measurement_arrival and self._measurement_arrival[2]["id"] == arrival_id:
                self._measurement_arrival = None

    def jog_to(self, target_ticks: list[int | float], *, duration_s: float = 0.0) -> dict[str, Any]:
        limits = self.reload_config_limits()
        raw = qt.clamp_follower_pose(target_ticks)
        goal = qt.clamp_follower_pose(raw, joint_limits=limits)
        clamp_notes = qt.describe_limit_clamps(raw, goal)
        if clamp_notes:
            self._emit_log(f"[软限位保护] 已自动限幅: {', '.join(clamp_notes)}", "warn")

        def _work() -> None:
            with self._lock:
                self._snapshot.last_motion_report = None
                port = self._snapshot.follower_port
                generation = self._motion_gen
            with self._serial_lock:
                assert self._follower_bus is not None
                self._check_worker_write()
                cur = qt.read_verified_pose(self._follower_bus, warmup_discard=False)
            with self._lock:
                self._refresh_kinematics_unlocked(cur)
            dur = qt.compute_safe_duration(cur, goal, requested_s=duration_s, min_s=0.35, max_s=4.5)
            self._emit_log(f"点动开始 ({port})：起点 {cur} -> 目标 {goal} (耗时 {dur:.2f}s)...", "info")
            samples: list[dict[str, Any]] = []
            end = self._stream_waypoints(
                self._follower_bus,
                cur,
                goal,
                dur,
                joint_limits=limits,
                feedback_log=samples,
            )
            if not self._stop_motion_event.is_set() and not self._snapshot.estop:
                report = self._verify_point_move(
                    label="点动移动",
                    port=port,
                    start=cur,
                    target=end,
                    feedback_samples=samples,
                    settle_timeout_s=0.5,
                    jog_target_sent=end == goal,
                )
                with self._lock:
                    if (end == goal and report.get("actual") and self._motion_thread is threading.current_thread()
                            and self._can_write_motion(generation, self._active_cancel_event)):
                        self._measurement_arrival = (generation, time.perf_counter(), {
                            "id": uuid4().hex, "start": list(cur), "target": list(goal),
                            "actual": list(report["actual"]), "port": port,
                            "warning": "" if report["outcome"] == "passed" else report["reason"],
                        })

        self._launch_motion("JOG_CONTROL", "平滑点动目标位", _work)
        return self.get_snapshot()

    def set_gripper(self, action: str, value: int | None = None) -> dict[str, Any]:
        cfg = qt.load_sorting_config(self.config_path)
        if action == "open":
            target_g = int(cfg.get("open_gripper", qt.DEFAULT_OPEN_GRIPPER))
        elif action == "close":
            target_g = qt.DEFAULT_CLOSE_GRIPPER
        else:
            target_g = int(value if value is not None else qt.DEFAULT_OPEN_GRIPPER)
        target_g = max(qt.GRIPPER_MIN, min(qt.GRIPPER_MAX, target_g))

        with self._lock:
            cur = list(self._snapshot.follower_ticks)
        cur[5] = target_g
        return self.jog_to(cur, duration_s=0.55)

    def move_named_pose(self, pose_name: str, *, gripper_mode: str = "keep", via_transfer: bool = False) -> dict[str, Any]:
        cfg = qt.load_sorting_config(self.config_path)
        poses = cfg.get("poses") or {}
        target = poses.get(pose_name)
        if target is None:
            raise ValueError(f"点位 `{pose_name}` 尚未标定，请先记录或标定该点位。")
        limits = v1_joint_limits(cfg)
        transfer = poses.get("transfer") if (via_transfer and pose_name != "transfer") else None
        open_grip = int(cfg.get("open_gripper", qt.DEFAULT_OPEN_GRIPPER))

        def _work() -> None:
            with self._lock:
                self._snapshot.last_motion_report = None
                port = self._snapshot.follower_port
            with self._serial_lock:
                assert self._follower_bus is not None
                self._check_worker_write()
                cur = qt.read_verified_pose(self._follower_bus, warmup_discard=False)
            with self._lock:
                self._refresh_kinematics_unlocked(cur)
            start_pose = list(cur)
            samples: list[dict[str, Any]] = []
            if transfer:
                t_pose = qt.clamp_follower_pose(transfer, joint_limits=limits)
                t_pose[5] = cur[5]
                t_dur = qt.compute_safe_duration(cur, t_pose)
                cur = self._stream_waypoints(
                    self._follower_bus, cur, t_pose, t_dur, joint_limits=limits, progress_range=(0.0, 0.45), feedback_log=samples
                )
                if self._stop_motion_event.is_set():
                    return
            goal = qt.clamp_follower_pose(target, joint_limits=limits)
            if gripper_mode == "keep":
                goal[5] = cur[5]
            elif gripper_mode == "open":
                goal[5] = max(qt.GRIPPER_MIN, min(qt.GRIPPER_MAX, open_grip))
            dur = qt.compute_safe_duration(cur, goal)
            self._emit_log(f"平滑移至命名点位 `{pose_name}` ({port}) -> {goal} ({dur:.2f}s)...", "info")
            end = self._stream_waypoints(
                self._follower_bus, cur, goal, dur, joint_limits=limits, progress_range=(0.45 if transfer else 0.0, 1.0), feedback_log=samples
            )
            if not self._stop_motion_event.is_set() and not self._snapshot.estop:
                self._verify_point_move(
                    label=f"命名点位 `{pose_name}`",
                    port=port,
                    start=start_pose,
                    target=end,
                    feedback_samples=samples,
                    settle_timeout_s=0.6,
                )

        self._launch_motion("JOG_CONTROL", f"平滑移至 {pose_name}", _work)
        return self.get_snapshot()

    def save_current_pose(self, pose_name: str) -> dict[str, Any]:
        cfg = qt.load_sorting_config(self.config_path)
        limits = v1_joint_limits(cfg)
        with self._lock:
            pose = qt.clamp_follower_pose(self._snapshot.follower_ticks, joint_limits=limits)
        cfg.setdefault("poses", {})[pose_name] = pose
        qt.save_sorting_config(cfg, self.config_path)
        self._emit_log(f"✓ 已将当前姿态保存为 `{pose_name}`: {pose}", "ok")
        return {"pose": pose_name, "ticks": pose}

    def test_follower_gentle(
        self,
        *,
        amplitude: int = 180,
        lift_ticks: int = 260,
        profile: str = "full",
        include_base: bool = False,
    ) -> dict[str, Any]:
        prof = "two_axis" if str(profile).lower().replace("-", "_") == "two_axis" else "full"
        inc_base = bool(include_base) and prof == "full"
        limits = self.reload_config_limits()

        def _work() -> None:
            with self._lock:
                self._snapshot.last_test_report = None
                port = self._snapshot.follower_port
            with self._serial_lock:
                assert self._follower_bus is not None
                self._check_worker_write()
                start = qt.read_verified_pose(self._follower_bus, warmup_discard=False)
            with self._lock:
                self._refresh_kinematics_unlocked(start)

            def _should_abort() -> bool:
                return self._stop_motion_event.is_set() or self._shutdown_event.is_set() or self._snapshot.estop

            plan = qt.build_staged_self_test_plan(arm_role="follower", profile=prof, include_base=inc_base)
            planned_active_counts: dict[int, int] = {}
            for seg in plan:
                for ax in seg["active_axes"]:
                    planned_active_counts[ax] = planned_active_counts.get(ax, 0) + 1
            completed_active_counts: dict[int, int] = {}
            ever_failed_axes: set[int] = set()
            stages: list[dict[str, Any]] = []

            def _axis_labels(indices: list[int] | set[int]) -> list[str]:
                return [f"J{i + 1}({qt.JOINT_NAMES[i]})" for i in sorted(set(indices))]

            def _finish_report(
                ok: bool,
                *,
                aborted: bool = False,
                reason: str = "",
                failed_stage: str = "",
                failed_axes: list[int] | None = None,
            ) -> dict[str, Any]:
                for ax in failed_axes or []:
                    ever_failed_axes.add(ax)
                passed: list[int] = []
                all_failed = sorted(ever_failed_axes)
                untested: dict[int, str] = {}
                axis_status: dict[str, str] = {}
                for i in range(JOINT_COUNT):
                    key = f"J{i + 1}"
                    if i in ever_failed_axes:
                        axis_status[key] = "failed"
                    elif i in planned_active_counts and completed_active_counts.get(i, 0) >= planned_active_counts[i]:
                        passed.append(i)
                        axis_status[key] = "passed"
                    else:
                        axis_status[key] = "untested"
                        untested[i] = f"J{i + 1} {qt.JOINT_NAMES[i]}"
                rep = {
                    "ok": ok,
                    "aborted": aborted,
                    "arm_role": "follower",
                    "profile": prof,
                    "include_base": inc_base,
                    "port": port,
                    "start_pose": list(start),
                    "axis_status": axis_status,
                    "passed_axes": passed,
                    "passed_axis_labels": _axis_labels(passed),
                    "untested_axes": untested,
                    "failed_stage": failed_stage,
                    "failed_axes": list(failed_axes or all_failed),
                    "failed_axis_labels": _axis_labels(failed_axes or all_failed),
                    "reason": reason,
                    "stages": stages,
                }
                with self._lock:
                    self._snapshot.last_test_report = rep
                return rep

            valid, pre_reason, pre_axes = qt.validate_self_test_plan(
                start, plan, arm_role="follower", joint_limits=limits
            )
            if not valid:
                self._emit_log(f"[自检记录] 从臂自检起姿说明 [0/7 启动前检查]: {pre_reason}", "info")
                _finish_report(False, reason=pre_reason, failed_stage="0/7 启动前检查", failed_axes=pre_axes)
                return

            physics_mod = None
            world = None
            try:
                from . import photo_planner as _pp

                if _pp.mj is not None:
                    physics_mod = _pp
                    world = _pp.CollisionWorld(self.get_calibration(), self.get_lightbox_config())
                    self._emit_log("已启用 MuJoCo 物理引擎规划从臂自检轨迹（避障校验 + 20Hz 宏步长丝滑演示）", "info")
            except Exception as exc:
                self._emit_log(f"[自检记录] 物理引擎回退平滑插值: {exc}", "info")
                physics_mod = None
                world = None

            mode_desc = "两轴排错 (ID3→ID2→回程)" if prof == "two_axis" else (
                "完整自检含底座 (6轴)" if inc_base else "完整自检不含底座 (5轴，默认跳过 ID1)"
            )
            self._emit_log(f"从臂物理引擎自检启动 [{mode_desc}] | 起姿 S={list(start)} | 共 {len(plan)} 段", "info")

            cur_cmd = list(start)
            prev_actual = list(start)
            total = len(plan)
            for idx, seg in enumerate(plan):
                stage_name = seg["stage"]
                target = [int(start[i]) + int(seg["offsets"][i]) for i in range(JOINT_COUNT)]
                p_range = (idx / total, (idx + 1) / total)

                if _should_abort():
                    self._emit_log(f"[自检记录] 从臂自检已停止（{stage_name}）", "info")
                    _finish_report(False, aborted=True, reason=f"测试已停止（{stage_name}）", failed_stage=stage_name)
                    return

                self._emit_log(f"[{idx + 1}/{total}] {stage_name} -> 目标 {target}", "info")
                if world is not None and physics_mod is not None:
                    with self._lock:
                        cancel_ev = self._active_cancel_event or self._stop_motion_event
                    allow_fold = (
                        cur_cmd[:2] == target[:2]
                        and cur_cmd[3:] == target[3:]
                        and target[2] < cur_cmd[2]
                    )
                    planned = physics_mod.plan_self_test_segment(
                        world,
                        cur_cmd,
                        target,
                        limits,
                        cancel_ev,
                        speed=286.0,
                        acceleration=352.0,
                        margin_mm=5.0,
                        fps=20,
                        allow_fold_return=allow_fold,
                    )
                    sent_end = self._stream_planned_frames(
                        self._follower_bus,
                        planned["frames"],
                        planned["fps"],
                        progress_range=p_range,
                        exec_hz=20,
                        read_every=6,
                    )
                else:
                    sent_end = self._stream_waypoints(
                        self._follower_bus,
                        cur_cmd,
                        target,
                        max(0.32, seg["duration_s"] * 0.59),
                        joint_limits=limits,
                        hz=20,
                        progress_range=p_range,
                    )

                if _should_abort():
                    self._emit_log(f"[自检记录] 从臂自检已在 [{stage_name}] 停止", "info")
                    _finish_report(False, aborted=True, reason=f"测试已停止（{stage_name}）", failed_stage=stage_name)
                    return

                # 仅做单次快速回读刷新 3D 孪生并记录偏差；严禁红/黄报错显示，统一灰色 info 记录
                with self._serial_lock:
                    assert self._follower_bus is not None
                    actual = qt.read_verified_pose(self._follower_bus, warmup_discard=False)
                with self._lock:
                    self._refresh_kinematics_unlocked(actual)

                stalled_axes: list[int] = []
                stall_reasons: list[str] = []
                for ax in seg["active_axes"]:
                    exp_d = int(target[ax]) - int(prev_actual[ax])
                    act_d = int(actual[ax]) - int(prev_actual[ax])
                    if abs(exp_d) >= 40 and (act_d * exp_d <= 0 or abs(act_d) <= 5):
                        stalled_axes.append(ax)
                        stall_reasons.append(
                            f"J{ax + 1}({qt.JOINT_NAMES[ax]}) 位移偏小 "
                            f"(起点={prev_actual[ax]}, 目标={target[ax]} [{exp_d:+d}], 实测={actual[ax]} [{act_d:+d}])"
                        )

                stage_ok = len(stalled_axes) == 0
                stages.append(
                    {
                        "ok": stage_ok,
                        "outcome": "passed" if stage_ok else "stopped",
                        "stage": stage_name,
                        "baseline": list(prev_actual),
                        "target": list(target),
                        "actual": list(actual),
                        "diffs": [actual[i] - target[i] for i in range(JOINT_COUNT)],
                        "active_axes": list(seg["active_axes"]),
                        "failed_axes": stalled_axes,
                        "reason": "; ".join(stall_reasons) if stall_reasons else "OK",
                    }
                )

                if not stage_ok:
                    reason_str = "; ".join(stall_reasons)
                    self._emit_log(f"[自检记录] 从臂自检偏差备注 [{stage_name}]: {reason_str}", "info")
                    _finish_report(False, reason=reason_str, failed_stage=stage_name, failed_axes=stalled_axes)
                    return

                for ax in seg["active_axes"]:
                    completed_active_counts[ax] = completed_active_counts.get(ax, 0) + 1
                cur_cmd = list(sent_end)
                prev_actual = list(actual)

            max_err = max(abs(prev_actual[i] - start[i]) for i in range(JOINT_COUNT))
            passed_cnt = sum(
                1 for ax, need in planned_active_counts.items() if completed_active_counts.get(ax, 0) >= need
            )
            self._emit_log(
                f"✓ 从臂物理引擎自检完成！（通过 {passed_cnt}/6 轴，实测末位偏差 {max_err} ticks）",
                "ok",
            )
            _finish_report(True, reason=f"物理引擎自检完成（通过 {passed_cnt}/6 轴，最大回位偏差 {max_err} ticks）")

        label = "从臂两轴排错自检 (ID3→ID2)" if prof == "two_axis" else (
            "从臂 6 轴分轴自检 (含底座)" if inc_base else "从臂 5 轴分轴自检 (不含底座)"
        )
        self._launch_motion("JOG_CONTROL", label, _work, silent_errors=True)
        return self.get_snapshot()

    def play_trajectory(
        self,
        name: str,
        *,
        reverse: bool = False,
        speed: float = 1.0,
        gripper_mode: str = "recorded",
        play_hz: int = qt.DEFAULT_PLAY_HZ,
        force_bridge: bool = False,
    ) -> dict[str, Any]:
        traj = qt.load_trajectory(name, self.traj_dir)
        cfg = qt.load_sorting_config(self.config_path)
        limits = v1_joint_limits(cfg)
        open_grip = int(cfg.get("open_gripper", qt.DEFAULT_OPEN_GRIPPER))

        clamped = [qt.clamp_follower_pose(f, joint_limits=limits) for f in traj["frames"]]
        if any(a != b for a, b in zip(traj["frames"], clamped, strict=False)):
            clamped = qt.trim_idle_ends(clamped, threshold=4, keep_margin=2)

        seq = list(reversed(clamped)) if reverse else list(clamped)
        src_fps = float(traj.get("fps", qt.DEFAULT_RECORD_FPS))
        spd = max(0.2, min(2.0, float(speed)))
        hz = max(30, min(120, int(play_hz)))

        def _work() -> None:
            with self._serial_lock:
                assert self._follower_bus is not None
                self._check_worker_write()
                cur = qt.read_verified_pose(self._follower_bus, warmup_discard=False)
            keep_grip = cur[5]

            def _apply_g(f: list[int]) -> list[int]:
                out = list(f)
                if gripper_mode == "keep":
                    out[5] = keep_grip
                return qt.clamp_follower_pose(out, joint_limits=limits)

            entry_goal = _apply_g(seq[0])
            exit_goal = _apply_g(seq[-1])
            dist_start = max(abs(a - b) for a, b in zip(cur, entry_goal, strict=False))
            dist_end = max(abs(a - b) for a, b in zip(cur, exit_goal, strict=False))
            if not force_bridge and dist_end <= 180 and dist_start >= 450:
                raise RuntimeError(
                    f"防撞拦截：从臂已在终点附近（距终点 {dist_end} ticks，距起点 {dist_start} ticks），请改用{'正向' if reverse else '反向'}回放！"
                )

            if dist_start > 15:
                bdur = qt.compute_safe_duration(cur, entry_goal, min_s=0.8, max_s=4.5)
                self._emit_log(f"[1/2] 平滑衔接轨迹起点（跨度 {dist_start} ticks，{bdur:.1f}s）...", "info")
                cur = self._stream_waypoints(self._follower_bus, cur, entry_goal, bdur, joint_limits=limits, progress_range=(0.0, 0.12))
                if self._stop_motion_event.is_set():
                    return

            play_frames = qt.resample_trajectory(seq, src_fps=src_fps, speed=spd, play_hz=hz, joint_limits=limits)
            self._emit_log(f"[2/2] 以 {hz}Hz 统一路径进度回放轨迹 `{name}`（{'反向' if reverse else '正向'}，共 {len(play_frames)} 步）...", "info")
            dt = 1.0 / hz
            t_play_start = time.perf_counter()
            next_t = t_play_start
            start_play_pose = list(cur)
            last_sent = list(cur)
            total = len(play_frames)
            last_idx = max(0, total - 1)
            cursor = 0.0
            step_scale = 1.0
            tick_idx = 0
            max_lag_ticks = 0
            slowdown_events: list[dict[str, Any]] = []
            feedback_samples: list[dict[str, Any]] = []
            last_progress_pose: list[int] | None = None
            stall_since: float | None = None

            with self._lock:
                play_gen = self._motion_gen
                play_cancel = self._active_cancel_event
                port = self._snapshot.follower_port

            while True:
                if self._stop_motion_event.is_set() or self._shutdown_event.is_set():
                    self._emit_log("回放已中止，已停止下发指令。", "warn")
                    return
                tick_idx += 1
                i0 = min(last_idx, int(math.floor(cursor)))
                i1 = min(last_idx, i0 + 1)
                frac = cursor - i0
                f0 = play_frames[i0]
                f1 = play_frames[i1]
                interp = [int(round(f0[j] + (f1[j] - f0[j]) * frac)) for j in range(JOINT_COUNT)]
                wp = _apply_g(interp)

                if not self._safe_write_positions(self._follower_bus, wp, play_gen, play_cancel):
                    self._emit_log("回放已中止（急停/代次取消），已停止下发指令。", "warn")
                    return
                last_sent = wp
                with self._lock:
                    self._snapshot.ts = time.time()
                    self._snapshot.motion_progress = 0.12 + 0.88 * (cursor / max(1, last_idx))
                    self._refresh_commanded_unlocked(wp)

                # 周期性读取真实反馈：慢轴落后时同步降低全臂进度增量（禁止突发补帧），长期停滞则保护停止
                if tick_idx == 1 or tick_idx % 8 == 0 or cursor >= last_idx:
                    act = None
                    try:
                        with self._serial_lock:
                            if self._can_write_motion(play_gen, play_cancel):
                                act = self._follower_bus.read_positions(retries=1)
                    except Exception:
                        act = None
                    self._require_v1_feedback(act)
                    if act is not None and qt.is_pose_sane(act):
                        act_int = [int(round(v)) for v in act[:JOINT_COUNT]]
                        with self._lock:
                            self._refresh_kinematics_unlocked(act_int)
                        lag = max(abs(act_int[j] - wp[j]) for j in range(JOINT_COUNT))
                        if lag > max_lag_ticks:
                            max_lag_ticks = lag
                        feedback_samples.append(
                            {
                                "t_rel_s": round(time.perf_counter() - t_play_start, 3),
                                "cursor": round(cursor, 2),
                                "lag_ticks": lag,
                                "commanded": list(wp),
                                "actual": act_int,
                            }
                        )
                        if lag > 70:
                            new_scale = 0.35 if lag > 130 else 0.55
                            if new_scale < step_scale:
                                slowdown_events.append(
                                    {
                                        "t_rel_s": round(time.perf_counter() - t_play_start, 3),
                                        "cursor": round(cursor, 1),
                                        "lag_ticks": lag,
                                        "scale": new_scale,
                                        "reason": f"慢轴滞后 {lag} ticks，全臂同步降速至 {int(new_scale * 100)}%",
                                    }
                                )
                            step_scale = new_scale
                        else:
                            step_scale = min(1.0, step_scale + 0.15)

                        # 停滞保护：大滞后且连续 1.5s 无有效进展 -> 立即停机不误报完成
                        now_m = time.monotonic()
                        if lag > 140:
                            if last_progress_pose is None or max(abs(act_int[j] - last_progress_pose[j]) for j in range(JOINT_COUNT)) > 6:
                                last_progress_pose = act_int
                                stall_since = now_m
                            elif stall_since is not None and (now_m - stall_since) >= 1.5:
                                reason = f"轨迹回放中途停滞超时（滞后 {lag} ticks，持续无进展 ≥1.5s），已停止推进。"
                                rep = {
                                    "ok": False,
                                    "outcome": "stopped",
                                    "responded": False,
                                    "precision_ok": False,
                                    "label": f"轨迹 `{name}` 回放",
                                    "port": port,
                                    "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                    "start": start_play_pose,
                                    "target": wp,
                                    "actual": act_int,
                                    "diffs": [act_int[j] - wp[j] for j in range(JOINT_COUNT)],
                                    "moved_axes": list(range(JOINT_COUNT)),
                                    "failed_axes": [j for j in range(JOINT_COUNT) if abs(act_int[j] - wp[j]) > 100],
                                    "feedback_samples": feedback_samples,
                                    "slowdown_events": slowdown_events,
                                    "max_lag_ticks": max_lag_ticks,
                                    "reason": reason,
                                }
                                with self._lock:
                                    self._snapshot.last_motion_report = rep
                                    self._snapshot.error = reason
                                self._emit_log(f"❌ {reason}", "err")
                                return
                        else:
                            last_progress_pose = act_int
                            stall_since = None

                if cursor >= last_idx:
                    break
                cursor = min(float(last_idx), cursor + step_scale)

                next_t += dt
                rem = next_t - time.perf_counter()
                if rem > 0:
                    time.sleep(rem)
                else:
                    # 禁止积压后突发补帧：仅重置节拍基准，保持单步连续推进
                    next_t = time.perf_counter()

            if gripper_mode == "open" and not self._stop_motion_event.is_set():
                og = list(last_sent)
                og[5] = max(qt.GRIPPER_MIN, min(qt.GRIPPER_MAX, open_grip))
                last_sent = self._stream_waypoints(self._follower_bus, last_sent, og, 0.55, joint_limits=limits, progress_range=(0.95, 1.0))

            if not self._stop_motion_event.is_set() and not self._snapshot.estop:
                self._verify_point_move(
                    label=f"轨迹 `{name}` 回放",
                    port=port,
                    start=start_play_pose,
                    target=last_sent,
                    feedback_samples=feedback_samples,
                    settle_timeout_s=0.6,
                    extra_meta={
                        "slowdown_events": slowdown_events,
                        "max_lag_ticks": max_lag_ticks,
                    },
                )

        self._launch_motion("TRAJ_PLAYBACK", f"{'反向' if reverse else '正向'}回放 {name}", _work)
        return self.get_snapshot()

    def sort_source(self) -> tuple[int, Any]:
        """Bind one preview to the active powered PC session and motion generation."""
        with self._lock:
            self._ensure_ready_for_motion()
            if not self._snapshot.torque_enabled or not self._can_write_motion(self._motion_gen, None):
                raise RuntimeError("请在电脑控制下请求上电，保持控制页面在线。")
            return self._motion_gen, self._follower_bus

    def launch_sort(self, source: tuple[int, Any], cancel: threading.Event, worker: Callable[[], None]) -> None:
        with self._lock:
            if cancel.is_set() or source != self.sort_source():
                raise RuntimeError("控制状态或起姿已变化，请重新识别。")
            self._launch_motion("JOG_CONTROL", "按颜色分拣", worker, cancel_event=cancel)

    def sort_read(self) -> list[int]:
        """Closed-loop reads belong to the motion worker, never an unverified browser pose."""
        with self._serial_lock:
            self._check_worker_write()
            assert self._follower_bus is not None
            started = time.perf_counter()
            try:
                actual = qt.read_verified_pose(self._follower_bus, warmup_discard=False, retries=1)
            except Exception as exc:
                self._require_v1_feedback(None, read_started=started, cause=exc)
                raise
            self._check_worker_write()
            with self._lock:
                self._snapshot.ts = time.time()
                self._refresh_kinematics_unlocked(actual)
            return actual

    def sort_segment(
        self, frames: list[list[int]], guard: Callable[[], None],
        feedback: Callable[[list[int], list[int]], None],
    ) -> None:
        with self._serial_lock:
            self._check_worker_write()
            device = self._follower_bus
        end = self._stream_planned_frames(device, frames, 20, read_every=3, guard=guard, feedback=feedback)
        guard()
        if end != frames[-1]:
            raise RuntimeError("分拣轨迹已中断。")

    def launch_pick(
        self, session: int, page_id: str, pulse_token: str, cancel: threading.Event, worker: Callable[[], None],
    ) -> None:
        """Reserve the same PC motion slot as jog/return before opening either camera."""
        with self._lock:
            self._ensure_ready_for_motion()
            link = self._v1
            if not link or session != link.session:
                raise RuntimeError("控制方式已变化，请重新确认示教")
            self._check_page_frame(link, page_id, pulse_token)
            leader = self._snapshot.leader_port.strip()
            if not leader or leader.casefold() == self._snapshot.follower_port.strip().casefold():
                raise RuntimeError("请先识别主臂，主臂和从臂需要不同串口")
            self._launch_motion("TELEOP_RECORD", "抓取示教", worker, cancel_event=cancel)

    def pick_valid(self, cancel: threading.Event) -> bool:
        """Check lease independently of a normal user-requested end of episode."""
        with self._lock:
            return self._active_cancel_event is cancel and self._can_write_motion(self._motion_gen, None)

    def _teaching_leader(self) -> tuple[Any, bool]:
        """Wait out an idle sample, then exclusively own this device until the motion exits."""
        with self._leader_io:
            with self._lock:
                self._check_worker_write()
                if self._leader_bus is not None:
                    return self._leader_bus, False
                port = self._snapshot.leader_port
            device = self._bus_factory(port=port, baudrate=self._baudrate)
            try:
                device.connect()
                if device.listen_identity()[0] != "leader":
                    raise RuntimeError(f"{port} 未收到主臂身份帧，已取消示教")
                with self._lock:
                    self._check_worker_write()
                    self._leader_bus = device
                    self._leader_health.received()
                    self._snapshot.leader_connected = True
                return device, True
            except Exception as exc:
                with self._lock:
                    self._leader_health.error = device_error(exc)
                device.disconnect()
                raise

    def follow_pick(
        self,
        cancel: threading.Event,
        ready: Callable[[], None],
        sample: Callable[..., tuple[int, float] | None] | None,
    ) -> None:
        """Run wired teaching at control frequency. Record only completed host writes, never alignment.

        Recording/sampling exceptions are strictly isolated at the enqueue boundary and can NEVER
        interrupt following. Real serial/leader/feedback/lease/E-stop faults still halt immediately.
        """
        with self._lock:
            self._check_worker_write()
            gen = self._motion_gen
            session_id = self._v1.session if self._v1 is not None else 0
            follower = self._follower_bus
            pick_session = _PickSession(gen, self._snapshot.follower_port, self._snapshot.motion_label)
            self._feedback_trace.clear()
            self._last_fault_snapshot = None
        limits = self.reload_config_limits()
        leader, own = self._teaching_leader()
        try:
            initial = self._read_leader(leader, teaching=True)
            read_started_init = None
            try:
                with self._serial_lock:
                    self._check_worker_write()
                    read_started_init = time.perf_counter()
                    current = qt.read_verified_pose(follower, warmup_discard=False)
            except Exception as exc:
                if read_started_init is not None:
                    self._require_v1_feedback(
                        None, read_started=read_started_init, cause=exc, pick_session=pick_session, stage="初始读位"
                    )
                raise
            with self._lock:
                self._check_worker_write()
                try:
                    leader.set_torque(False)
                except Exception as exc:
                    self._release_leader(leader, f"主臂无法卸力 · {device_error(exc)}")
                    raise
            start = qt.clamp_follower_pose(map_leader_to_follower(initial), joint_limits=limits)
            duration = qt.compute_safe_duration(current, start, min_s=0.7, max_s=3.0)
            note = "仅跟随，不录制" if sample is None else "这段动作不计入示范"
            self._emit_log(f"抓取示教 · 平滑对齐主臂（{duration:.1f} 秒），{note}")
            command = self._stream_waypoints(
                follower, current, start, duration, joint_limits=limits, alignment_leader=leader,
                pick_session=pick_session,
            )
            if cancel.is_set():
                return
            self._check_worker_write()
            try:
                ready()
            except Exception as exc:
                self._emit_log(f"抓取示教 · 录制初始化异常，已降级为仅跟随：{exc}", "warn")
            follow_started = time.perf_counter()
            deadline = follow_started
            seq = 0
            last_frames = 0
            last_fps = 0.0
            last_sample_warn = 0.0
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="pick-leader") as io:
                while not cancel.is_set():
                    # Independent USB ports, but follower reads must serialize with the heartbeat.
                    if not self._can_write_motion(gen, cancel):
                        return
                    pending = io.submit(self._read_leader, leader, teaching=True)
                    read_started = None
                    gap_ms = None
                    try:
                        with self._serial_lock:
                            if not self._can_write_motion(gen, cancel):
                                return
                            read_started = time.perf_counter()
                            if pick_session.last_write_at is not None:
                                gap_ms = (read_started - pick_session.last_write_at) * 1000.0
                            actual = follower.read_positions(retries=1)
                            measured_at = time.perf_counter()
                    except Exception as exc:
                        self._require_v1_feedback(
                            None,
                            read_started=read_started,
                            cause=exc,
                            pick_session=pick_session,
                            stage="正式跟随",
                            started_at=follow_started,
                            gap_after_write_ms=gap_ms,
                        )
                        raise RuntimeError("从臂位置读取失败") from exc
                    self._require_v1_feedback(
                        actual,
                        read_started=read_started,
                        pick_session=pick_session,
                        stage="正式跟随",
                        started_at=follow_started,
                        gap_after_write_ms=gap_ms,
                    )
                    try:
                        raw = pending.result(timeout=0.15)
                    except TimeoutError as exc:
                        if not self._estop_requested.is_set():
                            self.estop()
                        self._release_leader(leader, "主臂串口响应超时，示教已中止")
                        raise RuntimeError("未取得有效主臂位置，示教已中止") from exc
                    mapped = qt.clamp_follower_pose(map_leader_to_follower(raw), joint_limits=limits)
                    prev_command = command
                    command = qt.clamp_step_pose(command, mapped, joint_limits=limits)
                    with self._serial_lock:
                        write_started = time.perf_counter()
                        if not self._safe_write_positions(follower, command, gen, cancel):
                            return
                        sent_at = time.perf_counter()
                    pick_session.last_write_at = sent_at
                    ticks = [int(v) for v in actual]
                    if sample is not None:
                        seq += 1
                        try:
                            stats = sample(ticks, list(command), measured_at, sent_at, seq, session_id, gen)
                            if isinstance(stats, tuple) and len(stats) == 2:
                                last_frames, last_fps = int(stats[0]), float(stats[1])
                        except Exception as exc:
                            now_warn = time.perf_counter()
                            if now_warn - last_sample_warn >= 5.0:
                                last_sample_warn = now_warn
                                self._emit_log(f"抓取示教 · 录制投递异常（跟随继续）：{exc}", "warn")
                    with self._lock:
                        if not self._can_write_motion(gen, cancel):
                            return
                        snap = self._snapshot
                        snap.ts = time.time()
                        snap.record_frames, snap.record_fps = last_frames, last_fps
                        snap.leader_ticks, snap.leader_mapped = [int(v) for v in raw], mapped
                        self._refresh_commanded_unlocked(command)
                        self._refresh_kinematics_unlocked(ticks)
                    self._observe_pick_frame(
                        pick_session,
                        stage="正式跟随",
                        actual=ticks,
                        previous_command=prev_command,
                        command=command,
                        leader_mapped=mapped,
                        read_ms=(measured_at - read_started) * 1000.0,
                        write_ms=(sent_at - write_started) * 1000.0,
                        gap_after_write_ms=gap_ms,
                        recorded_at=measured_at,
                    )
                    deadline = max(deadline + 1 / PICK_FOLLOW_HZ, time.perf_counter())
                    cancel.wait(max(0, deadline - time.perf_counter()))
        finally:
            self._feedback_trace.clear()
            if own:
                self._release_leader(leader)
            with self._lock:
                if self._active_cancel_event is cancel:
                    self._snapshot.record_frames = self._snapshot.record_fps = 0

    def start_record_trajectory(self, name: str, *, mode: str = "teleop", fps: int = 60) -> dict[str, Any]:
        if mode not in ("leader", "teleop"):
            raise RuntimeError("掉电后无法保持控制，暂不支持从臂卸力录制")
        clean_name = qt.sanitize_traj_name(name)
        target_fps = max(10, min(100, int(fps)))
        limits = self.reload_config_limits()
        self._stop_record_event.clear()
        self._last_record_result = {"saved": False, "name": clean_name, "frames": 0, "fps": float(target_fps)}

        def _work() -> None:
            l_bus = None
            own_leader = False
            frames: list[list[int]] = []
            io_pool = ThreadPoolExecutor(max_workers=1) if mode == "teleop" else None
            try:
                l_bus, own_leader = self._teaching_leader()
                with self._lock:
                    self._check_worker_write()
                    l_bus.set_torque(False)

                if mode == "teleop":
                    assert self._follower_bus is not None and l_bus is not None
                    with self._serial_lock:
                        self._check_worker_write()
                        f_cur = qt.read_verified_pose(self._follower_bus, warmup_discard=False)
                    l_raw = self._read_leader(l_bus, teaching=True)
                    l_start = qt.clamp_follower_pose(map_leader_to_follower(l_raw), joint_limits=limits)
                    adur = qt.compute_safe_duration(f_cur, l_start, min_s=0.7, max_s=3.0)
                    self._emit_log(f"录制 `{clean_name}`：先平滑对齐起点 ({adur:.1f}s)...", "info")
                    cur_cmd = self._stream_waypoints(
                        self._follower_bus, f_cur, l_start, adur, joint_limits=limits, alignment_leader=l_bus
                    )
                else:
                    assert l_bus is not None
                    cur_cmd = qt.clamp_follower_pose(
                        map_leader_to_follower(self._read_leader(l_bus, teaching=True)), joint_limits=limits
                    )

                self._emit_log(f"● 开始以 {target_fps}Hz 录制轨迹 `{clean_name}`（点击「停止录制并保存」结束）", "ok")
                dt = 1.0 / target_fps
                t_start = time.perf_counter()
                next_t = t_start

                with self._lock:
                    rec_gen = self._motion_gen
                    rec_cancel = self._active_cancel_event
                while not self._stop_record_event.is_set() and not self._stop_motion_event.is_set() and not self._shutdown_event.is_set():
                    elapsed = time.perf_counter() - t_start
                    if elapsed >= 90.0:
                        break
                    fut_f = None
                    if mode == "teleop":
                        assert self._follower_bus is not None and l_bus is not None and io_pool is not None
                        fut_f = io_pool.submit(self._follower_bus.read_positions, 1)
                    try:
                        l_raw = self._read_leader(l_bus, teaching=True)
                    except RuntimeError:
                        if not self._estop_requested.is_set():
                            raise
                        # Complete the interrupted-draft path without issuing another goal.
                        break
                    if fut_f is not None:
                        try:
                            f_act = fut_f.result(timeout=0.1)
                        except (TimeoutError, OSError, ConnectionError, RuntimeError):
                            f_act = None
                        self._require_v1_feedback(f_act)
                        if l_raw is not None and qt.is_pose_sane(l_raw):
                            mapped = qt.clamp_follower_pose(map_leader_to_follower(l_raw), joint_limits=limits)
                            cur_cmd = qt.clamp_step_pose(cur_cmd, mapped, joint_limits=limits)
                            if not self._safe_write_positions(self._follower_bus, cur_cmd, rec_gen, rec_cancel):
                                break
                            rec = qt.clamp_follower_pose(f_act, joint_limits=limits) if (f_act is not None and qt.is_pose_sane(f_act)) else list(cur_cmd)
                            frames.append(rec)
                            with self._lock:
                                self._snapshot.ts = time.time()
                                self._snapshot.record_frames = len(frames)
                                self._snapshot.record_fps = len(frames) / max(0.05, elapsed)
                                self._refresh_commanded_unlocked(cur_cmd)
                                if f_act is not None and qt.is_pose_sane(f_act):
                                    self._refresh_kinematics_unlocked(f_act)
                    else:
                        if l_raw is not None and qt.is_pose_sane(l_raw):
                            cur_cmd = qt.clamp_follower_pose(map_leader_to_follower(l_raw), joint_limits=limits)
                            frames.append(list(cur_cmd))
                            with self._lock:
                                # No follower sample was taken in leader-only recording.
                                self._snapshot.leader_ticks = list(l_raw)
                                self._snapshot.leader_mapped = list(cur_cmd)
                                self._snapshot.telemetry_stale = True
                                self._snapshot.record_frames = len(frames)
                                self._snapshot.record_fps = len(frames) / max(0.05, elapsed)

                    next_t += dt
                    rem = next_t - time.perf_counter()
                    if rem > 0:
                        time.sleep(rem)
                    elif rem < -dt * 2:
                        next_t = time.perf_counter()

                total_t = max(0.05, time.perf_counter() - t_start)
                aborted = self._stop_motion_event.is_set() or self._shutdown_event.is_set() or self._snapshot.estop
                if len(frames) >= 2:
                    m_fps = len(frames) / total_t
                    saved_fps = round(m_fps, 1) if (total_t >= 0.4 and 5.0 <= m_fps <= target_fps * 1.15) else float(target_fps)
                    trimmed = qt.trim_idle_ends(frames)
                    if aborted:
                        draft_name = f"{clean_name}_aborted"
                        out = qt.save_trajectory(draft_name, trimmed, fps=saved_fps, mode=mode, traj_dir=self.traj_dir)
                        self._last_record_result = {
                            "saved": False,
                            "aborted": True,
                            "draft_name": draft_name,
                            "name": clean_name,
                            "frames": len(trimmed),
                            "fps": saved_fps,
                        }
                        self._emit_log(
                            f"⚠️ 录制因急停/异常中断，未覆盖原轨迹 `{clean_name}`，已另存草稿 {out.name}（{len(trimmed)} 帧）。",
                            "warn",
                        )
                    else:
                        out = qt.save_trajectory(clean_name, trimmed, fps=saved_fps, mode=mode, traj_dir=self.traj_dir)
                        cfg = qt.load_sorting_config(self.config_path)
                        if clean_name in cfg.get("poses", {}):
                            cfg["poses"][clean_name] = list(trimmed[-1])
                            qt.save_sorting_config(cfg, self.config_path)
                        self._last_record_result = {
                            "saved": True,
                            "name": clean_name,
                            "frames": len(trimmed),
                            "fps": saved_fps,
                        }
                        self._emit_log(f"✓ 轨迹 `{clean_name}` 已保存（{len(trimmed)} 帧 @ 实测 {saved_fps:.1f}Hz -> {out.name}）", "ok")
                else:
                    self._last_record_result = {"saved": False, "name": clean_name, "frames": len(frames), "fps": float(target_fps)}
                    self._emit_log("录制帧数不足 2 帧，未保存轨迹。", "warn")
            finally:
                if io_pool is not None:
                    io_pool.shutdown(wait=False)
                if own_leader and l_bus is not None:
                    self._release_leader(l_bus)
                with self._lock:
                    self._snapshot.record_frames = 0
                    self._snapshot.record_fps = 0.0

        self._launch_motion("TELEOP_RECORD", f"录制轨迹 {clean_name} ({mode}@{target_fps}Hz)", _work)
        return self.get_snapshot()

    def stop_record_trajectory(self) -> dict[str, Any]:
        self._stop_record_event.set()
        self._emit_log("已发出停止录制信号，正在裁剪并保存轨迹...", "info")
        th = self._motion_thread
        if th is not None and th.is_alive():
            th.join(timeout=3.0)
        return dict(self._last_record_result)
