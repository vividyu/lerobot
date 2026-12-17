#!/usr/bin/env python3
"""NexArm 快速测试、点位移动与完整轨迹录制/回放工具（对应 `nexarm.py` [T] 快捷菜单）。

提供零额外视觉依赖、启动即用的安全真机测试与轨迹控制子命令：
    test-leader       小幅度测试主臂（临时上力矩 -> 腕/底座/夹爪微动复位 -> 自动卸力矩）
    test-follower     小幅度测试从臂（夹爪/腕/底座微动复位，全程保持力矩防下坠）
    move-pose         平滑移动从臂到指定单点（自动限速 + 到位稳态校验）
    record-traj       录制 30Hz 完整运动轨迹（支持主从联动实时录制 / 手扶从臂拖动录制）
    play-traj         按录制轨迹平滑回放（支持正向进入 / 反向原路退回 / 调速 / 夹爪保持）
    list-traj         列出本地已保存的完整轨迹
    teach-quick-pose  快速标定单个或常用点位并写入 examples/nexarm/sorting_bins.json
    gripper           单独平滑控制从臂夹爪开合 / 指定位置
    read-joints       纯只读查看主/从臂当前 6 轴关节位置与映射对照（不动臂）
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import re
import struct
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

import serial

from lerobot.motors.nexarm.nexarm import (
    CMD_LEROBOT_MODE,
    JOINT_COUNT,
    JOINT_NAMES,
    POSITION_MAX,
    POSITION_MIN,
    SYSTEM_ID,
    NexArmMotorsBus,
    build_frame,
    map_leader_to_follower,
)

CMD_ESPNOW_SYNC_CTRL = 33
CMD_SET_MOVE_ACC = 56
CMD_PC_SYNC_TEACH = 69
CMD_SYNC_TEACH_ENTER = 128
CMD_SYNC_TEACH_EXIT = 129

if os.name == "nt":
    import msvcrt

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_SORTING_CONFIG = SCRIPT_DIR / "sorting_bins.json"
DEFAULT_TRAJ_DIR = SCRIPT_DIR / "trajectories"
DEFAULT_TELEOP_YAML = SCRIPT_DIR / "teleoperate.yaml"
DEFAULT_INFERENCE_YAML = SCRIPT_DIR / "inference.yaml"

GRIPPER_MIN = 1195
GRIPPER_MAX = 2833
DEFAULT_OPEN_GRIPPER = 1550
DEFAULT_CLOSE_GRIPPER = 2600

# 从臂 6 轴默认行程范围（J1~J5 放开全行程 0~4095，不设人为软限位；仅 J6 夹爪保留物理行程 1195~2833）
DEFAULT_FOLLOWER_JOINT_LIMITS: tuple[tuple[int, int], ...] = (
    (0, 4095),
    (0, 4095),
    (0, 4095),
    (0, 4095),
    (0, 4095),
    (GRIPPER_MIN, GRIPPER_MAX),
)

# 单点插值默认安全角速度上限（ticks/s），避免重负载大臂跨度过大时丢步或跟不上
SAFE_TICKS_PER_SEC = 350.0
DEFAULT_RECORD_FPS = 60
DEFAULT_PLAY_HZ = 100
DEFAULT_SMOOTH_HZ = 60
TELEOP_MAX_STEP_TICKS = 220

POSE_LABELS: dict[str, str] = {
    "lightbox": "灯箱位 (lightbox)",
    "home": "待命位 (home)",
    "inspect": "识别悬停位 (inspect)",
    "transfer": "安全中转位 (transfer)",
}


# ============================================================================
# 配置、轨迹读写与安全运动纯函数
# ============================================================================


def load_sorting_config(path: Path = DEFAULT_SORTING_CONFIG) -> dict[str, Any]:
    base: dict[str, Any] = {
        "backend_url": "http://127.0.0.1:8000",
        "open_gripper": DEFAULT_OPEN_GRIPPER,
        "joint_limits": [list(pair) for pair in DEFAULT_FOLLOWER_JOINT_LIMITS],
        "poses": {"home": None, "lightbox": None, "inspect": None, "transfer": None},
        "bins": {},
    }
    if not path.is_file():
        return base
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        merged = {**base, **raw}
        poses = {**base["poses"]}
        if isinstance(raw.get("poses"), dict):
            poses.update(raw["poses"])
        merged["poses"] = poses
        if not (isinstance(raw.get("joint_limits"), list) and len(raw["joint_limits"]) == JOINT_COUNT):
            merged["joint_limits"] = [list(pair) for pair in DEFAULT_FOLLOWER_JOINT_LIMITS]
        return merged
    return base


def get_joint_limits(cfg: dict[str, Any] | None = None) -> list[tuple[int, int]]:
    raw = (cfg or {}).get("joint_limits")
    if isinstance(raw, list) and len(raw) == JOINT_COUNT:
        limits: list[tuple[int, int]] = []
        for idx, pair in enumerate(raw):
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                lo = max(POSITION_MIN, min(POSITION_MAX, int(pair[0])))
                hi = max(lo, min(POSITION_MAX, int(pair[1])))
                limits.append((lo, hi))
            else:
                limits.append(DEFAULT_FOLLOWER_JOINT_LIMITS[idx])
        return limits
    return list(DEFAULT_FOLLOWER_JOINT_LIMITS)


def describe_limit_clamps(raw_pose: list[int], clamped_pose: list[int]) -> list[str]:
    notes: list[str] = []
    for idx, (r, c) in enumerate(zip(raw_pose, clamped_pose, strict=False)):
        if r != c:
            notes.append(f"ID{idx + 1} {JOINT_NAMES[idx]}: {r} -> {c}")
    return notes


def save_sorting_config(cfg: dict[str, Any], path: Path = DEFAULT_SORTING_CONFIG) -> None:
    import uuid

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def sanitize_traj_name(name: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z_\-\u4e00-\u9fff]+", "_", (name or "").strip()).strip("_")
    if not cleaned:
        raise ValueError("轨迹名称不能为空")
    return cleaned


def trajectory_path(name: str, traj_dir: Path = DEFAULT_TRAJ_DIR) -> Path:
    return traj_dir / f"{sanitize_traj_name(name)}.json"


def save_trajectory(
    name: str,
    frames: list[list[int]],
    *,
    fps: float = DEFAULT_RECORD_FPS,
    mode: str = "teleop",
    traj_dir: Path = DEFAULT_TRAJ_DIR,
) -> Path:
    if not frames:
        raise ValueError("轨迹帧列表为空，无法保存")
    clean_frames = [clamp_follower_pose(f) for f in frames]
    fps_val = round(max(1.0, float(fps)), 2)
    path = trajectory_path(name, traj_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "name": sanitize_traj_name(name),
        "mode": mode,
        "fps": fps_val,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "frame_count": len(clean_frames),
        "duration_s": round(len(clean_frames) / fps_val, 2),
        "start_pose": clean_frames[0],
        "end_pose": clean_frames[-1],
        "frames": clean_frames,
    }
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def resample_trajectory(
    frames: list[list[int]],
    *,
    src_fps: float,
    speed: float = 1.0,
    play_hz: int = DEFAULT_PLAY_HZ,
    joint_limits: list[tuple[int, int]] | None = None,
) -> list[list[int]]:
    """Upsample/resample recorded trajectory to `play_hz` Hz via linear interpolation for silky playback."""
    if len(frames) <= 1:
        return [clamp_follower_pose(f, joint_limits=joint_limits) for f in frames]
    eff_fps = max(1.0, float(src_fps)) * max(0.1, float(speed))
    target_hz = max(10, int(play_hz))
    duration_s = (len(frames) - 1) / eff_fps
    out_steps = max(1, int(round(duration_s * target_hz)))
    if out_steps <= 0:
        return [clamp_follower_pose(frames[-1], joint_limits=joint_limits)]

    resampled: list[list[int]] = []
    n_last = len(frames) - 1
    for k in range(out_steps + 1):
        u = (k / out_steps) * n_last
        i0 = int(u)
        i1 = min(n_last, i0 + 1)
        frac = u - i0
        interp = [
            float(frames[i0][j]) + (float(frames[i1][j]) - float(frames[i0][j])) * frac
            for j in range(JOINT_COUNT)
        ]
        resampled.append(clamp_follower_pose(interp, joint_limits=joint_limits))
    return resampled


def load_trajectory(name: str, traj_dir: Path = DEFAULT_TRAJ_DIR) -> dict[str, Any]:
    path = trajectory_path(name, traj_dir)
    if not path.is_file():
        raise FileNotFoundError(f"未找到轨迹文件: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("frames"), list) or not raw["frames"]:
        raise ValueError(f"轨迹文件格式无效或无帧数据: {path}")
    raw["frames"] = [clamp_follower_pose(f) for f in raw["frames"]]
    raw.setdefault("fps", DEFAULT_RECORD_FPS)
    raw.setdefault("name", sanitize_traj_name(name))
    raw.setdefault("frame_count", len(raw["frames"]))
    raw.setdefault("duration_s", round(len(raw["frames"]) / max(1.0, float(raw["fps"])), 2))
    raw.setdefault("start_pose", raw["frames"][0])
    raw.setdefault("end_pose", raw["frames"][-1])
    return raw


def list_trajectories(traj_dir: Path = DEFAULT_TRAJ_DIR) -> list[dict[str, Any]]:
    if not traj_dir.is_dir():
        return []
    items: list[dict[str, Any]] = []
    for p in sorted(traj_dir.glob("*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("frames"), list) and data["frames"]:
                fps_v = max(1.0, float(data.get("fps", DEFAULT_RECORD_FPS)))
                items.append(
                    {
                        "name": data.get("name", p.stem),
                        "path": p,
                        "mode": data.get("mode", "unknown"),
                        "fps": fps_v,
                        "frame_count": len(data["frames"]),
                        "duration_s": round(len(data["frames"]) / fps_v, 2),
                        "created_at": data.get("created_at", ""),
                        "start_pose": data["frames"][0],
                        "end_pose": data["frames"][-1],
                    }
                )
        except Exception:
            continue
    return items


def trim_idle_ends(frames: list[list[int]], threshold: int = 4, keep_margin: int = 3) -> list[list[int]]:
    """Trim long motionless pauses at the very beginning/end while keeping motion intact."""
    if len(frames) <= keep_margin * 2 + 2:
        return [list(f) for f in frames]

    def _max_diff(a: list[int], b: list[int]) -> int:
        return max(abs(x - y) for x, y in zip(a, b, strict=False))

    start_idx = 0
    for i in range(1, len(frames)):
        if _max_diff(frames[i], frames[0]) > threshold:
            start_idx = max(0, i - keep_margin)
            break
    else:
        return [list(frames[0]), list(frames[-1])]

    end_idx = len(frames) - 1
    for i in range(len(frames) - 2, start_idx, -1):
        if _max_diff(frames[i], frames[-1]) > threshold:
            end_idx = min(len(frames) - 1, i + keep_margin)
            break

    return [list(f) for f in frames[start_idx : end_idx + 1]]


def resolve_ports_from_yaml(
    teleop_yaml: Path = DEFAULT_TELEOP_YAML,
    inference_yaml: Path = DEFAULT_INFERENCE_YAML,
) -> dict[str, Any]:
    info: dict[str, Any] = {
        "follower_port": "COM4",
        "leader_port": "COM6",
        "baudrate": 1_000_000,
    }
    for path in (inference_yaml, teleop_yaml):
        if not path.is_file():
            continue
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        robot = data.get("robot") or {}
        teleop = data.get("teleop") or {}
        if robot.get("port"):
            info["follower_port"] = str(robot["port"])
        if robot.get("baudrate"):
            info["baudrate"] = int(robot["baudrate"])
        if teleop.get("port"):
            info["leader_port"] = str(teleop["port"])
    return info


def clamp_raw_pose(pose: list[int | float]) -> list[int]:
    """Clamp 6 joint values to raw [0, 4095] (safe for Leader arm)."""
    if len(pose) != JOINT_COUNT:
        raise ValueError(f"Expected {JOINT_COUNT} joint values, got {len(pose)}")
    out: list[int] = []
    for idx, v in enumerate(pose):
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"Non-finite joint value at index {idx}: {v}")
        out.append(max(POSITION_MIN, min(POSITION_MAX, int(round(fv)))))
    return out


def clamp_follower_pose(
    pose: list[int | float],
    joint_limits: list[tuple[int, int]] | None = None,
) -> list[int]:
    """Clamp 6 follower joint values with gripper [1195, 2833] and optional soft joint limits."""
    out = clamp_raw_pose(pose)
    if joint_limits is not None and len(joint_limits) == JOINT_COUNT:
        for idx, (lo, hi) in enumerate(joint_limits):
            out[idx] = max(lo, min(hi, out[idx]))
    out[5] = max(GRIPPER_MIN, min(GRIPPER_MAX, out[5]))
    return out


def clamp_step_pose(
    prev: list[int],
    target: list[int],
    max_step: int = TELEOP_MAX_STEP_TICKS,
    joint_limits: list[tuple[int, int]] | None = None,
) -> list[int]:
    """Limit per-frame jump relative to previous pose to reject serial glitches."""
    out: list[int] = []
    for a, b in zip(prev, target, strict=False):
        delta = b - a
        if delta > max_step:
            out.append(a + max_step)
        elif delta < -max_step:
            out.append(a - max_step)
        else:
            out.append(b)
    return clamp_follower_pose(out, joint_limits=joint_limits)


def is_pose_sane(pose: list[int]) -> bool:
    """Reject transient post-torque glitch frames containing extreme 0/4095 spikes."""
    if len(pose) != JOINT_COUNT:
        return False
    return not any(v >= 4090 or v <= 5 for v in pose)


def compute_safe_duration(
    start: list[int | float],
    target: list[int | float],
    *,
    requested_s: float | None = None,
    max_ticks_per_sec: float = SAFE_TICKS_PER_SEC,
    min_s: float = 0.8,
    max_s: float = 5.0,
) -> float:
    """Compute a safe interpolation duration proportional to the largest joint delta."""
    max_delta = max(abs(float(a) - float(b)) for a, b in zip(start, target, strict=False))
    auto_s = max(min_s, min(max_s, max_delta / max(50.0, max_ticks_per_sec)))
    if requested_s is not None and requested_s > 0:
        return max(0.3, float(requested_s))
    return round(auto_s, 2)


def read_verified_pose(
    bus: NexArmMotorsBus,
    *,
    warmup_discard: bool = True,
    retries: int = 3,
    retry_delay_s: float = 0.08,
) -> list[int]:
    """Read current 6-axis pose after discarding 1 warmup frame and checking for extreme spikes."""
    if warmup_discard:
        _ = bus.read_positions()
        time.sleep(0.05)

    last_pos: list[int] = []
    for attempt in range(max(1, retries)):
        pos = [int(v) for v in bus.read_positions()]
        last_pos = pos
        if is_pose_sane(pos):
            return pos
        if attempt + 1 < retries:
            time.sleep(retry_delay_s)

    raise RuntimeError(
        f"关节回读异常（检测到极值毛刺 {last_pos}），为防止机械臂猛甩已中止本次运动，请检查供电与串口连接。"
    )


STATIONARY_NOISE_TICKS = 3
MICRO_COMMAND_TICKS = 15


def _median_pose(poses: list[list[int]]) -> list[int]:
    """Compute per-joint integer median across a non-empty list of 6-axis poses."""
    if len(poses) == 1:
        return list(poses[0])
    out: list[int] = []
    mid = len(poses) // 2
    for j in range(JOINT_COUNT):
        vals = sorted(int(p[j]) for p in poses)
        if len(vals) % 2 == 1:
            out.append(vals[mid])
        else:
            out.append(int(round(0.5 * (vals[mid - 1] + vals[mid]))))
    return out


def wait_and_read_settled_pose(
    bus: NexArmMotorsBus,
    goal: list[int],
    *,
    settle_timeout_s: float = 0.7,
    tolerance_ticks: int = 15,
    active_axes: list[int] | None = None,
    hold_axes: list[int] | None = None,
    hold_tolerance_ticks: int | None = None,
    require_stable_samples: int = 3,
    stability_band_ticks: int = 6,
    samples_out: list[tuple[float, list[int]]] | None = None,
    meta_out: dict[str, Any] | None = None,
    reassert_goal: bool = False,
    should_abort_fn: Any = None,
) -> tuple[list[int], list[int]]:
    """Wait for joints to converge and hold stable across `require_stable_samples` fresh reads.

    Separates stability from tolerance: populates `meta_out` with explicit `stop_reason`
    ('settled' | 'timeout' | 'aborted'), `is_stable`, `within_tol`, `sample_count`, and
    `tail_max_spread` so downstream verification NEVER mistakes a moving/dropping timeout median
    for a settled pose. By default does NOT emit extra `write_positions` calls.
    """
    if reassert_goal and not (should_abort_fn is not None and should_abort_fn()):
        bus.write_positions(goal)
    deadline = time.perf_counter() + max(0.05, settle_timeout_s)
    req_k = max(1, int(require_stable_samples))
    valid_samples: list[tuple[float, list[int]]] = []
    consecutive_in_tol = 0
    check_axes = list(dict.fromkeys((active_axes or []) + (hold_axes or []))) or list(range(JOINT_COUNT))

    def _is_within_tol(pos_vec: list[int]) -> bool:
        diffs_vec = [pos_vec[i] - goal[i] for i in range(JOINT_COUNT)]
        if active_axes:
            if any(abs(diffs_vec[i]) > tolerance_ticks for i in active_axes):
                return False
            if hold_axes and hold_tolerance_ticks is not None:
                if any(abs(diffs_vec[h]) > hold_tolerance_ticks for h in hold_axes):
                    return False
            return True
        return max(abs(d) for d in diffs_vec) <= tolerance_ticks

    def _tail_spread_info() -> tuple[dict[int, int], int, bool]:
        if not valid_samples:
            return {}, 0, False
        win = [p for _, p in valid_samples[-min(req_k, len(valid_samples)) :]]
        spreads = {ax: max(p[ax] for p in win) - min(p[ax] for p in win) for ax in check_axes}
        max_sp = max(spreads.values(), default=0)
        is_stable = len(valid_samples) >= req_k and max_sp <= stability_band_ticks
        return spreads, max_sp, is_stable

    def _finalize(stop_reason: str) -> tuple[list[int], list[int]]:
        tail = [p for _, p in valid_samples[-min(req_k, len(valid_samples)) :]]
        med = _median_pose(tail)
        diffs = [med[i] - goal[i] for i in range(JOINT_COUNT)]
        spreads, max_sp, is_stable = _tail_spread_info()
        if meta_out is not None:
            meta_out.clear()
            meta_out.update(
                {
                    "stop_reason": stop_reason,
                    "sample_count": len(valid_samples),
                    "require_stable_samples": req_k,
                    "stability_band_ticks": int(stability_band_ticks),
                    "tail_spread_by_axis": spreads,
                    "tail_max_spread": max_sp,
                    "is_stable": is_stable,
                    "within_tol": _is_within_tol(med),
                }
            )
        return med, diffs

    while True:
        t_mono = time.monotonic()
        pos = read_verified_pose(bus, warmup_discard=False)
        valid_samples.append((t_mono, pos))
        if samples_out is not None:
            samples_out.append((t_mono, list(pos)))

        if _is_within_tol(pos):
            consecutive_in_tol += 1
        else:
            consecutive_in_tol = 0

        _sp, _max_sp, stable_now = _tail_spread_info()
        if consecutive_in_tol >= req_k and stable_now:
            return _finalize("settled")

        if should_abort_fn is not None and should_abort_fn():
            return _finalize("aborted")
        if time.perf_counter() >= deadline:
            return _finalize("timeout")

        time.sleep(0.04)


def read_stable_start_pose(
    bus: NexArmMotorsBus,
    *,
    samples: int = 3,
    sample_delay_s: float = 0.04,
    max_spread: int = 25,
    warmup_discard: bool = False,
) -> list[int]:
    """Read multiple frames and verify pose stability before computing cumulative self-test targets S."""
    count = max(1, int(samples))
    readings: list[list[int]] = []
    for idx in range(count):
        pos = read_verified_pose(bus, warmup_discard=(warmup_discard and idx == 0))
        readings.append(pos)
        if idx + 1 < count:
            time.sleep(sample_delay_s)

    spreads = [max(r[j] for r in readings) - min(r[j] for r in readings) for j in range(JOINT_COUNT)]
    if max(spreads) > max_spread:
        raise RuntimeError(
            f"起姿读数不稳定（{count} 帧抖动 {spreads} > {max_spread} ticks），已中止自检，请确认机械臂静止且供电正常。"
        )
    return [int(round(sum(r[j] for r in readings) / count)) for j in range(JOINT_COUNT)]


# ============================================================================
# 主/从臂统一分轴闭环自检引擎（ID3 先抬 -> ID2 抬升 -> 腕/爪/可选底座 -> ID2 先收 -> ID3 后收）
# ============================================================================


def build_staged_self_test_plan(
    *,
    arm_role: str = "follower",
    profile: str = "full",
    include_base: bool = False,
) -> list[dict[str, Any]]:
    """Build cumulative-offset per-axis self-test segments relative to stable start pose S.

    Design follows `docs/optimize/NexArm从臂分轴自检动作设计.md`, adapted symmetrically for both
    Follower (ID2 lift negative, gripper -360) and Leader (ID2 mirrored positive, gripper -90):
      1. ID3: +40 (0.7s) -> +160 (1.0s)          [hold ID2=0]
      2. ID2: ±150 (1.2s) -> ±300 (1.2s)         [hold ID3=+160]
      3. ID4: -80 (0.8s) -> 0 (0.8s)             [full only; hold ID2/ID3]
      4. ID5: +200 -> 0 -> -200 -> 0 (1.3s each) [full only; hold ID2/ID3]
      5. ID6: -360/-90 -> 0 (2.0s each)          [full only; hold ID2/ID3]
      6. ID1: +90 -> 0 -> -90 -> 0 (1.0s each)   [full + include_base only; hold ID2/ID3]
      7. Return: ID2 ±150 -> 0 (1.2s each, hold ID3=+160), then ID3 +40 (1.0s) -> 0 (0.7s) [hold ID2=0]
    Total segments: two_axis=8, full(no base)=16, full(with base)=20.
    """
    role = "leader" if str(arm_role).lower() == "leader" else "follower"
    prof = "two_axis" if str(profile).lower().replace("-", "_") == "two_axis" else "full"
    id2_sign = 1 if role == "leader" else -1
    id2_mid = id2_sign * 150
    id2_top = id2_sign * 300
    grip_delta = -90 if role == "leader" else -360
    grip_max_err = 25 if role == "leader" else 40
    grip_min_disp = 55 if role == "leader" else 210
    # 实机带载观测参数（静差随姿态/方向动态变化，不做固定常量补偿，仅用于分轴放行容差）：
    # - 从臂 (COM3) 折叠位上抬观测偏差约 -30~-52 ticks；首段 +80、次段 +160；
    # - 主臂 (COM4) 轻量舵机上抬观测偏差约 -68~-73 ticks；首段 +120、次段 +200。
    id3_probe = 120 if role == "leader" else 80
    id3_top = 200 if role == "leader" else 160
    id3_ret_mid = 100 if role == "leader" else 40
    id3_probe_dur = 0.9 if role == "leader" else 0.8
    id3_probe_err = 85 if role == "leader" else 45
    id3_top_min_disp = 45 if role == "leader" else 55
    id3_top_err = 85 if role == "leader" else 45
    id2_min_disp = 70 if role == "leader" else 95
    id2_max_err = 85 if role == "leader" else 35
    hold_tol_lift = 95 if role == "leader" else 65
    id3_ret_mid_min = 25 if role == "leader" else 55
    id3_ret_mid_err = 85 if role == "leader" else 25
    id3_ret_mid_bias_err = 95 if role == "leader" else 45
    id3_ret_zero_min = 20 if role == "leader" else 25
    id3_ret_zero_err = 25 if role == "leader" else 20

    def _seg(
        stage: str,
        offsets: dict[int, int],
        duration_s: float,
        active_axes: list[int],
        hold_axes: list[int],
        *,
        min_disp: int,
        max_err: int,
        hold_tol: int = 35,
        bias_max_err: int | None = None,
        min_clearance_lift: int | None = None,
        hard_hold_tol: int | None = None,
        max_cum_slip: int = 45,
        is_return_step: bool = False,
        require_stable_samples: int = 3,
        check_all_return_tol: int | None = None,
    ) -> dict[str, Any]:
        vec = [0] * JOINT_COUNT
        for ax, val in offsets.items():
            vec[ax] = int(val)
        return {
            "stage": stage,
            "offsets": vec,
            "duration_s": float(duration_s),
            "active_axes": list(active_axes),
            "hold_axes": list(hold_axes),
            "min_disp": int(min_disp),
            "max_err": int(max_err),
            "hold_tol": int(hold_tol),
            "bias_max_err": bias_max_err,
            "min_clearance_lift": min_clearance_lift,
            "hard_hold_tol": hard_hold_tol if hard_hold_tol is not None else int(hold_tol) + 20,
            "max_cum_slip": int(max_cum_slip),
            "is_return_step": bool(is_return_step),
            "require_stable_samples": int(require_stable_samples),
            "check_all_return_tol": check_all_return_tol,
        }

    max_slip_lift = 55 if role == "leader" else 45
    id3_top_clearance = 100 if role == "leader" else 105
    id3_top_bias_err = 95 if role == "leader" else 60

    plan: list[dict[str, Any]] = [
        # 1. 先单动 ID3：试探方向，再抬至安全高度（ID2 保持起值）
        _seg(
            f"1/7 ID3 试探抬起 (+{id3_probe})",
            {2: id3_probe},
            id3_probe_dur,
            [2],
            [1],
            min_disp=25,
            max_err=id3_probe_err,
            hold_tol=30,
            require_stable_samples=3,
        ),
        _seg(
            f"1/7 ID3 抬升到位 (+{id3_top})",
            {2: id3_top},
            1.0,
            [2],
            [1],
            min_disp=id3_top_min_disp,
            max_err=id3_top_err,
            bias_max_err=id3_top_bias_err,
            min_clearance_lift=id3_top_clearance,
            hold_tol=30,
            require_stable_samples=3,
        ),
        # 2. ID3 实测确认到位后再分步动 ID2，全程监测 ID3 保持在抬升位（区分稳定静差与持续下滑）
        _seg(
            f"2/7 ID2 分步抬起 ({id2_mid:+d})",
            {2: id3_top, 1: id2_mid},
            1.2,
            [1],
            [2],
            min_disp=id2_min_disp,
            max_err=id2_max_err,
            hold_tol=hold_tol_lift,
            max_cum_slip=max_slip_lift,
            require_stable_samples=3,
        ),
        _seg(
            f"2/7 ID2 抬升到位 ({id2_top:+d})",
            {2: id3_top, 1: id2_top},
            1.2,
            [1],
            [2],
            min_disp=id2_min_disp,
            max_err=id2_max_err,
            hold_tol=hold_tol_lift,
            max_cum_slip=max_slip_lift,
            require_stable_samples=3,
        ),
    ]

    if prof == "full":
        base_hold = {2: id3_top, 1: id2_top}
        # 3. ID4 腕俯仰单侧点头 -80 -> 0（补测原流程漏掉的腕俯仰）
        plan.extend(
            [
                _seg("3/7 ID4 腕俯仰点头 (-80)", {**base_hold, 3: -80}, 0.8, [3], [1, 2], min_disp=50, max_err=25, hold_tol=hold_tol_lift, max_cum_slip=max_slip_lift, require_stable_samples=2),
                _seg("3/7 ID4 腕俯仰归零 (0)", dict(base_hold), 0.8, [3], [1, 2], min_disp=50, max_err=25, hold_tol=hold_tol_lift, max_cum_slip=max_slip_lift, is_return_step=True, require_stable_samples=2),
            ]
        )
        # 4. ID5 手腕旋转 +200 -> 0 -> -200 -> 0
        plan.extend(
            [
                _seg("4/7 ID5 手腕正转 (+200)", {**base_hold, 4: 200}, 1.3, [4], [1, 2], min_disp=120, max_err=40, hold_tol=hold_tol_lift, max_cum_slip=max_slip_lift, require_stable_samples=2),
                _seg("4/7 ID5 手腕归零 (0)", dict(base_hold), 1.3, [4], [1, 2], min_disp=120, max_err=40, hold_tol=hold_tol_lift, max_cum_slip=max_slip_lift, is_return_step=True, require_stable_samples=2),
                _seg("4/7 ID5 手腕反转 (-200)", {**base_hold, 4: -200}, 1.3, [4], [1, 2], min_disp=120, max_err=40, hold_tol=hold_tol_lift, max_cum_slip=max_slip_lift, require_stable_samples=2),
                _seg("4/7 ID5 手腕回中 (0)", dict(base_hold), 1.3, [4], [1, 2], min_disp=120, max_err=40, hold_tol=hold_tol_lift, max_cum_slip=max_slip_lift, is_return_step=True, require_stable_samples=2),
            ]
        )
        # 5. ID6 空爪微开后恢复原开度（不额外夹紧）
        plan.extend(
            [
                _seg(
                    f"5/7 ID6 夹爪微开 ({grip_delta:+d})",
                    {**base_hold, 5: grip_delta},
                    2.0,
                    [5],
                    [1, 2],
                    min_disp=grip_min_disp,
                    max_err=grip_max_err,
                    hold_tol=hold_tol_lift,
                    max_cum_slip=max_slip_lift,
                    require_stable_samples=2,
                ),
                _seg(
                    "5/7 ID6 夹爪恢复 (0)",
                    dict(base_hold),
                    2.0,
                    [5],
                    [1, 2],
                    min_disp=grip_min_disp,
                    max_err=grip_max_err,
                    hold_tol=hold_tol_lift,
                    max_cum_slip=max_slip_lift,
                    is_return_step=True,
                    require_stable_samples=2,
                ),
            ]
        )
        # 6. 可选 ID1 底座微摆（默认跳过，确认灯箱与线缆净空后再启用）
        if include_base:
            plan.extend(
                [
                    _seg("6/7 ID1 底座正摆 (+90)", {**base_hold, 0: 90}, 1.0, [0], [1, 2], min_disp=55, max_err=25, hold_tol=hold_tol_lift, max_cum_slip=max_slip_lift, require_stable_samples=2),
                    _seg("6/7 ID1 底座归零 (0)", dict(base_hold), 1.0, [0], [1, 2], min_disp=55, max_err=25, hold_tol=hold_tol_lift, max_cum_slip=max_slip_lift, is_return_step=True, require_stable_samples=2),
                    _seg("6/7 ID1 底座反摆 (-90)", {**base_hold, 0: -90}, 1.0, [0], [1, 2], min_disp=55, max_err=25, hold_tol=hold_tol_lift, max_cum_slip=max_slip_lift, require_stable_samples=2),
                    _seg("6/7 ID1 底座回中 (0)", dict(base_hold), 1.0, [0], [1, 2], min_disp=55, max_err=25, hold_tol=hold_tol_lift, max_cum_slip=max_slip_lift, is_return_step=True, require_stable_samples=2),
                ]
            )

    # 7. 有序回程：先分步收 ID2 并实测验证归零，最后才允许分步收 ID3（回程按实际剩余行程与到位稳态判定）
    plan.extend(
        [
            _seg(f"7/7 回程 ID2 收至 ({id2_mid:+d})", {2: id3_top, 1: id2_mid}, 1.2, [1], [2], min_disp=id2_min_disp, max_err=id2_max_err, hold_tol=hold_tol_lift, max_cum_slip=max_slip_lift, is_return_step=True, require_stable_samples=2),
            _seg("7/7 回程 ID2 归零 (0)", {2: id3_top}, 1.2, [1], [2], min_disp=id2_min_disp, max_err=id2_max_err, hold_tol=hold_tol_lift, max_cum_slip=max_slip_lift, is_return_step=True, require_stable_samples=3),
            _seg(f"7/7 回程 ID3 降至 (+{id3_ret_mid})", {2: id3_ret_mid}, 1.0, [2], [1], min_disp=id3_ret_mid_min, max_err=id3_ret_mid_err, bias_max_err=id3_ret_mid_bias_err, hold_tol=35, is_return_step=True, require_stable_samples=2),
            _seg("7/7 回程 ID3 归零 (0)", {}, 0.7, [2], [1], min_disp=id3_ret_zero_min, max_err=id3_ret_zero_err, hold_tol=35, is_return_step=True, require_stable_samples=3, check_all_return_tol=40),
        ]
    )
    return plan


def validate_self_test_plan(
    start: list[int],
    plan: list[dict[str, Any]],
    *,
    arm_role: str = "follower",
    joint_limits: list[tuple[int, int]] | None = None,
) -> tuple[bool, str, list[int]]:
    """Pre-flight validation of folded start pose and all planned targets without silent clamping."""
    if not is_pose_sane(start):
        return False, f"起姿读数异常 {start}，拒绝启动自检。", list(range(JOINT_COUNT))

    role = "leader" if str(arm_role).lower() == "leader" else "follower"
    if role == "follower":
        if not (2200 <= start[1] <= 3700) or not (300 <= start[2] <= 2400):
            return (
                False,
                f"从臂起姿 {start} 不在折叠安全区间（要求 J2∈[2200,3700], J3∈[300,2400]），禁止强行套用分轴自检表。",
                [1, 2],
            )
    else:
        if not (400 <= start[1] <= 1900) or not (300 <= start[2] <= 2400):
            return (
                False,
                f"主臂起姿 {start} 不在折叠安全区间（要求 J2∈[400,1900], J3∈[300,2400]），禁止强行套用分轴自检表。",
                [1, 2],
            )

    limits = list(joint_limits) if joint_limits is not None else [(POSITION_MIN, POSITION_MAX)] * JOINT_COUNT
    for seg in plan:
        target = [int(start[i]) + int(seg["offsets"][i]) for i in range(JOINT_COUNT)]
        for i in range(JOINT_COUNT):
            lo, hi = POSITION_MIN, POSITION_MAX
            if role == "follower" and i == 5:
                lo, hi = GRIPPER_MIN, GRIPPER_MAX
            if i < len(limits):
                lo = max(lo, int(limits[i][0]))
                hi = min(hi, int(limits[i][1]))
            if target[i] < lo or target[i] > hi:
                return (
                    False,
                    f"阶段 [{seg['stage']}] 规划目标 J{i + 1}({JOINT_NAMES[i]})={target[i]} 超出安全限位 [{lo}, {hi}]，"
                    "禁止截断超限值后继续，请调整起姿或重新评估轨迹。",
                    [i],
                )
    return True, "OK", []


def verify_motion_stage(
    *,
    stage: str,
    port: str,
    baseline: list[int],
    target: list[int],
    active_axes: list[int],
    read_settled_fn: Any,
    start_pose: list[int] | None = None,
    hold_axes: list[int] | None = None,
    hold_anchors: dict[int, int] | None = None,
    min_disp: int | None = None,
    max_err: int | None = None,
    bias_max_err: int | None = None,
    min_clearance_lift: int | None = None,
    hold_tol: int = 35,
    hard_hold_tol: int | None = None,
    max_cum_slip: int = 45,
    is_return_step: bool = False,
    require_stable_samples: int = 3,
    check_all_return_tol: int | None = None,
    is_return_stage: bool = False,
    return_max_err: int = 80,
) -> dict[str, Any]:
    """Read timestamped settled feedback and classify into 4 unified outcomes:

    - 'passed'              : responded, converged stably, within task precision
    - 'completed_with_bias' : responded & stable within clearance/safety envelope, steady bias exceeds task precision
    - 'unverified'          : micro-command (<15 ticks) or already at target — NOT counted as proof of motor mobility
    - 'stopped'             : no response, wrong direction, rollback, active/cumulative slip, timeout, or unsafe error
    """
    t0 = time.perf_counter()
    holds = list(hold_axes or [])
    settle_tol = int(max_err) if max_err is not None else (int(return_max_err) if is_return_stage else 15)
    raw_samples: list[tuple[float, list[int]]] = []
    settle_meta: dict[str, Any] = {}
    try:
        try:
            actual, _diffs = read_settled_fn(
                target,
                tolerance_ticks=settle_tol,
                active_axes=list(active_axes),
                hold_axes=holds,
                hold_tolerance_ticks=int(hold_tol),
                require_stable_samples=int(require_stable_samples),
                samples_out=raw_samples,
                meta_out=settle_meta,
            )
        except TypeError:
            try:
                actual, _diffs = read_settled_fn(
                    target,
                    tolerance_ticks=settle_tol,
                    active_axes=list(active_axes),
                    hold_axes=holds,
                    hold_tolerance_ticks=int(hold_tol),
                    require_stable_samples=int(require_stable_samples),
                    samples_out=raw_samples,
                )
            except TypeError:
                try:
                    actual, _diffs = read_settled_fn(
                        target,
                        tolerance_ticks=settle_tol,
                        active_axes=list(active_axes),
                        hold_axes=holds,
                        hold_tolerance_ticks=int(hold_tol),
                    )
                except TypeError:
                    try:
                        actual, _diffs = read_settled_fn(target, tolerance_ticks=settle_tol)
                    except TypeError:
                        actual, _diffs = read_settled_fn(target)
    except Exception as exc:
        return {
            "ok": False,
            "outcome": "stopped",
            "responded": False,
            "can_advance": False,
            "precision_ok": False,
            "stage": stage,
            "port": port,
            "ts": datetime.now().isoformat(timespec="milliseconds"),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "sample_count": len(raw_samples),
            "start_pose": list(start_pose) if start_pose is not None else None,
            "baseline": list(baseline),
            "target": list(target),
            "actual": None,
            "diffs": None,
            "active_axes": list(active_axes),
            "hold_axes": holds,
            "checked_axes": list(active_axes),
            "failed_axes": list(active_axes),
            "reason": f"阶段 [{stage}] 回读超时或异常: {exc}",
        }

    if not is_pose_sane(actual):
        return {
            "ok": False,
            "outcome": "stopped",
            "responded": False,
            "can_advance": False,
            "precision_ok": False,
            "stage": stage,
            "port": port,
            "ts": datetime.now().isoformat(timespec="milliseconds"),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "sample_count": len(raw_samples),
            "start_pose": list(start_pose) if start_pose is not None else None,
            "baseline": list(baseline),
            "target": list(target),
            "actual": list(actual),
            "diffs": None,
            "active_axes": list(active_axes),
            "hold_axes": holds,
            "checked_axes": list(active_axes),
            "failed_axes": list(active_axes),
            "reason": f"阶段 [{stage}] 回读姿态异常: {actual}",
        }

    actual_int = [int(v) for v in actual]
    diffs = [actual_int[i] - int(target[i]) for i in range(JOINT_COUNT)]
    failed_axes: list[int] = []
    reasons: list[str] = []
    bias_notes: list[str] = []
    unverified_notes: list[str] = []
    checked_axes: list[int] = []
    responded_any = False
    precision_ok = True
    hard_h_tol = int(hard_hold_tol) if hard_hold_tol is not None else int(hold_tol) + 20

    # 独立稳态校验：即使超时，也必须区分“稳定但带静差”与“仍在运动/回落/样本不足”；
    # 严禁在末窗仍在变化（如 +95, +115, +135 或 +130, +125, +119）时凭中位数放行！
    is_stable = bool(settle_meta.get("is_stable", True)) if settle_meta else True
    stop_reason = str(settle_meta.get("stop_reason", "unknown")) if settle_meta else "unknown"
    tail_max_spread = int(settle_meta.get("tail_max_spread", 0)) if settle_meta else 0
    if settle_meta and not is_stable:
        req_k_used = int(settle_meta.get("require_stable_samples", require_stable_samples))
        band_used = int(settle_meta.get("stability_band_ticks", 6))
        scount = int(settle_meta.get("sample_count", len(raw_samples)))
        for ax in active_axes:
            if ax not in failed_axes:
                failed_axes.append(ax)
        precision_ok = False
        if scount < req_k_used:
            reasons.append(f"稳态样本不足 ({scount} < {req_k_used}，停止原因={stop_reason}，禁止放行)")
        else:
            reasons.append(
                f"运动未稳定/仍在变化 (末窗极差={tail_max_spread} > {band_used} ticks，停止原因={stop_reason}，禁止凭中位数放行)"
            )

    if is_return_stage:
        checked_axes = list(active_axes) if active_axes else list(range(JOINT_COUNT))
        for idx in checked_axes:
            err = abs(actual_int[idx] - int(target[idx]))
            if err > return_max_err:
                failed_axes.append(idx)
                precision_ok = False
                reasons.append(
                    f"J{idx + 1} {JOINT_NAMES[idx]} 回位超差 (目标={target[idx]}, 实测={actual_int[idx]}, 偏差={err} > {return_max_err})"
                )
        responded_any = len(failed_axes) == 0
    else:
        for idx in active_axes:
            exp_delta = int(target[idx]) - int(baseline[idx])
            rem = abs(exp_delta)
            act_delta = actual_int[idx] - int(baseline[idx])
            err = abs(actual_int[idx] - int(target[idx]))
            req_err = int(max_err) if max_err is not None else max(20, int(round(0.25 * max(rem, 1))))
            eff_bias_err = int(bias_max_err) if bias_max_err is not None else req_err
            checked_axes.append(idx)

            # 1) 回落检查：原始时序样本中先达到有效位移后又大幅回落（例如 +26 -> +2 -> 0）必须拦截
            if raw_samples and rem >= MICRO_COMMAND_TICKS:
                sgn = 1 if exp_delta > 0 else -1
                disps = [(p[idx] - int(baseline[idx])) * sgn for _, p in raw_samples]
                peak_d = max(disps)
                end_d = disps[-1]
                if peak_d >= 20 and (peak_d - end_d) > 12:
                    failed_axes.append(idx)
                    precision_ok = False
                    reasons.append(
                        f"J{idx + 1} {JOINT_NAMES[idx]} 运动回落未稳住 (峰值 {peak_d:+d} 回落至 {end_d:+d} ticks)"
                    )
                    continue

            # 2) 回程段优先按实际剩余行程与到位稳态判定（消除剩 18/24 ticks 仍硬要动 25 的断层）
            if is_return_step:
                if rem <= req_err:
                    if err <= req_err:
                        if abs(act_delta) > STATIONARY_NOISE_TICKS:
                            responded_any = True
                        else:
                            unverified_notes.append(f"J{idx + 1} 已在目标范围 (剩 {rem} ticks, 偏差 {err})")
                    else:
                        failed_axes.append(idx)
                        precision_ok = False
                        reasons.append(
                            f"J{idx + 1} {JOINT_NAMES[idx]} 回程未到位 (目标={target[idx]}, 实测={actual_int[idx]}, 偏差={err} > {req_err})"
                        )
                    continue
                base_min = int(min_disp) if min_disp is not None else max(15, int(round(0.55 * rem)))
                eff_min = min(base_min, max(8, int(round(0.55 * rem))))
                if act_delta * exp_delta <= 0 or abs(act_delta) < eff_min:
                    failed_axes.append(idx)
                    precision_ok = False
                    reasons.append(
                        f"J{idx + 1} {JOINT_NAMES[idx]} 回程无有效同向位移 "
                        f"(前稳态={baseline[idx]}, 目标={target[idx]} [{exp_delta:+d}], 实测={actual_int[idx]} [{act_delta:+d}], 要求≥{eff_min})"
                    )
                elif err <= req_err:
                    responded_any = True
                elif err <= eff_bias_err:
                    responded_any = True
                    precision_ok = False
                    bias_notes.append(
                        f"J{idx + 1} {JOINT_NAMES[idx]} 回程带静差稳定 (目标={target[idx]}, 实测={actual_int[idx]}, 偏差={err})"
                    )
                else:
                    failed_axes.append(idx)
                    precision_ok = False
                    reasons.append(
                        f"J{idx + 1} {JOINT_NAMES[idx]} 回程未到位 (目标={target[idx]}, 实测={actual_int[idx]}, 偏差={err} > {eff_bias_err})"
                    )
                continue

            # 3) 常规/试探动作段：先处理微调命令（<15 ticks），绝不把无响应微调伪装成可动证据
            if rem < MICRO_COMMAND_TICKS:
                if rem == 0 and err <= req_err:
                    unverified_notes.append(f"J{idx + 1} 已在目标范围 (Δ=0)")
                elif act_delta * exp_delta > 0 and abs(act_delta) > STATIONARY_NOISE_TICKS and err <= STATIONARY_NOISE_TICKS:
                    responded_any = True
                else:
                    unverified_notes.append(
                        f"J{idx + 1} 微调未验证 (目标 {exp_delta:+d}, 实测 {act_delta:+d}，不作为可动证据)"
                    )
                continue

            # 最小位移要求按实际剩余行程缩放（例如第1段实测 +80 后第2段目标 +160 仅剩 80，实测 +125 增量 +45 不应误停）
            base_min = int(min_disp) if min_disp is not None else max(10, int(round(0.55 * rem)))
            if min_clearance_lift is not None:
                eff_min = min(base_min, rem, max(25, int(round(0.50 * rem))))
            else:
                eff_min = min(base_min, rem)
            if act_delta * exp_delta <= 0 or abs(act_delta) < eff_min:
                failed_axes.append(idx)
                precision_ok = False
                reasons.append(
                    f"J{idx + 1} {JOINT_NAMES[idx]} 无有效同向位移 "
                    f"(前稳态={baseline[idx]}, 目标={target[idx]} [{exp_delta:+d}], 实测={actual_int[idx]} [{act_delta:+d}], 要求≥{eff_min})"
                )
                continue

            responded_any = True

            # 关键抬升门控净空校验（例如 ID3 +160 必须达到足够实际抬升才能放行 ID2）
            if min_clearance_lift is not None and start_pose is not None:
                sgn_s = 1 if int(target[idx]) >= int(start_pose[idx]) else -1
                actual_lift = (actual_int[idx] - int(start_pose[idx])) * sgn_s
                if actual_lift < int(min_clearance_lift):
                    failed_axes.append(idx)
                    precision_ok = False
                    reasons.append(
                        f"J{idx + 1} {JOINT_NAMES[idx]} 抬升净空不足 "
                        f"(相对起姿实际抬升 {actual_lift:+d} < 放行门限 {min_clearance_lift})"
                    )
                    continue

            if err <= req_err:
                pass
            elif err <= eff_bias_err:
                precision_ok = False
                bias_notes.append(
                    f"J{idx + 1} {JOINT_NAMES[idx]} 有响应带静差稳定 (目标={target[idx]}, 实测={actual_int[idx]}, 偏差={err}, 任务容差={req_err})"
                )
            else:
                failed_axes.append(idx)
                precision_ok = False
                reasons.append(
                    f"J{idx + 1} {JOINT_NAMES[idx]} 未到位 "
                    f"(目标={target[idx]}, 实测={actual_int[idx]}, 偏差={err} > {eff_bias_err})"
                )

        # 4) 保持轴双误差监测：区分“稳定重力静差”与“持续下滑/累计掉高”
        for h_idx in holds:
            if h_idx not in checked_axes:
                checked_axes.append(h_idx)
            h_err = abs(actual_int[h_idx] - int(target[h_idx]))

            # (a) 稳态窗口内是否正在持续下滑（斜率/首尾落差）
            active_slip = False
            slip_drop = 0
            if len(raw_samples) >= 2 and start_pose is not None and int(target[h_idx]) != int(start_pose[h_idx]):
                lift_dir = 1 if int(target[h_idx]) > int(start_pose[h_idx]) else -1
                first_h = raw_samples[0][1][h_idx]
                last_h = raw_samples[-1][1][h_idx]
                slip_drop = (first_h - last_h) * lift_dir
                if slip_drop > 10:
                    active_slip = True

            # (b) 相对保持锚点（首次到位时的稳定实测值）的累计下滑，绝不逐帧重置掩盖掉高
            cum_slip = 0
            anchor_val = (hold_anchors or {}).get(h_idx, int(baseline[h_idx]))
            if start_pose is not None and int(target[h_idx]) != int(start_pose[h_idx]):
                lift_dir = 1 if int(target[h_idx]) > int(start_pose[h_idx]) else -1
                cum_slip = max(0, (int(anchor_val) - actual_int[h_idx]) * lift_dir)

            if active_slip:
                if h_idx not in failed_axes:
                    failed_axes.append(h_idx)
                precision_ok = False
                reasons.append(
                    f"保持轴 J{h_idx + 1} {JOINT_NAMES[h_idx]} 持续下滑 (采样窗口内下滑 {slip_drop} ticks)"
                )
            elif cum_slip > max_cum_slip:
                if h_idx not in failed_axes:
                    failed_axes.append(h_idx)
                precision_ok = False
                reasons.append(
                    f"保持轴 J{h_idx + 1} {JOINT_NAMES[h_idx]} 累计下滑超限 "
                    f"(锚点={anchor_val}, 实测={actual_int[h_idx]}, 累计下滑={cum_slip} > {max_cum_slip})"
                )
            elif h_err > hard_h_tol:
                if h_idx not in failed_axes:
                    failed_axes.append(h_idx)
                precision_ok = False
                reasons.append(
                    f"保持轴 J{h_idx + 1} {JOINT_NAMES[h_idx]} 绝对偏差超安全上限 "
                    f"(保持目标={target[h_idx]}, 实测={actual_int[h_idx]}, 偏差={h_err} > {hard_h_tol})"
                )
            elif h_err > hold_tol:
                precision_ok = False
                bias_notes.append(
                    f"保持轴 J{h_idx + 1} {JOINT_NAMES[h_idx]} 存在稳定静差 "
                    f"(保持目标={target[h_idx]}, 实测={actual_int[h_idx]}, 偏差={h_err}, 累计下滑={cum_slip}≤{max_cum_slip})"
                )

        # 5) 最终回程段：额外校验 6 轴全部回归起姿 S
        if check_all_return_tol is not None and start_pose is not None:
            for idx in range(JOINT_COUNT):
                r_err = abs(actual_int[idx] - int(start_pose[idx]))
                if r_err > check_all_return_tol:
                    if idx not in failed_axes:
                        failed_axes.append(idx)
                    precision_ok = False
                    reasons.append(
                        f"最终回位 J{idx + 1} {JOINT_NAMES[idx]} 超差 "
                        f"(起姿S={start_pose[idx]}, 实测={actual_int[idx]}, 偏差={r_err} > {check_all_return_tol})"
                    )

    if failed_axes:
        outcome = "stopped"
        can_advance = False
    elif unverified_notes and not responded_any and not is_return_step:
        outcome = "unverified"
        can_advance = False
    elif bias_notes:
        outcome = "completed_with_bias"
        can_advance = True
    else:
        outcome = "passed"
        can_advance = True

    all_notes = reasons + bias_notes + unverified_notes
    return {
        "ok": can_advance,
        "outcome": outcome,
        "responded": responded_any,
        "can_advance": can_advance,
        "precision_ok": precision_ok and not failed_axes,
        "stage": stage,
        "port": port,
        "ts": datetime.now().isoformat(timespec="milliseconds"),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "sample_count": len(raw_samples),
        "stop_reason": stop_reason,
        "is_stable": is_stable,
        "tail_max_spread": tail_max_spread,
        "start_pose": list(start_pose) if start_pose is not None else None,
        "baseline": list(baseline),
        "target": list(target),
        "actual": actual_int,
        "diffs": diffs,
        "active_axes": list(active_axes),
        "hold_axes": holds,
        "checked_axes": checked_axes,
        "failed_axes": failed_axes,
        "reason": "; ".join(all_notes) if all_notes else "OK",
    }


def evaluate_point_move(
    *,
    label: str,
    port: str,
    start: list[int],
    target: list[int],
    actual: list[int],
    samples: list[tuple[float, list[int]]] | None = None,
) -> dict[str, Any]:
    """Unified 4-state evaluator for jog, named-pose, and trajectory-playback endpoints.

    Fixes small-move edge cases:
    - +15 -> actual +14: clearly responded & within task tolerance -> 'passed' (1 tick residual recorded)
    - +14 -> actual +0 : micro-command below verifiable motion with no displacement -> 'unverified' (NOT passed!)
    - +40 -> actual +0 : verifiable command with zero movement -> 'stopped'
    """
    diffs = [int(actual[i]) - int(target[i]) for i in range(JOINT_COUNT)]
    moved_axes = [i for i in range(JOINT_COUNT) if abs(int(target[i]) - int(start[i])) >= MICRO_COMMAND_TICKS]
    micro_axes = [i for i in range(JOINT_COUNT) if 0 < abs(int(target[i]) - int(start[i])) < MICRO_COMMAND_TICKS]
    failed_axes: list[int] = []
    reasons: list[str] = []
    bias_notes: list[str] = []
    unverified_notes: list[str] = []
    responded = False
    precision_ok = True

    for idx in moved_axes:
        exp_delta = int(target[idx]) - int(start[idx])
        rem = abs(exp_delta)
        act_delta = int(actual[idx]) - int(start[idx])
        err = abs(int(actual[idx]) - int(target[idx]))
        # 最小位移绝不大于实际剩余行程（+15 时要求 ≥9，+40 时要求 ≥25）
        min_disp = min(rem, 25 if rem >= 40 else max(8, int(round(0.60 * rem))))
        task_err = max(15, min(35, int(round(0.375 * rem))))
        bias_err = task_err + 20

        # 回落检查
        if samples:
            sgn = 1 if exp_delta > 0 else -1
            disps = [(p[idx] - int(start[idx])) * sgn for _, p in samples]
            if max(disps) >= 20 and (max(disps) - disps[-1]) > 12:
                failed_axes.append(idx)
                precision_ok = False
                reasons.append(f"J{idx + 1}({JOINT_NAMES[idx]})运动回落 (峰值 {max(disps):+d} -> {disps[-1]:+d})")
                continue

        if act_delta * exp_delta <= 0 or abs(act_delta) < min_disp:
            failed_axes.append(idx)
            precision_ok = False
            reasons.append(
                f"J{idx + 1}({JOINT_NAMES[idx]})无有效同向位移 "
                f"(起点={start[idx]}, 目标={target[idx]}[{exp_delta:+d}], 实测={actual[idx]}[{act_delta:+d}], 要求≥{min_disp})"
            )
        elif err <= task_err:
            responded = True
        elif err <= bias_err:
            responded = True
            precision_ok = False
            bias_notes.append(
                f"J{idx + 1}({JOINT_NAMES[idx]})有响应带静差稳定 (目标={target[idx]}, 实测={actual[idx]}, 残差={err})"
            )
        else:
            failed_axes.append(idx)
            precision_ok = False
            reasons.append(
                f"J{idx + 1}({JOINT_NAMES[idx]})到位超差 (目标={target[idx]}, 实测={actual[idx]}, 偏差={err}>{bias_err})"
            )

    for idx in micro_axes:
        exp_delta = int(target[idx]) - int(start[idx])
        act_delta = int(actual[idx]) - int(start[idx])
        err = abs(int(actual[idx]) - int(target[idx]))
        if act_delta * exp_delta > 0 and abs(act_delta) > STATIONARY_NOISE_TICKS and err <= STATIONARY_NOISE_TICKS:
            responded = True
        else:
            precision_ok = False
            unverified_notes.append(
                f"J{idx + 1}({JOINT_NAMES[idx]})微调未验证 (目标 {exp_delta:+d}, 实测 {act_delta:+d}，不作为该轴可动证据)"
            )

    if not moved_axes and not micro_axes:
        max_err_all = max(abs(d) for d in diffs)
        if max_err_all > 35:
            failed_axes = [i for i, d in enumerate(diffs) if abs(d) > 35]
            precision_ok = False
            reasons.append(f"静态目标偏差过大 ({max_err_all} > 35 ticks)")
        else:
            unverified_notes.append("已在目标范围（无新位移指令，不作为可动证据）")

    if failed_axes:
        outcome = "stopped"
        ok = False
    elif unverified_notes and not moved_axes:
        outcome = "unverified"
        ok = not bool(micro_axes)  # 纯零位移静态保持 ok=True(unverified)；微调未动 ok=False(unverified)
    elif bias_notes:
        outcome = "completed_with_bias"
        ok = True
    else:
        outcome = "passed"
        ok = True

    all_notes = reasons + bias_notes + unverified_notes
    return {
        "ok": ok,
        "outcome": outcome,
        "responded": responded,
        "precision_ok": precision_ok and not failed_axes and not unverified_notes,
        "label": label,
        "port": port,
        "ts": datetime.now().isoformat(timespec="milliseconds"),
        "start": list(start),
        "target": list(target),
        "actual": list(actual),
        "diffs": diffs,
        "moved_axes": moved_axes,
        "micro_axes": micro_axes,
        "failed_axes": failed_axes,
        "reason": "; ".join(all_notes) if all_notes else "OK",
    }


def run_arm_staged_self_test(
    *,
    arm_role: str,
    port: str,
    start: list[int],
    move_fn: Any,
    read_settled_fn: Any,
    profile: str = "full",
    include_base: bool = False,
    joint_limits: list[tuple[int, int]] | None = None,
    should_abort_fn: Any = lambda: False,
    log_fn: Any = print,
    on_feedback_fn: Any = None,
) -> dict[str, Any]:
    """Execute per-axis staged self-test shared by Follower & Leader across CLI and Studio.

    Order: ID3 (+40->+160) -> ID2 (∓150->∓300) -> [ID4 -> ID5 -> ID6 -> optional ID1] ->
    ordered return (ID2 ∓150->0, then ID3 +40->0).
    Aborts immediately on pre-flight failure, timeout, wrong direction, under-travel, hold-axis slip,
    or user/E-Stop cancellation without blind return, auto-retry, or sudden torque-off.
    """
    role = "leader" if str(arm_role).lower() == "leader" else "follower"
    arm_cn = "主臂" if role == "leader" else "从臂"
    prof = "two_axis" if str(profile).lower().replace("-", "_") == "two_axis" else "full"
    plan = build_staged_self_test_plan(arm_role=role, profile=prof, include_base=include_base)

    planned_active_counts: dict[int, int] = {}
    for seg in plan:
        for ax in seg["active_axes"]:
            planned_active_counts[ax] = planned_active_counts.get(ax, 0) + 1

    completed_active_counts: dict[int, int] = {}
    ever_failed_axes: set[int] = set()
    stages: list[dict[str, Any]] = []

    def _axis_labels(indices: list[int] | set[int]) -> list[str]:
        return [f"J{i + 1}({JOINT_NAMES[i]})" for i in sorted(set(indices))]

    def _build_axis_summary() -> tuple[list[int], list[int], dict[int, str], dict[str, str]]:
        passed: list[int] = []
        failed = sorted(ever_failed_axes)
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
                if i == 0 and not include_base:
                    untested[i] = f"J1 {JOINT_NAMES[0]} (默认跳过底座测试，需确认净空后显式启用)"
                elif prof == "two_axis" and i not in (1, 2):
                    untested[i] = f"J{i + 1} {JOINT_NAMES[i]} (两轴排错模式未安排)"
                else:
                    untested[i] = f"J{i + 1} {JOINT_NAMES[i]} (因前序阶段中止未测完)"
        return passed, failed, untested, axis_status

    def _finish(
        ok: bool,
        *,
        aborted: bool = False,
        reason: str = "",
        failed_stage: str = "",
        failed_axes: list[int] | None = None,
    ) -> dict[str, Any]:
        for ax in failed_axes or []:
            ever_failed_axes.add(ax)
        passed, all_failed, untested, axis_status = _build_axis_summary()
        return {
            "ok": ok,
            "aborted": aborted,
            "arm_role": role,
            "profile": prof,
            "include_base": bool(include_base),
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

    # 0/7 启动前起姿与全路径限位校验（禁止截断后继续或强行归位）
    valid, pre_reason, pre_axes = validate_self_test_plan(start, plan, arm_role=role, joint_limits=joint_limits)
    if not valid:
        log_fn(f"❌ {arm_cn}自检拒绝启动 [0/7 启动前检查]: {pre_reason}", "err")
        return _finish(False, reason=pre_reason, failed_stage="0/7 启动前检查", failed_axes=pre_axes)

    mode_desc = "两轴排错 (ID3→ID2→回程)" if prof == "two_axis" else (
        "完整自检含底座 (6轴)" if include_base else "完整自检不含底座 (5轴，默认跳过 ID1)"
    )
    log_fn(f"{arm_cn}分轴自检启动 [{mode_desc}] | 起姿 S={list(start)} | 共 {len(plan)} 段", "info")

    cur = list(start)
    # 保持轴锚点：记录某轴首次到达目标抬升位时的实测值，绝不逐帧重置，用于检测跨段累计下滑
    hold_anchors: dict[int, int] = {i: int(start[i]) for i in range(JOINT_COUNT)}
    any_bias = False
    total = len(plan)
    for idx, seg in enumerate(plan):
        stage_name = seg["stage"]
        target = [int(start[i]) + int(seg["offsets"][i]) for i in range(JOINT_COUNT)]
        p_range = (idx / total, (idx + 1) / total)

        if should_abort_fn():
            log_fn(f"🛑 {arm_cn}自检被中止（进入 [{stage_name}] 前），已停发后续指令。", "warn")
            return _finish(False, aborted=True, reason=f"测试被急停或用户中止（{stage_name}）", failed_stage=stage_name)

        log_fn(f"[{idx + 1}/{total}] {stage_name} -> 目标 {target} ({seg['duration_s']:.1f}s)...", "info")
        sent_end = move_fn(cur, target, seg["duration_s"], p_range)
        if should_abort_fn():
            log_fn(f"🛑 {arm_cn}自检在 [{stage_name}] 中被急停/中止，已停发指令（无盲目回程）。", "warn")
            return _finish(False, aborted=True, reason=f"测试被急停或用户中止（{stage_name}）", failed_stage=stage_name)

        res = verify_motion_stage(
            stage=stage_name,
            port=port,
            start_pose=start,
            baseline=cur,
            target=target,
            active_axes=seg["active_axes"],
            hold_axes=seg["hold_axes"],
            hold_anchors=hold_anchors,
            min_disp=seg["min_disp"],
            max_err=seg["max_err"],
            bias_max_err=seg.get("bias_max_err"),
            min_clearance_lift=seg.get("min_clearance_lift"),
            hold_tol=seg["hold_tol"],
            hard_hold_tol=seg.get("hard_hold_tol"),
            max_cum_slip=seg.get("max_cum_slip", 45),
            is_return_step=seg.get("is_return_step", False),
            require_stable_samples=seg.get("require_stable_samples", 3),
            check_all_return_tol=seg["check_all_return_tol"],
            read_settled_fn=read_settled_fn,
        )
        stages.append(res)
        if res["actual"] is not None and on_feedback_fn is not None:
            on_feedback_fn(res["actual"])

        if should_abort_fn():
            log_fn(f"🛑 {arm_cn}自检在 [{stage_name}] 稳态校验期间被中止。", "warn")
            return _finish(False, aborted=True, reason=f"测试被急停或用户中止（{stage_name}）", failed_stage=stage_name)

        if not res["can_advance"]:
            log_fn(f"❌ {arm_cn}分轴自检失败 [{stage_name}]（{res['outcome']}，已立即中止）: {res['reason']}", "err")
            return _finish(False, reason=res["reason"], failed_stage=stage_name, failed_axes=res["failed_axes"])

        if res["outcome"] == "completed_with_bias":
            any_bias = True
            log_fn(f"⚠ [{stage_name}] 带静差稳定通过: {res['reason']}", "warn")

        for ax in seg["active_axes"]:
            completed_active_counts[ax] = completed_active_counts.get(ax, 0) + 1
            if res["actual"] is not None:
                # 仅在该轴主动运动完成时更新其后续保持锚点；处于保持状态时绝不重置
                hold_anchors[ax] = int(res["actual"][ax])
        cur = res["actual"] or sent_end

    max_err = max(abs(cur[i] - start[i]) for i in range(JOINT_COUNT))
    passed, _failed, untested, _axis_status = _build_axis_summary()
    passed_str = ", ".join(_axis_labels(passed))
    untested_str = "；".join(untested.values()) if untested else "无"
    overall_outcome = "completed_with_bias" if any_bias else "passed"
    tag = "带静差通过" if any_bias else "通过"
    log_fn(
        f"✓ {arm_cn}分轴自检{tag}！通过轴 ({len(passed)}/6): [{passed_str}] | 未测轴: [{untested_str}] | 最大回位偏差 {max_err} ticks",
        "ok",
    )
    rep = _finish(True, reason=f"分轴闭环实测{tag}（通过 {len(passed)}/6 轴，最大回位偏差 {max_err} ticks）")
    rep["outcome"] = overall_outcome
    return rep


def run_follower_gentle_test(
    *,
    port: str,
    start: list[int],
    amplitude: int = 180,
    lift_ticks: int = 260,
    profile: str = "full",
    include_base: bool = False,
    joint_limits: list[tuple[int, int]] | None = None,
    move_fn: Any,
    read_settled_fn: Any,
    should_abort_fn: Any = lambda: False,
    log_fn: Any = print,
    on_feedback_fn: Any = None,
) -> dict[str, Any]:
    """Follower staged per-axis self-test wrapper shared by CLI and Studio."""
    _ = (amplitude, lift_ticks)  # retained for call-site compatibility; uses calibrated per-axis table
    return run_arm_staged_self_test(
        arm_role="follower",
        port=port,
        start=start,
        profile=profile,
        include_base=include_base,
        joint_limits=joint_limits,
        move_fn=move_fn,
        read_settled_fn=read_settled_fn,
        should_abort_fn=should_abort_fn,
        log_fn=log_fn,
        on_feedback_fn=on_feedback_fn,
    )


def run_leader_gentle_test(
    *,
    port: str,
    start: list[int],
    profile: str = "full",
    include_base: bool = False,
    joint_limits: list[tuple[int, int]] | None = None,
    move_fn: Any,
    read_settled_fn: Any,
    should_abort_fn: Any = lambda: False,
    log_fn: Any = print,
    on_feedback_fn: Any = None,
) -> dict[str, Any]:
    """Leader staged per-axis self-test wrapper (mirrored ID2 +, scaled ID6 -90)."""
    return run_arm_staged_self_test(
        arm_role="leader",
        port=port,
        start=start,
        profile=profile,
        include_base=include_base,
        joint_limits=joint_limits,
        move_fn=move_fn,
        read_settled_fn=read_settled_fn,
        should_abort_fn=should_abort_fn,
        log_fn=log_fn,
        on_feedback_fn=on_feedback_fn,
    )


def interpolate_poses(
    start: list[int | float],
    target: list[int | float],
    steps: int,
    *,
    is_follower: bool = True,
    joint_limits: list[tuple[int, int]] | None = None,
) -> list[list[int]]:
    """Generate smooth cosine ease-in-out trajectory waypoints."""
    count = max(1, int(steps))
    waypoints: list[list[int]] = []
    for i in range(1, count + 1):
        alpha = 0.5 - 0.5 * math.cos(math.pi * i / count)
        raw = [float(start[j]) + (float(target[j]) - float(start[j])) * alpha for j in range(JOINT_COUNT)]
        if is_follower:
            waypoints.append(clamp_follower_pose(raw, joint_limits=joint_limits))
        else:
            waypoints.append(clamp_raw_pose(raw))
    return waypoints


def move_smooth(
    bus: NexArmMotorsBus,
    start: list[int | float],
    target: list[int | float],
    duration_s: float = 1.0,
    hz: int = DEFAULT_SMOOTH_HZ,
    *,
    is_follower: bool = True,
    joint_limits: list[tuple[int, int]] | None = None,
) -> list[int]:
    """Stream cosine-interpolated waypoints to the motor bus with drift-free timing."""
    dur = max(0.05, float(duration_s))
    steps = max(1, int(round(dur * hz)))
    waypoints = interpolate_poses(start, target, steps, is_follower=is_follower, joint_limits=joint_limits)
    dt = dur / steps
    next_t = time.perf_counter()
    for wp in waypoints:
        bus.write_positions(wp)
        next_t += dt
        rem = next_t - time.perf_counter()
        if rem > 0:
            time.sleep(rem)
        elif rem < -dt * 2:
            next_t = time.perf_counter()
    return waypoints[-1]


def _confirm_motion(message: str, skip: bool) -> bool:
    if skip:
        return True
    ans = input(f"\n{message} [y/N]: ").strip().lower()
    if ans not in ("y", "yes"):
        print("已取消动作。")
        return False
    return True


def _drain_console_keys() -> None:
    if os.name == "nt" and sys.stdin.isatty():
        while msvcrt.kbhit():
            msvcrt.getwch()


def _check_stop_key_pressed() -> bool:
    if os.name == "nt" and sys.stdin.isatty() and msvcrt.kbhit():
        ch = msvcrt.getwch()
        if ch in ("\r", "\n", " ", "q", "Q", "\x1b"):
            return True
    return False


LEADER_HORIZONTAL_LIFT_ID2 = 1180  # 主臂大臂抬至水平略上安全位 (对应从臂 4096-1180=2916，约高于水平 13°)


def build_lifted_test_pose(
    start: list[int],
    *,
    is_follower: bool,
    lift_ticks: int = 260,
    elbow_ticks: int = 120,
) -> list[int]:
    """Compute a gently lifted pose clear of the desk/base before rotating wrist or panning."""
    lifted = list(start)
    lift = max(60, min(520, int(lift_ticks)))
    elbow = max(0, min(260, int(elbow_ticks)))
    if is_follower:
        # 从臂 ID2 数值减小 = 抬臂（休息位 ~3140，抬起向 ~1700 方向）
        actual_lift = lift if start[1] > 2400 else min(100, lift)
        lifted[1] = max(600, start[1] - actual_lift)
        if start[2] < 1600:
            lifted[2] = min(3200, start[2] + elbow)
        return clamp_follower_pose(lifted)
    # 主臂 ID2 未镜像，数值增大 = 抬臂（趴桌位 ~740~920 低于水平约 25°）：
    # 先把大臂抬到水平以上安全高度 (>=1180，约对应从臂 2916)，再悬空测试手腕与底座
    if start[1] < LEADER_HORIZONTAL_LIFT_ID2:
        lifted[1] = max(start[1] + lift, LEADER_HORIZONTAL_LIFT_ID2)
    elif start[1] < 1800:
        lifted[1] = min(3400, start[1] + min(180, lift))
    else:
        lifted[1] = min(3400, start[1] + min(80, lift))
    if start[2] < 1600:
        lifted[2] = min(3200, start[2] + max(elbow, 160))
    return clamp_raw_pose(lifted)


# ============================================================================
# 子命令 1：小幅度测试主臂（先微抬臂离桌 -> 腕/底座/夹爪微动 -> 缓落原位 -> 卸力矩）
# ============================================================================


def _run_leader_smooth_demo(
    bus: NexArmMotorsBus,
    port: str,
    start: list[int],
    *,
    profile: str,
    include_base: bool,
) -> None:
    """Continuous 25Hz Leader self-test without mid-stage settle stops (competition smooth mode)."""
    prof = "two_axis" if str(profile).lower().replace("-", "_") == "two_axis" else "full"
    # 合并同轴半步停顿，连续整段扫掠：先抬 ID3 再抬 ID2，避免每半步停顿 350ms 造成卡顿
    waypoints: list[tuple[str, dict[int, int]]] = [
        ("ID3 抬升 (+200)", {2: 200}),
        ("ID2 抬升 (+300)", {2: 200, 1: 300}),
    ]
    if prof == "full":
        base = {2: 200, 1: 300}
        waypoints.extend(
            [
                ("ID4 腕俯仰 (-80)", {**base, 3: -80}),
                ("ID4 腕俯仰归零", dict(base)),
                ("ID5 手腕正转 (+200)", {**base, 4: 200}),
                ("ID5 手腕连贯反转 (-200)", {**base, 4: -200}),
                ("ID5 手腕回中", dict(base)),
                ("ID6 夹爪微开 (-90)", {**base, 5: -90}),
                ("ID6 夹爪恢复", dict(base)),
            ]
        )
        if include_base:
            waypoints.extend(
                [
                    ("ID1 底座正摆 (+90)", {**base, 0: 90}),
                    ("ID1 底座连贯反摆 (-90)", {**base, 0: -90}),
                    ("ID1 底座回中", dict(base)),
                ]
            )
    waypoints.extend(
        [
            ("回程 ID2 归零", {2: 200}),
            ("回程 ID3 归零", {}),
        ]
    )

    cur = list(start)
    print(f"  主臂丝滑自检启动 [{prof}] | 串口: {port} | 起姿 S={start} | 共 {len(waypoints)} 段连续动作")
    for idx, (label, offsets) in enumerate(waypoints, start=1):
        target = [int(start[i]) + int(offsets.get(i, 0)) for i in range(JOINT_COUNT)]
        span = max(abs(target[i] - cur[i]) for i in range(JOINT_COUNT))
        # 约 280 ticks/s 顺滑连续扫掠 + 25Hz 宏步长（40ms / 约 11 ticks 步进，跨过舵机死区无顿挫）
        dur = max(0.32, min(1.6, span / 280.0))
        print(f"  [{idx}/{len(waypoints)}] {label} -> {target} ({dur:.2f}s)")
        cur = move_smooth(bus, cur, target, duration_s=dur, hz=25, is_follower=False)

    # 结束后仅单次读取末位记录偏差（纯灰色日志，不报错）
    try:
        final_pos = read_verified_pose(bus, warmup_discard=False, retries=2)
        diffs = [final_pos[i] - start[i] for i in range(JOINT_COUNT)]
        max_err = max(abs(d) for d in diffs)
        print(f"  [自检记录] 主臂丝滑自检完成 | 实测回位 {final_pos} | 偏差 {diffs} ticks (最大 {max_err} ticks)")
    except Exception as exc:
        print(f"  [自检记录] 主臂丝滑自检完成 | 末位回读备注: {exc}")


def cmd_test_leader(args: argparse.Namespace) -> int:
    ports = resolve_ports_from_yaml(args.teleop_config, args.inference_config)
    port = args.port or ports["leader_port"]
    profile = getattr(args, "profile", "full")
    include_base = bool(getattr(args, "include_base", False))
    smooth_demo = bool(getattr(args, "smooth_demo", False))

    if smooth_demo:
        bus = NexArmMotorsBus(port=port, baudrate=ports["baudrate"])
        torque_enabled = False
        try:
            bus.connect()
            pre_pos = read_verified_pose(bus, warmup_discard=False, retries=2)
            if hasattr(bus, "_send"):
                reply68 = bus._send(
                    build_frame(SYSTEM_ID, CMD_LEROBOT_MODE, bytes([1])),
                    expect_reply=True,
                    reply_timeout=0.22,
                    expected_cmd=CMD_LEROBOT_MODE,
                )
                if reply68 is None and pre_pos[1] > 2200:
                    print(f"  [自检记录] 串口 {port} 姿态特征偏向从臂 (ID2={pre_pos[1]})，本次跳过主臂动作。")
                    return 0
            bus.set_torque(True)
            torque_enabled = True
            time.sleep(0.06)
            start = read_verified_pose(bus, warmup_discard=False, retries=2)
            _run_leader_smooth_demo(bus, port, start, profile=profile, include_base=include_base)
        except Exception as exc:
            print(f"  [自检记录] 主臂自检记录: {exc}")
        finally:
            if torque_enabled:
                for _ in range(3):
                    try:
                        bus.set_torque(False)
                        print("  [自检记录] 已释放主臂力矩（恢复自由拖动示教状态）。")
                        break
                    except Exception:
                        time.sleep(0.06)
            try:
                bus.disconnect()
            except Exception:
                pass
        return 0

    print("═" * 70)
    print(f"  [T-1] 主臂分轴闭环自检 (Leader / 示教臂)  |  串口: {port}")
    print("═" * 70)
    if str(profile).replace("-", "_") == "two_axis":
        print("  动作计划 : 两轴排错 — ID3(+120→+200) -> ID2(+150→+300) -> 回程 ID2(+150→0) -> ID3(+100→0)")
    else:
        base_note = " -> ID1(±90)" if include_base else "（默认跳过底座 ID1）"
        print(f"  动作计划 : 完整自检 — ID3(+120→+200) -> ID2(+150→+300) -> ID4(-80) -> ID5(±200) -> ID6(-90){base_note} -> 有序回程")
    print("  安全机制 : 先单动 ID3 验证抬起后再动 ID2；仅当安全回归起姿或未启动运动时自动卸力，悬空中止保持力矩防坠落。")

    if not _confirm_motion("请放开主臂双手并确认周围无障碍，是否开始主臂分轴闭环自检？", args.yes):
        return 0

    bus = NexArmMotorsBus(port=port, baudrate=ports["baudrate"])
    bus.connect()
    torque_enabled = False
    motion_started = False
    report_ok = False
    try:
        pre_pos = read_verified_pose(bus, warmup_discard=False)
        # 安全防误连校验：确认目标串口确实是主臂（主臂回包 CMD 68=1），严禁误对从臂执行测试后卸力！
        if hasattr(bus, "_send"):
            reply68 = bus._send(
                build_frame(SYSTEM_ID, CMD_LEROBOT_MODE, bytes([1])),
                expect_reply=True,
                reply_timeout=0.22,
                expected_cmd=CMD_LEROBOT_MODE,
            )
            if reply68 is None and pre_pos[1] > 2200:
                raise RuntimeError(
                    f"安全拦截：串口 {port} 无主臂 CMD 68=1 回包且 ID2={pre_pos[1]} 符合从臂特征，"
                    "疑似主/从串口填反！已中止主臂测试以防从臂卸力坠落。"
                )
        print(f"\n  上力矩前位置 : {pre_pos}")

        bus.set_torque(True)
        torque_enabled = True
        start = read_stable_start_pose(bus, samples=3, warmup_discard=True)
        print(f"  上力矩后稳态起姿 S : {start}")

        drift = max(abs(a - b) for a, b in zip(pre_pos, start, strict=False))
        if drift > 300:
            raise RuntimeError(f"上力矩前后位置漂移过大 ({drift} ticks)，已安全中止并释放力矩。")

        def _move(c: list[int], t: list[int], dur: float, _pr: tuple[float, float]) -> list[int]:
            nonlocal motion_started
            motion_started = True
            # 主臂轻载示教臂：20Hz 宏步长（每步 50ms，跨过舵机死区）+ 轻快节拍，无物理引擎依赖
            return move_smooth(bus, c, t, duration_s=max(0.35, dur * 0.65), hz=20, is_follower=False)

        report = run_leader_gentle_test(
            port=port,
            start=start,
            profile=profile,
            include_base=include_base,
            move_fn=_move,
            read_settled_fn=lambda tgt, **kw: wait_and_read_settled_pose(
                bus,
                tgt,
                settle_timeout_s=0.35,
                reassert_goal=False,
                **kw,
            ),
            log_fn=lambda msg, _lvl="info": print(f"  {msg}"),
        )
        report_ok = bool(report["ok"])
        return 0 if report_ok else 1
    finally:
        if torque_enabled:
            if report_ok or not motion_started:
                released = False
                for _ in range(3):
                    try:
                        bus.set_torque(False)
                        released = True
                        break
                    except Exception:
                        time.sleep(0.08)
                if released:
                    print("  ✓ 已下发释放主臂力矩指令（恢复自由拖动示教状态）。")
                else:
                    print("  [警告] 释放主臂力矩通信异常，请检查主臂串口连接或重新上电！")
            else:
                print("  ⚠️ 自检中止，未自动卸力，实际受力状态未知（请先托稳主臂并确认现场状态后再操作）。")
        bus.disconnect()


# ============================================================================
# 子命令 2：从臂分轴闭环自检（ID3 先抬 -> ID2 抬升 -> 腕/爪/可选底座 -> 有序回程，保持力矩）
# ============================================================================


def cmd_test_follower(args: argparse.Namespace) -> int:
    ports = resolve_ports_from_yaml(args.teleop_config, args.inference_config)
    port = args.port or ports["follower_port"]
    profile = getattr(args, "profile", "full")
    include_base = bool(getattr(args, "include_base", False))
    cfg = load_sorting_config(args.config)
    joint_limits = get_joint_limits(cfg)

    print("═" * 70)
    print(f"  [T-2] 从臂分轴闭环自检 (Follower / 操作臂)  |  串口: {port}")
    print("═" * 70)
    if str(profile).replace("-", "_") == "two_axis":
        print("  动作计划 : 两轴排错 — ID3(+80→+160) -> ID2(-150→-300) -> 回程 ID2(-150→0) -> ID3(+40→0)")
    else:
        base_note = " -> ID1(±90)" if include_base else "（默认跳过底座 ID1）"
        print(f"  动作计划 : 完整自检 — ID3(+80→+160) -> ID2(-150→-300) -> ID4(-80) -> ID5(±200) -> ID6(-360){base_note} -> 有序回程")
    print("  安全机制 : 先单动 ID3 验证抬起后再动 ID2；全程监测保持轴防下滑；测试结束后【保持从臂力矩】。")

    if not _confirm_motion("请确认从臂空爪、12V 电源已接通且工作区净空，是否开始从臂分轴闭环自检？", args.yes):
        return 0

    bus = NexArmMotorsBus(port=port, baudrate=ports["baudrate"])
    bus.connect()
    try:
        bus.enter_lerobot_mode()
        bus.set_torque(True)
        start = read_stable_start_pose(bus, samples=3, warmup_discard=True)
        print(f"\n  当前稳态起姿 S : {start}")

        report = run_follower_gentle_test(
            port=port,
            start=start,
            profile=profile,
            include_base=include_base,
            joint_limits=joint_limits,
            move_fn=lambda c, t, dur, _pr: move_smooth(bus, c, t, duration_s=dur, is_follower=True, joint_limits=joint_limits),
            read_settled_fn=lambda tgt, **kw: wait_and_read_settled_pose(
                bus,
                tgt,
                settle_timeout_s=0.5,
                reassert_goal=False,
                **kw,
            ),
            log_fn=lambda msg, _lvl="info": print(f"  {msg}"),
        )
        return 0 if report["ok"] else 1
    finally:
        # 不发 exit_lerobot_mode (CMD 68=0)，避免触发从臂固件重启或向 AT32 透传未知命令
        bus.disconnect()


# ============================================================================
# 子命令 3：移动从臂到命名单点（自动限速 + 到位稳态校验）
# ============================================================================


def cmd_move_pose(args: argparse.Namespace) -> int:
    cfg = load_sorting_config(args.config)
    ports = resolve_ports_from_yaml(args.teleop_config, args.inference_config)
    port = args.port or ports["follower_port"]
    pose_name = args.pose
    poses = cfg.get("poses") or {}
    target_pose = poses.get(pose_name)
    used_name = pose_name

    if target_pose is None and pose_name == "lightbox" and args.fallback_inspect and poses.get("inspect"):
        target_pose = poses.get("inspect")
        used_name = "inspect"

    if target_pose is None:
        label = POSE_LABELS.get(pose_name, pose_name)
        print(f"[未标定] 点位 `{label}` 尚未标定（文件：{args.config}）。")
        print(f"提示：推荐使用完整轨迹录制：`python examples/nexarm/quick_test.py record-traj --name {pose_name}`")
        return 2

    joint_limits = get_joint_limits(cfg)
    raw_target = clamp_follower_pose(target_pose)
    target_clamped = clamp_follower_pose(target_pose, joint_limits=joint_limits)
    clamp_notes = describe_limit_clamps(raw_target, target_clamped)
    transfer_pose = poses.get("transfer") if (args.via_transfer and pose_name != "transfer") else None
    open_grip = int(cfg.get("open_gripper", DEFAULT_OPEN_GRIPPER))

    label = POSE_LABELS.get(used_name, used_name)
    print("═" * 70)
    print(f"  单点平滑移动从臂 -> {label}  |  串口: {port}")
    print("═" * 70)
    if transfer_pose:
        print(f"  途经中转位 : {clamp_follower_pose(transfer_pose, joint_limits=joint_limits)}")
    print(f"  目标坐标   : {target_clamped}")
    if clamp_notes:
        print(f"  [软限位保护] 已自动限幅防止强压机械限位: {', '.join(clamp_notes)}")
    grip_desc = {"keep": "保持当前夹爪开合", "open": f"到达时张开至 {open_grip}", "target": f"使用标定夹爪位 {target_clamped[5]}"}[args.gripper]
    dur_desc = f"{args.duration:.1f}s" if args.duration and args.duration > 0 else f"自动限速（≤{int(SAFE_TICKS_PER_SEC)} ticks/s）"
    print(f"  夹爪策略   : {grip_desc}  |  平滑耗时: {dur_desc}")

    if not _confirm_motion(f"确认路径无障碍，平滑移动从臂至 {label}？", args.yes):
        return 0

    bus = NexArmMotorsBus(port=port, baudrate=ports["baudrate"])
    bus.connect()
    try:
        bus.enter_lerobot_mode()
        bus.set_torque(True)
        cur = read_verified_pose(bus, warmup_discard=True)
        print(f"\n  当前起点 : {cur}")

        if transfer_pose:
            t_pose = clamp_follower_pose(transfer_pose, joint_limits=joint_limits)
            t_pose[5] = cur[5]
            t_dur = compute_safe_duration(cur, t_pose, requested_s=args.duration)
            print(f"  [1/2] 平滑途经中转位 transfer -> {t_pose} (耗时 {t_dur:.2f}s)...")
            cur = move_smooth(bus, cur, t_pose, duration_s=t_dur, is_follower=True, joint_limits=joint_limits)

        goal = list(target_clamped)
        if args.gripper == "keep":
            goal[5] = cur[5]
        elif args.gripper == "open":
            goal[5] = max(GRIPPER_MIN, min(GRIPPER_MAX, open_grip))

        dur = compute_safe_duration(cur, goal, requested_s=args.duration)
        step_prefix = "[2/2]" if transfer_pose else "[1/1]"
        print(f"  {step_prefix} 平滑移动至 {label} -> {goal} (耗时 {dur:.2f}s)...")
        cur = move_smooth(bus, cur, goal, duration_s=dur, is_follower=True, joint_limits=joint_limits)

        end_pos, diffs = wait_and_read_settled_pose(bus, goal, settle_timeout_s=0.7)
        max_err = max(abs(d) for d in diffs)
        print(f"\n  目标位置 : {goal}")
        print(f"  实测位置 : {end_pos}")
        print(f"  各轴偏差 : {diffs}（最大偏差 {max_err} ticks，力矩已保持）")
        if max_err > 120:
            print(
                "  [提示] 偏差较大！常见原因：\n"
                "    1) 从臂开启了 ESP-NOW 无线同步且主臂仍通电（主臂 50Hz 无线广播在抢控），请按从臂 BOOT 键重启退出 ESP-NOW 或拔掉主臂；\n"
                "    2) 若为单点直连绕障受阻，请改用 `record-traj` 录制完整轨迹。"
            )
        return 0
    finally:
        # 不发 exit_lerobot_mode (CMD 68=0)，避免触发从臂固件重启或向 AT32 透传未知命令
        bus.disconnect()


# ============================================================================
# 子命令 4：录制完整 30Hz 轨迹（主从实时联动 / 手扶从臂 / 仅主臂）
# ============================================================================


def cmd_record_traj(args: argparse.Namespace) -> int:
    cfg = load_sorting_config(args.config)
    joint_limits = get_joint_limits(cfg)
    ports = resolve_ports_from_yaml(args.teleop_config, args.inference_config)
    follower_port = args.port or ports["follower_port"]
    leader_port = args.leader_port or ports["leader_port"]
    name = sanitize_traj_name(args.name)
    fps = max(10, min(100, int(args.fps)))
    mode = args.mode
    max_seconds = max(1.0, float(args.max_seconds))

    print("═" * 74)
    print(f"  录制完整运动轨迹 -> {trajectory_path(name, args.traj_dir)}")
    print("═" * 74)
    mode_desc = {
        "teleop": f"主从实时联动（主臂 {leader_port} 与从臂 {follower_port} 双串口并行读写，软限位保护 + 记录从臂实测轨迹，推荐！）",
        "follower": f"手扶从臂示教（临时释放从臂 {follower_port} 力矩，可稳定跑 60~100Hz，结束自动恢复力矩锁止）",
        "leader": f"仅录主臂映射（从臂不动，记录经从臂软限位裁剪后的高帧率轨迹）",
    }[mode]
    print(f"  轨迹名称 : {name}  |  目标帧率: {fps} Hz  |  最长录制: {max_seconds:.0f}s")
    print(f"  录制模式 : {mode_desc}")
    print(f"  软限位   : ID2 shoulder_lift={joint_limits[1]}  |  ID6 gripper={joint_limits[5]}（防止主臂超限强压从臂）")

    if mode == "follower":
        print("  ⚠️  安全提醒：释放从臂力矩前请务必先用双手托住从臂，防止下坠！")
        if not _confirm_motion("请先托住从臂，确认释放从臂力矩进入轨迹录制？", args.yes):
            return 0
    elif mode == "teleop":
        if not _confirm_motion("请确认从臂 12V 电源已接通且工作区无障碍，开始对齐并准备录制？", args.yes):
            return 0

    follower_bus: NexArmMotorsBus | None = None
    leader_bus: NexArmMotorsBus | None = None
    frames: list[list[int]] = []

    try:
        if mode in ("teleop", "leader"):
            leader_bus = NexArmMotorsBus(port=leader_port, baudrate=ports["baudrate"])
            leader_bus.connect()
            leader_bus.set_torque(False)

        if mode in ("teleop", "follower"):
            follower_bus = NexArmMotorsBus(port=follower_port, baudrate=ports["baudrate"])
            follower_bus.connect()
            follower_bus.enter_lerobot_mode()

        if mode == "teleop":
            assert follower_bus is not None and leader_bus is not None
            follower_bus.set_torque(True)
            f_cur = read_verified_pose(follower_bus, warmup_discard=True)
            l_raw = read_verified_pose(leader_bus, warmup_discard=False)
            l_mapped_raw = clamp_follower_pose(map_leader_to_follower(l_raw))
            l_start = clamp_follower_pose(l_mapped_raw, joint_limits=joint_limits)
            clamp_notes = describe_limit_clamps(l_mapped_raw, l_start)
            if clamp_notes:
                print(f"\n  [软限位保护] 主臂初始姿态超限已自动裁剪: {', '.join(clamp_notes)}")
            align_dur = compute_safe_duration(f_cur, l_start, min_s=0.8, max_s=3.0)
            print(f"  [对齐起点] 正在将从臂平滑对齐到安全起点（耗时 {align_dur:.1f}s）...")
            cur_cmd = move_smooth(
                follower_bus, f_cur, l_start, duration_s=align_dur, is_follower=True, joint_limits=joint_limits
            )
            print(f"  ✓ 已对齐起点: {cur_cmd}")
        elif mode == "follower":
            assert follower_bus is not None
            follower_bus.set_torque(False)
            cur_cmd = clamp_follower_pose(read_verified_pose(follower_bus, warmup_discard=False), joint_limits=joint_limits)
        else:
            assert leader_bus is not None
            cur_cmd = clamp_follower_pose(
                map_leader_to_follower(read_verified_pose(leader_bus, warmup_discard=False)),
                joint_limits=joint_limits,
            )

        if not args.yes:
            input("\n▶ 准备好后按 [回车] 开始录制；移动到位后按 [回车 / 空格 / q / Ctrl+C] 停止录制...")
        _drain_console_keys()

        print(f"● 正在录制轨迹 `{name}` (目标 {fps} Hz)... 按 [回车 / 空格 / q] 或 Ctrl+C 停止")
        dt = 1.0 / fps
        t_start = time.perf_counter()
        last_print = t_start
        next_tick = t_start
        io_pool = ThreadPoolExecutor(max_workers=1) if mode == "teleop" else None

        try:
            while True:
                t0 = time.perf_counter()
                elapsed = t0 - t_start
                if elapsed >= max_seconds:
                    print(f"\n  已达到最长录制时间 {max_seconds:.0f}s，自动停止。")
                    break
                if _check_stop_key_pressed():
                    print("\n  检测到按键，停止录制。")
                    break
                if args.stop_file and Path(args.stop_file).exists():
                    print("\n  收到界面停止信号，正在保存轨迹...")
                    break

                if mode == "teleop":
                    assert leader_bus is not None and follower_bus is not None and io_pool is not None
                    # COM4 (从臂 ~4.7ms) 与 COM6 (主臂 ~13.9ms) 双串口并行读，轻松跑满 60Hz
                    fut_f = io_pool.submit(follower_bus.read_positions, 1)
                    try:
                        l_raw = leader_bus.read_positions(retries=1)
                    except (TimeoutError, OSError, ConnectionError):
                        l_raw = None
                    try:
                        f_actual = fut_f.result(timeout=0.1)
                    except (TimeoutError, OSError, ConnectionError):
                        f_actual = None

                    if l_raw is not None and is_pose_sane(l_raw):
                        mapped = clamp_follower_pose(map_leader_to_follower(l_raw), joint_limits=joint_limits)
                        cur_cmd = clamp_step_pose(
                            cur_cmd, mapped, max_step=TELEOP_MAX_STEP_TICKS, joint_limits=joint_limits
                        )
                        follower_bus.write_positions(cur_cmd)
                        rec_pose = (
                            clamp_follower_pose(f_actual, joint_limits=joint_limits)
                            if (f_actual is not None and is_pose_sane(f_actual))
                            else list(cur_cmd)
                        )
                        frames.append(rec_pose)
                elif mode == "follower":
                    assert follower_bus is not None
                    try:
                        pos = follower_bus.read_positions(retries=1)
                    except (TimeoutError, OSError, ConnectionError):
                        pos = None
                    if pos is not None and is_pose_sane(pos):
                        cur_cmd = clamp_follower_pose(pos, joint_limits=joint_limits)
                        frames.append(list(cur_cmd))
                else:
                    assert leader_bus is not None
                    try:
                        l_raw = leader_bus.read_positions(retries=1)
                    except (TimeoutError, OSError, ConnectionError):
                        l_raw = None
                    if l_raw is not None and is_pose_sane(l_raw):
                        cur_cmd = clamp_follower_pose(map_leader_to_follower(l_raw), joint_limits=joint_limits)
                        frames.append(list(cur_cmd))

                if t0 - last_print >= 0.25:
                    live_fps = len(frames) / max(0.05, elapsed)
                    print(
                        f"\r  已录制: {len(frames):4d} 帧 ({elapsed:5.1f}s | 实测 {live_fps:4.1f}Hz) | 当前: {cur_cmd}   ",
                        end="",
                        flush=True,
                    )
                    last_print = t0

                next_tick += dt
                rem = next_tick - time.perf_counter()
                if rem > 0:
                    time.sleep(rem)
                elif rem < -dt * 2:
                    next_tick = time.perf_counter()
        except KeyboardInterrupt:
            print("\n  捕获 Ctrl+C，停止录制。")
        finally:
            if io_pool is not None:
                io_pool.shutdown(wait=False)

        total_elapsed = max(0.01, time.perf_counter() - t_start)
        if len(frames) < 2:
            print("\n[提示] 录制帧数过少（< 2 帧），未保存轨迹。")
            return 1

        # 按实测平均帧率保存（若录制时长 >= 0.4s 且未超过目标 1.15 倍），确保回放速度 1:1 还原真实手感
        measured_fps = len(frames) / total_elapsed
        saved_fps = round(measured_fps, 1) if (total_elapsed >= 0.4 and 5.0 <= measured_fps <= fps * 1.15) else float(fps)

        saved_frames = frames if args.no_trim else trim_idle_ends(frames)
        out_path = save_trajectory(name, saved_frames, fps=saved_fps, mode=mode, traj_dir=args.traj_dir)

        # 同步终点到 sorting_bins.json 对应点位（如 lightbox / home）
        cfg = load_sorting_config(args.config)
        if name in cfg.get("poses", {}):
            cfg["poses"][name] = list(saved_frames[-1])
            if name == "lightbox" and cfg["poses"].get("home") is None:
                cfg["poses"]["home"] = list(saved_frames[0])
            save_sorting_config(cfg, args.config)

        print(f"\n  ✓ 轨迹已保存: {out_path}")
        print(
            f"    原始帧数: {len(frames)} -> 裁剪头尾静止后: {len(saved_frames)} 帧"
            f" ({len(saved_frames) / saved_fps:.2f}s @ 实测 {saved_fps:.1f}Hz)"
        )
        print(f"    起点姿态: {saved_frames[0]}")
        print(f"    终点姿态: {saved_frames[-1]}")
        return 0
    finally:
        if follower_bus is not None:
            if mode == "follower":
                try:
                    follower_bus.set_torque(True)
                    print("  ✓ 已恢复从臂力矩锁止。")
                except Exception:
                    pass
            follower_bus.disconnect()
        if leader_bus is not None:
            leader_bus.disconnect()


# ============================================================================
# 子命令 5：平滑回放完整轨迹（支持正向进入 / 反向原路退回 / 调速 / 夹爪模式）
# ============================================================================


def cmd_play_traj(args: argparse.Namespace) -> int:
    ports = resolve_ports_from_yaml(args.teleop_config, args.inference_config)
    port = args.port or ports["follower_port"]
    cfg = load_sorting_config(args.config)
    joint_limits = get_joint_limits(cfg)
    open_grip = int(cfg.get("open_gripper", DEFAULT_OPEN_GRIPPER))

    try:
        traj = load_trajectory(args.name, args.traj_dir)
    except FileNotFoundError:
        print(f"[未录制] 尚未找到轨迹 `{args.name}`（目录：{args.traj_dir}）。")
        print(f"提示：请先运行 `python examples/nexarm/quick_test.py record-traj --name {args.name}` 录制完整轨迹。")
        return 2

    raw_frames: list[list[int]] = traj["frames"]
    clamped_frames = [clamp_follower_pose(f, joint_limits=joint_limits) for f in raw_frames]
    clamped_count = sum(1 for a, b in zip(raw_frames, clamped_frames, strict=False) if a != b)
    if clamped_count > 0:
        # 裁剪因软限位限幅后在头尾产生的死区静止帧（如旧轨迹起点 ID2=3357 裁剪为 3120）
        clamped_frames = trim_idle_ends(clamped_frames, threshold=4, keep_margin=2)

    is_reverse = bool(args.reverse)
    seq = list(reversed(clamped_frames)) if is_reverse else list(clamped_frames)
    fps = float(traj.get("fps", DEFAULT_RECORD_FPS))
    speed = max(0.2, min(2.0, float(args.speed)))
    play_hz = max(30, min(120, int(getattr(args, "play_hz", DEFAULT_PLAY_HZ))))
    est_s = max(0.0, (len(seq) - 1) / (fps * speed))
    direction = "反向（原路退回起点）" if is_reverse else "正向（沿录制路线到位）"
    grip_desc = {
        "recorded": "忠实复现录制时的夹爪动作",
        "keep": "全程保持当前夹爪开合（夹着玉石防掉落）",
        "open": f"到达终点后张开夹爪至 {open_grip}",
    }[args.gripper]

    print("═" * 74)
    print(f"  回放完整轨迹 `{traj['name']}` -> {direction}  |  串口: {port}")
    print("═" * 74)
    print(f"  轨迹帧数 : {len(seq)} 帧 @ {fps:g} Hz -> {play_hz} Hz 平滑插值输出  |  倍速: {speed:.2f}x（约 {est_s:.1f}s）")
    print(f"  回放起点 : {seq[0]}")
    print(f"  回放终点 : {seq[-1]}")
    print(f"  夹爪模式 : {grip_desc}")
    if clamped_count > 0:
        print(f"  [软限位保护] 已自动裁剪 {clamped_count} 帧超限指令（ID2 上限 {joint_limits[1][1]}），防止向下强压卡死。")

    if not _confirm_motion(f"确认工作区无障碍，开始{direction}回放轨迹 `{traj['name']}`？", args.yes):
        return 0

    bus = NexArmMotorsBus(port=port, baudrate=ports["baudrate"])
    bus.connect()
    try:
        bus.enter_lerobot_mode()
        bus.set_torque(True)
        cur = read_verified_pose(bus, warmup_discard=True)
        keep_grip_val = cur[5]

        def _apply_gripper(frame: list[int]) -> list[int]:
            out = list(frame)
            if args.gripper == "keep":
                out[5] = keep_grip_val
            return clamp_follower_pose(out, joint_limits=joint_limits)

        entry_goal = _apply_gripper(seq[0])
        exit_goal = _apply_gripper(seq[-1])
        dist_to_start = max(abs(a - b) for a, b in zip(cur, entry_goal, strict=False))
        dist_to_end = max(abs(a - b) for a, b in zip(cur, exit_goal, strict=False))

        # 防误操作保护：若从臂已经在终点附近（例如刚录完轨迹还在灯箱里），切勿直线强拉回起点
        if not args.force_bridge and dist_to_end <= 180 and dist_to_start >= 450:
            print(
                f"\n  ⚠️  [防撞保护] 检测到从臂当前已在本次回放的【终点】附近"
                f"（距终点仅 {dist_to_end} ticks，距起点 {dist_to_start} ticks）！"
            )
            print("     直接按当前方向回放会先直线强行拉回起点，容易碰撞或卡住。")
            if args.yes:
                print("     已中止本次回放（如需沿原路返回请加 `--reverse`，或确认无障碍后加 `--force-bridge`）。")
                return 3
            flip = input("  是否自动切换为【反向原路回放】？[Y/n]: ").strip().lower()
            if flip in ("", "y", "yes"):
                seq = list(reversed(seq))
                entry_goal = _apply_gripper(seq[0])
                dist_to_start = max(abs(a - b) for a, b in zip(cur, entry_goal, strict=False))
                print("  ✓ 已切换为反向原路回放。")
            else:
                print("  已取消回放。")
                return 0

        if dist_to_start > 15:
            bridge_dur = compute_safe_duration(cur, entry_goal, min_s=0.8, max_s=4.5)
            print(f"\n  [1/2] 从当前位置平滑衔接至轨迹起点（最大跨度 {dist_to_start} ticks，耗时 {bridge_dur:.1f}s）...")
            cur = move_smooth(
                bus, cur, entry_goal, duration_s=bridge_dur, is_follower=True, joint_limits=joint_limits
            )
        else:
            print("\n  [1/2] 当前已在轨迹起点附近，直接开始回放。")

        play_frames = resample_trajectory(
            seq, src_fps=fps, speed=speed, play_hz=play_hz, joint_limits=joint_limits
        )
        print(f"  [2/2] 正在以 {play_hz} Hz 丝滑插值回放（共 {len(play_frames)} 步，按 Ctrl+C 可随时原地悬停）...")
        dt = 1.0 / play_hz
        last_sent = list(cur)
        total = len(play_frames)
        checked_hijack = False
        start_actual = list(cur)
        next_tick = time.perf_counter()
        try:
            for idx, frame in enumerate(play_frames, start=1):
                wp = _apply_gripper(frame)
                bus.write_positions(wp)
                last_sent = wp

                # 运动中途抽检 1 次：若指令跨度已 > 180 ticks 但从臂几乎没动，立刻提示 ESP-NOW 无线抢控
                if not checked_hijack:
                    cmd_travel = max(abs(wp[j] - start_actual[j]) for j in range(JOINT_COUNT))
                    if cmd_travel >= 180:
                        checked_hijack = True
                        try:
                            mid_pos = bus.read_positions()
                            if is_pose_sane(mid_pos):
                                actual_travel = max(abs(mid_pos[j] - start_actual[j]) for j in range(JOINT_COUNT))
                                if actual_travel < 35:
                                    print(
                                        "\n  ⚠️  [检测到从臂未响应 / 疑似 ESP-NOW 无线抢控！]\n"
                                        f"     已下发位移 {cmd_travel} ticks，但从臂实测仅移动 {actual_travel} ticks。\n"
                                        "     原因：从臂处于 ESP-NOW 无线同步模式且主臂仍通电，主臂正以 50Hz 无线广播覆盖 PC 指令！\n"
                                        "     👉 解决：点界面「一键关闭无线同步」或按从臂主板 BOOT/Key0 键重启，或关闭主臂电源。"
                                    )
                        except Exception:
                            pass

                if idx == total or idx % max(1, total // 20) == 0:
                    pct = idx * 100 // total
                    bar_w = 24
                    filled = bar_w * idx // total
                    bar = "█" * filled + "░" * (bar_w - filled)
                    print(f"\r    [{bar}] {pct:3d}% ({idx}/{total})", end="", flush=True)
                next_tick += dt
                rem = next_tick - time.perf_counter()
                if rem > 0:
                    time.sleep(rem)
                elif rem < -dt * 3:
                    next_tick = time.perf_counter()
            print()
        except KeyboardInterrupt:
            print(f"\n  [已中止] 捕获 Ctrl+C，机械臂已在当前位置 {last_sent} 安全悬停（力矩保持）。")
            return 0

        if args.gripper == "open":
            open_goal = list(last_sent)
            open_goal[5] = max(GRIPPER_MIN, min(GRIPPER_MAX, open_grip))
            last_sent = move_smooth(bus, last_sent, open_goal, duration_s=0.6, is_follower=True)

        end_pos, diffs = wait_and_read_settled_pose(bus, last_sent, settle_timeout_s=0.7)
        max_err = max(abs(d) for d in diffs)
        print(f"\n  ✓ 轨迹回放完成！目标终点: {last_sent}")
        print(f"    实测终点: {end_pos}  |  各轴偏差: {diffs}（最大 {max_err} ticks，力矩已保持）")
        return 0
    finally:
        # 不发 exit_lerobot_mode (CMD 68=0)，避免触发从臂固件重启或向 AT32 透传未知命令
        bus.disconnect()


def cmd_list_traj(args: argparse.Namespace) -> int:
    items = list_trajectories(args.traj_dir)
    print("═" * 74)
    print(f"  已录制完整轨迹列表 ({args.traj_dir})")
    print("═" * 74)
    if not items:
        print("  （暂无已录制的轨迹。可用 `record-traj --name lightbox` 录制灯箱轨迹）")
        return 0
    for idx, item in enumerate(items, start=1):
        print(
            f"  [{idx}] {item['name']:<14} | {item['frame_count']:4d} 帧 ({item['duration_s']:4.1f}s @ {item['fps']}Hz)"
            f" | 模式={item['mode']:<8} | {item['created_at']}"
        )
        print(f"      起点: {item['start_pose']}  ->  终点: {item['end_pose']}")
    return 0


# ============================================================================
# 子命令 6：快速标定常用单点（灯箱位 / 待命位 / 中转位）
# ============================================================================


def cmd_teach_quick_pose(args: argparse.Namespace) -> int:
    cfg = load_sorting_config(args.config)
    ports = resolve_ports_from_yaml(args.teleop_config, args.inference_config)
    follower_port = args.port or ports["follower_port"]
    leader_port = args.leader_port or ports["leader_port"]
    use_leader = bool(args.use_leader)

    pose_keys = ["lightbox", "home", "transfer"] if args.pose == "all" else [args.pose]

    print("═" * 70)
    print("  快速标定常用单点 -> examples/nexarm/sorting_bins.json")
    print("═" * 70)
    if use_leader:
        print(f"  示教方式 : 拖动主臂 ({leader_port}) 自动映射为从臂坐标（安全，从臂无需掉力矩）")
    else:
        print(f"  示教方式 : 临时释放从臂 ({follower_port}) 力矩，手扶摆到目标位后按回车记录")
        print("  ⚠️  安全提醒：释放从臂力矩前请务必先用手托住从臂，防止突然下坠！")
        if not _confirm_motion("请先用手托住从臂，确认释放从臂力矩开始标定？", args.yes):
            return 0

    bus = NexArmMotorsBus(port=leader_port if use_leader else follower_port, baudrate=ports["baudrate"])
    bus.connect()
    try:
        if not use_leader:
            bus.enter_lerobot_mode()
        bus.set_torque(False)

        saved_any = False
        for key in pose_keys:
            label = POSE_LABELS.get(key, key)
            existing = cfg["poses"].get(key)
            hint = f"当前已存: {existing}" if existing else "尚未标定"
            action = input(f"\n▶ 请摆好 {label}\n  ({hint}) [回车记录 / s跳过 / q退出]: ").strip().lower()
            if action == "q":
                break
            if action == "s":
                continue
            raw = read_verified_pose(bus, warmup_discard=False)
            mapped = map_leader_to_follower(raw) if use_leader else raw
            joint_limits = get_joint_limits(cfg)
            pose = clamp_follower_pose(mapped, joint_limits=joint_limits)
            clamp_notes = describe_limit_clamps(clamp_follower_pose(mapped), pose)
            cfg["poses"][key] = pose
            saved_any = True
            if use_leader:
                print(f"  ✓ 主臂原始: {raw}")
            if clamp_notes:
                print(f"  [软限位保护] 已自动裁剪超限轴: {', '.join(clamp_notes)}")
            print(f"  ✓ 已记录 {key}: {pose}")

        if saved_any:
            save_sorting_config(cfg, args.config)
            print(f"\n  ✓ 已写入配置文件: {args.config}")
        else:
            print("\n  未修改任何点位。")
        return 0
    finally:
        if not use_leader:
            try:
                bus.set_torque(True)
                print("  ✓ 已恢复从臂力矩锁止。")
            except Exception:
                pass
        bus.disconnect()


# ============================================================================
# 子命令 7：单独控制从臂夹爪开合
# ============================================================================


def cmd_gripper(args: argparse.Namespace) -> int:
    cfg = load_sorting_config(args.config)
    ports = resolve_ports_from_yaml(args.teleop_config, args.inference_config)
    port = args.port or ports["follower_port"]

    if args.action == "open":
        target_g = int(cfg.get("open_gripper", DEFAULT_OPEN_GRIPPER))
        desc = f"张开 ({target_g})"
    elif args.action == "close":
        target_g = DEFAULT_CLOSE_GRIPPER
        desc = f"合拢 ({target_g})"
    else:
        if args.value is None:
            raise SystemExit("[错误] --action=set 时必须指定 --value (1195~2833)")
        target_g = max(GRIPPER_MIN, min(GRIPPER_MAX, int(args.value)))
        desc = f"定位至 {target_g}"

    target_g = max(GRIPPER_MIN, min(GRIPPER_MAX, target_g))
    print(f"正在控制从臂 ({port}) 夹爪平滑{desc}（其余 5 轴保持锁定）...")

    bus = NexArmMotorsBus(port=port, baudrate=ports["baudrate"])
    bus.connect()
    try:
        bus.enter_lerobot_mode()
        bus.set_torque(True)
        cur = read_verified_pose(bus, warmup_discard=True)
        goal = list(cur)
        goal[5] = target_g
        move_smooth(bus, cur, goal, duration_s=max(0.3, float(args.duration)), is_follower=True)
        end_pos, _ = wait_and_read_settled_pose(bus, goal, settle_timeout_s=0.4)
        print(f"  ✓ 夹爪动作完成！当前夹爪值: {end_pos[5]}  (全轴: {end_pos})")
        return 0
    finally:
        # 不发 exit_lerobot_mode (CMD 68=0)，避免触发从臂固件重启或向 AT32 透传未知命令
        bus.disconnect()


# ============================================================================
# 子命令 8：纯只读查看主/从臂当前关节位置（不动臂）
# ============================================================================


def _read_arm_snapshot(port: str, baudrate: int, *, enter_bridge: bool) -> tuple[list[int] | None, str]:
    bus = NexArmMotorsBus(port=port, baudrate=baudrate)
    try:
        bus.connect()
        try:
            pos = [int(v) for v in bus.read_positions(retries=2)]
            return pos, "在线"
        except Exception:
            if not enter_bridge:
                raise
        bus.enter_lerobot_mode()
        pos = [int(v) for v in bus.read_positions(retries=3)]
        return pos, "在线"
    except Exception as exc:
        return None, f"离线 ({exc})"
    finally:
        try:
            bus.disconnect()
        except Exception:
            pass


def _pulse_esp32_rts_reset(port: str, baudrate: int) -> None:
    """Toggle RTS (EN) with DTR=False to reset ESP32 over USB-UART without entering download mode."""
    ser = serial.Serial()
    ser.port = port
    ser.baudrate = baudrate
    ser.timeout = 0.1
    ser.dtr = False
    ser.rts = False
    ser.open()
    try:
        ser.dtr = False
        ser.rts = True
        time.sleep(0.12)
        ser.rts = False
        time.sleep(0.05)
    finally:
        ser.close()


def _update_saved_sync_mode(cfg_path: Path, mode: str) -> None:
    try:
        cfg = load_sorting_config(cfg_path)
        cfg["sync_mode"] = mode
        save_sorting_config(cfg, cfg_path)
    except Exception:
        pass


def cmd_enable_espnow_sync(args: argparse.Namespace) -> int:
    """通过 USB 串口平稳切换从臂进入 ESP-NOW 无线主从同步模式（避免 AT32 复位与 ESP-NOW 250Hz 抢总线）。"""
    ports = resolve_ports_from_yaml(args.teleop_config, args.inference_config)
    port = args.port or ports["follower_port"]
    leader_port = getattr(args, "leader_port", None) or ports["leader_port"]
    baud = ports["baudrate"]
    wait_s = max(1.0, float(getattr(args, "wait_seconds", 9.0)))

    print("═" * 74)
    print(f"  平稳切换从臂 -> ESP-NOW 无线主从同步模式  |  从臂串口: {port}")
    print("═" * 74)

    # 1. 仅只读探测是否仍在 LeRobot 桥接模式（不在重启前做无效预对齐，统一在 CMD 129 复位结束后再低速对准主臂）
    in_bridge = False
    bus = NexArmMotorsBus(port=port, baudrate=baud)
    bus.connect()
    try:
        try:
            _ = bus.read_positions(retries=1)
            in_bridge = True
        except Exception:
            in_bridge = False
    finally:
        bus.disconnect()

    if in_bridge:
        print("  [1/4] 从臂当前处于 LeRobot 桥接模式 -> 通过 USB RTS 脉冲复位退出桥接...")
        _pulse_esp32_rts_reset(port, baud)
        initial_wait = min(3.5, wait_s)
        print(f"  [2/4] 等待从臂重启进入常规固件（约 5~6s，最长等待 {wait_s:.1f}s）...")
        time.sleep(initial_wait)
    else:
        print("  [1/4] 从臂当前未在桥接模式，准备直接切换 ESP-NOW 无线同步...")

    # 2. 激活 ESP-NOW：
    #    - 必须先恢复 AT32 默认加速度 (CMD 56=0)，且绝对不在 CMD 33=1 之后发 CMD 56（固件 CMD 56 未锁 servo_uart_busy，会与 250Hz ESP-NOW 撞包）
    #    - 固件 CMD 129 (exit_sync_teach_mode) 会硬编码触发 AT32 执行 arm.move(200,0,200,1000)，
    #      必须等这 1.0s 运动彻底结束后再开启同步，彻底杜绝 AT32 复位轨迹与 ESP32 250Hz ESP-NOW 抢舵机总线导致的疯狂乱动！
    print("  [3/4] 启动 ESP-NOW 并等待固件退出录教复位完成（杜绝 AT32/ESP32 抢总线）...")
    bus2 = NexArmMotorsBus(port=port, baudrate=baud)
    bus2.connect()
    try:
        if in_bridge:
            still_bridged = False
            try:
                _ = bus2.read_positions(retries=1)
                still_bridged = True
            except Exception:
                still_bridged = False
            if still_bridged:
                print("  ⚠️  检测到从臂未发生硬件复位（仍在桥接模式），请轻按一下从臂主板 BOOT/Key0 键重启后再试。")
                return 2

        deadline = time.perf_counter() + max(2.5, wait_s)
        entered = False
        rejected = False
        while True:
            reply128 = bus2._send(
                build_frame(SYSTEM_ID, CMD_SYNC_TEACH_ENTER),
                expect_reply=True,
                reply_timeout=0.35,
                expected_cmd=CMD_SYNC_TEACH_ENTER,
            )
            if reply128 is not None:
                args128 = reply128[1]
                # 固件回包 args[0]==0 表示当前模式拒绝进入同步录教
                if args128 and args128[0] == 0:
                    rejected = True
                    break
                entered = True
                break
            if time.perf_counter() >= deadline:
                break
            time.sleep(0.45)

        if rejected:
            print("  [拒绝] 从臂固件拒绝进入 CMD 128 同步态，已保持原配置未写入 espnow。")
            return 2

        if not entered:
            print("  [超时] 未收到从臂 CMD 128 应答，请确认从臂已启动完成或轻按一次从臂 BOOT/Key0 键切换。")
            return 1

        # 等待主循环完成 espnow_ctrl.begin(global_channel)
        time.sleep(0.35)

        # 在 sync_enabled=false 时先确保 AT32 运动加速度为默认 0（防止历史残留 ACC=5 拖长复位时间），严禁在 CMD 33=1 后再发
        bus2._send(build_frame(SYSTEM_ID, CMD_SET_MOVE_ACC, bytes([0])), expect_reply=False)
        time.sleep(0.03)

        # 退出 SyncTeach 录教态：固件会自动执行 arm.move(200,0,200,0,0,0,1000)
        bus2._send(
            build_frame(SYSTEM_ID, CMD_SYNC_TEACH_EXIT),
            expect_reply=True,
            reply_timeout=0.3,
            expected_cmd=CMD_SYNC_TEACH_EXIT,
        )
        # 必须等待 AT32 的 1000ms 复位运动彻底结束，再进行限速对准主臂与开启 ESP-NOW，绝不抢总线
        time.sleep(1.35)

        # 3. 若主臂 USB 在线，在开启 250Hz 无限速 ESP-NOW 前，先用固件 CMD 69 (CMD_PC_SYNC_TEACH) 以温和限速滑向主臂当前姿态
        if not getattr(args, "no_prealign", False) and leader_port:
            l_raw, _ = _read_arm_snapshot(leader_port, baud, enter_bridge=False)
            if l_raw is not None and is_pose_sane(l_raw):
                print("  [4/4] 使用限速预对齐 (CMD 69, speed=450) 平滑贴合主臂姿态后再激活 ESP-NOW...")
                payload69 = struct.pack("<6hh", *[int(v) for v in l_raw[:6]], 450)
                bus2._send(build_frame(SYSTEM_ID, CMD_PC_SYNC_TEACH, payload69), expect_reply=False)
                time.sleep(1.40)
                # 临开启前再复读一次主臂，微调贴合
                l_raw2, _ = _read_arm_snapshot(leader_port, baud, enter_bridge=False)
                if l_raw2 is not None and is_pose_sane(l_raw2):
                    payload69_2 = struct.pack("<6hh", *[int(v) for v in l_raw2[:6]], 450)
                    bus2._send(build_frame(SYSTEM_ID, CMD_PC_SYNC_TEACH, payload69_2), expect_reply=False)
                    time.sleep(0.35)
        else:
            print("  [4/4] AT32 复位已完成，激活 ESP-NOW 无线主从同步 (CMD 33=1)...")

        # 最后一步仅发 CMD 33=1 开启 ESP-NOW 同步，发送后立即释放串口不再发任何总线指令
        bus2._send(build_frame(SYSTEM_ID, CMD_ESPNOW_SYNC_CTRL, bytes([1])), expect_reply=False)
        time.sleep(0.08)

        _update_saved_sync_mode(args.config, "espnow")
        print("  ✓ 从臂已平稳切换为【ESP-NOW 无线主从同步模式】（AT32 已净空 + 平滑贴合主臂，蜂鸣器嘀嘀两声确认）！")
        return 0
    finally:
        bus2.disconnect()


def cmd_disable_sync(args: argparse.Namespace) -> int:
    """关闭从臂 ESP-NOW 无线主从同步（回到默认 WiFi AP 模式 + 保持力矩 + 重新进入 LeRobot 桥接）。"""
    ports = resolve_ports_from_yaml(args.teleop_config, args.inference_config)
    port = args.port or ports["follower_port"]
    baud = ports["baudrate"]
    method = args.method

    print("═" * 74)
    print(f"  关闭从臂 ESP-NOW 无线主从同步  |  从臂串口: {port}  |  模式: {method}")
    print("═" * 74)

    if method == "cmd33":
        print("  ⚠️  注意：固件 CMD 33=0 会顺带关闭从臂力矩，仅建议从臂平放桌面时使用！")
        bus = NexArmMotorsBus(port=port, baudrate=baud)
        bus.connect()
        try:
            bus._send(build_frame(SYSTEM_ID, CMD_ESPNOW_SYNC_CTRL, bytes([0])), expect_reply=False)
            time.sleep(0.1)
            bus.enter_lerobot_mode()
            bus.set_torque(True)
            pos = read_verified_pose(bus, warmup_discard=True)
            print(f"  ✓ 已下发 CMD 33=0 并恢复桥接与力矩，当前位置: {pos}")
            return 0
        finally:
            bus.disconnect()

    # 检查当前是否已处于 LeRobot 桥接模式
    in_bridge = False
    bus = NexArmMotorsBus(port=port, baudrate=baud)
    bus.connect()
    try:
        try:
            _ = bus.read_positions(retries=1)
            in_bridge = True
        except Exception:
            in_bridge = False

        if method == "cmd68" or (method == "auto" and not in_bridge):
            print("  [1/3] 从臂当前未在桥接模式 -> 下发 CMD 68=0 触发软重启（不掉力矩，自动恢复 WiFi AP 关闭 ESP-NOW）...")
            bus._send(build_frame(SYSTEM_ID, CMD_LEROBOT_MODE, bytes([0])), expect_reply=False)
    finally:
        bus.disconnect()

    if method == "rts" or (method == "auto" and in_bridge):
        print("  [1/3] 从臂当前已在桥接模式 -> 通过 USB 串口 RTS 脉冲触发 ESP32 硬件复位（不掉力矩，关闭 ESP-NOW）...")
        _pulse_esp32_rts_reset(port, baud)

    wait_s = max(1.0, float(args.wait_seconds))
    initial_wait = min(3.5, wait_s)
    print(f"  [2/3] 等待从臂重启并初始化 WiFi AP + BLE（最长等待 {wait_s:.1f}s，就绪即自动继续）...")
    time.sleep(initial_wait)

    print("  [3/3] 校验重启结果并重新进入纯净 LeRobot 桥接模式...")
    bus2 = NexArmMotorsBus(port=port, baudrate=baud)
    bus2.connect()
    try:
        still_bridged = False
        try:
            _ = bus2.read_positions(retries=1)
            still_bridged = True
        except Exception:
            still_bridged = False

        if still_bridged and (method == "rts" or (method == "auto" and in_bridge)):
            print("  ⚠️  检测到从臂未发生硬件复位（该串口芯片可能未连接 RTS->EN 复位脚）。")
            print("  👉 请轻按一下从臂主板上的 BOOT/Key0 键触发重启（约 5 秒后即自动关闭 ESP-NOW 回到 WiFi AP 模式）。")
            return 2

        deadline = time.perf_counter() + max(2.0, wait_s - initial_wait + 4.0)
        pos: list[int] | None = None
        attempt = 0
        while True:
            attempt += 1
            bus2.enter_lerobot_mode()
            time.sleep(0.08)
            try:
                cand = bus2.read_positions(retries=1)
                if is_pose_sane(cand):
                    pos = cand
                    break
            except Exception:
                pass
            if time.perf_counter() >= deadline:
                break
            time.sleep(0.5)

        if pos is None:
            print("  [超时] 从臂重启后仍未响应 CMD 96，请稍等 2 秒再点「读取 6 轴状态」确认。")
            return 1

        _update_saved_sync_mode(args.config, "pc")
        print(f"  ✓ 从臂已确认重启并关闭 ESP-NOW 无线主从同步（第 {attempt} 次轮询就绪）！")
        print(f"    当前位置: {pos}（力矩已保持，已处于纯净 LeRobot 桥接模式）")
        return 0
    finally:
        bus2.disconnect()


def cmd_sync_mode(args: argparse.Namespace) -> int:
    if args.mode == "espnow":
        return cmd_enable_espnow_sync(args)
    return cmd_disable_sync(args)


def cmd_torque(args: argparse.Namespace) -> int:
    """手动开启或释放从臂力矩（释放前需确认已落位或手扶托住）。"""
    ports = resolve_ports_from_yaml(args.teleop_config, args.inference_config)
    port = args.port or ports["follower_port"]
    enable = args.state == "on"

    if not enable and not args.yes:
        print("⚠️  安全提醒：释放从臂力矩前，请确认从臂已落回底座或双手已托住，防止下坠！")
        if not _confirm_motion("确认释放从臂 6 轴力矩？", False):
            return 0

    bus = NexArmMotorsBus(port=port, baudrate=ports["baudrate"])
    bus.connect()
    try:
        try:
            _ = bus.read_positions(retries=1)
        except Exception:
            bus.enter_lerobot_mode()
        bus.set_torque(enable)
        print(f"  ✓ 已{'开启（锁止）' if enable else '释放（卸力）'}从臂 ({port}) 力矩。")
        return 0
    finally:
        bus.disconnect()


def cmd_save_current_pose(args: argparse.Namespace) -> int:
    """读取从臂当前实测 6 轴位置并保存为指定命名点位（如 home / lightbox / transfer）。"""
    cfg = load_sorting_config(args.config)
    joint_limits = get_joint_limits(cfg)
    ports = resolve_ports_from_yaml(args.teleop_config, args.inference_config)
    port = args.port or ports["follower_port"]
    pose_name = args.pose

    bus = NexArmMotorsBus(port=port, baudrate=ports["baudrate"])
    bus.connect()
    try:
        try:
            raw = read_verified_pose(bus, warmup_discard=False)
        except Exception:
            bus.enter_lerobot_mode()
            raw = read_verified_pose(bus, warmup_discard=True)
        pose = clamp_follower_pose(raw, joint_limits=joint_limits)
        cfg.setdefault("poses", {})[pose_name] = pose
        save_sorting_config(cfg, args.config)
        print(f"  ✓ 已将从臂当前姿态保存为 `{pose_name}`: {pose}（写入 {args.config}）")
        return 0
    finally:
        bus.disconnect()


def cmd_read_joints(args: argparse.Namespace) -> int:
    ports = resolve_ports_from_yaml(args.teleop_config, args.inference_config)
    follower_port = args.port or ports["follower_port"]
    leader_port = args.leader_port or ports["leader_port"]
    baud = ports["baudrate"]

    leader_raw: list[int] | None = None
    leader_mapped: list[int] | None = None
    follower_pos: list[int] | None = None
    leader_status = "跳过"
    follower_status = "跳过"

    if args.target in ("both", "leader"):
        leader_raw, leader_status = _read_arm_snapshot(leader_port, baud, enter_bridge=False)
        if leader_raw is not None:
            leader_mapped = map_leader_to_follower(leader_raw)
    if args.target in ("both", "follower"):
        follower_pos, follower_status = _read_arm_snapshot(follower_port, baud, enter_bridge=True)

    if getattr(args, "json_out", False):
        payload = {
            "leader_port": leader_port,
            "follower_port": follower_port,
            "leader_status": leader_status,
            "follower_status": follower_status,
            "leader_raw": leader_raw,
            "leader_mapped": leader_mapped,
            "follower_pos": follower_pos,
            "joint_names": list(JOINT_NAMES),
        }
        print(json.dumps(payload, ensure_ascii=False))
        return 0 if (leader_raw is not None or follower_pos is not None) else 1

    print("═" * 74)
    print("  NexArm 实时关节状态只读检测（不触发任何运动）")
    print("═" * 74)
    print(f"  主臂 (Leader)   {leader_port:<6} : {leader_status}")
    print(f"  从臂 (Follower) {follower_port:<6} : {follower_status}")
    print("─" * 74)
    print(f"  {'ID':<3} {'关节名称':<15} {'主臂原始':>10} {'主臂映射值':>12} {'从臂当前值':>12} {'映射偏差':>10}")
    print("─" * 74)
    for idx, name in enumerate(JOINT_NAMES):
        l_raw = str(leader_raw[idx]) if leader_raw is not None else "-"
        l_map = str(leader_mapped[idx]) if leader_mapped is not None else "-"
        f_val = str(follower_pos[idx]) if follower_pos is not None else "-"
        if leader_mapped is not None and follower_pos is not None:
            diff = f"{leader_mapped[idx] - follower_pos[idx]:+d}"
        else:
            diff = "-"
        print(f"  {idx + 1:<3} {name:<15} {l_raw:>10} {l_map:>12} {f_val:>12} {diff:>10}")
    print("─" * 74)
    if leader_mapped is not None and follower_pos is not None:
        max_diff = max(abs(a - b) for a, b in zip(leader_mapped, follower_pos, strict=False))
        hint = "对齐良好，可直接开启遥操作" if max_diff <= 250 else "偏差较大，遥操作前建议先将主臂摆到接近从臂的姿态"
        print(f"  最大映射偏差: {max_diff} ticks  ->  {hint}")
    return 0 if (leader_raw is not None or follower_pos is not None) else 1


# ============================================================================
# CLI 参数解析
# ============================================================================


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="NexArm 快速测试、点位移动与轨迹录制/回放工具 ([T] 菜单后端)")
    parser.add_argument("--config", type=Path, default=DEFAULT_SORTING_CONFIG, help="sorting_bins.json 路径")
    parser.add_argument("--traj-dir", type=Path, default=DEFAULT_TRAJ_DIR, help="完整轨迹保存目录")
    parser.add_argument("--teleop-config", type=Path, default=DEFAULT_TELEOP_YAML, help="teleoperate.yaml 路径")
    parser.add_argument("--inference-config", type=Path, default=DEFAULT_INFERENCE_YAML, help="inference.yaml 路径")

    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_leader = sub.add_parser("test-leader", help="主臂分轴闭环自检（先 ID3 后 ID2，安全回位后自动卸力矩）")
    p_leader.add_argument("--port", default=None, help="主臂串口（默认读取 teleoperate.yaml）")
    p_leader.add_argument(
        "--profile",
        choices=("two-axis", "two_axis", "full"),
        default="full",
        help="自检模式：two-axis=仅两轴排错(ID3→ID2→回程) / full=完整自检(默认)",
    )
    p_leader.add_argument("--include-base", action="store_true", help="启用可选底座 ID1 ±90 测试（默认跳过，需先确认净空）")
    p_leader.add_argument("--amplitude", type=int, default=140, help="兼容旧参数（保留不报错）")
    p_leader.add_argument("--lift", type=int, default=260, help="兼容旧参数（保留不报错）")
    p_leader.add_argument("--smooth-demo", action="store_true", help="连续丝滑演示模式（跳过段间停顿，仅记录灰色日志）")
    p_leader.add_argument("-y", "--yes", action="store_true", help="跳过二次安全确认")

    p_follower = sub.add_parser("test-follower", help="从臂分轴闭环自检（先 ID3 后 ID2，全程保持力矩）")
    p_follower.add_argument("--port", default=None, help="从臂串口（默认读取 teleoperate.yaml）")
    p_follower.add_argument(
        "--profile",
        choices=("two-axis", "two_axis", "full"),
        default="full",
        help="自检模式：two-axis=仅两轴排错(ID3→ID2→回程) / full=完整自检(默认)",
    )
    p_follower.add_argument("--include-base", action="store_true", help="启用可选底座 ID1 ±90 测试（默认跳过，需先确认净空）")
    p_follower.add_argument("--amplitude", type=int, default=180, help="兼容旧参数（保留不报错）")
    p_follower.add_argument("--lift", type=int, default=260, help="兼容旧参数（保留不报错）")
    p_follower.add_argument("-y", "--yes", action="store_true", help="跳过二次安全确认")

    p_move = sub.add_parser("move-pose", help="单点平滑移动从臂到指定命名点位（自动限速 + 稳态校验）")
    p_move.add_argument("--pose", required=True, help="点位名称：lightbox / home / inspect / transfer")
    p_move.add_argument("--port", default=None, help="从臂串口")
    p_move.add_argument("--duration", type=float, default=0.0, help="平滑移动耗时秒数（0 表示按关节跨度自动安全限速）")
    p_move.add_argument(
        "--gripper",
        choices=("keep", "open", "target"),
        default="keep",
        help="移动时夹爪策略：keep=保持当前 / open=张开 / target=使用点位标定值",
    )
    p_move.add_argument("--via-transfer", action="store_true", help="若已标定 transfer，先途经中转高点防碰撞")
    p_move.add_argument("--fallback-inspect", action="store_true", help="若 lightbox 未标定，回退使用 inspect")
    p_move.add_argument("-y", "--yes", action="store_true", help="跳过二次安全确认")

    p_rec = sub.add_parser("record-traj", help="录制高帧率完整运动轨迹（默认 60Hz 双串口并行，手扶可达 100Hz）")
    p_rec.add_argument("--name", default="lightbox", help="轨迹名称（如 lightbox / home_to_bin1）")
    p_rec.add_argument("--mode", choices=("teleop", "follower", "leader"), default="teleop", help="录制模式")
    p_rec.add_argument("--fps", type=int, default=DEFAULT_RECORD_FPS, help="目标采样帧率（10~100Hz，默认 60Hz）")
    p_rec.add_argument("--max-seconds", type=float, default=60.0, help="最长录制秒数（默认 60s）")
    p_rec.add_argument("--no-trim", action="store_true", help="禁用头尾静止帧裁剪")
    p_rec.add_argument("--stop-file", type=Path, default=None, help="停止信号文件路径（供 GUI 按钮优雅结束录制）")
    p_rec.add_argument("--port", default=None, help="从臂串口")
    p_rec.add_argument("--leader-port", default=None, help="主臂串口")
    p_rec.add_argument("-y", "--yes", action="store_true", help="跳过确认提示（便于自动化测试）")

    p_play = sub.add_parser("play-traj", help="沿录制好的完整轨迹 100Hz 平滑插值回放（支持正向/反向原路退回）")
    p_play.add_argument("--name", default="lightbox", help="轨迹名称")
    p_play.add_argument("--reverse", action="store_true", help="反向回放（沿原路安全退回起点）")
    p_play.add_argument("--speed", type=float, default=1.0, help="回放倍速（0.2~2.0，默认 1.0，保守测试建议 0.8）")
    p_play.add_argument("--play-hz", type=int, default=DEFAULT_PLAY_HZ, help="回放平滑插值频率（30~120Hz，默认 100Hz）")
    p_play.add_argument(
        "--gripper",
        choices=("recorded", "keep", "open"),
        default="recorded",
        help="夹爪策略：recorded=按录制动作 / keep=全程保持当前 / open=到位后张开",
    )
    p_play.add_argument("--force-bridge", action="store_true", help="即使当前已在终点附近，也强制直线衔接回起点")
    p_play.add_argument("--port", default=None, help="从臂串口")
    p_play.add_argument("-y", "--yes", action="store_true", help="跳过二次安全确认")

    sub.add_parser("list-traj", help="列出所有已录制的完整轨迹")

    p_teach = sub.add_parser("teach-quick-pose", help="快速标定单个或常用单点并保存")
    p_teach.add_argument("--pose", default="lightbox", help="点位名称：lightbox / home / transfer / inspect / all")
    p_teach.add_argument("--port", default=None, help="从臂串口")
    p_teach.add_argument("--leader-port", default=None, help="主臂串口（--use-leader 时使用）")
    p_teach.add_argument("--use-leader", action="store_true", help="通过拖动主臂示教映射，不释放从臂力矩")
    p_teach.add_argument("-y", "--yes", action="store_true", help="跳过释放力矩前的确认")

    p_grip = sub.add_parser("gripper", help="单独平滑控制从臂夹爪开合")
    p_grip.add_argument("--action", choices=("open", "close", "set"), required=True, help="夹爪动作")
    p_grip.add_argument("--value", type=int, default=None, help="--action=set 时的目标值 (1195~2833)")
    p_grip.add_argument("--duration", type=float, default=0.7, help="夹爪动作时长（秒）")
    p_grip.add_argument("--port", default=None, help="从臂串口")

    p_read = sub.add_parser("read-joints", help="纯只读查看主/从臂当前 6 轴位置与映射对照")
    p_read.add_argument("--target", choices=("both", "leader", "follower"), default="both", help="读取对象")
    p_read.add_argument("--port", default=None, help="从臂串口")
    p_read.add_argument("--leader-port", default=None, help="主臂串口")
    p_read.add_argument("--json", dest="json_out", action="store_true", help="以 JSON 格式输出（供 GUI 读取）")

    p_sync = sub.add_parser("disable-sync", help="通过命令行重启从臂关闭 ESP-NOW 无线主从同步（不掉力矩）")
    p_sync.add_argument("--port", default=None, help="从臂串口")
    p_sync.add_argument("--method", choices=("auto", "cmd68", "rts", "cmd33"), default="auto", help="关闭方式（默认 auto）")
    p_sync.add_argument("--wait-seconds", type=float, default=9.0, help="等待从臂重启就绪最长秒数（默认 9.0s，就绪即提前返回）")

    p_smode = sub.add_parser("sync-mode", help="在 PC 控制模式 (off) 与 ESP-NOW 无线主从同步模式 (espnow) 之间双向切换")
    p_smode.add_argument("--mode", choices=("off", "espnow"), required=True, help="off=关闭无线同步进PC模式 / espnow=切回ESP-NOW主从同步")
    p_smode.add_argument("--port", default=None, help="从臂串口")
    p_smode.add_argument("--leader-port", default=None, help="主臂串口（切回 espnow 前用于平滑预对齐）")
    p_smode.add_argument("--no-prealign", action="store_true", help="切回 espnow 前跳过主臂预对齐")
    p_smode.add_argument("--method", choices=("auto", "cmd68", "rts", "cmd33"), default="auto", help="关闭同步方式（mode=off 时生效）")
    p_smode.add_argument("--wait-seconds", type=float, default=9.0, help="等待从臂重启就绪最长秒数（默认 9.0s）")

    p_trq = sub.add_parser("torque", help="手动开启或释放从臂力矩")
    p_trq.add_argument("--state", choices=("on", "off"), required=True, help="on=锁止力矩 / off=释放力矩")
    p_trq.add_argument("--port", default=None, help="从臂串口")
    p_trq.add_argument("-y", "--yes", action="store_true", help="跳过二次安全确认")

    p_save = sub.add_parser("save-current-pose", help="将从臂当前实测姿态保存为指定命名点位（如 home）")
    p_save.add_argument("--pose", default="home", help="点位名称：home / lightbox / inspect / transfer")
    p_save.add_argument("--port", default=None, help="从臂串口")

    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    args = build_parser().parse_args(argv)
    if args.subcommand == "test-leader":
        return cmd_test_leader(args)
    if args.subcommand == "test-follower":
        return cmd_test_follower(args)
    if args.subcommand == "move-pose":
        return cmd_move_pose(args)
    if args.subcommand == "record-traj":
        return cmd_record_traj(args)
    if args.subcommand == "play-traj":
        return cmd_play_traj(args)
    if args.subcommand == "list-traj":
        return cmd_list_traj(args)
    if args.subcommand == "teach-quick-pose":
        return cmd_teach_quick_pose(args)
    if args.subcommand == "gripper":
        return cmd_gripper(args)
    if args.subcommand == "read-joints":
        return cmd_read_joints(args)
    if args.subcommand == "disable-sync":
        return cmd_disable_sync(args)
    if args.subcommand == "sync-mode":
        return cmd_sync_mode(args)
    if args.subcommand == "torque":
        return cmd_torque(args)
    if args.subcommand == "save-current-pose":
        return cmd_save_current_pose(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
