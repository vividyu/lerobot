#!/usr/bin/env python3
"""NexArm × gem-ai 后端联动玉石分拣调度器。

实现「gem-ai 后端 `/api/predict_image` 视觉判类 + LeRobot ACT 通用抓取 + 平滑插值分框投放 + 大屏统计回传」闭环。

子命令：
    check-backend   探测 gem-ai 后端 /health 与 /api/sorting/bins
    classify-once   从指定摄像头抓拍一帧（支持 ROI 裁剪）并调用 /api/predict_image 判类
    teach-poses     交互式示教 home / inspect / transfer 与 6 个料筐的投放关节位并保存到 sorting_bins.json
    test-bin        空载平滑运动测试单个料筐的投放与复位动作
    run             启动完整闭环（home -> ACT 抓取抬起 -> 后端判类 -> 平滑分框投放 -> 回传 /api/sorting 统计）
"""

from __future__ import annotations

import argparse
import json
import math
import time
import uuid
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests
import yaml

from lerobot.motors.nexarm.nexarm import (
    JOINT_COUNT,
    JOINT_NAMES,
    POSITION_MAX,
    POSITION_MIN,
    NexArmMotorsBus,
    map_leader_to_follower,
)

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
DEFAULT_SORTING_CONFIG = SCRIPT_DIR / "sorting_bins.json"
DEFAULT_INFERENCE_YAML = SCRIPT_DIR / "inference.yaml"
DEFAULT_TELEOP_YAML = SCRIPT_DIR / "teleoperate.yaml"
OUTPUT_SNAPSHOT_DIR = REPO_ROOT / "outputs" / "jade_sorting"

GRIPPER_MIN = 1195
GRIPPER_MAX = 2833


# ============================================================================
# 配置读写与通用纯函数（便于单元测试）
# ============================================================================


def default_sorting_config() -> dict[str, Any]:
    return {
        "backend_url": "http://127.0.0.1:8000",
        "confidence_threshold": 0.5,
        "classify_camera": "wrist",
        "classify_mode": "after",
        "classify_roi": None,
        "pick_seconds": 8.0,
        "open_gripper": 1550,
        "max_relative_target": 200.0,
        "report_sorting": True,
        "poses": {"home": None, "lightbox": None, "inspect": None, "transfer": None},
        "bins": {
            "DongLingYu": {"number": "01", "label": "东陵玉", "keywords": ["东陵玉", "donglingyu", "aventurine"], "drop_pose": None},
            "HetianYu": {"number": "02", "label": "和田玉", "keywords": ["和田玉", "hetianyu", "nephrite", "white jade"], "drop_pose": None},
            "Jade": {"number": "03", "label": "翡翠", "keywords": ["翡翠", "jade", "jadeite"], "drop_pose": None},
            "Carnelian": {"number": "04", "label": "红玉髓", "keywords": ["红玉髓", "carnelian", "red agate"], "drop_pose": None},
            "JinSiYu": {"number": "05", "label": "金丝玉", "keywords": ["金丝玉", "jinsiyu", "golden silk"], "drop_pose": None},
            "review": {"number": "06", "label": "待人工判读", "keywords": ["review", "待人工判读", "unknown"], "drop_pose": None},
        },
    }


def load_sorting_config(path: Path = DEFAULT_SORTING_CONFIG) -> dict[str, Any]:
    cfg = default_sorting_config()
    if not path.is_file():
        return cfg
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        # 保留 raw 中的全部扩展字段（如 joint_limits、sync_mode 等），避免示教保存覆盖丢失
        merged_top = {**cfg, **raw}
        poses = {**cfg["poses"]}
        if isinstance(raw.get("poses"), dict):
            poses.update(raw["poses"])
        merged_top["poses"] = poses
        bins = {k: dict(v) for k, v in cfg["bins"].items()}
        if isinstance(raw.get("bins"), dict):
            for bin_id, meta in raw["bins"].items():
                if isinstance(meta, dict):
                    base = bins.get(bin_id, {})
                    bins[bin_id] = {**base, **meta}
        merged_top["bins"] = bins
        return merged_top
    return cfg


def save_sorting_config(cfg: dict[str, Any], path: Path = DEFAULT_SORTING_CONFIG) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def parse_roi(roi_spec: str | list[int] | tuple[int, int, int, int] | None) -> tuple[int, int, int, int] | None:
    if roi_spec is None:
        return None
    if isinstance(roi_spec, str):
        text = roi_spec.strip()
        if not text or text.lower() in ("none", "null", "off", "0"):
            return None
        parts = [int(p.strip()) for p in text.split(",")]
    else:
        parts = [int(p) for p in roi_spec]
    if len(parts) != 4:
        raise ValueError("ROI must have 4 integers: x,y,w,h")
    x, y, w, h = parts
    if w <= 0 or h <= 0:
        raise ValueError("ROI width and height must be positive")
    return (max(0, x), max(0, y), w, h)


def crop_roi(frame: np.ndarray, roi: tuple[int, int, int, int] | None) -> np.ndarray:
    if roi is None:
        return frame
    h_img, w_img = frame.shape[:2]
    x, y, w, h = roi
    x0 = min(max(0, x), max(0, w_img - 1))
    y0 = min(max(0, y), max(0, h_img - 1))
    x1 = min(w_img, x0 + w)
    y1 = min(h_img, y0 + h)
    if x1 <= x0 or y1 <= y0:
        return frame
    return frame[y0:y1, x0:x1]


def clamp_pose(pose: list[int | float]) -> list[int]:
    if len(pose) != JOINT_COUNT:
        raise ValueError(f"Expected {JOINT_COUNT} joint values, got {len(pose)}")
    vals: list[int] = []
    for idx, v in enumerate(pose):
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"Non-finite joint value at index {idx}: {v}")
        vals.append(max(POSITION_MIN, min(POSITION_MAX, int(round(fv)))))
    vals[5] = max(GRIPPER_MIN, min(GRIPPER_MAX, vals[5]))
    return vals


def interpolate_poses(
    start: list[int | float],
    target: list[int | float],
    steps: int,
) -> list[list[int]]:
    """Generate cosine ease-in-out trajectory waypoints from start to target."""
    count = max(1, int(steps))
    waypoints: list[list[int]] = []
    for i in range(1, count + 1):
        alpha = 0.5 - 0.5 * math.cos(math.pi * i / count)
        raw = [float(start[j]) + (float(target[j]) - float(start[j])) * alpha for j in range(JOINT_COUNT)]
        waypoints.append(clamp_pose(raw))
    return waypoints


def resolve_target_bin(
    class_name: str,
    confidence: float,
    cfg: dict[str, Any],
) -> tuple[str, dict[str, Any], str]:
    """Map `/api/predict_image` classification output to a configured sorting bin.

    Returns (bin_id, bin_meta, reason).
    """
    bins: dict[str, dict[str, Any]] = cfg.get("bins") or {}
    fallback_id = "review" if "review" in bins else next(iter(bins), "review")
    fallback_meta = bins.get(fallback_id, {"number": "06", "label": "待人工判读", "drop_pose": None})

    threshold = float(cfg.get("confidence_threshold", 0.5))
    if confidence < threshold:
        return fallback_id, fallback_meta, f"置信度 {confidence:.1%} < 阈值 {threshold:.0%}，转入待人工判读"

    needle = (class_name or "").strip().lower()
    if not needle:
        return fallback_id, fallback_meta, "分类名称为空，转入待人工判读"

    # 1. Exact ID or label match first
    for bin_id, meta in bins.items():
        if bin_id == fallback_id:
            continue
        if needle == bin_id.lower() or needle == str(meta.get("label", "")).strip().lower():
            return bin_id, meta, f"精确匹配 {meta.get('label', bin_id)}"

    # 2. Keyword match (longest keyword wins to avoid 'jade' shadowing 'white jade')
    best_match: tuple[int, str, dict[str, Any], str] | None = None
    for bin_id, meta in bins.items():
        if bin_id == fallback_id:
            continue
        for kw in meta.get("keywords") or ():
            kw_norm = str(kw).strip().lower()
            if kw_norm and (kw_norm in needle or needle in kw_norm):
                score = len(kw_norm)
                if best_match is None or score > best_match[0]:
                    best_match = (score, bin_id, meta, f"关键词 `{kw}` 匹配 {meta.get('label', bin_id)}")
    if best_match is not None:
        return best_match[1], best_match[2], best_match[3]

    return fallback_id, fallback_meta, f"类别 `{class_name}` 未配置专属料筐，转入待人工判读"


def resolve_hardware_from_yaml(yaml_path: Path) -> dict[str, Any]:
    """Extract follower port, leader port, baudrate, and camera indices from NexArm YAML."""
    info: dict[str, Any] = {
        "follower_port": "",
        "leader_port": "",
        "baudrate": 1_000_000,
        "cameras": {"front": 1, "wrist": 2},
        "camera_specs": {},
        "fps": 30,
        "task": "pick up the jade stone",
    }
    if not yaml_path.is_file():
        return info
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    robot = data.get("robot") or {}
    teleop = data.get("teleop") or {}
    if robot.get("port"):
        info["follower_port"] = str(robot["port"])
    if robot.get("baudrate"):
        info["baudrate"] = int(robot["baudrate"])
    if teleop.get("port"):
        info["leader_port"] = str(teleop["port"])
    if isinstance(robot.get("cameras"), dict):
        cams = {}
        for cname, cspec in robot["cameras"].items():
            if isinstance(cspec, dict) and "index_or_path" in cspec:
                cams[cname] = cspec["index_or_path"]
                info["camera_specs"][cname] = cspec
        if cams:
            info["cameras"] = cams
    if data.get("fps"):
        info["fps"] = int(data["fps"])
    if data.get("task"):
        info["task"] = str(data["task"])
    return info


# ============================================================================
# gem-ai 后端 HTTP 通信
# ============================================================================


def _no_proxy_session() -> requests.Session:
    session = requests.Session()
    session.trust_env = False
    return session


def check_backend_health(backend_url: str, timeout: float = 4.0) -> dict[str, Any]:
    base = backend_url.rstrip("/")
    sess = _no_proxy_session()
    health_resp = sess.get(f"{base}/health", timeout=timeout)
    health_resp.raise_for_status()
    health = health_resp.json()
    bins_data: list[dict[str, Any]] = []
    try:
        bins_resp = sess.get(f"{base}/api/sorting/bins", timeout=timeout)
        if bins_resp.ok:
            bins_data = bins_resp.json()
    except Exception:
        pass
    return {"health": health, "bins": bins_data}


def classify_image_bytes(
    backend_url: str,
    jpeg_bytes: bytes,
    timeout: float = 15.0,
) -> dict[str, Any]:
    base = backend_url.rstrip("/")
    sess = _no_proxy_session()
    t0 = time.perf_counter()
    resp = sess.post(
        f"{base}/api/predict_image",
        files={"file": ("jade_capture.jpg", jpeg_bytes, "image/jpeg")},
        timeout=timeout,
    )
    elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
    resp.raise_for_status()
    payload = resp.json()
    payload["inspection_ms"] = elapsed_ms
    return payload


def report_sorting_completion(
    backend_url: str,
    bin_id: str,
    confidence: float,
    inspection_ms: int,
    length_mm: int | None = None,
    timeout: float = 5.0,
) -> dict[str, Any]:
    base = backend_url.rstrip("/")
    sess = _no_proxy_session()
    task_id = f"NEXARM-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    body: dict[str, Any] = {
        "bin_id": bin_id,
        "confidence": round(float(confidence), 4),
        "inspection_ms": int(inspection_ms),
    }
    if length_mm is not None:
        body["length_mm"] = int(length_mm)
    resp = sess.post(f"{base}/api/sorting/tasks/{task_id}/complete", json=body, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


# ============================================================================
# 摄像头抓拍与机械臂平滑运动
# ============================================================================


def capture_camera_frame(
    camera_index: int | str, width: int = 640, height: int = 480, *, verify: Callable[[], None] | None = None,
) -> np.ndarray:
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW) if isinstance(camera_index, int) else cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"无法打开摄像头: {camera_index}")
    try:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if verify:
            cap.set(cv2.CAP_PROP_FPS, 15)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            verify()
        frame = None
        for _ in range(12):
            ok, img = cap.read()
            if ok and img is not None:
                frame = img
            time.sleep(0.03)
        if verify:
            verify()
            if not ok or img is None or not img.size or img.max() <= 5:
                raise RuntimeError("摄像头画面已中断或全黑，本次未判类")
        if frame is None:
            raise RuntimeError(f"摄像头 {camera_index} 读取画面失败")
        return frame
    finally:
        cap.release()


def _frame_source(
    args: argparse.Namespace, hw: dict[str, Any], role: str, target: int | str,
) -> Callable[[], np.ndarray]:
    """Standalone CLI keeps its numeric target. Studio rechecks the role on every capture."""
    if not getattr(args, "studio_camera_file", None):
        return lambda: capture_camera_frame(target)

    from studio.backend.camera_identity import CameraIdentity

    pair = {
        name: int(i)
        for name, i in hw["cameras"].items()
        if name in ("front", "wrist") and str(i).isdigit()
    }
    if role not in pair or role not in hw["camera_specs"]:
        raise RuntimeError("未配置该摄像头，请在工控台核对设备")
    identity = CameraIdentity(
        args.studio_camera_file, preferred_usb={"front": args.studio_front_usb, "wrist": args.studio_wrist_usb},
    )

    def capture() -> np.ndarray:
        index = identity.resolve(role, pair)
        frame = capture_camera_frame(index, verify=lambda: identity.verify(role, pair, index))
        print(f"已核对摄像头来源 · 当前编号 {index} · {identity.label(role)}")
        return frame

    return capture


def encode_jpeg_bgr(frame_bgr: np.ndarray, quality: int = 92) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("JPEG 编码失败")
    return bytes(buf)


def move_smooth(
    bus: NexArmMotorsBus,
    start: list[int | float],
    target: list[int | float],
    duration_s: float = 1.2,
    hz: int = 30,
) -> list[int]:
    steps = max(1, int(round(duration_s * hz)))
    waypoints = interpolate_poses(start, target, steps)
    dt = duration_s / steps
    for wp in waypoints:
        t0 = time.perf_counter()
        bus.write_positions(wp)
        rem = dt - (time.perf_counter() - t0)
        if rem > 0:
            time.sleep(rem)
    return waypoints[-1]


def safe_read_follower_pose(bus: NexArmMotorsBus) -> list[int]:
    """Read current follower pose after discarding any stale buffered frame."""
    pos = bus.read_positions()
    if any(v >= 4094 or v <= 1 for v in pos):
        time.sleep(0.08)
        pos = bus.read_positions()
    return pos


# ============================================================================
# 子命令实现
# ============================================================================


def cmd_check_backend(args: argparse.Namespace) -> int:
    cfg = load_sorting_config(args.config)
    url = args.backend_url or cfg["backend_url"]
    print(f"正在检测 gem-ai 后端：{url} ...")
    try:
        res = check_backend_health(url)
    except Exception as exc:
        print(f"[失败] 无法连接后端 {url}: {exc}")
        print("提示：请先在项目根目录运行 `python run.py -e gem-ai` 启动后端（端口 8000）。")
        return 1

    health = res["health"]
    loaded = bool((health.get("models_loaded") or {}).get("classification"))
    print(f"  后端状态     : {health.get('status')}")
    print(f"  分类模型就绪 : {'已加载 (' + str(health.get('device')) + ')' if loaded else '待命/未加载（首次调用 /api/predict_image 时将触发加载）'}")
    if health.get("model_errors"):
        print(f"  模型异常     : {health['model_errors']}")
    bins = res["bins"]
    if bins:
        summary = ", ".join(f"{b['number']}:{b['label']}({b['id']})" for b in bins)
        print(f"  分拣筐列表   : {summary}")
    return 0


def cmd_classify_once(args: argparse.Namespace) -> int:
    cfg = load_sorting_config(args.config)
    hw = resolve_hardware_from_yaml(args.inference_config)
    url = args.backend_url or cfg["backend_url"]
    cam_choice = args.camera or cfg.get("classify_camera", "wrist")
    cam_idx: int | str
    if str(cam_choice).isdigit():
        cam_idx = int(cam_choice)
    else:
        cam_idx = hw["cameras"].get(cam_choice, 2 if cam_choice == "wrist" else 1)

    roi = parse_roi(args.roi if args.roi is not None else cfg.get("classify_roi"))
    print(f"正在从摄像头 `{cam_choice}` (配置编号={cam_idx}) 抓拍图像 (ROI={roi or '全图'})...")
    frame = _frame_source(args, hw, cam_choice, cam_idx)()
    cropped = crop_roi(frame, roi)

    OUTPUT_SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    snap_path = OUTPUT_SNAPSHOT_DIR / "last_classify.jpg"
    cv2.imwrite(str(snap_path), cropped)
    jpeg = encode_jpeg_bgr(cropped)

    print(f"正在请求 {url.rstrip('/')}/api/predict_image ...")
    result = classify_image_bytes(url, jpeg)
    cls = result["classification"]
    top1_name = cls["top1_class_name"]
    top1_conf = float(cls["top1_confidence"])
    ms = result["inspection_ms"]

    if args.confidence_threshold is not None:
        cfg["confidence_threshold"] = args.confidence_threshold
    bin_id, bin_meta, reason = resolve_target_bin(top1_name, top1_conf, cfg)

    print("\n=== 后端玉石鉴定结果 ===")
    print(f"  模型名称   : {result.get('model_name')} ({result.get('dataset')})")
    print(f"  Top-1 类别 : {top1_name}  |  置信度: {top1_conf:.2%}  |  耗时: {ms} ms")
    top5 = ", ".join(f"{n}({c:.1%})" for n, c in zip(cls.get("top5_classes", []), cls.get("top5_confidences", []), strict=False))
    print(f"  Top-5 详情 : {top5}")
    print(f"  目标料筐   : [{bin_meta.get('number', '??')}] {bin_meta.get('label', bin_id)} ({bin_id})")
    print(f"  决策依据   : {reason}")
    print(f"  抓拍图保存 : {snap_path}")
    return 0


def cmd_teach_poses(args: argparse.Namespace) -> int:
    cfg = load_sorting_config(args.config)
    hw = resolve_hardware_from_yaml(args.teleop_config)
    follower_port = args.port or hw["follower_port"]
    leader_port = args.leader_port or hw["leader_port"]
    use_leader = bool(args.use_leader)

    print("═" * 72)
    print("  NexArm 料筐与安全中转点位示教向导")
    print("═" * 72)
    print(f"  配置文件 : {args.config}")
    if use_leader:
        print(f"  示教方式 : 读取主臂 ({leader_port}) 并自动映射到从臂空间（从臂无需掉力矩）")
    else:
        print(f"  示教方式 : 释放从臂 ({follower_port}) 力矩，人工手扶摆到目标位后按回车记录")
        print("  ⚠️  安全提醒：释放从臂力矩前请先用手托住机械臂，防止突然下坠！")
        ans = input("\n请先用手托住从臂，确认释放力矩进入示教模式？[y/N]: ").strip().lower()
        if ans not in ("y", "yes"):
            print("已取消示教。")
            return 0

    bus = NexArmMotorsBus(port=leader_port if use_leader else follower_port, baudrate=hw["baudrate"])
    bus.connect()
    try:
        if not use_leader:
            bus.enter_lerobot_mode()
        bus.set_torque(False)

        def read_current() -> list[int]:
            raw = bus.read_positions()
            return map_leader_to_follower(raw) if use_leader else raw

        targets: list[tuple[str, str, list[int] | None]] = [
            ("poses.home", "初始待命位 (home，机械臂高位居中、不挡镜头)", cfg["poses"].get("home")),
            ("poses.lightbox", "灯箱位 (lightbox，从臂伸入/对准灯箱的常用位置，跳过输 s)", cfg["poses"].get("lightbox")),
            ("poses.inspect", "可选：定光/腕部识别悬停位 (inspect，直接跳过请输 s)", cfg["poses"].get("inspect")),
            ("poses.transfer", "抓起后安全中转高点 (transfer，高于所有料框边缘)", cfg["poses"].get("transfer")),
        ]
        for bin_id, meta in cfg["bins"].items():
            targets.append(
                (
                    f"bins.{bin_id}",
                    f"料筐 [{meta.get('number', '??')}] {meta.get('label', bin_id)} ({bin_id}) 上方投放位",
                    meta.get("drop_pose"),
                )
            )

        print("\n操作说明：摆好姿态后直接按 [回车] 采集当前 6 轴位置；输入 [s] 跳过保留原值；输入 [q] 提前保存退出。\n")
        for key, desc, existing in targets:
            hint = f"当前已存: {existing}" if existing else "尚未标定"
            action = input(f"▶ {desc}\n  ({hint}) [回车记录 / s跳过 / q退出]: ").strip().lower()
            if action == "q":
                break
            if action == "s":
                continue
            pose = clamp_pose(read_current())
            print(f"  ✓ 已记录 {key}: {pose}")
            if key.startswith("poses."):
                cfg["poses"][key.split(".", 1)[1]] = pose
            else:
                cfg["bins"][key.split(".", 1)[1]]["drop_pose"] = pose

        open_raw = input(
            f"\n松爪放石时的夹爪位置 open_gripper (范围 {GRIPPER_MIN}~{GRIPPER_MAX}，当前 {cfg.get('open_gripper', 1550)}，回车保留): "
        ).strip()
        if open_raw.isdigit():
            cfg["open_gripper"] = max(GRIPPER_MIN, min(GRIPPER_MAX, int(open_raw)))

        save_sorting_config(cfg, args.config)
        print(f"\n已保存全部点位到: {args.config}")
    finally:
        if not use_leader:
            try:
                bus.set_torque(True)
                bus.exit_lerobot_mode()
            except Exception:
                pass
        bus.disconnect()
    return 0


def cmd_test_bin(args: argparse.Namespace) -> int:
    cfg = load_sorting_config(args.config)
    hw = resolve_hardware_from_yaml(args.inference_config)
    bin_id = args.bin
    bin_meta = (cfg.get("bins") or {}).get(bin_id)
    if not bin_meta:
        print(f"[错误] 未知料筐 ID: {bin_id}，可选: {', '.join(cfg['bins'].keys())}")
        return 1

    drop_pose = bin_meta.get("drop_pose")
    if not drop_pose:
        print(f"[错误] 料筐 {bin_id} ({bin_meta.get('label')}) 尚未标定 drop_pose，请先运行 teach-poses。")
        return 1

    transfer_pose = (cfg.get("poses") or {}).get("transfer")
    home_pose = (cfg.get("poses") or {}).get("home")
    open_grip = int(cfg.get("open_gripper", 1550))
    port = args.port or hw["follower_port"]

    print(f"即将对料筐 [{bin_meta.get('number')}] {bin_meta.get('label')} ({bin_id}) 执行空载平滑投放测试（端口 {port}）：")
    if transfer_pose:
        print(f"  1) 移至中转位 transfer : {transfer_pose}")
    print(f"  2) 移至投放位 drop_pose: {drop_pose}")
    print(f"  3) 张开夹爪到          : {open_grip}")
    if home_pose:
        print(f"  4) 平滑返回待命位 home : {home_pose}")

    if not args.yes:
        ans = input("\n请确认桌面无障碍物且 12V 电源已接通，继续执行？[y/N]: ").strip().lower()
        if ans not in ("y", "yes"):
            print("已取消。")
            return 0

    bus = NexArmMotorsBus(port=port, baudrate=hw["baudrate"])
    bus.connect()
    try:
        bus.enter_lerobot_mode()
        bus.set_torque(True)
        _ = bus.read_positions()
        cur = safe_read_follower_pose(bus)
        print(f"当前姿态: {cur}")

        if transfer_pose:
            t_pose = list(transfer_pose)
            t_pose[5] = cur[5]
            cur = move_smooth(bus, cur, t_pose, duration_s=1.2)
        d_pose = list(drop_pose)
        d_pose[5] = cur[5]
        cur = move_smooth(bus, cur, d_pose, duration_s=1.2)
        open_pose = list(cur)
        open_pose[5] = open_grip
        cur = move_smooth(bus, cur, open_pose, duration_s=0.6)
        time.sleep(0.3)
        if transfer_pose:
            t_back = list(transfer_pose)
            t_back[5] = open_grip
            cur = move_smooth(bus, cur, t_back, duration_s=1.0)
        if home_pose:
            h_pose = list(home_pose)
            h_pose[5] = open_grip
            cur = move_smooth(bus, cur, h_pose, duration_s=1.2)
        print(f"测试完成，最终姿态: {safe_read_follower_pose(bus)}")
    finally:
        bus.exit_lerobot_mode()
        bus.disconnect()
    return 0


def _load_act_policy_and_processors(policy_path: str, device_str: str, n_action_steps: int | None):
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    policy_cfg = PreTrainedConfig.from_pretrained(policy_path)
    policy_cfg.pretrained_path = policy_path
    policy_cfg.device = device_str
    if n_action_steps is not None and hasattr(policy_cfg, "n_action_steps"):
        policy_cfg.n_action_steps = n_action_steps

    policy_cls = get_policy_class(policy_cfg.type)
    policy = policy_cls.from_pretrained(policy_path, config=policy_cfg)
    policy = policy.to(device_str)
    policy.eval()

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy_cfg,
        pretrained_path=policy_path,
        preprocessor_overrides={"device_processor": {"device": device_str}},
    )
    return policy, policy_cfg, preprocessor, postprocessor, torch.device(device_str)


def _run_act_pick_phase(
    robot: Any,
    policy: Any,
    policy_cfg: Any,
    preprocessor: Any,
    postprocessor: Any,
    device: Any,
    task: str,
    duration_s: float,
    fps: int,
) -> dict[str, Any]:
    from lerobot.common.control_utils import predict_action
    from lerobot.utils.constants import OBS_STR
    from lerobot.utils.feature_utils import build_dataset_frame, hw_to_dataset_features

    hw_features = hw_to_dataset_features(robot.observation_features, OBS_STR)
    policy.reset()
    use_amp = bool(getattr(policy_cfg, "use_amp", False))
    dt = 1.0 / max(1, fps)
    end_t = time.perf_counter() + duration_s
    last_obs: dict[str, Any] = {}
    steps = 0

    while time.perf_counter() < end_t:
        t0 = time.perf_counter()
        obs = robot.get_observation()
        last_obs = obs
        obs_frame = build_dataset_frame(hw_features, obs, prefix=OBS_STR)
        action_tensor = predict_action(
            obs_frame,
            policy,
            device,
            preprocessor,
            postprocessor,
            use_amp=use_amp,
            task=task,
            robot_type=robot.robot_type,
        )
        act_vals = action_tensor.squeeze(0).tolist()
        action_dict = {f"{name}.pos": float(act_vals[i]) for i, name in enumerate(JOINT_NAMES)}
        robot.send_action(action_dict)
        steps += 1
        rem = dt - (time.perf_counter() - t0)
        if rem > 0:
            time.sleep(rem)

    print(f"  ACT 抓取阶段完成：执行 {steps} 步 ({duration_s:.1f}s)")
    return last_obs


def _classify_from_obs_or_camera(
    obs: dict[str, Any],
    cam_name: str,
    roi: tuple[int, int, int, int] | None,
    backend_url: str,
    cfg: dict[str, Any],
) -> tuple[str, dict[str, Any], str, float, int, str]:
    frame_rgb = obs.get(cam_name)
    if frame_rgb is None:
        raise RuntimeError(f"当前观测中未包含摄像头 `{cam_name}`，可用摄像头: {[k for k in obs if not k.endswith('.pos')]}")
    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    cropped = crop_roi(frame_bgr, roi)
    OUTPUT_SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUTPUT_SNAPSHOT_DIR / "last_classify.jpg"), cropped)
    jpeg = encode_jpeg_bgr(cropped)
    res = classify_image_bytes(backend_url, jpeg)
    cls = res["classification"]
    top1_name = str(cls["top1_class_name"])
    top1_conf = float(cls["top1_confidence"])
    ms = int(res["inspection_ms"])
    bin_id, bin_meta, reason = resolve_target_bin(top1_name, top1_conf, cfg)
    return bin_id, bin_meta, top1_name, top1_conf, ms, reason


def _run_vision_only_loop(
    args: argparse.Namespace,
    cfg: dict[str, Any],
    hw: dict[str, Any],
    backend_url: str,
    classify_camera: str,
    roi: tuple[int, int, int, int] | None,
) -> int:
    """纯视觉演练模式：严禁打开机械臂串口、严禁加载策略运动、严禁写入分拣台账。"""
    cam_target: int | str
    if classify_camera in hw["cameras"]:
        cam_target = hw["cameras"][classify_camera]
    elif str(classify_camera).isdigit():
        cam_target = int(classify_camera)
    else:
        raise ValueError(f"未找到摄像头 `{classify_camera}`，可用摄像头: {list(hw['cameras'].keys())}")

    print(f"[纯视觉演练模式] 不连接机械臂、不加载 ACT 策略、不上报分拣台账（摄像头 {classify_camera} 配置编号 {cam_target}）")
    capture = _frame_source(args, hw, classify_camera, cam_target)
    cycle = 0
    while True:
        cycle += 1
        if not args.once:
            print(f"\n{'─' * 64}\n[视觉演练] 第 {cycle} 轮准备就绪，请放置待测玉石。")
            ans = input("按 [回车] 抓拍判类，输入 [q] 退出: ").strip().lower()
            if ans == "q":
                break
        try:
            frame_bgr = capture()
        except (RuntimeError, cv2.error) as exc:
            if args.once or not getattr(args, "studio_camera_file", None):
                raise
            print(f"[视觉演练] {exc}，请检查摄像头后重新抓拍。")
            continue
        cropped = crop_roi(frame_bgr, roi)
        OUTPUT_SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(OUTPUT_SNAPSHOT_DIR / "last_classify.jpg"), cropped)
        jpeg = encode_jpeg_bgr(cropped)
        res = classify_image_bytes(backend_url, jpeg)
        cls = res["classification"]
        top1_name = str(cls["top1_class_name"])
        top1_conf = float(cls["top1_confidence"])
        ms = int(res["inspection_ms"])
        bin_id, bin_meta, reason = resolve_target_bin(top1_name, top1_conf, cfg)
        print(
            f"  [视觉演练] 鉴定结果: {top1_name} ({top1_conf:.1%}, {ms}ms) -> "
            f"目标料筐 [{bin_meta.get('number')}] {bin_meta.get('label')} ({bin_id}, {reason}) | 未移动机械臂，未写入台账。"
        )
        if args.once:
            break
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    cfg = load_sorting_config(args.config)
    hw = resolve_hardware_from_yaml(args.inference_config)
    backend_url = args.backend_url or cfg["backend_url"]
    classify_mode = args.classify_mode or cfg.get("classify_mode", "after")
    classify_camera = args.classify_camera or cfg.get("classify_camera", "wrist")
    roi = parse_roi(args.roi if args.roi is not None else cfg.get("classify_roi"))
    pick_seconds = float(args.pick_seconds if args.pick_seconds is not None else cfg.get("pick_seconds", 8.0))
    open_grip = int(cfg.get("open_gripper", 1550))
    report_enabled = bool(args.report_sorting if args.report_sorting is not None else cfg.get("report_sorting", True))
    max_rel = cfg.get("max_relative_target", 200.0) if args.max_relative_target is None else args.max_relative_target
    if max_rel is not None and float(max_rel) <= 0:
        max_rel = None

    # 1. Preflight backend check
    print(f"[自检 1/3] 探测 gem-ai 后端: {backend_url}")
    health_res = check_backend_health(backend_url)
    print(f"  后端状态: {health_res['health'].get('status')} | 分类模型加载: {health_res['health'].get('models_loaded')}")

    # A1: 纯视觉演练直接分流，绝不构造机械臂、绝不打开串口、绝不加载策略、绝不上报台账
    if getattr(args, "vision_only", False):
        return _run_vision_only_loop(args, cfg, hw, backend_url, classify_camera, roi)

    if not args.policy_path:
        print("[错误] 完整抓取分拣模式必须提供 --policy-path（若只需纯视觉测试，请改用 --vision-only）。")
        return 1

    import torch
    from lerobot.cameras.opencv import OpenCVCameraConfig
    from lerobot.common.control_utils import predict_action  # noqa: F401 - preflight import
    from lerobot.robots.nexarm_follower import NexArmFollower, NexArmFollowerConfig
    from lerobot.utils.feature_utils import build_dataset_frame, hw_to_dataset_features  # noqa: F401 - preflight import

    # 2. Check at least one calibrated bin
    calibrated_bins = [k for k, v in (cfg.get("bins") or {}).items() if v.get("drop_pose")]
    if not calibrated_bins and not args.dry_run:
        print(f"[错误] {args.config} 中尚未标定任何料筐投放位，请先执行 teach-poses 示教点位。")
        return 1
    print(f"[自检 2/3] 已标定料筐 ({len(calibrated_bins)} 个): {', '.join(calibrated_bins) or '无 (dry-run 抓取演练)'}")

    # 3. Load ACT policy
    device_str = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[自检 3/3] 加载 ACT 通用抓取策略: {args.policy_path} (device={device_str})...")
    policy, policy_cfg, preprocessor, postprocessor, device = _load_act_policy_and_processors(
        args.policy_path, device_str, args.n_action_steps
    )
    print("  ✓ 策略加载完成。")

    # 4. Connect Follower + Cameras
    cam_cfgs: dict[str, OpenCVCameraConfig] = {}
    for cname, idx in hw["cameras"].items():
        spec = hw["camera_specs"].get(cname) or {}
        cam_cfgs[cname] = OpenCVCameraConfig(
            index_or_path=idx,
            width=int(spec.get("width", 640)),
            height=int(spec.get("height", 480)),
            fps=int(spec.get("fps", hw["fps"])),
        )
    robot = NexArmFollower(
        NexArmFollowerConfig(
            port=args.port or hw["follower_port"],
            baudrate=hw["baudrate"],
            cameras=cam_cfgs,
            disable_torque_on_disconnect=False,
            max_relative_target=max_rel,
        )
    )

    poses = cfg.get("poses") or {}
    home_pose = poses.get("home")
    inspect_pose = poses.get("inspect") or poses.get("lightbox")
    transfer_pose = poses.get("transfer")
    task = args.task or hw["task"]

    try:
        robot.connect(calibrate=False)
        cycle = 0
        while True:
            cycle += 1
            print(f"\n{'─' * 64}\n第 {cycle} 轮玉石分拣准备就绪。请将玉石放入取料区。")
            ans = input("按 [回车] 开始本轮分拣，输入 [q] 安全退出: ").strip().lower()
            if ans == "q":
                break

            cur = safe_read_follower_pose(robot.bus)
            if home_pose:
                h_open = list(home_pose)
                h_open[5] = open_grip
                print("  [1/5] 移至待命位 home...")
                cur = move_smooth(robot.bus, cur, h_open, duration_s=1.0)

            bin_id, bin_meta, top1_name, top1_conf, ms, reason = ("review", cfg["bins"]["review"], "unknown", 0.0, 0, "")

            if classify_mode == "before":
                if inspect_pose:
                    i_open = list(inspect_pose)
                    i_open[5] = open_grip
                    cur = move_smooth(robot.bus, cur, i_open, duration_s=1.0)
                    time.sleep(0.25)
                print(f"  [2/5] 抓取前拍照判类 (camera={classify_camera})...")
                obs = robot.get_observation()
                bin_id, bin_meta, top1_name, top1_conf, ms, reason = _classify_from_obs_or_camera(
                    obs, classify_camera, roi, backend_url, cfg
                )
                print(f"       鉴定结果: {top1_name} ({top1_conf:.1%}, {ms}ms) -> [{bin_meta.get('number')}] {bin_meta.get('label')} ({reason})")
                if home_pose and inspect_pose:
                    h_open = list(home_pose)
                    h_open[5] = open_grip
                    cur = move_smooth(robot.bus, cur, h_open, duration_s=0.9)

            print(f"  [3/5] 执行 ACT 通用抓取 ({pick_seconds:.1f}s)...")
            last_obs = _run_act_pick_phase(
                robot, policy, policy_cfg, preprocessor, postprocessor, device, task, pick_seconds, hw["fps"]
            )
            cur = safe_read_follower_pose(robot.bus)

            if classify_mode == "after":
                if inspect_pose:
                    i_hold = list(inspect_pose)
                    i_hold[5] = cur[5]  # 保持当前夹紧状态
                    cur = move_smooth(robot.bus, cur, i_hold, duration_s=1.0)
                    time.sleep(0.25)
                    last_obs = robot.get_observation()
                print(f"  [4/5] 抓起后拍照判类 (camera={classify_camera})...")
                bin_id, bin_meta, top1_name, top1_conf, ms, reason = _classify_from_obs_or_camera(
                    last_obs, classify_camera, roi, backend_url, cfg
                )
                print(f"       鉴定结果: {top1_name} ({top1_conf:.1%}, {ms}ms) -> [{bin_meta.get('number')}] {bin_meta.get('label')} ({reason})")

            # 区分预测目标筐 vs 实际投放筐（回退使用 review 投放位时，实际落筐为 review）
            direct_drop = bin_meta.get("drop_pose")
            review_bin = cfg["bins"].get("review") or {}
            if direct_drop:
                drop_pose = direct_drop
                actual_bin_id = bin_id
                actual_bin_meta = bin_meta
            elif review_bin.get("drop_pose"):
                drop_pose = review_bin.get("drop_pose")
                actual_bin_id = "review"
                actual_bin_meta = review_bin
            else:
                drop_pose = None
                actual_bin_id = bin_id
                actual_bin_meta = bin_meta

            dropped = False
            if args.dry_run:
                print(f"  [5/5] Dry-run 抓取演练模式：跳过实际投放与台账上报（目标料筐={bin_id}）。")
            elif not drop_pose:
                print(f"  [警告] 目标料筐 {bin_id} 及 review 均未标定 drop_pose，保持高位等待人工处理（未上报入账）。")
            else:
                print(f"  [5/5] 平滑投放至 [{actual_bin_meta.get('number')}] {actual_bin_meta.get('label')} ({actual_bin_id})...")
                if transfer_pose:
                    t_hold = list(transfer_pose)
                    t_hold[5] = cur[5]
                    cur = move_smooth(robot.bus, cur, t_hold, duration_s=1.0)
                d_hold = list(drop_pose)
                d_hold[5] = cur[5]
                cur = move_smooth(robot.bus, cur, d_hold, duration_s=1.2)
                d_open = list(cur)
                d_open[5] = open_grip
                cur = move_smooth(robot.bus, cur, d_open, duration_s=0.5)
                time.sleep(0.35)
                dropped = True
                if transfer_pose:
                    t_open = list(transfer_pose)
                    t_open[5] = open_grip
                    cur = move_smooth(robot.bus, cur, t_open, duration_s=0.9)
                if home_pose:
                    h_open = list(home_pose)
                    h_open[5] = open_grip
                    cur = move_smooth(robot.bus, cur, h_open, duration_s=1.0)

            if report_enabled and dropped:
                try:
                    rep = report_sorting_completion(backend_url, actual_bin_id, top1_conf, ms)
                    stats = rep.get("daily_stats") or {}
                    total = stats.get("total_count", stats.get("total_sorted"))
                    print(f"  ✓ 已上报 gem-ai 分拣台账（实际料筐: {actual_bin_id}，当日累计分拣: {total} 件）")
                except Exception as exc:
                    print(f"  [提示] 上报分拣统计失败（不影响真机动作）: {exc}")

            if args.once:
                break
    finally:
        robot.disconnect()
        print("已安全断开从臂与摄像头（力矩保持）。")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="NexArm × gem-ai 后端联动玉石分拣调度器")
    parser.add_argument("--config", type=Path, default=DEFAULT_SORTING_CONFIG, help="料筐点位与联动配置文件路径")
    parser.add_argument("--inference-config", type=Path, default=DEFAULT_INFERENCE_YAML, help="inference.yaml 路径")
    parser.add_argument("--teleop-config", type=Path, default=DEFAULT_TELEOP_YAML, help="teleoperate.yaml 路径")
    parser.add_argument("--backend-url", default=None, help="gem-ai 后端地址（默认取 sorting_bins.json）")
    parser.add_argument("--studio-camera-file", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--studio-front-usb", default="", help=argparse.SUPPRESS)
    parser.add_argument("--studio-wrist-usb", default="", help=argparse.SUPPRESS)

    sub = parser.add_subparsers(dest="subcommand", required=True)

    sub.add_parser("check-backend", help="检测 gem-ai 后端健康状态与分拣筐配置")

    p_cls = sub.add_parser("classify-once", help="抓拍一帧并调用 /api/predict_image 判类")
    p_cls.add_argument("--camera", default=None, help="摄像头名称 (wrist/front) 或索引")
    p_cls.add_argument("--roi", default=None, help="可选裁剪区域 x,y,w,h")
    p_cls.add_argument("--confidence-threshold", type=float, default=None, help="置信度阈值（默认 0.5）")

    p_teach = sub.add_parser("teach-poses", help="示教并保存待命/中转/料筐投放点位")
    p_teach.add_argument("--port", default=None, help="从臂串口（默认读取 teleoperate.yaml）")
    p_teach.add_argument("--leader-port", default=None, help="主臂串口（--use-leader 时使用）")
    p_teach.add_argument("--use-leader", action="store_true", help="通过拖动主臂示教，不释放从臂力矩")

    p_test = sub.add_parser("test-bin", help="安全空载测试单个料筐投放动作")
    p_test.add_argument("--bin", required=True, help="目标料筐 ID（如 Jade / HetianYu / review）")
    p_test.add_argument("--port", default=None, help="从臂串口")
    p_test.add_argument("-y", "--yes", action="store_true", help="跳过二次确认")

    p_run = sub.add_parser("run", help="运行完整闭环联动分拣")
    p_run.add_argument("--policy-path", default=None, help="训练好的 ACT pretrained_model 目录（--vision-only 时无需提供）")
    p_run.add_argument("--port", default=None, help="从臂串口")
    p_run.add_argument("--device", default=None, help="推理设备 (cuda / cpu)")
    p_run.add_argument("--task", default=None, help="任务描述")
    p_run.add_argument("--classify-mode", choices=("before", "after"), default=None, help="抓取前或抓起后拍照判类")
    p_run.add_argument("--classify-camera", default=None, help="判类摄像头名 (wrist / front)")
    p_run.add_argument("--roi", default=None, help="可选判类 ROI: x,y,w,h")
    p_run.add_argument("--pick-seconds", type=float, default=None, help="ACT 通用抓取阶段时长（秒）")
    p_run.add_argument("--n-action-steps", type=int, default=None, help="可选覆写 ACT n_action_steps（如 25 加快重规划）")
    p_run.add_argument("--max-relative-target", type=float, default=None, help="单步最大跳变限幅（<=0 禁用）")
    p_run.add_argument("--report-sorting", action=argparse.BooleanOptionalAction, default=None, help="是否回传 /api/sorting 统计")
    p_run.add_argument("--vision-only", action="store_true", help="纯视觉演练：仅拍照判类，不连接机械臂、不加载策略、不上报台账")
    p_run.add_argument("--dry-run", action="store_true", help="抓取演练：执行 ACT 抓取与判类，但跳过分框投放与台账上报")
    p_run.add_argument("--once", action="store_true", help="仅执行一轮后退出")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.subcommand == "check-backend":
        return cmd_check_backend(args)
    if args.subcommand == "classify-once":
        return cmd_classify_once(args)
    if args.subcommand == "run" and args.vision_only:
        return cmd_run(args)
    print("比赛版分拣仅支持检查、判类和 --vision-only 演练。实机控制请使用 V1 Studio。")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
