#!/usr/bin/env python3
"""NexArm 模仿学习机械臂现代桌面图形控制台（纯标准库 Tkinter + ttk 实现）。

由 `nexarm.py` 默认启动（也可直接运行 `python nexarm_gui.py`），复用 `nexarm.py`
的全部环境探测、YAML 读写、串口免拔线识别、数据集/模型发现与 `quick_test.py` /
`jade_sorting.py` 能力，无需额外安装 GUI 第三方包。
"""

from __future__ import annotations

import ctypes
import json
import os
import queue
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import tkinter as tk
from tkinter import messagebox, ttk

import nexarm as core

# ============================================================================
# 配色与字体主题（浅色工程卡片 + 深色控制台）
# ============================================================================

BG_CANVAS = "#F1F5F9"
BG_CARD = "#FFFFFF"
BG_HEADER = "#0F172A"
BG_CONSOLE = "#0B1220"
FG_DARK = "#0F172A"
FG_MUTED = "#475569"
BORDER_COLOR = "#CBD5E1"

ACCENT_BLUE = "#2563EB"
ACCENT_BLUE_HOVER = "#1D4ED8"
ACCENT_GREEN = "#059669"
ACCENT_GREEN_HOVER = "#047857"
ACCENT_RED = "#DC2626"
ACCENT_RED_HOVER = "#B91C1C"
ACCENT_AMBER = "#D97706"
ACCENT_AMBER_BG = "#FEF3C7"
ACCENT_AMBER_FG = "#92400E"

FONT_FAMILY = "Microsoft YaHei UI" if os.name == "nt" else "Sans"
MONO_FAMILY = "Consolas" if os.name == "nt" else "Monospace"


def _enable_hidpi() -> None:
    if os.name == "nt":
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except Exception:
                pass


class NexArmGUI:
    """NexArm 统一桌面控制台主窗口。"""

    def __init__(self, root: tk.Tk, env_probe: core.EnvProbeResult) -> None:
        self.root = root
        self.env_probe = env_probe
        self.gpu_info = core.query_nvidia_gpu()

        self._log_queue: queue.Queue[tuple[str, str]] = queue.Queue()
        self._proc_lock = threading.Lock()
        self._current_proc: subprocess.Popen[str] | None = None
        self._current_stop_file: Path | None = None
        self._current_title: str = ""
        self._action_buttons: list[tk.Widget] = []

        self.root.title("NexArm 模仿学习机械臂控制台 (LeRobot / finsh)")
        self.root.geometry("1220x820")
        self.root.minsize(1040, 700)
        self.root.configure(bg=BG_CANVAS)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._setup_styles()
        self._init_vars()
        self._build_header()
        self._build_main_tabs()
        self._build_console()

        self._refresh_all_state(log_it=False)
        self._log(
            f"控制台已就绪 | Conda 环境: {self.env_probe.env_name} (Python {self.env_probe.python_version}) | "
            f"CUDA={'可用' if self.env_probe.cuda_available else '未启用'}\n",
            "info",
        )
        self.root.after(60, self._poll_log_queue)

    # ------------------------------------------------------------------------
    # 样式与状态变量初始化
    # ------------------------------------------------------------------------

    def _setup_styles(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except Exception:
            pass

        style.configure(".", font=(FONT_FAMILY, 9), background=BG_CANVAS, foreground=FG_DARK)
        style.configure("Card.TFrame", background=BG_CARD, relief="solid", borderwidth=1)
        style.configure("Canvas.TFrame", background=BG_CANVAS)
        style.configure("CardTitle.TLabel", background=BG_CARD, foreground=FG_DARK, font=(FONT_FAMILY, 10, "bold"))
        style.configure("Card.TLabel", background=BG_CARD, foreground=FG_DARK, font=(FONT_FAMILY, 9))
        style.configure("Muted.TLabel", background=BG_CARD, foreground=FG_MUTED, font=(FONT_FAMILY, 8))
        style.configure("Card.TCheckbutton", background=BG_CARD, foreground=FG_DARK, font=(FONT_FAMILY, 9))
        style.configure("Card.TRadiobutton", background=BG_CARD, foreground=FG_DARK, font=(FONT_FAMILY, 9))

        style.configure("TNotebook", background=BG_CANVAS, borderwidth=0)
        style.configure("TNotebook.Tab", padding=(14, 7), font=(FONT_FAMILY, 9, "bold"))
        style.map(
            "TNotebook.Tab",
            background=[("selected", BG_CARD), ("!selected", "#E2E8F0")],
            foreground=[("selected", ACCENT_BLUE), ("!selected", FG_MUTED)],
        )

        style.configure(
            "Treeview",
            background=BG_CARD,
            fieldbackground=BG_CARD,
            foreground=FG_DARK,
            rowheight=24,
            font=(MONO_FAMILY, 9),
        )
        style.configure("Treeview.Heading", font=(FONT_FAMILY, 9, "bold"), background="#E2E8F0", foreground=FG_DARK)

    def _make_btn(
        self,
        parent: tk.Widget,
        text: str,
        command: Callable[[], None],
        *,
        bg: str = ACCENT_BLUE,
        hover: str = ACCENT_BLUE_HOVER,
        fg: str = "#FFFFFF",
        width: int | None = None,
        track_busy: bool = True,
    ) -> tk.Button:
        btn = tk.Button(
            parent,
            text=text,
            command=command,
            bg=bg,
            fg=fg,
            activebackground=hover,
            activeforeground=fg,
            relief="flat",
            bd=0,
            padx=12,
            pady=6,
            cursor="hand2",
            font=(FONT_FAMILY, 9, "bold"),
        )
        if width is not None:
            btn.configure(width=width)
        btn.bind("<Enter>", lambda _e: btn.configure(bg=hover) if btn["state"] != "disabled" else None)
        btn.bind("<Leave>", lambda _e: btn.configure(bg=bg) if btn["state"] != "disabled" else None)
        if track_busy:
            self._action_buttons.append(btn)
        return btn

    def _init_vars(self) -> None:
        tele = core.read_nexarm_yaml(core.TELEOP_YAML)
        rec = core.read_nexarm_yaml(core.RECORD_YAML)
        inf = core.read_nexarm_yaml(core.INFERENCE_YAML)
        sort_cfg = core._load_sorting_json()

        # 硬件 & YAML
        self.var_follower_port = tk.StringVar(value=tele.follower_port)
        self.var_leader_port = tk.StringVar(value=tele.leader_port)
        self.var_front_cam = tk.StringVar(value=tele.front_cam or "0")
        self.var_wrist_cam = tk.StringVar(value=tele.wrist_cam or "1")
        self.var_fps = tk.StringVar(value=tele.fps or "30")
        self.var_teleop_display = tk.BooleanVar(value=tele.display_data.lower() == "true")

        # 软限位 & 夹爪
        j_limits = sort_cfg.get("joint_limits")
        id2_max = j_limits[1][1] if (isinstance(j_limits, list) and len(j_limits) >= 2 and len(j_limits[1]) == 2) else 3120
        self.var_id2_limit = tk.StringVar(value=str(id2_max))
        self.var_open_gripper = tk.StringVar(value=str(sort_cfg.get("open_gripper", 1550)))

        # Tab 1: 快速测试 & 轨迹
        self.var_leader_amp = tk.StringVar(value="140")
        self.var_follower_amp = tk.StringVar(value="180")
        self.var_traj_name = tk.StringVar(value="lightbox")
        self.var_traj_speed = tk.StringVar(value="0.8")
        self.var_traj_gripper = tk.StringVar(value="recorded")
        self.var_rec_traj_name = tk.StringVar(value="lightbox")
        self.var_rec_traj_mode = tk.StringVar(value="teleop")
        self.var_rec_traj_fps = tk.StringVar(value="60")
        self.var_gripper_slider = tk.IntVar(value=int(sort_cfg.get("open_gripper", 1550)))

        # Tab 2: 遥操作 & 数据采集
        self.var_teleop_mode = tk.StringVar(value="yaml")
        self.var_rec_repo = tk.StringVar(value=rec.repo_id if rec.repo_id not in ("", "-") else "local/nexarm_pick")
        self.var_rec_episodes = tk.StringVar(value=rec.num_episodes if rec.num_episodes not in ("", "-") else "50")
        self.var_rec_ep_time = tk.StringVar(value=rec.episode_time_s if rec.episode_time_s not in ("", "-") else "10")
        self.var_rec_reset_time = tk.StringVar(value=rec.reset_time_s if rec.reset_time_s not in ("", "-") else "5")
        self.var_rec_task = tk.StringVar(value=rec.single_task if rec.single_task not in ("", "-") else "pick up the jade stone")
        self.var_rec_resume = tk.BooleanVar(value=False)
        self.var_rec_display = tk.BooleanVar(value=rec.display_data.lower() == "true")

        # Tab 3: 训练 & 推理
        rec_bs, rec_amp, rec_workers, _ = core.recommend_train_defaults(self.env_probe, self.gpu_info)
        self.var_train_repo = tk.StringVar(value=rec.repo_id or "local/nexarm_pick")
        self.var_train_policy = tk.StringVar(value="act")
        self.var_train_output = tk.StringVar(value="outputs/train/nexarm_act")
        self.var_train_bs = tk.StringVar(value=str(rec_bs))
        self.var_train_workers = tk.StringVar(value=str(rec_workers))
        self.var_train_steps = tk.StringVar(value="100000")
        self.var_train_save_freq = tk.StringVar(value="20000")
        self.var_train_amp = tk.BooleanVar(value=rec_amp)
        self.var_train_aug = tk.BooleanVar(value=True)
        self.var_train_finetune = tk.StringVar(value="")

        self.var_roll_policy = tk.StringVar(value="outputs/train/nexarm_act/checkpoints/last/pretrained_model")
        self.var_roll_device = tk.StringVar(value="cuda" if self.env_probe.cuda_available else "cpu")
        self.var_roll_strategy = tk.StringVar(value=inf.strategy_type or "sentry")
        self.var_roll_duration = tk.StringVar(value=inf.duration or "30")
        self.var_roll_max_rel = tk.StringVar(value="200.0")
        self.var_roll_n_act = tk.StringVar(value="")
        self.var_roll_display = tk.BooleanVar(value=inf.display_data.lower() == "true")

        # Tab 4: 玉石后端联动分拣
        self.var_sort_url = tk.StringVar(value=str(sort_cfg.get("backend_url") or "http://127.0.0.1:8000"))
        self.var_sort_thr = tk.StringVar(value=str(sort_cfg.get("confidence_threshold", 0.5)))
        self.var_sort_cam = tk.StringVar(value=str(sort_cfg.get("classify_camera", "wrist")))
        self.var_sort_mode = tk.StringVar(value=str(sort_cfg.get("classify_mode", "after")))
        roi = sort_cfg.get("classify_roi")
        self.var_sort_roi = tk.StringVar(value=",".join(map(str, roi)) if isinstance(roi, list) and len(roi) == 4 else "")
        self.var_sort_pick_s = tk.StringVar(value=str(sort_cfg.get("pick_seconds", 8.0)))
        self.var_sort_report = tk.BooleanVar(value=bool(sort_cfg.get("report_sorting", True)))
        self.var_sort_bin = tk.StringVar(value="Jade")
        self.var_sort_dry_run = tk.BooleanVar(value=False)

        # 同步模式状态（"pc" = 电脑控制模式/无线同步关闭，"espnow" = ESP-NOW 无线主从同步）
        saved_sync = str(sort_cfg.get("sync_mode") or "pc").lower()
        self._sync_mode = "espnow" if saved_sync == "espnow" else "pc"
        self.var_sync_banner = tk.StringVar(value="")

        # 状态条文本
        self.var_status_env = tk.StringVar(value="")
        self.var_status_hw = tk.StringVar(value="")
        self.var_run_status = tk.StringVar(value="● 空闲就绪")
        self.var_joint_summary = tk.StringVar(value="尚未读取（点击「读取 6 轴状态」即可只读检测，不动臂）")

    # ------------------------------------------------------------------------
    # 顶部状态栏
    # ------------------------------------------------------------------------

    def _build_header(self) -> None:
        hdr = tk.Frame(self.root, bg=BG_HEADER, padx=16, pady=10)
        hdr.pack(fill="x")

        left = tk.Frame(hdr, bg=BG_HEADER)
        left.pack(side="left", fill="x", expand=True)

        tk.Label(
            left,
            text="NexArm 模仿学习机械臂控制台",
            bg=BG_HEADER,
            fg="#F8FAFC",
            font=(FONT_FAMILY, 13, "bold"),
        ).pack(anchor="w")
        tk.Label(
            left,
            textvariable=self.var_status_env,
            bg=BG_HEADER,
            fg="#94A3B8",
            font=(FONT_FAMILY, 8),
        ).pack(anchor="w", pady=(2, 0))
        tk.Label(
            left,
            textvariable=self.var_status_hw,
            bg=BG_HEADER,
            fg="#38BDF8",
            font=(FONT_FAMILY, 9),
        ).pack(anchor="w", pady=(2, 0))

        right = tk.Frame(hdr, bg=BG_HEADER)
        right.pack(side="right")
        self._make_btn(right, "🔍 一键识别串口", self._cmd_auto_probe_ports, bg="#0284C7", hover="#0369A1").pack(
            side="left", padx=(0, 8)
        )
        self._make_btn(
            right,
            "🔄 刷新状态",
            lambda: self._refresh_all_state(log_it=True),
            bg="#334155",
            hover="#475569",
            track_busy=False,
        ).pack(side="left")

    # ------------------------------------------------------------------------
    # 中部多标签工作区
    # ------------------------------------------------------------------------

    def _build_main_tabs(self) -> None:
        container = tk.Frame(self.root, bg=BG_CANVAS, padx=12, pady=8)
        container.pack(fill="both", expand=True)

        self.notebook = ttk.Notebook(container)
        self.notebook.pack(fill="both", expand=True)

        self._build_tab_quick_test()
        self._build_tab_teleop_record()
        self._build_tab_train_rollout()
        self._build_tab_jade_sorting()
        self._build_tab_hardware_config()
        self._build_tab_toolbox()

    def _create_card(self, parent: tk.Widget, title: str) -> ttk.Frame:
        card = ttk.Frame(parent, style="Card.TFrame", padding=12)
        ttk.Label(card, text=title, style="CardTitle.TLabel").pack(anchor="w", pady=(0, 8))
        return card

    # ---- Tab 1: 快速测试 & 灯箱轨迹 ----
    def _build_tab_quick_test(self) -> None:
        tab = ttk.Frame(self.notebook, style="Canvas.TFrame", padding=8)
        self.notebook.add(tab, text=" 🎮 快速测试 & 灯箱轨迹 ")

        # 顶部控制模式切换横幅（PC 控制模式 <-> ESP-NOW 无线主从同步模式）
        self.sync_banner_frame = tk.Frame(tab, bg="#EFF6FF", padx=10, pady=6, highlightbackground="#3B82F6", highlightthickness=1)
        self.sync_banner_frame.pack(fill="x", pady=(0, 8))
        self.lbl_sync_banner = tk.Label(
            self.sync_banner_frame,
            textvariable=self.var_sync_banner,
            bg="#EFF6FF",
            fg="#1E3A8A",
            font=(FONT_FAMILY, 9, "bold"),
            anchor="w",
        )
        self.lbl_sync_banner.pack(side="left", fill="x", expand=True)
        self.btn_toggle_sync = self._make_btn(
            self.sync_banner_frame,
            "📡 切换为 ESP-NOW 主从同步",
            self._cmd_toggle_sync_mode,
            bg=ACCENT_BLUE,
            hover=ACCENT_BLUE_HOVER,
        )
        self.btn_toggle_sync.pack(side="right", padx=(8, 0))
        self._apply_sync_mode_ui()

        body = tk.Frame(tab, bg=BG_CANVAS)
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=5)
        body.columnconfigure(1, weight=6)
        body.rowconfigure(0, weight=1)

        # 左列：轨迹/灯箱控制 + 夹爪快捷控制
        left_col = tk.Frame(body, bg=BG_CANVAS)
        left_col.grid(row=0, column=0, sticky="nsew", padx=(0, 8))

        traj_card = self._create_card(left_col, "灯箱 & 完整轨迹回放 / 录制（默认 60Hz 录 / 100Hz 丝滑回放）")
        traj_card.pack(fill="x", pady=(0, 8))

        row1 = tk.Frame(traj_card, bg=BG_CARD)
        row1.pack(fill="x", pady=3)
        ttk.Label(row1, text="轨迹选择:", style="Card.TLabel").pack(side="left")
        self.cmb_traj = ttk.Combobox(row1, textvariable=self.var_traj_name, width=16, state="readonly")
        self.cmb_traj.pack(side="left", padx=(6, 12))
        ttk.Label(row1, text="倍速:", style="Card.TLabel").pack(side="left")
        ttk.Combobox(
            row1, textvariable=self.var_traj_speed, values=("0.5", "0.7", "0.8", "1.0", "1.2"), width=5, state="readonly"
        ).pack(side="left", padx=(4, 12))
        ttk.Label(row1, text="夹爪:", style="Card.TLabel").pack(side="left")
        ttk.Combobox(
            row1, textvariable=self.var_traj_gripper, values=("recorded", "keep", "open"), width=9, state="readonly"
        ).pack(side="left", padx=(4, 0))

        row2 = tk.Frame(traj_card, bg=BG_CARD)
        row2.pack(fill="x", pady=(8, 4))
        self._make_btn(
            row2, "▶ 正向进入灯箱 / 回放", lambda: self._cmd_play_traj(reverse=False), bg=ACCENT_GREEN, hover=ACCENT_GREEN_HOVER
        ).pack(side="left", padx=(0, 8))
        self._make_btn(
            row2, "◀ 反向原路退出", lambda: self._cmd_play_traj(reverse=True), bg=ACCENT_BLUE, hover=ACCENT_BLUE_HOVER
        ).pack(side="left", padx=(0, 8))
        self._make_btn(row2, "🏠 回待命位", lambda: self._cmd_move_pose("home"), bg="#475569", hover="#334155").pack(side="left")

        ttk.Separator(traj_card, orient="horizontal").pack(fill="x", pady=8)

        row3 = tk.Frame(traj_card, bg=BG_CARD)
        row3.pack(fill="x", pady=3)
        ttk.Label(row3, text="录制名:", style="Card.TLabel").pack(side="left")
        ttk.Entry(row3, textvariable=self.var_rec_traj_name, width=11).pack(side="left", padx=(4, 8))
        ttk.Label(row3, text="模式:", style="Card.TLabel").pack(side="left")
        ttk.Combobox(
            row3, textvariable=self.var_rec_traj_mode, values=("teleop", "follower", "leader"), width=8, state="readonly"
        ).pack(side="left", padx=(4, 8))
        ttk.Label(row3, text="帧率(Hz):", style="Card.TLabel").pack(side="left")
        ttk.Combobox(
            row3, textvariable=self.var_rec_traj_fps, values=("30", "50", "60", "80", "100"), width=5, state="readonly"
        ).pack(side="left", padx=(4, 0))

        row4 = tk.Frame(traj_card, bg=BG_CARD)
        row4.pack(fill="x", pady=(8, 2))
        self._make_btn(row4, "🔴 开始录制完整轨迹", self._cmd_record_traj, bg=ACCENT_AMBER, hover="#B45309").pack(
            side="left", padx=(0, 8)
        )
        self.btn_stop_record = self._make_btn(
            row4,
            "⏹ 停止录制并保存",
            self._cmd_stop_task,
            bg=ACCENT_RED,
            hover=ACCENT_RED_HOVER,
            track_busy=False,
        )
        self.btn_stop_record.configure(state="disabled")
        self.btn_stop_record.pack(side="left", padx=(0, 8))
        self._make_btn(
            row4, "🎯 单点移灯箱", lambda: self._cmd_move_pose("lightbox"), bg="#64748B", hover="#475569"
        ).pack(side="left")

        row5 = tk.Frame(traj_card, bg=BG_CARD)
        row5.pack(fill="x", pady=(6, 0))
        self._make_btn(
            row5, "📌 记当前为待命位", lambda: self._cmd_save_current_pose("home"), bg="#0284C7", hover="#0369A1"
        ).pack(side="left", padx=(0, 8))
        self._make_btn(
            row5, "🔓 卸从臂力矩", lambda: self._cmd_torque(False), bg="#64748B", hover="#475569"
        ).pack(side="left", padx=(0, 8))
        self._make_btn(
            row5, "🔒 锁从臂力矩", lambda: self._cmd_torque(True), bg="#334155", hover="#1E293B"
        ).pack(side="left")

        # 夹爪控制卡片
        grip_card = self._create_card(left_col, "从臂夹爪快捷控制（仅动第 6 轴，前 5 轴锁定）")
        grip_card.pack(fill="x")

        grow1 = tk.Frame(grip_card, bg=BG_CARD)
        grow1.pack(fill="x", pady=4)
        self._make_btn(grow1, "👐 张开夹爪", lambda: self._cmd_gripper("open"), bg=ACCENT_GREEN, hover=ACCENT_GREEN_HOVER).pack(
            side="left", padx=(0, 8)
        )
        self._make_btn(grow1, "✊ 合拢夹爪", lambda: self._cmd_gripper("close"), bg=ACCENT_BLUE, hover=ACCENT_BLUE_HOVER).pack(
            side="left", padx=(0, 12)
        )
        self.lbl_grip_val = ttk.Label(grow1, text=f"目标: {self.var_gripper_slider.get()}", style="Card.TLabel")
        self.lbl_grip_val.pack(side="left")

        grow2 = tk.Frame(grip_card, bg=BG_CARD)
        grow2.pack(fill="x", pady=(4, 0))
        scale = tk.Scale(
            grow2,
            from_=1195,
            to=2833,
            orient="horizontal",
            variable=self.var_gripper_slider,
            bg=BG_CARD,
            highlightthickness=0,
            command=lambda v: self.lbl_grip_val.configure(text=f"目标: {int(float(v))}"),
        )
        scale.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self._make_btn(grow2, "定位", lambda: self._cmd_gripper("set"), bg="#475569", hover="#334155").pack(side="left")

        # 右列：微动测试 + 实时 6 轴关节表格
        right_col = tk.Frame(body, bg=BG_CANVAS)
        right_col.grid(row=0, column=1, sticky="nsew")

        test_card = self._create_card(right_col, "主 / 从臂硬件微动测试与实时 6 轴位置检测")
        test_card.pack(fill="both", expand=True)

        trow1 = tk.Frame(test_card, bg=BG_CARD)
        trow1.pack(fill="x", pady=(0, 6))
        self._make_btn(trow1, "小幅度测试主臂", self._cmd_test_leader, bg="#7C3AED", hover="#6D28D9").pack(side="left", padx=(0, 6))
        ttk.Label(trow1, text="幅度:", style="Card.TLabel").pack(side="left")
        ttk.Entry(trow1, textvariable=self.var_leader_amp, width=5).pack(side="left", padx=(2, 12))

        self._make_btn(trow1, "小幅度测试从臂", self._cmd_test_follower, bg=ACCENT_BLUE, hover=ACCENT_BLUE_HOVER).pack(
            side="left", padx=(0, 6)
        )
        ttk.Label(trow1, text="幅度:", style="Card.TLabel").pack(side="left")
        ttk.Entry(trow1, textvariable=self.var_follower_amp, width=5).pack(side="left", padx=(2, 12))

        self._make_btn(trow1, "📡 读取 6 轴状态", self._cmd_read_joints, bg=ACCENT_GREEN, hover=ACCENT_GREEN_HOVER).pack(
            side="right"
        )

        ttk.Label(test_card, textvariable=self.var_joint_summary, style="Muted.TLabel").pack(anchor="w", pady=(0, 6))

        cols = ("id", "joint", "leader_raw", "leader_map", "follower", "diff")
        self.joint_tree = ttk.Treeview(test_card, columns=cols, show="headings", height=6)
        headers = [
            ("id", "ID", 36),
            ("joint", "关节名称", 118),
            ("leader_raw", "主臂原始", 82),
            ("leader_map", "主臂映射", 82),
            ("follower", "从臂实测", 82),
            ("diff", "映射偏差", 82),
        ]
        for cid, label, width in headers:
            self.joint_tree.heading(cid, text=label)
            self.joint_tree.column(cid, width=width, anchor="center")
        self.joint_tree.pack(fill="both", expand=True)
        for i, (_, jname, _, _) in enumerate(core.SERVO_ID_GUIDE, start=1):
            self.joint_tree.insert("", "end", iid=str(i), values=(i, jname, "-", "-", "-", "-"))

    # ---- Tab 2: 遥操作 & 数据采集 ----
    def _build_tab_teleop_record(self) -> None:
        tab = ttk.Frame(self.notebook, style="Canvas.TFrame", padding=8)
        self.notebook.add(tab, text=" 🕹️ 遥操作 & 数据采集 ")

        tele_card = self._create_card(tab, "主从遥操作控制（lerobot_teleoperate）")
        tele_card.pack(fill="x", pady=(0, 8))

        r1 = tk.Frame(tele_card, bg=BG_CARD)
        r1.pack(fill="x", pady=4)
        for val, lbl in [
            ("yaml", "配置文件 (teleoperate.yaml)"),
            ("novis", "无视觉纯机械臂"),
            ("wrist", "单视觉 (仅 wrist)"),
            ("dual", "双视觉 (front + wrist)"),
        ]:
            ttk.Radiobutton(r1, text=lbl, value=val, variable=self.var_teleop_mode, style="Card.TRadiobutton").pack(
                side="left", padx=(0, 14)
            )
        r2 = tk.Frame(tele_card, bg=BG_CARD)
        r2.pack(fill="x", pady=(6, 0))
        ttk.Checkbutton(r2, text="开启 Rerun 可视化 (display_data)", variable=self.var_teleop_display, style="Card.TCheckbutton").pack(
            side="left", padx=(0, 16)
        )
        self._make_btn(r2, "▶ 启动主从遥操作", self._cmd_teleop, bg=ACCENT_GREEN, hover=ACCENT_GREEN_HOVER).pack(side="left")

        rec_card = self._create_card(tab, "采集示范数据集（lerobot_record，新终端运行以支持 → / ← / ESC 快捷键）")
        rec_card.pack(fill="both", expand=True)

        grid = tk.Frame(rec_card, bg=BG_CARD)
        grid.pack(fill="x", pady=4)
        fields = [
            ("数据集 repo_id:", self.var_rec_repo, 28, 0, 0),
            ("采集轮数:", self.var_rec_episodes, 8, 0, 2),
            ("单轮时长(s):", self.var_rec_ep_time, 8, 0, 4),
            ("复位时长(s):", self.var_rec_reset_time, 8, 1, 4),
            ("任务描述 task:", self.var_rec_task, 42, 1, 0),
        ]
        for lbl, var, w, r, c in fields:
            ttk.Label(grid, text=lbl, style="Card.TLabel").grid(row=r, column=c, sticky="e", padx=(6, 4), pady=4)
            ttk.Entry(grid, textvariable=var, width=w).grid(
                row=r, column=c + 1, columnspan=3 if (r == 1 and c == 0) else 1, sticky="w", padx=(0, 8), pady=4
            )

        opt_row = tk.Frame(rec_card, bg=BG_CARD)
        opt_row.pack(fill="x", pady=(6, 4))
        ttk.Checkbutton(opt_row, text="断点续录 (--resume=true)", variable=self.var_rec_resume, style="Card.TCheckbutton").pack(
            side="left", padx=(0, 16)
        )
        ttk.Checkbutton(opt_row, text="开启 Rerun 画面", variable=self.var_rec_display, style="Card.TCheckbutton").pack(
            side="left", padx=(0, 16)
        )
        self._make_btn(opt_row, "🔴 启动数据采集 (打开交互终端)", self._cmd_record, bg=ACCENT_AMBER, hover="#B45309").pack(
            side="left"
        )

        self.lbl_datasets_info = ttk.Label(rec_card, text="本地数据集：扫描中...", style="Muted.TLabel")
        self.lbl_datasets_info.pack(anchor="w", pady=(8, 0))

    # ---- Tab 3: 模型训练 & 推理 ----
    def _build_tab_train_rollout(self) -> None:
        tab = ttk.Frame(self.notebook, style="Canvas.TFrame", padding=8)
        self.notebook.add(tab, text=" 🧠 模型训练 & 推理 ")

        tr_card = self._create_card(tab, "训练策略模型（lerobot_train，自动匹配 RTX 显卡参数）")
        tr_card.pack(fill="x", pady=(0, 8))

        g = tk.Frame(tr_card, bg=BG_CARD)
        g.pack(fill="x")
        ttk.Label(g, text="数据集 repo_id:", style="Card.TLabel").grid(row=0, column=0, sticky="e", padx=4, pady=4)
        self.cmb_train_ds = ttk.Combobox(g, textvariable=self.var_train_repo, width=28)
        self.cmb_train_ds.grid(row=0, column=1, sticky="w", padx=4, pady=4)

        ttk.Label(g, text="策略类型:", style="Card.TLabel").grid(row=0, column=2, sticky="e", padx=4, pady=4)
        ttk.Combobox(g, textvariable=self.var_train_policy, values=("act", "diffusion"), width=10).grid(
            row=0, column=3, sticky="w", padx=4, pady=4
        )

        ttk.Label(g, text="输出目录:", style="Card.TLabel").grid(row=0, column=4, sticky="e", padx=4, pady=4)
        ttk.Entry(g, textvariable=self.var_train_output, width=26).grid(row=0, column=5, sticky="w", padx=4, pady=4)

        ttk.Label(g, text="batch_size:", style="Card.TLabel").grid(row=1, column=0, sticky="e", padx=4, pady=4)
        ttk.Entry(g, textvariable=self.var_train_bs, width=8).grid(row=1, column=1, sticky="w", padx=4, pady=4)

        ttk.Label(g, text="总步数 steps:", style="Card.TLabel").grid(row=1, column=2, sticky="e", padx=4, pady=4)
        ttk.Entry(g, textvariable=self.var_train_steps, width=10).grid(row=1, column=3, sticky="w", padx=4, pady=4)

        ttk.Label(g, text="保存频率:", style="Card.TLabel").grid(row=1, column=4, sticky="e", padx=4, pady=4)
        ttk.Entry(g, textvariable=self.var_train_save_freq, width=10).grid(row=1, column=5, sticky="w", padx=4, pady=4)

        ttk.Label(g, text="可选微调底座:", style="Card.TLabel").grid(row=2, column=0, sticky="e", padx=4, pady=4)
        self.cmb_finetune = ttk.Combobox(g, textvariable=self.var_train_finetune, width=54)
        self.cmb_finetune.grid(row=2, column=1, columnspan=5, sticky="w", padx=4, pady=4)

        tr_row = tk.Frame(tr_card, bg=BG_CARD)
        tr_row.pack(fill="x", pady=(6, 0))
        ttk.Checkbutton(tr_row, text="混合精度 AMP (use_amp)", variable=self.var_train_amp, style="Card.TCheckbutton").pack(
            side="left", padx=(0, 14)
        )
        ttk.Checkbutton(
            tr_row, text="图像增强 (image_transforms，抗光照/位置变化)", variable=self.var_train_aug, style="Card.TCheckbutton"
        ).pack(side="left", padx=(0, 14))
        self._make_btn(tr_row, "🚀 开始训练模型", self._cmd_train, bg=ACCENT_BLUE, hover=ACCENT_BLUE_HOVER).pack(side="right")

        rl_card = self._create_card(tab, "真机模型推理测试（lerobot_rollout + 单步安全限幅）")
        rl_card.pack(fill="x")

        rg = tk.Frame(rl_card, bg=BG_CARD)
        rg.pack(fill="x")
        ttk.Label(rg, text="模型检查点:", style="Card.TLabel").grid(row=0, column=0, sticky="e", padx=4, pady=4)
        self.cmb_roll_policy = ttk.Combobox(rg, textvariable=self.var_roll_policy, width=62)
        self.cmb_roll_policy.grid(row=0, column=1, columnspan=5, sticky="w", padx=4, pady=4)

        ttk.Label(rg, text="设备:", style="Card.TLabel").grid(row=1, column=0, sticky="e", padx=4, pady=4)
        ttk.Combobox(rg, textvariable=self.var_roll_device, values=("cuda", "cpu"), width=8, state="readonly").grid(
            row=1, column=1, sticky="w", padx=4, pady=4
        )
        ttk.Label(rg, text="模式:", style="Card.TLabel").grid(row=1, column=2, sticky="e", padx=4, pady=4)
        ttk.Combobox(
            rg, textvariable=self.var_roll_strategy, values=("sentry", "base", "highlight", "dagger"), width=10, state="readonly"
        ).grid(row=1, column=3, sticky="w", padx=4, pady=4)
        ttk.Label(rg, text="时长(s):", style="Card.TLabel").grid(row=1, column=4, sticky="e", padx=4, pady=4)
        ttk.Entry(rg, textvariable=self.var_roll_duration, width=8).grid(row=1, column=5, sticky="w", padx=4, pady=4)

        ttk.Label(rg, text="安全限幅:", style="Card.TLabel").grid(row=2, column=0, sticky="e", padx=4, pady=4)
        ttk.Entry(rg, textvariable=self.var_roll_max_rel, width=10).grid(row=2, column=1, sticky="w", padx=4, pady=4)
        ttk.Label(rg, text="n_action_steps:", style="Card.TLabel").grid(row=2, column=2, sticky="e", padx=4, pady=4)
        ttk.Entry(rg, textvariable=self.var_roll_n_act, width=10).grid(row=2, column=3, sticky="w", padx=4, pady=4)

        rl_row = tk.Frame(rl_card, bg=BG_CARD)
        rl_row.pack(fill="x", pady=(6, 0))
        ttk.Checkbutton(rl_row, text="开启 Rerun 画面", variable=self.var_roll_display, style="Card.TCheckbutton").pack(
            side="left", padx=(0, 14)
        )
        self._make_btn(rl_row, "🤖 启动真机策略推理", self._cmd_rollout, bg=ACCENT_GREEN, hover=ACCENT_GREEN_HOVER).pack(
            side="right"
        )

    # ---- Tab 4: 玉石后端联动分拣 ----
    def _build_tab_jade_sorting(self) -> None:
        tab = ttk.Frame(self.notebook, style="Canvas.TFrame", padding=8)
        self.notebook.add(tab, text=" 💎 玉石后端联动分拣 ")

        cfg_card = self._create_card(tab, "gem-ai 后端联动参数（examples/nexarm/sorting_bins.json）")
        cfg_card.pack(fill="x", pady=(0, 8))

        g = tk.Frame(cfg_card, bg=BG_CARD)
        g.pack(fill="x")
        ttk.Label(g, text="后端地址:", style="Card.TLabel").grid(row=0, column=0, sticky="e", padx=4, pady=4)
        ttk.Entry(g, textvariable=self.var_sort_url, width=28).grid(row=0, column=1, sticky="w", padx=4, pady=4)
        ttk.Label(g, text="置信度阈值:", style="Card.TLabel").grid(row=0, column=2, sticky="e", padx=4, pady=4)
        ttk.Entry(g, textvariable=self.var_sort_thr, width=8).grid(row=0, column=3, sticky="w", padx=4, pady=4)
        ttk.Label(g, text="抓取时长(s):", style="Card.TLabel").grid(row=0, column=4, sticky="e", padx=4, pady=4)
        ttk.Entry(g, textvariable=self.var_sort_pick_s, width=8).grid(row=0, column=5, sticky="w", padx=4, pady=4)

        ttk.Label(g, text="判类相机:", style="Card.TLabel").grid(row=1, column=0, sticky="e", padx=4, pady=4)
        ttk.Combobox(g, textvariable=self.var_sort_cam, values=("wrist", "front"), width=10).grid(
            row=1, column=1, sticky="w", padx=4, pady=4
        )
        ttk.Label(g, text="判类时机:", style="Card.TLabel").grid(row=1, column=2, sticky="e", padx=4, pady=4)
        ttk.Combobox(g, textvariable=self.var_sort_mode, values=("after", "before"), width=10, state="readonly").grid(
            row=1, column=3, sticky="w", padx=4, pady=4
        )
        ttk.Label(g, text="ROI (x,y,w,h):", style="Card.TLabel").grid(row=1, column=4, sticky="e", padx=4, pady=4)
        ttk.Entry(g, textvariable=self.var_sort_roi, width=16).grid(row=1, column=5, sticky="w", padx=4, pady=4)

        brow = tk.Frame(cfg_card, bg=BG_CARD)
        brow.pack(fill="x", pady=(6, 0))
        ttk.Checkbutton(brow, text="分拣后同步上报 gem-ai 大屏 (/api/sorting)", variable=self.var_sort_report, style="Card.TCheckbutton").pack(
            side="left"
        )
        self._make_btn(brow, "💾 保存联动参数", self._cmd_save_sorting_cfg, bg="#475569", hover="#334155", track_busy=False).pack(
            side="right"
        )

        act_card = self._create_card(tab, "后端检测、点位示教与闭环分拣执行")
        act_card.pack(fill="x")

        r1 = tk.Frame(act_card, bg=BG_CARD)
        r1.pack(fill="x", pady=4)
        self._make_btn(r1, "🩺 检测 gem-ai 后端", self._cmd_check_backend, bg=ACCENT_BLUE, hover=ACCENT_BLUE_HOVER).pack(
            side="left", padx=(0, 8)
        )
        self._make_btn(r1, "📷 单帧拍照判类", self._cmd_classify_once, bg="#0284C7", hover="#0369A1").pack(
            side="left", padx=(0, 8)
        )
        self._make_btn(r1, "📍 示教 6 料筐点位 (终端)", self._cmd_teach_bins, bg=ACCENT_AMBER, hover="#B45309").pack(
            side="left", padx=(0, 12)
        )

        ttk.Label(r1, text="测试料筐:", style="Card.TLabel").pack(side="left")
        ttk.Combobox(
            r1,
            textvariable=self.var_sort_bin,
            values=("DongLingYu", "HetianYu", "Jade", "Carnelian", "JinSiYu", "review"),
            width=12,
            state="readonly",
        ).pack(side="left", padx=4)
        self._make_btn(r1, "🧪 空载测试", self._cmd_test_bin, bg="#64748B", hover="#475569").pack(side="left")

        r2 = tk.Frame(act_card, bg=BG_CARD)
        r2.pack(fill="x", pady=(8, 0))
        ttk.Checkbutton(r2, text="Dry-run（仅测抓取+判类，暂不投放）", variable=self.var_sort_dry_run, style="Card.TCheckbutton").pack(
            side="left", padx=(0, 16)
        )
        self._make_btn(r2, "▶ 启动完整闭环玉石分拣 (终端)", self._cmd_run_jade_sorting, bg=ACCENT_GREEN, hover=ACCENT_GREEN_HOVER).pack(
            side="left"
        )

    # ---- Tab 5: 硬件与 YAML 配置 ----
    def _build_tab_hardware_config(self) -> None:
        tab = ttk.Frame(self.notebook, style="Canvas.TFrame", padding=8)
        self.notebook.add(tab, text=" ⚙️ 硬件与 YAML 配置 ")

        hw_card = self._create_card(tab, "串口免拔线自动识别 & 摄像头扫描")
        hw_card.pack(fill="x", pady=(0, 8))

        r1 = tk.Frame(hw_card, bg=BG_CARD)
        r1.pack(fill="x", pady=4)
        self._make_btn(r1, "🔍 自动识别主/从臂串口 (免拔线)", self._cmd_auto_probe_ports, bg=ACCENT_BLUE, hover=ACCENT_BLUE_HOVER).pack(
            side="left", padx=(0, 8)
        )
        self._make_btn(r1, "📷 扫描 OpenCV 摄像头 ID", self._cmd_find_cameras, bg="#0284C7", hover="#0369A1").pack(
            side="left", padx=(0, 8)
        )
        self._make_btn(
            r1,
            "📂 打开摄像头抓拍图目录",
            lambda: core.open_in_file_manager(core.CAPTURED_IMAGES_DIR),
            bg="#475569",
            hover="#334155",
            track_busy=False,
        ).pack(side="left")

        yaml_card = self._create_card(tab, "统一配置同步（teleoperate.yaml / record.yaml / inference.yaml）")
        yaml_card.pack(fill="x", pady=(0, 8))

        g = tk.Frame(yaml_card, bg=BG_CARD)
        g.pack(fill="x")
        entries = [
            ("从臂串口 (Follower):", self.var_follower_port, 12, 0, 0),
            ("主臂串口 (Leader):", self.var_leader_port, 12, 0, 2),
            ("运行帧率 (FPS):", self.var_fps, 8, 0, 4),
            ("环境摄像头 (front):", self.var_front_cam, 12, 1, 0),
            ("夹爪摄像头 (wrist):", self.var_wrist_cam, 12, 1, 2),
        ]
        for lbl, var, w, r, c in entries:
            ttk.Label(g, text=lbl, style="Card.TLabel").grid(row=r, column=c, sticky="e", padx=6, pady=4)
            ttk.Entry(g, textvariable=var, width=w).grid(row=r, column=c + 1, sticky="w", padx=(0, 12), pady=4)

        yrow = tk.Frame(yaml_card, bg=BG_CARD)
        yrow.pack(fill="x", pady=(6, 0))
        ttk.Checkbutton(yrow, text="teleoperate.yaml 默认开启 Rerun 可视化", variable=self.var_teleop_display, style="Card.TCheckbutton").pack(
            side="left"
        )
        self._make_btn(
            yrow, "💾 一键同步到全部 YAML", self._cmd_save_yamls, bg=ACCENT_GREEN, hover=ACCENT_GREEN_HOVER, track_busy=False
        ).pack(side="right")

        lim_card = self._create_card(tab, "从臂软限位保护（sorting_bins.json）")
        lim_card.pack(fill="x")

        lrow = tk.Frame(lim_card, bg=BG_CARD)
        lrow.pack(fill="x")
        ttk.Label(lrow, text="ID2 shoulder_lift 上限（防主臂贴桌强压，推荐 3120）:", style="Card.TLabel").pack(side="left")
        ttk.Entry(lrow, textvariable=self.var_id2_limit, width=8).pack(side="left", padx=(6, 16))
        ttk.Label(lrow, text="默认张开夹爪位置:", style="Card.TLabel").pack(side="left")
        ttk.Entry(lrow, textvariable=self.var_open_gripper, width=8).pack(side="left", padx=(6, 16))
        self._make_btn(
            lrow, "💾 保存软限位", self._cmd_save_limits, bg="#475569", hover="#334155", track_busy=False
        ).pack(side="right")

    # ---- Tab 6: 工具箱 & 环境维护 ----
    def _build_tab_toolbox(self) -> None:
        tab = ttk.Frame(self.notebook, style="Canvas.TFrame", padding=8)
        self.notebook.add(tab, text=" 🛠️ 工具箱 & 环境维护 ")

        t1 = self._create_card(tab, "诊断与可视化工具")
        t1.pack(fill="x", pady=(0, 8))
        r1 = tk.Frame(t1, bg=BG_CARD)
        r1.pack(fill="x", pady=4)
        self._make_btn(r1, "✅ 验证 LeRobot 安装", self._cmd_verify_install, bg=ACCENT_GREEN, hover=ACCENT_GREEN_HOVER).pack(
            side="left", padx=(0, 8)
        )
        self._make_btn(r1, "📊 可视化本地数据集", self._cmd_viz_dataset, bg=ACCENT_BLUE, hover=ACCENT_BLUE_HOVER).pack(
            side="left", padx=(0, 8)
        )
        self._make_btn(r1, "🔬 模型均值坍缩自检", self._cmd_check_norm_stats, bg="#7C3AED", hover="#6D28D9").pack(side="left")

        t2 = self._create_card(tab, "依赖维护 & 快捷打开目录")
        t2.pack(fill="x")
        r2 = tk.Frame(t2, bg=BG_CARD)
        r2.pack(fill="x", pady=4)
        self._make_btn(
            r2, "📦 补装基础+采集依赖", lambda: self._cmd_pip_extras("nexarm,hardware,dataset,viz"), bg="#475569", hover="#334155"
        ).pack(side="left", padx=(0, 8))
        self._make_btn(
            r2,
            "📦 补装完整训练依赖",
            lambda: self._cmd_pip_extras("nexarm,hardware,dataset,viz,training"),
            bg="#475569",
            hover="#334155",
        ).pack(side="left", padx=(0, 8))
        self._make_btn(r2, "⚡ 重装 CUDA PyTorch (cu128)", self._cmd_reinstall_cuda_torch, bg=ACCENT_AMBER, hover="#B45309").pack(
            side="left"
        )

        r3 = tk.Frame(t2, bg=BG_CARD)
        r3.pack(fill="x", pady=(8, 0))
        for lbl, path in [
            ("📂 摄像头抓拍目录", core.CAPTURED_IMAGES_DIR),
            ("📂 数据集缓存目录", core.HF_LEROBOT_CACHE),
            ("📂 模型输出目录", core.OUTPUTS_DIR),
            ("📂 轨迹保存目录", core.TRAJECTORIES_DIR),
        ]:
            self._make_btn(
                r3,
                lbl,
                lambda p=path: core.open_in_file_manager(p),
                bg="#64748B",
                hover="#475569",
                track_busy=False,
            ).pack(side="left", padx=(0, 8))

    # ------------------------------------------------------------------------
    # 底部实时日志终端
    # ------------------------------------------------------------------------

    def _build_console(self) -> None:
        wrap = tk.Frame(self.root, bg=BG_CANVAS)
        wrap.pack(fill="both", expand=False, padx=12, pady=(0, 10))

        bar = tk.Frame(wrap, bg=BG_CANVAS)
        bar.pack(fill="x", pady=(0, 4))

        self.lbl_run_status = tk.Label(
            bar, textvariable=self.var_run_status, bg=BG_CANVAS, fg=ACCENT_GREEN, font=(FONT_FAMILY, 9, "bold")
        )
        self.lbl_run_status.pack(side="left")

        self.btn_stop = self._make_btn(
            bar, "⏹ 停止当前任务", self._cmd_stop_task, bg=ACCENT_RED, hover=ACCENT_RED_HOVER, track_busy=False
        )
        self.btn_stop.configure(state="disabled")
        self.btn_stop.pack(side="right")

        self._make_btn(
            bar, "🧹 清空日志", self._clear_console, bg="#64748B", hover="#475569", track_busy=False
        ).pack(side="right", padx=(0, 8))

        box = tk.Frame(wrap, bg=BG_CONSOLE, bd=1, relief="solid")
        box.pack(fill="both", expand=True)

        self.console = tk.Text(
            box,
            height=11,
            bg=BG_CONSOLE,
            fg="#E2E8F0",
            insertbackground="#E2E8F0",
            font=(MONO_FAMILY, 9),
            wrap="word",
            bd=0,
            padx=8,
            pady=6,
            state="disabled",
        )
        sb = ttk.Scrollbar(box, orient="vertical", command=self.console.yview)
        self.console.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.console.pack(side="left", fill="both", expand=True)

        self.console.tag_configure("info", foreground="#38BDF8")
        self.console.tag_configure("ok", foreground="#34D399")
        self.console.tag_configure("warn", foreground="#FBBF24")
        self.console.tag_configure("err", foreground="#F87171")
        self.console.tag_configure("cmd", foreground="#A78BFA")

    # ------------------------------------------------------------------------
    # 日志与后台任务管理
    # ------------------------------------------------------------------------

    def _log(self, text: str, tag: str = "") -> None:
        self._log_queue.put((text, tag))

    def _clear_console(self) -> None:
        self.console.configure(state="normal")
        self.console.delete("1.0", "end")
        self.console.configure(state="disabled")

    def _poll_log_queue(self) -> None:
        try:
            while True:
                text, tag = self._log_queue.get_nowait()
                self.console.configure(state="normal")
                if tag:
                    self.console.insert("end", text, tag)
                else:
                    self.console.insert("end", text)
                self.console.see("end")
                self.console.configure(state="disabled")
        except queue.Empty:
            pass
        self.root.after(60, self._poll_log_queue)

    def _set_busy(self, busy: bool, title: str = "", *, is_recording: bool = False) -> None:
        state = "disabled" if busy else "normal"
        for btn in self._action_buttons:
            try:
                btn.configure(state=state)
            except Exception:
                pass
        self.btn_stop.configure(state="normal" if busy else "disabled")
        self.btn_stop_record.configure(state="normal" if (busy and is_recording) else "disabled")
        if busy:
            self.var_run_status.set(f"● 运行中：{title}")
            self.lbl_run_status.configure(fg=ACCENT_AMBER)
        else:
            self.var_run_status.set("● 空闲就绪")
            self.lbl_run_status.configure(fg=ACCENT_GREEN)

    def _run_subprocess(
        self,
        cmd: list[str],
        title: str,
        *,
        on_done: Callable[[int, str], None] | None = None,
        stop_file: Path | None = None,
        is_recording: bool = False,
    ) -> None:
        with self._proc_lock:
            if self._current_proc is not None and self._current_proc.poll() is None:
                messagebox.showwarning("任务正在运行", f"当前正在执行：{self._current_title}\n请先点击「停止当前任务」或等待完成。")
                return

        self._set_busy(True, title, is_recording=is_recording)
        self._current_title = title
        self._current_stop_file = stop_file
        self._log(f"\n═══ {title} ═══\n$ {' '.join(cmd)}\n", "cmd")

        def _worker() -> None:
            env = core.build_conda_subproc_env(self.env_probe)
            env["PYTHONUNBUFFERED"] = "1"
            collected: list[str] = []
            rc = -1
            try:
                creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(core.FINSH_ROOT),
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    creationflags=creationflags,
                )
                with self._proc_lock:
                    self._current_proc = proc

                assert proc.stdout is not None
                for raw_line in proc.stdout:
                    collected.append(raw_line)
                    line = raw_line.replace("\r", "\n")
                    tag = ""
                    if "⚠️" in line or "[警告]" in line or "[提示]" in line or "[软限位保护]" in line:
                        tag = "warn"
                    elif "[错误]" in line or "Error" in line or "Traceback" in line or "[失败]" in line:
                        tag = "err"
                    elif "✓" in line or "完成" in line:
                        tag = "ok"
                    self._log(line, tag)
                rc = proc.wait()
            except Exception as exc:
                self._log(f"[执行异常] {exc}\n", "err")
            finally:
                with self._proc_lock:
                    self._current_proc = None
                    sf = self._current_stop_file
                    self._current_stop_file = None
                if sf is not None:
                    try:
                        sf.unlink(missing_ok=True)
                    except Exception:
                        pass
                full_out = "".join(collected)
                self._log(
                    f"[{('完成' if rc == 0 else f'退出码 {rc}')}] {title}\n",
                    "ok" if rc == 0 else "warn",
                )
                self.root.after(0, lambda: self._on_task_finished(rc, full_out, on_done))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_task_finished(
        self, rc: int, output: str, on_done: Callable[[int, str], None] | None
    ) -> None:
        self._set_busy(False)
        self._refresh_all_state(log_it=False)
        if on_done is not None:
            on_done(rc, output)

    def _run_in_new_terminal(self, cmd: list[str], title: str) -> None:
        """在独立控制台窗口启动需要实时键盘交互的命令（如 lerobot_record / 示教向导）。"""
        env = core.build_conda_subproc_env(self.env_probe)
        self._log(f"\n═══ 已在新终端窗口启动：{title} ═══\n$ {' '.join(cmd)}\n", "info")
        try:
            if os.name == "nt":
                subprocess.Popen(
                    cmd,
                    cwd=str(core.FINSH_ROOT),
                    env=env,
                    creationflags=subprocess.CREATE_NEW_CONSOLE,
                )
            else:
                subprocess.Popen(cmd, cwd=str(core.FINSH_ROOT), env=env)
        except Exception as exc:
            messagebox.showerror("启动失败", str(exc))

    def _cmd_stop_task(self) -> None:
        with self._proc_lock:
            proc = self._current_proc
            sf = self._current_stop_file

        if sf is not None:
            try:
                sf.write_text("stop", encoding="utf-8")
                self._log("已发送优雅停止录制信号，等待保存轨迹...\n", "warn")
                return
            except Exception:
                pass

        if proc is None or proc.poll() is not None:
            return

        self._log("正在优雅停止当前任务（触发安全清理与力矩保护）...\n", "warn")
        try:
            if os.name == "nt":
                proc.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                proc.send_signal(signal.SIGINT)
        except Exception:
            try:
                proc.terminate()
            except Exception:
                pass

        def _force_kill_later() -> None:
            time.sleep(2.5)
            if proc.poll() is None:
                self._log("任务未及时退出，执行强制终止...\n", "err")
                try:
                    proc.kill()
                except Exception:
                    pass

        threading.Thread(target=_force_kill_later, daemon=True).start()

    # ------------------------------------------------------------------------
    # 状态刷新
    # ------------------------------------------------------------------------

    def _refresh_all_state(self, *, log_it: bool = False) -> None:
        tele = core.read_nexarm_yaml(core.TELEOP_YAML)
        sort_cfg = core._load_sorting_json()
        trajs = core._list_saved_trajectories()
        datasets = core.discover_local_datasets()
        policies = core.discover_trained_policies()

        gpu_txt = self.gpu_info.summary() if self.gpu_info else "无独立 NVIDIA GPU"
        cuda_txt = f"PyTorch {self.env_probe.torch_version} | CUDA={'ON' if self.env_probe.cuda_available else 'OFF'}"
        self.var_status_env.set(f"Conda: {self.env_probe.env_name} (Py {self.env_probe.python_version})  |  {cuda_txt}  |  {gpu_txt}")

        j_limits = sort_cfg.get("joint_limits")
        id2_max = j_limits[1][1] if (isinstance(j_limits, list) and len(j_limits) >= 2 and len(j_limits[1]) == 2) else 3120
        self.var_status_hw.set(
            f"从臂: {tele.follower_port}   |   主臂: {tele.leader_port}   |   "
            f"摄像头: front={tele.front_cam or '-'}, wrist={tele.wrist_cam or '-'}   |   "
            f"软限位: ID2≤{id2_max}   |   轨迹: {len(trajs)} 条   |   模型: {len(policies)} 个"
        )

        # 更新轨迹下拉框
        traj_names = [t["name"] for t in trajs]
        if "lightbox" not in traj_names:
            traj_names.insert(0, "lightbox")
        self.cmb_traj.configure(values=traj_names)
        if self.var_traj_name.get() not in traj_names:
            self.var_traj_name.set(traj_names[0])

        # 更新数据集与模型下拉框
        ds_ids = [d.repo_id for d in datasets]
        self.cmb_train_ds.configure(values=ds_ids)
        if ds_ids and self.var_train_repo.get() not in ds_ids:
            self.var_train_repo.set(ds_ids[0])
        self.lbl_datasets_info.configure(
            text=f"本地已发现数据集 ({len(datasets)} 个): " + (", ".join(ds_ids[:5]) if ds_ids else "暂无（开始采集后自动出现）")
        )

        pol_labels = [p.label for p in policies]
        self.cmb_roll_policy.configure(values=pol_labels)
        self.cmb_finetune.configure(values=["", *pol_labels])
        if pol_labels and not Path(core.FINSH_ROOT / self.var_roll_policy.get()).exists():
            self.var_roll_policy.set(pol_labels[0])

        if log_it:
            self._log("状态已刷新。\n", "info")

        saved_sync = str(sort_cfg.get("sync_mode") or self._sync_mode).lower()
        if saved_sync in ("pc", "espnow"):
            self._sync_mode = saved_sync
            self._apply_sync_mode_ui()

    # ------------------------------------------------------------------------
    # Tab 1 命令回调（快速测试 / 轨迹 / 夹爪 / 读关节）
    # ------------------------------------------------------------------------

    def _py(self) -> str:
        return str(self.env_probe.python_exe)

    def _cmd_test_leader(self) -> None:
        port = self.var_leader_port.get().strip()
        amp = self.var_leader_amp.get().strip()
        if not messagebox.askyesno(
            "安全确认 - 小幅度测试主臂",
            f"即将对主臂 ({port}) 临时上力矩执行小幅微动（±{amp} ticks），结束后自动释放力矩。\n\n请放开主臂并确认周围无障碍，是否继续？",
        ):
            return
        self._run_subprocess(
            [self._py(), str(core.QUICK_TEST_SCRIPT), "test-leader", f"--port={port}", f"--amplitude={amp or '140'}", "-y"],
            f"小幅度测试主臂 ({port})",
        )

    def _cmd_test_follower(self) -> None:
        port = self.var_follower_port.get().strip()
        amp = self.var_follower_amp.get().strip()
        if not messagebox.askyesno(
            "安全确认 - 小幅度测试从臂",
            f"即将对从臂 ({port}) 执行夹爪微开合 + 手腕/底座微摆（±{amp} ticks），全程保持力矩防下坠。\n\n请确认 12V 电源已通且工作区无障碍，是否继续？",
        ):
            return
        self._run_subprocess(
            [self._py(), str(core.QUICK_TEST_SCRIPT), "test-follower", f"--port={port}", f"--amplitude={amp or '180'}", "-y"],
            f"小幅度测试从臂 ({port})",
        )

    def _cmd_read_joints(self) -> None:
        f_port = self.var_follower_port.get().strip()
        l_port = self.var_leader_port.get().strip()
        cmd = [self._py(), str(core.QUICK_TEST_SCRIPT), "read-joints", f"--port={f_port}", f"--leader-port={l_port}", "--json"]

        def _on_done(_rc: int, out: str) -> None:
            for line in reversed(out.splitlines()):
                line = line.strip()
                if line.startswith("{") and line.endswith("}"):
                    try:
                        data = json.loads(line)
                        self._update_joint_table(data)
                        return
                    except Exception:
                        pass

        self._run_subprocess(cmd, "纯只读检测主/从臂 6 轴状态", on_done=_on_done)

    def _update_joint_table(self, data: dict[str, Any]) -> None:
        l_raw = data.get("leader_raw")
        l_map = data.get("leader_mapped")
        f_pos = data.get("follower_pos")
        names = data.get("joint_names") or [x[1] for x in core.SERVO_ID_GUIDE]

        for idx, name in enumerate(names):
            r_txt = str(l_raw[idx]) if l_raw is not None else "-"
            m_txt = str(l_map[idx]) if l_map is not None else "-"
            f_txt = str(f_pos[idx]) if f_pos is not None else "-"
            d_txt = f"{l_map[idx] - f_pos[idx]:+d}" if (l_map is not None and f_pos is not None) else "-"
            self.joint_tree.item(str(idx + 1), values=(idx + 1, name, r_txt, m_txt, f_txt, d_txt))

        l_st = f"主臂 {data.get('leader_port')}: {data.get('leader_status')}"
        f_st = f"从臂 {data.get('follower_port')}: {data.get('follower_status')}"
        ts = datetime.now().strftime("%H:%M:%S")
        self.var_joint_summary.set(f"[{ts}] {l_st}   |   {f_st}")

    def _cmd_play_traj(self, *, reverse: bool) -> None:
        name = self.var_traj_name.get().strip() or "lightbox"
        port = self.var_follower_port.get().strip()
        speed = self.var_traj_speed.get().strip() or "0.8"
        grip = self.var_traj_gripper.get().strip() or "recorded"
        dir_txt = "反向原路退出" if reverse else "正向回放进入"

        if not (core.TRAJECTORIES_DIR / f"{name}.json").is_file():
            messagebox.showinfo("尚未录制轨迹", f"未找到轨迹 `{name}`，请先点击「🔴 开始录制完整轨迹」。")
            return
        if not messagebox.askyesno(
            f"安全确认 - {dir_txt}",
            f"即将{dir_txt}轨迹 `{name}`（从臂 {port}，倍速 {speed}x，夹爪={grip}）。\n\n"
            "请确认：\n1. 从臂未开启 ESP-NOW 无线同步（或主臂已关机）\n2. 桌面与灯箱路径无障碍\n\n是否开始？",
        ):
            return

        cmd = [
            self._py(),
            str(core.QUICK_TEST_SCRIPT),
            "play-traj",
            f"--name={name}",
            f"--port={port}",
            f"--speed={speed}",
            f"--gripper={grip}",
            "-y",
        ]
        if reverse:
            cmd.append("--reverse")
        self._run_subprocess(cmd, f"{dir_txt}轨迹 ({name})")

    def _cmd_record_traj(self) -> None:
        name = self.var_rec_traj_name.get().strip() or "lightbox"
        mode = self.var_rec_traj_mode.get().strip() or "teleop"
        rec_fps = self.var_rec_traj_fps.get().strip() or "60"
        f_port = self.var_follower_port.get().strip()
        l_port = self.var_leader_port.get().strip()

        tip = (
            f"将以【{mode}】模式、目标 {rec_fps} Hz 录制完整轨迹 `{name}`。\n\n"
            "点击「确定」后从臂会先平滑对齐起点并立即开始录制；\n"
            "移动到目标位置后，点击界面上的红色「⏹ 停止录制并保存」按钮即可保存！"
        )
        if mode == "follower":
            tip = "⚠️ 安全提醒：手扶录制会临时释放从臂力矩，请先双手托住从臂！\n\n" + tip
        if not messagebox.askyesno("开始录制完整轨迹", tip):
            return

        stop_file = Path(tempfile.gettempdir()) / f"nexarm_stop_{int(time.time() * 1000)}.flag"
        stop_file.unlink(missing_ok=True)
        cmd = [
            self._py(),
            str(core.QUICK_TEST_SCRIPT),
            "record-traj",
            f"--name={name}",
            f"--mode={mode}",
            f"--fps={rec_fps}",
            f"--port={f_port}",
            f"--leader-port={l_port}",
            f"--stop-file={stop_file}",
            "-y",
        ]
        self._run_subprocess(cmd, f"录制完整轨迹 ({name} / {mode} @ {rec_fps}Hz)", stop_file=stop_file, is_recording=True)

    def _cmd_move_pose(self, pose_name: str) -> None:
        port = self.var_follower_port.get().strip()
        cfg = core._load_sorting_json()
        if not (cfg.get("poses") or {}).get(pose_name):
            messagebox.showinfo("点位尚未标定", f"点位 `{pose_name}` 尚未标定。\n建议先录制完整轨迹（会自动写入起点/终点）或在终端中标定。")
            return
        if not messagebox.askyesno(
            f"安全确认 - 移至 {pose_name}",
            f"即将单点自动限速平滑移动从臂 ({port}) 至 `{pose_name}`（夹爪保持当前状态）。\n\n确认路径无障碍？",
        ):
            return
        self._run_subprocess(
            [self._py(), str(core.QUICK_TEST_SCRIPT), "move-pose", f"--pose={pose_name}", f"--port={port}", "--gripper=keep", "-y"],
            f"平滑移至 {pose_name}",
        )

    def _cmd_gripper(self, action: str) -> None:
        port = self.var_follower_port.get().strip()
        cmd = [self._py(), str(core.QUICK_TEST_SCRIPT), "gripper", f"--action={action}", f"--port={port}"]
        if action == "set":
            cmd.append(f"--value={self.var_gripper_slider.get()}")
        self._run_subprocess(cmd, f"从臂夹爪控制 ({action})")

    def _apply_sync_mode_ui(self) -> None:
        if self._sync_mode == "espnow":
            self.sync_banner_frame.configure(bg=ACCENT_AMBER_BG, highlightbackground="#F59E0B")
            self.lbl_sync_banner.configure(bg=ACCENT_AMBER_BG, fg=ACCENT_AMBER_FG)
            self.var_sync_banner.set(
                "📡 当前模式：ESP-NOW 无线主从同步（主臂直接无线控制从臂；用电脑回放/推理前请点右侧切回 PC 模式）"
            )
            self.btn_toggle_sync.configure(
                text="💻 切换为 PC 控制（关闭无线同步）",
                bg=ACCENT_AMBER,
                activebackground="#B45309",
            )
            self.btn_toggle_sync.bind("<Enter>", lambda _e: self.btn_toggle_sync.configure(bg="#B45309") if self.btn_toggle_sync["state"] != "disabled" else None)
            self.btn_toggle_sync.bind("<Leave>", lambda _e: self.btn_toggle_sync.configure(bg=ACCENT_AMBER) if self.btn_toggle_sync["state"] != "disabled" else None)
        else:
            self.sync_banner_frame.configure(bg="#EFF6FF", highlightbackground="#3B82F6")
            self.lbl_sync_banner.configure(bg="#EFF6FF", fg="#1E3A8A")
            self.var_sync_banner.set(
                "💻 当前模式：PC 独立控制（ESP-NOW 无线同步已关闭，可安全回放轨迹与模型推理）"
            )
            self.btn_toggle_sync.configure(
                text="📡 切换为 ESP-NOW 主从同步",
                bg=ACCENT_BLUE,
                activebackground=ACCENT_BLUE_HOVER,
            )
            self.btn_toggle_sync.bind("<Enter>", lambda _e: self.btn_toggle_sync.configure(bg=ACCENT_BLUE_HOVER) if self.btn_toggle_sync["state"] != "disabled" else None)
            self.btn_toggle_sync.bind("<Leave>", lambda _e: self.btn_toggle_sync.configure(bg=ACCENT_BLUE) if self.btn_toggle_sync["state"] != "disabled" else None)

    def _cmd_toggle_sync_mode(self) -> None:
        port = self.var_follower_port.get().strip()
        target = "off" if self._sync_mode == "espnow" else "espnow"
        if target == "espnow":
            if not messagebox.askyesno(
                "切换为 ESP-NOW 无线主从同步模式",
                f"将把从臂 ({port}) 切换为【ESP-NOW 无线主从同步模式】（约 5~6 秒，蜂鸣器嘀嘀两声确认）。\n\n"
                "⚠️ 注意：固件退出同步示教初始化时从臂会轻微归中，并立即跟随主臂姿态，请确认工作区无障碍且主臂已摆到安全姿态！\n\n是否切换？",
            ):
                return
            title = f"切换为 ESP-NOW 无线主从同步 ({port})"
            next_state = "espnow"
        else:
            if not messagebox.askyesno(
                "切换为 PC 控制模式（关闭无线同步）",
                f"将对从臂 ({port}) 执行复位重启，恢复默认 WiFi AP 模式（关闭 ESP-NOW，保持力矩不掉臂），并在约 5~6 秒后自动重新进入纯净 LeRobot 桥接模式。\n\n是否切换？",
            ):
                return
            title = f"关闭无线同步 -> PC 控制模式 ({port})"
            next_state = "pc"

        def _on_done(rc: int, _out: str) -> None:
            if rc == 0:
                self._sync_mode = next_state
                self._apply_sync_mode_ui()

        l_port = self.var_leader_port.get().strip()
        cmd = [self._py(), str(core.QUICK_TEST_SCRIPT), "sync-mode", f"--mode={target}", f"--port={port}"]
        if target == "espnow" and l_port:
            cmd.append(f"--leader-port={l_port}")
        self._run_subprocess(
            cmd,
            title,
            on_done=_on_done,
        )

    def _cmd_save_current_pose(self, pose_name: str) -> None:
        port = self.var_follower_port.get().strip()
        self._run_subprocess(
            [self._py(), str(core.QUICK_TEST_SCRIPT), "save-current-pose", f"--pose={pose_name}", f"--port={port}"],
            f"保存当前姿态为 {pose_name}",
        )

    def _cmd_torque(self, enable: bool) -> None:
        port = self.var_follower_port.get().strip()
        if not enable:
            if not messagebox.askyesno(
                "安全确认 - 释放从臂力矩",
                f"即将释放从臂 ({port}) 全部 6 个舵机力矩！\n\n⚠️ 请确认从臂已落回底座休息位，或已用手托住机械臂，防止下坠！\n\n是否继续？",
            ):
                return
        self._run_subprocess(
            [self._py(), str(core.QUICK_TEST_SCRIPT), "torque", f"--state={'on' if enable else 'off'}", f"--port={port}", "-y"],
            f"{'锁止' if enable else '释放'}从臂力矩 ({port})",
        )

    # ------------------------------------------------------------------------
    # Tab 2: 遥操作 & 数据采集
    # ------------------------------------------------------------------------

    def _cmd_teleop(self) -> None:
        mode = self.var_teleop_mode.get()
        f_port = self.var_follower_port.get().strip()
        l_port = self.var_leader_port.get().strip()
        front = self.var_front_cam.get().strip()
        wrist = self.var_wrist_cam.get().strip()
        fps = self.var_fps.get().strip() or "30"
        disp = "true" if self.var_teleop_display.get() else "false"

        if mode == "yaml":
            cmd = [self._py(), "-m", "lerobot.scripts.lerobot_teleoperate", "--config_path=examples/nexarm/teleoperate.yaml", f"--display_data={disp}"]
        else:
            cmd = [
                self._py(),
                "-m",
                "lerobot.scripts.lerobot_teleoperate",
                "--robot.type=nexarm_follower",
                f"--robot.port={f_port}",
                "--robot.id=my_nexarm_follower",
                "--teleop.type=nexarm_leader",
                f"--teleop.port={l_port}",
                "--teleop.id=my_nexarm_leader",
                f"--fps={fps}",
                f"--display_data={disp}",
            ]
            if mode == "wrist":
                cam_json = json.dumps({"wrist": {"type": "opencv", "index_or_path": int(wrist) if wrist.isdigit() else wrist, "width": 640, "height": 480, "fps": int(fps)}})
                cmd.append(f"--robot.cameras={cam_json}")
            elif mode == "dual":
                cam_json = json.dumps(
                    {
                        "front": {"type": "opencv", "index_or_path": int(front) if front.isdigit() else front, "width": 640, "height": 480, "fps": int(fps)},
                        "wrist": {"type": "opencv", "index_or_path": int(wrist) if wrist.isdigit() else wrist, "width": 640, "height": 480, "fps": int(fps)},
                    }
                )
                cmd.append(f"--robot.cameras={cam_json}")

        self._run_subprocess(cmd, f"主从遥操作 ({mode})")

    def _cmd_record(self) -> None:
        repo = self.var_rec_repo.get().strip() or "local/nexarm_pick"
        num_ep = self.var_rec_episodes.get().strip() or "50"
        ep_t = self.var_rec_ep_time.get().strip() or "10"
        rst_t = self.var_rec_reset_time.get().strip() or "5"
        task = self.var_rec_task.get().strip() or "pick up the jade stone"
        disp = "true" if self.var_rec_display.get() else "false"
        resume = self.var_rec_resume.get()

        core.update_nexarm_yaml(
            core.RECORD_YAML,
            repo_id=repo,
            num_episodes=int(num_ep) if num_ep.isdigit() else None,
            episode_time_s=int(ep_t) if ep_t.isdigit() else None,
            reset_time_s=int(rst_t) if rst_t.isdigit() else None,
            single_task=task,
            display_data=self.var_rec_display.get(),
        )
        cmd = [
            self._py(),
            "-m",
            "lerobot.scripts.lerobot_record",
            "--config_path=examples/nexarm/record.yaml",
            f"--dataset.repo_id={repo}",
            f"--dataset.num_episodes={num_ep}",
            f"--dataset.episode_time_s={ep_t}",
            f"--dataset.reset_time_s={rst_t}",
            f"--dataset.single_task={task}",
            f"--display_data={disp}",
            "--dataset.push_to_hub=false",
        ]
        if resume:
            cmd.append("--resume=true")
        self._run_in_new_terminal(cmd, f"采集示范数据集 ({repo})")

    # ------------------------------------------------------------------------
    # Tab 3: 模型训练 & 推理
    # ------------------------------------------------------------------------

    def _cmd_train(self) -> None:
        repo = self.var_train_repo.get().strip()
        if not repo:
            messagebox.showwarning("参数不完整", "请填写或选择数据集 repo_id。")
            return
        policy = self.var_train_policy.get().strip() or "act"
        out_dir = self.var_train_output.get().strip() or "outputs/train/nexarm_act"
        bs = self.var_train_bs.get().strip() or "16"
        workers = self.var_train_workers.get().strip() or "2"
        steps = self.var_train_steps.get().strip() or "100000"
        save_freq = self.var_train_save_freq.get().strip() or "20000"
        finetune = self.var_train_finetune.get().strip()

        policy_arg = f"--policy.path={finetune}" if finetune else f"--policy.type={policy}"
        cmd = [
            self._py(),
            "-m",
            "lerobot.scripts.lerobot_train",
            f"--dataset.repo_id={repo}",
            policy_arg,
            f"--policy.use_amp={'true' if self.var_train_amp.get() else 'false'}",
            f"--dataset.image_transforms.enable={'true' if self.var_train_aug.get() else 'false'}",
            f"--output_dir={out_dir}",
            f"--batch_size={bs}",
            f"--num_workers={workers}",
            f"--steps={steps}",
            f"--save_freq={save_freq}",
            "--policy.push_to_hub=false",
            "--trackio.enable=false",
        ]
        self._run_subprocess(cmd, f"训练策略模型 ({policy} on {repo})")

    def _cmd_rollout(self) -> None:
        policy_path = self.var_roll_policy.get().strip()
        if not policy_path:
            messagebox.showwarning("未选择模型", "请选择或输入 pretrained_model 路径。")
            return
        if not messagebox.askyesno("安全确认 - 真机模型推理", f"即将加载模型 `{policy_path}` 控制从臂推理。\n\n请确认主臂已关闭、工作区无障碍，是否继续？"):
            return

        inf = core.read_nexarm_yaml(core.INFERENCE_YAML)
        conflict_dir = core.EVAL_OUTPUTS_DIR / inf.repo_id
        if conflict_dir.exists() and messagebox.askyesno("清理旧推理目录", f"检测到残留目录 {conflict_dir}，可能导致 FileExistsError，是否先删除？"):
            shutil.rmtree(conflict_dir, ignore_errors=True)

        cmd = [
            self._py(),
            "-m",
            "lerobot.scripts.lerobot_rollout",
            "--config_path=examples/nexarm/inference.yaml",
            f"--policy.path={policy_path}",
            f"--strategy.type={self.var_roll_strategy.get().strip() or 'sentry'}",
            f"--device={self.var_roll_device.get().strip() or 'cuda'}",
            f"--duration={self.var_roll_duration.get().strip() or '30'}",
            f"--display_data={'true' if self.var_roll_display.get() else 'false'}",
        ]
        try:
            mr = float(self.var_roll_max_rel.get().strip())
            if mr > 0:
                cmd.append(f"--robot.max_relative_target={mr}")
        except ValueError:
            pass
        na = self.var_roll_n_act.get().strip()
        if na.isdigit() and int(na) > 0:
            cmd.append(f"--policy.n_action_steps={int(na)}")

        self._run_subprocess(cmd, f"真机模型推理 ({policy_path})")

    # ------------------------------------------------------------------------
    # Tab 4: 玉石后端联动分拣
    # ------------------------------------------------------------------------

    def _cmd_save_sorting_cfg(self) -> None:
        cfg = core._load_sorting_json()
        cfg["backend_url"] = self.var_sort_url.get().strip().rstrip("/")
        try:
            cfg["confidence_threshold"] = max(0.0, min(1.0, float(self.var_sort_thr.get().strip())))
        except ValueError:
            pass
        cfg["classify_camera"] = self.var_sort_cam.get().strip() or "wrist"
        cfg["classify_mode"] = self.var_sort_mode.get().strip() or "after"
        roi_raw = self.var_sort_roi.get().strip()
        if not roi_raw or roi_raw.lower() in ("none", "null", "off"):
            cfg["classify_roi"] = None
        else:
            parts = [p.strip() for p in roi_raw.split(",")]
            if len(parts) == 4 and all(p.lstrip("-").isdigit() for p in parts):
                cfg["classify_roi"] = [int(p) for p in parts]
        try:
            cfg["pick_seconds"] = max(1.0, float(self.var_sort_pick_s.get().strip()))
        except ValueError:
            pass
        cfg["report_sorting"] = self.var_sort_report.get()
        core._save_sorting_json(cfg)
        self._log(f"✓ 已保存联动参数到 {core.SORTING_BINS_JSON}\n", "ok")
        self._refresh_all_state()

    def _cmd_check_backend(self) -> None:
        self._run_subprocess(
            [self._py(), str(core.JADE_SORTING_SCRIPT), f"--backend-url={self.var_sort_url.get().strip()}", "check-backend"],
            "检测 gem-ai 后端连接",
        )

    def _cmd_classify_once(self) -> None:
        cmd = [
            self._py(),
            str(core.JADE_SORTING_SCRIPT),
            f"--backend-url={self.var_sort_url.get().strip()}",
            "classify-once",
            f"--camera={self.var_sort_cam.get().strip() or 'wrist'}",
        ]
        roi = self.var_sort_roi.get().strip()
        if roi:
            cmd.append(f"--roi={roi}")
        self._run_subprocess(cmd, "单帧拍照调用 /api/predict_image")

    def _cmd_teach_bins(self) -> None:
        use_leader = messagebox.askyesno("选择示教方式", "是否通过拖动【主臂】示教料筐点位？\n选「是」不释放从臂力矩更安全；选「否」则手扶从臂示教。")
        cmd = [self._py(), str(core.JADE_SORTING_SCRIPT), "teach-poses"]
        if use_leader:
            cmd.append("--use-leader")
        self._run_in_new_terminal(cmd, "示教 6 料筐点位向导")

    def _cmd_test_bin(self) -> None:
        bid = self.var_sort_bin.get().strip() or "Jade"
        if not messagebox.askyesno("安全确认 - 空载测试料筐", f"即将平滑移动从臂测试料筐 `{bid}` 投放与复位动作，确认桌面无障碍？"):
            return
        self._run_subprocess(
            [self._py(), str(core.JADE_SORTING_SCRIPT), "test-bin", f"--bin={bid}", "-y"],
            f"空载测试料筐 ({bid})",
        )

    def _cmd_run_jade_sorting(self) -> None:
        policy_path = self.var_roll_policy.get().strip()
        if not policy_path:
            messagebox.showwarning("未选择 ACT 模型", "请先在「模型训练 & 推理」标签页选择 ACT pretrained_model 路径。")
            return
        cmd = [
            self._py(),
            str(core.JADE_SORTING_SCRIPT),
            f"--backend-url={self.var_sort_url.get().strip()}",
            "run",
            f"--policy-path={policy_path}",
            f"--classify-mode={self.var_sort_mode.get().strip() or 'after'}",
            f"--classify-camera={self.var_sort_cam.get().strip() or 'wrist'}",
            f"--pick-seconds={self.var_sort_pick_s.get().strip() or '8.0'}",
            "--report-sorting" if self.var_sort_report.get() else "--no-report-sorting",
        ]
        if self.var_sort_dry_run.get():
            cmd.append("--dry-run")
        self._run_in_new_terminal(cmd, "玉石后端联动闭环分拣")

    # ------------------------------------------------------------------------
    # Tab 5: 硬件与 YAML 配置
    # ------------------------------------------------------------------------

    def _cmd_auto_probe_ports(self) -> None:
        self._set_busy(True, "免拔线智能识别串口")
        self._log("\n═══ 正在免拔线探测所有 COM 串口（识别主臂 / 从臂）... ═══\n", "cmd")

        def _worker() -> None:
            results = core.auto_probe_nexarm_ports(self.env_probe)
            self.root.after(0, lambda: self._on_probe_ports_done(results))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_probe_ports_done(self, results: list[dict[str, Any]]) -> None:
        self._set_busy(False)
        if not results:
            self._log("未发现可用串口，请检查 USB 线连接。\n", "warn")
            return
        found_f: str | None = None
        found_l: str | None = None
        for r in results:
            role = r.get("role")
            port = str(r.get("port", ""))
            detail = str(r.get("detail", ""))
            if role == "follower":
                found_f = port
                self._log(f"  ✓ 从臂 (Follower): {port}  pos={r.get('positions')}  ({detail})\n", "ok")
            elif role == "leader":
                found_l = port
                self._log(f"  ✓ 主臂 (Leader)  : {port}  pos={r.get('positions')}  ({detail})\n", "ok")
            else:
                self._log(f"  - 其他设备       : {port}  ({detail})\n", "")

        if found_f:
            self.var_follower_port.set(found_f)
        if found_l:
            self.var_leader_port.set(found_l)
        if found_f or found_l:
            if messagebox.askyesno(
                "识别成功 - 是否同步 YAML",
                f"已自动识别：\n  从臂 (Follower): {found_f or '未检测到'}\n  主臂 (Leader):   {found_l or '未检测到'}\n\n是否立即同步写入全部 YAML 配置文件？",
            ):
                self._cmd_save_yamls()

    def _cmd_find_cameras(self) -> None:
        self._run_subprocess(
            [self._py(), "-m", "lerobot.scripts.lerobot_find_cameras", "opencv"],
            "扫描 OpenCV 摄像头 ID",
        )

    def _cmd_save_yamls(self) -> None:
        f_port = self.var_follower_port.get().strip()
        l_port = self.var_leader_port.get().strip()
        front = self.var_front_cam.get().strip()
        wrist = self.var_wrist_cam.get().strip()
        fps_str = self.var_fps.get().strip()

        updated = core.sync_hardware_to_all_yamls(
            follower_port=f_port,
            leader_port=l_port,
            front_cam=front,
            wrist_cam=wrist,
            fps=int(fps_str) if fps_str.isdigit() else None,
        )
        if core.update_nexarm_yaml(core.TELEOP_YAML, display_data=self.var_teleop_display.get()):
            if core.TELEOP_YAML.name not in updated:
                updated.append(core.TELEOP_YAML.name)

        self._log(
            f"✓ 已同步配置文件：{', '.join(updated) if updated else '无变更（已一致）'}\n",
            "ok",
        )
        self._refresh_all_state()

    def _cmd_save_limits(self) -> None:
        cfg = core._load_sorting_json()
        j_limits = cfg.get("joint_limits")
        if not (isinstance(j_limits, list) and len(j_limits) == 6):
            j_limits = [[0, 4095], [500, 3120], [800, 3500], [500, 3600], [0, 4095], [1195, 2833]]
        try:
            id2_hi = max(1500, min(4095, int(self.var_id2_limit.get().strip())))
            j_limits[1][1] = id2_hi
            self.var_id2_limit.set(str(id2_hi))
        except ValueError:
            pass
        try:
            og = max(1195, min(2833, int(self.var_open_gripper.get().strip())))
            cfg["open_gripper"] = og
            self.var_open_gripper.set(str(og))
        except ValueError:
            pass
        cfg["joint_limits"] = j_limits
        core._save_sorting_json(cfg)
        self._log(f"✓ 已保存软限位 ID2≤{j_limits[1][1]}，默认张开夹爪={cfg.get('open_gripper')}\n", "ok")
        self._refresh_all_state()

    # ------------------------------------------------------------------------
    # Tab 6: 工具箱
    # ------------------------------------------------------------------------

    def _cmd_verify_install(self) -> None:
        self._run_subprocess(
            [self._py(), "-c", "import lerobot, lerobot.rollout, torch; print('OK - lerobot:', lerobot.__file__); print('CUDA:', torch.cuda.is_available(), torch.__version__)"],
            "验证 LeRobot + NexArm 安装",
        )

    def _cmd_viz_dataset(self) -> None:
        repo = self.var_train_repo.get().strip() or "local/nexarm_pick"
        self._run_subprocess(
            [self._py(), "-m", "lerobot.scripts.lerobot_dataset_viz", f"--repo-id={repo}", "--episode-index=0"],
            f"数据集可视化 ({repo} #0)",
        )

    def _cmd_check_norm_stats(self) -> None:
        pol = Path(core.FINSH_ROOT / self.var_roll_policy.get().strip())
        norm_files = list(pol.glob("*normalizer_processor.safetensors"))
        if not norm_files:
            messagebox.showinfo("未找到统计文件", f"未在 {pol} 下找到 normalizer_processor.safetensors。")
            return
        code = (
            "import sys; from safetensors.torch import load_file; "
            "stats = load_file(sys.argv[1]); "
            "st = stats.get('observation.state.mean'); ac = stats.get('action.mean'); "
            "print('state mean :', [round(x, 1) for x in st.tolist()] if st is not None else None); "
            "print('action mean:', [round(x, 1) for x in ac.tolist()] if ac is not None else None); "
            "diffs = [round(abs(a-b), 1) for a, b in zip(st.tolist(), ac.tolist())] if (st is not None and ac is not None) else []; "
            "print('abs diff   :', diffs, '-> 正常应小于 100')"
        )
        self._run_subprocess([self._py(), "-c", code, str(norm_files[0])], "模型归一化统计均值自检")

    def _cmd_pip_extras(self, extras: str) -> None:
        if not messagebox.askyesno("安装依赖", f"将在 `{self.env_probe.env_name}` 环境中执行 pip install -e \".[{extras}]\"，是否继续？"):
            return
        self._run_subprocess([self._py(), "-m", "pip", "install", "-e", f".[{extras}]"], f"安装依赖 .[{extras}]")

    def _cmd_reinstall_cuda_torch(self) -> None:
        if not messagebox.askyesno("重装 CUDA PyTorch", f"将在 `{self.env_probe.env_name}` 环境中安装 cu128 版 PyTorch，是否继续？"):
            return
        self._run_subprocess(
            [
                self._py(),
                "-m",
                "pip",
                "install",
                "--upgrade",
                "--force-reinstall",
                "torch",
                "torchvision",
                "--index-url",
                "https://download.pytorch.org/whl/cu128",
            ],
            "安装 CUDA PyTorch (cu128)",
        )

    def _on_close(self) -> None:
        with self._proc_lock:
            running = self._current_proc is not None and self._current_proc.poll() is None
        if running:
            if not messagebox.askyesno("确认退出", "当前仍有任务在运行，退出窗口将停止该任务，确定退出？"):
                return
            self._cmd_stop_task()
        self.root.destroy()


def launch_gui(env_probe: core.EnvProbeResult) -> int:
    _enable_hidpi()
    root = tk.Tk()
    NexArmGUI(root, env_probe)
    root.mainloop()
    return 0


if __name__ == "__main__":
    conda = core.find_conda_exe()
    probe = core.resolve_target_env(requested_env=None, setup_flag=False, conda_exe=conda, non_interactive=False)
    raise SystemExit(launch_gui(probe))
