#!/usr/bin/env python3
"""NexArm 模仿学习机械臂（LeRobot / finsh）统一交互式控制台（纯标准库实现）。

仿照项目根目录 `run.py` 的风格与交互体验，参考《2.模仿学习教程.pdf》与
`README_NEXARM.md`，自动管理并调用 Conda 的 `nexarm` 环境执行全流程操作：

1. Conda 环境与依赖完整性检查：默认定位 `nexarm` 环境（支持 `--conda-env` 指定），
   若尚未创建或依赖缺失，支持一键创建 Python 3.12 `nexarm` 环境并执行可编辑安装
   （`pip install -e ".[nexarm,hardware,dataset,viz]"`），可选安装训练依赖与 CUDA PyTorch。
2. 状态总览看板：实时展示 Conda/Python/PyTorch/CUDA 状态、主从臂串口与摄像头 YAML 配置、
   已录制的本地数据集列表与已训练好的策略模型检查点。
3. 全流程循环数字菜单：
   - [1] 检测主/从臂串口号（`lerobot_find_port` + 一键同步写入 YAML）
   - [2] 扫描摄像头 ID（`lerobot_find_cameras opencv` + 查看截图 + 一键同步写入 YAML）
   - [3] 遥操作控制（配置文件 / 无视觉 / 单视觉 wrist / 双视觉 front+wrist）
   - [4] 数据采集录制（`lerobot_record`，支持快速修改数据集名、轮次与时长）
   - [5] 训练策略模型（`lerobot_train`，自动扫描本地数据集，默认 ACT 策略）
   - [6] 真机模型推理测试（`lerobot_rollout`，自动扫描模型检查点与冲突目录处理）
   - [7] 快捷配置向导（统一同步串口、摄像头与可视化设置到全部 YAML）
   - [8] 工具箱（安装校验、数据集可视化、均值坍缩自检、补装训练/CUDA 依赖、打开目录）
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
import time
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

if os.name == "nt":
    import msvcrt

# ============================================================================
# 基础常量与路径配置
# ============================================================================

FINSH_ROOT = Path(__file__).resolve().parent
EXAMPLES_DIR = FINSH_ROOT / "examples" / "nexarm"
TELEOP_YAML = EXAMPLES_DIR / "teleoperate.yaml"
RECORD_YAML = EXAMPLES_DIR / "record.yaml"
TRAIN_YAML = EXAMPLES_DIR / "train.yaml"
INFERENCE_YAML = EXAMPLES_DIR / "inference.yaml"

OUTPUTS_DIR = FINSH_ROOT / "outputs"
CAPTURED_IMAGES_DIR = OUTPUTS_DIR / "captured_images"
TRAIN_OUTPUTS_DIR = OUTPUTS_DIR / "train"
EVAL_OUTPUTS_DIR = OUTPUTS_DIR / "eval"
HF_LEROBOT_CACHE = Path.home() / ".cache" / "huggingface" / "lerobot"

DEFAULT_CONDA_ENV = "nexarm"
DEFAULT_PYTHON_VERSION = "3.12"
DEFAULT_BAUDRATE = 1_000_000
DEFAULT_CUDA_TAG = "cu128"  # 兼容 RTX 40 系列 (sm_89) 与 RTX 50 系列 (sm_120)，需驱动 >= 570.65
MIN_CU128_DRIVER = 570.0

# 依赖探测清单：(import 模块名, 显示名, 是否为核心必需)
REQUIRED_MODULES: tuple[tuple[str, str, bool], ...] = (
    ("lerobot", "lerobot", True),
    ("lerobot.rollout", "lerobot.rollout", True),
    ("serial", "pyserial", True),
    ("cv2", "opencv-python-headless", True),
    ("torch", "torch", True),
    ("torchvision", "torchvision", True),
    ("datasets", "datasets(dataset)", False),
    ("rerun", "rerun-sdk(viz)", False),
    ("accelerate", "accelerate(training)", False),
    ("pynput", "pynput(hardware)", False),
)

# 舵机 ID 速查信息（对应《2.模仿学习教程.pdf》2.3.4 节）
SERVO_ID_GUIDE: tuple[tuple[int, str, str, str], ...] = (
    (1, "shoulder_pan", "HX-10HM (10kg)", "HX-30HM (30kg)"),
    (2, "shoulder_lift", "HX-10HM (10kg)", "HX-65HM (65kg，自动镜像)"),
    (3, "elbow_flex", "HX-10HM (10kg)", "HX-30HM (30kg)"),
    (4, "wrist_flex", "HX-10HM (10kg)", "HX-30HM (30kg)"),
    (5, "wrist_roll", "HX-12H  (12kg)", "HX-12H  (12kg)"),
    (6, "gripper", "HX-10HM (10kg)", "HX-12H  (12kg，映射 [1195,2833])"),
)

# ============================================================================
# 控制台颜色与格式化工具（与 run.py 保持一致）
# ============================================================================


def enable_ansi_console() -> bool:
    """在 Windows 终端开启 ANSI 颜色转义序列支持，并确保 UTF-8 输出。"""
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    if os.name != "nt":
        return sys.stdout.isatty()
    try:
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        mode = ctypes.c_uint32()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            kernel32.SetConsoleMode(handle, mode.value | 0x0004)  # ENABLE_VIRTUAL_TERMINAL_PROCESSING
            return True
    except Exception:
        pass
    return False


USE_COLOR = enable_ansi_console()


def c(text: str, code: str) -> str:
    if not USE_COLOR:
        return text
    return f"\033[{code}m{text}\033[0m"


def bold(text: str) -> str:
    return c(text, "1")


def dim(text: str) -> str:
    return c(text, "2")


def green(text: str) -> str:
    return c(text, "32")


def yellow(text: str) -> str:
    return c(text, "33")


def red(text: str) -> str:
    return c(text, "31")


def cyan(text: str) -> str:
    return c(text, "36")


def magenta(text: str) -> str:
    return c(text, "35")


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def display_width(text: str) -> int:
    clean = _ANSI_RE.sub("", text)
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in clean)


def pad_col(text: str, width: int) -> str:
    gap = max(0, width - display_width(text))
    return text + (" " * gap)


def clear_screen() -> None:
    if not sys.stdout.isatty():
        return
    if USE_COLOR:
        sys.stdout.write("\033[2J\033[H")
        sys.stdout.flush()
    else:
        os.system("cls" if os.name == "nt" else "clear")


def restore_console_input() -> None:
    """确保 Windows 控制台输入处于正常行编辑+回显模式，并清空残留按键缓冲。"""
    if os.name != "nt" or not sys.stdin.isatty():
        return
    try:
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-10)  # STD_INPUT_HANDLE
        mode = ctypes.c_uint32()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            kernel32.SetConsoleMode(handle, mode.value | 0x0007)
    except Exception:
        pass
    try:
        while msvcrt.kbhit():
            msvcrt.getwch()
    except Exception:
        pass


def prompt_input(prompt: str, default: str | None = None) -> str:
    """带默认值提示的安全输入函数。"""
    restore_console_input()
    suffix = f" [{default}]" if default is not None else ""
    raw = input(f"{prompt}{suffix}: ").strip()
    if not raw and default is not None:
        return default
    return raw


def prompt_yes_no(prompt: str, default: bool = True) -> bool:
    hint = "[Y/n]" if default else "[y/N]"
    restore_console_input()
    ans = input(f"{prompt} {hint}: ").strip().lower()
    if not ans:
        return default
    return ans in ("y", "yes", "1", "true")


def pause_return(msg: str = "按回车键返回主菜单...") -> None:
    if not sys.stdin.isatty():
        return
    try:
        restore_console_input()
        input(f"\n{dim(msg)}")
    except (KeyboardInterrupt, EOFError):
        pass


def open_in_file_manager(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    try:
        if os.name == "nt":
            os.startfile(str(path))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)])
        print(green(f"已打开目录：{path}"))
    except Exception as exc:
        print(yellow(f"无法自动打开目录（{exc}），请手动访问：{path}"))


@dataclass
class GpuHardwareInfo:
    name: str
    driver_version: str
    vram_mib: int

    @property
    def vram_gb(self) -> float:
        return round(self.vram_mib / 1024.0, 1)

    @property
    def driver_num(self) -> float | None:
        m = re.match(r"^(\d+(?:\.\d+)?)", self.driver_version.strip())
        return float(m.group(1)) if m else None

    @property
    def supports_cu128(self) -> bool:
        num = self.driver_num
        return num is None or num >= MIN_CU128_DRIVER

    def summary(self) -> str:
        return f"{self.name} ({self.vram_gb:.1f} GiB, 驱动 {self.driver_version})"


def query_nvidia_gpu() -> GpuHardwareInfo | None:
    """通过 nvidia-smi 检测本机 NVIDIA GPU 型号、驱动版本与显存大小。"""
    smi = shutil.which("nvidia-smi") or shutil.which("nvidia-smi.exe")
    if not smi:
        return None
    try:
        completed = subprocess.run(
            [smi, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader,nounits"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            check=False,
        )
        if completed.returncode == 0 and completed.stdout.strip():
            first = completed.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in first.split(",")]
            if len(parts) >= 3:
                vram_mib = int(float(parts[2])) if re.match(r"^\d+(\.\d+)?$", parts[2]) else 0
                return GpuHardwareInfo(name=parts[0], driver_version=parts[1], vram_mib=vram_mib)
    except Exception:
        pass
    return None


def recommend_train_defaults(env_probe: EnvProbeResult, gpu_info: GpuHardwareInfo | None) -> tuple[int, bool, int, str]:
    """根据实际显卡显存（面向 RTX 4060/5060 8GB、5070 12GB、4090 24GB）给出稳妥的训练默认参数。

    返回: (batch_size, use_amp, num_workers, reason_text)
    """
    vram_gb = env_probe.vram_gb or (gpu_info.vram_gb if gpu_info else 0.0)
    use_amp = bool(env_probe.cuda_available or gpu_info)
    num_workers = 2 if os.name == "nt" else 4

    if vram_gb <= 0:
        return 8, False, num_workers, "未检测到可用 GPU 显存，使用保守 batch_size=8"
    if vram_gb <= 9.0:
        # RTX 4060 / 5060 8GB：FP32 batch=32 极易 OOM，开 AMP + batch=16（或 8）更稳
        return 16, use_amp, num_workers, f"{vram_gb:.1f} GiB 显存（如 RTX 4060/5060 8GB）：推荐 AMP + batch_size=16（若仍 OOM 可降为 8）"
    if vram_gb <= 16.5:
        # RTX 5070 12GB / 4060 Ti 16GB：开 AMP + batch=24 兼顾速度与显存余量
        return 24, use_amp, num_workers, f"{vram_gb:.1f} GiB 显存（如 RTX 5070 12GB）：推荐 AMP + batch_size=24（可试 32）"
    return 32, use_amp, num_workers, f"{vram_gb:.1f} GiB 大显存：推荐 AMP + batch_size=32"


# ============================================================================
# Conda 环境发现、探测、创建与依赖安装
# ============================================================================


@dataclass
class CondaEnvInfo:
    name: str
    prefix: Path
    python_exe: Path


@dataclass
class EnvProbeResult:
    python_exe: Path
    env_name: str
    ok: bool
    python_version: str = "-"
    missing: list[str] = field(default_factory=list)
    optional_missing: list[str] = field(default_factory=list)
    present_optional: list[str] = field(default_factory=list)
    lerobot_location: str | None = None
    torch_version: str | None = None
    cuda_available: bool = False
    cuda_device: str | None = None
    vram_gb: float | None = None
    error: str | None = None


def find_conda_exe() -> str | None:
    env_exe = os.environ.get("CONDA_EXE")
    if env_exe and Path(env_exe).is_file():
        return env_exe
    for candidate in ("conda", "conda.exe", "conda.bat"):
        found = shutil.which(candidate)
        if found:
            return found
    if os.name == "nt":
        home = Path.home()
        for rel in (
            "miniconda3/Scripts/conda.exe",
            "miniconda3/condabin/conda.bat",
            "anaconda3/Scripts/conda.exe",
            "anaconda3/condabin/conda.bat",
            "AppData/Local/miniconda3/Scripts/conda.exe",
            "AppData/Local/anaconda3/Scripts/conda.exe",
        ):
            p = home / rel
            if p.is_file():
                return str(p)
        for root_dir in (Path("C:/ProgramData/miniconda3"), Path("C:/ProgramData/anaconda3"), Path("D:/miniconda")):
            for sub in ("Scripts/conda.exe", "condabin/conda.bat"):
                p = root_dir / sub
                if p.is_file():
                    return str(p)
    return None


def python_in_prefix(prefix: Path) -> Path:
    if os.name == "nt":
        return prefix / "python.exe"
    return prefix / "bin" / "python"


def discover_conda_envs(conda_exe: str | None) -> list[CondaEnvInfo]:
    """列出本机可用的 Conda 环境，将 `nexarm` 排在最前。"""
    if not conda_exe:
        return []
    try:
        completed = subprocess.run(
            [conda_exe, "info", "--envs", "--json"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            check=False,
        )
        if completed.returncode != 0:
            return []
        data = json.loads(completed.stdout)
    except Exception:
        return []

    root_prefix = Path(data.get("root_prefix", "")).resolve() if data.get("root_prefix") else None
    envs: list[CondaEnvInfo] = []
    for raw_path in data.get("envs", []):
        prefix = Path(raw_path).resolve()
        py = python_in_prefix(prefix)
        if not py.is_file():
            continue
        if root_prefix and prefix == root_prefix:
            name = "base"
        elif prefix.parent.name.lower() == "envs":
            name = prefix.name
        else:
            lower = str(prefix).lower()
            if "\\tmp\\" in lower or "/tmp/" in lower or ".runtime" in lower:
                continue
            name = str(prefix)
        envs.append(CondaEnvInfo(name=name, prefix=prefix, python_exe=py))

    envs.sort(key=lambda e: (0 if e.name.lower() == DEFAULT_CONDA_ENV else 1, e.name.lower()))
    return envs


def build_conda_subproc_env(env_probe: EnvProbeResult) -> dict[str, str]:
    """构造带 Conda 环境 PATH / CONDA_PREFIX 注入的子进程环境变量。"""
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONUTF8"] = "1"
    py_dir = env_probe.python_exe.parent
    if os.name == "nt":
        extra_paths = [
            str(py_dir),
            str(py_dir / "Library" / "mingw-w64" / "bin"),
            str(py_dir / "Library" / "usr" / "bin"),
            str(py_dir / "Library" / "bin"),
            str(py_dir / "Scripts"),
        ]
        conda_prefix = py_dir
    else:
        conda_prefix = py_dir.parent
        extra_paths = [str(py_dir)]
    env["PATH"] = os.pathsep.join(extra_paths) + os.pathsep + env.get("PATH", "")
    env["CONDA_PREFIX"] = str(conda_prefix)
    env["CONDA_DEFAULT_ENV"] = env_probe.env_name
    return env


def probe_python_env(python_exe: Path, env_name: str) -> EnvProbeResult:
    """在目标 Python 中执行单次探测，检查 LeRobot、NexArm、串口、OpenCV、PyTorch/CUDA 等依赖。"""
    if not python_exe.is_file():
        return EnvProbeResult(python_exe=python_exe, env_name=env_name, ok=False, error=f"未找到 Python: {python_exe}")

    probe_code = r"""
import importlib.util, json, platform, sys
modules = json.loads(sys.argv[1])
res = {
    "python_version": platform.python_version(),
    "present": [],
    "missing": [],
    "lerobot_location": None,
    "torch_version": None,
    "cuda_available": False,
    "cuda_device": None,
    "vram_gb": None,
}
for mod in modules:
    try:
        spec = importlib.util.find_spec(mod)
    except Exception:
        spec = None
    if spec is not None:
        res["present"].append(mod)
        if mod == "lerobot" and spec.origin:
            res["lerobot_location"] = spec.origin
    else:
        res["missing"].append(mod)
if "torch" in res["present"]:
    try:
        import torch
        res["torch_version"] = torch.__version__
        res["cuda_available"] = bool(torch.cuda.is_available())
        if res["cuda_available"]:
            res["cuda_device"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            res["vram_gb"] = round(props.total_memory / (1024 ** 3), 2)
    except Exception as exc:
        res["torch_error"] = str(exc)
print(json.dumps(res, ensure_ascii=False))
"""
    mod_names = [m[0] for m in REQUIRED_MODULES]
    dummy = EnvProbeResult(python_exe=python_exe, env_name=env_name, ok=False)
    env = build_conda_subproc_env(dummy)
    try:
        completed = subprocess.run(
            [str(python_exe), "-c", probe_code, json.dumps(mod_names)],
            cwd=str(FINSH_ROOT),
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=25,
            check=False,
        )
    except Exception as exc:
        return EnvProbeResult(python_exe=python_exe, env_name=env_name, ok=False, error=str(exc))

    if completed.returncode != 0 or not completed.stdout.strip():
        err = completed.stderr.strip() or f"探测进程退出码 {completed.returncode}"
        return EnvProbeResult(python_exe=python_exe, env_name=env_name, ok=False, error=err)

    try:
        payload = json.loads(completed.stdout.strip().splitlines()[-1])
    except Exception as exc:
        return EnvProbeResult(python_exe=python_exe, env_name=env_name, ok=False, error=f"解析探测结果失败: {exc}")

    missing_set = set(payload.get("missing", []))
    required_missing: list[str] = []
    optional_missing: list[str] = []
    present_optional: list[str] = []
    for mod, label, is_required in REQUIRED_MODULES:
        if mod in missing_set:
            if is_required:
                required_missing.append(label)
            else:
                optional_missing.append(label)
        elif not is_required:
            present_optional.append(label)

    if payload.get("torch_error"):
        required_missing.append(f"torch(导入失败: {payload['torch_error']})")

    return EnvProbeResult(
        python_exe=python_exe,
        env_name=env_name,
        ok=(len(required_missing) == 0),
        python_version=payload.get("python_version", "-"),
        missing=required_missing,
        optional_missing=optional_missing,
        present_optional=present_optional,
        lerobot_location=payload.get("lerobot_location"),
        torch_version=payload.get("torch_version"),
        cuda_available=bool(payload.get("cuda_available")),
        cuda_device=payload.get("cuda_device"),
        vram_gb=payload.get("vram_gb"),
    )


def current_env_guess() -> tuple[str, Path]:
    conda_prefix = os.environ.get("CONDA_PREFIX")
    conda_name = os.environ.get("CONDA_DEFAULT_ENV")
    if conda_prefix:
        prefix = Path(conda_prefix)
        py = python_in_prefix(prefix)
        if py.is_file():
            return conda_name or prefix.name, py
    return conda_name or "当前系统 Python", Path(sys.executable)


def run_foreground_cmd(
    env_probe: EnvProbeResult,
    cmd: list[str],
    title: str | None = None,
    cwd: Path = FINSH_ROOT,
) -> int:
    """在选定的 Conda 环境中前台运行命令，允许完整键盘交互与 Ctrl+C 安全中断返回。"""
    if title:
        print("\n" + cyan("═" * 78))
        print(bold(f"  {title}"))
        print(dim(f"  工作目录: {cwd}"))
        print(dim(f"  执行命令: {' '.join(cmd)}"))
        print(yellow("  提示: 运行中按 Ctrl+C 可停止当前任务并返回控制台"))
        print(cyan("═" * 78) + "\n")
    else:
        print(dim(f"$ {' '.join(cmd)}"))

    env = build_conda_subproc_env(env_probe)
    restore_console_input()
    try:
        completed = subprocess.run(cmd, cwd=str(cwd), env=env, check=False)
        rc = completed.returncode
    except KeyboardInterrupt:
        print(yellow("\n[已中断] 收到 Ctrl+C，任务已停止。"))
        rc = 130
    finally:
        restore_console_input()

    if rc == 0:
        print(green(f"\n[完成] 任务正常结束（退出码 0）。"))
    elif rc != 130:
        print(yellow(f"\n[结束] 任务退出，退出码：{rc}"))
    return rc


def install_nexarm_packages(
    python_exe: Path,
    env_name: str,
    extras: str | None = "nexarm,hardware,dataset,viz",
    install_cuda_torch: str | None = None,
    force_reinstall_torch: bool = False,
) -> EnvProbeResult:
    """在指定环境中安装 CUDA 版 PyTorch（如启用）并以 editable 模式安装 finsh 下的 lerobot。"""
    dummy = EnvProbeResult(python_exe=python_exe, env_name=env_name, ok=False)

    if install_cuda_torch:
        if force_reinstall_torch:
            # 先单独卸载旧版 torch 系列，再安装目标 CUDA 版本，避免 --force-reinstall 连带覆盖 numpy/pillow 等依赖导致与 lerobot 冲突
            print(cyan(f"\n正在 `{env_name}` 环境中移除旧版 torch / torchvision / torchaudio ..."))
            run_foreground_cmd(
                dummy,
                [str(python_exe), "-m", "pip", "uninstall", "-y", "torch", "torchvision", "torchaudio"],
            )

        torch_cmd = [str(python_exe), "-m", "pip", "install"]
        if install_cuda_torch == "cu118":
            torch_cmd.extend(
                [
                    "torch==2.7.1",
                    "torchvision==0.22.1",
                    "torchaudio==2.7.1",
                    "--index-url",
                    "https://download.pytorch.org/whl/cu118",
                ]
            )
        else:
            torch_cmd.extend(
                [
                    "torch",
                    "torchvision",
                    "torchaudio",
                    "--index-url",
                    f"https://download.pytorch.org/whl/{install_cuda_torch}",
                ]
            )
        print(cyan(f"\n正在 `{env_name}` 环境中安装 CUDA ({install_cuda_torch}) 版 PyTorch ..."))
        print(dim("（优先安装 CUDA 版 PyTorch，避免先下载 CPU 版再重复下载）"))
        rc_torch = run_foreground_cmd(dummy, torch_cmd)
        if rc_torch != 0:
            print(red(f"CUDA 版 PyTorch 安装失败（退出码 {rc_torch}）。"))

    if extras:
        print(cyan(f"\n正在 `{env_name}` 环境中安装可编辑依赖: pip install -e \".[{extras}]\" ..."))
        print(dim("（提示：首次下载依赖约需 5~15 分钟，请保持网络畅通勿关闭终端）"))
        rc = run_foreground_cmd(dummy, [str(python_exe), "-m", "pip", "install", "-e", f".[{extras}]"])
        if rc != 0:
            print(red(f"依赖安装未完全成功（退出码 {rc}）。"))

    return probe_python_env(python_exe, env_name)


def setup_nexarm_conda_env(
    conda_exe: str | None,
    env_name: str = DEFAULT_CONDA_ENV,
    include_training: bool = True,
    cuda_tag: str | None = None,
) -> EnvProbeResult | None:
    """对照《2.模仿学习教程.pdf》2.2.2 节，一键创建（或复用）nexarm Python 3.12 环境并安装依赖。"""
    if not conda_exe:
        print(red("未检测到 conda 命令，请先安装 Miniconda/Anaconda 并加入 PATH。"))
        return None

    gpu = query_nvidia_gpu()
    effective_cuda = cuda_tag if cuda_tag is not None else (DEFAULT_CUDA_TAG if gpu else None)
    if gpu and effective_cuda == "cu128" and not gpu.supports_cu128:
        print(
            yellow(
                f"\n[驱动提醒] 检测到显卡 {gpu.summary()}，当前驱动低于 {MIN_CU128_DRIVER:.0f}。\n"
                f"           PyTorch cu128 需 NVIDIA 驱动 >= 570.65，请先更新显卡驱动（RTX 50 系必须用 cu128；"
                f"RTX 40 系如暂不升级驱动可改用 cu124）。"
            )
        )

    envs = discover_conda_envs(conda_exe)
    target = next((e for e in envs if e.name.lower() == env_name.lower()), None)
    if target is None:
        print(cyan(f"\n[1/3] 正在创建 Conda 环境 `{env_name}` (Python {DEFAULT_PYTHON_VERSION})..."))
        rc = subprocess.call(
            [conda_exe, "create", "-n", env_name, f"python={DEFAULT_PYTHON_VERSION}", "-y"],
            cwd=str(FINSH_ROOT),
        )
        if rc != 0:
            print(red(f"创建 Conda 环境 `{env_name}` 失败（退出码 {rc}）。"))
            return None
        envs = discover_conda_envs(conda_exe)
        target = next((e for e in envs if e.name.lower() == env_name.lower()), None)
        if target is None:
            print(red(f"未能定位新建的环境 `{env_name}`，请检查 Conda 配置。"))
            return None
    else:
        print(cyan(f"\n[1/3] 复用已有 Conda 环境 `{target.name}` ({target.prefix})"))

    if effective_cuda:
        gpu_label = gpu.summary() if gpu else "手动指定"
        print(green(f"[2/3] 检测到 NVIDIA GPU ({gpu_label})，将默认安装 PyTorch {effective_cuda}（兼容 RTX 40/50 系）"))
    else:
        print(dim("[2/3] 未检测到 NVIDIA GPU，将安装默认 PyTorch 版本"))

    extras = "nexarm,hardware,dataset,viz,training" if include_training else "nexarm,hardware,dataset,viz"
    print(cyan(f"[3/3] 正在安装 finsh 本地可编辑包 ({extras})..."))
    probe = install_nexarm_packages(
        target.python_exe,
        target.name,
        extras=extras,
        install_cuda_torch=effective_cuda,
    )
    if probe.ok:
        print(green(f"\n环境 `{target.name}` 已就绪！"))
    else:
        print(yellow(f"\n环境 `{target.name}` 安装后仍缺少核心依赖：{', '.join(probe.missing)}"))
    return probe


def resolve_target_env(
    requested_env: str | None,
    setup_flag: bool,
    conda_exe: str | None,
    non_interactive: bool = False,
) -> EnvProbeResult:
    """优先使用 `--conda-env` 或名为 `nexarm` 的 Conda 环境；缺失时提供交互式引导。"""
    envs = discover_conda_envs(conda_exe)

    if setup_flag:
        target_name = requested_env or DEFAULT_CONDA_ENV
        created = setup_nexarm_conda_env(conda_exe, target_name)
        if created is None:
            sys.exit(1)
        return created

    # 1. 显式指定了 --conda-env
    if requested_env:
        matched = next(
            (e for e in envs if e.name.lower() == requested_env.lower() or str(e.prefix).lower() == requested_env.lower()),
            None,
        )
        if matched is None:
            candidate = Path(requested_env)
            if candidate.is_dir() and python_in_prefix(candidate).is_file():
                matched = CondaEnvInfo(
                    name=candidate.name,
                    prefix=candidate,
                    python_exe=python_in_prefix(candidate),
                )
        if matched is None:
            print(red(f"\n[错误] 未找到指定的 Conda 环境: {requested_env}"))
            if envs:
                print("可用环境：" + ", ".join(e.name for e in envs))
            print(f"提示：可执行 `python nexarm.py --setup` 一键创建 `{DEFAULT_CONDA_ENV}` 环境。")
            sys.exit(1)
        probe = probe_python_env(matched.python_exe, matched.name)
        if probe.ok or non_interactive:
            return probe
        print(yellow(f"\n[警告] 指定环境 `{matched.name}` 缺少核心依赖：{', '.join(probe.missing)}"))
    else:
        # 2. 未指定时优先自动寻找名为 `nexarm` 的 Conda 环境，其次检测当前环境
        nexarm_env = next((e for e in envs if e.name.lower() == DEFAULT_CONDA_ENV), None)
        if nexarm_env is not None:
            probe = probe_python_env(nexarm_env.python_exe, nexarm_env.name)
            if probe.ok or non_interactive:
                return probe
            print(yellow(f"\n[环境检查] Conda 环境 `{nexarm_env.name}` ({nexarm_env.python_exe}) 依赖不完整！"))
            print(f"  缺失核心依赖：{red(', '.join(probe.missing))}")
        else:
            cur_name, cur_py = current_env_guess()
            probe = probe_python_env(cur_py, cur_name)
            if probe.ok or non_interactive:
                return probe
            print(yellow(f"\n[环境检查] 未找到 `{DEFAULT_CONDA_ENV}` Conda 环境，且当前环境 `{probe.env_name}` 缺少依赖！"))
            print(f"  缺失核心依赖：{red(', '.join(probe.missing))}")

    # 3. 交互式引导处理
    while True:
        print("\n" + bold("请选择 Conda 环境处理方式："))
        selectable: list[tuple[str, CondaEnvInfo]] = []
        for idx, env in enumerate(envs, start=1):
            tag = green(" (推荐)") if env.name.lower() == DEFAULT_CONDA_ENV else ""
            marker = dim(" [当前检测]") if env.python_exe.resolve() == probe.python_exe.resolve() else ""
            print(f"  [{idx}] 切换并使用已有 Conda 环境：{cyan(env.name)}{tag}{marker}  {dim(str(env.prefix))}")
            selectable.append((str(idx), env))

        print(
            f"  [T] 一键新建 `{DEFAULT_CONDA_ENV}` 完整训推环境 (Python {DEFAULT_PYTHON_VERSION} + "
            f"{green(DEFAULT_CUDA_TAG)} + {cyan('.[nexarm,hardware,dataset,viz,training]')}) {green('(推荐)')}"
        )
        print(
            f"  [N] 新建 `{DEFAULT_CONDA_ENV}` 轻量采集/推理环境 (Python {DEFAULT_PYTHON_VERSION} + "
            f"{cyan('.[nexarm,hardware,dataset,viz]')})"
        )
        print(f"  [I] 在当前选中环境 `{probe.env_name}` 中原地安装 {green(DEFAULT_CUDA_TAG)} + {cyan('.[nexarm,hardware,dataset,viz,training]')}")
        print("  [S] 跳过依赖校验，先进入主菜单（仅查看/编辑 YAML 配置或手动排查）")
        print("  [0] 退出脚本")

        choice = prompt_input("\n请输入选项编号并回车")
        if choice == "0":
            sys.exit(0)
        if choice.lower() == "s":
            return probe
        if choice.lower() == "n":
            created = setup_nexarm_conda_env(conda_exe, DEFAULT_CONDA_ENV, include_training=False)
            if created is not None and created.ok:
                return created
            envs = discover_conda_envs(conda_exe)
            if created is not None:
                probe = created
            continue
        if choice.lower() == "t":
            created = setup_nexarm_conda_env(conda_exe, DEFAULT_CONDA_ENV, include_training=True)
            if created is not None and created.ok:
                return created
            envs = discover_conda_envs(conda_exe)
            if created is not None:
                probe = created
            continue
        if choice.lower() == "i":
            gpu = query_nvidia_gpu()
            cuda_tag = DEFAULT_CUDA_TAG if (gpu and not probe.cuda_available) else None
            probe = install_nexarm_packages(
                probe.python_exe,
                probe.env_name,
                extras="nexarm,hardware,dataset,viz,training",
                install_cuda_torch=cuda_tag,
            )
            if probe.ok:
                print(green(f"环境 `{probe.env_name}` 依赖安装完成且校验通过！"))
                return probe
            print(yellow(f"仍有缺失核心依赖：{', '.join(probe.missing)}"))
            continue

        picked = next((env for key, env in selectable if key == choice), None)
        if picked:
            print(cyan(f"\n正在检测环境 `{picked.name}` ({picked.python_exe}) ..."))
            new_probe = probe_python_env(picked.python_exe, picked.name)
            if new_probe.ok:
                print(green(f"已切换到 `{picked.name}`，依赖校验通过！"))
                return new_probe
            probe = new_probe
            print(yellow(f"环境 `{picked.name}` 仍缺少核心依赖：{', '.join(new_probe.missing)}"))
            continue

        print(yellow("无效选项，请重新输入。"))


# ============================================================================
# 纯标准库 YAML 配置解析与行级无损更新（保留原注释与排版）
# ============================================================================


@dataclass
class NexArmYamlSummary:
    follower_port: str = "-"
    leader_port: str = "-"
    baudrate: str = "1000000"
    front_cam: str | None = None
    wrist_cam: str | None = None
    front_enabled: bool = False
    wrist_enabled: bool = False
    display_data: str = "false"
    fps: str = "30"
    repo_id: str = "-"
    single_task: str = "-"
    num_episodes: str = "-"
    episode_time_s: str = "-"
    reset_time_s: str = "-"
    push_to_hub: str = "false"
    strategy_type: str = "-"
    device: str = "-"
    duration: str = "-"


def _strip_yaml_value(raw: str) -> str:
    """去除 YAML 行尾注释和首尾引号。"""
    val = raw.strip()
    if val.startswith('"') and '"' in val[1:]:
        return val[1 : val.index('"', 1)]
    if val.startswith("'") and "'" in val[1:]:
        return val[1 : val.index("'", 1)]
    if "#" in val:
        val = val.split("#", 1)[0].strip()
    return val


def read_nexarm_yaml(path: Path) -> NexArmYamlSummary:
    """轻量解析 `examples/nexarm/*.yaml` 中的关键字段（无需 PyYAML）。"""
    summary = NexArmYamlSummary()
    if not path.is_file():
        return summary

    top_sec = ""
    sub_sec = ""
    cam_name = ""

    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = line.strip()
        if not stripped:
            continue

        is_commented = stripped.startswith("#")
        uncommented = stripped.lstrip("#").strip() if is_commented else stripped
        indent = len(line) - len(line.lstrip(" "))

        if not is_commented:
            if indent == 0 and ":" in stripped:
                key, val = stripped.split(":", 1)
                key = key.strip()
                val_clean = _strip_yaml_value(val)
                if not val_clean:
                    top_sec = key
                    sub_sec = ""
                    cam_name = ""
                else:
                    top_sec = ""
                    sub_sec = ""
                    cam_name = ""
                    if key == "display_data":
                        summary.display_data = val_clean
                    elif key == "fps":
                        summary.fps = val_clean
                    elif key == "device":
                        summary.device = val_clean
                    elif key == "duration":
                        summary.duration = val_clean
                continue

            if ":" not in stripped:
                continue
            key, val = stripped.split(":", 1)
            key = key.strip()
            val_clean = _strip_yaml_value(val)

            if indent == 2:
                if key == "cameras" and not val_clean:
                    sub_sec = "cameras"
                    cam_name = ""
                else:
                    sub_sec = ""
                    cam_name = ""
                    if top_sec == "robot":
                        if key == "port":
                            summary.follower_port = val_clean
                        elif key == "baudrate":
                            summary.baudrate = val_clean
                    elif top_sec == "teleop" and key == "port":
                        summary.leader_port = val_clean
                    elif top_sec == "dataset":
                        if key == "repo_id":
                            summary.repo_id = val_clean
                        elif key == "single_task":
                            summary.single_task = val_clean
                        elif key == "num_episodes":
                            summary.num_episodes = val_clean
                        elif key == "episode_time_s":
                            summary.episode_time_s = val_clean
                        elif key == "reset_time_s":
                            summary.reset_time_s = val_clean
                        elif key == "push_to_hub":
                            summary.push_to_hub = val_clean
                    elif top_sec == "strategy" and key == "type":
                        summary.strategy_type = val_clean
            elif indent == 4 and top_sec == "robot" and sub_sec == "cameras":
                cam_name = key
                if cam_name == "front":
                    summary.front_enabled = True
                elif cam_name == "wrist":
                    summary.wrist_enabled = True
            elif indent == 6 and top_sec == "robot" and sub_sec == "cameras" and key == "index_or_path":
                if cam_name == "front":
                    summary.front_cam = val_clean
                elif cam_name == "wrist":
                    summary.wrist_cam = val_clean
        else:
            # 识别被注释掉的摄像头块中的 index_or_path（方便展示历史值）
            if uncommented in ("front:", "wrist:"):
                cam_name = uncommented[:-1]
            elif uncommented.startswith("index_or_path:") and cam_name in ("front", "wrist"):
                val_clean = _strip_yaml_value(uncommented.split(":", 1)[1])
                if cam_name == "front" and summary.front_cam is None:
                    summary.front_cam = val_clean
                elif cam_name == "wrist" and summary.wrist_cam is None:
                    summary.wrist_cam = val_clean

    return summary


def _replace_yaml_scalar_line(line: str, new_value: str) -> str:
    """保留行首缩进、键名与行尾注释，仅替换键值部分。"""
    m = re.match(r"^(\s*#?\s*[A-Za-z0-9_]+\s*:\s*)([^#\r\n]*?)(\s*(?:#.*)?)$", line)
    if not m:
        return line
    prefix, _old_val, comment = m.group(1), m.group(2), m.group(3)
    if comment and not comment.startswith(" "):
        comment = "  " + comment
    return f"{prefix}{new_value}{comment}"


def update_nexarm_yaml(
    path: Path,
    *,
    follower_port: str | None = None,
    leader_port: str | None = None,
    front_cam: str | None = None,
    wrist_cam: str | None = None,
    display_data: bool | None = None,
    fps: int | None = None,
    repo_id: str | None = None,
    single_task: str | None = None,
    num_episodes: int | None = None,
    episode_time_s: int | None = None,
    reset_time_s: int | None = None,
    push_to_hub: bool | None = None,
    device: str | None = None,
    duration: int | None = None,
    strategy_type: str | None = None,
) -> bool:
    """按段落精准更新 YAML 文件中的指定字段，完整保留原有注释。"""
    if not path.is_file():
        return False

    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    out: list[str] = []
    top_sec = ""
    sub_sec = ""
    cam_name = ""
    changed = False

    for line in lines:
        stripped = line.strip()
        is_commented = stripped.startswith("#")
        uncommented = stripped.lstrip("#").strip() if is_commented else stripped
        indent = len(line) - len(line.lstrip(" "))
        new_line = line

        if not stripped:
            out.append(line)
            continue

        if not is_commented:
            if indent == 0 and ":" in stripped:
                key, val = stripped.split(":", 1)
                key = key.strip()
                val_clean = _strip_yaml_value(val)
                if not val_clean:
                    top_sec = key
                    sub_sec = ""
                    cam_name = ""
                else:
                    top_sec = ""
                    sub_sec = ""
                    cam_name = ""
                    if key == "display_data" and display_data is not None:
                        new_line = _replace_yaml_scalar_line(line, "true" if display_data else "false")
                    elif key == "fps" and fps is not None:
                        new_line = _replace_yaml_scalar_line(line, str(fps))
                    elif key == "device" and device is not None:
                        new_line = _replace_yaml_scalar_line(line, device)
                    elif key == "duration" and duration is not None:
                        new_line = _replace_yaml_scalar_line(line, str(duration))
            elif ":" in stripped:
                key, val = stripped.split(":", 1)
                key = key.strip()
                val_clean = _strip_yaml_value(val)
                if indent == 2:
                    if key == "cameras" and not val_clean:
                        sub_sec = "cameras"
                        cam_name = ""
                    else:
                        sub_sec = ""
                        cam_name = ""
                        if top_sec == "robot" and key == "port" and follower_port is not None:
                            new_line = _replace_yaml_scalar_line(line, follower_port)
                        elif top_sec == "teleop" and key == "port" and leader_port is not None:
                            new_line = _replace_yaml_scalar_line(line, leader_port)
                        elif top_sec == "dataset":
                            if key == "repo_id" and repo_id is not None:
                                new_line = _replace_yaml_scalar_line(line, repo_id)
                            elif key == "single_task" and single_task is not None:
                                escaped = single_task.replace('"', '\\"')
                                new_line = _replace_yaml_scalar_line(line, f'"{escaped}"')
                            elif key == "num_episodes" and num_episodes is not None:
                                new_line = _replace_yaml_scalar_line(line, str(num_episodes))
                            elif key == "episode_time_s" and episode_time_s is not None:
                                new_line = _replace_yaml_scalar_line(line, str(episode_time_s))
                            elif key == "reset_time_s" and reset_time_s is not None:
                                new_line = _replace_yaml_scalar_line(line, str(reset_time_s))
                            elif key == "push_to_hub" and push_to_hub is not None:
                                new_line = _replace_yaml_scalar_line(line, "true" if push_to_hub else "false")
                        elif top_sec == "strategy" and key == "type" and strategy_type is not None:
                            new_line = _replace_yaml_scalar_line(line, strategy_type)
                elif indent == 4 and top_sec == "robot" and sub_sec == "cameras":
                    cam_name = key
                elif indent == 6 and top_sec == "robot" and sub_sec == "cameras" and key == "index_or_path":
                    if cam_name == "front" and front_cam is not None:
                        new_line = _replace_yaml_scalar_line(line, front_cam)
                    elif cam_name == "wrist" and wrist_cam is not None:
                        new_line = _replace_yaml_scalar_line(line, wrist_cam)
        else:
            # 若摄像头块被注释，也同步更新其 index_or_path，方便取消注释后直接生效
            if uncommented in ("front:", "wrist:"):
                cam_name = uncommented[:-1]
            elif uncommented.startswith("index_or_path:") and cam_name in ("front", "wrist"):
                if cam_name == "front" and front_cam is not None:
                    new_line = _replace_yaml_scalar_line(line, front_cam)
                elif cam_name == "wrist" and wrist_cam is not None:
                    new_line = _replace_yaml_scalar_line(line, wrist_cam)

        if new_line != line:
            changed = True
        out.append(new_line)

    if changed:
        path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return changed


def sync_hardware_to_all_yamls(
    follower_port: str | None = None,
    leader_port: str | None = None,
    front_cam: str | None = None,
    wrist_cam: str | None = None,
    display_data: bool | None = None,
    fps: int | None = None,
) -> list[str]:
    """将串口和摄像头配置统一同步写入 teleoperate / record / inference 三个 YAML。"""
    updated: list[str] = []
    for path in (TELEOP_YAML, RECORD_YAML, INFERENCE_YAML):
        if not path.is_file():
            continue
        ok = update_nexarm_yaml(
            path,
            follower_port=follower_port,
            leader_port=leader_port if path != INFERENCE_YAML else None,
            front_cam=front_cam,
            wrist_cam=wrist_cam,
            display_data=display_data,
            fps=fps,
        )
        if ok:
            updated.append(path.name)
    return updated


# ============================================================================
# 本地数据集、训练模型与串口扫描工具
# ============================================================================


@dataclass
class LocalDatasetInfo:
    repo_id: str
    root: Path
    source: str
    mtime: float


@dataclass
class TrainedPolicyInfo:
    label: str
    path: Path
    mtime: float


def discover_local_datasets() -> list[LocalDatasetInfo]:
    """扫描 HuggingFace 缓存目录和 finsh/local 目录下的本地 LeRobot 数据集。"""
    found: dict[str, LocalDatasetInfo] = {}
    search_roots = [
        ("HF缓存", HF_LEROBOT_CACHE),
        ("工程本地", FINSH_ROOT),
    ]
    for source, base in search_roots:
        if not base.is_dir():
            continue
        for meta_info in base.glob("*/*/meta/info.json"):
            ds_dir = meta_info.parent.parent
            namespace = ds_dir.parent.name
            if namespace in ("outputs", "src", "tests", ".git", "calibration"):
                continue
            repo_id = f"{namespace}/{ds_dir.name}"
            mtime = meta_info.stat().st_mtime
            if repo_id not in found or mtime > found[repo_id].mtime:
                found[repo_id] = LocalDatasetInfo(repo_id=repo_id, root=ds_dir, source=source, mtime=mtime)

    return sorted(found.values(), key=lambda d: d.mtime, reverse=True)


def discover_trained_policies() -> list[TrainedPolicyInfo]:
    """扫描 finsh/outputs/train 下的 pretrained_model 检查点。"""
    policies: list[TrainedPolicyInfo] = []
    if not TRAIN_OUTPUTS_DIR.is_dir():
        return policies
    for cfg in TRAIN_OUTPUTS_DIR.rglob("pretrained_model/config.json"):
        model_dir = cfg.parent
        rel = model_dir.relative_to(FINSH_ROOT)
        policies.append(
            TrainedPolicyInfo(
                label=str(rel).replace("\\", "/"),
                path=model_dir,
                mtime=cfg.stat().st_mtime,
            )
        )
    policies.sort(key=lambda p: (0 if "/last/" in p.label else 1, -p.mtime))
    return policies


def list_serial_ports_quick(env_probe: EnvProbeResult) -> list[tuple[str, str]]:
    """快速列出当前系统所有串口及描述（优先用目标环境 pyserial，回退至 PowerShell）。"""
    py_code = (
        "import json; from serial.tools import list_ports; "
        "print(json.dumps([[p.device, p.description] for p in list_ports.comports()], ensure_ascii=False))"
    )
    try:
        completed = subprocess.run(
            [str(env_probe.python_exe), "-c", py_code],
            env=build_conda_subproc_env(env_probe),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=8,
            check=False,
        )
        if completed.returncode == 0 and completed.stdout.strip():
            rows = json.loads(completed.stdout.strip().splitlines()[-1])
            return [(str(r[0]), str(r[1])) for r in rows]
    except Exception:
        pass

    if os.name == "nt":
        ps_cmd = (
            "Get-CimInstance Win32_PnPEntity | "
            "Where-Object { $_.Name -match '\\(COM\\d+\\)' } | "
            "Select-Object -ExpandProperty Name"
        )
        try:
            completed = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_cmd],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=8,
                check=False,
            )
            ports: list[tuple[str, str]] = []
            for line in completed.stdout.splitlines():
                m = re.search(r"\((COM\d+)\)", line)
                if m:
                    ports.append((m.group(1), line.strip()))
            return ports
        except Exception:
            pass
    return []


# ============================================================================
# 状态总览看板渲染
# ============================================================================


def render_dashboard(env_probe: EnvProbeResult) -> None:
    clear_screen()
    teleop_cfg = read_nexarm_yaml(TELEOP_YAML)
    record_cfg = read_nexarm_yaml(RECORD_YAML)
    infer_cfg = read_nexarm_yaml(INFERENCE_YAML)
    datasets = discover_local_datasets()
    policies = discover_trained_policies()
    gpu_info = query_nvidia_gpu()

    line = "═" * 78
    sub = "─" * 78
    print(cyan(line))
    print(bold("  NexArm 模仿学习机械臂（LeRobot / finsh）控制台") + dim(f"    {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"))
    print(cyan(line))

    # 1. 运行环境与算力
    if env_probe.cuda_available and env_probe.cuda_device:
        drv_note = f", 驱动 {gpu_info.driver_version}" if gpu_info else ""
        device_str = green(f"CUDA ({env_probe.cuda_device}, {env_probe.vram_gb} GiB{drv_note})")
    elif gpu_info:
        drv_warn = f" [驱动<{MIN_CU128_DRIVER:.0f}需升级!]" if not gpu_info.supports_cu128 else ""
        device_str = yellow(f"PyTorch 未启用 CUDA（检测到: {gpu_info.summary()}{drv_warn}）")
    else:
        device_str = yellow("CPU（ACT 策略支持 20–30 Hz 实时推理）")

    dep_badge = green("核心依赖完整") if env_probe.ok else red(f"缺少核心依赖: {', '.join(env_probe.missing)}")
    opt_ok = ", ".join(env_probe.present_optional) if env_probe.present_optional else "无"
    opt_miss = ", ".join(env_probe.optional_missing) if env_probe.optional_missing else "无"

    print(bold("【运行环境与依赖状态】"))
    print(f"  Conda 环境  : {cyan(env_probe.env_name)}  (Python {env_probe.python_version})  {dim(str(env_probe.python_exe))}")
    print(f"  依赖状态    : {dep_badge}")
    print(f"  可选扩展    : 已装 {green(opt_ok)}  |  未装 {dim(opt_miss)}")
    print(f"  PyTorch/设备: {env_probe.torch_version or '未安装'}  |  计算设备: {device_str}")
    print(f"  工程目录    : {dim(str(FINSH_ROOT))}")

    # 2. 当前硬件与 YAML 配置摘要
    print(dim(sub))
    print(bold("【当前硬件与 YAML 配置摘要】") + dim("  (examples/nexarm/*.yaml)"))

    front_txt = (
        green(f"ID={teleop_cfg.front_cam}") if teleop_cfg.front_enabled else dim(f"已注释(ID={teleop_cfg.front_cam or '-'})")
    )
    wrist_txt = (
        green(f"ID={teleop_cfg.wrist_cam}") if teleop_cfg.wrist_enabled else dim(f"已注释(ID={teleop_cfg.wrist_cam or '-'})")
    )
    print(
        f"  串口配置    : 从臂(Follower) {cyan(teleop_cfg.follower_port)}  |  "
        f"主臂(Leader) {cyan(teleop_cfg.leader_port)}  |  波特率 {teleop_cfg.baudrate}"
    )
    print(
        f"  摄像头配置  : front(环境) {front_txt}  |  wrist(夹爪) {wrist_txt}  |  "
        f"display_data={teleop_cfg.display_data}  |  fps={teleop_cfg.fps}"
    )
    print(
        f"  采集配置    : repo_id={cyan(record_cfg.repo_id)}  |  "
        f"轮次={record_cfg.num_episodes}  |  每轮={record_cfg.episode_time_s}s / 复位={record_cfg.reset_time_s}s  |  "
        f"push_to_hub={record_cfg.push_to_hub}"
    )
    print(
        f"  推理配置    : strategy={infer_cfg.strategy_type}  |  device={infer_cfg.device}  |  "
        f"duration={infer_cfg.duration}s  |  repo_id={infer_cfg.repo_id}"
    )

    # 3. 本地数据集与模型检查点
    print(dim(sub))
    print(bold("【本地数据集与模型检查点】"))
    if datasets:
        ds_preview = "、".join(d.repo_id for d in datasets[:3])
        extra = f" 等共 {len(datasets)} 个" if len(datasets) > 3 else f"（共 {len(datasets)} 个）"
        print(f"  本地数据集  : {green(ds_preview)}{dim(extra)}")
    else:
        print(f"  本地数据集  : {dim('暂无（采集后默认存于 ~/.cache/huggingface/lerobot/local/）')}")

    if policies:
        p_preview = policies[0].label
        extra = f" 等共 {len(policies)} 个检查点" if len(policies) > 1 else ""
        print(f"  训练模型    : {green(p_preview)}{dim(extra)}")
    else:
        print(f"  训练模型    : {dim('暂无（训练后存于 outputs/train/<任务>/checkpoints/last/pretrained_model）')}")

    print(cyan(line))


# ============================================================================
# 各项核心功能实现（完整对照《2.模仿学习教程.pdf》）
# ============================================================================


def action_find_ports(env_probe: EnvProbeResult) -> None:
    """功能 [1]：检测主从臂串口号（对应教程 2.3.3 节）。"""
    clear_screen()
    print(cyan("═" * 78))
    print(bold("  [1] 检测主/从臂串口号（lerobot_find_port）"))
    print(cyan("═" * 78))
    print(dim("说明：先插入目标机械臂，启动后按提示拔出其 USB 线并回车即可识别对应 COM 口。"))
    print(dim("      建议先测从臂（Follower/操作臂），再测主臂（Leader/示教臂），切勿写反。\n"))

    ports = list_serial_ports_quick(env_probe)
    if ports:
        print(bold("当前系统已识别串口："))
        for dev, desc in ports:
            print(f"  - {cyan(pad_col(dev, 8))} {desc}")
    else:
        print(yellow("当前未检测到可用串口设备，请确认 USB 数据线已连接且已安装 CH340/CH341 驱动。"))

    print("\n" + bold("选择检测方式："))
    print("  [1] 调用 lerobot_find_port 检测【从臂 (Follower)】串口")
    print("  [2] 调用 lerobot_find_port 检测【主臂 (Leader)】串口")
    print("  [3] 依次连续检测【从臂】和【主臂】并写入全部 YAML")
    print("  [4] 直接手动输入主/从臂串口并写入全部 YAML")
    print("  [0] 返回主菜单")

    sub = prompt_input("\n请选择", "1")
    if sub == "0":
        return

    cmd = [str(env_probe.python_exe), "-m", "lerobot.scripts.lerobot_find_port"]
    new_follower: str | None = None
    new_leader: str | None = None

    if sub in ("1", "3"):
        print(cyan("\n>>> 步骤：检测【从臂 (Follower/操作臂)】串口（请确保从臂已插入电脑）"))
        run_foreground_cmd(env_probe, cmd, title="lerobot_find_port - 检测从臂 (Follower)")
        val = prompt_input("请输入刚才测得的【从臂 Follower】串口（如 COM19，留空跳过）", "")
        if val:
            new_follower = val

    if sub in ("2", "3"):
        print(cyan("\n>>> 步骤：检测【主臂 (Leader/示教臂)】串口（请确保主臂已插入电脑）"))
        run_foreground_cmd(env_probe, cmd, title="lerobot_find_port - 检测主臂 (Leader)")
        val = prompt_input("请输入刚才测得的【主臂 Leader】串口（如 COM18，留空跳过）", "")
        if val:
            new_leader = val

    if sub == "4":
        cur = read_nexarm_yaml(TELEOP_YAML)
        new_follower = prompt_input("请输入【从臂 Follower】串口", cur.follower_port)
        new_leader = prompt_input("请输入【主臂 Leader】串口", cur.leader_port)

    if new_follower or new_leader:
        if prompt_yes_no("是否立即同步写入 teleoperate.yaml / record.yaml / inference.yaml？", default=True):
            updated = sync_hardware_to_all_yamls(follower_port=new_follower, leader_port=new_leader)
            print(green("已更新配置文件：") + (", ".join(updated) if updated else "配置未变化"))
    pause_return()


def action_find_cameras(env_probe: EnvProbeResult) -> None:
    """功能 [2]：扫描摄像头 ID（对应教程 2.4.2 节）。"""
    clear_screen()
    print(cyan("═" * 78))
    print(bold("  [2] 扫描摄像头 ID（lerobot_find_cameras opencv）"))
    print(cyan("═" * 78))
    print(yellow("  注意：① 若使用 USB 拓展坞，两个摄像头不要同时插在同一个拓展坞上。"))
    print(yellow("        ② 扫描也会捕获电脑自带摄像头，请打开 outputs/captured_images 核对图片！"))
    print(dim("        ③ front = 固定环境俯视摄像头；wrist = 夹爪第一视角摄像头。\n"))

    cmd = [str(env_probe.python_exe), "-m", "lerobot.scripts.lerobot_find_cameras", "opencv"]
    run_foreground_cmd(env_probe, cmd, title="lerobot_find_cameras opencv - 扫描摄像头并抓拍示例图")

    if CAPTURED_IMAGES_DIR.is_dir():
        imgs = sorted(CAPTURED_IMAGES_DIR.glob("*.png"))
        if imgs:
            print(green(f"\n已生成抓拍图（{CAPTURED_IMAGES_DIR}）："))
            for img in imgs:
                print(f"  - {img.name}")
            if prompt_yes_no("是否在文件管理器中打开 captured_images 目录核对画面？", default=True):
                open_in_file_manager(CAPTURED_IMAGES_DIR)

    if prompt_yes_no("\n是否现在更新 front / wrist 摄像头索引到全部 YAML？", default=False):
        cur = read_nexarm_yaml(TELEOP_YAML)
        front_val = prompt_input("请输入【环境摄像头 front】索引（留空不改）", cur.front_cam or "")
        wrist_val = prompt_input("请输入【夹爪摄像头 wrist】索引（留空不改）", cur.wrist_cam or "")
        updated = sync_hardware_to_all_yamls(
            front_cam=front_val or None,
            wrist_cam=wrist_val or None,
        )
        print(green("已更新配置文件：") + (", ".join(updated) if updated else "配置未变化"))
    pause_return()


def action_teleoperate(env_probe: EnvProbeResult) -> None:
    """功能 [3]：遥操作控制（对应教程 2.4.1 无视觉 / 2.4.2 单视觉 & 双视觉）。"""
    clear_screen()
    cur = read_nexarm_yaml(TELEOP_YAML)
    print(cyan("═" * 78))
    print(bold("  [3] 主从遥操作测试（lerobot_teleoperate）"))
    print(cyan("═" * 78))
    print(f"  当前配置: 从臂={cyan(cur.follower_port)}  主臂={cyan(cur.leader_port)}  "
          f"front={cur.front_cam or '-'}  wrist={cur.wrist_cam or '-'}  fps={cur.fps}  display_data={cur.display_data}")
    print(yellow("  安全提示：遥操作前请清空机械臂周围遮挡物；如遇异常按 Ctrl+C 立即退出。\n"))

    print(bold("请选择遥操作模式（对应教程 2.4 节）："))
    print("  [1] 直接按当前 examples/nexarm/teleoperate.yaml 启动（推荐）")
    print("  [2] 不带视觉遥操作（仅主从跟随，不打开摄像头，教程 2.4.1）")
    print("  [3] 单视觉遥操作（仅开启 wrist 夹爪摄像头，教程 2.4.2）")
    print("  [4] 双视觉遥操作（同时开启 front + wrist 双摄像头，教程 2.4.2）")
    print("  [5] 查看各关节舵机 ID 分布对照表（教程 2.3.4）")
    print("  [0] 返回主菜单")

    sub = prompt_input("\n请选择", "1")
    if sub == "0":
        return

    if sub == "5":
        print("\n" + bold("【NexArm 6-DOF 舵机 ID 分布（从下往上 ID1 → ID6）】"))
        print("  " + pad_col("ID", 5) + pad_col("关节名称", 16) + pad_col("主臂(示教臂)", 18) + "从臂(操作臂)")
        for sid, jname, leader_m, follower_m in SERVO_ID_GUIDE:
            print("  " + pad_col(str(sid), 5) + pad_col(jname, 16) + pad_col(leader_m, 18) + follower_m)
        pause_return()
        return

    py = str(env_probe.python_exe)
    if sub == "1":
        cmd = [py, "-m", "lerobot.scripts.lerobot_teleoperate", "--config_path=examples/nexarm/teleoperate.yaml"]
        run_foreground_cmd(env_probe, cmd, title="遥操作控制（使用 teleoperate.yaml）")
        pause_return()
        return

    # 针对模式 2 / 3 / 4，允许临时调整可视化开关和 fps，无需手工注释 YAML
    has_viz = any("rerun" in x for x in env_probe.present_optional)
    default_viz = has_viz and (cur.display_data.lower() == "true")
    display_on = prompt_yes_no("是否开启 Rerun 实时可视化界面 (display_data)？", default=default_viz)
    if display_on and not has_viz:
        print(yellow("警告：当前环境未检测到 rerun-sdk，已建议先在工具箱安装 `viz` 依赖。"))
    fps = prompt_input("控制帧率 (fps)", cur.fps or "30")

    base_cmd = [
        py,
        "-m",
        "lerobot.scripts.lerobot_teleoperate",
        "--robot.type=nexarm_follower",
        f"--robot.port={cur.follower_port}",
        f"--robot.baudrate={cur.baudrate or DEFAULT_BAUDRATE}",
        "--teleop.type=nexarm_leader",
        f"--teleop.port={cur.leader_port}",
        f"--teleop.baudrate={cur.baudrate or DEFAULT_BAUDRATE}",
        f"--display_data={'true' if display_on else 'false'}",
        f"--fps={fps}",
    ]

    if sub == "2":
        title = "遥操作控制 - 不带视觉模式"
        cmd = base_cmd
    elif sub == "3":
        wrist_idx = prompt_input("确认 wrist（夹爪）摄像头索引", cur.wrist_cam or "1")
        cam_spec = f"{{wrist: {{type: opencv, index_or_path: {wrist_idx}, width: 640, height: 480, fps: 30}}}}"
        cmd = base_cmd + [f"--robot.cameras={cam_spec}"]
        title = f"遥操作控制 - 单视觉模式 (wrist={wrist_idx})"
    elif sub == "4":
        front_idx = prompt_input("确认 front（环境）摄像头索引", cur.front_cam or "0")
        wrist_idx = prompt_input("确认 wrist（夹爪）摄像头索引", cur.wrist_cam or "1")
        cam_spec = (
            f"{{front: {{type: opencv, index_or_path: {front_idx}, width: 640, height: 480, fps: 30}}, "
            f"wrist: {{type: opencv, index_or_path: {wrist_idx}, width: 640, height: 480, fps: 30}}}}"
        )
        cmd = base_cmd + [f"--robot.cameras={cam_spec}"]
        title = f"遥操作控制 - 双视觉模式 (front={front_idx}, wrist={wrist_idx})"
    else:
        print(yellow("无效选项。"))
        time.sleep(0.8)
        return

    run_foreground_cmd(env_probe, cmd, title=title)
    pause_return()


def action_record(env_probe: EnvProbeResult) -> None:
    """功能 [4]：数据采集录制（对应教程 2.5 节）。"""
    clear_screen()
    cur = read_nexarm_yaml(RECORD_YAML)
    print(cyan("═" * 78))
    print(bold("  [4] 数据采集录制（lerobot_record）"))
    print(cyan("═" * 78))
    print(f"  从臂 / 主臂 : {cyan(cur.follower_port)} / {cyan(cur.leader_port)}")
    print(f"  摄像头      : front={cur.front_cam or '-'}  |  wrist={cur.wrist_cam or '-'}")
    print(f"  数据集 ID   : {cyan(cur.repo_id)}")
    print(f"  任务描述    : {cur.single_task}")
    print(f"  采集参数    : {cur.num_episodes} 轮 × {cur.episode_time_s}s（每轮复位 {cur.reset_time_s}s）  |  "
          f"push_to_hub={cur.push_to_hub}  |  display_data={cur.display_data}")
    print(dim(f"  本地保存位置: {HF_LEROBOT_CACHE / cur.repo_id}"))
    print(yellow("\n  采集建议：至少录制 50 轮；环境光照保持稳定，操作员手臂尽量不要入镜。\n"))

    if prompt_yes_no("启动前是否需要修改采集参数（数据集名 / 任务描述 / 轮次 / 时长）？", default=False):
        new_repo = prompt_input("dataset.repo_id（纯英文，本地采集建议 local/xxx）", cur.repo_id)
        new_task = prompt_input("dataset.single_task（任务描述）", cur.single_task)
        new_eps = prompt_input("dataset.num_episodes（录制轮次，建议 >=50）", cur.num_episodes)
        new_ep_s = prompt_input("dataset.episode_time_s（每轮时长/秒）", cur.episode_time_s)
        new_rst_s = prompt_input("dataset.reset_time_s（复位等待/秒）", cur.reset_time_s)
        new_push = prompt_yes_no("是否上传到 HuggingFace Hub (push_to_hub)？", default=(cur.push_to_hub.lower() == "true"))
        new_disp = prompt_yes_no("录制时是否开启可视化窗口 (display_data)？", default=(cur.display_data.lower() == "true"))
        update_nexarm_yaml(
            RECORD_YAML,
            repo_id=new_repo,
            single_task=new_task,
            num_episodes=int(new_eps) if new_eps.isdigit() else None,
            episode_time_s=int(new_ep_s) if new_ep_s.isdigit() else None,
            reset_time_s=int(new_rst_s) if new_rst_s.isdigit() else None,
            push_to_hub=new_push,
            display_data=new_disp,
        )
        print(green("已保存新参数到 examples/nexarm/record.yaml。"))

    if not prompt_yes_no("确认硬件与环境已就绪，开始数据采集？", default=True):
        return

    cmd = [
        str(env_probe.python_exe),
        "-m",
        "lerobot.scripts.lerobot_record",
        "--config_path=examples/nexarm/record.yaml",
    ]
    run_foreground_cmd(env_probe, cmd, title="数据采集录制（lerobot_record）")
    pause_return()


def action_train(env_probe: EnvProbeResult) -> None:
    """功能 [5]：本机策略模型训练（面向 RTX 4060/5060/5070 显存自适应调优 + 断点续训）。"""
    clear_screen()
    gpu_info = query_nvidia_gpu()
    rec_bs, rec_amp, rec_workers, rec_note = recommend_train_defaults(env_probe, gpu_info)

    print(cyan("═" * 78))
    print(bold("  [5] 训练策略模型 - ACT（lerobot_train）"))
    print(cyan("═" * 78))

    if not env_probe.cuda_available:
        if gpu_info:
            print(yellow(f"  [提示] 检测到 NVIDIA 显卡 ({gpu_info.summary()})，但当前 PyTorch 未启用 CUDA！"))
            if not gpu_info.supports_cu128:
                print(red(f"         当前驱动 {gpu_info.driver_version} < {MIN_CU128_DRIVER:.0f}，请先升级 NVIDIA 驱动以支持 {DEFAULT_CUDA_TAG}。"))
            print(yellow(f"         建议先到主菜单 [8] 工具箱安装 CUDA ({DEFAULT_CUDA_TAG}) 版 PyTorch，否则纯 CPU 训练会极慢。"))
        else:
            print(yellow("  [提示] 未检测到 NVIDIA GPU，无独显电脑不建议本机训练，建议按教程 2.6.1 使用云端 GPU。"))
    else:
        print(green(f"  [算力就绪] CUDA 可用：{env_probe.cuda_device} ({env_probe.vram_gb} GiB)"))
    print(cyan(f"  [显存建议] {rec_note}"))

    has_training = any("accelerate" in x for x in env_probe.present_optional)
    if not has_training:
        print(yellow("  [依赖提醒] 当前环境未检测到 `accelerate`（training 扩展），可能缺少训练依赖。"))
        if prompt_yes_no("是否先执行 `pip install -e \".[nexarm,training]\"` 安装训练依赖？", default=True):
            updated = install_nexarm_packages(env_probe.python_exe, env_probe.env_name, extras="nexarm,training")
            env_probe.present_optional = updated.present_optional
            env_probe.optional_missing = updated.optional_missing

    # 优先提供断点续训入口（本机 4060/5060/5070 训练耗时较长，续训非常实用）
    resumable: list[Path] = []
    if TRAIN_OUTPUTS_DIR.is_dir():
        resumable = sorted(
            TRAIN_OUTPUTS_DIR.rglob("checkpoints/last/pretrained_model/train_config.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
    if resumable:
        print("\n" + bold("检测到可断点续训的历史任务："))
        for idx, cfg_p in enumerate(resumable[:5], start=1):
            rel = cfg_p.relative_to(FINSH_ROOT)
            ts = datetime.fromtimestamp(cfg_p.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
            print(f"  [R{idx}] {green(str(rel).replace(chr(92), '/'))}  {dim(f'({ts})')}")
        if prompt_yes_no("是否从历史检查点断点续训（选 N 则开启全新训练）？", default=False):
            rpick = prompt_input("输入续训编号（如 1）", "1")
            ridx = int(rpick) - 1 if rpick.isdigit() and 1 <= int(rpick) <= len(resumable[:5]) else 0
            cfg_file = resumable[ridx]
            cmd = [
                str(env_probe.python_exe),
                "-m",
                "lerobot.scripts.lerobot_train",
                f"--config_path={cfg_file}",
                "--resume=true",
            ]
            run_foreground_cmd(env_probe, cmd, title=f"断点续训 ({cfg_file.parents[3].name})")
            pause_return()
            return

    datasets = discover_local_datasets()
    default_repo = read_nexarm_yaml(RECORD_YAML).repo_id
    selected_root: Path | None = None

    print("\n" + bold("本地已发现数据集："))
    if datasets:
        for idx, ds in enumerate(datasets, start=1):
            ts = datetime.fromtimestamp(ds.mtime).strftime("%Y-%m-%d %H:%M")
            print(f"  [{idx}] {cyan(ds.repo_id)}  {dim(f'({ds.source}: {ds.root}, {ts})')}")
        pick = prompt_input("输入编号选择数据集，或直接输入 repo_id", "1")
        if pick.isdigit() and 1 <= int(pick) <= len(datasets):
            chosen = datasets[int(pick) - 1]
            repo_id = chosen.repo_id
            selected_root = chosen.root
        else:
            repo_id = pick
    else:
        print(dim("  （未扫描到本地数据集，可手动输入 repo_id）"))
        repo_id = prompt_input("请输入 dataset.repo_id", default_repo if default_repo != "-" else "local/nexarm_pick")

    policy_type = prompt_input("策略模型类型 (policy.type)", "act")
    task_slug = repo_id.split("/")[-1]
    default_out = f"outputs/train/{task_slug}_{policy_type}"
    if (FINSH_ROOT / default_out).exists():
        default_out = f"outputs/train/{task_slug}_{policy_type}_{datetime.now().strftime('%m%d_%H%M')}"
    output_dir = prompt_input("训练输出目录 (output_dir)", default_out)
    use_amp = prompt_yes_no("是否开启自动混合精度 AMP（4060/5060/5070 强烈建议开启，省显存且提速）？", default=rec_amp)
    batch_size = prompt_input("批量大小 (batch_size：8GB显存建议 8~16，12GB建议 16~24)", str(rec_bs if use_amp else max(8, rec_bs // 2)))
    num_workers = prompt_input("数据加载线程数 (num_workers：Windows 建议 2，内存紧张或卡顿可填 0)", str(rec_workers))
    steps = prompt_input("训练总步数 (steps，推荐 100000)", "100000")
    save_freq = prompt_input("检查点保存间隔 (save_freq)", "25000")

    extra_args: list[str] = []
    if prompt_yes_no("是否微调高级超参（kl_weight / optimizer_lr）？", default=False):
        kl = prompt_input("policy.kl_weight（默认 10.0，动作保守可降为 5.0/1.0）", "10.0")
        lr = prompt_input("policy.optimizer_lr（默认 1e-5，收敛慢可试 5e-5/1e-4）", "1e-5")
        if kl:
            extra_args.append(f"--policy.kl_weight={kl}")
        if lr:
            extra_args.append(f"--policy.optimizer_lr={lr}")

    # 注：按 README_NEXARM.md 提示，训练直接使用命令行参数，不混用 --config_path=train.yaml 以免 JSON 覆盖报错
    cmd = [
        str(env_probe.python_exe),
        "-m",
        "lerobot.scripts.lerobot_train",
        f"--dataset.repo_id={repo_id}",
        f"--policy.type={policy_type}",
        f"--policy.use_amp={'true' if use_amp else 'false'}",
        f"--output_dir={output_dir}",
        f"--batch_size={batch_size}",
        f"--num_workers={num_workers}",
        f"--steps={steps}",
        f"--save_freq={save_freq}",
        "--policy.push_to_hub=false",
        "--trackio.enable=false",
    ]
    if selected_root is not None:
        cmd.append(f"--dataset.root={selected_root}")
    cmd.extend(extra_args)

    print(dim("\n即将执行的训练命令："))
    print("  " + " ".join(cmd))
    if not prompt_yes_no("\n确认开始训练？", default=True):
        return

    run_foreground_cmd(env_probe, cmd, title=f"训练策略模型 ({policy_type} on {repo_id})")
    pause_return()


def action_rollout(env_probe: EnvProbeResult) -> None:
    """功能 [6]：真机模型推理测试（对应教程 2.7 节）。"""
    clear_screen()
    cur = read_nexarm_yaml(INFERENCE_YAML)
    policies = discover_trained_policies()

    print(cyan("═" * 78))
    print(bold("  [6] 真机模型推理测试（lerobot_rollout）"))
    print(cyan("═" * 78))
    print(f"  从臂串口    : {cyan(cur.follower_port)}（推理无需连接主臂）")
    print(f"  摄像头配置  : front={cur.front_cam or '-'}  |  wrist={cur.wrist_cam or '-'}")
    print(f"  推理设置    : strategy={cur.strategy_type}  |  device={cur.device}  |  duration={cur.duration}s  |  display_data={cur.display_data}")
    print(yellow("  提示：推理前请确认从臂端口、摄像头 ID 及环境布景与数据采集时一致。\n"))

    print(bold("本地已发现模型检查点："))
    if policies:
        for idx, pol in enumerate(policies, start=1):
            ts = datetime.fromtimestamp(pol.mtime).strftime("%Y-%m-%d %H:%M")
            print(f"  [{idx}] {green(pol.label)}  {dim(f'({ts})')}")
        pick = prompt_input("输入编号选择模型，或直接输入 pretrained_model 路径", "1")
        if pick.isdigit() and 1 <= int(pick) <= len(policies):
            policy_path = policies[int(pick) - 1].label
        else:
            policy_path = pick
    else:
        print(dim("  （未在 outputs/train/ 下扫描到模型，可手动输入模型路径）"))
        policy_path = prompt_input(
            "请输入 policy.path",
            "outputs/train/nexarm_act/checkpoints/last/pretrained_model",
        )

    # 检查教程 2.7.2 问题1：旧的 eval/rollout_* 目录冲突提示
    conflict_dir = EVAL_OUTPUTS_DIR / cur.repo_id
    if conflict_dir.exists():
        print(yellow(f"\n[冲突检测] 发现已存在的推理输出目录：{conflict_dir}"))
        if prompt_yes_no("教程 2.7.2 提示残留目录可能导致 FileExistsError，是否先删除？", default=True):
            try:
                shutil.rmtree(conflict_dir)
                print(green("已清理旧推理输出目录。"))
            except Exception as exc:
                print(red(f"删除失败：{exc}"))

    if not env_probe.cuda_available:
        print(yellow("\n[提示] 当前环境 PyTorch 未启用 CUDA，推理默认将回退到 CPU（建议先到 [8] 工具箱安装 cu128 版 PyTorch 以获得流畅帧率）。"))
    default_dev = "cuda" if env_probe.cuda_available else "cpu"
    suggested_dev = cur.device if (cur.device == "cpu" or (cur.device == "cuda" and env_probe.cuda_available)) else default_dev
    device = prompt_input("推理计算设备 (cuda / cpu)", suggested_dev)
    strategy = prompt_input("推理策略模式 (sentry=边推边录 / base=仅推理 / highlight / dagger)", cur.strategy_type or "sentry")
    duration = prompt_input("单次推理时长 (秒)", cur.duration or "30")
    display_on = prompt_yes_no("是否开启 Rerun 实时画面 (display_data)？", default=(cur.display_data.lower() == "true"))

    cmd = [
        str(env_probe.python_exe),
        "-m",
        "lerobot.scripts.lerobot_rollout",
        "--config_path=examples/nexarm/inference.yaml",
        f"--policy.path={policy_path}",
        f"--strategy.type={strategy}",
        f"--device={device}",
        f"--duration={duration}",
        f"--display_data={'true' if display_on else 'false'}",
    ]

    if not prompt_yes_no("\n确认工作区无障碍物，开始真机策略推理？", default=True):
        return

    run_foreground_cmd(env_probe, cmd, title=f"真机模型推理 ({policy_path})")
    pause_return()


def action_config_wizard() -> None:
    """功能 [7]：快捷配置向导，统一同步串口/摄像头/帧率到所有 YAML。"""
    clear_screen()
    cur = read_nexarm_yaml(TELEOP_YAML)
    print(cyan("═" * 78))
    print(bold("  [7] 快捷配置向导（同步更新 teleoperate / record / inference.yaml）"))
    print(cyan("═" * 78))
    print(dim("  直接按回车保留方括号中的当前值。\n"))

    f_port = prompt_input("从臂 (Follower/操作臂) 串口", cur.follower_port)
    l_port = prompt_input("主臂 (Leader/示教臂) 串口", cur.leader_port)
    front_cam = prompt_input("环境摄像头 (front) 索引", cur.front_cam or "1")
    wrist_cam = prompt_input("夹爪摄像头 (wrist) 索引", cur.wrist_cam or "2")
    fps_str = prompt_input("运行帧率 (fps)", cur.fps or "30")
    disp = prompt_yes_no("teleoperate.yaml 默认开启 Rerun 可视化 (display_data)？", default=(cur.display_data.lower() == "true"))

    updated = sync_hardware_to_all_yamls(
        follower_port=f_port,
        leader_port=l_port,
        front_cam=front_cam,
        wrist_cam=wrist_cam,
        fps=int(fps_str) if fps_str.isdigit() else None,
    )
    if update_nexarm_yaml(TELEOP_YAML, display_data=disp) and TELEOP_YAML.name not in updated:
        updated.append(TELEOP_YAML.name)

    if updated:
        print(green("\n已成功更新配置文件：") + ", ".join(updated))
    else:
        print(dim("\n配置与当前文件一致，未做改动。"))
    pause_return()


def action_toolbox(env_probe: EnvProbeResult) -> EnvProbeResult:
    """功能 [8]：验证安装、数据集可视化、均值坍缩自检、补装依赖与打开目录。"""
    while True:
        clear_screen()
        print(cyan("═" * 78))
        print(bold("  [8] 实用工具箱与环境维护"))
        print(cyan("═" * 78))
        print("  [1] 验证安装（python -c \"import lerobot.rollout; print('OK')\"）")
        print("  [2] 可视化查看本地数据集（lerobot_dataset_viz）")
        print("  [3] 模型统计均值自检（检查 observation.state 与 action 差距，排查均值坍缩）")
        print("  [4] 补装可选依赖（.[nexarm,hardware,dataset,viz] 或 .[nexarm,training]）")
        print("  [5] 安装 CUDA 版 PyTorch（默认 cu128，同时兼容 RTX 40/50 系）")
        print(f"  [6] 打开摄像头抓拍目录（{CAPTURED_IMAGES_DIR.name}）")
        print(f"  [7] 打开本地数据集缓存目录（{HF_LEROBOT_CACHE}）")
        print(f"  [8] 打开模型输出目录（{OUTPUTS_DIR.name}）")
        print("  [0] 返回主菜单")

        sub = prompt_input("\n请选择", "0")
        if sub == "0":
            return env_probe

        py = str(env_probe.python_exe)
        if sub == "1":
            run_foreground_cmd(
                env_probe,
                [py, "-c", "import lerobot, lerobot.rollout; print('OK - lerobot:', lerobot.__file__)"],
                title="验证 LeRobot + NexArm 安装",
            )
            pause_return("按回车返回工具箱...")
        elif sub == "2":
            datasets = discover_local_datasets()
            if datasets:
                print("\n本地数据集：")
                for idx, ds in enumerate(datasets, start=1):
                    print(f"  [{idx}] {cyan(ds.repo_id)}  {dim(str(ds.root))}")
                pick = prompt_input("输入编号或 repo_id", "1")
                if pick.isdigit() and 1 <= int(pick) <= len(datasets):
                    ds = datasets[int(pick) - 1]
                    repo_id, ds_root = ds.repo_id, ds.root
                else:
                    repo_id, ds_root = pick, None
            else:
                repo_id = prompt_input("输入 dataset.repo_id", "local/nexarm_pick")
                ds_root = None
            ep_idx = prompt_input("查看第几条 episode 索引", "0")
            cmd = [py, "-m", "lerobot.scripts.lerobot_dataset_viz", f"--repo-id={repo_id}", f"--episode-index={ep_idx}"]
            if ds_root is not None:
                cmd.append(f"--root={ds_root}")
            run_foreground_cmd(env_probe, cmd, title=f"数据集可视化 ({repo_id} #{ep_idx})")
            pause_return("按回车返回工具箱...")
        elif sub == "3":
            policies = discover_trained_policies()
            if policies:
                print("\n本地模型：")
                for idx, pol in enumerate(policies, start=1):
                    print(f"  [{idx}] {green(pol.label)}")
                pick = prompt_input("选择模型编号或输入 pretrained_model 路径", "1")
                model_dir = policies[int(pick) - 1].path if (pick.isdigit() and 1 <= int(pick) <= len(policies)) else Path(pick)
            else:
                model_dir = Path(prompt_input("请输入 pretrained_model 目录路径", "outputs/train/nexarm_act/checkpoints/last/pretrained_model"))
            norm_files = list(model_dir.glob("*normalizer_processor.safetensors"))
            if not norm_files:
                print(yellow(f"未在 {model_dir} 下找到 normalizer_processor.safetensors 文件。"))
            else:
                check_code = (
                    "import sys; from safetensors.torch import load_file; "
                    "stats = load_file(sys.argv[1]); "
                    "st = stats.get('observation.state.mean'); ac = stats.get('action.mean'); "
                    "print('state mean :', [round(x, 1) for x in st.tolist()] if st is not None else None); "
                    "print('action mean:', [round(x, 1) for x in ac.tolist()] if ac is not None else None); "
                    "diffs = [round(abs(a-b), 1) for a, b in zip(st.tolist(), ac.tolist())] if (st is not None and ac is not None) else []; "
                    "print('abs diff   :', diffs, '-> 正常应小于 100')"
                )
                run_foreground_cmd(env_probe, [py, "-c", check_code, str(norm_files[0])], title="模型归一化统计均值自检")
            pause_return("按回车返回工具箱...")
        elif sub == "4":
            print("\n  [a] 安装基础+采集+可视化：.[nexarm,hardware,dataset,viz]")
            print("  [b] 安装完整含训练依赖  ：.[nexarm,hardware,dataset,viz,training]")
            mode = prompt_input("选择安装组合 (a/b)", "a").lower()
            extras = "nexarm,hardware,dataset,viz,training" if mode == "b" else "nexarm,hardware,dataset,viz"
            env_probe = install_nexarm_packages(env_probe.python_exe, env_probe.env_name, extras=extras)
            pause_return("按回车返回工具箱...")
        elif sub == "5":
            gpu = query_nvidia_gpu()
            print(f"\n当前显卡检测：{green(gpu.summary()) if gpu else yellow('未检测到 NVIDIA GPU')}")
            if gpu and not gpu.supports_cu128:
                print(red(f"警告：当前驱动 {gpu.driver_version} < {MIN_CU128_DRIVER:.0f}，使用 cu128 前请先升级 NVIDIA 驱动！"))
            cuda_tag = prompt_input(
                "选择 PyTorch CUDA 版本（默认 cu128 同时兼容 RTX 40/50 系，老驱动可选 cu124 / cu118）",
                DEFAULT_CUDA_TAG,
            )
            env_probe = install_nexarm_packages(
                env_probe.python_exe,
                env_probe.env_name,
                extras=None,
                install_cuda_torch=cuda_tag,
                force_reinstall_torch=True,
            )
            pause_return("按回车返回工具箱...")
        elif sub == "6":
            open_in_file_manager(CAPTURED_IMAGES_DIR)
            time.sleep(0.8)
        elif sub == "7":
            open_in_file_manager(HF_LEROBOT_CACHE)
            time.sleep(0.8)
        elif sub == "8":
            open_in_file_manager(OUTPUTS_DIR)
            time.sleep(0.8)
        else:
            print(yellow("无效选项，请重新输入。"))
            time.sleep(0.8)


# ============================================================================
# 主交互菜单与 CLI 入口
# ============================================================================


def run_interactive_menu(env_probe: EnvProbeResult) -> None:
    while True:
        render_dashboard(env_probe)
        print(bold("【功能菜单】"))
        print("  [1] 检测主/从臂串口号       (lerobot_find_port + 同步 YAML)")
        print("  [2] 扫描摄像头 ID           (lerobot_find_cameras opencv + 同步 YAML)")
        print("  [3] 主从遥操作控制          (配置文件 / 无视觉 / 单视觉 / 双视觉)")
        print("  [4] 采集示范数据集          (lerobot_record -> examples/nexarm/record.yaml)")
        print("  [5] 训练策略模型 (ACT)      (lerobot_train -> outputs/train/...)")
        print("  [6] 真机模型推理测试        (lerobot_rollout -> examples/nexarm/inference.yaml)")
        print("  [7] 快捷配置向导            (统一修改串口 / 摄像头 / 帧率到全部 YAML)")
        print("  [8] 实用工具箱与环境维护    (验证安装 / 数据集可视化 / 补装训练或 CUDA 依赖)")
        print("  [9] 刷新状态面板            (重新探测环境、数据集与模型)")
        print("  [0] 退出控制台")

        try:
            restore_console_input()
            choice = input("\n请选择功能编号并回车: ").strip()
        except (KeyboardInterrupt, EOFError):
            print(yellow("\n已退出 NexArm 控制台。"))
            break

        if choice == "1":
            action_find_ports(env_probe)
        elif choice == "2":
            action_find_cameras(env_probe)
        elif choice == "3":
            action_teleoperate(env_probe)
        elif choice == "4":
            action_record(env_probe)
        elif choice == "5":
            action_train(env_probe)
        elif choice == "6":
            action_rollout(env_probe)
        elif choice == "7":
            action_config_wizard()
        elif choice == "8":
            env_probe = action_toolbox(env_probe)
        elif choice == "9":
            env_probe = probe_python_env(env_probe.python_exe, env_probe.env_name)
        elif choice == "0":
            print(green("\n已安全退出 NexArm 控制台。"))
            break
        else:
            print(yellow("无效选项，请输入 0-9 之间的数字。"))
            time.sleep(0.8)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python nexarm.py",
        description="NexArm 模仿学习机械臂（LeRobot / finsh）统一交互式控制台",
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=("port", "cameras", "teleop", "record", "train", "rollout"),
        help="可选快捷直达命令：port / cameras / teleop / record / train / rollout（不传则进入交互菜单）",
    )
    parser.add_argument(
        "-e",
        "--conda-env",
        default=None,
        help=f"指定要使用的 Conda 环境名称或路径（默认自动优先使用 `{DEFAULT_CONDA_ENV}`）",
    )
    parser.add_argument(
        "--setup",
        action="store_true",
        help=f"一键创建（或复用）`{DEFAULT_CONDA_ENV}` Python {DEFAULT_PYTHON_VERSION} 环境并安装 NexArm/LeRobot 依赖",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="仅检查 Conda 环境、依赖、YAML 配置与本地模型/数据集状态后退出",
    )
    parser.add_argument(
        "extra_args",
        nargs=argparse.REMAINDER,
        help="透传给快捷子命令的附加参数（可在 `--` 后附加任意 lerobot 参数）",
    )
    return parser.parse_args(argv)


def dispatch_direct_command(env_probe: EnvProbeResult, command: str, extra_args: list[str]) -> int:
    """支持命令行直接调用单个功能，自动在 nexarm Conda 环境中运行。"""
    passthrough = [a for a in extra_args if a != "--"]
    py = str(env_probe.python_exe)

    if command == "port":
        return run_foreground_cmd(env_probe, [py, "-m", "lerobot.scripts.lerobot_find_port", *passthrough], title="检测串口")
    if command == "cameras":
        cam_args = passthrough if passthrough else ["opencv"]
        return run_foreground_cmd(env_probe, [py, "-m", "lerobot.scripts.lerobot_find_cameras", *cam_args], title="扫描摄像头")
    if command == "teleop":
        cmd = [py, "-m", "lerobot.scripts.lerobot_teleoperate"]
        if not any(a.startswith("--config_path") or a.startswith("--robot.type") for a in passthrough):
            cmd.append("--config_path=examples/nexarm/teleoperate.yaml")
        return run_foreground_cmd(env_probe, [*cmd, *passthrough], title="主从遥操作")
    if command == "record":
        cmd = [py, "-m", "lerobot.scripts.lerobot_record"]
        if not any(a.startswith("--config_path") or a.startswith("--robot.type") for a in passthrough):
            cmd.append("--config_path=examples/nexarm/record.yaml")
        return run_foreground_cmd(env_probe, [*cmd, *passthrough], title="采集示范数据集")
    if command == "train":
        if passthrough:
            return run_foreground_cmd(env_probe, [py, "-m", "lerobot.scripts.lerobot_train", *passthrough], title="训练策略模型")
        action_train(env_probe)
        return 0
    if command == "rollout":
        cmd = [py, "-m", "lerobot.scripts.lerobot_rollout"]
        if not any(a.startswith("--config_path") for a in passthrough):
            cmd.append("--config_path=examples/nexarm/inference.yaml")
        if not any(a.startswith("--policy.path") for a in passthrough):
            policies = discover_trained_policies()
            if policies:
                cmd.append(f"--policy.path={policies[0].label}")
            else:
                print(red("未找到本地训练好的模型检查点，请通过 `-- --policy.path=...` 指定模型路径。"))
                return 1
        return run_foreground_cmd(env_probe, [*cmd, *passthrough], title="真机策略推理")
    return 1


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    conda_exe = find_conda_exe()

    print(cyan("═" * 64))
    print(bold("  NexArm 模仿学习机械臂（LeRobot / finsh）环境自检"))
    print(cyan("═" * 64))

    env_probe = resolve_target_env(
        requested_env=args.conda_env,
        setup_flag=args.setup,
        conda_exe=conda_exe,
        non_interactive=args.check_only,
    )

    if args.check_only:
        teleop_cfg = read_nexarm_yaml(TELEOP_YAML)
        record_cfg = read_nexarm_yaml(RECORD_YAML)
        datasets = discover_local_datasets()
        policies = discover_trained_policies()
        gpu = query_nvidia_gpu()
        rec_bs, rec_amp, rec_workers, rec_note = recommend_train_defaults(env_probe, gpu)
        print(f"Conda 可执行文件: {conda_exe or '未找到'}")
        print(f"目标环境       : {env_probe.env_name} ({env_probe.python_exe})")
        print(f"Python 版本    : {env_probe.python_version}")
        print(f"核心依赖状态   : {'完整' if env_probe.ok else '缺失 -> ' + ', '.join(env_probe.missing)}")
        print(f"可选依赖已装   : {', '.join(env_probe.present_optional) if env_probe.present_optional else '无'}")
        print(f"PyTorch / CUDA : {env_probe.torch_version or '未安装'} | CUDA={env_probe.cuda_available} ({env_probe.cuda_device or 'CPU'})")
        if gpu:
            cu_status = "满足 cu128" if gpu.supports_cu128 else f"驱动低于 {MIN_CU128_DRIVER:.0f}，需升级驱动"
            print(f"NVIDIA 显卡    : {gpu.summary()} [{cu_status}]")
        else:
            print("NVIDIA 显卡    : 未检测到")
        print(f"推荐训练配置   : batch_size={rec_bs}, use_amp={rec_amp}, num_workers={rec_workers} ({rec_note})")
        print(f"串口配置       : 从臂={teleop_cfg.follower_port}, 主臂={teleop_cfg.leader_port}")
        print(f"摄像头配置     : front={teleop_cfg.front_cam}({'开' if teleop_cfg.front_enabled else '关'}), "
              f"wrist={teleop_cfg.wrist_cam}({'开' if teleop_cfg.wrist_enabled else '关'})")
        print(f"默认采集数据集 : {record_cfg.repo_id} ({record_cfg.num_episodes} 轮 × {record_cfg.episode_time_s}s)")
        print(f"已发现数据集   : {len(datasets)} 个")
        print(f"已发现模型     : {len(policies)} 个")
        return 0 if env_probe.ok else 1

    if args.command:
        return dispatch_direct_command(env_probe, args.command, args.extra_args)

    run_interactive_menu(env_probe)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
