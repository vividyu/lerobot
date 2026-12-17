#!/usr/bin/env python3
"""NexArm 模仿学习机械臂（LeRobot / finsh）统一交互式控制台（纯标准库实现）。

仿照项目根目录 `run.py` 的风格与交互体验，参考《2.模仿学习教程.pdf》与
`README_NEXARM.md`，自动管理并调用 Conda 的 `nexarm` 环境执行全流程操作：

1. Conda 环境与依赖完整性检查：默认定位 `nexarm` 环境（支持 `--conda-env` 指定），
   若尚未创建或依赖缺失，支持一键创建 Python 3.12 `nexarm` 环境并执行可编辑安装
   （`pip install -e ".[nexarm,hardware,dataset,viz]"`），可选安装训练依赖与 CUDA PyTorch。
   默认启动 Studio 前检查网关依赖，`--setup-studio` 可单独补装并退出。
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
import socket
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
SORTING_BINS_JSON = EXAMPLES_DIR / "sorting_bins.json"
JADE_SORTING_SCRIPT = EXAMPLES_DIR / "jade_sorting.py"
QUICK_TEST_SCRIPT = EXAMPLES_DIR / "quick_test.py"
TRAJECTORIES_DIR = EXAMPLES_DIR / "trajectories"

OUTPUTS_DIR = FINSH_ROOT / "outputs"
CAPTURED_IMAGES_DIR = OUTPUTS_DIR / "captured_images"
TRAIN_OUTPUTS_DIR = OUTPUTS_DIR / "train"
EVAL_OUTPUTS_DIR = OUTPUTS_DIR / "eval"
HF_LEROBOT_CACHE = Path.home() / ".cache" / "huggingface" / "lerobot"

DEFAULT_CONDA_ENV = "nexarm"
DEFAULT_STUDIO_PORT = 8765
FALLBACK_STUDIO_PORT = 18765
DEFAULT_PYTHON_VERSION = "3.12"
DEFAULT_BAUDRATE = 1_000_000
DEFAULT_CUDA_TAG = "cu128"  # 兼容 RTX 40 系列 (sm_89) 与 RTX 50 系列 (sm_120)，需驱动 >= 570.65
MIN_CU128_DRIVER = 570.0

# Studio 的导入名与 pip 包名。单独修复网关时无需重新解析训练环境或更换 PyTorch。
STUDIO_PACKAGES = {
    "fastapi": "fastapi>=0.110,<1",
    "pydantic": "pydantic>=2,<3",
    "requests": "requests>=2.28,<3",
    "uvicorn": "uvicorn>=0.27",
    "websockets": "websockets>=12",
    "yaml": "PyYAML>=6",
}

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


def studio_dependency_errors(probe: EnvProbeResult) -> list[str]:
    """在网关实际使用的解释器中导入依赖，识别缺包、版本冲突和损坏的安装。"""
    code = """
import importlib
import json
import sys
from importlib.metadata import version
from packaging.requirements import Requirement

errors = []
for module, spec in json.loads(sys.argv[1]).items():
    try:
        importlib.import_module(module)
        requirement = Requirement(spec)
        installed = version(requirement.name)
        if installed not in requirement.specifier:
            errors.append(f"{spec}（当前 {installed}）")
    except Exception as exc:
        errors.append(f"{spec}（{exc}）")
print(json.dumps(errors))
"""
    result = subprocess.run(
        [str(probe.python_exe), "-c", code, json.dumps(STUDIO_PACKAGES)],
        env=build_conda_subproc_env(probe),
        cwd=FINSH_ROOT,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=True,
    )
    return json.loads(result.stdout.strip().splitlines()[-1])


def check_planner(probe: EnvProbeResult, install: bool) -> bool:
    """Optional: a missing physics engine must not disable camera or control."""
    exe = str(probe.python_exe)
    env = build_conda_subproc_env(probe)
    def available() -> bool:
        check = "import mujoco; assert mujoco.__version__ == '3.3.7'"
        return subprocess.run([exe, "-c", check], env=env, capture_output=True).returncode == 0

    if not available():
        if install:
            subprocess.run([exe, "-m", "pip", "install", "mujoco==3.3.7"], env=env, check=False)
        if not install or not available():
            print("拍照位规划不可用，其他功能可用。补装命令 python nexarm.py --setup-planner")
            return False
    print("拍照位规划引擎 MuJoCo 3.3.7 已就绪。")
    return True


def ensure_studio_dependencies(probe: EnvProbeResult, *, install: bool, check_only: bool) -> bool:
    print(f"Studio 目标环境: {probe.env_name} ({probe.python_exe})")
    try:
        issues = studio_dependency_errors(probe)
        if not issues:
            print(green("Studio 网关依赖检查通过。"))
            return True
        print(yellow("Studio 依赖缺失或不兼容：") + "\n  " + "\n  ".join(issues))
        if not install:
            target = "" if probe.env_name == DEFAULT_CONDA_ENV else f' -e "{probe.env_name}"'
            print(f"可执行 python nexarm.py --setup-studio{target} 单独补装，或用 --tui 进入终端菜单。")
            if check_only or not sys.stdin or not sys.stdin.isatty():
                return False
            if not prompt_yes_no("是否一键配置上述环境中的 Studio 依赖并继续启动？"):
                return False
        command = [str(probe.python_exe), "-m", "pip", "install", *STUDIO_PACKAGES.values()]
        if run_foreground_cmd(probe, command, title="配置 NexArm Studio 网关依赖") != 0:
            print(red("安装失败，请检查上方 pip 输出后重试。"))
            return False
        issues = studio_dependency_errors(probe)
        if issues:
            print(red("安装后仍有依赖异常：") + "\n  " + "\n  ".join(issues))
            return False
        print(green("Studio 依赖已安装并通过复检。"))
        return True
    except (OSError, subprocess.SubprocessError, ValueError, IndexError) as exc:
        detail = exc.stderr if isinstance(exc, subprocess.CalledProcessError) else str(exc)
        print(red(f"Studio 环境检测失败：{detail}"))
        return False
    except (EOFError, KeyboardInterrupt):
        print(yellow("\n已取消 Studio 配置。"))
        return False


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
        cmd = [str(python_exe), "-m", "pip", "install", "-e", f".[{extras}]"]
        if "nexarm" in extras.split(","):
            cmd.extend(STUDIO_PACKAGES.values())
        rc = run_foreground_cmd(dummy, cmd)
        if rc != 0:
            dummy.error = f"依赖安装失败（退出码 {rc}）"
            print(red(dummy.error))
            return dummy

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
        print(yellow(f"\n环境 `{target.name}` 配置失败：{probe.error or ', '.join(probe.missing)}"))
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
            f"  [T] 一键配置 `{DEFAULT_CONDA_ENV}` 完整训推环境 (Python {DEFAULT_PYTHON_VERSION} + Studio + "
            f"{green(DEFAULT_CUDA_TAG)} + {cyan('.[nexarm,hardware,dataset,viz,training]')}) {green('(推荐)')}"
        )
        print(
            f"  [N] 一键配置 `{DEFAULT_CONDA_ENV}` 轻量采集/推理环境 (Python {DEFAULT_PYTHON_VERSION} + Studio + "
            f"{cyan('.[nexarm,hardware,dataset,viz]')})"
        )
        print(f"  [I] 在当前选中环境 `{probe.env_name}` 中原地安装 Studio + {cyan('.[nexarm,hardware,dataset,viz,training]')}")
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
            print(yellow(f"配置失败：{probe.error or ', '.join(probe.missing)}"))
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
    sort_summary = read_sorting_summary()
    print(f"  后端联动    : {sort_summary}")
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


def auto_probe_nexarm_ports(env_probe: EnvProbeResult) -> list[dict[str, Any]]:
    """免拔线智能探测 NexArm 主/从臂串口（全程只读，绝不发 CMD 68=0 触发从臂重启或切换模式）。

    固件级 100% 无副作用区分原理（对照 NexArm 出厂源码）：
    1) 先直接发 CMD 96 读位置（不发任何 CMD 68）：
       - 若直接有 12 字节位置回复，设备一定是【主臂】或【已处于桥接模式的从臂】；
         再发一次无害的 CMD 68=1 并监听 CMD 68 回包：
         * 主臂固件 (Nex_Arm.ino) 会立刻回包 (cmd=68, args=0x01) -> 100% 主臂；
         * 已在桥接模式的从臂 (bridge_usb_callback) 不会回包 CMD 68 -> 100% 从臂！
       - 若直接发 CMD 96 无回复，设备可能是【刚上电、未进桥接模式的从臂】或非 NexArm 设备：
         发 CMD 68=1 进入桥接模式，等待 0.15s 后再发 CMD 96，若有位置回复 -> 100% 从臂！
    2) 全程严禁发送 CMD 68=0（从臂未进桥接时 CMD 68=0 会触发 ESP.restart() 重启并导致下次失联）。
    """
    probe_code = r"""
import json, time
from serial.tools import list_ports
from lerobot.motors.nexarm.nexarm import (
    CMD_LEROBOT_MODE,
    SYSTEM_ID,
    NexArmMotorsBus,
    build_frame,
    map_leader_to_follower,
)

rows = []
for p in list_ports.comports():
    dev = p.device
    desc = p.description or ""
    hwid = p.hwid or ""
    if "bluetooth" in desc.lower() or "bthenum" in hwid.lower():
        continue
    row = {
        "port": dev,
        "description": desc,
        "role": "unknown",
        "positions": None,
        "mapped": None,
        "avg_ms": None,
        "detail": "",
    }
    bus = NexArmMotorsBus(port=dev)
    try:
        bus.connect()
        # Step 1: 直接尝试 CMD 96 读位置（零模式切换、零重启风险）
        direct_pos = None
        try:
            direct_pos = bus.read_positions(retries=2)
        except Exception:
            direct_pos = None

        if direct_pos is not None:
            # 额外测 3 次读耗时作为硬件指纹（从臂桥接 ~4.5ms vs 主臂轮询 ~13.8ms）
            dts = []
            for _ in range(3):
                t0 = time.perf_counter()
                try:
                    bus.read_positions(retries=1)
                    dts.append((time.perf_counter() - t0) * 1000.0)
                except Exception:
                    pass
            avg_ms = round(sum(dts) / len(dts), 1) if dts else None
            row["avg_ms"] = avg_ms

            # Step 2a: 用无害的 CMD 68=1 回包区分主臂 vs 已桥接从臂（重试 2 次防单次丢包误判）
            reply68 = None
            for _ in range(2):
                reply68 = bus._send(
                    build_frame(SYSTEM_ID, CMD_LEROBOT_MODE, bytes([1])),
                    expect_reply=True,
                    reply_timeout=0.24,
                    expected_cmd=CMD_LEROBOT_MODE,
                )
                if reply68 is not None:
                    break
                time.sleep(0.03)

            if reply68 is not None:
                row["role"] = "leader"
                row["positions"] = direct_pos
                row["mapped"] = map_leader_to_follower(direct_pos)
                row["detail"] = f"CMD 96 正常 + CMD 68=1 回包确认主臂 ({avg_ms}ms)"
            elif avg_ms is not None and avg_ms >= 9.5:
                # 严禁仅凭高延迟自动把设备改判为主臂（从臂总线异常/超时时也会 >=9.5ms）
                row["role"] = "ambiguous"
                row["positions"] = direct_pos
                row["detail"] = f"无 CMD 68=1 回包但读耗时偏高 ({avg_ms}ms)，未确认角色（疑似高延迟从臂或主臂丢包）"
            else:
                row["role"] = "follower"
                row["positions"] = direct_pos
                row["detail"] = f"从臂已在 LeRobot 桥接模式 ({avg_ms}ms)"
        else:
            # Step 2b: 未直接响应 CMD 96 -> 尝试发 CMD 68=1 进入从臂桥接模式后再读 CMD 96
            bus.enter_lerobot_mode()
            time.sleep(0.10)
            try:
                pos = bus.read_positions(retries=3)
                row["role"] = "follower"
                row["positions"] = pos
                row["detail"] = "已进入从臂桥接模式，CMD 96 读数正常"
            except Exception as exc:
                row["detail"] = f"无 NexArm 应答 ({exc})"
    except Exception as exc:
        row["role"] = "error"
        row["detail"] = str(exc)
    finally:
        bus.disconnect()
    rows.append(row)

# 多端口一致性防呆校验：禁止仅凭耗时差自动把两个未回包 CMD 68 的端口改判为主臂，改为保持歧义态
followers = [r for r in rows if r["role"] == "follower"]
leaders = [r for r in rows if r["role"] == "leader"]
if len(followers) > 1 and not leaders:
    for r in followers:
        r["role"] = "ambiguous"
        r["detail"] = f"多口均无 CMD 68=1 回包，保持未确认防止误判 ({r.get('avg_ms')}ms)"

print(json.dumps(rows, ensure_ascii=False))
"""
    try:
        completed = subprocess.run(
            [str(env_probe.python_exe), "-c", probe_code],
            env=build_conda_subproc_env(env_probe),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            check=False,
        )
        if completed.returncode == 0 and completed.stdout.strip():
            return json.loads(completed.stdout.strip().splitlines()[-1])
    except Exception as exc:
        print(red(f"自动协议探测异常：{exc}"))
    return []


def action_find_ports(env_probe: EnvProbeResult) -> None:
    """功能 [1]：检测主从臂串口号（默认免拔线智能协议探测，保留拔插回退）。"""
    clear_screen()
    print(cyan("═" * 78))
    print(bold("  [1] 检测主/从臂串口号（免拔线智能探测）"))
    print(cyan("═" * 78))
    print(dim("说明：默认通过 NexArm 通信协议自动区分主臂 (Leader) 与从臂 (Follower)，无需拔插 USB 线，"))
    print(dim("      全程只读不驱动运动、不掉力矩，识别后一键同步写入全部 YAML。\n"))

    print(bold("选择检测方式："))
    print(f"  [1] {green('免拔线智能自动识别主/从臂')}（推荐：1 秒识别并同步 YAML）")
    print("  [2] 直接手动输入主/从臂串口并写入全部 YAML")
    print("  [3] 兼容旧方式：调用官方 lerobot_find_port（需按提示拔插 USB）")
    print("  [0] 返回主菜单")

    sub = prompt_input("\n请选择", "1")
    if sub == "0":
        return

    new_follower: str | None = None
    new_leader: str | None = None

    if sub == "1":
        print(cyan("\n正在免拔线探测所有 USB 串口（只读协议握手）..."))
        results = auto_probe_nexarm_ports(env_probe)
        if not results:
            print(yellow("未检测到可用 USB 串口，请确认两台机械臂已插好数据线且 CH340 驱动正常。"))
        else:
            print()
            for r in results:
                port = str(r.get("port", "-"))
                role = str(r.get("role", "unknown"))
                pos = r.get("positions")
                detail = str(r.get("detail", ""))
                if role == "follower":
                    new_follower = port
                    print(f"  {green('● 从臂 (Follower)')} : {cyan(pad_col(port, 8))} pos={pos}  {dim(detail)}")
                elif role == "leader":
                    new_leader = port
                    print(f"  {green('● 主臂 (Leader)  ')} : {cyan(pad_col(port, 8))} pos={pos}  {dim(detail)}")
                elif role == "error":
                    print(f"  {red('✖ 串口异常       ')} : {pad_col(port, 8)} {detail}")
                else:
                    print(f"  {dim('○ 非 NexArm 设备 ')} : {pad_col(port, 8)} {r.get('description', '')} {dim(detail)}")

            if not new_follower:
                print(yellow("\n  [提示] 未探测到从臂 (Follower)，请检查从臂 USB 连接。"))
            if not new_leader:
                print(yellow("  [提示] 未探测到主臂 (Leader)，请检查主臂 USB 连接。"))
    elif sub == "2":
        cur = read_nexarm_yaml(TELEOP_YAML)
        new_follower = prompt_input("请输入【从臂 Follower】串口", cur.follower_port)
        new_leader = prompt_input("请输入【主臂 Leader】串口", cur.leader_port)
    elif sub == "3":
        cmd = [str(env_probe.python_exe), "-m", "lerobot.scripts.lerobot_find_port"]
        print(cyan("\n>>> 步骤 1/2：检测【从臂 (Follower/操作臂)】串口"))
        run_foreground_cmd(env_probe, cmd, title="lerobot_find_port - 检测从臂 (Follower)")
        val = prompt_input("请输入刚才测得的【从臂 Follower】串口（留空跳过）", "")
        if val:
            new_follower = val
        print(cyan("\n>>> 步骤 2/2：检测【主臂 (Leader/示教臂)】串口"))
        run_foreground_cmd(env_probe, cmd, title="lerobot_find_port - 检测主臂 (Leader)")
        val = prompt_input("请输入刚才测得的【主臂 Leader】串口（留空跳过）", "")
        if val:
            new_leader = val
    else:
        print(yellow("无效选项。"))
        pause_return()
        return

    if new_follower or new_leader:
        cur = read_nexarm_yaml(TELEOP_YAML)
        print(f"\n拟写入配置：从臂={cyan(new_follower or cur.follower_port)}  |  主臂={cyan(new_leader or cur.leader_port)}")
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
    finetune_policy_path: str | None = None
    existing_policies = discover_trained_policies()
    if existing_policies and prompt_yes_no("是否基于已有模型热启动微调（如比赛现场 10 分钟快速适配）？", default=False):
        print("\n本地已有预训练模型：")
        for idx, pol in enumerate(existing_policies[:6], start=1):
            ts = datetime.fromtimestamp(pol.mtime).strftime("%Y-%m-%d %H:%M")
            print(f"  [{idx}] {green(pol.label)}  {dim(f'({ts})')}")
        ppick = prompt_input("输入模型编号或路径", "1")
        if ppick.isdigit() and 1 <= int(ppick) <= len(existing_policies[:6]):
            finetune_policy_path = existing_policies[int(ppick) - 1].label
        else:
            finetune_policy_path = ppick

    task_slug = repo_id.split("/")[-1]
    suffix = f"{policy_type}_ft" if finetune_policy_path else policy_type
    default_out = f"outputs/train/{task_slug}_{suffix}"
    if (FINSH_ROOT / default_out).exists():
        default_out = f"outputs/train/{task_slug}_{suffix}_{datetime.now().strftime('%m%d_%H%M')}"
    output_dir = prompt_input("训练输出目录 (output_dir)", default_out)
    use_amp = prompt_yes_no("是否开启自动混合精度 AMP（4060/5060/5070 强烈建议开启，省显存且提速）？", default=rec_amp)
    use_img_aug = prompt_yes_no(
        "是否开启图像增强 image_transforms（强烈推荐：自动光照/色温抖动，提升跨场地泛化）？",
        default=True,
    )
    batch_size = prompt_input("批量大小 (batch_size：8GB显存建议 8~16，12GB建议 16~24)", str(rec_bs if use_amp else max(8, rec_bs // 2)))
    num_workers = prompt_input("数据加载线程数 (num_workers：Windows 建议 2，内存紧张或卡顿可填 0)", str(rec_workers))
    default_steps = "8000" if finetune_policy_path else "50000"
    default_save = "4000" if finetune_policy_path else "10000"
    steps = prompt_input(f"训练总步数 (steps，微调建议 5000~10000，全新训练建议 50000~100000)", default_steps)
    save_freq = prompt_input("检查点保存间隔 (save_freq)", default_save)

    extra_args: list[str] = []
    if finetune_policy_path:
        ft_lr = prompt_input("微调学习率 (policy.optimizer_lr，建议 2e-5)", "2e-5")
        if ft_lr:
            extra_args.append(f"--policy.optimizer_lr={ft_lr}")
    elif prompt_yes_no("是否微调高级超参（kl_weight / optimizer_lr）？", default=False):
        kl = prompt_input("policy.kl_weight（默认 10.0，动作保守可降为 5.0/1.0）", "10.0")
        lr = prompt_input("policy.optimizer_lr（默认 1e-5，收敛慢可试 5e-5/1e-4）", "1e-5")
        if kl:
            extra_args.append(f"--policy.kl_weight={kl}")
        if lr:
            extra_args.append(f"--policy.optimizer_lr={lr}")

    # 注：按 README_NEXARM.md 提示，训练直接使用命令行参数，不混用 --config_path=train.yaml 以免 JSON 覆盖报错
    policy_arg = f"--policy.path={finetune_policy_path}" if finetune_policy_path else f"--policy.type={policy_type}"
    cmd = [
        str(env_probe.python_exe),
        "-m",
        "lerobot.scripts.lerobot_train",
        f"--dataset.repo_id={repo_id}",
        policy_arg,
        f"--policy.use_amp={'true' if use_amp else 'false'}",
        f"--dataset.image_transforms.enable={'true' if use_img_aug else 'false'}",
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
    max_rel = prompt_input("单步安全限幅 max_relative_target (推荐 200.0 防猛甩，填 0 不限幅)", "200.0")
    n_act = prompt_input("可选覆写 n_action_steps（回车保持模型默认；填 20~30 可加快视觉重规划）", "")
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
    try:
        max_rel_val = float(max_rel)
        if max_rel_val > 0:
            cmd.append(f"--robot.max_relative_target={max_rel_val}")
    except ValueError:
        pass
    if n_act.isdigit() and int(n_act) > 0:
        cmd.append(f"--policy.n_action_steps={int(n_act)}")

    if not prompt_yes_no("\n确认工作区无障碍物，开始真机策略推理？", default=True):
        return

    run_foreground_cmd(env_probe, cmd, title=f"真机模型推理 ({policy_path})")
    pause_return()


def _load_sorting_json() -> dict[str, Any]:
    if not SORTING_BINS_JSON.is_file():
        return {}
    try:
        data = json.loads(SORTING_BINS_JSON.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_sorting_json(data: dict[str, Any]) -> None:
    SORTING_BINS_JSON.parent.mkdir(parents=True, exist_ok=True)
    tmp = SORTING_BINS_JSON.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(SORTING_BINS_JSON)


def read_sorting_summary() -> str:
    data = _load_sorting_json()
    if not data:
        return dim("未配置 examples/nexarm/sorting_bins.json")
    url = str(data.get("backend_url") or "http://127.0.0.1:8000")
    bins = data.get("bins") or {}
    total_bins = len(bins)
    calibrated = sum(1 for v in bins.values() if isinstance(v, dict) and v.get("drop_pose"))
    cam = data.get("classify_camera", "wrist")
    mode = data.get("classify_mode", "after")
    cal_txt = green(f"{calibrated}/{total_bins}") if calibrated > 0 else yellow(f"0/{total_bins}（待示教）")
    return f"{cyan(url)}  |  已标定料筐 {cal_txt}  |  判类={cam}/{mode}"


def action_jade_sorting(env_probe: EnvProbeResult) -> None:
    """功能 [7]：gem-ai 后端 /api/predict_image 视觉判类 + ACT 抓取 + 分框投放联动菜单。"""
    py = str(env_probe.python_exe)
    script = str(JADE_SORTING_SCRIPT)

    while True:
        clear_screen()
        cfg = _load_sorting_json()
        url = str(cfg.get("backend_url") or "http://127.0.0.1:8000")
        cam = str(cfg.get("classify_camera") or "wrist")
        mode = str(cfg.get("classify_mode") or "after")
        thr = float(cfg.get("confidence_threshold", 0.5))
        roi = cfg.get("classify_roi")
        pick_s = cfg.get("pick_seconds", 8.0)
        bins = cfg.get("bins") or {}
        poses = cfg.get("poses") or {}
        calibrated_bins = [f"{v.get('number', '?')}:{v.get('label', k)}" for k, v in bins.items() if isinstance(v, dict) and v.get("drop_pose")]

        print(cyan("═" * 78))
        print(bold("  [7] 玉石后端联动分拣（gem-ai /api/predict_image + ACT 抓取 + 分框投放）"))
        print(cyan("═" * 78))
        print(f"  gem-ai 后端  : {cyan(url)}  |  置信度阈值: {thr:.0%}  |  上报大屏: {cfg.get('report_sorting', True)}")
        print(f"  判类策略     : 相机={cam}  |  时机={mode}（after=抓起后拍特写 / before=抓取前拍）  |  ROI={roi or '全图'}")
        print(
            f"  基础点位     : home={'✓' if poses.get('home') else '未标'}  |  "
            f"lightbox={'✓' if poses.get('lightbox') else '未标'}  |  "
            f"inspect={'✓' if poses.get('inspect') else '未标'}  |  "
            f"transfer={'✓' if poses.get('transfer') else '未标'}"
        )
        print(f"  已标定料筐   : {green(', '.join(calibrated_bins)) if calibrated_bins else yellow('尚未标定（请先执行 [3] 示教点位）')}")
        print(dim("─" * 78))
        print("  [1] 检测 gem-ai 后端连接与分类模型状态  (GET /health + /api/sorting/bins)")
        print("  [2] 单帧拍照测试 /api/predict_image     (验证玉石识别类别与目标料筐)")
        print("  [3] 示教/标定待命位、中转位与 6 料筐点位 (写入 examples/nexarm/sorting_bins.json)")
        print("  [4] 安全空载测试单个料筐投放动作        (验证平滑轨迹不碰撞)")
        print("  [5] 启动完整闭环联动分拣                (ACT 抓取 -> 后端判类 -> 平滑分框 -> 上报统计)")
        print("  [6] 修改联动参数                        (后端地址 / 置信度阈值 / 相机 / ROI / 抓取时长)")
        print("  [0] 返回主菜单")

        sub = prompt_input("\n请选择", "0")
        if sub == "0":
            return

        if not JADE_SORTING_SCRIPT.is_file():
            print(red(f"未找到联动脚本: {JADE_SORTING_SCRIPT}"))
            pause_return("按回车返回...")
            continue

        if sub == "1":
            run_foreground_cmd(env_probe, [py, script, "check-backend"], title="检测 gem-ai 后端联动状态")
            pause_return("按回车返回联动菜单...")
        elif sub == "2":
            cam_in = prompt_input("拍照摄像头 (wrist / front 或索引号)", cam)
            roi_default = ",".join(map(str, roi)) if isinstance(roi, list) and len(roi) == 4 else ""
            roi_in = prompt_input("可选裁剪区域 x,y,w,h（回车使用全图）", roi_default)
            cmd = [py, script, "classify-once", f"--camera={cam_in}"]
            if roi_in.strip():
                cmd.append(f"--roi={roi_in.strip()}")
            run_foreground_cmd(env_probe, cmd, title="单帧拍照测试 /api/predict_image")
            pause_return("按回车返回联动菜单...")
        elif sub == "3":
            use_leader = prompt_yes_no("是否通过拖动主臂示教（选 Y 不释放从臂力矩；选 N 手扶释放从臂力矩）？", default=False)
            cmd = [py, script, "teach-poses"]
            if use_leader:
                cmd.append("--use-leader")
            run_foreground_cmd(env_probe, cmd, title="示教料筐与安全点位")
            pause_return("按回车返回联动菜单...")
        elif sub == "4":
            print("\n可用料筐 ID：" + ", ".join(f"{k}({v.get('label', k)})" for k, v in bins.items()))
            bid = prompt_input("请输入要测试的料筐 ID", "Jade")
            run_foreground_cmd(env_probe, [py, script, "test-bin", f"--bin={bid}"], title=f"空载测试料筐 {bid}")
            pause_return("按回车返回联动菜单...")
        elif sub == "5":
            policies = discover_trained_policies()
            if policies:
                print("\n本地已发现 ACT 模型检查点：")
                for idx, pol in enumerate(policies, start=1):
                    ts = datetime.fromtimestamp(pol.mtime).strftime("%Y-%m-%d %H:%M")
                    print(f"  [{idx}] {green(pol.label)}  {dim(f'({ts})')}")
                pick = prompt_input("输入编号选择模型，或直接输入 pretrained_model 路径", "1")
                policy_path = policies[int(pick) - 1].label if (pick.isdigit() and 1 <= int(pick) <= len(policies)) else pick
            else:
                policy_path = prompt_input("请输入 ACT pretrained_model 目录路径", "outputs/train/nexarm_jade_act/checkpoints/last/pretrained_model")
            mode_in = prompt_input("判类时机 (after=抓起后拍特写 / before=抓取前拍)", mode)
            cam_in = prompt_input("判类摄像头 (wrist / front)", cam)
            pick_in = prompt_input("ACT 通用抓取阶段时长 (秒)", str(pick_s))
            n_act = prompt_input("可选覆写 n_action_steps（回车默认，填 20~30 加快重规划）", "")
            report_on = prompt_yes_no("分拣入筐后是否同步上报 gem-ai 大屏 (/api/sorting)？", default=bool(cfg.get("report_sorting", True)))
            dry_run = prompt_yes_no("是否开启 dry-run（仅测抓取+判类，暂不执行分框投放）？", default=False)
            cmd = [
                py,
                script,
                "run",
                f"--policy-path={policy_path}",
                f"--classify-mode={mode_in}",
                f"--classify-camera={cam_in}",
                f"--pick-seconds={pick_in}",
                "--report-sorting" if report_on else "--no-report-sorting",
            ]
            if n_act.isdigit() and int(n_act) > 0:
                cmd.append(f"--n-action-steps={int(n_act)}")
            if dry_run:
                cmd.append("--dry-run")
            run_foreground_cmd(env_probe, cmd, title="玉石后端联动闭环分拣")
            pause_return("按回车返回联动菜单...")
        elif sub == "6":
            new_url = prompt_input("gem-ai 后端地址", url).rstrip("/")
            new_thr = prompt_input("置信度阈值 (0~1，低于此值转入待人工判读)", str(thr))
            new_cam = prompt_input("默认判类摄像头 (wrist / front)", cam)
            new_mode = prompt_input("默认判类时机 (after / before)", mode)
            roi_default = ",".join(map(str, roi)) if isinstance(roi, list) and len(roi) == 4 else ""
            new_roi = prompt_input("默认判类 ROI (x,y,w,h，留空或填 none 表示全图)", roi_default)
            new_pick = prompt_input("ACT 抓取阶段时长 (秒)", str(pick_s))
            new_max_rel = prompt_input("单步安全限幅 max_relative_target (推荐 200.0)", str(cfg.get("max_relative_target", 200.0)))
            new_rep = prompt_yes_no("默认上报 /api/sorting 统计？", default=bool(cfg.get("report_sorting", True)))

            cfg["backend_url"] = new_url
            try:
                cfg["confidence_threshold"] = max(0.0, min(1.0, float(new_thr)))
            except ValueError:
                pass
            cfg["classify_camera"] = new_cam
            cfg["classify_mode"] = new_mode if new_mode in ("before", "after") else "after"
            if not new_roi.strip() or new_roi.strip().lower() in ("none", "null", "off"):
                cfg["classify_roi"] = None
            else:
                parts = [p.strip() for p in new_roi.split(",")]
                if len(parts) == 4 and all(p.lstrip("-").isdigit() for p in parts):
                    cfg["classify_roi"] = [int(p) for p in parts]
            try:
                cfg["pick_seconds"] = max(1.0, float(new_pick))
            except ValueError:
                pass
            try:
                val = float(new_max_rel)
                cfg["max_relative_target"] = val if val > 0 else None
            except ValueError:
                pass
            cfg["report_sorting"] = new_rep
            _save_sorting_json(cfg)
            print(green(f"\n已保存联动配置到 {SORTING_BINS_JSON}"))
            pause_return("按回车返回联动菜单...")
        else:
            print(yellow("无效选项，请重新输入。"))
            time.sleep(0.8)


def action_config_wizard() -> None:
    """功能 [8]：快捷配置向导，统一同步串口/摄像头/帧率到所有 YAML。"""
    clear_screen()
    cur = read_nexarm_yaml(TELEOP_YAML)
    print(cyan("═" * 78))
    print(bold("  [8] 快捷配置向导（同步更新 teleoperate / record / inference.yaml）"))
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
    """功能 [9]：验证安装、数据集可视化、均值坍缩自检、补装依赖与打开目录。"""
    while True:
        clear_screen()
        print(cyan("═" * 78))
        print(bold("  [9] 实用工具箱与环境维护"))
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


def _list_saved_trajectories() -> list[dict[str, Any]]:
    if not TRAJECTORIES_DIR.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for p in sorted(TRAJECTORIES_DIR.glob("*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("frames"), list) and data["frames"]:
                fps = max(1.0, float(data.get("fps", 60)))
                out.append(
                    {
                        "name": str(data.get("name", p.stem)),
                        "frames": len(data["frames"]),
                        "fps": fps,
                        "duration_s": round(len(data["frames"]) / fps, 1),
                        "mode": str(data.get("mode", "teleop")),
                    }
                )
        except Exception:
            continue
    return out


def action_quick_test(env_probe: EnvProbeResult) -> None:
    """功能 [T]：快速测试、完整轨迹录制回放与移动机械臂菜单。"""
    py = str(env_probe.python_exe)
    script = str(QUICK_TEST_SCRIPT)

    while True:
        clear_screen()
        cur = read_nexarm_yaml(TELEOP_YAML)
        cfg = _load_sorting_json()
        poses = cfg.get("poses") or {}
        trajs = _list_saved_trajectories()
        traj_map = {t["name"]: t for t in trajs}

        lb_traj = traj_map.get("lightbox")
        lb_pose = poses.get("lightbox")
        home_pose = poses.get("home")
        tf_pose = poses.get("transfer")

        lb_traj_txt = (
            green(f"✓ 已录制 ({lb_traj['frames']}帧 / {lb_traj['duration_s']}s)")
            if lb_traj
            else yellow("未录制（推荐用 [3] 现场录制）")
        )

        j_limits = cfg.get("joint_limits")
        id2_max = j_limits[1][1] if (isinstance(j_limits, list) and len(j_limits) >= 2 and len(j_limits[1]) == 2) else 3120

        print(cyan("═" * 78))
        print(bold("  [T] 快速测试、完整轨迹录制回放与移动机械臂"))
        print(cyan("═" * 78))
        print(f"  当前配置串口 : 从臂={cyan(cur.follower_port)}  |  主臂={cyan(cur.leader_port)}  |  软限位保护: {green(f'ID2≤{id2_max}')}")
        print(yellow("  防抢控提示   : 电脑回放/控制从臂时，从臂需在默认 WiFi AP 模式（关闭 ESP-NOW），否则通电主臂会无线抢控！"))
        print(f"  灯箱完整轨迹 : {lb_traj_txt}  |  全部已存轨迹: {cyan(str(len(trajs)))} 条")
        print(
            f"  常用单点状态 : lightbox={green('✓') if lb_pose else yellow('未标')}  |  "
            f"home={green('✓') if home_pose else yellow('未标')}  |  "
            f"transfer={green('✓') if tf_pose else dim('未标')}"
        )
        print(dim("─" * 78))
        print("  [1] 小幅度测试主臂          (临时上力矩 -> 腕/底座/夹爪微动复位 -> 自动卸力矩)")
        print("  [2] 小幅度测试从臂          (夹爪/腕/底座微动复位，全程保持力矩防下坠)")
        print("  [3] 移动从臂到灯箱          (优先按 30Hz 完整轨迹进/退灯箱，防碰撞且精准到位)")
        print("  [4] 录制/回放完整轨迹       (主从联动或手扶录制任意轨迹，支持正向/反向原路退回)")
        print("  [5] 移动从臂回待命位        (自动限速平滑移至 poses.home 安全高位)")
        print("  [6] 快速标定常用单点        (lightbox / home / transfer 写入 sorting_bins.json)")
        print("  [7] 单独控制从臂夹爪开合    (张开 / 合拢 / 自定义位置，便于放取玉石)")
        print("  [8] 实时读取主/从臂关节位置 (纯只读不动臂，核对主臂映射值与从臂偏差)")
        print("  [0] 返回主菜单")

        sub = prompt_input("\n请选择", "0")
        if sub == "0":
            return

        if not QUICK_TEST_SCRIPT.is_file():
            print(red(f"未找到快速测试脚本: {QUICK_TEST_SCRIPT}"))
            pause_return("按回车返回...")
            continue

        if sub == "1":
            l_port = prompt_input("主臂 (Leader) 串口", cur.leader_port)
            prof = prompt_input("自检模式 (two-axis=两轴排错 ID3→ID2 / full=完整 5 轴自检)", "two-axis").strip().lower()
            prof = "two-axis" if prof in ("two-axis", "two_axis", "2") else "full"
            cmd = [py, script, "test-leader", f"--port={l_port}", f"--profile={prof}"]
            if prof == "full":
                inc_b = prompt_input("是否包含底座 ID1 ±90 测试（需先确认灯箱/线缆净空）[y/N]", "n").strip().lower()
                if inc_b in ("y", "yes"):
                    cmd.append("--include-base")
            run_foreground_cmd(env_probe, cmd, title=f"主臂分轴闭环自检 ({l_port}, {prof})")
            pause_return("按回车返回 [T] 测试菜单...")
        elif sub == "2":
            f_port = prompt_input("从臂 (Follower) 串口", cur.follower_port)
            prof = prompt_input("自检模式 (two-axis=两轴排错 ID3→ID2 / full=完整 5 轴自检)", "two-axis").strip().lower()
            prof = "two-axis" if prof in ("two-axis", "two_axis", "2") else "full"
            cmd = [py, script, "test-follower", f"--port={f_port}", f"--profile={prof}"]
            if prof == "full":
                inc_b = prompt_input("是否包含底座 ID1 ±90 测试（需先确认灯箱/线缆净空）[y/N]", "n").strip().lower()
                if inc_b in ("y", "yes"):
                    cmd.append("--include-base")
            run_foreground_cmd(env_probe, cmd, title=f"从臂分轴闭环自检 ({f_port}, {prof})")
            pause_return("按回车返回 [T] 测试菜单...")
        elif sub == "3":
            f_port = prompt_input("从臂 (Follower) 串口", cur.follower_port)
            if lb_traj:
                print(f"\n  已发现灯箱完整轨迹 `lightbox`（{lb_traj['frames']} 帧 / {lb_traj['duration_s']}s）：")
                print("    [a] 正向回放完整轨迹 -> 进入灯箱（推荐）")
                print("    [b] 反向回放完整轨迹 -> 沿原路安全退出灯箱")
                print("    [c] 重新录制灯箱完整轨迹（主从联动 / 手扶从臂）")
                print("    [d] 使用单点坐标自动限速平滑移动（poses.lightbox）")
                act = prompt_input("请选择操作 (a / b / c / d)", "a").lower()
            else:
                print(yellow("\n  [提示] 尚未录制灯箱完整轨迹 `lightbox`（单点直连跨度大时易偏离或碰箱壁，推荐录制完整轨迹）。"))
                print("    [c] 立即录制灯箱完整轨迹（推荐：拖动主臂实时带动从臂进灯箱，自动记全程 30Hz 轨迹）")
                print("    [d] 改用单点坐标自动限速平滑移动（poses.lightbox）")
                act = prompt_input("请选择操作 (c / d)", "c").lower()

            if act in ("a", "b"):
                speed = prompt_input("回放倍速（0.5=半速更稳 / 1.0=原速）", "1.0")
                grip = prompt_input("夹爪模式 (recorded=按录制动作 / keep=保持当前 / open=到位张开)", "recorded").lower()
                if grip not in ("recorded", "keep", "open"):
                    grip = "recorded"
                cmd = [py, script, "play-traj", "--name=lightbox", f"--port={f_port}", f"--speed={speed}", f"--gripper={grip}"]
                if act == "b":
                    cmd.append("--reverse")
                title = "反向原路退出灯箱" if act == "b" else "沿完整轨迹进入灯箱"
                run_foreground_cmd(env_probe, cmd, title=title)
                pause_return("按回车返回 [T] 测试菜单...")
            elif act == "c":
                print("\n  录制模式：")
                print("    [1] teleop   - 主从实时联动（主臂带动从臂边看边进灯箱，最精准防撞，推荐！）")
                print("    [2] follower - 手扶从臂自由拖动（释放从臂力矩手扶走到灯箱，结束自动锁止）")
                print("    [3] leader   - 仅录主臂映射（从臂不动）")
                m_pick = prompt_input("选择录制模式 (1 / 2 / 3)", "1")
                mode = {"1": "teleop", "2": "follower", "3": "leader"}.get(m_pick, "teleop")
                cmd = [py, script, "record-traj", "--name=lightbox", f"--mode={mode}", f"--port={f_port}"]
                if mode in ("teleop", "leader"):
                    l_port = prompt_input("主臂 (Leader) 串口", cur.leader_port)
                    cmd.append(f"--leader-port={l_port}")
                rc = run_foreground_cmd(env_probe, cmd, title="录制灯箱完整轨迹 (lightbox)")
                if rc == 0 and prompt_yes_no("\n轨迹录制完成（从臂当前已在灯箱内）！是否先用 0.8x 倍速【反向原路】安全退回起点？", default=False):
                    run_foreground_cmd(
                        env_probe,
                        [py, script, "play-traj", "--name=lightbox", "--reverse", f"--port={f_port}", "--speed=0.8"],
                        title="反向原路安全退出灯箱",
                    )
                pause_return("按回车返回 [T] 测试菜单...")
            elif act == "d":
                if not lb_pose:
                    print(yellow("\n尚未标定单点 poses.lightbox，请先使用 [6] 标定单点或 [c] 录制完整轨迹。"))
                    pause_return("按回车返回 [T] 测试菜单...")
                    continue
                grip_mode = prompt_input("移动时夹爪模式 (keep=保持当前 / open=张开 / target=用标定值)", "keep").lower()
                if grip_mode not in ("keep", "open", "target"):
                    grip_mode = "keep"
                dur = prompt_input("平滑移动耗时秒数（填 0 表示按关节跨度自动安全限速，推荐 0）", "0")
                cmd = [py, script, "move-pose", "--pose=lightbox", f"--port={f_port}", f"--gripper={grip_mode}", f"--duration={dur}"]
                if tf_pose and prompt_yes_no("是否先途经中转高点 (transfer) 再进入灯箱？", default=True):
                    cmd.append("--via-transfer")
                run_foreground_cmd(env_probe, cmd, title="单点平滑移动从臂到灯箱")
                pause_return("按回车返回 [T] 测试菜单...")
        elif sub == "4":
            print("\n  完整轨迹管理（保存于 examples/nexarm/trajectories/）：")
            if trajs:
                for idx, t in enumerate(trajs, start=1):
                    print(f"    [{idx}] {green(t['name']):<16}  {t['frames']}帧 / {t['duration_s']}s ({t['mode']})")
            else:
                print(dim("    （暂无已录制轨迹）"))
            print(dim("  ────────────────────────────────────────"))
            print("    [r] 录制新轨迹（或覆盖已有轨迹）")
            print("    [p] 正向回放已有轨迹")
            print("    [b] 反向回放已有轨迹（沿原路退回起点）")
            print("    [0] 返回")
            op = prompt_input("请选择操作 (r / p / b / 0)", "r").lower()
            if op == "0":
                continue
            f_port = prompt_input("从臂 (Follower) 串口", cur.follower_port)
            if op == "r":
                t_name = prompt_input("请输入轨迹名称（如 lightbox / to_bin1 / pick_path）", "lightbox")
                print("    [1] teleop (主从实时联动，推荐)  [2] follower (手扶从臂)  [3] leader (仅主臂)")
                m_pick = prompt_input("选择录制模式 (1 / 2 / 3)", "1")
                mode = {"1": "teleop", "2": "follower", "3": "leader"}.get(m_pick, "teleop")
                cmd = [py, script, "record-traj", f"--name={t_name}", f"--mode={mode}", f"--port={f_port}"]
                if mode in ("teleop", "leader"):
                    l_port = prompt_input("主臂 (Leader) 串口", cur.leader_port)
                    cmd.append(f"--leader-port={l_port}")
                run_foreground_cmd(env_probe, cmd, title=f"录制完整轨迹 ({t_name})")
                pause_return("按回车返回 [T] 测试菜单...")
            elif op in ("p", "b"):
                if not trajs:
                    print(yellow("暂无可回放的轨迹，请先录制。"))
                    pause_return("按回车返回 [T] 测试菜单...")
                    continue
                pick = prompt_input("输入编号或轨迹名称", "1")
                t_name = trajs[int(pick) - 1]["name"] if (pick.isdigit() and 1 <= int(pick) <= len(trajs)) else pick
                speed = prompt_input("回放倍速（0.5~1.5，默认 1.0）", "1.0")
                grip = prompt_input("夹爪模式 (recorded / keep / open)", "recorded").lower()
                if grip not in ("recorded", "keep", "open"):
                    grip = "recorded"
                cmd = [py, script, "play-traj", f"--name={t_name}", f"--port={f_port}", f"--speed={speed}", f"--gripper={grip}"]
                if op == "b":
                    cmd.append("--reverse")
                run_foreground_cmd(env_probe, cmd, title=f"{'反向' if op == 'b' else '正向'}回放轨迹 ({t_name})")
                pause_return("按回车返回 [T] 测试菜单...")
        elif sub == "5":
            f_port = prompt_input("从臂 (Follower) 串口", cur.follower_port)
            if not home_pose:
                print(yellow("\n[提示] 尚未标定待命位 (poses.home)。"))
                if not prompt_yes_no("是否现在现场标定待命位 (home)？", default=True):
                    continue
                use_leader = prompt_yes_no("是否通过拖动主臂示教待命位（选 Y 不掉从臂力矩）？", default=True)
                teach_cmd = [py, script, "teach-quick-pose", "--pose=home", f"--port={f_port}"]
                if use_leader:
                    l_port = prompt_input("主臂 (Leader) 串口", cur.leader_port)
                    teach_cmd.extend(["--use-leader", f"--leader-port={l_port}"])
                run_foreground_cmd(env_probe, teach_cmd, title="现场标定待命位 (home)")
                if not (_load_sorting_json().get("poses") or {}).get("home"):
                    pause_return("按回车返回 [T] 测试菜单...")
                    continue
                if not prompt_yes_no("\n待命位已标定完成，是否立即回待命位？", default=True):
                    continue
            grip_mode = prompt_input("复位时夹爪模式 (keep=保持当前 / open=张开 / target=用标定值)", "keep").lower()
            if grip_mode not in ("keep", "open", "target"):
                grip_mode = "keep"
            cmd = [py, script, "move-pose", "--pose=home", f"--port={f_port}", f"--gripper={grip_mode}"]
            if tf_pose and prompt_yes_no("是否先途经中转高点 (transfer) 再回待命位？", default=False):
                cmd.append("--via-transfer")
            run_foreground_cmd(env_probe, cmd, title="移动从臂回待命位 (home)")
            pause_return("按回车返回 [T] 测试菜单...")
        elif sub == "6":
            print("\n可选标定目标：lightbox (灯箱位) / home (待命位) / transfer (中转高点) / all (依次标定全部 3 个)")
            pose_choice = prompt_input("要标定的点位名称", "all").lower()
            if pose_choice not in ("lightbox", "home", "transfer", "inspect", "all"):
                pose_choice = "all"
            use_leader = prompt_yes_no(
                "是否通过拖动主臂示教（选 Y 从臂不掉力矩更安全；选 N 手扶释放从臂力矩）？",
                default=True,
            )
            f_port = prompt_input("从臂 (Follower) 串口", cur.follower_port)
            cmd = [py, script, "teach-quick-pose", f"--pose={pose_choice}", f"--port={f_port}"]
            if use_leader:
                l_port = prompt_input("主臂 (Leader) 串口", cur.leader_port)
                cmd.extend(["--use-leader", f"--leader-port={l_port}"])
            run_foreground_cmd(env_probe, cmd, title=f"快速标定单点 ({pose_choice})")
            pause_return("按回车返回 [T] 测试菜单...")
        elif sub == "7":
            f_port = prompt_input("从臂 (Follower) 串口", cur.follower_port)
            print("\n  [o] 张开夹爪 (open)   [c] 合拢夹爪 (close)   [数值] 指定 1195~2833 之间位置")
            act = prompt_input("请选择夹爪动作 (o / c / 数值)", "o").strip().lower()
            if act in ("o", "open"):
                cmd = [py, script, "gripper", "--action=open", f"--port={f_port}"]
            elif act in ("c", "close"):
                cmd = [py, script, "gripper", "--action=close", f"--port={f_port}"]
            elif act.isdigit():
                cmd = [py, script, "gripper", "--action=set", f"--value={act}", f"--port={f_port}"]
            else:
                print(yellow("无效输入，已取消。"))
                time.sleep(0.8)
                continue
            run_foreground_cmd(env_probe, cmd, title="从臂夹爪控制")
            pause_return("按回车返回 [T] 测试菜单...")
        elif sub == "8":
            f_port = prompt_input("从臂 (Follower) 串口", cur.follower_port)
            l_port = prompt_input("主臂 (Leader) 串口", cur.leader_port)
            run_foreground_cmd(
                env_probe,
                [py, script, "read-joints", f"--port={f_port}", f"--leader-port={l_port}"],
                title="只读查看主/从臂 6 轴关节位置",
            )
            pause_return("按回车返回 [T] 测试菜单...")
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
        print("  [1] 检测主/从臂串口号       (免拔线智能识别 + 一键同步 YAML)")
        print("  [2] 扫描摄像头 ID           (lerobot_find_cameras opencv + 同步 YAML)")
        print("  [3] 主从遥操作控制          (配置文件 / 无视觉 / 单视觉 / 双视觉)")
        print("  [4] 采集示范数据集          (lerobot_record -> examples/nexarm/record.yaml)")
        print("  [5] 训练策略模型 (ACT)      (支持图像增强 image_transforms / 微调 / 断点续训)")
        print("  [6] 真机模型推理测试        (lerobot_rollout + max_relative_target 安全限幅)")
        print("  [7] 玉石后端联动分拣        (gem-ai /api/predict_image + ACT 抓取 + 分框投放)")
        print("  [8] 快捷配置向导            (统一修改串口 / 摄像头 / 帧率到全部 YAML)")
        print("  [9] 实用工具箱与环境维护    (验证安装 / 数据集可视化 / 补装训练或 CUDA 依赖)")
        print("  [T] 快速测试与移动机械臂    (小幅测试主/从臂 / 移至灯箱 / 复位 / 夹爪 / 读关节)")
        print("  [R] 刷新状态面板            (重新探测环境、数据集与模型)")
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
            action_jade_sorting(env_probe)
        elif choice == "8":
            action_config_wizard()
        elif choice == "9":
            env_probe = action_toolbox(env_probe)
        elif choice.lower() == "t":
            action_quick_test(env_probe)
        elif choice.lower() == "r":
            env_probe = probe_python_env(env_probe.python_exe, env_probe.env_name)
        elif choice == "0":
            print(green("\n已安全退出 NexArm 控制台。"))
            break
        else:
            print(yellow("无效选项，请输入 0-9、T 或 R。"))
            time.sleep(0.8)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python nexarm.py",
        description="NexArm 模仿学习机械臂（LeRobot / finsh）统一交互式控制台",
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=("port", "cameras", "teleop", "record", "train", "rollout", "sort", "test"),
        help="可选快捷直达命令：port / cameras / teleop / record / train / rollout / sort / test（不传则进入交互菜单）",
    )
    parser.add_argument(
        "-e",
        "--conda-env",
        default=None,
        help=f"指定要使用的 Conda 环境名称或路径（默认自动优先使用 `{DEFAULT_CONDA_ENV}`）",
    )
    setup = parser.add_mutually_exclusive_group()
    setup.add_argument(
        "--setup",
        action="store_true",
        help=f"一键创建或复用 {DEFAULT_CONDA_ENV} 环境，安装 LeRobot、训练和 Studio 依赖。配合 --check-only 可在配置后退出",
    )
    setup.add_argument("--setup-planner", action="store_true", help="安装并检查拍照位规划引擎后退出")
    setup.add_argument(
        "--setup-studio",
        action="store_true",
        help="为已有 NexArm 环境补装并校验 Studio 网关依赖后退出，不启动网关",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="仅检查 Conda 环境、依赖、YAML 配置与本地模型/数据集状态后退出",
    )
    parser.add_argument(
        "--studio",
        action="store_true",
        help="启动生产级 Web 3D 数字孪生工控台 NexArm Industrial Studio（默认行为）",
    )
    parser.add_argument(
        "--tk",
        "--gui",
        dest="tk",
        action="store_true",
        help="使用经典 Tkinter 轻量桌面界面 (nexarm_gui.py)",
    )
    parser.add_argument(
        "--tui",
        action="store_true",
        help="使用经典终端数字菜单（无图形界面）",
    )
    parser.add_argument(
        "--port",
        type=int,
        help=f"指定 Studio 端口。默认优先使用 {DEFAULT_STUDIO_PORT}，不可用时自动换端口。传 0 由系统分配",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="启动 Studio 后端服务但不自动弹出桌面浏览器窗口",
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
        if passthrough:
            return run_foreground_cmd(env_probe, [py, "-m", "lerobot.scripts.lerobot_find_port", *passthrough], title="检测串口")
        results = auto_probe_nexarm_ports(env_probe)
        for r in results:
            print(f"{r.get('port')}: role={r.get('role')} pos={r.get('positions')} ({r.get('detail')})")
        return 0 if any(r.get("role") in ("leader", "follower") for r in results) else 1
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
    if command == "sort":
        if passthrough:
            return run_foreground_cmd(
                env_probe,
                [py, str(JADE_SORTING_SCRIPT), *passthrough],
                title="玉石后端联动分拣",
            )
        action_jade_sorting(env_probe)
        return 0
    if command == "test":
        if passthrough:
            return run_foreground_cmd(
                env_probe,
                [py, str(QUICK_TEST_SCRIPT), *passthrough],
                title="机械臂快速测试与移动",
            )
        action_quick_test(env_probe)
        return 0
    return 1


def _find_chromium_app_exe() -> str | None:
    """查找本机 Edge / Chrome 可执行文件，用于以无边框独立窗口 (`--app=`) 打开 Studio。"""
    candidates = [
        shutil.which("msedge"),
        shutil.which("chrome"),
        shutil.which("chromium"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ]
    for path in candidates:
        if path and Path(path).is_file():
            return str(path)
    return None


def _maximize_window_by_title_async(title_keyword: str, timeout_s: float = 8.0) -> None:
    """Windows 下兜底最大化指定标题窗口（解决 Edge 已有进程时忽略 --start-maximized 的情况）。"""
    if os.name != "nt":
        return

    def _worker() -> None:
        try:
            import ctypes

            user32 = ctypes.windll.user32
            SW_MAXIMIZE = 3
            WNDENUMPROC = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline:
                found_hwnd = 0

                def _cb(hwnd, _lparam):
                    nonlocal found_hwnd
                    if not user32.IsWindowVisible(hwnd):
                        return True
                    length = user32.GetWindowTextLengthW(hwnd)
                    if length <= 0:
                        return True
                    buf = ctypes.create_unicode_buffer(length + 1)
                    user32.GetWindowTextW(hwnd, buf, length + 1)
                    if title_keyword in buf.value:
                        found_hwnd = hwnd
                        return False
                    return True

                user32.EnumWindows(WNDENUMPROC(_cb), 0)
                if found_hwnd:
                    user32.ShowWindow(found_hwnd, SW_MAXIMIZE)
                    return
                time.sleep(0.2)
        except Exception:
            pass

    import threading

    threading.Thread(target=_worker, name="nexarm-maximize-win", daemon=True).start()


def select_studio_port(requested: int | None) -> int:
    """在启动硬件网关前试绑定本机端口，避开已占用和 Windows 保留的端口。"""
    if requested is not None and not 0 <= requested <= 65535:
        raise ValueError("端口号应在 0 到 65535 之间")

    def probe(candidate: int) -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", candidate))
            sock.listen(1)
            return sock.getsockname()[1]

    if requested is not None:
        return probe(requested)
    for candidate in (DEFAULT_STUDIO_PORT, FALLBACK_STUDIO_PORT):
        try:
            return probe(candidate)
        except OSError as exc:
            reason = "系统保留或禁止访问" if isinstance(exc, PermissionError) else str(exc)
            print(yellow(f"本机端口 {candidate} 不可用（{reason}），自动尝试其他端口。"))
    return probe(0)


def launch_studio(env_probe: EnvProbeResult, *, port: int | None = None, open_browser: bool = True) -> int:
    """启动 NexArm Industrial Studio (FastAPI + Vue 3 / Three.js 3D 数字孪生工控台)。"""
    import urllib.request
    import webbrowser

    server_script = FINSH_ROOT / "studio" / "backend" / "server.py"
    if not server_script.is_file():
        raise FileNotFoundError(f"未找到 Studio 后端入口: {server_script}")

    try:
        port = select_studio_port(port)
    except (ValueError, OSError) as exc:
        if port is None:
            print(red(f"Studio 无法在 127.0.0.1 分配监听端口（{exc}）。"))
        else:
            print(red(f"Studio 无法使用端口 {port}（{exc}）。请省略 --port 自动选择，或指定其他端口。"))
        return 1

    url = f"http://127.0.0.1:{port}"
    health_url = f"{url}/api/health"
    shutdown_url = f"{url}/api/shutdown"
    cmd = [str(env_probe.python_exe), str(server_script), "--host", "127.0.0.1", "--port", str(port)]
    if open_browser:
        cmd.append("--exit-on-window-close")
    print(cyan(f"正在启动 NexArm Industrial Studio 硬件网关 -> {url}"))
    popen_kwargs: dict[str, Any] = {"cwd": str(FINSH_ROOT)}
    if os.name == "nt":
        # 独立进程组，避免 Ctrl+C 直接打断 Uvicorn 产生 CancelledError 堆栈，由启动器统一优雅关停
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    proc = subprocess.Popen(cmd, env=build_conda_subproc_env(env_probe), **popen_kwargs)

    ready = False
    deadline = time.monotonic() + 18.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            print(red(f"Studio 后端进程提前退出 (code={proc.returncode})。"))
            return proc.returncode or 1
        try:
            with urllib.request.urlopen(health_url, timeout=0.6) as resp:
                if resp.status == 200:
                    ready = True
                    break
        except Exception:
            time.sleep(0.25)

    if not ready:
        print(yellow(f"[警告] 等待 {health_url} 响应超时，请检查端口 {port} 是否被占用或后端依赖是否完整。"))
    else:
        print(green(f"✓ NexArm Industrial Studio 已就绪: {url}"))
        if open_browser:
            app_exe = _find_chromium_app_exe()
            try:
                if app_exe:
                    launch_args = [app_exe, f"--app={url}", "--start-maximized"]
                    if "edge" in Path(app_exe).name.lower():
                        launch_args.append("--disable-features=msEdgeSuperDragDrop,msEdgeMiniMenu")
                    subprocess.Popen(launch_args)
                    _maximize_window_by_title_async("NexArm Industrial Studio")
                else:
                    webbrowser.open(url)
            except Exception as exc:
                print(yellow(f"[提示] 自动打开浏览器窗口失败 ({exc})，请手动访问: {url}"))

    if open_browser:
        print(dim("关闭 Studio 窗口（或按 Ctrl+C）将自动安全关闭硬件网关并释放串口。"))
    else:
        print(dim("按 Ctrl+C 可安全关闭 NexArm Industrial Studio 硬件网关并释放串口。"))
    try:
        while True:
            try:
                rc = proc.wait(timeout=0.25)
                print(green("已安全退出 NexArm Industrial Studio 并释放串口。"))
                return rc
            except subprocess.TimeoutExpired:
                continue
    except KeyboardInterrupt:
        print(yellow("\n正在安全关闭 NexArm Industrial Studio..."))
        try:
            req = urllib.request.Request(shutdown_url, method="POST")
            with urllib.request.urlopen(req, timeout=1.5):
                pass
        except Exception:
            pass
        try:
            proc.wait(timeout=3.5)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
        print(green("已安全退出 NexArm Industrial Studio。"))
        return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    conda_exe = find_conda_exe()

    print(cyan("═" * 64))
    print(bold("  NexArm 模仿学习机械臂（LeRobot / finsh）环境自检"))
    print(cyan("═" * 64))

    interactive = bool(sys.stdin and sys.stdin.isatty()) and not (args.check_only or args.setup_planner or args.setup_studio or args.setup)
    env_probe = resolve_target_env(
        requested_env=args.conda_env or (DEFAULT_CONDA_ENV if args.setup_studio or args.setup_planner else None),
        setup_flag=args.setup,
        conda_exe=conda_exe,
        non_interactive=not interactive,
    )

    studio_mode = not (args.command or args.tk or args.tui)
    if not env_probe.ok and (args.setup or args.setup_studio or studio_mode):
        if interactive:
            # 用户在环境菜单选择了 [S]，仅进入终端菜单排查。
            run_interactive_menu(env_probe)
            return 0
        print(red(f"核心环境未就绪：{env_probe.error or ', '.join(env_probe.missing)}"))
        print("可执行 python nexarm.py --setup --check-only 创建或修复完整环境。")
        if not args.check_only:
            return 1

    if args.setup_planner:
        return 0 if env_probe.ok and check_planner(env_probe, True) else 1

    studio_ok = False
    if env_probe.ok and (studio_mode or args.setup_studio or args.check_only):
        studio_ok = ensure_studio_dependencies(
            env_probe, install=args.setup_studio or args.setup, check_only=args.check_only
        )
        check_planner(env_probe, args.setup_studio or args.setup)
        if not args.check_only and (args.setup_studio or not studio_ok):
            return 0 if studio_ok else 1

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
        print(f"后端联动配置   : {read_sorting_summary()}")
        studio_dist_ok = (FINSH_ROOT / "studio" / "frontend" / "dist" / "index.html").is_file()
        studio_status = ("完整" if studio_ok else "异常") if env_probe.ok else "未检查"
        print(f"Studio 就绪态  : 依赖={studio_status} | dist={'已构建' if studio_dist_ok else '未构建'}")
        return 0 if env_probe.ok and (studio_ok or not (studio_mode or args.setup_studio)) else 1

    if args.command:
        return dispatch_direct_command(env_probe, args.command, args.extra_args)

    if args.tk:
        try:
            import nexarm_gui

            return nexarm_gui.launch_gui(env_probe)
        except Exception as exc:
            print(yellow(f"[提示] 无法启动 Tkinter 界面 ({exc})，自动回退到终端菜单模式..."))
        run_interactive_menu(env_probe)
        return 0

    if not args.tui:
        try:
            return launch_studio(env_probe, port=args.port, open_browser=not args.no_browser)
        except Exception as exc:
            print(yellow(f"[提示] 无法启动 NexArm Industrial Studio ({exc})，尝试回退到经典 Tkinter GUI..."))
            try:
                import nexarm_gui

                return nexarm_gui.launch_gui(env_probe)
            except Exception as tk_exc:
                print(yellow(f"[提示] 无法启动 Tkinter 界面 ({tk_exc})，自动回退到终端菜单模式..."))

    run_interactive_menu(env_probe)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
