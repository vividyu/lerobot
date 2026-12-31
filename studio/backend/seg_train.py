"""Local NexArm segmentation training worker and versioned ONNX model store.

The gateway launches this file in an isolated training interpreter. Only the
worker imports PyTorch or deserializes trusted, locally approved checkpoints.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
import zlib
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

if __name__ != "__main__":
    from fastapi import APIRouter, HTTPException, Request, Response
    from starlette.concurrency import run_in_threadpool

_SCRATCH = "yolo26n-seg.yaml"
# Accepted uploads are pinned to the official YOLO26 segmentation artifacts.
_TRUSTED = {
    "361fbfabab285c3237700b6bb91d7ecfa602cd945fffda8dbe1242829b71e73f",
    "3da1d83e31caec96f9300eb4064f4f62882c133c7c264d63dfe61a7c197837a4",
}
_MAX_BYTES = 64 * 1024 * 1024
_ID = re.compile("[a-f0-9]{32}")
_WEIGHT = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}\.pt")
_METRICS = {"precision": "precision", "recall": "recall", "map50": "mAP50", "map": "mAP50-95"}
_FORMAT = "nexarm-yolo26-seg-v1"
# Keep label IDs stable. This worker also runs as a standalone script
# in the training interpreter without access to other Studio modules.
COLORS = ("green", "red", "brown")
CLASSES = (*COLORS, "obstacle")


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


def _write(path: Path, data: dict) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def _read(path: Path) -> dict:
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(obj, dict):
            return obj
    except (ValueError, OSError) as exc:
        raise ValueError(f"无法读取 {path.name}，请检查文件是否完整。") from exc
    raise ValueError(f"{path.name} 格式错误。")


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _identifier(value: str) -> str:
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ValueError("版本编号无效。")
    return value


def class_names(single_class: bool, declared: list[str] | None = None) -> list[str]:
    """Only pre-obstacle snapshots may omit class names."""
    if type(single_class) is not bool:
        raise ValueError("模型或数据版本缺少明确的单类设置。")
    default = ["stone"] if single_class else list(COLORS)
    if declared is None or declared == default:
        return default
    if not single_class and declared == list(CLASSES):
        return list(CLASSES)
    raise ValueError("模型或数据版本的类别编号与玉石、障碍物定义不符。")


def dataset_classes(labels: dict[str, set[str]], single_class: bool, has_test: bool) -> list[str]:
    """Derive the snapshot ABI from reviewed polygons, never from unreviewed drafts."""
    obstacles = any("obstacle" in names for names in labels.values())
    if obstacles and single_class:
        raise ValueError("已审核的样本包含障碍物，请使用多类模式，避免把障碍物训练成玉石。")
    for split in ("train", "val"):
        if not labels[split].difference({"obstacle"}):
            raise ValueError("训练集和验证集须各有一张已审核且含玉石的照片，请按不同场次分组。")
        if obstacles and "obstacle" not in labels[split]:
            raise ValueError("四类训练要求训练集和验证集均有已审核的障碍物标注。")
    if has_test and not labels["test"].difference({"obstacle"}):
        raise ValueError("启用测试集时，至少需要一张已审核且含玉石的测试照片。")
    return list(CLASSES) if obstacles else class_names(single_class)


def _offline(directory: Path) -> None:
    # Isolate package settings, loggers and caches. Fail closed even if a later
    # version of a dependency ignores its offline flag.
    os.environ.update(
        YOLO_OFFLINE="true",
        YOLO_AUTOINSTALL="false",
        YOLO_CONFIG_DIR=str(directory),
        HF_HUB_OFFLINE="1",
        WANDB_MODE="disabled",
        NO_ALBUMENTATIONS_UPDATE="1",
        MPLCONFIGDIR=str(directory),
        PIP_NO_INDEX="1",
    )

    def deny_network(event: str, args: tuple) -> None:
        if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
            raise OSError("分割训练只允许使用本地文件。")

    sys.addaudithook(deny_network)


def _environment() -> dict:
    import matplotlib
    import onnx
    import polars
    import scipy
    import torch
    import torchvision
    import ultralytics

    return {
        "python": platform.python_version(),
        "os": platform.system(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "cuda": torch.version.cuda,
        "onnx": onnx.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "polars": polars.__version__,
        "ultralytics": ultralytics.__version__,
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        if torch.cuda.is_available()
        else [],
    }


def _stage(version: Path, work: Path, run: dict) -> tuple[dict, Path]:
    """Use only frozen image/label pairs, never inherited cache files or YAML commands."""
    import yaml

    raw = (version / "manifest.json").read_bytes()
    if _digest(raw) != run["dataset_sha256"]:
        raise ValueError("数据版本清单已改变，请重新冻结。")
    manifest = json.loads(raw)
    if manifest.get("id") != version.name or type(manifest.get("single_class")) is not bool:
        raise ValueError("冻结数据版本与训练任务不符。")
    names = class_names(manifest["single_class"], manifest.get("classes"))
    label_ids = {str(i).encode(): name for i, name in enumerate(names)}
    data = {"path": str(work), "names": names}
    counts = dict.fromkeys(("train", "val", "test"), 0)
    sessions: dict[str, str] = {}
    seen: set[str] = set()
    labels: dict[str, set[str]] = {split: set() for split in counts}
    for row in manifest["samples"]:
        split, key, file = row["split"], _identifier(row["id"]), row["file"]
        if row.get("reviewed") is not True or split not in counts or file not in (key + ".jpg", key + ".png"):
            raise ValueError("数据清单的图片或分组无效。")
        if sessions.setdefault(row["session"], split) != split or row["sha256"] in seen:
            raise ValueError("采集批次跨分组或存在重复图片，请重新划分数据。")
        seen.add(row["sha256"])
        for kind, name, digest in (("images", file, "sha256"), ("labels", key + ".txt", "label_sha256")):
            src = version / kind / split / name
            content = src.read_bytes()
            if _digest(content) != row[digest]:
                raise ValueError(f"{name} 内容与冻结版本不符。")
            if kind == "labels":
                for line in content.splitlines():
                    if line.strip():
                        label = line.split(maxsplit=1)[0]
                        if label not in label_ids:
                            raise ValueError("标签的类别编号与冻结版本不符。")
                        labels[split].add(label_ids[label])
            dest = work / kind / split / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(content)
        counts[split] += 1
        data[split] = f"images/{split}"
    expected = dataset_classes(labels, manifest["single_class"], bool(counts["test"]))
    if counts != manifest["counts"] or names != expected:
        raise ValueError("数据数量或类别与冻结版本不符。")
    config = work / "data.yaml"
    config.write_text(yaml.safe_dump(data), encoding="utf-8")
    return manifest, config


def _mask_metrics(metrics: dict, prefix: str = "") -> dict[str, float]:
    return {prefix + k: float(metrics[f"metrics/{key}(M)"]) for k, key in _METRICS.items()}


def _train(folder: Path, run: dict, work: Path) -> None:
    import ultralytics
    from ultralytics import YOLO

    ultralytics.settings.update({k: False for k, v in ultralytics.settings.items() if isinstance(v, bool)})
    root = folder.parents[1]
    version = root / "versions" / _identifier(run["version"])
    manifest, config = _stage(version, work, run)
    env = _environment()
    scratch = run["weight"] == _SCRATCH
    source = str(Path(ultralytics.__file__).parent / "cfg" / "models" / "26" / _SCRATCH)
    if not scratch:
        path = root / "weights" / run["weight"]
        content = path.read_bytes()
        if _digest(content) != run["weight_sha256"]:
            raise ValueError("本地预训练权重已更改，训练已取消。")
        source = str(work / path.name)
        Path(source).write_bytes(content)
    model = YOLO(source)
    if model.task != "segment":
        raise ValueError("需要 YOLO 分割模型。")

    def progress(message: str) -> None:
        run["message"] = message
        _write(folder / "run.json", run)
        print(message, flush=True)

    def on_epoch(trainer: Any) -> None:
        epoch = trainer.epoch + 1
        metrics = _mask_metrics(trainer.metrics)
        loss = sum(float(v) for v in trainer.tloss.values())
        run["history"].append(
            {"epoch": epoch, "loss": loss, "map50": metrics["map50"], "map": metrics["map"]}
        )
        progress(f"分割训练 {epoch}/{run['epochs']}，验证集 mask mAP50-95 {metrics['map']:.4f}")

    # on_fit_epoch_end also fires at best.pt evaluation (epoch = epochs + 1).
    model.add_callback("on_model_save", on_epoch)
    options = {
        "data": str(config),
        "project": str(work),
        "batch": run["batch"],
        "imgsz": run["imgsz"],
        "device": run["device"],
        "workers": 0,
        "plots": False,
        "verbose": False,
    }
    progress("开始本地训练，按验证集选择最佳权重。")
    model.train(
        **options,
        name="fit",
        epochs=run["epochs"],
        pretrained=not scratch,
        seed=0,
        amp=False,
        save=True,
        val=True,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.15,
    )
    best = Path(model.trainer.best)
    if not best.is_file() or not run["history"]:
        raise ValueError("训练未生成有效的最佳权重或曲线。")
    metrics = _mask_metrics(model.trainer.metrics)
    if manifest["counts"]["test"]:
        progress("用独立测试集评估最佳权重。")
        test = YOLO(best).val(**options, name="held_out", split="test", nms=None)
        metrics.update(_mask_metrics(test.results_dict, "test_"))
    progress("导出 ONNX 分割模型。")
    # Ultralytics 8.4.258 uses nms=None for raw predictions with external NMS.
    exporter = YOLO(best)
    # Only the version identifier belongs in a portable graph's description.
    exporter.model.args["data"] = run["version"]
    exported = Path(
        exporter.export(
            format="onnx",
            device="cpu",
            imgsz=run["imgsz"],
            batch=1,
            nms=None,
            dynamic=False,
            simplify=False,
            opset=17,
        )
    )
    result = folder / "result"
    result.mkdir()
    shutil.copyfile(best, result / "best.pt")
    shutil.copyfile(exported, result / "model.onnx")
    _write(
        result / "manifest.json",
        {
            "format": _FORMAT,
            "id": run["id"],
            "created": _now(),
            "version": run["version"],
            "single_class": manifest["single_class"],
            "classes": class_names(manifest["single_class"], manifest.get("classes")),
            "counts": manifest["counts"],
            "imgsz": run["imgsz"],
            "metrics": metrics,
            "environment": env,
            "dataset_sha256": run["dataset_sha256"],
            "onnx_sha256": _digest(exported.read_bytes()),
            "best_sha256": _digest(best.read_bytes()),
            "training": {
                k: run[k] for k in ("weight", "weight_sha256", "batch", "epochs", "device", "history")
            },
        },
    )


def _worker(path: str) -> None:
    if path == "--probe":
        with tempfile.TemporaryDirectory() as tmp:
            _offline(Path(tmp))
            print(json.dumps(_environment()))
        return
    folder = Path(path).resolve()
    run = _read(folder / "run.json")
    try:
        _offline(folder)
        with tempfile.TemporaryDirectory(dir=folder, prefix="stage-") as tmp:
            _train(folder, run, Path(tmp))
    except Exception as exc:
        run.update(status="failed", message=f"分割训练失败：{exc}"[:500])
        _write(folder / "run.json", run)
        raise


def _check_onnx(raw: bytes, model: dict) -> Any:
    """Validate the raw YOLO segmentation ABI against a self-contained ONNX graph."""
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ValueError("工控台缺少 ONNX Runtime，无法校验模型。") from exc
    try:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        # Passing bytes prevents ONNX external-data references resolving against the host filesystem.
        session = ort.InferenceSession(raw, sess_options=options, providers=["CPUExecutionProvider"])
        inputs, outputs = session.get_inputs(), session.get_outputs()
        metadata = session.get_modelmeta().custom_metadata_map
    except Exception as exc:
        raise ValueError("ONNX 模型无法加载，请检查导出文件。") from exc
    size, classes = model["imgsz"], model["classes"]
    anchors = sum((size // stride) ** 2 for stride in (8, 16, 32))
    if (
        metadata.get("task") != "segment"
        or metadata.get("names") != str(dict(enumerate(classes)))
        or metadata.get("end2end") != "False"
        or [i.shape for i in inputs] != [[1, 3, size, size]]
        or [o.shape for o in outputs] != [[1, 36 + len(classes), anchors], [1, 32, size // 4, size // 4]]
        or any(t.type != "tensor(float)" for t in inputs + outputs)
    ):
        raise ValueError("模型类别、尺寸或分割输出格式不兼容。")
    return session


def _verify(model: dict, raw: bytes) -> Any:
    if not isinstance(model, dict) or model.get("format") != _FORMAT:
        raise ValueError("请导入 NexArm 分割模型包。")
    _identifier(model.get("version"))
    counts, size, single = model.get("counts"), model.get("imgsz"), model.get("single_class")
    pick_colors = model.get("wrist_pick_colors")
    if pick_colors is not None and (
        single or not isinstance(pick_colors, list) or not pick_colors
        or any(color not in COLORS for color in pick_colors)
        or len(set(pick_colors)) != len(pick_colors)
    ):
        raise ValueError("夹爪预抓模型需要明确且不重复的玉石颜色。")
    if (
        type(single) is not bool
        or model.get("classes") != class_names(single, model.get("classes"))
        or type(size) is not int
        or not 64 <= size <= 1280
        or size % 32
        or not isinstance(counts, dict)
        or any(
            type(counts.get(k)) is not int or counts[k] < int(k != "test") for k in ("train", "val", "test")
        )
        or not re.fullmatch("[a-f0-9]{64}", str(model.get("dataset_sha256")))
        or not isinstance(model.get("training"), dict)
        or not isinstance(model.get("environment"), dict)
        or not 0 < len(raw) <= _MAX_BYTES
        or _digest(raw) != model.get("onnx_sha256")
    ):
        raise ValueError("模型清单、训练指纹或 ONNX 校验失败。")
    required = set(_METRICS)
    if counts["test"]:
        required.update("test_" + k for k in _METRICS)
    metrics = model.get("metrics")
    if (
        not isinstance(metrics, dict)
        or set(metrics) != required
        or any(type(v) not in (float, int) or not 0 <= v <= 1 for v in metrics.values())
    ):
        raise ValueError("模型验证或留出集指标无效。")
    return _check_onnx(raw, model)


class SegTrain:
    """Manage one training run and a persistent, manually selected ONNX model."""

    def __init__(
        self, root: Path, python: Path | None = None, *, version_sha256: Callable[[str], str] | None = None
    ):
        """Use an optional dedicated interpreter and the frozen dataset catalogue."""
        self.root = Path(root).resolve()
        self.python = Path(python or sys.executable).absolute()
        self.version_sha256 = version_sha256
        self._lock = threading.RLock()
        self._pending: Path | None = None
        self._environment: dict | None = None
        self._probing: threading.Thread | None = None

    def _cmd(self, arg: str) -> list[str]:
        return [str(self.python), "-I", "-X", "utf8", "-u", str(Path(__file__).resolve()), arg]

    def _probe(self, *, wait: bool = True) -> dict:
        if not self.python.is_file():
            return {"devices": [], "reason": "未找到独立训练解释器，请检查 Python 路径。"}
        if self._environment is None or self._environment["expires"] < time.monotonic():
            if not self._probing or not self._probing.is_alive():
                self._environment = None
                self._probing = threading.Thread(target=self._check_python, name="seg-env", daemon=True)
                self._probing.start()
            if wait:
                self._probing.join()
        return self._environment or {"devices": [], "reason": "正在检查本地训练环境。", "checking": True}

    def _check_python(self) -> None:
        try:
            import onnxruntime as ort

            if "CPUExecutionProvider" not in ort.get_available_providers():
                raise ValueError("请检查 Studio 的 ONNX Runtime CPU 后端。")
            result = subprocess.run(
                self._cmd("--probe"),
                timeout=45,
                check=True,
                encoding="utf-8",
                capture_output=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            env = json.loads(result.stdout.splitlines()[-1])
            if env["ultralytics"] != "8.4.258":
                raise ValueError("需要 ultralytics 8.4.258")
            devices = ["cpu", *map(str, range(len(env["gpus"])))]
            self._environment = {"devices": devices, "reason": "", "expires": math.inf}
        except (ImportError, OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError) as exc:
            detail = exc.stderr if isinstance(exc, subprocess.CalledProcessError) and exc.stderr else str(exc)
            self._environment = {
                "devices": [],
                "reason": "请运行 python nexarm.py --check-vision 检查环境。" + detail.strip()[-200:],
                "expires": time.monotonic() + 60,
            }

    def _weights(self) -> list[str]:
        paths = (self.root / "weights").glob("*.pt")
        names = sorted(
            p.name for p in paths if _WEIGHT.fullmatch(p.name) and p.is_file() and not p.is_symlink()
        )
        return [*names, _SCRATCH]

    def command(self, params: dict) -> list[str]:
        """Validate a fixed local job spec and reserve its working directory."""
        with self._lock:
            if self._pending:
                raise ValueError("已有分割训练任务正在进行。")
            version = _identifier(params.get("version"))
            weight = params.get("weight")
            if weight not in self._weights():
                raise ValueError("请选择已批准的本地分割权重。")
            for key, lo, hi in (("batch", 1, 64), ("epochs", 1, 500), ("imgsz", 64, 1280)):
                if type(params.get(key)) is not int or not lo <= params[key] <= hi:
                    raise ValueError(f"{key} 必须为 {lo} 至 {hi} 的整数。")
            if params["imgsz"] % 32:
                raise ValueError("输入尺寸须为 32 的倍数。")
            data = self.root / "versions" / version
            if not (data / "data.yaml").is_file() or not (data / "manifest.json").is_file():
                raise ValueError("请选择已冻结的数据版本。")
            digest = (
                self.version_sha256(version)
                if self.version_sha256
                else _digest((data / "manifest.json").read_bytes())
            )
            env = self._probe()
            if params.get("device") not in env["devices"]:
                raise ValueError(env["reason"] or "请选择可用的本机训练设备。")
            run = {key: params[key] for key in ("version", "weight", "epochs", "batch", "device", "imgsz")}
            run.update(
                id=uuid4().hex,
                created=_now(),
                status="running",
                history=[],
                message="正在核对冻结数据。",
                dataset_sha256=digest,
                weight_sha256=""
                if weight == _SCRATCH
                else _digest((self.root / "weights" / weight).read_bytes()),
            )
            folder = self.root / "runs" / run["id"]
            folder.mkdir(parents=True)
            _write(folder / "run.json", run)
            self._pending = folder
            return self._cmd(str(folder))

    def finish(self, returncode: int, stopped: bool) -> None:
        """Publish only complete, verified runs. Selection remains unchanged."""
        with self._lock:
            folder, self._pending = self._pending, None
            if not folder:
                return
            path = folder / "run.json"
            run = _read(path)
            if stopped:
                run.update(status="stopped", message="训练已停止，未发布模型。")
                # Forced Windows shutdown bypasses the worker's TemporaryDirectory exit.
                # Only discard scratch copies under the run reserved by this manager.
                if folder.resolve().parent == self.root / "runs" and _ID.fullmatch(folder.name):
                    for scratch in folder.glob("stage-*"):
                        if scratch.is_dir() and scratch.resolve() == scratch:
                            shutil.rmtree(scratch, ignore_errors=True)
            elif returncode:
                if run["status"] != "failed":
                    run.update(status="failed", message=f"训练进程退出，退出码 {returncode}。")
            else:
                try:
                    result = folder / "result"
                    model = _read(result / "manifest.json")
                    version = _identifier(run["version"])
                    snapshot = _read(self.root / "versions" / version / "manifest.json")
                    names = class_names(snapshot.get("single_class"), snapshot.get("classes"))
                    if (
                        model.get("id") != folder.name
                        or model.get("version") != version
                        or model.get("classes") != names
                        or model.get("dataset_sha256") != run["dataset_sha256"]
                        or model.get("best_sha256") != _digest((result / "best.pt").read_bytes())
                    ):
                        raise ValueError("训练记录与权重不符。")
                    _verify(model, (result / "model.onnx").read_bytes())
                    model.update(created=_now(), verified=True, imported=False)
                    _write(result / "manifest.json", model)
                    target = self.root / "models" / folder.name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    result.rename(target)
                    run.update(status="completed", message="已保存模型，尚未切换。", model_id=folder.name)
                except (ValueError, OSError) as exc:
                    run.update(status="failed", message=f"模型发布失败：{exc}")
            _write(path, run)

    def _selection(self, *, stored: bool = False) -> dict:
        path = self.root / "selection.json"
        data = _read(path) if path.exists() else {}
        result = {
            "active": data.get("active", "opencv"),
            "previous": data.get("previous", "opencv"),
            "wrist_active": data.get("wrist_active", "opencv"),
            "wrist_previous": data.get("wrist_previous", "opencv"),
        }
        # Earlier gateways must never apply a pregrasp-only model to every phase.
        if "wrist_pick_active" in data:
            result["wrist_pick_active" if stored else "wrist_active"] = _identifier(data["wrist_pick_active"])
        return result

    def active(self, target: str = "front") -> str:
        """Return the selection persisted by the last explicit activation."""
        if target not in ("front", "wrist"):
            raise ValueError("模型目标仅支持 front 或 wrist。")
        with self._lock:
            return self._selection()["wrist_active" if target == "wrist" else "active"]

    def info(self, model_id: str) -> dict:
        """Read model metadata without opening a checkpoint."""
        path = self.root / "models" / _identifier(model_id) / "manifest.json"
        model = _read(path)
        if model.get("id") != model_id or model.get("format") != _FORMAT:
            raise ValueError("模型版本无效。")
        return model

    def model_path(self, model_id: str) -> Path:
        """Return the ONNX path only after checking the published digest."""
        model = self.info(model_id)
        path = self.root / "models" / model_id / "model.onnx"
        if (
            not model.get("verified")
            or not path.is_file()
            or _digest(path.read_bytes()) != model["onnx_sha256"]
        ):
            raise ValueError("模型缺失或校验失败，请重新导入。")
        return path

    def runtime_stamp(self, model_id: str) -> tuple:
        """Cheap invalidation only. A session always runs the exact verified bytes."""
        folder = self.root / "models" / _identifier(model_id)
        try:
            stamps = []
            for name in ("manifest.json", "model.onnx"):
                info = (folder / name).stat()
                stamps.append((info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns))
            return model_id, *stamps
        except OSError as exc:
            raise ValueError("模型缺失或读取失败，请重新导入。") from exc

    def load_runtime(self, model_id: str, *, activating: bool = False) -> tuple:
        """Check one immutable byte buffer and retain the session built from that buffer."""
        stamp = self.runtime_stamp(model_id)
        model = self.info(model_id)
        metrics = model.get("metrics")
        if not model.get("verified") or (
            activating and (not isinstance(metrics, dict) or not metrics.get("test_map"))
        ):
            raise ValueError("需通过模型校验且独立测试集 mask mAP50-95 大于 0，当前模型仅可离线复核。")
        _, _, onnx_stat = stamp
        if not 0 < onnx_stat[2] <= _MAX_BYTES:
            raise ValueError("分割模型文件大小无效。")
        raw = (self.root / "models" / model_id / "model.onnx").read_bytes()
        session = _verify(model, raw)
        if stamp != self.runtime_stamp(model_id):
            raise ValueError("加载期间模型发生变化，请重新选择。")
        return stamp, model, session

    def activate(self, model_id: str, prepare: Callable | None = None, *, target: str = "front") -> None:
        """Switch to a tested version or back to OpenCV while Studio is idle."""
        if target not in ("front", "wrist"):
            raise ValueError("模型目标仅支持 front 或 wrist。")
        with self._lock:
            if self._pending:
                raise ValueError("训练中禁止切换模型。")
            scoped = False
            if model_id != "opencv":
                loaded = self.load_runtime(model_id, activating=True)
                scoped = bool(loaded[1].get("wrist_pick_colors"))
                if scoped and target != "wrist":
                    raise ValueError("该模型仅适用于夹爪预抓，不能用于全局摄像头。")
                if prepare is not None:
                    prepare(*loaded)
            sel = self._selection(stored=True)
            key = "wrist_active" if target == "wrist" else "active"
            prev_key = "wrist_previous" if target == "wrist" else "previous"
            previous = sel.pop("wrist_pick_active", sel[key]) if target == "wrist" else sel[key]
            if previous != model_id:
                sel[key] = "opencv" if scoped else model_id
                if scoped:
                    sel["wrist_pick_active"] = model_id
                sel[prev_key] = previous
                _write(self.root / "selection.json", sel)

    def status(self) -> dict:
        """Report the training environment, runs and manually selected version."""
        with self._lock:
            env = self._probe(wait=False)
            runs, models = [], []
            for path in (self.root / "runs").glob("*/run.json"):
                run = _read(path)
                if path.parent != self._pending and run["status"] == "running":
                    run.update(status="failed", message="训练已中断，未发布模型。")
                runs.append(run)
            fields = ("id", "created", "version", "single_class", "classes", "verified", "metrics")
            for path in (self.root / "models").glob("*/manifest.json"):
                if not _ID.fullmatch(path.parent.name):
                    continue
                model = self.info(path.parent.name)
                row = {k: model[k] for k in fields}
                if model.get("wrist_pick_colors"):
                    row["wrist_pick_colors"] = model["wrist_pick_colors"]
                models.append(row)
            return {
                **self._selection(),
                "available": bool(env["devices"]),
                "devices": env["devices"],
                "reason": env["reason"],
                "checking": env.get("checking", False),
                "weights": self._weights(),
                "models": sorted(models, key=lambda m: m["created"], reverse=True),
                "runs": sorted(runs, key=lambda r: r.get("created", ""), reverse=True),
            }

    def import_weight(self, name: str, raw: bytes) -> None:
        """Allow approved checkpoint bytes only. Never deserialize an HTTP upload here."""
        if (
            not isinstance(name, str)
            or not _WEIGHT.fullmatch(name)
            or re.fullmatch(r"(?i)(con|prn|aux|nul|com\d|lpt\d)\.pt", name)
        ):
            raise ValueError("请使用仅含英文字母、数字、横线或下划线的 .pt 文件名。")
        approved = {s.strip().lower() for s in os.getenv("NEXARM_SEG_PT_SHA256", "").split(",")}
        if not 0 < len(raw) <= _MAX_BYTES or _digest(raw) not in _TRUSTED | approved:
            raise ValueError("权重摘要未获批准。请使用官方 YOLO26n-seg、YOLO26s-seg 或管理员批准的文件。")
        with self._lock:
            path = self.root / "weights" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.is_symlink() or (path.exists() and raw != path.read_bytes()):
                raise ValueError("已存在同名权重，请修改文件名。")
            if not path.exists():
                with tempfile.TemporaryDirectory(dir=path.parent) as temp:
                    stage = Path(temp) / name
                    stage.write_bytes(raw)
                    stage.rename(path)

    def export_model(self, model_id: str) -> bytes:
        """Export an inference-only package. Keep best.pt exclusively on the training computer."""
        raw = self.model_path(model_id).read_bytes()
        model = self.info(model_id)
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("manifest.json", json.dumps(model, ensure_ascii=False, allow_nan=False))
            archive.writestr("model.onnx", raw)
        return buffer.getvalue()

    def import_model(self, data: bytes) -> dict:
        """Revalidate every model and give the package a new local identity."""
        if len(data) > _MAX_BYTES:
            raise ValueError("模型包超过 64 MiB。")
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                entries = archive.infolist()
                if (
                    sorted(archive.namelist()) != ["manifest.json", "model.onnx"]
                    or any(
                        e.filename != e.orig_filename
                        or e.flag_bits & 1
                        or e.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                        for e in entries
                    )
                    or archive.getinfo("manifest.json").file_size > 1024 * 1024
                    or archive.getinfo("model.onnx").file_size > _MAX_BYTES
                ):
                    raise ValueError("模型包只允许包含 manifest.json 和 model.onnx，禁止导入检查点。")
                model = json.loads(archive.read("manifest.json"))
                raw = archive.read("model.onnx")
                json.dumps(model, allow_nan=False)
        except (zipfile.BadZipFile, EOFError, NotImplementedError, zlib.error, RecursionError) as exc:
            raise ValueError("模型包损坏或格式不受支持。") from exc
        _verify(model, raw)
        model.update(id=uuid4().hex, created=_now(), verified=True, imported=True)
        models = self.root / "models"
        models.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=models) as tmp:
            stage = Path(tmp)
            (stage / "model.onnx").write_bytes(raw)
            _write(stage / "manifest.json", model)
            stage.rename(models / model["id"])
        return model


def router(
    store: SegTrain, prepare: Callable | None = None, prepare_wrist: Callable | None = None
) -> APIRouter:
    """Serve local model management. Studio's job manager owns training start/stop."""
    api = APIRouter(prefix="/api/seg")

    def call(operation, *args):
        try:
            return operation(*args)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except OSError as exc:
            raise HTTPException(500, "无法读写本地模型文件。") from exc

    def decode_and_import(body: bytearray, weight: bool) -> dict:
        try:
            payload = json.loads(body)
            data = base64.b64decode(payload["data"], validate=True)
        except (ValueError, KeyError, TypeError, RecursionError) as exc:
            raise HTTPException(422, "上传文件编码无效。") from exc
        if weight:
            store.import_weight(payload.get("name"), data)
            return {"ok": True}
        return store.import_model(data)

    async def upload(request: Request, *, weight: bool) -> dict:
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > 4 * ((_MAX_BYTES + 2) // 3) + 4096:
                raise HTTPException(413, "上传文件超过 64 MiB。")
            body.extend(chunk)
        return await run_in_threadpool(call, decode_and_import, body, weight)

    @api.get("/status")
    def status() -> dict:
        return call(store.status)

    @api.post("/activate")
    def activate(body: dict) -> dict:
        target = body.get("target", "front")
        if target == "wrist":
            call(lambda m, p: store.activate(m, p, target="wrist"), body.get("model_id"), prepare_wrist)
        else:
            call(store.activate, body.get("model_id"), prepare)
        return {"ok": True}

    @api.post("/weights/import")
    async def import_weight(request: Request) -> dict:
        return await upload(request, weight=True)

    @api.post("/models/import")
    async def import_model(request: Request) -> dict:
        return await upload(request, weight=False)

    @api.get("/models/{model_id}/export")
    def export_model(model_id: str) -> Response:
        return Response(
            call(store.export_model, model_id),
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="nexarm-model-{model_id}.zip"'},
        )

    return api


if __name__ == "__main__":
    _worker(sys.argv[1])
