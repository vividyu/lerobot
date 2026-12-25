"""Append complete NexArm pick demonstrations to a local LeRobot v3 dataset.

Only completed captures reach this module. LeRobot writes a new shard on each
resume, so only metadata needs staging, never previous videos or frame tables.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from filelock import FileLock, Timeout

from lerobot.motors.nexarm.nexarm import JOINT_NAMES, POSITION_MAX, POSITION_MIN
from lerobot.utils.constants import DEFAULT_FEATURES, HF_LEROBOT_HOME

_CAMERAS = ("observation.images.front", "observation.images.wrist")
_SHAPE = (480, 640, 3)
RECORD_SHAPE = (240, 320, 3)
ALLOWED_SHAPES = (_SHAPE, RECORD_SHAPE)
_ROBOT = "nexarm_follower"
_MARKER = "meta/nexarm_pick.json"
_EXPORTS_RECEIPT = "meta/nexarm_pick_exports.json"
_PUBLISH_TX = "meta/.publish_tx.json"
_STATS_BACKUP = "meta/.old-stats.json"
_TIMES = ("front_time", "wrist_time", "state_time", "action_time")
_CHUNK_SIZE = 1000


@dataclass
class PickFrame:
    """One RGB pair, follower observations, transmitted targets and monotonic times in seconds."""

    front: np.ndarray
    wrist: np.ndarray
    state: list[int]
    action: list[int]
    front_time: float
    wrist_time: float
    state_time: float
    action_time: float


def _normalize_shape(shape: Sequence[int] | None) -> tuple[int, int, int]:
    if shape is None:
        return _SHAPE
    tup = tuple(int(v) for v in shape)
    if tup not in ALLOWED_SHAPES:
        raise ValueError(f"不支持的视频分辨率 {tup}，仅支持 640×480 或 320×240")
    return tup


def _features(shape: tuple[int, int, int] = _SHAPE) -> dict[str, dict]:
    return {
        **{
            k: {"dtype": "video", "shape": shape, "names": ["height", "width", "channels"]}
            for k in _CAMERAS
        },
        **{
            k: {"dtype": "float32", "shape": (6,), "names": list(JOINT_NAMES)}
            for k in ("observation.state", "action")
        },
    }


def _marker(repo_id: str, task: str) -> dict[str, Any]:
    return {"format": 1, "repo_id": repo_id, "task": task.strip(), "units": "absolute_ticks"}


def _timing(index: int) -> Path:
    return Path(f"timing/episode-{index:06d}.jsonl")


def _shards(index: int) -> list[Path]:
    # create + one resume per subsequent episode gives one file per stream per episode.
    chunk, file = divmod(index, _CHUNK_SIZE)
    stem = Path(f"chunk-{chunk:03d}/file-{file:03d}")
    return [
        Path("data") / stem.with_suffix(".parquet"),
        Path("meta/episodes") / stem.with_suffix(".parquet"),
        *(Path("videos") / key / stem.with_suffix(".mp4") for key in _CAMERAS),
        _timing(index),
    ]


def _root(repo_id: str, base_dir: Path | None) -> Path:
    allowed_id = re.fullmatch(r"local/[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", repo_id)
    if not allowed_id or PureWindowsPath(repo_id).is_reserved():
        raise ValueError("数据集 ID 请使用 local/名称，名称限字母、数字、连字符和下划线")
    root = (base_dir or HF_LEROBOT_HOME).resolve() / repo_id
    meta = root / "meta"
    if meta.resolve() != meta or root.is_symlink():
        raise ValueError("数据集目录不能使用重定向路径")
    return root


def dataset_shape(repo_id: str, *, base_dir: Path | None = None) -> tuple[int, int, int] | None:
    """Read actual HWC video shape from meta/info.json without modifying anything."""
    root = _root(repo_id, base_dir)
    info_path = root / "meta/info.json"
    if not info_path.is_file():
        return None
    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
        front = tuple(int(v) for v in info["features"][_CAMERAS[0]]["shape"])
        wrist = tuple(int(v) for v in info["features"][_CAMERAS[1]]["shape"])
        if front == wrist and front in ALLOWED_SHAPES:
            return front
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None
    return None


def suggest_repo_id(
    repo_id: str, shape: Sequence[int] = RECORD_SHAPE, *, base_dir: Path | None = None
) -> str:
    """Suggest a non-colliding local dataset ID when a new resolution meets an existing dataset."""
    h, w, _ = _normalize_shape(shape)
    tag = f"{w}x{h}"
    name = repo_id.split("/", 1)[1] if "/" in repo_id else repo_id
    match = re.match(r"^(.*?)(?:_v(\d+))$", name)
    if match:
        stem = match.group(1)
        start_ver = int(match.group(2))
    else:
        stem = name
        start_ver = 1
    if not stem.endswith(f"_{tag}"):
        stem = f"{stem}_{tag}"
    for ver in range(start_ver, start_ver + 100):
        suffix = f"_v{ver}"
        trimmed = stem[: max(1, 64 - len(suffix))].rstrip("_-") or "pick"
        candidate = f"local/{trimmed}{suffix}"
        try:
            root = _root(candidate, base_dir)
        except ValueError:
            continue
        if not root.exists():
            return candidate
    return f"local/pick_{tag}_v1"


def inspect_dataset(
    repo_id: str,
    task: str,
    fps: int,
    *,
    base_dir: Path | None = None,
    shape: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Quick local preflight. No torch import, dataset download or directory creation."""
    root = _root(repo_id, base_dir)
    expected_shape = _normalize_shape(shape) if shape is not None else None
    if not 1 <= len(task.strip()) <= 300:
        raise ValueError("请填写 1 到 300 字的任务描述")
    if type(fps) is not int or fps not in (5, 10, 15, 20, 25, 30):
        raise ValueError("采集帧率应为 5、10、15、20、25 或 30")
    if not root.exists():
        return {"root": str(root), "episodes": 0, "total_frames": 0}
    if not (root / _MARKER).is_file():
        raise ValueError("此目录已有其他数据，不能追加。请换一个数据集 ID")
    try:
        marker = json.loads((root / _MARKER).read_text(encoding="utf-8"))
        if marker != _marker(repo_id, task):
            raise ValueError("已有数据集的任务或采集格式不同，请恢复原任务或更换数据集 ID")
        episodes, count, _ = _check_metadata(root, fps, expected_shape)
    except (KeyError, TypeError, json.JSONDecodeError, FileNotFoundError) as exc:
        raise ValueError("已有数据集的元数据不完整，请先核查目录") from exc
    if not all((root / path).is_file() for path in [Path("meta/tasks.parquet"), *_shards(episodes - 1)]):
        raise ValueError("已有数据集缺少任务表或回合分片，请先核查目录")
    if any((root / path).exists() for path in _shards(episodes)):
        raise ValueError("发现尚未完成的回合文件，已停止追加以保护原数据")
    return {"root": str(root), "episodes": episodes, "total_frames": count}


def _check_metadata(
    root: Path, fps: int, shape: tuple[int, int, int] | None = None
) -> tuple[int, int, tuple[int, int, int]]:
    info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    stats = json.loads((root / "meta/stats.json").read_text(encoding="utf-8"))
    if info["fps"] != fps:
        raise ValueError(f"已有数据集是 {info['fps']} 帧/秒，请保持相同帧率或更换数据集 ID")
    if info["codebase_version"] != "v3.0" or info["robot_type"] != _ROBOT or info["total_tasks"] != 1:
        raise ValueError("已有数据集的机械臂、任务数或版本不兼容")
    cam_shapes = []
    for key in _CAMERAS:
        if key not in info["features"]:
            raise ValueError(f"已有数据集缺少相机字段 · {key}")
        cam_shapes.append(tuple(int(v) for v in info["features"][key]["shape"]))
    if cam_shapes[0] != cam_shapes[1] or cam_shapes[0] not in ALLOWED_SHAPES:
        raise ValueError(f"已有数据集的字段不兼容 · {_CAMERAS[0]}")
    actual_shape = cam_shapes[0]
    if shape is not None and actual_shape != shape:
        raise ValueError(
            f"已有数据集分辨率为 {actual_shape[1]}×{actual_shape[0]}，与当前 {shape[1]}×{shape[0]} 不一致，请更换数据集 ID"
        )
    features = _features(actual_shape)
    expected = features.keys() | DEFAULT_FEATURES.keys()
    if set(info["features"]) != expected or not set(features).issubset(stats):
        raise ValueError("已有数据集的训练字段或统计量不完整")
    for key, spec in features.items():
        feature = info["features"][key]
        if (
            feature["dtype"] != spec["dtype"]
            or tuple(feature["shape"]) != spec["shape"]
            or feature["names"] != spec["names"]
        ):
            raise ValueError(f"已有数据集的字段不兼容 · {key}")
    episodes, count = info["total_episodes"], info["total_frames"]
    if type(episodes) is not int or type(count) is not int or episodes < 1 or count < 2 * episodes:
        raise ValueError("已有数据集缺少完整回合")
    if any(stats[key]["count"] != [count] for key in ("observation.state", "action")):
        raise ValueError("数据集统计量与总帧数不一致")
    return episodes, count, actual_shape


def _validated(frames: Sequence[PickFrame], shape: tuple[int, int, int] = _SHAPE) -> Iterator[PickFrame]:
    # EpisodeBuffer / SegmentReader is disk-backed. Validate inline to avoid a second pass.
    previous = None
    h, w, _ = shape
    for i, frame in enumerate(frames):
        for img in (frame.front, frame.wrist):
            if not isinstance(img, np.ndarray) or img.shape != shape or img.dtype != np.uint8:
                raise ValueError(f"第 {i} 帧图像应为 {w} × {h} RGB uint8")
        for axis in (frame.state, frame.action):
            values = np.asarray(axis)
            if (
                values.shape != (6,)
                or values.dtype.kind not in "iu"
                or values.min() < POSITION_MIN
                or values.max() > POSITION_MAX
            ):
                raise ValueError(f"第 {i} 帧应包含六轴实际位置和绝对目标 ticks")
        times = np.array([getattr(frame, key) for key in _TIMES], dtype=float)
        if not np.isfinite(times).all() or times[:-1].max() > times[-1]:
            raise ValueError(f"第 {i} 帧观测或动作时间无效")
        if previous is not None and (times <= previous).any():
            raise ValueError(f"第 {i} 帧存在重复或倒序采样时间")
        previous = times
        yield frame


def _stage_metadata(root: Path, stage: Path, index: int) -> None:
    """Resume from the exact metadata shards we own, with no Hub fallback for missing files."""
    (stage / "meta").mkdir(parents=True)
    for name in ("info.json", "stats.json", "tasks.parquet"):
        shutil.copyfile(root / "meta" / name, stage / "meta" / name)
    for episode in range(index):
        for shard in _shards(episode):
            if not (root / shard).is_file():
                raise ValueError(f"已有回合缺少文件 · {shard}")
            if shard.parts[0] == "meta":
                (stage / shard).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(root / shard, stage / shard)


def _write(
    stage: Path,
    root: Path,
    repo_id: str,
    task: str,
    fps: int,
    index: int,
    frames: Sequence[PickFrame],
    shape: tuple[int, int, int] = _SHAPE,
) -> None:
    # Heavy ML imports belong on the background save worker, never on control startup.
    import av

    from lerobot.configs import RGBEncoderConfig
    from lerobot.datasets import DEFAULT_DATA_PATH, DEFAULT_VIDEO_PATH, LeRobotDataset

    settings = {
        "repo_id": repo_id,
        "root": stage,
        "video_backend": "pyav",
        "rgb_encoder": RGBEncoderConfig(vcodec="h264", crf=22),
        "encoder_threads": 2,
        "streaming_encoding": True,
        "encoder_drop_on_full": False,
    }
    if index:
        _stage_metadata(root, stage, index)
        dataset = LeRobotDataset.resume(**settings)
    else:
        dataset = LeRobotDataset.create(**settings, fps=fps, robot_type=_ROBOT, features=_features(shape))
    try:
        if not index:
            marker = json.dumps(_marker(repo_id, task), ensure_ascii=False)
            (stage / _MARKER).write_text(marker, encoding="utf-8")
        meta = dataset.meta
        paths = (meta.data_path, meta.video_path, meta.chunks_size)
        if paths != (DEFAULT_DATA_PATH, DEFAULT_VIDEO_PATH, _CHUNK_SIZE):
            raise ValueError("数据集分片路径或大小不兼容")
        if index and (
            meta.get_task_index(task) != 0
            or len(meta.episodes) != index
            or meta.episodes[-1]["dataset_to_index"] != meta.total_frames
        ):
            raise ValueError("数据集任务表、回合数或帧数与记录不一致")
        timing = stage / _timing(index)
        timing.parent.mkdir()
        with timing.open("x", encoding="utf-8") as out:
            for i, frame in enumerate(_validated(frames, shape)):
                stamps = {key: float(getattr(frame, key)) for key in _TIMES}
                out.write(json.dumps({"frame_index": i, **stamps}) + "\n")
                dataset.add_frame(
                    {
                        _CAMERAS[0]: frame.front,
                        _CAMERAS[1]: frame.wrist,
                        "observation.state": np.asarray(frame.state, dtype=np.float32),
                        "action": np.asarray(frame.action, dtype=np.float32),
                        "task": task,
                    }
                )
        dataset.save_episode(parallel_encoding=False)
    finally:
        dataset.finalize()

    for shard in _shards(index):
        if not (stage / shard).is_file():
            raise ValueError(f"录制缺少文件 · {shard}")
        if shard.suffix == ".mp4":
            with av.open(str(stage / shard)) as container:
                video = container.streams.video[0]
                if video.frames != len(frames) or video.average_rate != fps:
                    raise ValueError(f"视频帧数或帧率与示教不一致 · {shard}")
                if (video.height, video.width, 3) != shape:
                    raise ValueError(f"视频分辨率与示教不一致 · {shard}")


def _read_export_receipts(root: Path) -> dict[str, Any]:
    path = root / _EXPORTS_RECEIPT
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def get_export_receipt(repo_id: str, export_key: str, *, base_dir: Path | None = None) -> dict[str, Any] | None:
    """Look up a previously committed segment export receipt inside a published dataset."""
    try:
        root = _root(repo_id, base_dir)
    except ValueError:
        return None
    if not root.is_dir():
        return None
    receipt = _read_export_receipts(root).get(export_key)
    return dict(receipt) if isinstance(receipt, dict) else None


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    raw = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    with tmp.open("wb") as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(path)


def _recover_publish_tx(root: Path) -> None:
    """Recover or clean up a publish transaction interrupted mid-publish inside the dataset lock."""
    tx_path = root / _PUBLISH_TX
    if not tx_path.is_file():
        return
    try:
        tx = json.loads(tx_path.read_text(encoding="utf-8"))
        old_episodes = int(tx["old_episodes"])
        new_index = int(tx["index"])
        info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
        cur_episodes = int(info.get("total_episodes", -1))
    except Exception:
        return
    backup = root / _STATS_BACKUP
    if cur_episodes >= new_index + 1:
        export_key = tx.get("export_key")
        receipt = tx.get("receipt")
        if export_key and isinstance(receipt, dict):
            receipts = _read_export_receipts(root)
            if export_key not in receipts:
                receipts[export_key] = receipt
                _atomic_json(root / _EXPORTS_RECEIPT, receipts)
        backup.unlink(missing_ok=True)
        tx_path.unlink(missing_ok=True)
        return
    if cur_episodes == old_episodes:
        for rel in tx.get("shards", []):
            target = root / rel
            if target.exists() and not target.is_dir():
                target.unlink(missing_ok=True)
        if backup.is_file():
            backup.replace(root / "meta/stats.json")
        tx_path.unlink(missing_ok=True)


def _publish(
    stage: Path,
    root: Path,
    index: int,
    *,
    export_key: str | None = None,
    total_frames: int = 0,
) -> None:
    receipt = (
        {"root": str(root), "episodes": index + 1, "total_frames": total_frames, "episode_index": index}
        if export_key
        else None
    )
    if not index:
        if export_key and receipt is not None:
            _atomic_json(stage / _EXPORTS_RECEIPT, {export_key: receipt})
        stage.rename(root)
        return
    # Record a crash-recoverable transaction journal BEFORE moving any shard into root.
    stats = root / "meta/stats.json"
    backup = root / _STATS_BACKUP
    tx_path = root / _PUBLISH_TX
    shutil.copyfile(stats, backup)
    shards = _shards(index)
    _atomic_json(
        tx_path,
        {
            "old_episodes": index,
            "index": index,
            "shards": [str(s) for s in shards],
            "export_key": export_key,
            "receipt": receipt,
        },
    )
    installed = []
    try:
        for shard in shards:
            dst = root / shard
            if dst.resolve() != dst or dst.exists() or dst.is_symlink():
                raise ValueError(f"拒绝覆盖已有路径 · {shard}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            (stage / shard).rename(dst)
            installed.append(dst)
        (stage / "meta/stats.json").replace(stats)
        try:
            (stage / "meta/info.json").replace(root / "meta/info.json")
        except BaseException:
            backup.replace(stats)
            raise
        if export_key and receipt is not None:
            receipts = _read_export_receipts(root)
            receipts[export_key] = receipt
            _atomic_json(root / _EXPORTS_RECEIPT, receipts)
        backup.unlink(missing_ok=True)
        tx_path.unlink(missing_ok=True)
    except BaseException:
        for dst in reversed(installed):
            dst.unlink(missing_ok=True)
        backup.unlink(missing_ok=True)
        tx_path.unlink(missing_ok=True)
        raise


def save_episode(
    repo_id: str,
    task: str,
    fps: int,
    frames: Sequence[PickFrame],
    *,
    base_dir: Path | None = None,
    shape: Sequence[int] | None = None,
    lock_timeout: float = 0.0,
    export_key: str | None = None,
) -> dict[str, Any]:
    """Commit one complete episode. Reject concurrent writers and mismatched tasks."""
    if len(frames) < 2:
        raise ValueError("每条示教至少需要两帧")
    if shape is not None:
        target_shape = _normalize_shape(shape)
    else:
        first = frames[0]
        if (
            isinstance(first.front, np.ndarray)
            and first.front.ndim == 3
            and tuple(first.front.shape) in ALLOWED_SHAPES
        ):
            target_shape = tuple(int(v) for v in first.front.shape)
        else:
            target_shape = _SHAPE
    root = _root(repo_id, base_dir)
    root.parent.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(root.parent / f".{root.name}.lock", timeout=lock_timeout):
            if root.is_dir():
                _recover_publish_tx(root)
                if export_key:
                    existing = _read_export_receipts(root).get(export_key)
                    if isinstance(existing, dict):
                        cur = inspect_dataset(repo_id, task, fps, base_dir=base_dir, shape=target_shape)
                        return {"root": str(root), "episodes": cur["episodes"], "total_frames": cur["total_frames"]}
            before = inspect_dataset(repo_id, task, fps, base_dir=base_dir, shape=target_shape)
            index = before["episodes"]
            with TemporaryDirectory(dir=root.parent, prefix=".pick-") as tmp:
                stage = Path(tmp) / "next"
                _write(stage, root, repo_id, task.strip(), fps, index, frames, shape=target_shape)
                total = before["total_frames"] + len(frames)
                if _check_metadata(stage, fps, target_shape)[:2] != (index + 1, total):
                    raise ValueError("保存后的回合数或帧数未通过验证")
                _publish(stage, root, index, export_key=export_key, total_frames=total)
    except Timeout as exc:
        raise RuntimeError("该数据集正在保存，请稍后再试") from exc
    return {"root": str(root), "episodes": index + 1, "total_frames": total}
