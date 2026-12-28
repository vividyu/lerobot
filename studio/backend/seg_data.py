"""Local NexArm segmentation samples, append-only reviews and portable YOLO snapshots."""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import json
import re
import shutil
import sqlite3
import stat
import tempfile
import zipfile
import zlib
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal
from uuid import uuid4

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import StreamingResponse
from fastapi.routing import APIRoute
from PIL import Image, ImageOps
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool

from .color_vision import _mask
from .seg_train import CLASSES, COLORS, class_names, dataset_classes

PREFIX = "/api/seg"
SPLITS = ("train", "val", "test")
MIB = 1024 * 1024
MAX_IMAGE = 12 * MIB
MAX_UPLOAD = 64 * MIB
MAX_EXPANDED = 256 * MIB
MAX_MANIFEST = 16 * MIB
MAX_SAMPLES = 5000
Split = Literal["train", "val", "test"]
Identifier = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
Point = Annotated[list[float], Field(min_length=2, max_length=2)]


class _Input(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class _Group(_Input):
    session: str = Field(min_length=1, max_length=64)
    split: Split


class _Upload(_Group):
    # A Studio archive carries its own session on every item.
    session: str = Field(max_length=64)
    name: str = Field(min_length=1, max_length=192)
    data: str = Field(min_length=1)


class _Polygon(_Input):
    color: Literal["green", "red", "brown", "obstacle"]
    points: list[Point] = Field(min_length=3, max_length=256)


class _Review(_Input):
    polygons: list[_Polygon] = Field(max_length=64)
    reviewed: bool
    revision: int = Field(ge=0)
    empty: bool


class _Freeze(_Input):
    single_class: bool


class _Record(_Group):
    id: Identifier
    name: str = Field(min_length=1, max_length=192)
    width: int = Field(ge=11, le=8192)
    height: int = Field(ge=11, le=8192)
    meta: dict[str, Any]
    polygons: list[_Polygon] = Field(max_length=64)
    revision: int = Field(ge=1)
    reviewed: bool
    file: str
    sha256: str
    label_sha256: str


class _Manifest(_Freeze):
    # Legacy one/three-class archives did not store names.
    classes: list[str] | None = Field(default=None, max_length=len(CLASSES))
    id: Identifier
    created: str = Field(max_length=64)
    counts: dict[Split, int]
    samples: list[_Record] = Field(min_length=1, max_length=MAX_SAMPLES)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _check_name(name: str) -> None:
    if not re.fullmatch(r'[^<>:"/\\|?*\x00-\x1f]{1,192}', name) or not name.strip(". "):
        raise ValueError("只允许文件名，不能带路径。")


def _session(name: str) -> str:
    name = name.strip()
    if not re.fullmatch(r'[^<>:"/\\|?*\x00-\x1f]{1,64}', name) or not name.strip(". "):
        raise ValueError("场次名限 1～64 个字，请勿使用路径。")
    return name


def _size(width: int, height: int) -> None:
    if min(width, height) <= 10 or max(width, height) > 8192 or width * height > 12_000_000:
        raise ValueError("请使用长宽均在 11～8192 像素之间、总计不超过 1200 万像素的照片。")


def _png(frame: np.ndarray) -> bytes:
    if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("需要 BGR 彩色原图。")
    _size(frame.shape[1], frame.shape[0])
    return cv2.imencode(".png", frame)[1].tobytes()


def _decode(raw: bytes) -> tuple[np.ndarray, str, bool]:
    """Check dimensions before allocating pixels. Match browser EXIF orientation."""
    if not raw or len(raw) > MAX_IMAGE:
        raise ValueError("单张照片大小须在 1 字节至 12 MiB 之间。")
    try:
        with Image.open(io.BytesIO(raw), formats=("JPEG", "PNG")) as image:
            _size(*image.size)
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError("请使用单帧照片。")
            ext = "jpg" if image.format == "JPEG" else "png"
            rotated = image.getexif().get(274, 1) != 1
            rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), ext, rotated
    except (Image.DecompressionBombError, OSError, SyntaxError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError("照片损坏或格式不支持，请使用 JPEG 或 PNG。") from exc


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]


def _check_polygon(points: list[list[float]], width: int, height: int) -> None:
    vertices = np.asarray(points, dtype=np.float64)
    if not np.all((vertices >= 0) & (vertices <= [width - 1, height - 1])):
        raise ValueError("轮廓顶点超出原图。")
    if len(np.unique(vertices, axis=0)) != len(vertices):
        raise ValueError("轮廓不能有重复顶点，末点无需重复起点。")
    end = np.roll(vertices, -1, axis=0)
    if abs(_cross(vertices, end).sum()) < 2:
        raise ValueError("轮廓面积不足 1 像素。")
    # Nonadjacent segments intersect if their bounding boxes overlap and they
    # straddle one another. Count a touch as an intersection too.
    i, j = np.triu_indices(len(vertices), k=2)
    valid = (i != 0) | (j != len(vertices) - 1)
    i, j = i[valid], j[valid]
    a, b, c, d = vertices[i], end[i], vertices[j], end[j]
    overlap = np.all(
        np.maximum(np.minimum(a, b), np.minimum(c, d)) <= np.minimum(np.maximum(a, b), np.maximum(c, d)),
        axis=1,
    )
    if np.any(
        overlap
        & (_cross(b - a, c - a) * _cross(b - a, d - a) <= 0)
        & (_cross(d - c, a - c) * _cross(d - c, b - c) <= 0)
    ):
        raise ValueError("同一轮廓的边不能相交。")


def _polygons(items: list[_Polygon], width: int, height: int) -> list[dict]:
    seen = set()
    for item in items:
        _check_polygon(item.points, width, height)
        key = frozenset(map(tuple, item.points))
        if key in seen:
            raise ValueError("不能重复标注同一轮廓。")
        seen.add(key)
    return [item.model_dump() for item in items]


def suggest(image: np.ndarray) -> list[dict]:
    """Propose editable contours using the existing CPU colour thresholds."""
    height, width = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    proposals = []
    for color in COLORS:
        contours, _ = cv2.findContours(_mask(hsv, color), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if not max(16, width * height * 0.0001) <= area <= width * height * 0.6:
                continue
            points = cv2.approxPolyDP(contour, max(1, cv2.arcLength(contour, True) * 0.01), True)
            if 3 <= len(points) <= 256:
                vertices = points[:, 0].tolist()
                try:
                    _check_polygon(vertices, width, height)
                except ValueError:
                    continue
                proposals.append((area, {"color": color, "points": vertices}))
    return [item for _, item in sorted(proposals, key=lambda pair: -pair[0])[:64]]


def _yaml(version: dict) -> bytes:
    # No path or download directive. Ultralytics resolves these relative to data.yaml.
    lines = [f"{split}: images/{split}" for split in SPLITS if version["counts"][split]]
    names = class_names(version["single_class"], version.get("classes"))
    return ("\n".join([*lines, "names: " + _json(names), ""])).encode()


def _labels(sample: dict, single: bool) -> bytes:
    lines = []
    for polygon in sample["polygons"]:
        if single and polygon["color"] == "obstacle":
            raise ValueError("单类玉石版本不能合并障碍物。")
        category = 0 if single else CLASSES.index(polygon["color"])
        coords = " ".join(
            f"{x / sample['width']:.8f} {y / sample['height']:.8f}" for x, y in polygon["points"]
        )
        lines.append(f"{category} {coords}\n")
    return "".join(lines).encode()


def _paths(sample: dict) -> tuple[str, str]:
    return f"images/{sample['split']}/{sample['file']}", f"labels/{sample['split']}/{sample['id']}.txt"


_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (session TEXT PRIMARY KEY, split TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS samples (
    id TEXT PRIMARY KEY, session TEXT NOT NULL REFERENCES sessions, name TEXT NOT NULL,
    width INTEGER NOT NULL, height INTEGER NOT NULL, meta TEXT NOT NULL,
    pixels TEXT NOT NULL UNIQUE, original BLOB NOT NULL, ext TEXT NOT NULL, rotated INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS reviews (
    id TEXT REFERENCES samples, revision INTEGER, created TEXT NOT NULL,
    reviewed INTEGER NOT NULL, empty INTEGER NOT NULL, polygons TEXT NOT NULL,
    PRIMARY KEY (id, revision)
);
CREATE TABLE IF NOT EXISTS versions (id TEXT PRIMARY KEY, summary TEXT, digest TEXT, size INTEGER);
"""

_LATEST = """
SELECT id, session, split, name, width, height, meta, revision, reviewed, polygons
FROM samples JOIN sessions USING(session) JOIN reviews AS r USING(id)
WHERE revision = (SELECT MAX(revision) FROM reviews WHERE id = r.id)
"""


def _sample(row: sqlite3.Row) -> dict:
    return {
        **dict(row),
        "meta": json.loads(row["meta"]),
        "polygons": json.loads(row["polygons"]),
        "reviewed": bool(row["reviewed"]),
    }


def _lookup(db: sqlite3.Connection, sample_id: str) -> sqlite3.Row:
    row = db.execute(_LATEST + " AND id = ?", (sample_id,)).fetchone()
    if row is None:
        raise ValueError("样本不存在。")
    return row


class SegData:
    """Own the local catalogue. Only server-generated identifiers ever enter paths."""

    def __init__(self, root: Path, *, max_bytes: int = 5 * 1024 * MIB, min_free_bytes: int = 200 * MIB):
        """Defer directory creation until a user opens the dataset."""
        self.root = Path(root).absolute()
        self.max_bytes = max_bytes
        self.min_free_bytes = min_free_bytes

    def _path(self, *parts: str) -> Path:
        path = self.root.joinpath(*parts)
        if not path.is_relative_to(self.root) or path.resolve() != path:
            raise ValueError("数据目录不能使用重定向路径。")
        return path

    @contextmanager
    def _database(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        try:
            self._path().mkdir(parents=True, exist_ok=True)
            for suffix in ("-journal", "-shm", "-wal"):
                self._path("catalog.sqlite3" + suffix)
            with closing(sqlite3.connect(self._path("catalog.sqlite3"))) as db, db:
                db.row_factory = sqlite3.Row
                db.execute("PRAGMA foreign_keys=ON")
                db.executescript(_SCHEMA)
                db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                yield db
                if write:
                    self._room(db)
        except (sqlite3.Error, OSError) as exc:
            raise ValueError("本地样本库读写失败，请检查磁盘空间、权限或文件占用。") from exc

    def _room(self, db: sqlite3.Connection, extra: int = 0) -> None:
        pages = db.execute("PRAGMA page_count").fetchone()[0]
        used = pages * db.execute("PRAGMA page_size").fetchone()[0]
        used += db.execute("SELECT COALESCE(SUM(size), 0) FROM versions").fetchone()[0]
        if used + extra > self.max_bytes or shutil.disk_usage(self.root).free < self.min_free_bytes + extra:
            raise ValueError("本地样本库已达容量上限或剩余磁盘空间不足。")

    def _insert(
        self,
        db: sqlite3.Connection,
        raw: bytes,
        group: _Group,
        name: str,
        meta: dict,
        record: _Record | None = None,
    ) -> dict | None:
        _check_name(name)
        session = _session(group.session)
        frame, ext, rotated = _decode(raw)
        if (
            not record
            and meta.get("source") == "import"
            and Path(name).suffix.lower().replace("jpeg", "jpg") != f".{ext}"
        ):
            raise ValueError("照片格式与扩展名不一致。")
        height, width = frame.shape[:2]
        polygons = []
        if record:
            if (record.width, record.height, record.file) != (width, height, f"{record.id}.{ext}"):
                raise ValueError("压缩包原图与清单尺寸或格式不符。")
            polygons = _polygons(record.polygons, width, height)
        pixels = hashlib.sha256(f"{width}x{height}:".encode())
        pixels.update(frame)
        if db.execute("SELECT 1 FROM samples WHERE pixels = ?", (pixels.hexdigest(),)).fetchone():
            return None
        if db.execute("SELECT COUNT(*) FROM samples").fetchone()[0] >= MAX_SAMPLES:
            raise ValueError("本地样本库最多保存 5000 张照片。")
        self._room(db, len(raw))
        db.execute("INSERT OR IGNORE INTO sessions VALUES (?, ?)", (session, group.split))
        if (
            db.execute("SELECT split FROM sessions WHERE session = ?", (session,)).fetchone()[0]
            != group.split
        ):
            raise ValueError("同一场次不能跨集合，请按场次整体调整分组。")
        sample_id = uuid4().hex
        now = _now()
        info = _json({**meta, "added": now, "sha256": _digest(raw)})
        if len(info.encode()) > 32 * 1024:
            raise ValueError("样本元数据过大。")
        db.execute(
            "INSERT INTO samples VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (sample_id, session, name, width, height, info, pixels.hexdigest(), raw, ext, rotated),
        )
        db.execute("INSERT INTO reviews VALUES (?, 0, ?, 0, 0, ?)", (sample_id, now, _json(polygons)))
        return _sample(_lookup(db, sample_id))

    def add_image(self, image: np.ndarray, session: str, split: str, name: str, meta: dict) -> dict:
        """Save a lossless copy of a camera frame without changing any previous review."""
        with self._database(write=True) as db:
            sample = self._insert(db, _png(image), _Group(session=session, split=split), name, meta)
            if not sample:
                raise ValueError("这张照片已存在，未重复采集。")
            return sample

    def check_training_session(self, session: str) -> None:
        """Catch a split conflict in preferences. The insert rechecks it atomically."""
        if not self._path("catalog.sqlite3").exists():
            return
        with self._database() as db:
            entry = db.execute("SELECT split FROM sessions WHERE session=?", (_session(session),)).fetchone()
            if entry and entry["split"] != "train":
                raise ValueError("该场次不属于训练集，请更换场次或关闭全景图加入 YOLO 待标注。")

    def add_pending(self, image: np.ndarray, session: str, name: str, meta: dict) -> dict | None:
        """Append a sorting frame for manual review, or skip an exact pixel duplicate."""
        group = _Group(session=session, split="train")
        info = {
            k: v for k, v in meta.items() if k not in {"reviewed", "polygons", "empty", "revision", "split"}
        }
        info["source"] = "auto_sort"
        raw = _png(image)
        with self._database(write=True) as db:
            # _insert enforces the session split inside this transaction. A
            # session moved to val/test cannot receive new background captures.
            return self._insert(db, raw, group, name, info)

    def original(self, sample_id: str) -> tuple[bytes, str]:
        """Return exact uploaded bytes, including the camera metadata."""
        with self._database() as db:
            row = db.execute("SELECT original, ext FROM samples WHERE id = ?", (sample_id,)).fetchone()
            if not row:
                raise ValueError("样本不存在。")
            return row["original"], "image/png" if row["ext"] == "png" else "image/jpeg"

    def image(self, sample_id: str) -> np.ndarray:
        """Load a BGR frame in the same orientation as the annotator."""
        return _decode(self.original(sample_id)[0])[0]

    def sample(self, sample_id: str) -> dict:
        """Read the latest review and metadata for one sample."""
        with self._database() as db:
            return _sample(_lookup(db, sample_id))

    def overview(self) -> dict:
        """List current reviews without loading image blobs or old revisions."""
        with self._database() as db:
            return {
                "samples": [_sample(row) for row in db.execute(_LATEST + " ORDER BY samples.rowid DESC")],
                "versions": [
                    json.loads(row[0])
                    for row in db.execute("SELECT summary FROM versions ORDER BY rowid DESC")
                ],
            }

    def save(self, sample_id: str, review: _Review) -> dict:
        """Append a draft or explicit review with optimistic concurrency control."""
        with self._database(write=True) as db:
            row = _lookup(db, sample_id)
            if row["revision"] != review.revision:
                raise HTTPException(409, "标注已被修改，请刷新后再保存。")
            if review.empty and review.polygons:
                raise ValueError("有实例时不能同时确认空板。")
            if review.reviewed and not review.polygons and not review.empty:
                raise ValueError("没有轮廓，请先明确确认空板。")
            polygons = _polygons(review.polygons, row["width"], row["height"])
            db.execute(
                "INSERT INTO reviews VALUES (?, ?, ?, ?, ?, ?)",
                (sample_id, review.revision + 1, _now(), review.reviewed, review.empty, _json(polygons)),
            )
            return _sample(_lookup(db, sample_id))

    def move(self, group: _Group) -> None:
        """Move all images in one acquisition session together."""
        with self._database(write=True) as db:
            result = db.execute(
                "UPDATE sessions SET split=? WHERE session=?", (group.split, _session(group.session))
            )
            if not result.rowcount:
                raise ValueError("场次不存在。")

    def freeze(self, single_class: bool) -> dict:
        """Atomically publish a new, independent tree of reviewed images and labels."""
        with self._database(write=True) as db:
            samples = [_sample(row) for row in db.execute(_LATEST + " AND reviewed=1 ORDER BY samples.rowid")]
            labels_by_split: dict[str, set[str]] = {split: set() for split in SPLITS}
            for item in samples:
                labels_by_split[item["split"]].update(poly["color"] for poly in item["polygons"])
            counts = {s: sum(item["split"] == s for item in samples) for s in SPLITS}
            names = dataset_classes(labels_by_split, single_class, bool(counts["test"]))
            version = {
                "id": uuid4().hex,
                "created": _now(),
                "counts": counts,
                "single_class": single_class,
                "classes": names,
            }
            versions = self._path("versions")
            versions.mkdir(exist_ok=True)
            with tempfile.TemporaryDirectory(dir=versions) as temp:
                stage = Path(temp)
                for split in SPLITS:
                    for folder in ("images", "labels"):
                        (stage / folder / split).mkdir(parents=True)
                config = _yaml(version)
                (stage / "data.yaml").write_bytes(config)
                size = len(config)
                for sample in samples:
                    raw, ext, rotated = db.execute(
                        "SELECT original, ext, rotated FROM samples WHERE id=?", (sample["id"],)
                    ).fetchone()
                    if _digest(raw) != sample["meta"]["sha256"]:
                        raise ValueError("原图校验失败，已取消冻结。")
                    if rotated:
                        # Preserve the upload in the catalogue, bake orientation into the training copy.
                        raw, ext = _png(_decode(raw)[0]), "png"
                    labels = _labels(sample, single_class)
                    sample.update(
                        file=f"{sample['id']}.{ext}", sha256=_digest(raw), label_sha256=_digest(labels)
                    )
                    image_path, label_path = _paths(sample)
                    self._room(db, len(raw) + len(labels))
                    (stage / image_path).write_bytes(raw)
                    (stage / label_path).write_bytes(labels)
                    size += len(raw) + len(labels)
                manifest = _json({**version, "samples": samples}).encode()
                if len(manifest) > MAX_MANIFEST:
                    raise ValueError("版本清单超过 16 MiB，请减少标注点或元数据。")
                (stage / "manifest.json").write_bytes(manifest)
                db.execute(
                    "INSERT INTO versions VALUES (?, ?, ?, ?)",
                    (version["id"], _json(version), _digest(manifest), size + len(manifest)),
                )
                self._room(db)
                stage.rename(versions / version["id"])
            return version

    def _manifest(self, version_id: str) -> tuple[bytes, int]:
        with self._database() as db:
            row = db.execute("SELECT digest, size FROM versions WHERE id=?", (version_id,)).fetchone()
            if not row:
                raise ValueError("版本不存在。")
            path = self._path("versions", version_id, "manifest.json")
            if path.stat().st_size > MAX_MANIFEST or _digest(raw := path.read_bytes()) != row["digest"]:
                raise ValueError("版本清单校验失败。")
            return raw, row["size"]

    def version_sha256(self, version_id: str) -> str:
        """Verify the frozen catalogue receipt before handing data to a worker."""
        return _digest(self._manifest(version_id)[0])

    def archive(self, version_id: str) -> StreamingResponse:
        """Export only the frozen files, excluding caches, local paths and later edits."""
        raw, size = self._manifest(version_id)
        if shutil.disk_usage(self.root).free < self.min_free_bytes + size:
            raise ValueError("剩余磁盘空间不足以打包。")
        root = self._path("versions", version_id)
        manifest = json.loads(raw)
        # The response owns the spool until the final chunk has been sent.
        stream = tempfile.SpooledTemporaryFile(max_size=8 * MIB, dir=self.root)  # noqa: SIM115
        try:
            with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
                archive.writestr("manifest.json", raw)
                archive.writestr("data.yaml", _yaml(manifest))
                for sample in manifest["samples"]:
                    for path, key in zip(_paths(sample), ("sha256", "label_sha256"), strict=True):
                        file = root / path
                        if file.resolve() != file or not file.is_relative_to(root) or not file.is_file():
                            raise ValueError("版本文件缺失或路径不安全。")
                        data = file.read_bytes()
                        if _digest(data) != sample[key]:
                            raise ValueError("版本文件校验失败。")
                        archive.writestr(path, data)
            length = stream.tell()
            stream.seek(0)
            return StreamingResponse(
                iter(lambda: stream.read(MIB), b""),
                media_type="application/zip",
                headers={
                    "Content-Disposition": f'attachment; filename="nexarm-{version_id}.zip"',
                    "Content-Length": str(length),
                },
                background=BackgroundTask(stream.close),
            )
        except BaseException:
            stream.close()
            raise

    def _read_zip(self, db: sqlite3.Connection, archive: zipfile.ZipFile) -> dict:
        entries = archive.infolist()
        names = {entry.filename for entry in entries}
        if len(entries) > MAX_SAMPLES * 2 + 2 or sum(entry.file_size for entry in entries) > MAX_EXPANDED:
            raise ValueError("压缩包条目过多或解压后超过 256 MiB。")
        if len(entries) != len(names) or any(
            entry.flag_bits & 1
            or entry.filename != entry.orig_filename
            or entry.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
            or stat.S_ISLNK(entry.external_attr >> 16)
            for entry in entries
        ):
            raise ValueError("压缩包包含重复、加密或不支持的文件。")
        if "manifest.json" not in names or archive.getinfo("manifest.json").file_size > MAX_MANIFEST:
            raise ValueError("请选择本软件导出的数据集压缩包，缺少有效的 manifest.json。")
        manifest = _Manifest.model_validate_json(archive.read("manifest.json"))
        expected = {"manifest.json", "data.yaml"}
        labels_by_split: dict[str, set[str]] = {split: set() for split in SPLITS}
        for sample in manifest.samples:
            if not sample.reviewed or sample.file not in (f"{sample.id}.jpg", f"{sample.id}.png"):
                raise ValueError("压缩包包含未审核记录或非法文件名。")
            expected.update(_paths(sample.model_dump()))
            labels_by_split[sample.split].update(poly.color for poly in sample.polygons)
        declared = class_names(manifest.single_class, manifest.classes)
        classes = dataset_classes(labels_by_split, manifest.single_class, bool(manifest.counts.get("test")))
        if (
            declared != classes
            or names != expected
            or len({s.id for s in manifest.samples}) != len(manifest.samples)
            or manifest.counts != {s: sum(item.split == s for item in manifest.samples) for s in SPLITS}
        ):
            raise ValueError("压缩包文件与版本清单不符。")
        # Never extract paths, evaluate external YAML or accept training directives.
        if archive.getinfo("data.yaml").file_size > 1024 or archive.read("data.yaml") != _yaml(
            manifest.model_dump()
        ):
            raise ValueError("压缩包类别或数据配置与版本清单不符。")
        imported = 0
        for record in manifest.samples:
            sample = record.model_dump()
            image_path, label_path = _paths(sample)
            if (
                archive.getinfo(image_path).file_size > MAX_IMAGE
                or archive.getinfo(label_path).file_size > MIB
            ):
                raise ValueError("压缩包中的图片或标签过大。")
            raw, labels = archive.read(image_path), archive.read(label_path)
            if (
                _digest(raw) != record.sha256
                or _digest(labels) != record.label_sha256
                or labels != _labels(sample, manifest.single_class)
            ):
                raise ValueError("压缩包图片或标签校验失败。")
            meta = {
                **record.meta,
                "source": "zip",
                "source_version": manifest.id,
                "source_id": record.id,
                "source_revision": record.revision,
            }
            # A valid archive never grants review status on a different installation.
            if self._insert(db, raw, record, record.name, meta, record):
                imported += 1
        return {"imported": imported, "skipped": len(manifest.samples) - imported}

    def upload(self, body: bytearray) -> dict:
        """Validate an entire uploaded photo or archive before committing any samples."""
        request = _Upload.model_validate_json(body)
        _check_name(request.name)
        ext = Path(request.name).suffix.lower()
        if ext not in (".jpeg", ".jpg", ".png", ".zip"):
            raise ValueError("请上传 JPEG、PNG 或本软件导出的 ZIP。")
        limit = MAX_UPLOAD if ext == ".zip" else MAX_IMAGE
        if len(request.data) > 4 * ((limit + 2) // 3):
            raise ValueError("单张图片限 12 MiB，压缩包限 64 MiB。")
        try:
            raw = base64.b64decode(request.data, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("文件编码无效。") from exc
        if len(raw) > limit:
            raise ValueError("上传文件过大。")
        with self._database(write=True) as db:
            if ext == ".zip":
                try:
                    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                        return self._read_zip(db, archive)
                except (zipfile.BadZipFile, zlib.error, NotImplementedError, EOFError) as exc:
                    raise ValueError("无法读取压缩包，请检查文件是否完整。") from exc
            sample = self._insert(db, raw, request, request.name, {"source": "import"})
            return {"imported": int(sample is not None), "skipped": int(sample is None)}


class _DataRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def guarded(request: Request) -> Response:
            try:
                return await handler(request)
            except (ValidationError, RequestValidationError) as exc:
                # Avoid reflecting untrusted metadata, non-finite values or base64 input.
                raise HTTPException(422, "请检查场次、数据格式、颜色和轮廓坐标。") from exc
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            except OSError as exc:
                raise HTTPException(500, "无法读取或打包本地数据集。") from exc

        return guarded


def router(store: SegData) -> APIRouter:
    """Provide offline dataset management without loading any model or camera."""
    api = APIRouter(prefix=PREFIX, route_class=_DataRoute)

    @api.get("/samples")
    def samples() -> dict:
        return store.overview()

    @api.get("/samples/{sample_id}/image")
    def original(sample_id: Identifier) -> Response:
        raw, media_type = store.original(sample_id)
        return Response(raw, media_type=media_type, headers={"X-Content-Type-Options": "nosniff"})

    @api.post("/samples/import")
    async def upload(request: Request) -> dict:
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > 4 * ((MAX_UPLOAD + 2) // 3) + 4096:
                raise HTTPException(413, "上传文件超过 64 MiB。")
            body.extend(chunk)
        return await run_in_threadpool(store.upload, body)

    @api.post("/samples/{sample_id}/save")
    def save(sample_id: Identifier, review: _Review) -> dict:
        return store.save(sample_id, review)

    @api.post("/sessions/split")
    def split(group: _Group) -> dict:
        store.move(group)
        return {"ok": True}

    @api.post("/versions")
    def freeze(request: _Freeze) -> dict:
        return store.freeze(request.single_class)

    @api.get("/versions/{version_id}/export")
    def export(version_id: Identifier) -> StreamingResponse:
        return store.archive(version_id)

    return api
