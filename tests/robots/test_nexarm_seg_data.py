"""Offline local segmentation catalogue tests. No camera or robot resources."""

import base64
import hashlib
import io
import json
import sqlite3
import zipfile
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from studio.backend import seg_data, seg_light, table_sim, table_vision
from studio.backend.table_config import template

pytestmark = pytest.mark.base


def _client(store: seg_data.SegData) -> TestClient:
    app = FastAPI()
    app.include_router(seg_data.router(store))
    return TestClient(app, base_url="http://testserver/api/seg/")


@pytest.fixture
def store(tmp_path: Path) -> seg_data.SegData:
    return seg_data.SegData(tmp_path / "dataset")


@pytest.fixture
def api(store):
    with _client(store) as client:
        yield client


def _frame(n=0):
    img = np.full((80, 100, 3), 232 - n, np.uint8)
    for i, color in enumerate(((0, 150, 0), (0, 0, 180), (40, 80, 135), (0, 185, 0))):
        cv2.circle(img, (14 + 24 * i, 40), 9, color, -1)
    return img


def _upload(api, raw, name="scene.png", session="场次 1", split="train"):
    return api.post(
        "samples/import",
        json={"name": name, "session": session, "split": split, "data": base64.b64encode(raw).decode()},
    )


def _save(api, item, polys, *, reviewed=True, empty=False):
    return api.post(
        f"samples/{item['id']}/save",
        json={"revision": item["revision"], "reviewed": reviewed, "empty": empty, "polygons": polys},
    )


def _scene(store, n=0, session="A", split="train"):
    return store.add_image(_frame(n), session, split, f"scene-{n}.png", {"camera": "front"})


def _dataset(store, api, single=False):
    train = _scene(store)
    val = _scene(store, 1, "B", "val")
    empty = store.add_image(np.full_like(_frame(), 210), "A", "train", "empty.png", {})
    _scene(store, 3, "C", "test")  # an unreviewed draft
    for item in (train, val):
        response = _save(api, item, seg_data.suggest(store.image(item["id"])))
        assert response.status_code == 200, response.text
    assert _save(api, empty, [], empty=True).status_code == 200
    response = api.post("versions", json={"single_class": single})
    assert response.status_code == 200, response.text
    return response.json()


def test_original_cpu_drafts_dedup_and_whole_session_move(store, api):
    frame = _frame()
    raw = cv2.imencode(".png", frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tobytes()
    assert _upload(api, raw).json() == {"imported": 1, "skipped": 0}
    row = api.get("samples").json()["samples"][0]
    assert row["revision"] == 0 and not row["reviewed"] and not row["polygons"]
    assert row["meta"]["sha256"] == hashlib.sha256(raw).hexdigest()
    assert api.get(f"samples/{row['id']}/image").content == raw
    np.testing.assert_array_equal(store.image(row["id"]), frame)
    proposals = seg_data.suggest(frame)
    assert sorted(poly["color"] for poly in proposals) == ["brown", "green", "green", "red"]
    assert store.sample(row["id"]) == row
    duplicate = cv2.imencode(".png", frame, [cv2.IMWRITE_PNG_COMPRESSION, 9])[1].tobytes()
    assert raw != duplicate
    assert _upload(api, duplicate, session="other", split="test").json() == {"imported": 0, "skipped": 1}
    with pytest.raises(ValueError, match="已存在"):
        _scene(store)
    with pytest.raises(ValueError, match="同一场次"):
        _scene(store, 1, "场次 1", "val")
    _scene(store, 1, "场次 1")
    assert api.post("sessions/split", json={"session": "场次 1", "split": "val"}).json() == {"ok": True}
    rows = seg_data.SegData(store.root).overview()["samples"]
    assert len(rows) == 2 and {item["split"] for item in rows} == {"val"}


def test_exif_keeps_upload_but_orients_annotation_frame(store, api):
    image = Image.fromarray(_frame())
    meta = Image.Exif()
    meta[274] = 6
    buf = io.BytesIO()
    image.save(buf, "JPEG", exif=meta)
    assert _upload(api, buf.getvalue(), "rotated.jpeg").status_code == 200
    row = store.overview()["samples"][0]
    assert (row["width"], row["height"]) == (80, 100)
    assert store.image(row["id"]).shape == (100, 80, 3)
    assert store.original(row["id"])[0] == buf.getvalue()


def test_empty_confirmation_review_history_and_stale_writes(store, api):
    item = _scene(store)
    draft = _save(api, item, [], reviewed=False).json()
    assert draft["revision"] == 1 and not draft["reviewed"]
    assert _save(api, item, [], empty=True).status_code == 409
    assert _save(api, draft, []).status_code == 422
    assert _save(api, draft, seg_data.suggest(_frame()), empty=True).status_code == 422
    assert _save(api, draft, [], empty=True).json()["reviewed"]
    with closing(sqlite3.connect(store.root / "catalog.sqlite3")) as db:
        rows = db.execute("SELECT revision,reviewed,empty FROM reviews ORDER BY revision").fetchall()
    assert rows == [(0, 0, 0), (1, 0, 0), (2, 1, 1)]
    assert api.post("versions", json={"single_class": False}).status_code == 422


@pytest.mark.parametrize(
    "points",
    [
        [[1, 2], [3, 4]],
        [[1, 1], [2, 2], [3, 3]],
        [[1, -1], [2, 2], [5, 1]],
        [[1, 0], [2, 1], [100, 79]],
        [[1, 1], [2, 2], [10, 1], [1, 1]],
        [[0, 0], [30, 40], [0, 40], [25, 0]],
        [[True, 0], [16, 6], [4, 9]],
        [["nan", 0], [16, 6], [4, 9]],
    ],
)
def test_invalid_polygons_do_not_advance_revision(store, api, points):
    item = _scene(store)
    assert _save(api, item, [{"color": "red", "points": points}]).status_code == 422
    assert store.sample(item["id"]) == item


@pytest.mark.parametrize("single", [False, True])
def test_versions_are_immutable_portable_and_reimport_as_drafts(tmp_path, store, api, single):
    version = _dataset(store, api, single)
    assert version["counts"] == {"train": 2, "val": 1, "test": 0}
    assert version["single_class"] == single
    directory = store.root / "versions" / version["id"]
    config = yaml.safe_load((directory / "data.yaml").read_bytes())
    assert config == {
        "train": "images/train",
        "val": "images/val",
        "names": ["stone"] if single else ["green", "red", "brown"],
    }
    manifest = json.loads((directory / "manifest.json").read_bytes())
    row = manifest["samples"][0]
    sha = store.version_sha256(version["id"])
    assert sha == hashlib.sha256((directory / "manifest.json").read_bytes()).hexdigest()
    labels = (directory / "labels/train" / f"{row['id']}.txt").read_bytes()
    assert hashlib.sha256(labels).hexdigest() == row["label_sha256"]
    lines = [line.split() for line in labels.decode().splitlines()]
    assert sorted(int(line[0]) for line in lines) == ([0] * 4 if single else [0, 0, 1, 2])
    for poly, line in zip(row["polygons"], lines, strict=True):
        xy = np.asarray(line[1:], dtype=float).reshape(-1, 2)
        np.testing.assert_allclose(xy * [100, 80], poly["points"], atol=1e-5)
    assert any(not file.read_bytes() for file in (directory / "labels/train").glob("*.txt"))
    assert _save(api, row, [], reviewed=False).status_code == 200
    assert api.post("sessions/split", json={"session": "A", "split": "test"}).status_code == 200
    assert api.post("versions", json={"single_class": single}).status_code == 422
    assert store.overview()["versions"] == [version]
    (directory / "labels/train.cache").write_bytes(b"excluded")
    download = api.get(f"versions/{version['id']}/export")
    assert download.status_code == 200, download.text
    with zipfile.ZipFile(io.BytesIO(download.content)) as archive:
        assert len(archive.namelist()) == 8
        assert archive.read(f"labels/train/{row['id']}.txt") == labels
    with _client(seg_data.SegData(tmp_path / "reimport")) as restored:
        assert _upload(restored, download.content, "valid.zip", session="").json() == {
            "imported": 3,
            "skipped": 0,
        }
        assert _upload(restored, download.content, "valid.zip").json() == {"imported": 0, "skipped": 3}
        items = restored.get("samples").json()["samples"]
        assert not any(item["reviewed"] for item in items)
        imported = next(item for item in items if item["meta"]["source_id"] == row["id"])
        assert imported["polygons"] == row["polygons"]
        assert imported["session"] == "A" and imported["split"] == "train"
    (directory / "manifest.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="校验"):
        store.version_sha256(version["id"])
    assert api.get(f"versions/{version['id']}/export").status_code == 422


def test_four_class_freeze_round_trip_cannot_merge_obstacles_into_stones(tmp_path, store, api):
    stones = seg_data.suggest(_frame())
    obstacle = {"color": "obstacle", "points": [[6, 2], [48, 2], [31, 20]]}
    train = _scene(store)
    val = _scene(store, 1, "B", "val")
    assert _save(api, train, [*stones, obstacle]).status_code == 200
    val = _save(api, val, stones).json()
    for single in (True, False):
        response = api.post("versions", json={"single_class": single})
        assert response.status_code == 422 and "障碍物" in response.json()["detail"]
    val = _save(api, val, [obstacle]).json()
    assert api.post("versions", json={"single_class": False}).status_code == 422
    assert _save(api, val, [*stones, obstacle]).status_code == 200
    assert api.post("versions", json={"single_class": True}).status_code == 422
    test = _scene(store, 2, "C", "test")
    test = _save(api, test, [obstacle]).json()
    assert api.post("versions", json={"single_class": False}).status_code == 422
    assert _save(api, test, [*stones, obstacle]).status_code == 200
    version = api.post("versions", json={"single_class": False}).json()
    assert version["classes"] == ["green", "red", "brown", "obstacle"]
    assert store.overview()["versions"] == [version]
    download = api.get(f"versions/{version['id']}/export").content
    with zipfile.ZipFile(io.BytesIO(download)) as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
        assert yaml.safe_load(entries["data.yaml"])["names"] == version["classes"]
        line = entries[f"labels/train/{train['id']}.txt"].splitlines()[-1]
        assert line.split()[0] == b"3"
    with _client(seg_data.SegData(tmp_path / "other")) as restored:
        for wrong in (None, list(seg_data.COLORS), list(reversed(version["classes"]))):
            manifest = json.loads(entries["manifest.json"])
            manifest["classes"] = wrong
            raw = io.BytesIO()
            with zipfile.ZipFile(raw, "w") as archive:
                for name, content in entries.items():
                    archive.writestr(name, json.dumps(manifest) if name == "manifest.json" else content)
            assert _upload(restored, raw.getvalue(), "wrong.zip").status_code == 422
        assert not restored.get("samples").json()["samples"]
        assert _upload(restored, download, "valid.zip").json()["imported"] == 3
        assert all(s["polygons"][-1] == obstacle for s in restored.get("samples").json()["samples"])


def test_zip_traversal_invalid_labels_and_config_are_transactional(tmp_path, store, api):
    version = _dataset(store, api)
    raw = api.get(f"versions/{version['id']}/export").content
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
    last = list(entries)[-1]
    assert last.endswith(".txt")
    fresh = seg_data.SegData(tmp_path / "fresh")
    with _client(fresh) as restored:
        for key, data in (("../outside", b"bad"), ("data.yaml", b"path: ../outside"), (last, b"0 1 2")):
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as archive:
                for name, chunk in {**entries, key: data}.items():
                    archive.writestr(name, chunk)
            assert _upload(restored, buf.getvalue(), "bad.zip").status_code == 422
            assert fresh.overview() == {"samples": [], "versions": []}
            assert not (tmp_path / "outside").exists()


def test_file_limits_reject_paths_and_prevent_partial_writes(tmp_path, store, api):
    image = cv2.imencode(".png", _frame())[1].tobytes()
    for name in ("../a.png", "C:\\a.png", "x.zip", "data.jpg", "x.yaml"):
        assert _upload(api, image, name).status_code == 422
    assert _upload(api, image, session="../../a").status_code == 422
    assert _upload(api, b"broken").status_code == 422
    assert not store.overview()["samples"]
    small = seg_data.SegData(tmp_path / "small", max_bytes=100)
    with pytest.raises(ValueError, match="容量上限"):
        _scene(small)
    assert not small.overview()["samples"]


def _print_view():
    cfg = template("r1")
    raw = table_sim._r1_background(0, False)
    view, runtime, _, _ = table_vision.prepare_front(raw, cfg)
    return view, runtime


def _area(report, name):
    x, y, w, h = report["zones"][name]["box"]
    return np.s_[y : y + h, x : x + w]


def test_r1_neutral_print_does_not_repeat_global_or_manual_correction():
    view, runtime = _print_view()
    report = seg_light.calibrate(view, runtime)
    assert report["ok"], report["reason"]
    assert set(report["zones"]) == {"pick", "drop_1", "drop_2", "drop_3"}
    assert all(zone["patches"] == 9 for zone in report["zones"].values())
    np.testing.assert_array_equal(seg_light.corrected(view, report), view)
    pick = _area(report, "pick")
    gains = [1.05, 1, 0.95]
    runtime["table"]["profiles"]["front_pick"]["gain_bgr"] = gains
    view[pick] = table_vision.corrected_preview(view[pick], {"gain_bgr": gains})
    manual = seg_light.calibrate(view, runtime)
    assert manual["ok"] and manual["zones"]["pick"]["gain_bgr"] == [1, 1, 1]
    np.testing.assert_array_equal(seg_light.corrected(view, manual), view)


def test_r1_local_cast_affects_colour_copy_only():
    view, runtime = _print_view()
    base = seg_light.calibrate(view, runtime)
    pick = _area(base, "pick")
    view[pick] = (118, 128, 138)
    cv2.circle(view[pick], (70, 65), 17, (29, 113, 23), -1)
    original = view.copy()
    report = seg_light.calibrate(view, runtime)
    assert report["ok"] and report["zones"]["pick"]["cast_pct"] > 10
    corrected = seg_light.corrected(view, report)
    np.testing.assert_array_equal(view, original)
    np.testing.assert_array_equal(corrected[pick][5, 5], [128, 128, 128])
    assert corrected[pick][65, 70, 1] == 113
    assert corrected[pick][65, 70, 0] > original[pick][65, 70, 0]
    assert corrected[pick][65, 70, 2] < original[pick][65, 70, 2]
    np.testing.assert_array_equal(corrected[_area(base, "drop_2")], original[_area(base, "drop_2")])
    assert seg_light.calibrate(corrected, runtime)["zones"]["pick"]["gain_bgr"] == [1, 1, 1]
    json.dumps(report, allow_nan=False)


def test_r1_failures_are_per_zone_and_cannot_clear_an_unverified_slot():
    view, runtime = _print_view()
    base = seg_light.calibrate(view, runtime)
    view[_area(base, "drop_1")] = [0, 30, 190]
    view[_area(base, "drop_2")] = 255
    runtime["unverified_slots"] = {3: "落点检查失败"}
    pick = view[_area(base, "pick")]
    pick[: len(pick) // 2] = 91
    report = seg_light.calibrate(view, runtime)
    assert not report["ok"]
    assert "不均匀" in report["zones"]["pick"]["reason"]
    assert "中性区域不足" in report["zones"]["drop_1"]["reason"]
    assert "过曝" in report["zones"]["drop_2"]["reason"]
    assert report["zones"]["drop_3"]["reason"] == "落点检查失败"
    assert runtime["unverified_slots"] == {3: "落点检查失败"}
    np.testing.assert_array_equal(seg_light.corrected(view, report), view)
