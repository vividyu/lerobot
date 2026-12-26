"""Offline catalogue guarantees for automatic sorting captures."""

import json
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from studio.backend import seg_data

pytestmark = pytest.mark.base
SESSION = "自动分拣 · 现场一组"


def frame(offset=0):
    image = np.full((80, 100, 3), 205, np.uint8)
    cv2.circle(image, (45 + offset, 40), 15, (0, 0, 180), -1)
    return image


def approve(store, sample):
    review = seg_data._Review(
        revision=sample["revision"],
        reviewed=True,
        empty=False,
        polygons=seg_data.suggest(store.image(sample["id"])),
    )
    return store.save(sample["id"], review)


def test_pending_visible_in_catalogue_and_never_uses_predictions_as_ground_truth(tmp_path):
    store = seg_data.SegData(tmp_path)
    info = {
        "camera": "front",
        "source": "import",
        "split": "test",
        "reviewed": True,
        "polygons": seg_data.suggest(frame()),
    }
    pending = store.add_pending(frame(), SESSION, "自动采集.png", info)
    assert pending["session"] == SESSION and pending["split"] == "train"
    assert pending["meta"]["source"] == "auto_sort" and pending["meta"]["camera"] == "front"
    assert pending["revision"] == 0 and not pending["reviewed"] and not pending["polygons"]
    assert "reviewed" not in pending["meta"] and "polygons" not in pending["meta"]
    assert info["source"] == "import" and info["polygons"]
    np.testing.assert_array_equal(store.image(pending["id"]), frame())
    app = FastAPI()
    app.include_router(seg_data.router(store))
    with TestClient(app) as client:
        assert client.get("/api/seg/samples").json()["samples"] == [pending]
    for i, split in enumerate(("train", "val"), 1):
        approve(store, store.add_image(frame(i), split, split, "manual.png", {}))
    before = store.freeze(False)
    assert before["counts"]["train"] == 1
    path = tmp_path / "versions" / before["id"] / "manifest.json"
    assert all(row["id"] != pending["id"] for row in json.loads(path.read_bytes())["samples"])
    reviewed = approve(store, pending)
    assert store.freeze(False)["counts"]["train"] == 2
    assert store.add_pending(frame(), "新场次", "copy.png", {}) is None
    assert store.sample(pending["id"]) == reviewed
    with pytest.raises(ValueError, match="已存在"):
        store.add_image(frame(), SESSION, "train", "again.png", {})


@pytest.mark.parametrize("split", ["val", "test"])
def test_new_pending_frames_cannot_follow_a_session_into_held_out_data(tmp_path, split):
    store = seg_data.SegData(tmp_path)
    item = store.add_pending(frame(), SESSION, "first.png", {})
    store.move(seg_data._Group(session=SESSION, split=split))
    other = seg_data.SegData(tmp_path)
    with pytest.raises(ValueError, match="同一场次"):
        other.add_pending(frame(1), SESSION, "second.png", {})
    assert other.overview()["samples"] == [{**item, "split": split}]
    assert other.add_pending(frame(), "其他场次", "duplicate.png", {}) is None


def test_pending_obeys_pixel_identity_and_catalogue_limits(tmp_path, monkeypatch):
    store = seg_data.SegData(tmp_path)
    with pytest.raises(ValueError, match="容量上限"):
        seg_data.SegData(tmp_path, max_bytes=1).add_pending(frame(), SESSION, "first.png", {})
    with pytest.raises(ValueError, match="元数据"):
        store.add_pending(frame(), SESSION, "first.png", {"notes": "x" * 32768})
    assert not store.overview()["samples"]
    with ThreadPoolExecutor(max_workers=2) as workers:
        results = list(workers.map(lambda i: store.add_pending(frame(), SESSION, f"{i}.png", {}), range(2)))
    assert results.count(None) == 1 and len(store.overview()["samples"]) == 1
    monkeypatch.setattr(seg_data, "MAX_SAMPLES", 1)
    assert store.add_pending(frame(), SESSION, "duplicate.png", {}) is None
    with pytest.raises(ValueError, match="最多保存"):
        store.add_pending(frame(1), SESSION, "new.png", {})
