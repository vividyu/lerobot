"""Offline segmentation training, registry and launcher contracts. No hardware or model downloads."""

import base64
import io
import json
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient

import nexarm
from studio.backend import seg_train as seg

pytestmark = pytest.mark.base

_VERSION = "a" * 32
_PARAMS = {
    "version": _VERSION,
    "imgsz": 128,
    "epochs": 1,
    "device": "cpu",
    "batch": 2,
    "weight": seg._SCRATCH,
}
_GRAPH = b"test graph"


@pytest.fixture
def store(tmp_path):
    root = tmp_path / "local"
    folder = root / "versions" / _VERSION
    folder.mkdir(parents=True)
    samples = []
    for split in ("train", "val", "test"):
        key = uuid4().hex
        file = key + ".png"
        image, label = split.encode(), b"0 0 0 0 1 1 1\n"
        for kind, name, raw in (("images", file, image), ("labels", key + ".txt", label)):
            path = folder / kind / split
            path.mkdir(parents=True)
            (path / name).write_bytes(raw)
        samples.append(
            {
                "id": key,
                "file": file,
                "reviewed": True,
                "session": split,
                "split": split,
                "sha256": seg._digest(image),
                "label_sha256": seg._digest(label),
            }
        )
    seg._write(
        folder / "manifest.json",
        {
            "id": _VERSION,
            "single_class": False,
            "samples": samples,
            "counts": {"train": 1, "val": 1, "test": 1},
        },
    )
    (folder / "data.yaml").write_text("download: never-run-this", encoding="utf8")
    result = seg.SegTrain(root)
    result._environment = {"devices": ["cpu"], "expires": float("inf"), "reason": ""}
    return result


@pytest.fixture
def api(store):
    app = FastAPI()
    app.include_router(seg.router(store))
    with TestClient(app, base_url="http://testserver/api/seg/") as client:
        yield client


@pytest.fixture
def ort(monkeypatch):
    def tensor(shape):
        return SimpleNamespace(shape=shape, type="tensor(float)")

    metadata = {"task": "segment", "names": "{0: 'green', 1: 'red', 2: 'brown'}", "end2end": "False"}
    session = SimpleNamespace(
        get_inputs=lambda: [tensor([1, 3, 128, 128])],
        get_outputs=lambda: [tensor([1, 39, 336]), tensor([1, 32, 32, 32])],
        get_modelmeta=lambda: SimpleNamespace(custom_metadata_map=metadata),
    )

    def load(raw, sess_options, providers):
        assert raw == _GRAPH and providers == ["CPUExecutionProvider"]
        return session

    monkeypatch.setitem(
        sys.modules, "onnxruntime", SimpleNamespace(SessionOptions=SimpleNamespace, InferenceSession=load)
    )
    return session


def _model(test=0.6):
    metrics = dict.fromkeys(seg._METRICS, 0.8)
    if test is not None:
        metrics.update({"test_" + key: test for key in seg._METRICS})
    return {
        "format": seg._FORMAT,
        "id": uuid4().hex,
        "version": _VERSION,
        "single_class": False,
        "classes": ["green", "red", "brown"],
        "imgsz": 128,
        "metrics": metrics,
        "counts": {"train": 1, "val": 1, "test": int(test is not None)},
        "dataset_sha256": "b" * 64,
        "onnx_sha256": seg._digest(_GRAPH),
        "best_sha256": seg._digest(b"best"),
        "training": {"weight": seg._SCRATCH},
        "environment": {"torch": "2.11"},
    }


def _archive(model, extra=None):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr("manifest.json", json.dumps(model))
        archive.writestr("model.onnx", _GRAPH)
        if extra:
            archive.writestr(extra, "untrusted")
    return buf.getvalue()


def _body(raw):
    return {"data": base64.b64encode(raw).decode()}


def test_frozen_samples_only_and_tamper_detection(store, tmp_path):
    version = store.root / "versions" / _VERSION
    (version / "labels/train.cache").write_bytes(b"not a cache")
    (version / "images/train/extra.jpg").write_bytes(b"not reviewed")
    folder = Path(store.command(_PARAMS)[-1])
    run = seg._read(folder / "run.json")
    manifest, config = seg._stage(version, tmp_path / "stage", run)
    data = yaml.safe_load(config.read_bytes())
    assert data["names"] == ["green", "red", "brown"] and "download" not in data
    assert not (config.parent / "labels/train.cache").exists()
    assert len(list((config.parent / "images/train").iterdir())) == 1
    first = manifest["samples"][0]
    (version / "images/train" / first["file"]).write_bytes(b"replaced")
    with pytest.raises(ValueError, match="冻结"):
        seg._stage(version, tmp_path / "other", run)
    seg._write(version / "manifest.json", {})
    with pytest.raises(ValueError, match="清单"):
        seg._stage(version, tmp_path / "third", run)


@pytest.mark.parametrize(
    "changes",
    [
        {"weight": "https://remote.example/a.pt"},
        {"weight": "../a.pt"},
        {"version": ".."},
        {"batch": True},
        {"epochs": 0},
        {"imgsz": 65},
        {"device": "0,1"},
    ],
)
def test_invalid_job_cannot_reserve_worker(store, changes):
    with pytest.raises(ValueError):
        store.command(_PARAMS | changes)
    assert not store.status()["runs"]


def test_job_lifecycle_and_no_automatic_switch(store, api, ort):
    cmd = store.command(_PARAMS)
    assert "-I" in cmd and cmd[-2].endswith("seg_train.py")
    with pytest.raises(ValueError, match="已有"):
        store.command(_PARAMS)
    assert api.post("activate", json={"model_id": "opencv"}).status_code == 422
    folder = Path(cmd[-1])
    run = seg._read(folder / "run.json")
    run["history"] = [{"epoch": 1, "loss": 1.5, "map": 0.8, "map50": 0.9}]
    seg._write(folder / "run.json", run)
    assert api.get("status").json()["runs"][0]["history"] == run["history"]
    result = folder / "result"
    result.mkdir()
    seg._write(
        result / "manifest.json", _model() | {"id": run["id"], "dataset_sha256": run["dataset_sha256"]}
    )
    (result / "best.pt").write_bytes(b"best")
    (result / "model.onnx").write_bytes(_GRAPH)
    store.finish(0, False)
    status = api.get("status").json()
    assert status["runs"][0]["status"] == "completed" and status["active"] == "opencv"
    model_id = status["models"][0]["id"]
    assert store.model_path(model_id).with_name("best.pt").is_file()
    response = api.get(f"models/{model_id}/export")
    assert response.status_code == 200
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        assert sorted(archive.namelist()) == ["manifest.json", "model.onnx"]
    imported = api.post("models/import", json=_body(response.content)).json()
    assert imported["id"] != model_id and imported["verified"] and imported["imported"]
    assert not store.model_path(imported["id"]).with_name("best.pt").exists()
    for selected, previous in (
        (model_id, "opencv"),
        (imported["id"], model_id),
        (model_id, imported["id"]),
        ("opencv", model_id),
    ):
        assert api.post("activate", json={"model_id": selected}).status_code == 200
        assert api.get("status").json()["previous"] == previous
        assert seg.SegTrain(store.root).active() == selected
    store.model_path(model_id).write_bytes(b"changed")
    assert api.post("activate", json={"model_id": model_id}).status_code == 422
    assert store.active() == "opencv"


def test_worker_preserves_four_class_ids_and_rejects_invalid_label(store, tmp_path):
    version = store.root / "versions" / _VERSION
    manifest = seg._read(version / "manifest.json")
    manifest["classes"] = ["green", "red", "brown", "obstacle"]
    for row in manifest["samples"]:
        path = version / "labels" / row["split"] / (row["id"] + ".txt")
        labels = path.read_bytes() + b"3 0 0 0 0.5 1 0.5\\n"
        path.write_bytes(labels)
        row["label_sha256"] = seg._digest(labels)
    seg._write(version / "manifest.json", manifest)
    folder = Path(store.command(_PARAMS)[-1])
    run = seg._read(folder / "run.json")
    _, config = seg._stage(version, tmp_path / "stage", run)
    assert yaml.safe_load(config.read_bytes())["names"] == manifest["classes"]
    manifest["classes"] = list(seg.COLORS)
    seg._write(version / "manifest.json", manifest)
    run["dataset_sha256"] = seg._digest((version / "manifest.json").read_bytes())
    with pytest.raises(ValueError, match="类别编号"):
        seg._stage(version, tmp_path / "wrong", run)


def test_worker_cannot_publish_a_three_class_model_for_a_four_class_snapshot(store, ort):
    version = store.root / "versions" / _VERSION / "manifest.json"
    seg._write(version, seg._read(version) | {"classes": list(seg.CLASSES)})
    folder = Path(store.command(_PARAMS)[-1])
    run = seg._read(folder / "run.json")
    result = folder / "result"
    result.mkdir()
    seg._write(
        result / "manifest.json", _model() | {"id": run["id"], "dataset_sha256": run["dataset_sha256"]}
    )
    (result / "best.pt").write_bytes(b"best")
    (result / "model.onnx").write_bytes(_GRAPH)
    store.finish(0, False)
    status = store.status()
    assert status["runs"][0]["status"] == "failed"
    assert not status["models"] and status["active"] == "opencv"


@pytest.mark.parametrize("names", [["stone"], ["green", "red", "brown", "obstacle"]])
def test_onnx_registry_preserves_names_and_verifies_channels(api, store, ort, names):
    model = _model() | {"classes": names, "single_class": len(names) == 1}
    assert api.post("models/import", json=_body(_archive(model))).status_code == 422
    ort.get_modelmeta().custom_metadata_map["names"] = str(dict(enumerate(names)))
    assert api.post("models/import", json=_body(_archive(model))).status_code == 422
    outputs = ort.get_outputs()
    outputs[0].shape[1] = 36 + len(names)
    ort.get_outputs = lambda: outputs
    for wrong in ({"single_class": not model["single_class"]}, {"classes": ["obstacle", *seg.COLORS]}):
        assert api.post("models/import", json=_body(_archive(model | wrong))).status_code == 422
    model_id = api.post("models/import", json=_body(_archive(model))).json()["id"]
    assert api.post("activate", json={"model_id": model_id}).status_code == 200
    assert api.get("status").json()["models"][0]["classes"] == names
    exported = api.get(f"models/{model_id}/export").content
    assert store.import_model(exported)["classes"] == names


def test_stopped_failed_interrupted_and_missing_results_are_never_published(store):
    for rc, stopped, state in ((0, True, "stopped"), (1, False, "failed"), (0, False, "failed")):
        store.command(_PARAMS)
        store.finish(rc, stopped)
        assert store.status()["runs"][0]["status"] == state
    store.command(_PARAMS)
    offline = seg.SegTrain(store.root, store.root / "no-python")
    status = offline.status()
    assert not status["available"] and not status["models"]
    assert status["runs"][0]["status"] == "failed"


@pytest.mark.parametrize("test", [None, 0.0])
def test_unproven_model_can_be_reviewed_but_not_activated(store, ort, test):
    model = store.import_model(_archive(_model(test)))
    assert store.model_path(model["id"]).is_file()
    with pytest.raises(ValueError, match="独立测试集"):
        store.activate(model["id"])


def test_incompatible_or_untrusted_package_rejection(api, store, ort):
    for extra in ("best.pt", "../outside", "weights/a.pt"):
        assert api.post("models/import", json=_body(_archive(_model(), extra))).status_code == 422
    for fields in ({"classes": ["stone"]}, {"onnx_sha256": "0" * 64}, {"metrics": {}}, {"imgsz": 160}):
        assert api.post("models/import", json=_body(_archive(_model() | fields))).status_code == 422
    ort.get_modelmeta().custom_metadata_map["end2end"] = "True"
    assert api.post("models/import", json=_body(_archive(_model()))).status_code == 422
    assert api.post("models/import", json={"data": "invalid"}).status_code == 422
    assert not store.status()["models"]


def test_weight_upload_requires_local_approval_and_never_overwrites(store, api, monkeypatch):
    raw = b"local-only"
    payload = _body(raw) | {"name": "yolo26n-seg.pt"}
    monkeypatch.delenv("NEXARM_SEG_PT_SHA256", raising=False)
    assert api.post("weights/import", json=payload).status_code == 422
    monkeypatch.setenv("NEXARM_SEG_PT_SHA256", seg._digest(raw) + "," + seg._digest(b"changed"))
    for name in ("../a.pt", "NUL.pt", "a.pkl"):
        assert api.post("weights/import", json=payload | {"name": name}).status_code == 422
    assert api.post("weights/import", json=payload).status_code == 200
    assert api.post("weights/import", json=payload | _body(b"changed")).status_code == 422
    folder = Path(store.command(_PARAMS | {"weight": payload["name"]})[-1])
    assert seg._read(folder / "run.json")["weight_sha256"] == seg._digest(raw)
    assert (store.root / "weights" / payload["name"]).read_bytes() == raw


@pytest.mark.parametrize("install,custom", [(False, False), (True, False), (False, True), (True, True)])
def test_vision_launcher_keeps_training_separate(monkeypatch, tmp_path, install, custom):
    probe = nexarm.EnvProbeResult(python_exe=tmp_path / "studio-python", env_name="nexarm", ok=True)
    monkeypatch.setattr(nexarm, "OUTPUTS_DIR", tmp_path)
    monkeypatch.setattr(nexarm, "find_conda_exe", lambda: None)
    monkeypatch.setattr(nexarm, "resolve_target_env", lambda **kwargs: probe)
    monkeypatch.delenv("NEXARM_SEG_PYTHON", raising=False)
    if custom:
        alternate = tmp_path / "my-python"
        alternate.touch()
        monkeypatch.setenv("NEXARM_SEG_PYTHON", str(alternate))
    calls = []

    def execute(cmd, **kwargs):
        calls.append(cmd)
        if cmd[-1] == "--probe":
            return SimpleNamespace(stdout=json.dumps({"gpus": [], "ultralytics": "8.4.258", "torch": "2.11"}))
        return SimpleNamespace(stdout="1.24.4")

    monkeypatch.setattr(nexarm.subprocess, "run", execute)
    assert nexarm.main(["--setup-vision" if install else "--check-vision"]) == 0
    assert calls[-1][0] == str(nexarm.vision_training_python())
    assert calls[-2][0] == str(probe.python_exe)
    assert sum("venv" in cmd for cmd in calls) == int(install and not custom)
    if install:
        assert "onnxruntime==1.24.4" in calls[-4] and calls[-4][0] == str(probe.python_exe)
        assert calls[-3][-1].endswith("requirements-seg-train.txt") and calls[-3][0] == calls[-1][0]
    else:
        assert len(calls) == 2


def test_status_probes_once_and_job_waits_for_same_result(store, monkeypatch):
    store._environment = None
    monkeypatch.setitem(
        sys.modules, "onnxruntime", SimpleNamespace(get_available_providers=lambda: ["CPUExecutionProvider"])
    )
    release = seg.threading.Event()
    commands = []

    def probe(cmd, **kwargs):
        commands.append(cmd)
        release.wait(1)
        return SimpleNamespace(stdout=json.dumps({"ultralytics": "8.4.258", "gpus": ["GPU A", "GPU B"]}))

    monkeypatch.setattr(seg.subprocess, "run", probe)
    try:
        assert store.status()["checking"]
        assert store.status()["checking"]
    finally:
        release.set()
    store.command(_PARAMS)
    assert store.status()["devices"] == ["cpu", "0", "1"]
    assert len(commands) == 1 and commands[0][-1] == "--probe"


@pytest.mark.parametrize("problem", ["unreviewed", "leakage"])
def test_training_excludes_unreviewed_or_leaky_sessions(store, tmp_path, problem):
    folder = store.root / "versions" / _VERSION
    manifest = seg._read(folder / "manifest.json")
    if problem == "leakage":
        manifest["samples"][0]["session"] = "test"
    else:
        manifest["samples"][0]["reviewed"] = False
    seg._write(folder / "manifest.json", manifest)
    run = seg._read(Path(store.command(_PARAMS)[-1]) / "run.json")
    with pytest.raises(ValueError):
        seg._stage(folder, tmp_path / "stage", run)
