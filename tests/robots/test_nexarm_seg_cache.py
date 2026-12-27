"""CPU-only session warm-up, cache isolation and invalidation, using a fake ONNX ABI."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from studio.backend import seg_runtime, seg_train
from tests.robots.test_nexarm_seg_train import (
    _GRAPH,
    _archive,
    _model,
    ort as fake_ort,  # noqa: F401
    store as model_store,  # noqa: F401
)

pytestmark = pytest.mark.base
FRAME = np.full((480, 640, 3), 86, np.uint8)


@pytest.fixture
def runtime(model_store, fake_ort, monkeypatch):  # noqa: F811
    sessions, events = [], []

    def load(raw, sess_options, providers):
        assert raw == _GRAPH and providers == ["CPUExecutionProvider"]
        index = len(sessions)

        def run(_, feed):
            assert feed["frame"].shape == (1, 3, 128, 128)
            events.append(index)
            return [np.zeros((1, 39, 336), np.float32), np.zeros((1, 32, 32, 32), np.float32)]

        session = SimpleNamespace(
            run=run,
            get_inputs=lambda: [SimpleNamespace(**vars(fake_ort.get_inputs()[0]), name="frame")],
            get_outputs=fake_ort.get_outputs,
            get_modelmeta=fake_ort.get_modelmeta,
        )
        sessions.append(session)
        return session

    monkeypatch.setattr(sys.modules["onnxruntime"], "InferenceSession", load)
    live = model_store.import_model(_archive(_model()))["id"]
    candidate = model_store.import_model(_archive(_model(test=None)))["id"]
    sessions.clear()
    return model_store, seg_runtime.Segmenter(model_store), live, candidate, sessions, events


def test_activate_warms_exactly_once_and_review_cannot_evict_live(runtime, monkeypatch):
    store, engine, live, candidate, sessions, events = runtime
    reads, hashes = [], []
    read, digest = Path.read_bytes, seg_train._digest

    def counted(path):
        if path.name == "model.onnx":
            reads.append(path.parent.name)
        return read(path)

    def checked(data):
        hashes.append(len(data))
        return digest(data)

    monkeypatch.setattr(Path, "read_bytes", counted)
    monkeypatch.setattr(seg_train, "_digest", checked)
    app = FastAPI()
    app.include_router(seg_train.router(store, engine.prepare_loaded))
    with TestClient(app) as client:
        assert client.post("/api/seg/activate", json={"model_id": live}).status_code == 200
        assert events == [0]
        for _ in range(3):
            engine.prepare_active()
            assert engine.predict(FRAME, live) == []
        assert reads == [live] and hashes == [len(_GRAPH)]
        assert engine.suggest(FRAME, candidate) == []
        assert engine.suggest(FRAME, candidate) == []
        assert engine.predict(FRAME, live) == []
        assert events == [0, 0, 0, 0, 1, 1, 0]
        assert len(sessions) == 2
        assert reads == [live, candidate] and hashes == [len(_GRAPH)] * 2
        assert engine.active() == live


def test_warmup_failure_does_not_replace_selection(runtime, monkeypatch):
    store, engine, live, _, _, _ = runtime
    store.activate(live, engine.prepare_loaded)
    previous = engine._live
    second = store.import_model(_archive(_model()))["id"]
    assert second != live
    ort = sys.modules["onnxruntime"]
    original = ort.InferenceSession

    def fail(*args):
        raise RuntimeError("CPU provider unavailable")

    def broken_session(*args, **kwargs):
        session = original(*args, **kwargs)
        session.run = fail
        return session

    monkeypatch.setattr(ort, "InferenceSession", broken_session)
    app = FastAPI()
    app.include_router(seg_train.router(store, engine.prepare_loaded))
    with TestClient(app) as client:
        response = client.post("/api/seg/activate", json={"model_id": second})
        assert response.status_code == 422
        assert "推理失败" in response.json()["detail"]
    assert store.active() == live
    assert engine._live is previous
    assert engine.predict(FRAME, live) == []


def test_restart_warms_persisted_selection_before_grabbing_and_rejects_file_change(runtime):
    store, engine, live, _, sessions, events = runtime
    engine.prepare_active()
    assert not sessions
    store.activate(live)
    engine.prepare_active()
    assert events == [1]
    assert engine.predict(FRAME, live) == []
    path = store.root / "models" / live / "model.onnx"
    path.write_bytes(b"changed bytes")
    with pytest.raises(ValueError, match="变化"):
        engine.predict(FRAME, live)
    with pytest.raises(ValueError, match="校验失败"):
        engine.prepare_active()
    assert events == [1, 1]


def test_inference_result_discarded_when_model_manifest_changes_in_flight(runtime):
    store, engine, live, _, sessions, _ = runtime
    store.activate(live, engine.prepare_loaded)
    run = sessions[0].run

    def swap(*args):
        result = run(*args)
        path = store.root / "models" / live / "manifest.json"
        path.write_bytes(path.read_bytes() + b" ")
        return result

    sessions[0].run = swap
    with pytest.raises(ValueError, match="丢弃结果"):
        engine.predict(FRAME, live)
