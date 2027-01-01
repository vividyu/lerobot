"""Synthetic DirectShow snapshots. No host enumeration, serial or capture handles."""

import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from studio.backend import camera_identity as camera
from studio.backend.dshow_paths import device_key

pytestmark = pytest.mark.base
PAIR = {"front": 2, "wrist": 0}
MODELS = {"front": "2bdf:029a", "wrist": "32E6:9005"}
FRONT = r"@device:pnp:\\?\USB#VID_2BDF&PID_029A&MI_00#camera_serial_private"
WRIST = r"@device:pnp:\\?\USB#VID_32E6&PID_9005&MI_00#powered_hub_1"
BUILTIN = r"@device:pnp:\\?\USB#VID_3277&PID_0096&MI_00#builtin"


@pytest.fixture(autouse=True)
def no_host(monkeypatch):
    monkeypatch.setattr(camera, "video_inputs", lambda: pytest.fail("unexpected device enumeration"))
    monkeypatch.setattr(camera, "_directshow", lambda: True)


def test_complete_pair_is_bound_together_and_survives_renumber_and_restart(tmp_path):
    file = tmp_path / "usb" / "bindings.json"
    paths = {0: WRIST, 1: BUILTIN, 2: FRONT}
    roles = camera.CameraIdentity(file, lambda: paths.copy())
    assert roles.resolve("front", PAIR) == 2
    assert roles.label("front").startswith("2BDF:029A")
    assert roles.label("wrist").startswith("32E6:9005")
    saved = file.read_text()
    assert "camera_serial_private" not in saved and "powered_hub" not in saved
    paths = {0: device_key(FRONT.upper()), 1: device_key(WRIST), 2: device_key(BUILTIN)}
    restored = camera.CameraIdentity(file, lambda: paths.copy())
    assert restored.resolve("wrist", PAIR) == 1
    assert restored.resolve("front", PAIR) == 0
    restored.verify("front", PAIR, 0)
    assert file.read_text() == saved


def test_expected_model_avoids_builtin_during_powered_hub_loss_and_first_open(tmp_path):
    path = tmp_path / "usb.json"
    devices = {0: BUILTIN, 1: FRONT}
    roles = camera.CameraIdentity(path, lambda: devices.copy(), preferred_usb=MODELS)
    assert roles.resolve("front", PAIR) == 1
    with pytest.raises(RuntimeError, match="夹爪"):
        roles.resolve("wrist", PAIR)
    assert not roles.label("wrist")
    devices = {0: FRONT, 1: BUILTIN, 2: WRIST}
    assert roles.resolve("wrist", PAIR) == 2
    assert roles.resolve("front", PAIR) == 0
    devices = {0: BUILTIN, 1: FRONT, 2: WRIST + "_different_device"}
    with pytest.raises(RuntimeError, match="夹爪"):
        roles.resolve("wrist", PAIR)
    assert roles.resolve("front", PAIR) == 1
    devices[3] = WRIST
    assert roles.resolve("wrist", PAIR) == 3


def test_partial_enumeration_no_hints_or_only_internal_cannot_bootstrap():
    devices = {0: BUILTIN}
    roles = camera.CameraIdentity(enumerate_paths=lambda: devices.copy())
    with pytest.raises(RuntimeError):
        roles.resolve("wrist", PAIR)
    assert not roles.label("wrist")
    devices = {0: WRIST, 2: FRONT}
    assert roles.resolve("wrist", PAIR) == 0


def test_same_model_is_not_interchangeable_and_same_physical_input_rejected():
    devices = {0: WRIST, 2: WRIST}
    roles = camera.CameraIdentity(enumerate_paths=lambda: devices.copy())
    with pytest.raises(RuntimeError, match="来源冲突"):
        roles.resolve("front", PAIR)
    with pytest.raises(RuntimeError, match="不同"):
        roles.resolve("front", {"front": 2, "wrist": 2})
    devices[2] = WRIST + "b"
    assert roles.resolve("front", PAIR) == 2
    assert roles.label("front") != roles.label("wrist")
    devices[0], devices[2] = devices[2], devices[0]
    assert roles.resolve("wrist", PAIR) == 2
    assert roles.resolve("front", PAIR) == 0


def test_reorder_during_open_and_proven_duplicate_check():
    devices = {0: WRIST, 2: FRONT}
    roles = camera.CameraIdentity(enumerate_paths=lambda: devices.copy())
    before = roles.resolve("front", PAIR)
    devices = {0: WRIST, 1: FRONT, 2: BUILTIN}
    with pytest.raises(RuntimeError, match="编号已变化"):
        roles.verify("front", PAIR, before)
    assert roles.moved("front", before, 0)
    assert not roles.moved("wrist", 0, before)
    assert not roles.moved("front", 1, 0)
    devices.clear()
    assert not roles.moved("wrist", 0, before)
    with pytest.raises(RuntimeError):
        roles.resolve("wrist", PAIR)


def test_persistent_manual_rebind_respects_configuration_and_does_not_restore_old_models(tmp_path):
    file = tmp_path / "identity.json"
    devices = {0: FRONT, 2: WRIST}
    roles = camera.CameraIdentity(file, lambda: devices.copy(), preferred_usb=MODELS)
    assert roles.resolve("wrist", PAIR) == 2
    roles.reset(PAIR)
    assert not roles.label("front")
    with pytest.raises(RuntimeError):
        roles.verify("wrist", PAIR, 2)
    assert not roles.label("front")
    reloaded = camera.CameraIdentity(file, lambda: devices.copy(), preferred_usb=MODELS)
    assert reloaded.resolve("wrist", PAIR) == 0
    assert reloaded.resolve("front", PAIR) == 2
    with pytest.raises(RuntimeError):
        reloaded.resolve("front", {"front": 1, "wrist": 0})


def test_diagnostics_distinguish_manual_override_from_configured_model(tmp_path: Path) -> None:
    path = tmp_path / "identity.json"
    roles = camera.CameraIdentity(path, preferred_usb=MODELS)
    assert roles.diagnostics("front") == {
        "identity": "", "expected_model": "2BDF:029A", "binding_mode": "model",
        "configured_model": "2BDF:029A", "model_match": None,
    }
    assert not path.exists()
    roles.reset(PAIR, manual=True)
    saved = path.read_bytes()
    assert roles.diagnostics("front")["binding_mode"] == "manual"
    assert roles.diagnostics("front")["model_match"] is None
    assert roles.resolve("front", PAIR, paths={0: WRIST, 2: BUILTIN}, persist=False) == 2
    front = roles.diagnostics("front")
    assert front == {
        "identity": "3277:0096 · " + device_key(BUILTIN).split("/")[1][:8],
        "expected_model": "", "binding_mode": "manual",
        "configured_model": "2BDF:029A", "model_match": False,
    }
    assert front["identity"] == roles.label("front")
    assert front["expected_model"] == roles.expected_model("front")
    assert roles.diagnostics("wrist")["model_match"] is True
    assert path.read_bytes() == saved
    roles.reset(PAIR, manual=False)
    assert roles.diagnostics("front")["binding_mode"] == "model"
    assert roles.resolve("front", PAIR, paths={0: WRIST, 1: FRONT, 2: BUILTIN}) == 1
    assert roles.diagnostics("front")["model_match"] is True


def test_diagnostics_distinguish_remembered_models_and_index_fallback(tmp_path: Path) -> None:
    path = tmp_path / "identity.json"
    roles = camera.CameraIdentity(path)
    assert roles.diagnostics("front")["binding_mode"] == "index"
    assert roles.resolve("front", PAIR, paths={0: "a" * 16, 2: FRONT}) == 2
    restored = camera.CameraIdentity(path, preferred_usb={"wrist": MODELS["wrist"]})
    front = restored.diagnostics("front")
    assert front["binding_mode"] == "model" and front["expected_model"] == "2BDF:029A"
    assert front["configured_model"] == "" and front["model_match"] is None
    wrist = restored.diagnostics("wrist")
    assert wrist["identity"] == "aaaaaaaa" and wrist["configured_model"] == "32E6:9005"
    assert wrist["model_match"] is None


def test_invalid_model_not_exposed_and_not_used_as_index_fallback(tmp_path: Path) -> None:
    path = tmp_path / "identity.json"
    roles = camera.CameraIdentity(path, preferred_usb={"front": FRONT})
    info = roles.diagnostics("front")
    assert info["configured_model"] == info["expected_model"] == roles.expected_model("front") == ""
    assert info["binding_mode"] == "model" and info["model_match"] is None
    with pytest.raises(RuntimeError, match="配置无效"):
        roles.resolve("front", PAIR, paths={0: WRIST, 2: FRONT})
    assert not path.exists()


def test_reset_and_diagnostics_never_wait_on_native_enumeration():
    started = threading.Event()
    resume = threading.Event()

    def blocked():
        started.set()
        assert resume.wait(4)
        return {0: WRIST, 2: FRONT}

    roles = camera.CameraIdentity(enumerate_paths=blocked)
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = pool.submit(roles.resolve, "front", PAIR)
        try:
            assert started.wait(2)
            pool.submit(roles.reset).result(1)
            assert pool.submit(roles.label, "front").result(1) == ""
            assert pool.submit(roles.diagnostics, "front").result(1)["binding_mode"] == "manual"
        finally:
            resume.set()
        with pytest.raises(RuntimeError, match="配置已变更"):
            pending.result(2)


def test_damaged_record_is_not_silently_replaced_by_current_indices(tmp_path):
    file = tmp_path / "broken.json"
    file.write_text('{"bindings":{}}')
    roles = camera.CameraIdentity(file, lambda: {0: FRONT, 2: WRIST})
    with pytest.raises(RuntimeError, match="记录损坏"):
        roles.resolve("front", PAIR)
    roles.reset()
    assert roles.resolve("front", PAIR) == 2


def test_windows_enumeration_failure_and_fallback_are_distinct(monkeypatch):
    roles = camera.CameraIdentity(enumerate_paths=lambda: {})
    with pytest.raises(RuntimeError, match="核对"):
        roles.resolve("wrist", PAIR)
    monkeypatch.setattr(camera, "_directshow", lambda: False)
    assert roles.resolve("wrist", PAIR) == 0
    roles.verify("wrist", PAIR, 0)
    roles = camera.CameraIdentity()
    assert roles.resolve("front", PAIR) == 2


def test_error_does_not_expose_driver_serial():
    def failed():
        raise OSError(FRONT)

    roles = camera.CameraIdentity(enumerate_paths=failed)
    with pytest.raises(RuntimeError, match="核对") as exc:
        roles.resolve("front", PAIR)
    assert "camera_serial_private" not in str(exc.value)
