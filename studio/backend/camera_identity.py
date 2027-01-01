"""Shared physical camera roles, independent of transient DirectShow indices."""

from __future__ import annotations

import json
import os
import re
import threading
from collections.abc import Callable
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal, TypedDict

import cv2

from .dshow_paths import device_key, video_inputs

_ROLES = {"front": "全局", "wrist": "夹爪"}
_USB = re.compile(r"[0-9a-f]{4}:[0-9a-f]{4}")
_KEY = re.compile(rf"(?:{_USB.pattern}/)?[0-9a-f]{{16}}")


class _CameraDiagnostics(TypedDict):
    identity: str
    expected_model: str
    binding_mode: Literal["manual", "model", "index"]
    configured_model: str
    model_match: bool | None


def _display_model(value: str) -> str:
    """Do not echo malformed environment values to the API or logs."""
    return value.upper() if _USB.fullmatch(value) else ""


def _directshow() -> bool:
    # A fake VideoCapture must never trigger system device enumeration.
    return os.name == "nt" and getattr(cv2.VideoCapture, "__module__", "") == "cv2"


def _check_indices(indices: dict[str, int]) -> None:
    if not isinstance(indices, dict) or not indices or not indices.keys() <= _ROLES.keys():
        raise RuntimeError("请检查摄像头配置")
    if any(type(i) is not int or i < 0 for i in indices.values()):
        raise RuntimeError("摄像头编号无效")
    if len(set(indices.values())) != len(indices):
        raise RuntimeError("请为全局和夹爪设置不同的摄像头编号")


class CameraIdentity:
    """Bind a camera pair from one snapshot. Never infer a replacement from its old slot.

    Only reader threads enumerate devices, before and after opening, and on proven
    duplicate video. A slow COM call must not block telemetry, reset or diagnostics.
    """

    def __init__(
        self,
        path: Path | None = None,
        enumerate_paths: Callable[[], dict[int, str]] | None = None,
        *,
        preferred_usb: dict[str, str] | None = None,
    ) -> None:
        self._path = path
        self._enumerate = enumerate_paths
        self._preferred = {r: v.strip().lower() for r, v in (preferred_usb or {}).items() if v}
        self._remembered_models: dict[str, str] = {}
        self._lock = threading.Lock()
        self._generation = 0
        self._manual = False
        self._indices: dict[str, int] = {}
        self._bindings: dict[str, str] = {}
        self._preview_only = False
        self._invalid = False
        self._load()

    def _load(self) -> None:
        path = self._path
        if path is not None:
            try:
                saved = json.loads(path.read_text(encoding="utf-8"))
                indices, bindings = saved["indices"], saved["bindings"]
                if indices != {}:
                    _check_indices(indices)
                if (
                    saved["version"] != 1 or type(saved["manual"]) is not bool
                    or not isinstance(bindings, dict) or not bindings.keys() <= indices.keys()
                    or not all(_KEY.fullmatch(k) for k in bindings.values())
                    or len(set(bindings.values())) != len(bindings)
                ):
                    raise ValueError
                self._indices, self._bindings, self._manual = indices, bindings, saved["manual"]
                for role, key in bindings.items():
                    model, sep, _ = key.partition("/")
                    if sep and _USB.fullmatch(model):
                        self._remembered_models.setdefault(role, model)
            except FileNotFoundError:
                pass
            except (OSError, ValueError, KeyError, TypeError, RuntimeError):
                # Do not silently rebind switched cameras after a torn/corrupt file.
                self._invalid = True

    def _save(self, indices: dict[str, int], bindings: dict[str, str], manual: bool) -> None:
        if self._path is not None:
            try:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                f = NamedTemporaryFile("w", dir=self._path.parent, delete=False, encoding="utf-8")
                try:
                    with f:
                        json.dump(dict(version=1, indices=indices, bindings=bindings, manual=manual), f)
                    os.replace(f.name, self._path)
                finally:
                    Path(f.name).unlink(missing_ok=True)
            except OSError:
                raise RuntimeError("摄像头绑定未保存，请检查本地数据目录权限") from None
        self._indices, self._bindings, self._manual = indices.copy(), bindings, manual
        self._preview_only = False
        self._invalid = False

    def reset(self, indices: dict[str, int] | None = None, *, manual: bool = True) -> None:
        """Clear physical bindings. Only explicit manual reassignment drops USB model matching."""
        if indices:
            _check_indices(indices)
        with self._lock:
            if manual:
                self._remembered_models.clear()
            else:
                for role, key in self._bindings.items():
                    model, sep, _ = key.partition("/")
                    if sep and _USB.fullmatch(model):
                        self._remembered_models.setdefault(role, model)
            self._save(indices or {}, {}, manual)
            self._generation += 1

    def _model_hint_locked(self, role: str) -> str:
        if self._manual:
            return ""
        return self._preferred.get(role) or self._remembered_models.get(role, "")

    def diagnostics(self, role: str) -> _CameraDiagnostics:
        """Report the cached identity and how this role would bind without a saved key."""
        with self._lock:
            key = self._bindings.get(role, "")
            manual = self._manual
            hint = self._model_hint_locked(role)
            configured = self._preferred.get(role, "")
        model, _, digest = key.rpartition("/")
        configured_model = _display_model(configured)
        return {
            "identity": f"{model.upper()} · {digest[:8]}" if model else digest[:8],
            "expected_model": _display_model(hint),
            "binding_mode": "manual" if manual else ("model" if hint else "index"),
            "configured_model": configured_model,
            "model_match": model.upper() == configured_model if model and configured_model else None,
        }

    def expected_model(self, role: str) -> str:
        return self.diagnostics(role)["expected_model"]

    def label(self, role: str) -> str:
        return self.diagnostics(role)["identity"]

    def _snapshot(self, paths: dict[int, str] | None = None) -> tuple[int, dict[int, str]]:
        with self._lock:
            generation = self._generation
        try:
            # Isolated DirectShow workers enumerate before and after opening.
            # Keep the same binding rules without enumerating in the gateway again.
            if paths is None:
                paths = self._enumerate() if self._enumerate else (video_inputs() if _directshow() else {})
            # Existing adapters/tests can supply opaque tokens or display names.
            keys = {i: s if _KEY.fullmatch(s) else device_key(s) for i, s in paths.items() if s}
            if len(paths) != len(keys) or (not keys and _directshow()):
                raise ValueError
        except Exception:
            raise RuntimeError("暂时无法核对摄像头来源，正在重新识别") from None
        return generation, keys

    def _bind(self, indices: dict[str, int], paths: dict[int, str], *, persist: bool) -> None:
        pending = self._bindings.copy()
        for role, index in indices.items():
            if role in pending:
                continue
            model = self._model_hint_locked(role)
            if model:
                if not _USB.fullmatch(model):
                    raise RuntimeError(f"{_ROLES[role]}摄像头 USB 型号配置无效")
                matches = [key for key in paths.values() if key.startswith(model + "/")]
                if len(matches) != 1:
                    continue  # Never silently substitute the built-in webcam.
                key = matches[0]
            else:
                # Without a model hint a partial real enumeration could bind
                # the laptop camera in the missing camera's old numeric slot.
                if index not in paths or (_directshow() and not set(indices.values()) <= paths.keys()):
                    continue
                if any(paths.get(indices[r]) != k for r, k in self._bindings.items()):
                    continue
                key = paths[index]
            if key in pending.values() or list(paths.values()).count(key) != 1:
                raise RuntimeError("两路摄像头来源冲突，请核对设备")
            pending[role] = key
        if pending != self._bindings:
            if persist:
                self._save(indices, pending, self._manual)
            else:
                # Preserve the shared physical roles across reopen and USB reordering,
                # but never create a binding file from a competition preview.
                self._indices, self._bindings = indices.copy(), pending
                self._preview_only = True

    def resolve(
        self, role: str, indices: dict[str, int], *, paths: dict[int, str] | None = None, persist: bool = True,
    ) -> int:
        _check_indices(indices)
        if role not in indices:
            raise RuntimeError("未配置该摄像头")
        generation, paths = self._snapshot(paths)
        with self._lock:
            # An exclusive vision rehearsal can be the first reader in a child
            # process. Import its bindings before assigning an unbound slot.
            if len(self._bindings) < len(indices) and not self._invalid and not self._preview_only:
                self._load()
            if self._invalid:
                raise RuntimeError("摄像头绑定记录损坏，请在设置中重新绑定双摄")
            if self._generation != generation or (self._indices and self._indices != indices):
                raise RuntimeError("双摄配置已变更，请在「USB 诊断」中点击重新绑定双摄并重新核对设备")
            if not paths and not self._bindings and not _directshow():
                return indices[role]  # No DirectShow on this platform or simulated device.
            if len(self._bindings) < len(indices):
                self._bind(indices, paths, persist=persist)
            expected = self._bindings.get(role)
            matches = [i for i, key in paths.items() if key == expected]
            if len(matches) != 1:
                expected_model = _display_model(self._model_hint_locked(role))
                if expected_model:
                    raise RuntimeError(
                        f"{_ROLES[role]}摄像头未找到唯一匹配的预期型号（{expected_model}），"
                        "若更换了 USB 接口请在「USB 诊断」中点击「重新查找原设备」或重新绑定"
                    )
                raise RuntimeError(
                    f"{_ROLES[role]}摄像头未找到或来源不唯一，若更换了 USB 接口请在「USB 诊断」中点击重新绑定"
                )
            if persist and self._preview_only:
                self._save(indices, self._bindings, self._manual)
            return matches[0]

    def verify(
        self, role: str, indices: dict[str, int], opened_index: int, *, paths: dict[int, str] | None = None,
    ) -> None:
        """Discard a newly opened handle if devices were reordered during negotiation."""
        generation, paths = self._snapshot(paths)
        with self._lock:
            expected = self._bindings.get(role)
            if generation == self._generation and not self._invalid:
                if not paths and not self._bindings and not _directshow() and indices.get(role) == opened_index:
                    return
                if (
                    expected and self._indices == indices and paths.get(opened_index) == expected
                    and list(paths.values()).count(expected) == 1
                ):
                    return
            raise RuntimeError("打开期间摄像头编号已变化，正在重新识别")

    def moved(
        self, role: str, opened_index: int, peer_open_index: int, *, paths: dict[int, str] | None = None,
    ) -> bool:
        """Only reset the changed stream when duplicate frames have an independent cause."""
        try:
            generation, paths = self._snapshot(paths)
        except RuntimeError:
            return False
        peer = "wrist" if role == "front" else "front"
        with self._lock:
            return (
                generation == self._generation and len(self._bindings) == 2 and bool(paths)
                and paths.get(peer_open_index) == self._bindings[peer]
                and paths.get(opened_index) != self._bindings[role]
            )
