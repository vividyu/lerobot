"""In-process gateway lifecycle diagnostics. No devices or network listeners."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import WebSocketDisconnect
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "studio")]

from backend.server import create_app  # noqa: E402


def test_gateway_reports_telemetry_exit_without_secrets(caplog: pytest.LogCaptureFixture) -> None:
    app = create_app(auto_connect_on_startup=False, exit_on_window_close=True, audit_log_path=None)
    with TestClient(app):
        endpoint = next(route.endpoint for route in app.routes if getattr(route, "path", "") == "/ws/telemetry")
        ws = SimpleNamespace(accept=AsyncMock(), headers={}, query_params={}, send_json=AsyncMock())
        ws.send_json.side_effect = RuntimeError("private-pulse-token")
        asyncio.run(endpoint(ws, page_id=None))
        assert "遥测 WebSocket 中断 · RuntimeError" in caplog.text
        ws.send_json.side_effect = WebSocketDisconnect(1006, reason="private-page-id")
        asyncio.run(endpoint(ws, page_id=None))
        assert "取消自动退出计时" in caplog.text
        assert "WebSocket 断开码 1006" in caplog.text
        assert app.state.shutdown_flag.wait(4)
        assert caplog.text.count("自动退出 · 最后一路遥测连接") == 1
        assert "private-" not in caplog.text


def test_explicit_shutdown_is_distinguishable(caplog: pytest.LogCaptureFixture) -> None:
    app = create_app(auto_connect_on_startup=False, exit_on_window_close=True, audit_log_path=None)
    with TestClient(app) as client:
        assert client.post("/api/shutdown").status_code == 200
        assert "收到显式退出请求 · POST /api/shutdown" in caplog.text
        assert "自动退出" not in caplog.text
