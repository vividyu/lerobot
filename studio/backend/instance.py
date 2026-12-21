"""Local Studio gateway handover. The launcher itself only needs the standard library."""

from __future__ import annotations

import errno
import http.client
import json
import os
import socket
import sys
from contextlib import contextmanager
from pathlib import Path

TITLE = "NexArm Industrial Studio"
HOST = "127.0.0.1"


@contextmanager
def gateway_lock(directory: Path, name: str):
    """Never unlink a lock file. Process exit releases the OS lock even after a crash."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f"gateway-{name}.lock").open("a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise
            raise RuntimeError("已有工控台正在启动或运行，已取消重复启动。") from exc
        yield


def _get(conn: http.client.HTTPConnection, path: str):
    conn.request("GET", path)
    response = conn.getresponse()
    raw = response.read(1024 * 1024)
    if response.status == 404:
        return None
    if response.status != 200:
        raise ValueError(f"{path} HTTP {response.status}")
    return json.loads(raw)


def contact_gateway(port: int, pid: int, *, shutdown: bool = False, legacy: bool = False) -> bool:
    """Use one loopback TCP connection for the identity check and optional shutdown."""
    conn = http.client.HTTPConnection(HOST, port, timeout=2 if shutdown else 0.6)
    try:
        conn.connect()
        conn.auto_open = False  # A port reused between GET and POST must never receive the POST.
        identity = _get(conn, "/api/instance")
        if legacy and identity is None:
            schema = _get(conn, "/openapi.json")
            paths = schema.get("paths", {})
            if schema.get("info", {}).get("title") != TITLE or not all(
                method in paths.get(path, {}) for path, method in (
                    ("/api/shutdown", "post"), ("/api/motion/estop", "post"), ("/api/telemetry", "get"),
                )
            ):
                return False
        elif identity != {"app": TITLE, "pid": pid}:
            return False
        if shutdown:
            conn.request("POST", "/api/shutdown")
            response = conn.getresponse()
            return response.status == 200 and json.loads(response.read(4096)).get("status") == "shutting_down"
        return True
    except (OSError, http.client.HTTPException, ValueError, AttributeError):
        return False
    finally:
        conn.close()


def _entrypoint(args: list[str]) -> str | None:
    """Skip interpreter flags, never mistake an argument to another program for the script."""
    argv = iter(args[1:])
    for arg in argv:
        if arg in ("-c", "-m", "-"):
            return None
        if arg == "--":
            return next(argv, None)
        if arg in ("-W", "-X", "--check-hash-based-pycs"):
            next(argv, None)
        elif not arg.startswith("-"):
            return arg
    return None


def previous_gateways(script: Path):
    """Find this checkout's server.py, including older launches without an instance file."""
    import psutil

    for proc in psutil.process_iter(["name"]):
        if not (proc.info["name"] or "").lower().startswith("python"):
            continue
        try:
            entry = _entrypoint(proc.cmdline())
            if not entry or Path(entry).name.lower() != "server.py":
                continue
            path = Path(entry)
            if not path.is_absolute():
                path = Path(proc.cwd()) / path
            if path.resolve() != script:
                continue
        except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
            continue
        try:
            ports = [
                c.laddr.port for c in proc.net_connections(kind="tcp4")
                if c.status == psutil.CONN_LISTEN and c.laddr.ip == HOST
            ]
            if proc.is_running():
                yield proc, ports
        except psutil.NoSuchProcess:
            continue


def retire_previous(script: Path, requested: int, timeout: float = 12.0) -> None:
    import psutil

    gateways = list(previous_gateways(script))
    if requested and not any(requested in ports for _, ports in gateways):
        # Leave the running Studio untouched if a different program owns the requested port.
        with socket.socket() as probe:
            probe.bind((HOST, requested))
            probe.listen(1)
    for proc, ports in gateways:
        if not proc.is_running():
            continue
        if len(ports) > 1:
            raise RuntimeError(f"旧网关 PID {proc.pid} 存在多个监听端口，无法确认身份。")
        if ports:
            print(f"发现旧工控台 PID {proc.pid}，端口 {ports[0]}，正在关闭网关并释放串口。独立主从跟随不会停止。")
            accepted = contact_gateway(ports[0], proc.pid, shutdown=True, legacy=True)
        else:
            accepted = False  # Uvicorn may have closed its listener before serial cleanup.
        try:
            proc.wait(timeout=timeout)
        except psutil.TimeoutExpired as exc:
            detail = "退出超时" if accepted else "未确认身份或未响应关停请求"
            raise RuntimeError(f"旧网关 PID {proc.pid} {detail}，已取消启动，避免重复占用串口。") from exc
        print(f"旧网关 PID {proc.pid} 已退出。")


if __name__ == "__main__":
    # Run discovery in the checked Studio environment, not the user's bootstrap Python.
    import psutil

    try:
        retire_previous(Path(__file__).resolve().with_name("server.py"), int(sys.argv[1]))
    except (OSError, RuntimeError, psutil.Error) as exc:
        sys.exit(f"工控台交接失败（{exc}）")
