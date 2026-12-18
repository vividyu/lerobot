"""This installation's confirmed leader address, independent of serial port names."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from .follower_v1 import parse_mac


def read_pairing(path: Path) -> str:
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(saved, dict) or not isinstance(saved.get("mac"), str):
            raise ValueError
        return parse_mac(saved["mac"]).hex(":").upper()
    except FileNotFoundError:
        return ""
    except (ValueError, OSError) as exc:
        raise RuntimeError("无法读取已保存的主臂地址，请重新核对并保存") from exc


def write_pairing(path: Path, value: str) -> str:
    mac = parse_mac(value).hex(":").upper()
    path.parent.mkdir(parents=True, exist_ok=True)
    file = NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8")
    temp = Path(file.name)
    try:
        with file:
            json.dump({"mac": mac}, file)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    return mac
