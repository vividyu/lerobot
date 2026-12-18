#!/usr/bin/env python3
"""兼容原 nexarm_gui.py 启动方式。比赛版以 V1 Studio 统一管理从臂。"""

import nexarm as core


def launch_gui(env_probe: core.EnvProbeResult) -> int:
    """保留旧调用方的入口，直接启动 V1 Studio。"""
    return core.launch_studio(env_probe)


if __name__ == "__main__":
    raise SystemExit(core.main())
