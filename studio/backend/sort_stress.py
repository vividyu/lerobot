"""One cancellable, isolated printed-board simulation job. No serial, camera or training API."""

from __future__ import annotations

import threading
import time
from copy import deepcopy
from uuid import uuid4

from fastapi import HTTPException

from . import photo_planner
from .table_sim import _Clock

SCENARIOS = ("normal", "shadow", "shift", "near", "combined")


def statistics(rows: list[dict]) -> dict:
    """All finished rounds count, including an initial recognition failure."""
    totals = {
        key: sum(row[key] for row in rows)
        for key in ("passed", "recognized", "first_ok", "attempts", "retries", "unavailable")
    }
    return dict(
        **totals,
        rounds=len(rows),
        stones=3 * len(rows),
        assistance=len(rows) - totals["passed"],
        mean_ms=round(sum(row["ms"] for row in rows) / max(1, len(rows)), 1),
    )


class StressJob:
    """Workers get a private copy of a draft and only synthetic camera/servo objects."""

    def __init__(self):
        """No worker or materialised survey until a batch is requested."""
        self.lock = threading.RLock()
        self.config = None
        self.worker = None
        self.cancel = _Clock()
        self.status: dict = {}

    def running(self) -> bool:
        """Return whether a batch is still consuming planning resources."""
        with self.lock:
            return self.status.get("phase") == "running"

    def stop(self):
        """Cancel an active run without synthesizing results for the remaining rounds."""
        with self.lock:
            self.cancel.set()

    def current(self) -> dict:
        """Let a refreshed browser recover the active batch and its input snapshot."""
        with self.lock:
            if not self.running():
                return {"job": None}
            return {"job": self.get(self.status["id"]), "config": deepcopy(self.config)}

    def get(self, job_id: str, *, stop: bool = False) -> dict:
        """Return an atomic summary, rejecting stops for older runs."""
        with self.lock:
            if self.status.get("id") != job_id:
                raise HTTPException(404, "压力测试不存在或已被新一批替换。")
            if stop and self.running():
                self.stop()
                self.status["message"] = "正在停止，未完成的模拟轮次不计入结果。"
            rows = list(self.status["results"])
            groups = {
                kind: statistics([r for r in rows if r["scenario"] == kind])
                for kind in sorted({r["scenario"] for r in rows})
            }
            elapsed = self.status.get("elapsed_ms", round((time.monotonic() - self.started) * 1000))
            return {
                **self.status,
                "elapsed_ms": elapsed,
                "done": len(rows),
                "stats": statistics(rows),
                "groups": groups,
                "results": rows,
            }

    def start(self, config: dict, mode: str, scenario: str, seed: int, rounds: int) -> dict:
        """Run the requested scenario using only a snapshot of the draft."""
        if mode == "full" and photo_planner.mj is None:
            raise ValueError("完整模拟需要 MuJoCo，请先配置物理引擎。")
        with self.lock:
            if self.worker and self.worker.is_alive():
                raise ValueError("已有压力测试在运行，请先停止。")
            self.cancel = _Clock()
            self.started = time.monotonic()
            self.status = {
                "id": uuid4().hex,
                "phase": "running",
                "mode": mode,
                "scenario": scenario,
                "seed": seed,
                "total": rounds,
                "simulated": True,
                "results": [],
                "message": "正在生成独立的模拟工位。",
            }
            self.config = deepcopy(config)
            self.worker = threading.Thread(
                target=self._compute, args=(self.config,), name="table-offline-stress", daemon=True
            )
            self.worker.start()
            return self.get(self.status["id"])

    def _compute(self, cfg: dict):
        try:
            from .stress_scene import run_round

            job = self.status
            for index in range(job["total"]):
                if self.cancel.is_set():
                    break
                kind = SCENARIOS[index % len(SCENARIOS)] if job["scenario"] == "mixed" else job["scenario"]
                seed = (job["seed"] + index) % 2147483648
                with self.lock:
                    job.update(message=f"正在测试第 {index + 1} 轮，种子 {seed}。")
                row = run_round(cfg, job["mode"], kind, seed, self.cancel)
                with self.lock:
                    if self.cancel.is_set():
                        break
                    job["results"].append(row)
            with self.lock:
                if self.cancel.is_set():
                    self._finish("stopped", "压力测试已停止，保留已完成轮次。")
                else:
                    self._finish("completed", "模拟测试结束。请按场景查看拒绝原因。")
        except Exception as exc:
            with self.lock:
                self._finish("error", f"压力测试中断，{exc}")

    def _finish(self, phase, message):
        self.status.update(
            phase=phase, message=message, elapsed_ms=round((time.monotonic() - self.started) * 1000)
        )
