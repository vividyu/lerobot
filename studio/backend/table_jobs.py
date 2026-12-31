"""One cancellable read-only reachability job per Studio instance."""

from __future__ import annotations

import threading
from uuid import uuid4

from fastapi import HTTPException

from .photo_pose import fingerprint
from .table_reach import build_map, grid


class ReachJob:
    """Maintain a single cancellable combination map per gateway."""

    def __init__(self):
        """Start with no published results or worker."""
        self.lock = threading.RLock()
        self.cancel = threading.Event()
        self.status: dict = {}
        self.worker = None

    def stop(self):
        """Request cancellation at the next planning checkpoint."""
        with self.lock:
            self.cancel.set()

    def get(self, job_id: str, *, stop=False, environment=None):
        """Read a consistent partial result and check its configuration identity."""
        with self.lock:
            if not self.status or self.status["id"] != job_id:
                raise HTTPException(404, "组合图不存在或已被新计算替换。")
            if (
                not self.status["simulated"]
                and environment
                and self.status["environment"] != fingerprint(environment())
            ):
                self.stop()
                self.status.update(phase="error", message="工位配置已改变，原图失效。", results=[])
            if stop and self.status["phase"] == "running":
                self.stop()
            return {**self.status, "results": list(self.status["results"])}

    def invalidate(self):
        """Retire the previous survey and its outstanding work."""
        with self.lock:
            self.stop()
            self.status = {}

    def start(self, cfg, env, step, simulate):
        """Launch a single worker with private planning state."""
        picks, places = grid(cfg, step)
        with self.lock:
            if self.worker is not None and self.worker.is_alive():
                raise ValueError("已有组合图在计算，请先取消并等待结束。")
            self.cancel = threading.Event()
            self.status = {
                "id": uuid4().hex,
                "phase": "running",
                "results": [],
                "total": len(picks) * len(places),
                "message": "正在逐对检查完整取放路径。",
                "step_mm": step,
                "simulated": simulate,
                "environment": fingerprint(env),
                "config_id": fingerprint(cfg),
            }
            self.worker = threading.Thread(
                target=self._compute, args=(cfg, env, step), name="table-reach", daemon=True
            )
            self.worker.start()
            return self.get(self.status["id"])

    def _compute(self, cfg, env, step):
        try:
            for row in build_map(cfg, env["cal"], env["limits"], step, self.cancel, home=env.get("home")):
                with self.lock:
                    if self.cancel.is_set():
                        break
                    self.status["results"].append(row)
            with self.lock:
                if not self.status or self.status["phase"] != "running":
                    return
                if self.cancel.is_set():
                    self.status.update(phase="stopped", message="已取消，未计算的组合不能用于判断。")
                else:
                    self.status.update(
                        phase="completed", message="取放组合试算完成。执行前仍需按实际场景预检。"
                    )
        except Exception as exc:
            with self.lock:
                if self.status:
                    self.status.update(phase="error", message=str(exc))
