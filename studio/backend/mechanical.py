"""Read-only acquisition from the follower, with independent external measurements."""

from __future__ import annotations

import csv
import io
import json
import os
import tempfile
import threading
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from typing import Annotated, Any, Literal
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field

from .bus_manager import (
    STUDIO_ROOT,
    URDF_CALIBRATION_PATH,
    NexArmBusManager,
    compute_tcp_pose,
    qt,
    ticks_to_urdf_joints,
)
from .mechanical_metrics import summarize, validate_samples

PREFIX = "/api/calibration/mechanical"
Identifier = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
Millimeters = Annotated[float, Field(ge=-10000, le=10000)]
Reading = Annotated[list[Millimeters], Field(min_length=1, max_length=3)]
Run = dict[str, Any]


class MeasurementInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True, allow_inf_nan=False)


class NewRun(MeasurementInput):
    kind: Literal["repeatability", "backlash", "gravity", "gripper"]
    axis: int = Field(ge=1, le=6)
    name: str = Field(min_length=1, max_length=60)
    reference: str = Field(min_length=1, max_length=120)


class Capture(MeasurementInput):
    run_id: Identifier
    arrival_id: Identifier
    load_g: float = Field(ge=0, le=10000)
    external_mm: Reading | None = None


class SampleKey(MeasurementInput):
    run_id: Identifier
    sample_id: Identifier


class External(SampleKey):
    external_mm: Reading


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def _collect(bus: NexArmBusManager, run: Run, data: Capture) -> dict[str, Any]:
    # Derive the approach from executed jogs, never from a browser slider or a requested sign.
    arrival = bus.measurement_arrival(data.arrival_id)
    if bus.get_calibration() != run["calibration"]:
        raise RuntimeError("零位标定已变化，请另建测量组。")
    axis = run["axis"] - 1
    step = arrival["target"][axis] - arrival["start"][axis]
    if abs(step) < 10:
        raise RuntimeError(f"J{axis + 1} 接近行程不足 10 ticks，无法区分方向。请先离开再返回目标。")
    sample = {
        **arrival,
        "load_g": data.load_g,
        "external_mm": data.external_mm,
        "direction": "increasing" if step > 0 else "decreasing",
    }
    # Validate group membership before using the serial bus.
    validate_samples(run["kind"], run["axis"], run["samples"], pending=sample)
    reads = []
    for index in range(7):
        if index:
            time.sleep(0.04)
        bus.measurement_arrival(data.arrival_id)
        snap = bus.read_position()
        reads.append({"ts": snap["ts"], "ticks": snap["follower_ticks"]})
    bus.measurement_arrival(data.arrival_id)
    columns = list(zip(*(row["ticks"] for row in reads), strict=True))
    ticks = [int(median(c)) for c in columns]
    spread = [max(c) - min(c) for c in columns]
    if max(spread) > 8:
        raise RuntimeError(
            f"J{spread.index(max(spread)) + 1} 回读波动 {max(spread)} ticks，请等稳定后重新采样。"
        )
    if (ticks[axis] - arrival["start"][axis]) * (1 if step > 0 else -1) <= qt.STATIONARY_NOISE_TICKS:
        raise RuntimeError(f"J{axis + 1} 未检测到同向移动，不能计作独立到达。")
    drift = [abs(t - a) for t, a in zip(ticks, arrival["actual"], strict=True)]
    if max(drift) > 8:
        message = f"J{drift.index(max(drift)) + 1} 较点动结束时变化 {max(drift)} ticks，请核对外测时刻。"
        sample["warning"] = " ".join(filter(None, [sample["warning"], message]))
    tcp = compute_tcp_pose(ticks_to_urdf_joints(ticks, run["calibration"]))
    target = compute_tcp_pose(ticks_to_urdf_joints(arrival["target"], run["calibration"]))
    return {
        **sample,
        "created_at": _now(),
        "ticks": ticks,
        "spread": spread,
        "reads": reads,
        "tcp_mm": [tcp["x_mm"], tcp["y_mm"], tcp["z_mm"]],
        "target_tcp_mm": [target["x_mm"], target["y_mm"], target["z_mm"]],
        "error_ticks": [t - g for t, g in zip(ticks, arrival["target"], strict=True)],
    }


def _safe_text(value: str) -> str:
    return "'" + value if value.lstrip().startswith(("=", "+", "-", "@")) else value


def _to_csv(run: Run) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    fields = ("start", "target", "actual", "ticks", "error_ticks", "spread")
    writer.writerow(
        [
            "run_id",
            "name",
            "kind",
            "axis",
            "reference",
            "sample_id",
            "utc",
            "port",
            "direction",
            "load_g",
            *(f"{field}_J{i}" for field in fields for i in range(1, 7)),
            "target_x_mm",
            "target_y_mm",
            "target_z_mm",
            "model_x_mm",
            "model_y_mm",
            "model_z_mm",
            "external_x_mm",
            "external_y_mm",
            "external_z_mm",
            "jaw_width_mm",
            "warning",
        ]
    )
    for row in run["samples"]:
        external = [""] * 4
        if row["external_mm"] is not None:
            offset = {"gravity": 2, "gripper": 3}.get(run["kind"], 0)
            external[offset : offset + len(row["external_mm"])] = row["external_mm"]
        writer.writerow(
            [
                run["id"],
                _safe_text(run["name"]),
                run["kind"],
                run["axis"],
                _safe_text(run["reference"]),
                row["id"],
                row["created_at"],
                _safe_text(row["port"]),
                row["direction"],
                row["load_g"],
                *(value for key in fields for value in row[key]),
                *row["target_tcp_mm"],
                *row["tcp_mm"],
                *external,
                _safe_text(row["warning"]),
            ]
        )
    return "\ufeff" + buffer.getvalue()


def mechanical_router(bus: NexArmBusManager) -> APIRouter:
    router = APIRouter(prefix=PREFIX)
    # Keep private measurements outside the statically served URDF tree.
    folder = STUDIO_ROOT / "data" if bus.cal_path == URDF_CALIBRATION_PATH else bus.cal_path.parent
    path = folder / "mechanical_measurements" / "history.json"
    lock = threading.Lock()

    @contextmanager
    def history():
        # The API rejects concurrent sampling. Readers and offline edits share this file lock.
        with lock:
            try:
                runs = []
                if path.exists():
                    saved = json.loads(path.read_text(encoding="utf-8"))
                    if saved["schema"] != 1 or not isinstance(saved["runs"], list):
                        raise ValueError("未知格式")
                    runs = saved["runs"]
            except (ValueError, OSError, KeyError, TypeError) as exc:
                raise HTTPException(500, "测量历史读取失败，已保留原文件，请检查 history.json。") from exc
            try:
                yield runs
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            except RuntimeError as exc:
                raise HTTPException(409, str(exc)) from exc
            except OSError as exc:
                raise HTTPException(500, "无法保存机械测量记录，原文件未变，请检查磁盘和目录权限。") from exc

    def save(runs: list[Run], arrival_id: str | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
        pending = Path(temp.name)
        try:
            with temp as file:
                json.dump({"schema": 1, "runs": runs}, file, ensure_ascii=False, allow_nan=False)
                file.flush()
                os.fsync(file.fileno())
            if arrival_id:
                # Final validity check is the sample's commit point. Never hold the
                # controller lock across disk operations or block an emergency stop.
                bus.measurement_arrival(arrival_id)
            pending.replace(path)
            if arrival_id:
                bus.consume_measurement(arrival_id)
        finally:
            pending.unlink(missing_ok=True)

    def select(runs: list[Run], run_id: str) -> Run:
        for run in runs:
            if run["id"] == run_id:
                return run
        raise HTTPException(404, "找不到该测量组，请刷新列表。")

    def report(run: Run) -> Run:
        rows = run["samples"]
        return {
            **run,
            "target": rows[0]["target"] if rows else None,
            "summary": summarize(run["kind"], run["axis"], rows),
        }

    def view(runs: list[Run], run: Run | None) -> dict[str, Any]:
        try:
            arrival, reason = bus.measurement_arrival(), ""
        except RuntimeError as exc:
            arrival, reason = None, str(exc)
        return {
            "runs": [
                {**{key: r[key] for key in ("id", "name", "kind", "axis")}, "count": len(r["samples"])}
                for r in runs
            ],
            "run": report(run) if run else None,
            "arrival": arrival,
            "reason": reason,
        }

    @router.get("")
    def get_run(run_id: Identifier | None = None):
        with history() as runs:
            return view(runs, select(runs, run_id) if run_id else next(iter(runs), None))

    @router.post("/runs")
    def new_run(data: NewRun):
        with history() as runs:
            validate_samples(data.kind, data.axis, [])
            run = {
                **data.model_dump(),
                "id": uuid4().hex,
                "created_at": _now(),
                "calibration": bus.get_calibration(),
                "samples": [],
            }
            runs.insert(0, run)
            save(runs)
            return view(runs, run)

    @router.post("/sample")
    def capture(data: Capture):
        with history() as runs:
            run = select(runs, data.run_id)
            run["samples"].append(_collect(bus, run, data))
            validate_samples(run["kind"], run["axis"], run["samples"])
            save(runs, data.arrival_id)
            return view(runs, run)

    @router.post("/external")
    def external(data: External):
        with history() as runs:
            run = select(runs, data.run_id)
            for sample in run["samples"]:
                if sample["id"] == data.sample_id:
                    sample["external_mm"] = data.external_mm
                    sample["external_updated_at"] = _now()
                    validate_samples(run["kind"], run["axis"], run["samples"])
                    save(runs)
                    return view(runs, run)
            raise HTTPException(404, "找不到该测量样本。")

    @router.post("/undo")
    def undo(data: SampleKey):
        with history() as runs:
            run = select(runs, data.run_id)
            if not run["samples"] or run["samples"][-1]["id"] != data.sample_id:
                raise HTTPException(409, "仅可撤销当前组的最后一条记录，请刷新后核对。")
            run["samples"].pop()
            save(runs)
            return view(runs, run)

    @router.get("/export/{run_id}.csv")
    def csv_export(run_id: Identifier):
        with history() as runs:
            run = select(runs, run_id)
            return Response(
                _to_csv(run),
                media_type="text/csv",
                headers={"Content-Disposition": f'attachment; filename="mechanical-{run_id}.csv"'},
            )

    @router.get("/export/{run_id}")
    def json_export(run_id: Identifier, response: Response):
        with history() as runs:
            response.headers["Content-Disposition"] = f'attachment; filename="mechanical-{run_id}.json"'
            return report(select(runs, run_id))

    return router
