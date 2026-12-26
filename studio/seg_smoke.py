"""Repeatable, isolated R1 segmentation bench. Run as python -m studio.seg_smoke."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

import nexarm

from .backend import color_vision, seg_data, seg_perception, seg_runtime, seg_train, table_sim, table_vision
from .backend.table_config import template


def _scene(index: int, split: str) -> tuple:
    rng = np.random.default_rng(41200 + index)
    sim = table_sim.TableSimulation(template("r1"))
    sim.shift = int(rng.choice({"train": [-5, 0, 5], "val": [-2, 2], "test": [-1, 1], "fresh": [0]}[split]))
    while True:
        points = rng.uniform([137, -179], [234, -76], (3, 2))
        if min(math.dist(a, b) for i, a in enumerate(points) for b in points[i + 1 :]) > 56:
            break
    sim.set_stones(list(zip(seg_data.COLORS, points, strict=True)))
    return sim, points


def _dataset(store: seg_data.SegData) -> dict:
    for i in range(100):
        split = "train" if i < 80 else ("val" if i < 90 else "test")
        sim, xy = _scene(i, split)
        image = sim.render_front()
        polygons = []
        for color in seg_data.COLORS:
            paint = table_sim.PAINT[color]
            mask = cv2.inRange(image, paint, paint)
            contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
            boundary = cv2.approxPolyDP(max(contours, key=cv2.contourArea), 0.75, True)
            polygons.append({"color": color, "points": boundary[:, 0].tolist()})
        rng = np.random.default_rng(81000 + i)
        image = cv2.convertScaleAbs(
            image, alpha=float(rng.uniform(0.94, 1.05)), beta=float(rng.uniform(-4, 4))
        )
        sample = store.add_image(
            image, f"sim-{split}", split, f"sim-{i}.png", {"synthetic": True, "xy": xy.tolist()}
        )
        store.save(sample["id"], seg_data._Review(polygons=polygons, reviewed=True, revision=0, empty=False))
    return store.freeze(False)


def _evaluate(store: seg_data.SegData, models: seg_train.SegTrain, model_id: str) -> dict:
    engine = seg_runtime.Segmenter(models)
    scores = []
    for sample in store.overview()["samples"]:
        if sample["split"] == "test":
            result = engine.predict(store.image(sample["id"]), model_id)
            scores.append(seg_runtime.compare(sample, result))
    report = {
        "synthetic_only": True,
        "metrics": models.info(model_id)["metrics"],
        "held_out": scores,
        "mean_iou": statistics.mean(score["mean_iou"] for score in scores),
        "missed": sum(score["missing"] for score in scores),
        "extra": sum(score["extra"] for score in scores),
        "wrong_color": sum(score["wrong_color"] for score in scores),
    }
    if not report["metrics"].get("test_map"):
        return report
    try:
        # This catalogue is created under a new, unique outputs folder for this invocation.
        models.activate(model_id)
        errors, refused = [], []
        for i in range(200, 210):
            sim, expected = _scene(i, "fresh")
            try:
                sample = table_vision.sample_front(sim.render_front, sim.table)
                view, runtime, board, quality = table_vision.prepare_front(sample, sim.cfg)
                seg_perception.apply(engine, sample, view, runtime, board, quality)
                for color, xy in zip(seg_data.COLORS, expected, strict=True):
                    result = color_vision.scan(view, runtime, color)
                    if result["stone"] is None:
                        refused.append([i, color, result["reason"]])
                    else:
                        errors.append(math.dist(result["stone"]["xy"], xy))
            except ValueError as exc:
                refused.append([i, "frame", str(exc)])
        report.update(
            located=len(errors),
            refused=refused,
            mean_error_mm=statistics.mean(errors) if errors else None,
            max_error_mm=max(errors, default=None),
        )
    finally:
        models.activate("opencv")
    return report


def main() -> None:
    """Generate synthetic inputs, train a local candidate and evaluate it outside Studio data."""
    parser = argparse.ArgumentParser(description="仅使用 R1 仿真画面，不连接设备或修改上线模型。")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=45)
    args = parser.parse_args()
    base = Path(__file__).resolve().parent
    name = "yolo26n-seg.pt"
    weight = base / "data" / "seg" / "weights" / name
    if not weight.is_file():
        parser.error("请先在工控台训练页导入官方 yolo26n-seg.pt。")
    output = base.parent / "outputs"
    output.mkdir(exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="r1-bench-", dir=output))
    print(f"仿真目录 {root}", flush=True)
    data = seg_data.SegData(root)
    models = seg_train.SegTrain(root, nexarm.vision_training_python(), version_sha256=data.version_sha256)
    models.import_weight(name, weight.read_bytes())
    version = _dataset(data)
    cmd = models.command(
        {
            "version": version["id"],
            "weight": name,
            "epochs": args.epochs,
            "batch": 8,
            "imgsz": 480,
            "device": args.device,
        }
    )
    code = subprocess.run(cmd, check=False).returncode
    models.finish(code, stopped=False)
    run = json.loads((Path(cmd[-1]) / "run.json").read_text(encoding="utf-8"))
    if run["status"] != "completed":
        raise RuntimeError(run["message"])
    model_id = run["model_id"]
    report = _evaluate(data, models, model_id)
    (root / "checks.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (root / "simulation-only.zip").write_bytes(models.export_model(model_id))
    print(json.dumps({k: v for k, v in report.items() if k != "held_out"}, ensure_ascii=False))
    if report.get("located") != 30 or report["missed"] or report["extra"] or report["wrong_color"]:
        raise SystemExit("本轮模型未完全通过合成数据检查，详见 checks.json。")


if __name__ == "__main__":
    main()
