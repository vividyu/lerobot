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


def _scene(index: int, split: str, *, obstacles: bool = False) -> tuple:
    rng = np.random.default_rng(41200 + index)
    cfg = template("r1")
    if obstacles:
        cfg["table"].update(contest_stones=True, contest_third="taupe")
    sim = table_sim.TableSimulation(cfg)
    sim.shift = int(rng.choice({"train": [-5, 0, 5], "val": [-2, 2], "test": [-1, 1], "fresh": [0]}[split]))
    while True:
        points = rng.uniform([137, -179], [234, -76], (3, 2))
        if min(math.dist(a, b) for i, a in enumerate(points) for b in points[i + 1 :]) > 56:
            break
    sim.set_stones(list(zip(seg_data.COLORS, points, strict=True)))
    return sim, points


def _render(sim: table_sim.TableSimulation, index: int, obstacles: bool) -> tuple[np.ndarray, dict]:
    image = sim.render_front()
    if not obstacles:
        return image, {c: table_sim.PAINT[c] for c in seg_data.COLORS}
    # Keep the block in the field of view, beyond the pickup rectangle,
    # above check marker 09. A moving mark would invalidate the whole burst.
    rng = np.random.default_rng(57000 + index)
    x, y = int(rng.integers(413, 439)), int(rng.integers(100, 140))
    w, h = int(rng.integers(30, 52)), int(rng.integers(26, 43))
    paint = {**table_sim._contest_paint(sim.table), "obstacle": (46, 85, 180)}
    cv2.rectangle(image, (x, y), (x + w, y + h), paint["obstacle"], -1)
    return image, paint


def _dataset(store: seg_data.SegData, *, obstacles: bool = False) -> dict:
    for i in range(100):
        split = "train" if i < 80 else ("val" if i < 90 else "test")
        sim, xy = _scene(i, split, obstacles=obstacles)
        image, palette = _render(sim, i, obstacles)
        polygons = []
        for color, paint in palette.items():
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
    obstacles = "obstacle" in models.info(model_id)["classes"]
    for sample in store.overview()["samples"]:
        if sample["split"] == "test":
            result = engine.suggest(store.image(sample["id"]), model_id)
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
        confirmed_obstacles = 0
        for i in range(200, 210):
            sim, expected = _scene(i, "fresh", obstacles=obstacles)
            try:
                sample = table_vision.sample_front(
                    lambda sim=sim, index=i: _render(sim, index, obstacles)[0], sim.table
                )
                view, runtime, board, quality = table_vision.prepare_front(sample, sim.cfg)
                seg_perception.apply(engine, sample, view, runtime, board, quality)
                for color, xy in zip(seg_data.COLORS, expected, strict=True):
                    result = color_vision.scan(view, runtime, color)
                    if obstacles and color == seg_data.COLORS[0]:
                        blockers = [obj for obj in result["items"] if obj.get("obstacle")]
                        if len(blockers) == 1 and blockers[0]["unverified"] and blockers[0]["outline_mm"]:
                            confirmed_obstacles += 1
                        else:
                            refused.append([i, "obstacle", "未核实唯一的实体障碍轮廓"])
                    if result["stone"] is None:
                        refused.append([i, color, result["reason"]])
                    else:
                        errors.append(math.dist(result["stone"]["xy"], xy))
            except ValueError as exc:
                refused.append([i, "frame", str(exc)])
        report.update(
            located=len(errors),
            obstacle_frames=confirmed_obstacles if obstacles else None,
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
    parser.add_argument("--obstacles", action="store_true", help="使用比赛配色和一个取料区外的实体障碍物")
    parser.add_argument("--scratch", action="store_true", help="从本地网络结构开始训练，无需预训练权重")
    parser.add_argument("--imgsz", type=int, default=480)
    args = parser.parse_args()
    base = Path(__file__).resolve().parent
    name = "yolo26n-seg.yaml" if args.scratch else "yolo26n-seg.pt"
    weight = base / "data" / "seg" / "weights" / name
    if not args.scratch and not weight.is_file():
        parser.error("请先在工控台训练页导入官方 yolo26n-seg.pt。")
    output = base.parent / "outputs"
    output.mkdir(exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="r1-bench-", dir=output))
    print(f"仿真目录 {root}", flush=True)
    data = seg_data.SegData(root)
    models = seg_train.SegTrain(root, nexarm.vision_training_python(), version_sha256=data.version_sha256)
    if not args.scratch:
        models.import_weight(name, weight.read_bytes())
    version = _dataset(data, obstacles=args.obstacles)
    cmd = models.command(
        {
            "version": version["id"],
            "weight": name,
            "epochs": args.epochs,
            "batch": 8,
            "imgsz": args.imgsz,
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
    if (
        report.get("located") != 30 or report["missed"] or report["extra"] or report["wrong_color"]
        or (args.obstacles and report.get("obstacle_frames") != 10)
    ):
        raise SystemExit("本轮模型未完全通过合成数据检查，详见 checks.json。")


if __name__ == "__main__":
    main()
