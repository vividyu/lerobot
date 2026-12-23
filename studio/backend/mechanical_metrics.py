"""Descriptive measurements for independently acquired arrivals, without hardware I/O.

Only external readings are physical measurements of the end effector. Feedback and
forward kinematics are diagnostics, and never fill holes in the external series.
"""

from __future__ import annotations

import math
from collections import defaultdict
from itertools import pairwise
from statistics import fmean, stdev
from typing import Any

Sample = dict[str, Any]
Report = dict[str, Any]
_DIRECTIONS = ("increasing", "decreasing")


def validate_samples(kind: str, axis: int, samples: list[Sample], *, pending: Sample | None = None) -> None:
    """Check that arrivals may be compared, including when adding to an incomplete group."""
    if pending is not None:
        samples = [*samples, pending]
    if kind not in ("repeatability", "backlash", "gravity", "gripper"):
        raise ValueError("未知的机械误差测量类型")
    if type(axis) is not int or axis not in ((6,) if kind == "gripper" else range(1, 6)):
        raise ValueError("测量轴和测量类型不匹配")
    if len({s["id"] for s in samples}) != len(samples):
        raise ValueError("同一次到达不能重复计入")
    for s in samples:
        if s["direction"] not in _DIRECTIONS:
            raise ValueError("缺少接近方向")
        if type(s["load_g"]) not in (float, int) or not math.isfinite(s["load_g"]) or s["load_g"] < 0:
            raise ValueError("载荷读数无效")
        sizes = {"target": 6}
        if s is not pending:
            sizes.update(ticks=6, tcp_mm=3)
        if s.get("external_mm") is not None:
            sizes["external_mm"] = 3 if kind in ("repeatability", "backlash") else 1
        for key, size in sizes.items():
            v = s[key]
            if len(v) != size or any(type(x) not in (int, float) or not math.isfinite(x) for x in v):
                raise ValueError(f"读数维度或数值无效 · {key}")
        if kind == "gripper" and s.get("external_mm") is not None and s["external_mm"][0] < 0:
            raise ValueError("夹爪内宽不能为负值")
    if kind != "gripper" and len({tuple(s["target"][:5]) for s in samples}) > 1:
        raise ValueError("请使用相同的 J1–J5 目标")
    if kind in ("repeatability", "backlash") and len({s["target"][5] for s in samples}) > 1:
        raise ValueError("请保持相同的 J6 夹爪目标")
    if kind in ("gravity", "repeatability") and len({s["direction"] for s in samples}) > 1:
        raise ValueError("请保持相同接近方向")
    if len({s["load_g"] for s in samples if kind != "gravity" or s["load_g"] > 0}) > 1:
        raise ValueError("请保持相同载荷")


def _metric(out: Report, source: str, label: str, value: float | str, unit: str = "mm") -> None:
    out["metrics"].append(
        {
            "source": source,
            "label": label,
            "value": value if isinstance(value, str) else round(value, 4),
            "unit": unit,
        }
    )


def _format(values: list[float]) -> str:
    return " / ".join(f"{v:.3f}" for v in values)


def _stats(points: list[list[float]]) -> Report:
    """A single observation has a mean, but cannot establish repeatability."""
    n = len(points)
    if not n:
        return {"count": 0}
    columns = list(zip(*points, strict=True))
    center = [fmean(c) for c in columns]
    stats = {"count": n, "mean": center}
    if n > 1:
        stats["range"] = [max(c) - min(c) for c in columns]
        stats["std"] = [stdev(c) for c in columns]
        radii = [math.dist(p, center) for p in points]
        stats["rms_radius"] = math.hypot(*radii) / math.sqrt(n)
        stats["max_radius"] = max(radii)
    return stats


def _show_unpaired(out: Report, axis: int, encoder: Report, model: Report) -> None:
    """Display the sole group's averages before there is enough data for a difference."""
    _metric(out, "encoder", f"J{axis} 平均回读", encoder["mean"][axis - 1], "ticks")
    if len(model["mean"]) == 1:
        _metric(out, "model", "平均高度 Z", model["mean"][0])
    else:
        _metric(out, "model", "平均 X / Y / Z", _format(model["mean"]))


def _repeatability(out: Report, samples: list[Sample], axis: int) -> None:
    external = _stats([s["external_mm"] for s in samples if s.get("external_mm") is not None])
    encoder = _stats([s["ticks"] for s in samples])
    model = _stats([s["tcp_mm"] for s in samples])
    out["details"] = {"external_mm": external, "encoder_ticks": encoder, "model_mm": model}
    out["ready"] = external["count"] >= 3
    if external["count"] >= 2:
        _metric(out, "external", "重复定位 RMS 半径", external["rms_radius"])
        _metric(out, "external", "最远偏离中心", external["max_radius"])
        _metric(out, "external", "X / Y / Z 极差", _format(external["range"]))
    if len(samples) >= 2:
        _metric(out, "encoder", f"J{axis} 回读极差", encoder["range"][axis - 1], "ticks")
        _metric(out, "encoder", f"J{axis} 样本标准差", encoder["std"][axis - 1], "ticks")
        _metric(out, "model", "模型 RMS 半径", model["rms_radius"])
    elif samples:
        _show_unpaired(out, axis, encoder, model)
    if not out["ready"]:
        out["notes"].append("至少从同一方向重新到达目标 3 次，每次记录外测 XYZ。")
    out["notes"].append("RMS 半径反映各次落点围绕平均位置的三维散布，不代表与目标的距离。")


def _difference(first: list[list[float]], second: list[list[float]]) -> Report:
    a, b = _stats(first), _stats(second)
    result = {"first": a, "second": b, "delta": None}
    if first and second:
        result["delta"] = [x - y for x, y in zip(a["mean"], b["mean"], strict=True)]
    return result


def _compare(out: Report, samples: list[Sample], axis: int, gravity: bool) -> None:
    first, second = [], []
    for s in samples:
        is_first = s["load_g"] == 0 if gravity else s["direction"] == "increasing"
        (first if is_first else second).append(s)

    def observations(group: list[Sample]) -> list[list[float]]:
        return [s["external_mm"] for s in group if s.get("external_mm") is not None]

    def modeled(group: list[Sample]) -> list[list[float]]:
        return [[s["tcp_mm"][2]] if gravity else s["tcp_mm"] for s in group]

    external = _difference(observations(first), observations(second))
    encoder = _difference([s["ticks"] for s in first], [s["ticks"] for s in second])
    model = _difference(modeled(first), modeled(second))
    labels = ["empty", "loaded"] if gravity else list(_DIRECTIONS)
    out["details"] = {
        "group_order": labels,
        "external_mm": external,
        "encoder_ticks": encoder,
        "model_mm": model,
    }
    if gravity and second:
        out["details"]["load_g"] = second[0]["load_g"]
    n, m = external["first"]["count"], external["second"]["count"]
    out["ready"] = bool(n and m)
    names = "空载 / 带载" if gravity else "递增 / 递减"
    _metric(out, "external", f"{names}外测", f"{n} / {m}", "次")
    if not out["ready"]:
        out["notes"].append(f"{names}两组各需至少一次外测。")
    elif min(n, m) < 3:
        out["notes"].append("结果为初测，建议每组至少 3 次独立到达，核对组内波动。")
    if gravity:
        for label, group in (("空载", first), ("带载", second)):
            if group:
                bias = [fmean(s["ticks"][i] - s["target"][i] for s in group) for i in (1, 2)]
                _metric(out, "encoder", f"{label} J2 / J3 静差（回读减目标）", _format(bias), "ticks")
        out["notes"].append("Z 轴向上为正，空载平均高度减带载平均高度。正值表示下沉，仅适用于本姿态与载荷。")
        if len({s["target"][5] for s in samples}) > 1:
            out["notes"].append("J6 夹爪目标有变化，指尖高度也可能改变。请用夹爪座上的固定点复核沉降。")
    else:
        out["notes"].append(f"按 J{axis} ticks 递增接近的均值减递减接近的均值，结果含结构和控制影响。")
    if out["ready"]:
        delta = external["delta"]
        if gravity:
            _metric(out, "external", "负载沉降", delta[0])
        else:
            _metric(out, "external", "双向回程差", math.hypot(*delta))
            _metric(out, "external", "ΔX / ΔY / ΔZ", _format(delta))
        if min(n, m) >= 2:
            scatter = [external[k]["rms_radius"] for k in ("first", "second")]
            _metric(out, "external", "两组 RMS 半径", _format(scatter))
            if math.hypot(*delta) <= max(scatter):
                out["notes"].append("两组均值差未超过较大的组内 RMS 波动，建议增加样本复核。")
    if encoder["delta"] is not None:
        if gravity:
            _metric(out, "encoder", "J2 / J3 回读差", _format(encoder["delta"][1:3]), "ticks")
            _metric(out, "model", "模型沉降", model["delta"][0])
        else:
            _metric(out, "encoder", f"J{axis} 双向回读差", encoder["delta"][axis - 1], "ticks")
            _metric(out, "model", "模型双向距离", math.hypot(*model["delta"]))
    elif samples:
        key = "first" if first else "second"
        _show_unpaired(out, axis, encoder[key], model[key])


def _gripper(out: Report, samples: list[Sample]) -> None:
    """Average repeats at the same commanded opening, keeping the two approaches separate."""
    groups: dict[tuple[str, int], list[Sample]] = defaultdict(list)
    for s in samples:
        if s.get("external_mm") is not None:
            groups[s["direction"], s["target"][5]].append(s)
    curve = []
    for (direction, goal), rows in groups.items():
        widths = [s["external_mm"][0] for s in rows]
        curve.append(
            {
                "direction": direction,
                "target_tick": goal,
                "tick": fmean(s["ticks"][5] for s in rows),
                "width_mm": fmean(widths),
                "count": len(rows),
                "spread_mm": max(widths) - min(widths),
            }
        )
    curve.sort(key=lambda row: (row["tick"], row["direction"], row["target_tick"]))
    out["curve"] = curve
    out["details"] = {"curve": curve}
    levels = len({row["target_tick"] for row in curve})
    widths = [row["width_mm"] for row in curve]
    out["ready"] = levels >= 2 and len({p["tick"] for p in curve}) >= 2 and len(set(widths)) >= 2
    _metric(out, "external", "实测开度档数", levels, "档")
    if curve:
        _metric(out, "external", "最小 / 最大档均值", _format([min(widths), max(widths)]))
    if samples:
        ticks = [s["ticks"][5] for s in samples]
        _metric(out, "encoder", "J6 回读范围", f"{min(ticks)} ～ {max(ticks)}", "ticks")
    if any(row["count"] > 1 for row in curve):
        _metric(out, "external", "最大同档内宽极差", max(row["spread_mm"] for row in curve))
    if not out["ready"]:
        out["notes"].append("至少测量两档不同开度，确认 J6 目标、稳定回读与外测指间内宽都发生变化。")
    for direction in _DIRECTIONS:
        points = [p for p in curve if p["direction"] == direction]
        if any(a["tick"] == b["tick"] or a["width_mm"] <= b["width_mm"] for a, b in pairwise(points)):
            out["notes"].append("同方向存在回读重合或内宽未随 J6 递增而减小的区段，请复测后再用于纠偏。")
            break
    if len(curve) < 5:
        out["notes"].append("建议沿同一方向测量至少 5 档，再反向复测。")
    if len({tuple(s["target"][:5]) for s in samples}) > 1:
        out["notes"].append("本组 J1–J5 目标有变化，建议在相同姿态复测各档内宽。")
    out["notes"].append("每个点取同方向、同目标档位的平均回读与平均实测内宽。不要跨方向插值或外推。")


def summarize(kind: str, axis: int, samples: list[Sample]) -> Report:
    """Summarize one reference, calibration and load group. Never derive external mm from ticks."""
    validate_samples(kind, axis, samples)
    out: Report = {
        "count": len(samples),
        "external_count": sum(s.get("external_mm") is not None for s in samples),
        "ready": False,
        "metrics": [],
        "notes": [],
    }
    if kind == "repeatability":
        _repeatability(out, samples, axis)
    elif kind == "gripper":
        _gripper(out, samples)
    else:
        _compare(out, samples, axis, kind == "gravity")
    if out["external_count"] < len(samples):
        out["notes"].append("外测统计只使用已填写的量具读数。回读和模型统计使用本组全部样本。")
    return out
