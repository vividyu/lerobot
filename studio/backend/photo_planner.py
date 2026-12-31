"""Kinematic collision queries and joint-space planning. No hardware I/O."""

from __future__ import annotations

import math
import threading
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable
from functools import lru_cache
from itertools import combinations
from typing import Any

import numpy as np

from .bus_manager import (
    MOUNT_HALF_X_MM,
    MOUNT_HALF_Y_MM,
    MOUNT_THICKNESS_MM,
    TICKS_TO_RAD,
    URDF_DIR,
    ticks_to_urdf_joints,
)

PLAN_HZ = 60
RETURN_SLEW_FRACTION = 0.25

try:
    import mujoco as mj
except (ImportError, OSError, RuntimeError):
    mj = None


def obstacles(c: dict) -> list[tuple]:
    """Local mm: depth along n, lateral along A→B, height above the internal floor."""
    w, d, h = c["width_mm"], c["depth_mm"], c["height_mm"]
    half = w / 2
    side, base = c["wall_thickness_mm"], c["floor_thickness_mm"]
    step, lip = c["threshold_depth_mm"], c["threshold_height_mm"]
    left = -half + c["frame_left_width_mm"]
    right = half - c["frame_right_width_mm"]
    top = h - c["curtain_drop_mm"]
    outer = half + side
    if left >= right or top <= lip or (c["calibrated"] and not 0 <= c["ap_mm"] <= w):
        raise ValueError("灯箱开口或偏移参数无效")
    parts = [
        ("floor", 0, d + side, -outer, outer, -base, 0),
        ("left_wall", 0, d + side, -outer, -half, 0, h),
        ("right_wall", 0, d + side, half, outer, 0, h),
        ("back_wall", d, d + side, -half, half, 0, h),
        ("top_plate", -step, d + side, -outer, outer, h, h + side),
        ("threshold", -step, 0, -outer, outer, -base, lip),
        ("left_frame", -step, 0, -outer, left, lip, h),
        ("right_frame", -step, 0, right, outer, lip, h),
    ]
    if top < h:
        parts.append(("top_curtain", -step, 0, left, right, top, h))
    return parts


def vec(values: Any) -> str:
    """Format a numeric MJCF attribute."""
    return " ".join(map(str, values))


def _upper_arm_groups(vertices: np.ndarray) -> list[np.ndarray]:
    """Keep the shoulder fork, tube and elbow of the supplied link2 STL separate.

    In link2 coordinates the long extrusion spans z=28.08..208.27 mm.
    Sorting faces into equal batches used to join its 180 mm triangles to
    the projecting elbow, filling the space where the wrist folds. The
    crossbar between the two shoulder ears also needs its own hull.
    Assign each *whole* triangle exactly once, including at the seams.
    """
    centers = vertices.mean(axis=1)
    z = centers[:, 2]
    section = np.where(z < 0.029, 0, np.where(z < 0.207, 1, 2))
    ears = (section == 0) & (vertices[:, :, 2].min(axis=1) < 0.026)
    section[ears] = 3 + (centers[ears, 1] < -0.037)
    return [np.flatnonzero(section == k) for k in np.unique(section)]


@lru_cache(maxsize=2)
def robot_xml(*, wrist_travel_m: float | None = None) -> tuple[str, dict[str, bytes]]:
    """Build the full URDF, or the local J5 tree with both jaw sweeps enclosed."""
    # Split long parts into conservative convex pieces. Assign complete triangles
    # to each piece so no surface can be lost across the split.
    urdf = ET.parse(URDF_DIR / "nexarm.urdf")
    root = ET.Element("mujoco")
    ET.SubElement(root, "compiler", angle="radian", inertiafromgeom="false")
    asset = ET.SubElement(root, "asset")
    world = ET.SubElement(root, "worldbody")
    wrist = wrist_travel_m is not None
    base = "link4" if wrist else "base_link"
    bodies = {base: ET.SubElement(world, "body", name=base)}
    for joint in urdf.findall("joint"):
        name = joint.find("child").attrib["link"]
        parent_name = joint.find("parent").attrib["link"]
        if wrist and parent_name not in bodies:
            continue
        parent = bodies[parent_name]
        origin = joint.find("origin").attrib
        body = ET.SubElement(parent, "body", name=name, pos=origin["xyz"], euler=origin["rpy"])
        bodies[name] = body
        # Only forward kinematics is used. gripper_base_joint is passive in Studio.
        if joint.get("type") != "fixed" and joint.get("name") != "gripper_base_joint":
            ET.SubElement(body, "inertial", pos="0 0 0", mass="1", diaginertia="1 1 1")
            ET.SubElement(
                body,
                "joint",
                name=joint.get("name"),
                type="slide" if joint.get("type") == "prismatic" else "hinge",
                axis=joint.find("axis").get("xyz"),
            )
    files = {}
    for link in urdf.findall("link"):
        name = link.get("name")
        if wrist and (name not in bodies or name in ("link4", "link5")):
            continue
        path = URDF_DIR / link.find("collision/geometry/mesh").attrib["filename"]
        data = path.read_bytes()
        records = np.frombuffer(
            data, dtype=[("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")], offset=84
        )
        if wrist and name in ("camera_link", "gripper_link"):
            groups = np.array_split(np.argsort(records["v"].mean(1)[:, 0]), 8)
        elif wrist and name in ("left_jaw_link", "right_jaw_link"):
            # Every point on a prismatic jaw travels on the straight line
            # between its two endpoints. One hull contains the entire sweep.
            axis = np.fromstring(bodies[name].find("joint").get("axis"), sep=" ")
            closed = records.copy()
            travel = -wrist_travel_m if name == "left_jaw_link" else wrist_travel_m
            closed["v"] += axis * (travel / np.linalg.norm(axis))
            records = np.concatenate((records, closed))
            groups = [np.arange(len(records))]
        elif name == "link2":
            groups = _upper_arm_groups(records["v"])
        else:
            n = 4 if name == "link3" else 2 if name in ("link4", "gripper_link", "camera_link") else 1
            centers = records["v"].mean(1)
            axis = np.ptp(centers, axis=0).argmax()
            groups = np.array_split(np.argsort(centers[:, axis]), n)
        for i, ids in enumerate(groups):
            key = f"{name}_{i}"
            files[key + ".stl"] = data[:80] + len(ids).to_bytes(4, "little") + records[ids].tobytes()
            ET.SubElement(asset, "mesh", name=key, file=key + ".stl", inertia="shell")
            ET.SubElement(bodies[name], "geom", type="mesh", name=key, mesh=key)
    return ET.tostring(root, encoding="unicode"), files


@lru_cache(maxsize=3)
def compile_model(xml: str) -> Any:
    """Reuse immutable compiled geometry across plans."""
    return mj.MjModel.from_xml_string(xml, assets=robot_xml()[1])


def mounted_robot(*, cutout: bool = False) -> ET.Element:
    """Keep the URDF at the mount's upper face and add the centred plate below it."""
    root = ET.fromstring(robot_xml()[0])
    world = root.find("worldbody")
    half_z = MOUNT_THICKNESS_MM / 2000
    ET.SubElement(
        world,
        "geom",
        name="固定座",
        type="box",
        pos=vec([0, 0, -half_z]),
        size=vec([MOUNT_HALF_X_MM / 1000, MOUNT_HALF_Y_MM / 1000, half_z]),
    )
    # Only a surveyed L-shaped board supplies its own surface solids. Elsewhere
    # retain the conservative Z=0 plane used for photos, return and rectangular tables.
    top = -2 * half_z if cutout else 0.0
    ET.SubElement(world, "geom", type="box", name="table", pos=vec([0, 0, top - 0.05]), size="1 1 0.05")
    return root


class CollisionWorld:
    """MuJoCo distance queries in metres; all API geometry is in mm."""

    def __init__(self, cal: dict, cfg: dict | None = None):
        """Build MuJoCo collision world with tabletop & robot self-collision (no lightbox wall blocking)."""
        if mj is None:
            raise RuntimeError("请先运行 python nexarm.py --setup-planner")
        _ = cfg  # Lightbox geometry stays visual-only in 3D preview; does not block planned trajectories.
        root = mounted_robot()
        self.model = m = compile_model(ET.tostring(root, encoding="unicode"))
        self.data = mj.MjData(m)
        self.cal = cal
        self.keys = [m.joint(i).name for i in range(m.njnt)]
        # Fixed attachments and the jaws belong to the same tool assembly.
        groups = {"base_link": 0, "link1": 1, "link2": 2, "link3": 3, "link4": 4, "camera_link": 4}
        names = [m.body(int(v)).name if v else m.geom(i).name for i, v in enumerate(m.geom_bodyid)]
        self.names = names
        pairs = []
        for i, j in combinations(range(m.ngeom), 2):
            if not m.geom_bodyid[i]:
                if not m.geom_bodyid[j] or (names[i] in {"table", "固定座"} and names[j] == "base_link"):
                    continue
            elif abs(groups.get(names[i], 5) - groups.get(names[j], 5)) <= 1:
                continue
            pairs.append((i, j))
        self.a, self.b = np.array(pairs).T
        env_mask = (m.geom_bodyid[self.a] == 0) | (m.geom_bodyid[self.b] == 0)
        self.env_a, self.env_b = self.a[env_mask], self.b[env_mask]
        self.cache = {}

    def pair_bounds(self, ticks: Any, pair_a: np.ndarray, pair_b: np.ndarray) -> np.ndarray:
        """Set the model pose and compute conservative world-space AABB gaps."""
        angles = ticks_to_urdf_joints(ticks, self.cal)
        self.data.qpos[:] = [angles[k] for k in self.keys]
        mj.mj_fwdPosition(self.model, self.data)
        rot = self.data.geom_xmat.reshape(-1, 3, 3)
        boxes = self.model.geom_aabb
        xyz = self.data.geom_xpos + np.einsum("ijk,ik->ij", rot, boxes[:, :3])
        extent = np.einsum("ijk,ik->ij", np.abs(rot), boxes[:, 3:])
        gaps = np.abs(xyz[pair_a] - xyz[pair_b]) - extent[pair_a] - extent[pair_b]
        return np.linalg.norm(np.maximum(gaps, 0), axis=1)

    def pair_distance(self, i: int, j: int, cutoff: float) -> float:
        """Distance at the current pose, or a certified lower bound up to cutoff."""
        def query(limit: float) -> float:
            value = mj.mj_geomDistance(self.model, self.data, i, j, limit, None)
            if not math.isfinite(value):
                raise RuntimeError("碰撞距离计算失败")
            return value

        dist = query(cutoff)
        # Degenerate coplanar supports may return 0 for a wide query even
        # when a smaller cutoff proves separation. Keep only certified lower bounds.
        if dist == 0:
            hi = cutoff
            # At 2 m, 10 steps quantize a near-fold gap by nearly 2 mm.
            for _ in range(20):
                test = (dist + hi) / 2
                if query(test) >= test:
                    dist = test
                else:
                    hi = test
        return dist

    def clearance(self, ticks: Any, *, env_only: bool = False, ignore_arm_self: bool = False) -> tuple[float, str, str]:
        """Return the minimum separation bound and its body pair."""
        key = (env_only, ignore_arm_self, *ticks)
        if key in self.cache:
            return self.cache[key]
        if ignore_arm_self and hasattr(self, "relaxed_a"):
            pair_a, pair_b = self.relaxed_a, self.relaxed_b
        elif env_only:
            pair_a, pair_b = self.env_a, self.env_b
        else:
            pair_a, pair_b = self.a, self.b
        bounds = self.pair_bounds(ticks, pair_a, pair_b)
        best = (2.0, "", "")
        for pair in bounds.argsort():
            if bounds[pair] >= best[0]:
                break
            i, j = int(pair_a[pair]), int(pair_b[pair])
            dist = self.pair_distance(i, j, best[0])
            if dist < best[0]:
                best = dist, self.names[j], self.names[i]
                if dist <= 0:
                    break
        if len(self.cache) < 40000:
            self.cache[key] = best
        return best


class PlanningError(ValueError):
    """Describe a failed plan and any pair responsible for it."""

    def __init__(self, message: str, collision: tuple | None = None):
        """Keep collision metadata separate from the operator message."""
        super().__init__(message)
        self.collision = collision


def rrt_connect(
    start: np.ndarray, goal: np.ndarray, limits: np.ndarray, clear: Any, check: Any
) -> list[np.ndarray]:
    """Bidirectional search. A direct path needs no intermediate states."""
    if clear(start, goal):
        return [start, goal]
    rng = np.random.default_rng(53)
    trees = [([start], [-1]), ([goal], [-1])]

    def extend(tree: tuple, target: np.ndarray) -> int | None:
        points, parents = tree
        index = int(np.argmin(np.linalg.norm(np.asarray(points) - target, axis=1)))
        delta = target - points[index]
        length = np.linalg.norm(delta)
        new = target if length <= 120 else points[index] + np.rint(delta * 120 / length)
        if not length:
            return index
        if not clear(points[index], new):
            return None
        parents.append(index)
        points.append(new)
        return len(points) - 1

    def trace(tree: tuple, index: int) -> list:
        path = []
        while index >= 0:
            path.append(tree[0][index])
            index = tree[1][index]
        return path

    for k in range(1200):
        check()
        first, second = trees[k % 2], trees[1 - k % 2]
        q = rng.integers(limits[:, 0], limits[:, 1] + 1)
        if k % 3:
            q = np.clip(np.rint(rng.normal((start + goal) / 2, 360)), limits[:, 0], limits[:, 1]).astype(int)
        i = extend(first, q)
        if i is None:
            continue
        target = first[0][i]
        while (j := extend(second, target)) is not None:
            if np.array_equal(second[0][j], target):
                path = trace(first, i)[::-1] + trace(second, j)[1:]
                if k % 2:
                    path.reverse()
                simple = [path[0]]
                index = 0
                while index < len(path) - 1:
                    end = len(path) - 1
                    while end > index + 1 and not clear(path[index], path[end]):
                        end -= 1
                    simple.append(path[end])
                    index = end
                return simple
    raise PlanningError("搜索预算内未找到可行路径，请复核起姿或目标位")


def return_timing(span: float, speed: float, acceleration: float) -> tuple[int, float]:
    """Frame count and fraction of a segment spent accelerating at each end."""
    if not span:
        return math.ceil(0.3 * PLAN_HZ), 0.5
    # Integral of quintic smoothstep velocity. Peak slope is 1.875 and the
    # average ramp speed is half the peak. Reserve acceleration for feedback.
    accel = (1 - RETURN_SLEW_FRACTION) * acceleration
    peak = min(speed, math.sqrt(span * accel / 1.875))
    ramp = 1.875 * peak / accel
    seconds = span / peak + ramp
    return math.ceil(max(0.3, seconds) * PLAN_HZ), min(0.5, ramp / seconds)


def return_progress(t: float, ramp: float) -> float:
    """Smoothly accelerate to cruise speed, then mirror the ramp to stop."""
    edge = min(t, 1 - t)
    if edge >= ramp:
        return (t - 0.5 * ramp) / (1 - ramp)
    u = edge / ramp
    distance = ramp * u**4 * (2.5 + u * (u - 3)) / (1 - ramp)
    return distance if t <= 0.5 else 1 - distance


def plan_motion(
    world: CollisionWorld,
    start: list[int],
    target: list[int],
    limits: list,
    settings: dict,
    cancel: threading.Event | None,
    *,
    env_only: bool = False,
    ignore_arm_self: bool = False,
    allow_initial_lift: bool = True,
    direct_only: bool = False,
    guard: Callable[[], None] | None = None,
) -> dict:
    """Search, time-parameterize and revalidate rounded servo commands."""
    begin = time.monotonic()
    grip = start[5]
    margin = settings["margin_mm"] / 1000
    bounds = np.array(limits, dtype=int)
    q0, q1 = np.array(start[:5]), np.array(target[:5])
    minimum = math.inf
    force_env_only = bool(env_only)

    def check() -> None:
        if cancel is not None and cancel.is_set():
            raise InterruptedError("规划已取消")
        if guard is not None:
            guard()
        if time.monotonic() - begin > 12:
            raise PlanningError("规划超时，请调整起姿或目标")

    def distance(q: np.ndarray, *, env_only: bool = False) -> tuple:
        check()
        if ignore_arm_self:
            return world.clearance([*q, grip], ignore_arm_self=True)
        return world.clearance([*q, grip], env_only=env_only or force_env_only)

    if not np.all((bounds[:, 0] <= [*q0, grip]) & ([*q0, grip] <= bounds[:, 1])):
        raise PlanningError("起点超出关节限位")
    unfolded = False
    q_plan_start = q0
    hit0 = distance(q0)
    if hit0[0] <= margin:
        if not allow_initial_lift:
            # The tabletop controller already executed and measured its J3 handover.
            raise PlanningError(f"起点净距不足：{hit0[1]} / {hit0[2]}", hit0)
        # 起点若与桌面/灯箱净距充足、仅因完全折叠导致连杆自身贴近（如 link4/link2），
        # 自动先单轴抬起 J3 脱离折叠态，再衔接后续避障路径。
        env_hit0 = distance(q0, env_only=True)
        if env_hit0[0] <= margin:
            raise PlanningError(f"起点净距不足：{env_hit0[1]} / {env_hit0[2]}", env_hit0)
        pure_j3_lift = (
            q1[2] > q0[2]
            and np.array_equal(q1[[0, 1, 3, 4]], q0[[0, 1, 3, 4]])
            and distance(q1)[0] > margin
        )
        best_clear = None
        if pure_j3_lift:
            # 目标本身即纯单轴 J3 向上抬起且已安全脱困：直接单段抬升至目标，避免先过冲再回拉
            env_ok = True
            for step_j3 in range(int(q0[2]) + 10, int(q1[2]) + 1, 10):
                cand = q0.copy()
                cand[2] = step_j3
                if distance(cand, env_only=True)[0] <= margin:
                    env_ok = False
                    break
            if env_ok and distance(q1, env_only=True)[0] > margin:
                best_clear = q1.copy()
        if best_clear is None:
            for dz in range(10, 261, 10):
                if q0[2] + dz > bounds[2, 1]:
                    break
                cand = q0.copy()
                cand[2] = q0[2] + dz
                if distance(cand, env_only=True)[0] <= margin:
                    break
                d_cand = distance(cand)[0]
                if d_cand > margin:
                    best_clear = cand
                    if d_cand >= margin + 0.002:
                        break
        if best_clear is None:
            raise PlanningError(f"起点净距不足：{hit0[1]} / {hit0[2]}", hit0)
        q_plan_start = best_clear
        unfolded = True

    if not np.all((bounds[:, 0] <= [*q1, grip]) & ([*q1, grip] <= bounds[:, 1])):
        raise PlanningError("目标位超出关节限位")
    hit1 = distance(q1)
    if hit1[0] <= margin:
        raise PlanningError(f"目标位净距不足：{hit1[1]} / {hit1[2]}", hit1)

    def clear(a: np.ndarray, b: np.ndarray, final: bool = False, *, env_only: bool = False) -> bool:
        # The longest chain from any rotating joint to a mesh vertex is <0.75m.
        # A relative self-distance cancels common ancestor rotations. Subdivide
        # until the midpoint's clearance covers the entire swept interval.
        nonlocal minimum
        mid = (a + b) * 0.5
        d = distance(mid, env_only=env_only)[0]
        if d <= margin:
            return False
        sweep = 0.75 * TICKS_TO_RAD * np.abs(a - b).sum() / 2
        if d > margin + sweep + 0.00005:
            if final:
                minimum = min(minimum, d - sweep - 0.00005)
            return True
        if sweep < 0.00005:
            return False
        return clear(a, mid, final, env_only=env_only) and clear(mid, b, final, env_only=env_only)

    if unfolded and np.array_equal(q_plan_start, q1):
        path = [q_plan_start]
        segments = [(q0, q_plan_start, True)]
    else:
        # The same timing and continuous clearance checks apply to a direct retry.
        path = [q_plan_start, q1] if direct_only else rrt_connect(q_plan_start, q1, bounds[:5], clear, check)
        segments = [
            *([(q0, q_plan_start, True)] if unfolded else []),
            *((a, b, False) for a, b in zip(path, path[1:], strict=False)),
        ]
    frames = [start.copy()]
    hz = int(settings.get("fps", PLAN_HZ))
    for a, b, env_only_seg in segments:
        span = float(np.max(np.abs(b - a)))
        count60, ramp = return_timing(span, settings["speed"], settings["acceleration"])
        count = max(1, int(math.ceil(count60 * hz / PLAN_HZ)))
        if len(frames) + count > 18000:
            raise PlanningError("轨迹过长，请调整速度或起姿")
        for i in range(1, count + 1):
            t = i / count
            fraction = return_progress(t, ramp)
            q = np.rint(a + (b - a) * fraction).astype(int)
            last = np.array(frames[-1][:5])
            if not clear(last, q, True, env_only=env_only_seg):
                hit = distance(q, env_only=env_only_seg)
                raise PlanningError(f"离散轨迹净距不足，已阻止执行：{hit[1:]}", hit)
            frames.append([*q.tolist(), grip])
    return {
        "frames": frames,
        "fps": hz,
        "kind": "direct" if (len(path) <= 2 and not unfolded) else "rrt",
        "duration_s": (len(frames) - 1) / hz,
        "min_clearance_mm": math.floor(minimum * 10000) / 10 if math.isfinite(minimum) else None,
    }


def plan_self_test_segment(
    world: CollisionWorld,
    start: list[int],
    target: list[int],
    limits: list,
    cancel: threading.Event,
    *,
    speed: float = 260.0,
    acceleration: float = 320.0,
    margin_mm: float = 5.0,
    fps: int = 20,
    allow_fold_return: bool = False,
) -> dict:
    """Plan one Follower self-test segment in MuJoCo at execution Hz (handles gripper-only and folded J3 return)."""
    margin = margin_mm / 1000.0
    hz = max(10, int(fps))
    a = np.array(start, dtype=int)
    b = np.array(target, dtype=int)
    span = float(np.max(np.abs(b - a)))
    if span == 0:
        return {"frames": [list(start)], "fps": hz, "kind": "direct", "duration_s": 0.0, "min_clearance_mm": 0.0}

    # Pure gripper open/close (J1..J5 unchanged)
    if np.array_equal(a[:5], b[:5]):
        hit = world.clearance(target)
        if hit[0] <= margin:
            raise PlanningError(f"夹爪目标净距不足：{hit[1]} / {hit[2]}", hit)
        count60, ramp = return_timing(span, speed, acceleration)
        count = max(1, int(math.ceil(count60 * hz / PLAN_HZ)))
        frames = [list(start)]
        for i in range(1, count + 1):
            if cancel.is_set():
                raise InterruptedError("规划已取消")
            q = np.rint(a + (b - a) * return_progress(i / count, ramp)).astype(int).tolist()
            frames.append(q)
        return {
            "frames": frames,
            "fps": hz,
            "kind": "direct",
            "duration_s": (len(frames) - 1) / hz,
            "min_clearance_mm": math.floor(hit[0] * 10000) / 10,
        }

    # Pure J3- fold-back return into folded start posture (keep strict external obstacle clearance)
    if allow_fold_return and world.clearance(target)[0] <= margin:
        env_hit = world.clearance(target, env_only=True)
        if env_hit[0] <= margin:
            raise PlanningError(f"回程外部净距不足：{env_hit[1]} / {env_hit[2]}", env_hit)
        count60, ramp = return_timing(span, speed, acceleration)
        count = max(1, int(math.ceil(count60 * hz / PLAN_HZ)))
        frames = [list(start)]
        min_env = env_hit[0]
        for i in range(1, count + 1):
            if cancel.is_set():
                raise InterruptedError("规划已取消")
            q = np.rint(a + (b - a) * return_progress(i / count, ramp)).astype(int).tolist()
            eh = world.clearance(q, env_only=True)
            if eh[0] <= margin:
                raise PlanningError(f"回程外部净距不足：{eh[1]} / {eh[2]}", eh)
            min_env = min(min_env, eh[0])
            frames.append(q)
        return {
            "frames": frames,
            "fps": hz,
            "kind": "direct",
            "duration_s": (len(frames) - 1) / hz,
            "min_clearance_mm": math.floor(min_env * 10000) / 10,
        }

    settings = {"speed": speed, "acceleration": acceleration, "margin_mm": margin_mm, "fps": hz}
    result = plan_motion(world, start, target, limits, settings, cancel)
    # Keep gripper aligned if caller ever passes a combined delta
    if start[5] != target[5] and len(result["frames"]) > 1:
        total = len(result["frames"]) - 1
        for idx, frame in enumerate(result["frames"]):
            frame[5] = int(round(start[5] + (target[5] - start[5]) * (idx / total)))
    return result
