"""Deterministic tabletop renderer and virtual servos. No physical IO or shared motor state."""

from __future__ import annotations

import math
import secrets
import threading
import time
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from . import color_vision as vision, fixed_vision, r1_tray, seg_perception, table_vision
from .board_model import PRINTED_MODELS, is_printed
from .bus_manager import default_urdf_calibration, qt, ticks_to_urdf_joints, v1_joint_limits
from .color_planner import ColorPlanner
from .color_task import FIXED_STEPS, OPEN_STEPS, ColorCycle, check_scene, encode, fresh_front, preflight
from .grasp_angles import choose, closing_axis
from .round_order import _FINGER_HALF_WIDTH_MM
from .table_geometry import PRINTED_DATUMS, R1_RELIEF_MM, R1_WING_MM, TIP_ABOVE_TCP_MM

PAINT = {
    "red": (34, 32, 194),
    "green": (62, 167, 38),
    "blue": (205, 58, 19),
    "yellow": (13, 194, 235),
    "white": (233, 233, 233),
    "brown": (48, 91, 149),
}
CONTEST_PAINT = {"green": (124, 156, 119), "red": (102, 64, 123), "brown": (190, 215, 220)}
# The virtual optical centre is fixed to the mount. R2 raises the physical
# print by 1 mm without moving that centre or changing the lens.
_CAMERA_Z_MM = 392.0
# (Principal x in the output frame, optical axis in mm from the print's left edge.)
_CENTRED = (320, 400)
# Scale the [16, 976) sensor crop to 640x480. Aim 50 mm farther right to keep
# the pick area clear of the reference patch, even in the shifted-camera trial.
_WIDE_LEFT = ((1280 / 2 - 16) * 640 / 960, 450)
_WIDE_FOCAL = 272.18
_WIDE_K1 = 0.010001


def _contest_paint(table: dict) -> dict:
    if table.get("contest_third") == "taupe":
        return {**CONTEST_PAINT, "brown": (87, 91, 98)}
    return CONTEST_PAINT


def _mid(bounds):
    return (np.asarray(bounds[:2]) + bounds[2:]) / 2


def _point(xy):
    return tuple(np.rint(xy).astype(int))


def _canvas(level: int = 100) -> np.ndarray:
    return np.full((480, 640, 3), level, np.uint8)


def _print_view(table: dict) -> tuple[float, float]:
    if is_printed(table) and table.get("camera", {}).get("wide_left") is True:
        return _WIDE_LEFT
    return _CENTRED


def _camera_pose(table: dict, focal: float) -> tuple[np.ndarray, float]:
    """Simulate the sight line independently of the operator's intrinsic calibration."""
    if table.get("corner") is None:
        return np.array([100, 0]), 650.0
    if is_printed(table):
        _, aim_x = _print_view(table)
        bounds, cut = PRINTED_DATUMS[table["board_model"]]
        return np.array([bounds[0] + aim_x, bounds[3] - 300]), _CAMERA_Z_MM - cut[2]
    left, _, _, top = table["board_bounds"]
    centre = np.array([left + 280, top - 250])
    # A larger blank border needs no zoom. Allow for the shifted-camera test
    # and the different object heights if the targets or tags are moved.
    height = 600.0 * focal / 465
    tags = table_vision._paper(table_vision._marks(table), table).reshape(-1, 2)
    for _, points, z in [("tags", tags, 0), *table_vision._zones(table)]:
        distance = np.max(np.abs(points - centre) * focal / [286, 222])
        height = max(height, float(distance) + z)
    return centre, height


@lru_cache(maxsize=8)
def _print_background(model: str, shift: float, missing: bool, view: tuple[float, float]) -> np.ndarray:
    """Project the actual print, independently of the tag coordinates supplied for recognition."""
    frontend = Path(__file__).resolve().parents[1] / "frontend"
    revision = PRINTED_MODELS[model]
    bounds, (right, depth, surface) = PRINTED_DATUMS[model]
    height = _CAMERA_Z_MM - surface
    path = frontend / f"src/assets/board-{revision}.png"
    if not path.exists():
        path = next((frontend / "dist/assets").glob(f"board-{revision}-*.png"), None)
    if not path:
        raise ValueError(f"缺少 {revision.upper()} 印刷底图，请更新 Studio 前端资源。")
    art = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    expected = round((bounds[3] - bounds[1]) * 3), round((bounds[2] - bounds[0]) * 3)
    if art is None or art.shape[:2] != expected:
        raise ValueError(f"{revision.upper()} 印刷底图应为 3 px/mm。")
    # Sub-pixel sampling retains the printed quiet zones and thin guide arcs.
    principal_x, aim_x = view
    f = _WIDE_FOCAL
    camera = np.array([[f, 0, principal_x], [0, f, 240], [0, 0, 1]])
    y, x = np.indices((960, 1280), dtype=np.float32)
    pixels = np.stack((x, y), axis=-1) / 2 - 0.25
    rays = cv2.undistortPoints(
        pixels.reshape(-1, 1, 2), camera, np.array([_WIDE_K1, 0, 0, 0, 0])
    ).reshape(pixels.shape)
    u = aim_x + (rays[..., 0] - shift / f) * height
    v = 300 + rays[..., 1] * height
    frame = cv2.remap(art, u * 3 - 0.5, v * 3 - 0.5, cv2.INTER_LINEAR, borderValue=(88,) * 3)
    slot = (u >= R1_WING_MM) & (u <= right) & (v >= 0) & (v <= depth)
    for cx in (R1_WING_MM + R1_RELIEF_MM, right - R1_RELIEF_MM):
        slot |= (u - cx) ** 2 + (v - depth) ** 2 <= R1_RELIEF_MM**2
    frame[slot] = 88
    frame[slot & (u >= right - 168) & (v <= depth)] = 125
    if missing:
        frame[(abs(u - 571) <= 31) & (abs(v - 276) <= 31)] = 222
    small = cv2.resize(frame, (640, 480), interpolation=cv2.INTER_AREA)
    return cv2.convertScaleAbs(small, alpha=175 / 222)


def _r1_background(shift: float, missing: bool, view: tuple[float, float] = _CENTRED) -> np.ndarray:
    """Keep the original R1 training fixture pinned to its own artwork."""
    return _print_background("u_r1", shift, missing, view)


def _tags(img, table, project, missing):
    if not hasattr(cv2, "aruco"):
        raise ValueError("OpenCV 缺少 ArUco 模块。")
    ar = cv2.aruco
    dictionary = ar.getPredefinedDictionary(ar.DICT_4X4_50)
    for i, corners in enumerate(table_vision._paper(table_vision._marks(table), table), 1):
        if missing and i == 9:
            continue
        quad = np.float32(project(corners))
        tile = ar.generateImageMarker(dictionary, i, 120)
        tile = cv2.copyMakeBorder(tile, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
        transform = cv2.getPerspectiveTransform(np.float32([[0, 0], [159, 0], [159, 159], [0, 159]]), quad)
        cv2.warpPerspective(
            cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR),
            transform,
            (640, 480),
            dst=img,
            borderMode=cv2.BORDER_TRANSPARENT,
        )


class _Feed:
    def __init__(self, render):
        self.stopped = threading.Event()
        self.render = render

    @property
    def timestamp(self):
        return time.perf_counter()

    def next_frame(self, after):
        image = self.render()
        return time.perf_counter(), image


class _Clock(threading.Event):
    def wait(self, timeout=None):
        # Virtual actuators have already settled at each endpoint.
        return self.is_set()


class TableSimulation:
    """Camera intrinsics and physical wrist scale are independent of the supplied estimated mapping."""

    def __init__(self, cfg, color="green", scenario="normal", seed=None):
        """Create a private virtual arm, camera frames and placement scenario."""
        requested = cfg
        if scenario == "angle":
            if not is_printed(cfg["table"]):
                raise ValueError("长条玉石选角演练仅适用于 R1 或 R2 实体板。")
            # These virtual angles never belong to the gateway's active survey.
            cfg = deepcopy(cfg)
            cfg["grasp_profiles"] = [
                {"roll_tick": cfg["roll_tick"] + delta, "hold_box": [164, 242, 307, 215], "verified": True}
                for delta in (-683, -341, 341, 683)
                if 1 <= cfg["roll_tick"] + delta <= 4094
            ]
        if scenario == "unfold":
            cfg = deepcopy(cfg)
            if not (cfg["table"].get("fixed_drop") and cfg["table"].get("corner")):
                raise ValueError("折叠起姿演练只适用于缺口底板定点抓放。")
            cfg["table"].setdefault("unfold", {"left_mm": 300, "height_mm": 500})
            cfg["table"]["start_ticks"] = [972, 3044, 1071, 2078, 2052, 1198]
        # Model the competition mount separately from the original coaxial
        # virtual camera. Never read the physical projection from an estimated
        # pixel supplied by the operator (a bad survey must still be testable).
        printed = is_printed(cfg["table"])
        angled = printed and cfg["table"].get("contest_stones")
        self.contact_uv = np.array([315.8, 396.4] if angled else [320., 240.])
        if printed and not angled and "contact_center" not in cfg["wrist"]:
            cfg = {**cfg, "wrist": {**cfg["wrist"], "contact_center": self.contact_uv.tolist()}}
        self.cfg = cfg
        self.segmenter = None
        self.table = cfg["table"]
        self.fixed = self.table.get("fixed_drop")
        self.color = color
        self.scenario = scenario
        # The measured jade is pale green, well below the legacy saturated-colour threshold.
        self.paint = (96, 106, 90) if self.fixed and color == "green" else PAINT[color]
        if self.table.get("contest_stones"):
            self.paint = _contest_paint(self.table).get(color, self.paint)
        self.q = list(self.table["start_ticks"])
        self.cal = default_urdf_calibration()
        # The fingers stop on the stone. Commanded ticks and feedback then diverge.
        self.width_mm = min(35.0, 2 * self.table["stone_radius_mm"])
        self.long_axis_deg = 62.0 if scenario == "angle" else 0.0
        if scenario == "angle":
            self.width_mm = min(30.0, self.width_mm)
        gap = self.cal["jaw_max_travel_m"] * 2000
        span = self.cal["gripper_closed_ticks"] - self.cal["gripper_open_ticks"]
        self.contact_tick = round(self.cal["gripper_closed_ticks"] - self.width_mm / gap * span)
        self.limits = v1_joint_limits({})
        self.shift = 16 if scenario == "shift" else 0
        # Extra descent-only camera bias in base XY. Positive X shifts
        # the physical TCP used for rendering toward +X, never the stone.
        self.wrist_bias_mm = [0.0, 0.0]
        # True virtual tool offset affects both the view and physical contact.
        self.tool_offset_mm = [-4.0, 2.0]
        self.pick = _mid(self.table["pick_bounds"])
        self.tray = None if self.fixed else _mid(self.table["place_bounds"])
        self.destination = np.array(self.fixed["xy"], dtype=float) if self.fixed else self.tray
        self.seed = None
        if scenario == "random":
            self.seed = seed if seed is not None else secrets.randbits(32)
            rng = np.random.default_rng(self.seed)
            for point, zone in [(self.pick, "pick_bounds"), (self.tray, "place_bounds")]:
                if point is None:  # A can move between rehearsals but B is selected by the operator.
                    continue
                bounds = np.array(self.table[zone])
                # Allow for pixel quantisation at the edges of the centre limits.
                pad = np.minimum(3.0, (bounds[2:] - bounds[:2]) * 0.1)
                point[:] = rng.uniform(bounds[:2] + pad, bounds[2:] - pad)
        self.drop = None
        self.grasped = False
        self._released_grip = False
        self.grasp_attempts = 0
        self._last_step = ""
        self.writes = 0
        self.release_count = 0
        self.release_cmd_count = 0
        self.actual_grasp_z: float | None = None
        self.release_events: list[dict] = []
        self.tray_paints: dict[int, tuple[int, int, int]] = {
            1: (116, 98, 111),
            2: (106, 112, 133),
            3: (96, 114, 105),
        }
        self.tray_missing: set[int] = set()
        self.tray_shift_mm: dict[int, tuple[float, float]] = {}
        self.tray_cover: dict[int, tuple[int, int, int]] = {}
        self.tray_stones: dict[int, list[dict]] = {}
        self.stones = []
        self.releases = []
        self.pick_error = None
        self.pick_eccentricity = None
        self.result = {
            "simulated": True,
            "phase": "idle",
            "step": "",
            "steps": FIXED_STEPS if self.fixed else OPEN_STEPS,
            "scan_id": "",
            "plan_id": "",
            "config": requested if scenario == "angle" else {**cfg, "wrist": requested["wrist"]},
            "color": color,
            "corrections": [],
            "drop_corrections": [],
            "auto_run": False,
            "contact": None,
            "recovery_count": 0,
            "recovery_message": "",
            "image": "",
            "wrist_image": "",
            "scene": None,
        }
        self.front = _Feed(self.render_front)
        self.wrist = _Feed(self.render_wrist)
        self.cancel = _Clock()

    def set_stones(self, stones: list[tuple[str, list[float]]]):
        """Load one persistent physical arrangement, independent of the requested colour order."""
        if not self.fixed or not stones or self.grasped or self.release_count:
            raise ValueError("仅能在定点演练开始前布置玉石。")
        palette = _contest_paint(self.table) if self.table.get("contest_stones") else {}
        self.stones = [
            {"color": color, "xy": np.array(xy, dtype=float), "paint": palette.get(color, PAINT[color])}
            for color, xy in stones
        ]
        self._focus(self.stones[0])

    def _focus(self, stone):
        self.active = stone
        self.color = stone["color"]
        self.pick = stone["xy"]
        self.paint = stone["paint"]
        self.long_axis_deg = stone.get("angle_deg", self.long_axis_deg)
        self.width_mm = stone.get("width_mm", self.width_mm)
        self.drop = None

    def _front_projection(self):
        """Return the physical projection used for both the objects and the shadow field."""
        # The fixed notched rig uses a wide-angle lens. Its actual optics must
        # stay independent of the calibration under test, including in a bad survey.
        wide = self.fixed and self.table.get("corner")
        focal, k1 = (_WIDE_FOCAL, _WIDE_K1) if wide else (465, 0)
        view = _print_view(self.table)
        principal_x, _ = view
        centre, height = _camera_pose(self.table, focal)

        def project(xy, z=0):
            uv = (xy - centre) * [1, -1] / (height - z)
            uv[..., 0] += self.shift / focal
            return [principal_x, 240] + focal * uv * (1 + k1 * np.sum(uv**2, axis=-1, keepdims=True))

        return project, focal, height

    def render_front(self):
        """Project board marks, stone and tray at their separate physical heights."""
        level = 175 if self.fixed else 100
        frame = _canvas(level)
        project, focal, height = self._front_projection()
        corner = self.table.get("corner")
        printed = is_printed(self.table)
        if printed:
            frame = _print_background(
                self.table["board_model"], self.shift, self.scenario == "occluded", _print_view(self.table)
            ).copy()
        elif corner is not None:
            left, bottom, right, top = self.table["board_bounds"]
            tip_x, tip_y = left + corner["width_mm"], top - corner["depth_mm"]
            shape = [
                [tip_x, top], [right, top], [right, bottom],
                [left, bottom], [left, tip_y], [tip_x, tip_y],
            ]
            frame.fill(70)
            surface = level if self.fixed else 115
            cv2.fillPoly(frame, [np.rint(project(np.array(shape))).astype(np.int32)], (surface,) * 3)
        left, _, _, top = self.table["board_bounds"]
        patches = {
            tuple(p["gray_board_mm"]) for p in self.table["profiles"].values() if p.get("gray_board_mm")
        }
        for u, v, width, depth in patches:
            a = project(np.array([left + u, top - v]))
            b = project(np.array([left + u + width, top - v - depth]))
            if corner is None:
                cv2.rectangle(frame, _point(a - 5), _point(b + 5), (125, 125, 125), -1)
            cv2.rectangle(frame, _point(a), _point(b), (100, 100, 100), -1)
        if not printed:
            _tags(frame, self.table, project, self.scenario == "occluded")

        def draw(xy, z, rad, color, shape=None):
            scale = focal / (height - z)
            center = _point(project(xy, z))
            if self.fixed and (color == self.paint or self.stones):
                width = (shape or {}).get("width_mm", self.width_mm)
                angle = (shape or {}).get("angle_deg", self.long_axis_deg)
                axes = _point(np.array([rad, width / 2]) * scale)
                cv2.ellipse(frame, center, axes, -angle, 0, 360, color, -1)
            else:
                cv2.circle(frame, center, round(rad * scale), color, -1)

        h = self.table["stone_height_mm"] if self.fixed else self.table["rim_height_mm"]
        physical_trays = (
            r1_tray.resolve_trays(self.table, require_confirmed=False)
            if r1_tray.enabled(self.table)
            else ()
        )
        if physical_trays:
            for spec in physical_trays:
                if spec.id in self.tray_missing:
                    continue
                shift = self.tray_shift_mm.get(spec.id, (0.0, 0.0))
                center_xy = np.array([spec.xy[0] + shift[0], spec.xy[1] + shift[1]], dtype=float)
                bowl_bgr = self.tray_paints.get(spec.id, (112, 104, 118))
                rim_scale = focal / (height - spec.rim_height_mm)
                rim_uv = _point(project(center_xy, spec.rim_height_mm))
                cv2.circle(frame, rim_uv, round(spec.outer_radius_mm * rim_scale), bowl_bgr, -1)
                # Subtle inner concave wall shading around the flat bottom.
                inner_bgr = tuple(max(36, int(c - 6)) for c in bowl_bgr)
                cv2.circle(frame, rim_uv, round(spec.bottom_radius_mm * rim_scale), inner_bgr, -1)
                if spec.id in self.tray_cover:
                    half_px = round(spec.outer_radius_mm * rim_scale)
                    x0, y0 = max(0, rim_uv[0] - half_px), max(0, rim_uv[1] - half_px)
                    x1, y1 = min(640, rim_uv[0] + half_px), min(480, rim_uv[1] + half_px)
                    frame[y0:y1, x0:x1] = self.tray_cover[spec.id]
                for occupant in self.tray_stones.get(spec.id, ()):
                    occ_z = spec.vision_floor_mm + self.table["stone_height_mm"]
                    occ_r = occupant.get("radius_mm", self.table["stone_radius_mm"])
                    occ_xy = np.asarray(occupant.get("xy", center_xy), dtype=float)
                    draw(occ_xy, occ_z, occ_r, occupant["paint"], occupant)
        if self.tray is not None:
            draw(self.tray, h, self.table["tray_radius_mm"], self.paint)
            draw(self.tray, h, self.table["inner_radius_mm"], (100, 100, 100))
        elif self.scenario == "occupied":
            draw(self.destination, h, 15, (60, 60, 60))
        step = self.result["step"]
        for stone in self.stones:
            if stone is not self.active:
                stone_z = h
                if physical_trays:
                    for spec in physical_trays:
                        if math.hypot(stone["xy"][0] - spec.xy[0], stone["xy"][1] - spec.xy[1]) <= spec.outer_radius_mm:
                            stone_z = spec.vision_floor_mm + self.table["stone_height_mm"]
                            break
                draw(stone["xy"], stone_z, self.table["stone_radius_mm"], stone["paint"], stone)
        if not self.grasped and self.drop is None:
            draw(self.pick, self.table["stone_height_mm"], self.table["stone_radius_mm"], self.paint)
            if self.scenario == "loaded" and step == "移至预抓高度":
                draw(
                    self.pick, self.table["stone_height_mm"], self.table["stone_radius_mm"] + 6, (85, 85, 85)
                )
        elif self.drop is not None:
            drop_z = self.table["stone_height_mm"]
            if physical_trays:
                for spec in physical_trays:
                    if math.hypot(self.drop[0] - spec.xy[0], self.drop[1] - spec.xy[1]) <= spec.outer_radius_mm:
                        drop_z = spec.vision_floor_mm + self.table["stone_height_mm"]
                        break
            draw(self.drop, drop_z, self.table["stone_radius_mm"], self.paint)
            if self.scenario == "covered":
                draw(self.destination, h, 40 if self.fixed else self.table["inner_radius_mm"], (55, 55, 55))
        elif self.grasped and self.scenario in {"loaded", "sticky"}:
            x, y, z = self.planner.tcp(self.q)
            z -= (corner or {}).get("surface_z_mm", 0)
            draw(np.array([x, y]) + self.sag(), z, self.table["stone_radius_mm"], self.paint)
        if self.scenario == "dark":
            return (frame * 0.31).astype(np.uint8)
        return frame

    def render_wrist(self):
        """Render relative motion, including a possible loss of grip."""
        frame = _canvas(175 if self.fixed else 100)
        step = self.result["step"]
        # Neutral textured jaws give the focus check real edges even for isoluminant stones.
        for x in ((144, 472) if self.fixed and not self.grasped else (218, 398)):
            cv2.rectangle(frame, (x, 185), (x + 24, 295), (35, 35, 35), -1)
            for y in range(192, 294, 12):
                cv2.line(frame, (x + 4, y), (x + 20, y), (145, 145, 145), 2)
        if self.cfg.get("grasp_profiles"):
            # Only the jaw assembly turns with J5. The camera is fixed on link4.
            roll = math.degrees(ticks_to_urdf_joints(self.q, self.cal)["joint5"])
            frame = cv2.warpAffine(frame, cv2.getRotationMatrix2D((320, 240), -roll, 1), (640, 480),
                                   borderMode=cv2.BORDER_REPLICATE)
        if self.scenario == "slip" and step == "松爪前复核":
            cv2.line(frame, (10, 320), (630, 320), (20, 20, 20), 5)
            return frame
        pos = np.array([320, 240])
        scale = 0.2
        if hasattr(self, "planner"):
            position = self.planner.tcp(self.q)
            tcp = np.array(position[:2], dtype=float)
            survey = self.cfg["pick_z"] + self.cfg["hover_mm"]
            yaw = ticks_to_urdf_joints(self.q, self.cal)["joint1"]
            c, s = math.cos(yaw), math.sin(yaw)
            rot = np.array([[c, -s], [s, c]])
            # Independent forward projection for both pickup and placement.
            # Image right is -tangent, down is -radial on the competition mount.
            mounted = is_printed(self.table) and self.table.get("contest_stones")
            axes = np.array([[-s, -c], [-c, s]]) if mounted else np.array([[c, -s], [-s, -c]])
            if self.fixed and self.drop is not None and step in {"夹爪复核落点", "确认脱爪"}:
                # Project the simulated resting position, including sag or a missed drop.
                # For physical trays resting on floor F, standoff matches pick_z + hover_mm + F.
                drop_survey = survey
                if r1_tray.enabled(self.table):
                    trays = r1_tray.resolve_trays(self.table, require_confirmed=False)
                    spec = next((t for t in trays if t.color == self.color), None)
                    if spec is None and trays:
                        spec = min(trays, key=lambda t: math.hypot(self.drop[0] - t.xy[0], self.drop[1] - t.xy[1]))
                    if spec is not None:
                        drop_survey = survey + spec.vision_floor_mm
                scale *= 1 + (position[2] - drop_survey) / 100
                uv = pos + axes @ (self.drop - tcp) / scale
                radii = _point(np.array([self.table["stone_radius_mm"], self.width_mm / 2]) / scale)
                cv2.ellipse(frame, _point(uv), radii, 0, 0, 360, self.paint, -1)
            descending = (
                is_printed(self.table)
                and step in {"下降至观察高度", "近距复核", "下降抓取"}
            )
            if step == "夹爪视觉纠偏" or descending:
                physical = tcp + self.tool_offset_mm
                if descending:
                    # Independent of the estimated wrist matrix. A close
                    # stone may cross the bottom edge before the pads close.
                    scale *= 1 + (position[2] - survey) / 260
                    physical += self.wrist_bias_mm
                    fraction = np.clip((survey - position[2]) / self.cfg["hover_mm"], 0.0, 1.0)
                    pos = pos + fraction * (self.contact_uv - pos)
                if self.stones and not self.grasped:
                    if not descending:
                        # Bind only at hover. A neighbour cannot become the
                        # active target just because the descending tool drifts.
                        self._focus(min(self.stones, key=lambda obj: math.dist(obj["xy"], tcp)))
                    for stone in self.stones:
                        if stone is not self.active:
                            uv = pos + axes @ (stone["xy"] - physical) / scale
                            cv2.circle(frame, _point(uv), round(self.table["stone_radius_mm"] / scale), stone["paint"], -1)
                pos = pos + axes @ (self.pick - physical) / scale
            if self.tray is not None and step in ("带载视觉纠偏", "松爪前复核"):
                scale = 0.25 if step == "带载视觉纠偏" else 0.2
                uv = pos + rot @ (self.tray - (tcp + self.sag())) / [scale, -scale]
                cv2.circle(frame, _point(uv), round(self.table["tray_radius_mm"] / scale), self.paint, -1)
                cv2.circle(
                    frame, _point(uv), round(self.table["inner_radius_mm"] / scale), (100, 100, 100), -1
                )
        # Once a fixed-point transfer begins, a dropped stone must not reappear at
        # the centre of the wrist image just because the arm has reached B.
        over_stone = (
            step in {"", "移至预抓高度", "夹爪视觉纠偏", "下降至观察高度", "近距复核", "下降抓取", "合爪前预检"}
            if self.fixed
            else step not in {"提起核验", "确认脱爪", "移出盘面", "复核落点"}
        )
        if self.grasped or over_stone:
            radius = round(self.table["stone_radius_mm"] / scale)
            if self.fixed and self.grasped:
                # Only the patch visible between the two finger pads remains in view.
                radius = min(radius, 45)
                if is_printed(self.table):
                    # The printed-board draft views the lifted stone below the aiming crosshair.
                    # Keep this independent of the operator's hold_box under test.
                    pos = np.array([318, 350])
            if self.scenario in ("angle", "stress") and not self.grasped and hasattr(self, "planner"):
                axes = (radius, round(self.width_mm / (2 * scale)))
                cv2.ellipse(frame, _point(pos), axes, -self.long_axis_deg - math.degrees(yaw), 0, 360, self.paint, -1)
            else:
                cv2.circle(frame, _point(pos), radius, self.paint, -1)
        return frame

    def sag(self):
        """Return the simulated lateral load shift in millimetres."""
        return np.array([5.0, -2.0])  # lateral deflection after grasp, not visible to encoders

    def get_calibration(self):
        """Use the reference URDF calibration only."""
        return self.cal

    def pick_valid(self, ev):
        """Accept only this simulation’s cancellation token."""
        return ev is self.cancel and not ev.is_set()

    def sort_read(self):
        """Return a copy of the virtual encoder readings."""
        return self.q.copy()

    def release(self):
        """Record the release at the opening pose, before any retreat or lateral movement."""
        self.release_cmd_count += 1
        tcp_now = np.array(self.planner.tcp(self.q), dtype=float) if hasattr(self, "planner") else np.zeros(3)
        event: dict = {
            "color": self.color,
            "command_write": self.writes,
            "detached_write": None,
            "detached": False,
            "tcp_at_release": tcp_now.round(3).tolist(),
            "grasp_z_actual": self.actual_grasp_z,
            "drop_xy": None,
            "tray_xy": self.destination.tolist() if self.destination is not None else None,
            "slot_id": None,
            "radial_offset_mm": None,
            "independent_rim_clearance_mm": None,
            "independent_contained": None,
        }
        tray_spec = None
        if r1_tray.enabled(self.table):
            trays = r1_tray.resolve_trays(self.table, require_confirmed=False)
            tray_spec = next((t for t in trays if t.color == self.color), None)
            if tray_spec is None and trays:
                tray_spec = min(trays, key=lambda t: math.hypot(tcp_now[0] - t.xy[0], tcp_now[1] - t.xy[1]))
            if tray_spec is not None:
                event["slot_id"] = tray_spec.id
                event["tray_xy"] = list(tray_spec.xy)
        if self.scenario == "sticky":
            self.release_count += 1
            self.release_events.append(event)
            return
        self.release_count += 1
        self.grasped = False
        self.drop = tcp_now[:2] + self.sag()
        if self.fixed and self.scenario in ("outside", "rim"):
            if tray_spec is not None and self.scenario == "rim":
                rim_dx = max(12.0, tray_spec.inner_radius_mm - self.table["stone_radius_mm"] + 2.5)
                self.drop += [rim_dx, 0]
            else:
                self.drop += [75 if self.scenario == "outside" else 35, 0]
        elif self.scenario == "outside":
            self.drop += [self.table["tray_radius_mm"] + 2 * self.table["stone_radius_mm"], 0]
        elif self.scenario == "rim":
            self.drop += [self.table["inner_radius_mm"], 0]
        event["detached"] = True
        event["detached_write"] = self.writes
        event["drop_xy"] = self.drop.round(3).tolist()
        if tray_spec is not None:
            g_actual = self.cfg["pick_z"] if self.actual_grasp_z is None else self.actual_grasp_z
            radial_err = math.hypot(self.drop[0] - tray_spec.xy[0], self.drop[1] - tray_spec.xy[1])
            # Independent ground-truth geometric computation (does not call r1_tray checker).
            event["radial_offset_mm"] = round(radial_err, 3)
            event["independent_rim_clearance_mm"] = round(float(tcp_now[2] - g_actual - tray_spec.rim_height_mm), 3)
            event["independent_contained"] = bool(radial_err + self.table["stone_radius_mm"] <= tray_spec.inner_radius_mm)
        self.release_events.append(event)
        if self.stones:
            self.releases.append((self.color, self.pick.tolist(), self.drop.tolist()))
            self.active["xy"] = self.drop.copy()

    def _jaw_span(self) -> tuple[np.ndarray, float]:
        """Project the simulated stone at the actual wrist angle, independent of vision."""
        axis = closing_axis(self.planner, self.q)
        theta = math.atan2(axis[1], axis[0]) - math.radians(self.long_axis_deg)
        return axis, math.hypot(
            2 * self.table["stone_radius_mm"] * math.cos(theta), self.width_mm * math.sin(theta)
        )

    def _within_jaws(self, xy: np.ndarray) -> bool:
        """Check the approved tool offset against the virtual stone, not the detected mask."""
        delta = xy - self.pick
        self.pick_eccentricity = math.hypot(*delta)
        self.pick_error = self.pick_eccentricity
        if not is_printed(self.table):
            return self.pick_error <= 2.5
        plan = (self.planner.grasp_plan or {}) if self.cfg.get("adaptive_pick") else {}
        offset = plan.get("offset_mm", [0.0, 0.0])
        self.pick_error = math.dist(delta, offset)
        if not math.hypot(*offset) <= 3.0:
            return False
        # Independent of the controller's visual tolerance. The stone must
        # fit inside the open gap, overlap both pads and straddle the pinch.
        axis, width = self._jaw_span()
        opening = self.cal["jaw_max_travel_m"] * 1000
        along_pad = abs(float(delta @ [-axis[1], axis[0]]))
        return (
            abs(float(delta @ axis)) + width / 2 < opening
            and along_pad < _FINGER_HALF_WIDTH_MM
            and self.pick_eccentricity < min(self.table["stone_radius_mm"], self.width_mm / 2)
        )

    def fixed_feedback(self, step: str, goal: list[int]) -> list[int]:
        """Apply a single A→B setpoint to the virtual jaws, including obstructed readback."""
        self.q = list(goal)
        if step == "合爪" and self._last_step != step:
            self.grasp_attempts += 1
            if self.cfg.get("grasp_profiles") or self.cfg.get("adaptive_pick"):
                _, width = self._jaw_span()
                span = self.cal["gripper_closed_ticks"] - self.cal["gripper_open_ticks"]
                self.contact_tick = round(self.cal["gripper_closed_ticks"] -
                                          width / (self.cal["jaw_max_travel_m"] * 2000) * span)
            if self.scenario == "miss_once" and self.grasp_attempts == 1:
                # The first pinch pushes the stone away. Both cameras now see its new centre.
                self.pick += [8.0, 0.0]
        self._last_step = step
        if self.grasped:
            # Several successive frames can command fully open. A stuck stone
            # remains visible after that one release even with the jaws open.
            if self._released_grip:
                return self.q.copy()
            if step != "松爪" and goal[5] < self.contact_tick:
                raise RuntimeError("模拟夹爪意外张开。")
            self.q[5] = min(goal[5], self.contact_tick)
            if step == "松爪" and goal[5] == self.cfg["open_tick"]:
                self._released_grip = True
                self.release()
        elif step == "合爪":
            if self.scenario == "blocked":
                # A jam near full open cannot be a valid grip on the test stone.
                self.q[5] = min(goal[5], self.cfg["open_tick"] + 10)
            elif goal[5] >= self.contact_tick:
                x, y, z = self.planner.tcp(self.q)
                fits = self._within_jaws(np.array([x, y]) + self.tool_offset_mm)
                surface = (self.table.get("corner") or {}).get("surface_z_mm", 0)
                tip = z + TIP_ABOVE_TCP_MM - surface
                if (
                    self.scenario != "empty"
                    and not (self.scenario == "miss_once" and self.grasp_attempts == 1)
                    and fits
                    and 0 < tip < self.table["stone_height_mm"]
                ):
                    self.grasped = True
                    self.actual_grasp_z = float(z)
                    self._released_grip = False
                    self.q[5] = self.contact_tick
        return self.q.copy()

    def sort_segment(self, frames, guard, feedback):
        """Follow sampled targets and derive the release position from the simulated TCP."""
        step = self.result["step"]
        for i, q in enumerate(frames[1:], 1):
            guard()
            if self.fixed:
                self.fixed_feedback(step, q)
            else:
                if self.grasped and not self.release_count and step != "松爪" and q[5] != self.cfg["close_tick"]:
                    raise RuntimeError("模拟夹爪意外张开。")
                self.q = list(q)
            self.writes += 1
            if i % 3 == 0:
                feedback(q, self.q)
        if self.fixed:
            return
        if step == "合爪":
            self.grasp_attempts += 1
            xy = np.array(self.planner.tcp(self.q)[:2])
            self.pick_error = float(np.linalg.norm(xy + self.tool_offset_mm - self.pick))
            if self.pick_error > 2.5:
                raise ValueError("模拟未抓住原石。")
            self.grasped = True
        if step == "松爪":
            self.release()

    def run(self, *, allow_folded_open: bool = False):
        """Exercise production perception and planning against virtual feedback."""
        result = self.result
        try:
            sample = fresh_front(self.front, self.cfg)
            raw = table_vision.raw_frame(sample)
            result.update(raw_image=encode(raw), image=encode(raw))
            img, rt, board, quality = table_vision.prepare_front(sample, self.cfg)
            seg_perception.apply(self.segmenter, sample, img, rt, board, quality)
            scene = vision.scan(img, rt, self.color)
            result.update(
                scene=scene,
                board=board,
                quality=quality,
                image=encode(img),
                mask_image=encode(vision.pick_pixels(img, self.color, rt).astype(np.uint8) * 255),
            )
            result["initial"] = {"image": result["image"], "scene": scene}
            check_scene(scene, cfg=self.cfg)
            if self.fixed and (
                issue := fixed_vision.target_issue(self.table, fixed_vision.observed_slots(img, rt))
            ):
                raise ValueError(issue)
            home = qt.load_sorting_config()["poses"].get("home") if is_printed(self.table) else None
            self.planner = ColorPlanner(self.cal, self.limits, None, self.cfg, home=home)
            self.planner, _ = choose(self.planner, self.q.copy(), scene, lambda: None, board, preflight)
            result["grasp_plan"] = self.planner.grasp_plan
            result["path_summary"] = self.planner.path_summary
            cycle = ColorCycle(
                self,
                self.planner,
                self.planner.cfg,
                deepcopy(scene),
                self.color,
                self.cancel,
                result.update,
                lambda: None,
                self.front,
                self.wrist,
                board,
                allow_folded_open=allow_folded_open,
            )
            cycle.segmenter = self.segmenter
            cycle.run(self.q.copy())
            message = (
                "离线演练完成，已复核 A 点取走和 B 点放下。"
                if self.fixed else "离线演练完成，已按模拟释放位置复核落盘。"
            )
            if self.fixed and not self.release_count:
                message = "离线演练动作结束，模拟器未检测到玉石落盘。"
            result.update(phase="completed", message=message, possible_load=False)
        except (ValueError, RuntimeError, cv2.error) as error:
            if not result.get("raw_image"):
                # A failed burst can reject the board before a sample is returned.
                # Keep the simulated obstruction visible for the operator.
                image = encode(self.render_front())
                result.update(raw_image=image, image=image)
            result.update(phase="error", message=f"离线演练停止 · {error}")
        result["simulation"] = {
            "writes": self.writes,
            "scenario": self.scenario,
            "release_count": self.release_count,
            "grasp_attempts": self.grasp_attempts,
            "seed": self.seed,
            "pick_xy": self.pick.tolist(),
            "tray_xy": None if self.fixed else self.tray.tolist(),
            "destination_xy": self.destination.tolist(),
            "pick_error_mm": self.pick_error,
            "pick_eccentricity_mm": self.pick_eccentricity,
            "release_error_mm": None if self.drop is None else math.dist(self.drop, self.destination),
        }
        return result
