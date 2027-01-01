"""Colour measurements for the R1 competition specimens, after neutral calibration.

The three keys are stable destination identifiers. No pixel locations, stone
positions or projected sizes from the calibration photograph are used.
"""

from __future__ import annotations

import cv2
import numpy as np

from .board_model import is_printed

# Bounds in OpenCV HSV and Lab. The warm ivory has a small positive b*,
# unlike neutral board, white specular stripes, and the green stone's veins.
_RANGES = {
    "green": ((44, 20, 34), (86, 255, 250), (0, 0, 0), (255, 124, 255)),
    "red": ((135, 55, 30), (173, 255, 255), (0, 137, 0), (255, 255, 134)),
    "brown": ((10, 13, 65), (39, 79, 254), (0, 122, 132), (255, 135, 255)),
    "taupe": ((0, 9, 35), (25, 60, 125), (0, 126, 129), (255, 136, 140)),
}
_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def enabled(cfg: dict | None) -> bool:
    table = (cfg or {}).get("table") or {}
    return is_printed(table) and bool(table.get("contest_stones"))


def pigment(cfg: dict, color: str) -> str:
    """Keep the third destination's identifier stable when changing specimens."""
    if color == "brown" and cfg["table"].get("contest_third") == "taupe":
        return "taupe"
    return color


def direct(frame: np.ndarray, hsv: np.ndarray, color: str) -> np.ndarray:
    """Original chromatic evidence. Preserve holes for the wrist split check."""
    lo, hi, low_lab, high_lab = _RANGES[color]
    candidate = cv2.inRange(hsv, lo, hi)
    if color == "taupe":
        # Exclude dark neutral shadows, printed black fiducials and cool edges.
        candidate[cv2.subtract(frame[:, :, 2], frame[:, :, 0]) < 4] = 0
    return candidate & cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_BGR2LAB), low_lab, high_lab)


def wrist_pick(
    frame: np.ndarray, hsv: np.ndarray, color: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """R1, board-balanced pickup only. Return silhouette, lit support and unfiltered evidence."""
    hue, sat, value = cv2.split(hsv)
    b, g, r = cv2.split(frame.astype(np.int16))
    if color == "green":
        # The neutral gain can push grey board pixels across the overhead
        # HSV boundary. Require signed channel separation even in pale jade.
        a = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)[:, :, 1]
        pigment = (
            (hue >= 44) & (hue <= 86) & (value >= 12) & (value <= 250)
            & (g - r >= 8) & (g >= b) & ((sat >= 60) | ((a <= 120) & (g - r >= 16)))
        )
        # Under the fingers, clipping of both other channels makes Lab nearly
        # neutral. Such pixels alone cannot seed a stone.
        pigment |= (g <= 20) & (g - r >= 3) & (g - b >= 3) & (g >= 2 * (r + b))
        median = 5
    elif color == "red":
        # Shaded rose crosses OpenCV's 179 -> 0 hue boundary when both B
        # and G clip. Confine the extension to dark, saturated red pixels.
        pigment = direct(frame, hsv, color) != 0
        pigment |= (
            ((hue >= 135) | (hue <= 8)) & (sat >= 80)
            & (value >= 6) & (value <= 105) & (r - g >= 6)
        )
        median = 3
    else:
        raise ValueError("Unsupported wrist pigment")

    # Filtering proposes the boundary only. The split and centre checks
    # still see the original pixels, including single-pixel gaps and holes.
    evidence = pigment.astype(np.uint8) * 255
    silhouette = cv2.morphologyEx(cv2.medianBlur(evidence, median), cv2.MORPH_CLOSE, _KERNEL, iterations=3)
    silhouette = cv2.morphologyEx(silhouette, cv2.MORPH_OPEN, _KERNEL)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(silhouette)
    lit = pigment & (value >= 30)
    # Require independent bright support in *each* component. Dark jaw noise
    # and nearly black shadows cannot borrow the stone's colour elsewhere.
    seeds = np.bincount(labels[lit], minlength=count)
    keep = seeds >= 0.20 * stats[:, cv2.CC_STAT_AREA]
    keep[0] = False
    silhouette = (keep.astype(np.uint8) * 255)[labels]
    return silhouette, silhouette & (lit.astype(np.uint8) * 255), evidence


def mask(frame: np.ndarray, hsv: np.ndarray, color: str, *, overhead: bool) -> np.ndarray:
    pixels = direct(frame, hsv, color)
    pixels = cv2.morphologyEx(pixels, cv2.MORPH_CLOSE, _KERNEL, iterations=2 if overhead else 1)
    pixels = cv2.morphologyEx(pixels, cv2.MORPH_OPEN, _KERNEL)
    if color == "green" and overhead and pixels.any():
        # Heal narrow pale-green mineral vein notches strictly inside a single
        # stone without bridging neutral board pixels between separate stones.
        closed = cv2.morphologyEx(
            pixels, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1
        )
        gap = (closed > 0) & (pixels == 0)
        if gap.any():
            lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
            b, g, r = cv2.split(frame.astype(np.int16))
            vein = (lab[:, :, 1] <= 125) & (g - r >= 3) & (hsv[:, :, 2] < 135)
            pixels = pixels.copy()
            pixels[gap & vein] = 255
    if color not in ("brown", "taupe"):
        return pixels
    # A hard brightness cut at the edge would slice the shadowed side off
    # ivory. Require a bright (or dark) core in each connected component.
    if overhead:
        pixels = cv2.medianBlur(pixels, 3)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(pixels)
    level = hsv[:, :, 2]
    core = level >= 116 if color == "brown" else level <= 108
    seeds = np.bincount(labels[core & (pixels != 0)], minlength=count)
    keep = seeds >= 0.15 * stats[:, cv2.CC_STAT_AREA]
    keep[0] = False
    return (keep.astype(np.uint8) * 255)[labels]


def _dark_shapes(tile: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
    dark = cv2.inRange(gray, 36, 105)
    dark[np.ptp(tile, axis=2) > 24] = 0
    return cv2.morphologyEx(dark, cv2.MORPH_OPEN, _KERNEL)


def _warm_step(tile: np.ndarray, core: np.ndarray, ring: np.ndarray, *, wide_left: bool = False) -> bool:
    """Low saturation makes hue jump across 0/180. Compare signed channels locally."""
    b, g, r = cv2.split(tile.astype(np.int16))
    warmth = r - b
    center = np.median(warmth[core])
    red_green = r - g
    green_gap = np.median(red_green[core])
    gray = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
    level, surround = np.median(gray[core]), np.median(gray[ring])
    if not (52 <= level <= 96 and surround - level >= 42):
        return False
    board_cast = np.median(warmth[ring])
    if center < 3 or green_gap < 3 or center - board_cast < 5:
        # MJPG subsamples chroma. Compare both signed red gaps with the
        # board cast scaled to the darker core's luminance. Equal tint on a
        # shadow and the surrounding board is not evidence of a taupe stone.
        if not wide_left or not (2 <= center <= 10 and 2 <= green_gap <= 12):
            return False
        scale = level / surround
        blue_step = center - scale * board_cast
        green_step = green_gap - scale * np.median(red_green[ring])
        if (center < 4 and green_gap < 3) or min(blue_step, green_step) < 1.9 or blue_step + green_step < 5:
            return False
    # Diffuse shadows can be stable over time. Require a steep dark edge
    # around the current core even in the two earlier exposures.
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, scale=1 / 8)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, scale=1 / 8)
    edge = cv2.dilate(core.astype(np.uint8), _KERNEL, iterations=2)
    boundary = edge != cv2.erode(edge, _KERNEL)
    return bool(np.median(cv2.dilate(cv2.magnitude(dx, dy), _KERNEL)[boundary]) >= 16)


def recover_taupe(frame: np.ndarray, pixels: np.ndarray, history: tuple, *, wide_left: bool = False) -> None:
    """Complete weak pigment only inside the registered overhead pick crop.

    Require a sharp, closed dark shape with local red contrast in all three
    exposures. Keep only current pixels, never an average of past silhouettes.
    """
    x, y, previous = history
    if len(previous) != 2 or previous[0].shape != previous[1].shape or min(x, y) < 0:
        return
    h, w = previous[0].shape[:2]
    current = frame[y:y + h, x:x + w]
    if current.shape != previous[0].shape:
        return
    target = pixels[y:y + h, x:x + w]
    dark = _dark_shapes(current)
    for contour in cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        u, v, width, height = cv2.boundingRect(contour)
        if min(width, height) < 9 or min(u, v, w - u - width, h - v - height) < 5:
            continue
        region = np.s_[v - 5:v + height + 5, u - 5:u + width + 5]
        shape = np.zeros_like(dark[region])
        cv2.drawContours(shape, [contour], -1, 255, -1, offset=(5 - u, 5 - v))
        core = cv2.erode(shape, _KERNEL, iterations=2) != 0
        ring = (cv2.dilate(shape, _KERNEL, iterations=4) - cv2.dilate(shape, _KERNEL, iterations=2)) != 0
        if not core.any() or not ring.any():
            continue
        # In wide mode JPEG colour blocks may fill the centre but cut off
        # one end. Only skip reconstruction if the silhouette is covered.
        coverage = shape != 0 if wide_left else core
        if np.mean(target[region][coverage] != 0) >= 0.8:
            continue
        for tile in (current, *previous):
            crop = tile[region]
            if not _warm_step(crop, core, ring, wide_left=wide_left):
                break
            observed = _dark_shapes(crop)
            if not observed[core].all() or (
                cv2.countNonZero(observed & shape) < 0.85 * cv2.countNonZero(observed | shape)
            ):
                break
        else:
            target[region] |= shape & dark[region]


def _taupe_core(crop: np.ndarray, core: np.ndarray, ring: np.ndarray) -> bool:
    """A dark *warm* centre distinct from ink and from a neutral board shadow."""
    raw = direct(crop, cv2.cvtColor(crop, cv2.COLOR_BGR2HSV), "taupe")
    warmth = crop[:, :, 2].astype(np.int16) - crop[:, :, 0]
    return bool(
        np.mean(raw[core] > 0) >= 0.80
        and np.mean(raw[ring] > 0) <= 0.10
        and np.median(warmth[core]) - np.median(warmth[ring]) >= 5
    )


def _neighbourhood(image: np.ndarray, contour: np.ndarray) -> tuple | None:
    """Sample the eroded interior and a disjoint ring outside the silhouette."""
    x, y, w, h = cv2.boundingRect(contour)
    margin = 5
    if min(x, y, image.shape[1] - x - w, image.shape[0] - y - h) < margin or min(w, h) < 9:
        return None
    left, top = x - margin, y - margin
    crop = image[top:y + h + margin, left:x + w + margin]
    shape = np.zeros(crop.shape[:2], np.uint8)
    cv2.drawContours(shape, [contour], -1, 255, -1, offset=(-left, -top))
    core = cv2.erode(shape, _KERNEL, iterations=2) != 0
    ring = (cv2.dilate(shape, _KERNEL, iterations=4) - cv2.dilate(shape, _KERNEL, iterations=2)) != 0
    if not core.any() or not ring.any():
        return None
    return crop, shape, core, ring, left, top


def same_board_tint(image: np.ndarray, contour: np.ndarray) -> bool:
    """Detect a brightness-only change even when a warm cast passes the direct HSV mask."""
    region = _neighbourhood(image, contour)
    if region is None:
        return False
    crop, _, core, ring, _, _ = region
    inside = np.median(crop[core], axis=0)
    outside = np.median(crop[ring], axis=0)
    if outside.mean() <= inside.mean():
        return False
    # Compare all channel differences after matching the board's intensity.
    # Allow for rounding to 8-bit MJPG samples.
    return bool(np.ptp(inside - outside * (inside.mean() / outside.mean())) < 1.5)


def supported(
    image: np.ndarray, contour: np.ndarray, color: str, history: tuple | None, *, wrist: bool = False,
    wrist_evidence: np.ndarray | None = None,
) -> bool:
    """Check a weak edge against surrounding board and recent independent exposures.

    Pale jade can have very little luminance contrast. A local chromatic step
    is more useful here than a global reduction in the sharpness threshold.
    """
    taupe = color == "taupe"
    if color not in ("green", "brown", "taupe") or (not wrist and history is None) or (taupe and wrist):
        return False
    region = _neighbourhood(image, contour)
    if region is None:
        return False
    crop, shape, core, ring, left, top = region
    if taupe:
        # MJPEG subsamples chroma. On a small dark stone, test the luminance
        # step independently from the original pigment in all three views.
        if not _taupe_core(crop, core, ring):
            return False
        axis = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
        contrast = np.median(axis[ring]) - np.median(axis[core])
        if contrast < 28:
            return False
        min_slope = max(9, 0.18 * contrast)
    else:
        # Keep weak-edge validation on the same unfiltered evidence as the
        # split check, even when the overhead palette also matches the board.
        if wrist and wrist_evidence is not None:
            raw = wrist_evidence[top : top + crop.shape[0], left : left + crop.shape[1]]
        else:
            raw = direct(crop, cv2.cvtColor(crop, cv2.COLOR_BGR2HSV), color)
        if np.mean(raw[core] > 0) < 0.76 or np.mean(raw[ring] > 0) > 0.10:
            return False
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
        axis = lab[:, :, 1 if color == "green" else 2].astype(np.float32)
        difference = np.median(axis[core]) - np.median(axis[ring])
        if (difference if color == "brown" else -difference) < 4:
            return False
        min_slope = max(0.75, 0.135 * abs(difference))
    # Measure edge steepness relative to the stone's own contrast.
    dx = cv2.Sobel(axis, cv2.CV_32F, 1, 0, scale=1 / 8)
    dy = cv2.Sobel(axis, cv2.CV_32F, 0, 1, scale=1 / 8)
    peaks = cv2.dilate(cv2.magnitude(dx, dy), _KERNEL)
    values = peaks[contour[:, 0, 1] - top, contour[:, 0, 0] - left]
    if np.median(values) < min_slope:
        return False
    if wrist:
        # Wrist alignment and held-object confirmation independently compare
        # consecutive wrist observations, including shape and centring.
        return True
    assert history is not None
    origin_x, origin_y, previous = history
    if len(previous) != 2:
        return False
    for tile in previous:
        ox, oy = left - origin_x, top - origin_y
        if ox < 0 or oy < 0:
            return False
        earlier = tile[oy:oy + crop.shape[0], ox:ox + crop.shape[1]]
        if earlier.shape != crop.shape:
            return False
        if taupe and not _taupe_core(earlier, core, ring):
            return False
        old = mask(earlier, cv2.cvtColor(earlier, cv2.COLOR_BGR2HSV), color, overhead=True)
        # A one-pixel boundary change matters most on the small taupe stone.
        min_iou = 0.70 if taupe else 0.72
        if cv2.countNonZero(old & shape) < min_iou * cv2.countNonZero(old | shape):
            return False
    return True
