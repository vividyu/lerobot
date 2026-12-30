"""R1 optical residuals. No model detections, grasp pixels or raw samples are removed here."""

from __future__ import annotations

import cv2
import numpy as np


def _bands(tile: np.ndarray, inside: np.ndarray) -> np.ndarray:
    """Only accept a long, soft, near-white streak independently visible beyond the guide."""
    low = tile.min(axis=2)
    kernel = np.ones((3, 3), np.uint8)
    core = cv2.morphologyEx(cv2.inRange(low, 246, 255), cv2.MORPH_OPEN, kernel)
    result = np.zeros_like(core)
    for contour in cv2.findContours(core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        _, _, w, h = cv2.boundingRect(contour)
        if max(w, h) < 80 or min(w, h) > 38 or max(w, h) < 3 * min(w, h):
            continue
        component = cv2.drawContours(np.zeros_like(core), [contour], -1, 255, -1)
        n = cv2.countNonZero(component)
        n_in = cv2.countNonZero(component & inside)
        if not (60 <= n_in <= n * 0.90 and n - n_in >= 120):
            continue
        # Compare the two shoulders of the *uncropped* band. A hard-edged
        # strip, a saturated plateau without detail or an interrupted core
        # cannot supply evidence that the bright component is just lighting.
        band = cv2.erode(component, kernel, iterations=2)
        if not band.any() or np.any(cv2.erode(cv2.inRange(low, 255, 255), kernel) & component):
            continue
        if np.mean(low[band != 0] >= 246) < 0.97:
            continue
        rim = cv2.dilate(component, kernel, iterations=5)
        nearby = (rim & inside) != 0
        if np.ptp(tile[nearby], axis=1).max() > 16 or low[nearby].min() < 195:
            continue
        along = component if h >= w else component.T
        line = low if h >= w else low.T
        rows = np.flatnonzero(along.any(axis=1))[5:-5]
        widths = (along[rows] != 0).sum(axis=1)
        if not 6 <= np.median(widths) <= 32 or np.ptp(np.percentile(widths, [5, 95])) > 7:
            continue
        edges = np.column_stack((along[rows].argmax(axis=1), along.shape[1] - 1 - along[rows, ::-1].argmax(axis=1)))
        if edges.min() < 6 or edges.max() + 6 >= line.shape[1]:
            continue
        sides = line[rows[:, None, None], edges[:, :, None] + np.arange(-6, 7)]
        gradient = np.max(np.abs(np.diff(sides.astype(np.int16), axis=2)), axis=(1, 2))
        baseline = np.column_stack((sides[:, 0, 0], sides[:, 1, -1]))
        if (
            np.median(gradient) > 14
            or np.percentile(gradient, 90) > 21
            or np.percentile(gradient, 95) > 32
            or np.median(baseline) > 236
        ):
            continue
        result |= rim & inside & cv2.inRange(low, 230, 255)
    return result


def glare(tiles: list[np.ndarray], area: tuple, expanded: tuple, shape: tuple) -> np.ndarray | None:
    """Reject one-frame flashes and compact white objects, even on an edge."""
    if len(tiles) != 3:
        return None
    local = tuple(slice(a.start - b.start, a.stop - b.start) for a, b in zip(area, expanded, strict=True))
    inside = np.zeros(tiles[-1].shape[:2], np.uint8)
    inside[local] = 255
    bands = [_bands(tile, inside) for tile in tiles]
    current = bands[-1]
    if not current.any():
        return None
    for prior in bands[:-1]:
        if cv2.countNonZero(current & prior) < 0.80 * cv2.countNonZero(current | prior):
            return None
        current = current & cv2.dilate(prior, None, iterations=2)
    result = np.zeros(shape, np.uint8)
    result[area] = current[local]
    return result


def record(runtime: dict, kind: str, mask: np.ndarray) -> None:
    """Expose the affected rectangles on the registered observation, never on the raw samples."""
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        runtime.setdefault("_lighting_artifacts", []).append({"kind": kind, "box": list(cv2.boundingRect(contour))})


def penumbra(view: np.ndarray, outline: np.ndarray, used: np.ndarray, runtime: dict) -> bool:
    """A diffuse neutral penumbra may extend just beyond a confirmed stone.

    Only the unclassified luminance residual is eligible. Demand smooth
    transitions in the same registered pixels in all three exposures.
    """
    history = runtime.get("_contest_history")
    if not history or len(history[2]) != 2:
        return False
    x, y, w, h = cv2.boundingRect(outline)
    if max(w, h) > 36 or min(w, h) > 13 or cv2.contourArea(outline) > 240:
        return False
    u, v, past = history
    if x < u + 2 or y < v + 2 or x + w + 2 > u + past[0].shape[1] or y + h + 2 > v + past[0].shape[0]:
        return False
    pts = outline[:, 0]
    near = cv2.dilate(used, np.ones((13, 13), np.uint8))
    if not np.any(near[pts[:, 1], pts[:, 0]]):
        return False
    mask = cv2.drawContours(np.zeros_like(used), [outline], -1, 255, -1)
    rows, cols = np.nonzero(cv2.dilate(mask, None, iterations=1))
    profiles = []
    for image, yy, xx in [(view, rows, cols), *((tile, rows - v, cols - u) for tile in past)]:
        pixels = image[yy, xx]
        profiles.append(pixels)
        # A dark object within a shadow can have a small total brightness
        # range and still have a sharp step across its own boundary.
        for dy, dx in ((0, 1), (1, 0)):
            delta = pixels.astype(np.int16) - image[yy + dy, xx + dx]
            if np.max(np.abs(delta)) > 12:
                return False
        if np.ptp(pixels, axis=1).max() > 10 or pixels.min() < 55:
            return False
        span = np.ptp(pixels.astype(np.int16), axis=0).max()
        if not 5 <= span <= 28:
            return False
    if np.ptp(np.stack(profiles).astype(np.int16), axis=0).max() > 12:
        return False
    record(runtime, "shadow", mask)
    return True
