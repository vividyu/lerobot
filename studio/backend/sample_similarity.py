"""Small, position-sensitive BGR signatures for the automatic sorting capture queue."""

from __future__ import annotations

import struct

import cv2
import numpy as np

# One thumbnail cell averages an 8 x 8 patch of a Studio 640 x 480 frame.
# Keep chroma as well as brightness. Two stones may have the same luminance.
_WIDTH, _HEIGHT = 80, 60
_VERSION = b"NXS\x01"
_HEADER = struct.Struct("<4sHH3B")
_SIZE = _HEADER.size + _HEIGHT * _WIDTH * 3


def signature(image: np.ndarray) -> bytes:
    """Preserve local changes without keeping a full camera frame in the history."""
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("相似度检查需要 BGR 彩色原图。")
    height, width = image.shape[:2]
    if not (0 < width <= 8192 and 0 < height <= 8192):
        raise ValueError("相似度检查的原图尺寸无效。")
    small = cv2.resize(image, (_WIDTH, _HEIGHT), interpolation=cv2.INTER_AREA)
    means = [round(value) for value in cv2.mean(small)[:3]]
    return _HEADER.pack(_VERSION, width, height, *means) + small.tobytes()


def similar(a: bytes, b: bytes) -> bool:
    """Skip only near duplicates. Retain uncertain or incompatible observations."""
    if not isinstance(a, bytes) or not isinstance(b, bytes) or len(a) != _SIZE or len(b) != _SIZE:
        return False
    first, second = _HEADER.unpack_from(a), _HEADER.unpack_from(b)
    if first[0] != _VERSION or first[:3] != second[:3]:
        return False
    if a == b:
        return True
    # Mild auto-exposure drift is common. Retain stronger exposure changes,
    # colour casts, local shadows and camera shifts as useful training examples.
    shifts = tuple(x - y for x, y in zip(first[3:], second[3:], strict=True))
    if max(map(abs, shifts)) > 12 or max(shifts) - min(shifts) > 6:
        return False
    left = np.frombuffer(a, np.uint8, offset=_HEADER.size).reshape(_HEIGHT, _WIDTH, 3)
    right = np.frombuffer(b, np.uint8, offset=_HEADER.size).reshape(_HEIGHT, _WIDTH, 3)
    delta = cv2.subtract(left, right, dtype=cv2.CV_16S)
    changes = cv2.convertScaleAbs(cv2.subtract(delta, shifts))
    if cv2.norm(changes, cv2.NORM_L1) > 4 * changes.size:
        return False
    # A shifted stone can affect well under 1% of the frame. Check every
    # overlapping 2 x 2 neighbourhood, in each channel, before dropping it.
    local = cv2.boxFilter(changes, cv2.CV_16U, (2, 2), normalize=False, borderType=cv2.BORDER_REPLICATE)
    return cv2.norm(local, cv2.NORM_INF) < 4 * 12
