"""Point prompts derived from the image itself.

The foveal avascular zone (FAZ) is taken to be the largest vessel-free region
near the centre of a fovea-centred OCT-A en face image. No manual input or
annotation is used.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import cv2
import numpy as np
from scipy import ndimage as ndi

VESSEL_SIGMA = 1.5     # Gaussian smoothing before vessel thresholding (pixels)
MIN_VESSEL_PX = 30     # vessel components smaller than this are discarded
CENTER_SIGMA = 0.20    # central prior, fraction of the image width
FIVE_POINT_OFFSET = 0.5  # extra points of the five-point prompt, fraction of R


def to_gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def vessel_map(gray: np.ndarray) -> np.ndarray:
    """Binary vessel map: Gaussian smoothing, Otsu threshold, small components removed."""
    g = cv2.GaussianBlur(gray, (0, 0), VESSEL_SIGMA)
    _, v = cv2.threshold(g, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n, lab, st, _ = cv2.connectedComponentsWithStats(v.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= MIN_VESSEL_PX
    return keep[lab]


def fill_holes(mask: np.ndarray) -> np.ndarray:
    return ndi.binary_fill_holes(mask)


def component_at(mask: np.ndarray, xy: Tuple[int, int]) -> np.ndarray:
    lab, _ = ndi.label(mask)
    k = lab[xy[1], xy[0]]
    return lab == k if k > 0 else np.zeros_like(mask, bool)


def faz_geometry(gray: np.ndarray) -> Dict:
    """Centre point and inscribed radius R of the vessel-free foveal region.

    The point is the maximum of the Euclidean distance transform of the
    vessel-free region weighted by a Gaussian central prior; the distance at
    that point is the radius R of the largest vessel-free disc.
    """
    h, w = gray.shape
    vessels = vessel_map(gray)
    dt = cv2.distanceTransform((~vessels).astype(np.uint8), cv2.DIST_L2, 5)
    yy, xx = np.mgrid[0:h, 0:w]
    prior = np.exp(-((xx - w / 2) ** 2 + (yy - h / 2) ** 2) / (2 * (CENTER_SIGMA * w) ** 2))
    y, x = np.unravel_index(np.argmax(dt * prior), dt.shape)
    return dict(point=(int(x), int(y)), r_in=float(dt[y, x]))


def flip_point(xy: Tuple[int, int], view: str, shape: Tuple[int, int]) -> Tuple[int, int]:
    h, w = shape
    if view == "hflip":
        return (w - 1 - xy[0], xy[1])
    if view == "vflip":
        return (xy[0], h - 1 - xy[1])
    return xy


def point_prompt(center: Tuple[int, int], r_in: float, kind: str) -> List[List[int]]:
    """``single``: the centre point. ``five``: centre plus four points at 0.5 R (right, left, down, up)."""
    x, y = center
    pts = [[x, y]]
    if kind == "five":
        d = FIVE_POINT_OFFSET * r_in
        pts += [[int(x + dx), int(y + dy)] for dx, dy in ((d, 0), (-d, 0), (0, d), (0, -d))]
    return pts
