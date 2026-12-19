"""Candidate selection and fusion of the SAM masks (no reference annotation is used)."""

from __future__ import annotations

from typing import Dict, List, Tuple

import cv2
import numpy as np
from scipy import ndimage as ndi

from .prompts import component_at, fill_holes

MAX_AREA_FRAC = 0.25   # candidates covering more than this fraction of the field are discarded
BORDER_MARGIN = 2      # candidates touching the image border (pixels) are discarded
VIEWS = ("original", "hflip", "vflip")

# Fusion rule by protocol (field) and plexus:
#   10° DCP: >= 3 of the 6 masks, then 1-pixel dilation
#   20° SCP and DCP: >= 4 of the 6 masks, then 2-pixel dilation
#   10° SCP: union of the three five-point masks, then 3-pixel dilation
FUSION = {
    ("10", "DCP"): dict(rule="vote", min_votes=3, dilate=1),
    ("20", "DCP"): dict(rule="vote", min_votes=4, dilate=2),
    ("20", "SCP"): dict(rule="vote", min_votes=4, dilate=2),
    ("10", "SCP"): dict(rule="union_five", dilate=3),
}


def touches_border(mask: np.ndarray, margin: int = BORDER_MARGIN) -> bool:
    return bool(mask[:margin].any() or mask[-margin:].any() or mask[:, :margin].any() or mask[:, -margin:].any())


def clean_mask(mask: np.ndarray, point: Tuple[int, int]) -> np.ndarray:
    """Connected component containing the point (or the largest one), with holes filled."""
    comp = component_at(mask, point)
    if comp.sum() == 0:
        lab, n = ndi.label(mask)
        if n == 0:
            return mask
        comp = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    return fill_holes(comp)


def select_candidate(cands: List[Tuple[np.ndarray, float]], point: Tuple[int, int]) -> np.ndarray:
    """Plausible candidate with the highest SAM score.

    A candidate is discarded if, after keeping the component containing the
    point and filling holes, it is empty, touches the image border, covers more
    than 25% of the field or does not contain the point. If no candidate is
    plausible, an empty mask is returned.
    """
    best, best_s = None, -np.inf
    for m, s in cands:
        m = clean_mask(m, point)
        if m.sum() == 0 or touches_border(m) or m.mean() > MAX_AREA_FRAC or not m[point[1], point[0]]:
            continue
        if s > best_s:
            best, best_s = m, s
    return np.zeros(cands[0][0].shape, bool) if best is None else best


def dilate(mask: np.ndarray, r: int) -> np.ndarray:
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.dilate(mask.astype(np.uint8), k) > 0


def fuse(selected: Dict[Tuple[str, str], np.ndarray], point: Tuple[int, int], field: str, plexus: str) -> np.ndarray:
    """Fuse the six retained masks, keyed by (prompt, view) with prompt in {"single", "five"}."""
    cfg = FUSION[(field, plexus)]
    five = [selected[("five", v)] for v in VIEWS]
    if cfg["rule"] == "union_five":
        return dilate(clean_mask(np.any(five, axis=0), point), cfg["dilate"])
    single = [selected[("single", v)] for v in VIEWS]
    fused = clean_mask(np.sum(single + five, axis=0) >= cfg["min_votes"], point)
    return dilate(fused, cfg["dilate"])
