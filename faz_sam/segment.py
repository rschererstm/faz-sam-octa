"""FAZ segmentation with SAM 2.1 and anatomy-derived point prompts."""

from __future__ import annotations

import os
from typing import Dict, Tuple

import numpy as np
import torch

from .fusion import VIEWS, fuse, select_candidate
from .prompts import faz_geometry, flip_point, point_prompt, to_gray


def _flip_masks(masks: np.ndarray, view: str) -> np.ndarray:
    """Map masks of shape (N, H, W) from a flipped view back to the original orientation."""
    if view == "hflip":
        return masks[..., ::-1]
    if view == "vflip":
        return masks[..., ::-1, :]
    return masks


class FAZSegmenter:
    """Training-free FAZ segmentation.

    Parameters
    ----------
    weights : path to the SAM 2.1 Hiera-Large checkpoint (``sam2.1_l.pt``, Ultralytics release).
    device : CUDA device index or ``"cpu"``.
    half : use half precision (FP16) on GPU.
    """

    def __init__(self, weights: str = "sam2.1_l.pt", device=0, half: bool = True):
        os.environ.setdefault("YOLO_VERBOSE", "False")
        from ultralytics.models.sam import SAM2Predictor

        self.pred = SAM2Predictor(overrides=dict(conf=0.0, task="segment", mode="predict", imgsz=1024, model=weights,
                                                 save=False, verbose=False, device=device, half=half))

    @torch.inference_mode()
    def candidates(self, image: np.ndarray) -> Tuple[Dict, Dict]:
        """SAM candidate masks for the single- and five-point prompts on the original and flipped views."""
        geo = faz_geometry(to_gray(image))
        shape = image.shape[:2]
        out = {}
        for view in VIEWS:
            img = np.ascontiguousarray(image[:, ::-1] if view == "hflip" else image[::-1] if view == "vflip" else image)
            self.pred.set_image(img)
            center = flip_point(geo["point"], view, shape)
            for kind in ("single", "five"):
                pts = point_prompt(center, geo["r_in"], kind)
                res = self.pred(points=[pts], labels=[[1] * len(pts)], multimask_output=True)[0]
                masks = res.masks.data.cpu().numpy().astype(bool)
                masks = _flip_masks(masks, view)
                out[(kind, view)] = list(zip(masks, res.boxes.conf.cpu().numpy()))
            self.pred.reset_image()
        return out, geo

    def __call__(self, image: np.ndarray, field: str, plexus: str) -> np.ndarray:
        """Segment the FAZ.

        image : en face OCT-A image (BGR or grayscale), fovea-centred.
        field : "10" (10° x 10° scan) or "20" (20° x 20° scan).
        plexus : "SCP" (superficial) or "DCP" (deep capillary plexus).
        """
        if image.ndim == 2:
            image = np.repeat(image[..., None], 3, axis=2)
        cands, geo = self.candidates(image)
        selected = {k: select_candidate(v, geo["point"]) for k, v in cands.items()}
        return fuse(selected, geo["point"], field, plexus)
