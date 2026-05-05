"""
HelmetEnsemble — end-to-end helmet classification pipeline.

Pipeline
--------
  1. Crop head region from the full frame using the YOLO bounding box
     (with asymmetric context padding: more headroom on top).
  2. GrabCut edge segmentation → background pixels set to black so that
     colour/texture analysis focuses on the person, not the scene.
  3. CNN v5 (EfficientNet-B0 + EdgeTexture branch, TTA) → p_helmet probability.
  4. Color-Shine filter on the upper half of the masked crop → flagged, head_score.
  5. Ensemble decision:
       HELMET    if CNN predicts helmet
                 OR (Shine flags AND p_helmet > ENSEMBLE_THR)
       NO_HELMET otherwise

Output class IDs follow the original YOLO label convention:
    1 → helmet   (baretli)
    3 → no_helmet (baretsiz)
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.filters.edge_segmentation import grabcut_segment
from src.filters.shine_filter import analyse_array, extract_head_region
from src.models.cnn_classifier import CNNClassifier
from src.utils.image_ops import crop_with_context, DEFAULT_CONTEXT_CROP_CONFIG

CLASS_HELMET    = 1
CLASS_NO_HELMET = 3

ENSEMBLE_THR = 0.35


class HelmetEnsemble:
    """
    Classify a single detection (YOLO bbox + frame) as helmet or no_helmet.

    Parameters
    ----------
    model_path : path to helmet_classifier_v5.pth
    device     : "cpu" | "cuda" | "auto"  (auto picks cuda when available)
    ensemble_thr : p_helmet threshold used by the Shine branch of the ensemble
    """

    def __init__(
        self,
        model_path: str | Path,
        device: str = "auto",
        ensemble_thr: float = ENSEMBLE_THR,
    ) -> None:
        import torch
        self.ensemble_thr = ensemble_thr
        if device == "auto":
            clf_device = None  # CNNClassifier auto-detects
        elif isinstance(device, str):
            clf_device = torch.device(device)
        else:
            clf_device = device
        self._clf = CNNClassifier(device=clf_device)
        self._clf.load(str(model_path))
        self._clf.model.eval()

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------

    def predict(
        self,
        frame: np.ndarray,
        bbox: tuple[int, int, int, int],
    ) -> dict:
        """
        Classify a single detection.

        Parameters
        ----------
        frame : full BGR frame (numpy HxWx3)
        bbox  : (x1, y1, x2, y2) pixel coordinates inside `frame`

        Returns
        -------
        dict with keys:
            class_id        : int   — 1 (helmet) or 3 (no_helmet)
            label           : str   — "helmet" or "no_helmet"
            p_helmet        : float — CNN probability for helmet
            shine_flagged   : bool
            head_score      : float — shine-filter helmet likelihood (0-1)
            ensemble_source : str   — "CNN" | "Shine" | "—"
        """
        crop = self._crop(frame, bbox)
        masked = grabcut_segment(crop)
        cnn_result = self._run_cnn(masked)
        shine_result = self._run_shine(masked)

        class_id, source = self._ensemble(cnn_result, shine_result)

        return {
            "class_id":       class_id,
            "label":          "helmet" if class_id == CLASS_HELMET else "no_helmet",
            "p_helmet":       cnn_result["p_helmet"],
            "shine_flagged":  shine_result["flagged"],
            "head_score":     shine_result["head_score"],
            "ensemble_source": source,
        }

    def predict_batch(
        self,
        frame: np.ndarray,
        bboxes: list[tuple[int, int, int, int]],
    ) -> list[dict]:
        """Classify multiple detections from the same frame."""
        return [self.predict(frame, bbox) for bbox in bboxes]

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------

    def _crop(self, frame: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
        crop, _ = crop_with_context(frame, bbox, **DEFAULT_CONTEXT_CROP_CONFIG)
        return crop

    def _run_cnn(self, img_bgr: np.ndarray) -> dict:
        pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        try:
            result = self._clf.predict_tta(pil, return_proba=True)
            p_helmet = result["probabilities"]["helmet"]
            cnn_helmet = result["prediction"] == 1
        except Exception:
            p_helmet = 0.0
            cnn_helmet = False
        return {"cnn_helmet": cnn_helmet, "p_helmet": p_helmet}

    def _run_shine(self, img_bgr: np.ndarray) -> dict:
        head = extract_head_region(img_bgr)
        return analyse_array(head, head_region=True)

    def _ensemble(self, cnn: dict, shine: dict) -> tuple[int, str]:
        if cnn["cnn_helmet"]:
            return CLASS_HELMET, "CNN"
        if shine["flagged"] and cnn["p_helmet"] > self.ensemble_thr:
            return CLASS_HELMET, "Shine"
        return CLASS_NO_HELMET, "—"
