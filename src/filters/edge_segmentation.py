"""
GrabCut-based foreground segmentation for head crops.

Public API:
    grabcut_segment(img_bgr) → masked BGR image (background pixels → black)
"""

import cv2
import numpy as np

GC_MIN_DIM      = 128
INSET           = 0.08
GC_ITER         = 5
MORPH_CLOSE_K   = 5
MORPH_OPEN_K    = 3
MIN_BLOB_RATIO  = 0.05


def _grabcut_mask(img: np.ndarray) -> np.ndarray:
    """Return binary uint8 mask (255=foreground) via GrabCut."""
    h, w = img.shape[:2]

    scale = max(GC_MIN_DIM / w, GC_MIN_DIM / h, 1.0)
    if scale > 1.0:
        new_w, new_h = int(w * scale), int(h * scale)
        work = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    else:
        new_w, new_h, work = w, h, img

    x0 = max(1, int(new_w * INSET))
    y0 = max(1, int(new_h * INSET))
    x1 = min(new_w - 2, new_w - x0)
    y1 = min(new_h - 2, new_h - y0)

    rect = (x0, y0, x1 - x0, y1 - y0)
    gc_mask   = np.zeros((new_h, new_w), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    cv2.grabCut(work, gc_mask, rect, bgd_model, fgd_model, GC_ITER,
                cv2.GC_INIT_WITH_RECT)

    fg = np.where(
        (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0
    ).astype(np.uint8)

    if scale > 1.0:
        fg = cv2.resize(fg, (w, h), interpolation=cv2.INTER_NEAREST)

    return fg


def _morphological_cleanup(mask: np.ndarray, img_area: int) -> np.ndarray:
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (MORPH_CLOSE_K, MORPH_CLOSE_K))
    open_k  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (MORPH_OPEN_K,  MORPH_OPEN_K))

    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  open_k)

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_area = int(img_area * MIN_BLOB_RATIO)
    cleaned = np.zeros_like(mask)
    for lbl in range(1, n_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= min_area:
            cleaned[labels == lbl] = 255

    return cleaned


def grabcut_segment(img_bgr: np.ndarray) -> np.ndarray:
    """
    Separate foreground from background using GrabCut.

    Returns the original image with background pixels set to black.
    Falls back to the unmasked image when the crop is too small or GrabCut
    produces a degenerate mask (all-black or all-white).
    """
    h, w = img_bgr.shape[:2]
    area = h * w

    if area < 400:
        return img_bgr.copy()

    mask = _grabcut_mask(img_bgr)
    mask = _morphological_cleanup(mask, area)

    fg_ratio = float(mask.sum() // 255) / area
    if fg_ratio < 0.05 or fg_ratio > 0.95:
        return img_bgr.copy()

    return cv2.bitwise_and(img_bgr, img_bgr, mask=mask)
