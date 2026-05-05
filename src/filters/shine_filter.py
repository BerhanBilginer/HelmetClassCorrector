"""
Color Shine Filter — helmet surface detection via HSV analysis.

Public API:
    extract_head_region(crop)        → top-half crop focused on scalp area
    analyse_array(img_bgr, head_region=False) → dict with "flagged" and "head_score"
"""

import cv2
import numpy as np

# ── tuneable constants ────────────────────────────────────────────────────────
HUE_TOL          = 15
MIN_SAT          = 40
CONC_THRESHOLD   = 0.30
MIN_MASK_RATIO   = 0.05

DARK_V_MAX       = 120
DARK_S_MAX       = 70
DARK_SHINE_V_MIN = 150

LIGHT_V_MIN      = 170
SHINE_VAL_MIN    = 200
SHINE_SAT_MAX    = 55

SHINE_RATIO_MIN  = 0.03

HEAD_RATIO       = 0.50

HEAD_W_MASK      = 0.25
HEAD_W_LAP       = 0.25
HEAD_W_SSTD      = 0.20
HEAD_W_SHINE     = 0.10
HEAD_W_SMOOTH    = 0.20
HEAD_SCORE_THR   = 0.45

HEAD_NORM_MASK   = 0.45
HEAD_NORM_LAP    = 12000.0
HEAD_NORM_SSTD   = 70.0
HEAD_NORM_SHINE  = 0.05
HEAD_NORM_V_STD  = 55.0
HEAD_V_STD_CEIL  = 62.0
# ─────────────────────────────────────────────────────────────────────────────


def extract_head_region(crop: np.ndarray, ratio: float = HEAD_RATIO) -> np.ndarray:
    """Return the top `ratio` fraction of a crop (scalp/helmet region)."""
    h = crop.shape[0]
    cut = max(1, int(h * ratio))
    return crop[:cut, :]


def dominant_hue(hsv: np.ndarray) -> tuple[int, float]:
    sat = hsv[:, :, 1]
    hue = hsv[:, :, 0]
    coloured = hue[sat >= MIN_SAT]
    if coloured.size == 0:
        return 0, 0.0
    hist, _ = np.histogram(coloured, bins=180, range=(0, 180))
    dom = int(hist.argmax())
    window_sum = sum(int(hist[(dom + d) % 180]) for d in range(-HUE_TOL, HUE_TOL + 1))
    fraction = float(window_sum) / max(coloured.size, 1)
    return dom, fraction


def colour_mask(hsv: np.ndarray, dom_hue: int) -> np.ndarray:
    h, s = hsv[:, :, 0].astype(np.int32), hsv[:, :, 1]
    diff = np.abs(h - dom_hue)
    diff = np.minimum(diff, 180 - diff)
    return ((diff <= HUE_TOL) & (s >= MIN_SAT)).astype(np.uint8)


def build_surface_mask(hsv: np.ndarray) -> tuple[np.ndarray, str, int, float]:
    h_px, w_px = hsv.shape[:2]
    total = h_px * w_px
    s, v = hsv[:, :, 1], hsv[:, :, 2]

    coloured_px = (s >= MIN_SAT).sum()
    dark_px     = ((v < DARK_V_MAX) & (s < DARK_S_MAX)).sum()
    light_px    = ((v >= LIGHT_V_MIN) & (s < DARK_S_MAX)).sum()

    col_ratio  = coloured_px / total
    dark_ratio = dark_px     / total
    light_ratio = light_px   / total

    if col_ratio >= 0.10:
        dom_h, hue_frac = dominant_hue(hsv)
        mask = colour_mask(hsv, dom_h)
        if float(mask.sum()) / total >= MIN_MASK_RATIO * 2:
            return mask, "colour", dom_h, hue_frac

    if dark_ratio >= light_ratio:
        mask = ((v < DARK_V_MAX) & (s < DARK_S_MAX)).astype(np.uint8)
        return mask, "dark", 0, round(dark_ratio, 4)

    mask = ((v >= LIGHT_V_MIN) & (s < DARK_S_MAX)).astype(np.uint8)
    return mask, "light", 0, round(light_ratio, 4)


def _shine_bool_mask(hsv: np.ndarray, mask: np.ndarray, surf_type: str) -> np.ndarray:
    v, s = hsv[:, :, 2], hsv[:, :, 1]
    if surf_type == "dark":
        return (v >= DARK_SHINE_V_MIN) & mask.astype(bool)
    return (v >= SHINE_VAL_MIN) & (s <= SHINE_SAT_MAX) & mask.astype(bool)


def detect_shine_on_surface(hsv: np.ndarray, mask: np.ndarray, surf_type: str) -> tuple[int, float]:
    shine = _shine_bool_mask(hsv, mask, surf_type)
    count = int(shine.sum())
    denom = int(mask.sum())
    ratio = count / denom if denom > 0 else 0.0
    return count, ratio


def _head_score(mask_ratio: float, shine_ratio: float,
                img_bgr: np.ndarray, hsv: np.ndarray, mask: np.ndarray) -> float:
    gray  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    lap   = cv2.Laplacian(gray, cv2.CV_64F).var()
    s_std = float(hsv[:, :, 1].std())
    mask_bool = mask.astype(bool)

    v_in_mask = hsv[:, :, 2][mask_bool]
    v_std     = float(v_in_mask.std()) if v_in_mask.size > 0 else 0.0
    uniform_score = 1.0 - min(v_std / HEAD_NORM_V_STD, 1.0)

    score = (
        HEAD_W_MASK   * min(mask_ratio  / HEAD_NORM_MASK,  1.0) +
        HEAD_W_LAP    * min(lap         / HEAD_NORM_LAP,   1.0) +
        HEAD_W_SSTD   * min(s_std       / HEAD_NORM_SSTD,  1.0) +
        HEAD_W_SHINE  * min(shine_ratio / HEAD_NORM_SHINE, 1.0) +
        HEAD_W_SMOOTH * uniform_score
    )

    if v_std > HEAD_V_STD_CEIL:
        score *= HEAD_V_STD_CEIL / v_std

    return score


def analyse_array(img_bgr: np.ndarray, head_region: bool = False) -> dict:
    """
    Run the full shine-filter pipeline on a BGR image.

    Returns a dict with at minimum:
        flagged    : bool   — True if the filter believes a helmet is present
        head_score : float  — 0-1 helmet likelihood (only meaningful when head_region=True)
    """
    h_px, w_px = img_bgr.shape[:2]
    total_px = h_px * w_px

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    mask, surf_type, dom_hue, dom_frac = build_surface_mask(hsv)

    mask_ratio  = float(mask.sum()) / total_px
    shine_px, shine_ratio = detect_shine_on_surface(hsv, mask, surf_type)

    if surf_type == "colour":
        has_surf_conc = (dom_frac >= CONC_THRESHOLD) and (mask_ratio >= MIN_MASK_RATIO)
    else:
        has_surf_conc = mask_ratio >= MIN_MASK_RATIO

    has_shine = shine_ratio >= SHINE_RATIO_MIN
    flagged   = has_surf_conc and has_shine

    head_score = 0.0
    if head_region:
        head_score = _head_score(mask_ratio, shine_ratio, img_bgr, hsv, mask)
        if not flagged:
            flagged = head_score >= HEAD_SCORE_THR

    if flagged and head_region and mask.any():
        v_std_check = float(hsv[:, :, 2][mask.astype(bool)].std())
        if v_std_check > HEAD_V_STD_CEIL:
            flagged = False

    return {
        "error":       False,
        "surf_type":   surf_type,
        "dom_hue":     dom_hue,
        "dom_frac":    round(dom_frac, 4),
        "mask_ratio":  round(mask_ratio, 4),
        "shine_px":    shine_px,
        "shine_ratio": round(shine_ratio, 4),
        "surf_conc":   has_surf_conc,
        "has_shine":   has_shine,
        "head_score":  round(head_score, 4),
        "flagged":     flagged,
    }
