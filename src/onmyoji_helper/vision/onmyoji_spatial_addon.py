"""Non-Destructive Onmyoji 6th-Unit Spatial Add-On for Onmyoji Tactical Helper.

Operates cleanly as an external layer around the battle-tested `StateParser` 5v5 tracker
without altering any 5v5 core math or thresholds:
1. Separates occasional YOLO detections of center-back Onmyoji leaders (`cls=0` enemy top-center,
   `cls=1` ally bottom-center) before boxes reach `StateParser`, preventing back-row leaders
   from hijacking `Slot 2` or enemy target slots while never touching outer `Slot 4`/`Slot 5`.
2. Computes and records `ally_pos` and `opp_pos` directly from `StateParser`'s tracked 5v5
   U-arc shikigami coordinates (or directly from a stripped back-row detection when available).
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from onmyoji_helper.domain.models import OnmyojiSpatialEstimate

# Empirically calibrated center-back Onmyoji invariants across 16:9 and ~21:9 PvP captures
_STACK_MAX_DX_RATIO: float = 0.065
_STACK_MIN_DY_RATIO: float = 0.110
_CENTER_BAND_MIN_X: float = 0.30
_CENTER_BAND_MAX_X: float = 0.72

_CHORD_MIN_CENTER_X: float = 0.38
_CHORD_MAX_CENTER_X: float = 0.62
_CHORD_MIN_SIDE_DX_RATIO: float = 0.060
_CHORD_MIN_T: float = 0.35
_CHORD_MAX_T: float = 0.65
_CHORD_RESIDUAL_RATIO: float = 0.072

_REF_MAX_DX_RATIO: float = 0.075
_REF_MIN_CENTER_X: float = 0.35
_REF_MAX_CENTER_X: float = 0.65
_REF_ALLY_DY_RATIO: float = 0.100
_REF_OPP_DY_RATIO: float = 0.090


def _is_valid_camp_candidate(
    box: dict[str, Any],
    screen_w: int,
    screen_h: int,
    is_enemy: bool,
) -> bool:
    """Checks whether a YOLO box lies inside the arena band for enemy or ally tracking."""
    cx = float(box.get("cx", 0.0))
    cy = float(box.get("cy", 0.0))
    cls_id = box.get("cls")
    if is_enemy:
        return (
            cls_id == 0
            and (screen_w * 0.02) <= cx <= (screen_w * 0.98)
            and (screen_h * 0.12) <= cy <= (screen_h * 0.68)
        )
    return (
        cls_id == 1
        and cy > (screen_h * 0.40)
        and (screen_w * 0.02) <= cx <= (screen_w * 0.91)
    )


def _find_center_stack_backrow_idx(
    candidates: list[tuple[int, dict[str, Any]]],
    screen_w: int,
    screen_h: int,
    is_enemy: bool,
) -> int | None:
    """Check 1: detects a center-column vertically stacked pair and returns the back-row orig index."""
    best_orig_idx: int | None = None
    best_depth_score = -1.0
    max_dx = screen_w * _STACK_MAX_DX_RATIO
    min_dy = screen_h * _STACK_MIN_DY_RATIO

    n = len(candidates)
    for i in range(n):
        idx_a, box_a = candidates[i]
        cx_a, cy_a = float(box_a["cx"]), float(box_a["cy"])
        for j in range(i + 1, n):
            idx_b, box_b = candidates[j]
            cx_b, cy_b = float(box_b["cx"]), float(box_b["cy"])
            if abs(cx_a - cx_b) > max_dx:
                continue
            mid_x_ratio = ((cx_a + cx_b) * 0.5) / float(screen_w)
            if not (_CENTER_BAND_MIN_X <= mid_x_ratio <= _CENTER_BAND_MAX_X):
                continue
            dy = abs(cy_a - cy_b)
            if dy < min_dy:
                continue

            if is_enemy:
                # Enemy back-row Onmyoji sits higher (smaller cy) behind enemy Slot 2
                back_idx = idx_a if cy_a < cy_b else idx_b
            else:
                # Ally back-row Onmyoji sits lower (larger cy) behind ally Slot 2
                back_idx = idx_a if cy_a > cy_b else idx_b

            if dy > best_depth_score:
                best_depth_score = dy
                best_orig_idx = back_idx

    return best_orig_idx


def _find_chord_residual_backrow_idx(
    candidates: list[tuple[int, dict[str, Any]]],
    screen_w: int,
    screen_h: int,
    is_enemy: bool,
) -> int | None:
    """Check 2: detects opposite-curvature center-back Onmyoji when front-center Slot 2 is occluded."""
    if len(candidates) < 3:
        return None

    min_side_dx = screen_w * _CHORD_MIN_SIDE_DX_RATIO
    res_thresh = screen_h * _CHORD_RESIDUAL_RATIO
    best_orig_idx: int | None = None
    best_excess = 0.0

    for k in range(1, len(candidates) - 1):
        _, box_l = candidates[k - 1]
        orig_m, box_m = candidates[k]
        _, box_r = candidates[k + 1]

        cx_l, cy_l = float(box_l["cx"]), float(box_l["cy"])
        cx_m, cy_m = float(box_m["cx"]), float(box_m["cy"])
        cx_r, cy_r = float(box_r["cx"]), float(box_r["cy"])

        cx_m_ratio = cx_m / float(screen_w)
        if not (_CHORD_MIN_CENTER_X <= cx_m_ratio <= _CHORD_MAX_CENTER_X):
            continue
        if (cx_m - cx_l) < min_side_dx or (cx_r - cx_m) < min_side_dx:
            continue
        span_x = cx_r - cx_l
        if span_x <= 0.0:
            continue
        t = (cx_m - cx_l) / span_x
        if not (_CHORD_MIN_T <= t <= _CHORD_MAX_T):
            continue

        y_chord = cy_l + t * (cy_r - cy_l)
        residual = cy_m - y_chord
        if is_enemy:
            if residual <= -res_thresh and abs(residual) > best_excess:
                best_excess = abs(residual)
                best_orig_idx = orig_m
        else:
            if residual >= res_thresh and residual > best_excess:
                best_excess = residual
                best_orig_idx = orig_m

    return best_orig_idx


def _find_slot2_ref_backrow_idx(
    candidates: list[tuple[int, dict[str, Any]]],
    screen_w: int,
    screen_h: int,
    is_enemy: bool,
    slot2_ref: tuple[float, float] | None,
) -> int | None:
    """Check 3: uses locked `Slot 2` vertical depth to veto lone center-back Onmyoji after KOs."""
    if slot2_ref is None:
        return None
    sx, sy = float(slot2_ref[0]), float(slot2_ref[1])
    if sx <= 0.0 or sy <= 0.0:
        return None

    max_dx = screen_w * _REF_MAX_DX_RATIO
    best_orig_idx: int | None = None
    best_depth = 0.0

    for orig_idx, box in candidates:
        cx, cy = float(box["cx"]), float(box["cy"])
        cx_ratio = cx / float(screen_w)
        if not (_REF_MIN_CENTER_X <= cx_ratio <= _REF_MAX_CENTER_X):
            continue
        if abs(cx - sx) > max_dx:
            continue

        dy = cy - sy
        if is_enemy:
            if dy < -(screen_h * _REF_OPP_DY_RATIO) and abs(dy) > best_depth:
                best_depth = abs(dy)
                best_orig_idx = orig_idx
        else:
            if dy > (screen_h * _REF_ALLY_DY_RATIO) and dy > best_depth:
                best_depth = dy
                best_orig_idx = orig_idx

    return best_orig_idx


def _identify_camp_backrow_onmyoji(
    candidates: list[tuple[int, dict[str, Any]]],
    screen_w: int,
    screen_h: int,
    is_enemy: bool,
    slot2_ref: tuple[float, float] | None,
) -> int | None:
    if not candidates or screen_w <= 0 or screen_h <= 0:
        return None

    sorted_cands = sorted(candidates, key=lambda item: float(item[1]["cx"]))
    stripped = _find_center_stack_backrow_idx(sorted_cands, screen_w, screen_h, is_enemy=is_enemy)
    if stripped is not None:
        return stripped

    stripped = _find_chord_residual_backrow_idx(sorted_cands, screen_w, screen_h, is_enemy=is_enemy)
    if stripped is not None:
        return stripped

    return _find_slot2_ref_backrow_idx(
        sorted_cands, screen_w, screen_h, is_enemy=is_enemy, slot2_ref=slot2_ref
    )


def separate_backrow_onmyoji_boxes(
    yolo_boxes: list[dict[str, Any]],
    screen_w: int,
    screen_h: int,
    ally_slot2_ref: tuple[float, float] | None = None,
    opp_slot2_ref: tuple[float, float] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None, dict[str, Any] | None]:
    """Separates occasional back-row Onmyoji detections before boxes reach `StateParser`.

    Leaves input dictionaries unmutated and never touches outer formation slots (`Slot 4`/`Slot 5`).
    """
    if not yolo_boxes or screen_w <= 0 or screen_h <= 0:
        return list(yolo_boxes), None, None

    ally_cands: list[tuple[int, dict[str, Any]]] = []
    opp_cands: list[tuple[int, dict[str, Any]]] = []

    for idx, box in enumerate(yolo_boxes):
        if _is_valid_camp_candidate(box, screen_w, screen_h, is_enemy=False):
            ally_cands.append((idx, box))
        elif _is_valid_camp_candidate(box, screen_w, screen_h, is_enemy=True):
            opp_cands.append((idx, box))

    ally_onm_idx = _identify_camp_backrow_onmyoji(
        ally_cands, screen_w, screen_h, is_enemy=False, slot2_ref=ally_slot2_ref
    )
    opp_onm_idx = _identify_camp_backrow_onmyoji(
        opp_cands, screen_w, screen_h, is_enemy=True, slot2_ref=opp_slot2_ref
    )

    excluded = {i for i in (ally_onm_idx, opp_onm_idx) if i is not None}
    filtered = [dict(b) for idx, b in enumerate(yolo_boxes) if idx not in excluded]
    det_ally = dict(yolo_boxes[ally_onm_idx]) if ally_onm_idx is not None else None
    det_opp = dict(yolo_boxes[opp_onm_idx]) if opp_onm_idx is not None else None
    return filtered, det_ally, det_opp


def _alive_slot_pos(
    status: dict[str, dict[str, Any]],
    slot_name: str,
) -> tuple[float, float] | None:
    info = status.get(slot_name)
    if not info or not info.get("alive", False):
        return None
    pos = info.get("pos")
    if not pos or pos == (0, 0):
        return None
    return float(pos[0]), float(pos[1])


def _clamp_point(x: float, y: float, screen_w: int, screen_h: int) -> tuple[int, int]:
    cx = max(0, min(screen_w - 1, int(round(x))))
    cy = max(0, min(screen_h - 1, int(round(y))))
    return cx, cy


def estimate_onmyoji_positions(
    my_status: dict[str, dict[str, Any]],
    opp_status: dict[str, dict[str, Any]],
    screen_w: int,
    screen_h: int,
    detected_ally_box: dict[str, Any] | None = None,
    detected_opp_box: dict[str, Any] | None = None,
) -> OnmyojiSpatialEstimate:
    """Computes center-back ally & enemy Onmyoji coordinates from 5v5 tracked U-arc formations."""
    if screen_w <= 0 or screen_h <= 0:
        return OnmyojiSpatialEstimate()

    ally_pos: tuple[int, int] | None = None
    ally_source = "none"
    if detected_ally_box is not None:
        ally_pos = _clamp_point(
            float(detected_ally_box["cx"]),
            float(detected_ally_box["cy"]),
            screen_w,
            screen_h,
        )
        ally_source = "detected"
    else:
        s1 = _alive_slot_pos(my_status, "Slot 1")
        s2 = _alive_slot_pos(my_status, "Slot 2")
        s3 = _alive_slot_pos(my_status, "Slot 3")
        s4 = _alive_slot_pos(my_status, "Slot 4")
        s5 = _alive_slot_pos(my_status, "Slot 5")

        est_ax: float | None = None
        if s1 is not None and s3 is not None:
            est_ax = (s1[0] + s3[0]) * 0.5
        elif s2 is not None:
            est_ax = s2[0]
        elif s4 is not None and s5 is not None:
            est_ax = (s4[0] + s5[0]) * 0.5

        est_ay: float | None = None
        if s2 is not None:
            est_ay = s2[1] + screen_h * 0.19
        elif s1 is not None and s3 is not None:
            est_ay = ((s1[1] + s3[1]) * 0.5) + screen_h * 0.13
        elif s4 is not None and s5 is not None:
            est_ay = ((s4[1] + s5[1]) * 0.5) + screen_h * 0.08

        if est_ax is not None and est_ay is not None:
            ally_pos = _clamp_point(est_ax, est_ay, screen_w, screen_h)
            ally_source = "inferred"

    opp_pos: tuple[int, int] | None = None
    opp_source = "none"
    if detected_opp_box is not None:
        opp_pos = _clamp_point(
            float(detected_opp_box["cx"]),
            float(detected_opp_box["cy"]),
            screen_w,
            screen_h,
        )
        opp_source = "detected"
    else:
        # Enemy left-to-right order is Slot 5, Slot 3, Slot 2, Slot 1, Slot 4 (Slot 3 & Slot 1 flank Slot 2)
        e1 = _alive_slot_pos(opp_status, "Slot 1")
        e2 = _alive_slot_pos(opp_status, "Slot 2")
        e3 = _alive_slot_pos(opp_status, "Slot 3")
        e4 = _alive_slot_pos(opp_status, "Slot 4")
        e5 = _alive_slot_pos(opp_status, "Slot 5")

        est_ex: float | None = None
        if e3 is not None and e1 is not None:
            est_ex = (e3[0] + e1[0]) * 0.5
        elif e2 is not None:
            est_ex = e2[0]
        elif e5 is not None and e4 is not None:
            est_ex = (e5[0] + e4[0]) * 0.5

        est_ey: float | None = None
        if e2 is not None:
            est_ey = e2[1] - screen_h * 0.15
        elif e3 is not None and e1 is not None:
            est_ey = ((e3[1] + e1[1]) * 0.5) - screen_h * 0.11
        elif e5 is not None and e4 is not None:
            est_ey = ((e5[1] + e4[1]) * 0.5) - screen_h * 0.08

        if est_ex is not None and est_ey is not None:
            opp_pos = _clamp_point(est_ex, est_ey, screen_w, screen_h)
            opp_source = "inferred"

    return OnmyojiSpatialEstimate(
        ally_pos=ally_pos,
        opp_pos=opp_pos,
        ally_source=ally_source,
        opp_source=opp_source,
    )


_WEIGHTLESS_OPP_ANCHORS: tuple[tuple[float, float], ...] = (
    (0.48, 0.36),
    (0.57, 0.38),
    (0.66, 0.40),
    (0.75, 0.42),
    (0.84, 0.44),
)
_WEIGHTLESS_MY_ANCHORS: tuple[tuple[float, float], ...] = (
    (0.130, 0.65),
    (0.315, 0.67),
    (0.495, 0.68),
    (0.665, 0.67),
    (0.835, 0.65),
)


def _refine_weightless_anchor(
    grad: np.ndarray,
    hp_mask: np.ndarray,
    ax_n: float,
    ay_n: float,
    screen_w: int,
    screen_h: int,
    cls_id: int,
) -> dict[str, Any]:
    sh, sw = grad.shape[:2]
    px0 = max(0, int(round((ax_n - 0.055) * sw)))
    px1 = min(sw, max(px0 + 1, int(round((ax_n + 0.055) * sw))))
    py0 = max(0, int(round((ay_n - 0.100) * sh)))
    py1 = min(sh, max(py0 + 1, int(round((ay_n + 0.100) * sh))))

    cx_n = ax_n
    cy_n = ay_n

    hp_patch = hp_mask[py0:py1, px0:px1]
    hp_ys, hp_xs = np.nonzero(hp_patch)
    if hp_xs.size >= 4:
        cx_n = (px0 + float(np.mean(hp_xs))) / float(sw)
        cy_n = ((py0 + float(np.mean(hp_ys))) / float(sh)) + 0.08
    else:
        g_patch = grad[py0:py1, px0:px1]
        if g_patch.size > 0 and float(np.max(g_patch)) > 1e-3:
            thresh = float(np.percentile(g_patch, 65.0))
            weights = np.where(g_patch >= thresh, g_patch, 0.0)
            w_sum = float(np.sum(weights))
            if w_sum > 1e-3:
                yy, xx = np.mgrid[py0:py1, px0:px1]
                cx_n = float(np.sum(xx * weights) / w_sum) / float(sw)
                cy_n = float(np.sum(yy * weights) / w_sum) / float(sh)

    cx_n = max(ax_n - 0.035, min(ax_n + 0.035, cx_n))
    cy_n = max(ay_n - 0.045, min(ay_n + 0.045, cy_n))
    return {
        "cls": cls_id,
        "cx": float(cx_n * screen_w),
        "cy": float(cy_n * screen_h),
    }


def detect_weightless_combat_boxes(
    screen_color: np.ndarray,
    is_my_turn: bool = False,
) -> list[dict[str, Any]]:
    """Weightless OpenCV/NumPy 5v5 anchor detector for GPU/YOLO-free sandbox playback."""
    if screen_color is None or screen_color.size == 0 or screen_color.ndim < 3:
        return []
    screen_h, screen_w = screen_color.shape[:2]
    if screen_w < 160 or screen_h < 90:
        return []

    sw, sh = 320, 180
    small = cv2.resize(screen_color, (sw, sh), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    if float(np.std(gray)) < 12.0:
        return []

    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    grad = gx + gy

    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    opp_hp_full = ((h_ch <= 24) | (h_ch >= 165)) & (s_ch >= 110) & (v_ch >= 120)
    my_hp_full = (h_ch >= 42) & (h_ch <= 118) & (s_ch >= 100) & (v_ch >= 120)

    opp_band = grad[int(sh * 0.16) : int(sh * 0.56), int(sw * 0.35) : int(sw * 0.94)]
    my_band = grad[int(sh * 0.44) : int(sh * 0.80), int(sw * 0.04) : int(sw * 0.92)]
    opp_energy = float(np.mean(opp_band)) if opp_band.size > 0 else 0.0
    my_energy = float(np.mean(my_band)) if my_band.size > 0 else 0.0

    opp_hp_band = opp_hp_full[int(sh * 0.16) : int(sh * 0.56), int(sw * 0.35) : int(sw * 0.94)]
    my_hp_band = my_hp_full[int(sh * 0.44) : int(sh * 0.80), int(sw * 0.04) : int(sw * 0.92)]
    has_hp_cues = (
        int(np.count_nonzero(opp_hp_band)) >= 8 or int(np.count_nonzero(my_hp_band)) >= 8
    )
    has_arena_energy = max(opp_energy, my_energy) >= 14.0

    if not is_my_turn and not has_arena_energy and not has_hp_cues:
        return []

    boxes: list[dict[str, Any]] = []
    for ax_n, ay_n in _WEIGHTLESS_OPP_ANCHORS:
        boxes.append(_refine_weightless_anchor(grad, opp_hp_full, ax_n, ay_n, screen_w, screen_h, cls_id=0))
    for ax_n, ay_n in _WEIGHTLESS_MY_ANCHORS:
        boxes.append(_refine_weightless_anchor(grad, my_hp_full, ax_n, ay_n, screen_w, screen_h, cls_id=1))
    return boxes
