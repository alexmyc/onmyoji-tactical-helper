"""Action Bar Avatar Detector Module for Onmyoji Tactical Helper.

Captures contrast-validated avatar fingerprint templates during the 5-pick draft reveal /
match preparation phase and identifies the active acting shikigami on the bottom-right
action-bar turn indicator via normalized template matching (`cv2.TM_CCOEFF_NORMED`).
"""

import cv2
import numpy as np

from onmyoji_helper.domain.models import DEFAULT_ONMYOJI_NAME, ONMYOJI_SLOT, UNKNOWN_SHIKIGAMI


class ActionBarDetector:
    """Detects the active acting shikigami (or 6th-unit Onmyoji) on the action bar."""

    # Calibrated confidence threshold (`0.15`), accounting for rectangular draft card
    # portraits vs. circular butterfly-framed action-bar turn indicators.
    CONF_THRESHOLD: float = 0.15
    # Top1-vs-Top2 separation check in the weak [0.15, 0.32) band to reject flat Onmyoji 6th-unit turns
    LOW_CONF_MARGIN_CEILING: float = 0.32
    LOW_CONF_MIN_MARGIN: float = 0.045
    # Skin-proof 6th-unit inner-circle (0.72R) + HSV color histogram gating
    INNER_CIRCLE_RADIUS_RATIO: float = 0.72
    INNER_CIRCLE_VETO_CEILING: float = 0.60
    INNER_CIRCLE_MIN_CORR: float = 0.22
    HSV_HIST_MIN_CORR: float = 0.25
    ONMYOJI_CONFIRM_FRAMES: int = 2
    ONMYOJI_SELF_MATCH_THRESH: float = 0.62

    def __init__(self) -> None:
        """Initializes relative avatar ROI ratios, normalized sizes, inner masks, and template buffers."""
        self.px: float = 0.0720
        self.py: float = 0.0180
        self.pw: float = 0.0530
        self.ph: float = 0.0950
        self.pgap: float = 0.0570

        self.rx: float = 0.9410
        self.ry: float = 0.6120
        self.rw: float = 0.0510
        self.rh: float = 0.0900

        self.search_size: tuple[int, int] = (140, 140)
        self.template_size: tuple[int, int] = (110, 110)

        tw, th = self.template_size
        cx_m, cy_m = (tw - 1) * 0.5, (th - 1) * 0.5
        inner_r2 = (min(tw, th) * 0.5 * self.INNER_CIRCLE_RADIUS_RATIO) ** 2
        yy, xx = np.mgrid[0:th, 0:tw]
        self._inner_circle_mask: np.ndarray = ((xx - cx_m) ** 2 + (yy - cy_m) ** 2) <= inner_r2
        self._inner_circle_mask_u8: np.ndarray = np.where(self._inner_circle_mask, 255, 0).astype(
            np.uint8
        )

        self.prep_templates: dict[str, np.ndarray] = {}
        self.slot_to_shiki: dict[str, str] = {}
        self.templates_locked: bool = False
        self.onmyoji_template: np.ndarray | None = None
        self._pending_onmyoji_crop: np.ndarray | None = None
        self._onmyoji_miss_streak: int = 0

    @property
    def has_locked_templates(self) -> bool:
        """Returns True if 5 valid draft portrait templates are locked for the current match."""
        return self.templates_locked and len(self.prep_templates) == 5

    def reset(self) -> None:
        """Clears captured avatar fingerprint templates, 6th-unit cache, and slot bindings."""
        self.prep_templates.clear()
        self.slot_to_shiki.clear()
        self.templates_locked = False
        self.onmyoji_template = None
        self._pending_onmyoji_crop = None
        self._onmyoji_miss_streak = 0

    def bind_picks(self, our_picks: list[str] | None) -> None:
        """Updates `Slot 1..5 -> shikigami` bindings without discarding captured portrait images."""
        if our_picks and len(our_picks) == 5:
            self.slot_to_shiki = {f"Slot {idx + 1}": name for idx, name in enumerate(our_picks)}

    def capture_prep_templates(
        self,
        frame: np.ndarray | None,
        our_picks: list[str] | None = None,
        lock_on_success: bool = False,
    ) -> bool:
        """Captures 5 ally avatar fingerprint templates and optionally locks them for the match."""
        if self.has_locked_templates:
            self.bind_picks(our_picks)
            return True

        if frame is None:
            return False

        h, w = frame.shape[:2]
        if h <= 100 or w <= 100:
            return False

        box_w = int(w * self.pw)
        box_h = int(h * self.ph)
        y_top = int(h * self.py)
        gap = int(w * self.pgap)

        temp_crops: dict[str, np.ndarray] = {}
        for i in range(5):
            slot_num = 5 - i
            slot_name = f"Slot {slot_num}"

            x = int(w * self.px) + (i * gap)
            crop = frame[y_top : y_top + box_h, x : x + box_w]
            if crop.size == 0:
                return False

            mean_val, std_val = cv2.meanStdDev(crop)
            brightness = float(np.mean(mean_val))
            std_dev = float(np.mean(std_val))
            if std_dev < 12.0 or brightness < 15.0:
                return False

            temp_crops[slot_name] = cv2.resize(crop, self.template_size, interpolation=cv2.INTER_LINEAR)

        if len(temp_crops) == 5:
            self.prep_templates = temp_crops
            self.slot_to_shiki.clear()
            self.bind_picks(our_picks)
            if lock_on_success:
                self.templates_locked = True
            return True
        return False

    def extract_active_avatar_crop(self, frame: np.ndarray | None) -> np.ndarray | None:
        """Extracts and normalizes the active action-bar circular avatar patch to `template_size`."""
        if frame is None:
            return None
        h, w = frame.shape[:2]
        if h <= 100 or w <= 100:
            return None
        ax = max(0, int(w * self.rx))
        ay = max(0, int(h * self.ry))
        ax2 = min(w, ax + max(1, int(w * self.rw)))
        ay2 = min(h, ay + max(1, int(h * self.rh)))
        crop = frame[ay:ay2, ax:ax2]
        if crop.size == 0:
            return None
        return cv2.resize(crop, self.template_size, interpolation=cv2.INTER_LINEAR)

    def _compute_inner_hsv_metrics(
        self,
        crop_a: np.ndarray,
        crop_b: np.ndarray,
    ) -> tuple[float, float]:
        """Computes inner-circle (0.72R) normalized pixel correlation and 2D HS histogram score."""
        if crop_a.shape[:2] != self.template_size:
            crop_a = cv2.resize(crop_a, self.template_size, interpolation=cv2.INTER_LINEAR)
        if crop_b.shape[:2] != self.template_size:
            crop_b = cv2.resize(crop_b, self.template_size, interpolation=cv2.INTER_LINEAR)

        gray_a = cv2.cvtColor(crop_a, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gray_b = cv2.cvtColor(crop_b, cv2.COLOR_BGR2GRAY).astype(np.float32)
        vec_a = gray_a[self._inner_circle_mask]
        vec_b = gray_b[self._inner_circle_mask]
        va_zero = vec_a - float(np.mean(vec_a))
        vb_zero = vec_b - float(np.mean(vec_b))
        denom = float(np.linalg.norm(va_zero) * np.linalg.norm(vb_zero))
        pix_corr = float(np.dot(va_zero, vb_zero) / denom) if denom > 1e-6 else 0.0

        hsv_a = cv2.cvtColor(crop_a, cv2.COLOR_BGR2HSV)
        hsv_b = cv2.cvtColor(crop_b, cv2.COLOR_BGR2HSV)
        hist_a = cv2.calcHist([hsv_a], [0, 1], self._inner_circle_mask_u8, [24, 16], [0, 180, 0, 256])
        hist_b = cv2.calcHist([hsv_b], [0, 1], self._inner_circle_mask_u8, [24, 16], [0, 180, 0, 256])
        cv2.normalize(hist_a, hist_a, alpha=0.0, beta=1.0, norm_type=cv2.NORM_MINMAX)
        cv2.normalize(hist_b, hist_b, alpha=0.0, beta=1.0, norm_type=cv2.NORM_MINMAX)
        hsv_corr = float(cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_CORREL))
        return pix_corr, hsv_corr

    def compute_avatar_similarity(
        self,
        crop_a: np.ndarray | None,
        crop_b: np.ndarray | None,
    ) -> float:
        """Computes combined inner-circle (0.72R) structural and HSV similarity between two avatars."""
        if crop_a is None or crop_b is None or crop_a.size == 0 or crop_b.size == 0:
            return 0.0
        pix_corr, hsv_corr = self._compute_inner_hsv_metrics(crop_a, crop_b)
        return (0.65 * pix_corr) + (0.35 * hsv_corr)

    def identify_active_turn(
        self,
        frame: np.ndarray | None,
        allow_onmyoji_learning: bool = False,
    ) -> tuple[str | None, str, float]:
        """Identifies the active acting shikigami (or dynamic 6th-unit Onmyoji) on the action bar."""
        if not self.prep_templates or frame is None:
            return None, UNKNOWN_SHIKIGAMI, 0.0

        h, w = frame.shape[:2]
        pad_w = int(w * self.rw * 0.15)
        pad_h = int(h * self.rh * 0.15)

        ax = max(0, int(w * self.rx) - pad_w)
        ay = max(0, int(h * self.ry) - pad_h)
        aw = int(w * self.rw) + (pad_w * 2)
        ah = int(h * self.rh) + (pad_h * 2)

        current_crop = frame[ay : ay + ah, ax : ax + aw]
        if current_crop.size == 0:
            return None, UNKNOWN_SHIKIGAMI, 0.0

        search_img = cv2.resize(current_crop, self.search_size, interpolation=cv2.INTER_LINEAR)
        method_scores: dict[str, float] = {}
        for slot_name, tmpl_processed in self.prep_templates.items():
            res = cv2.matchTemplate(search_img, tmpl_processed, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, _ = cv2.minMaxLoc(res)
            method_scores[slot_name] = float(max_val)

        sorted_scores = sorted(method_scores.items(), key=lambda x: x[1], reverse=True)
        best_slot, best_score = sorted_scores[0][0], sorted_scores[0][1]
        shiki_name = self.slot_to_shiki.get(best_slot, UNKNOWN_SHIKIGAMI)

        matched_slot: str | None = best_slot if best_score >= self.CONF_THRESHOLD else None

        if (
            matched_slot is not None
            and best_score < self.LOW_CONF_MARGIN_CEILING
            and len(sorted_scores) >= 2
        ):
            distinct_runner_up: float | None = None
            for slot_k, sc in sorted_scores[1:]:
                cand_name = self.slot_to_shiki.get(slot_k, UNKNOWN_SHIKIGAMI)
                if (
                    shiki_name == UNKNOWN_SHIKIGAMI
                    or cand_name == UNKNOWN_SHIKIGAMI
                    or cand_name != shiki_name
                ):
                    distinct_runner_up = sc
                    break
            if (
                distinct_runner_up is not None
                and (best_score - distinct_runner_up) < self.LOW_CONF_MIN_MARGIN
            ):
                matched_slot = None

        active_110 = self.extract_active_avatar_crop(frame)
        if (
            matched_slot is not None
            and best_score < self.INNER_CIRCLE_VETO_CEILING
            and active_110 is not None
        ):
            _, std_act = cv2.meanStdDev(active_110)
            if float(np.mean(std_act)) >= 12.0:
                pix_corr, hsv_corr = self._compute_inner_hsv_metrics(
                    active_110, self.prep_templates[best_slot]
                )
                if pix_corr < self.INNER_CIRCLE_MIN_CORR and hsv_corr < self.HSV_HIST_MIN_CORR:
                    matched_slot = None

        if allow_onmyoji_learning and self.has_locked_templates and active_110 is not None:
            mean_v, std_v = cv2.meanStdDev(active_110)
            has_contrast = float(np.mean(std_v)) >= 12.0 and float(np.mean(mean_v)) >= 15.0

            if self.onmyoji_template is not None:
                onm_sim = self.compute_avatar_similarity(active_110, self.onmyoji_template)
                if onm_sim >= self.ONMYOJI_SELF_MATCH_THRESH and (
                    matched_slot is None or onm_sim > (best_score + 0.05)
                ):
                    self._onmyoji_miss_streak = 0
                    self._pending_onmyoji_crop = None
                    return ONMYOJI_SLOT, DEFAULT_ONMYOJI_NAME, float(onm_sim)

            if matched_slot is None and has_contrast:
                if self._pending_onmyoji_crop is None:
                    self._pending_onmyoji_crop = active_110.copy()
                    self._onmyoji_miss_streak = 1
                elif self.compute_avatar_similarity(active_110, self._pending_onmyoji_crop) >= 0.55:
                    self._onmyoji_miss_streak += 1
                else:
                    self._pending_onmyoji_crop = active_110.copy()
                    self._onmyoji_miss_streak = 1

                if self._onmyoji_miss_streak >= self.ONMYOJI_CONFIRM_FRAMES:
                    self.onmyoji_template = active_110.copy()
                    self._pending_onmyoji_crop = None
                    self._onmyoji_miss_streak = 0
                    return ONMYOJI_SLOT, DEFAULT_ONMYOJI_NAME, 1.0
            elif matched_slot is not None:
                self._onmyoji_miss_streak = 0
                self._pending_onmyoji_crop = None

        if matched_slot is None:
            return None, UNKNOWN_SHIKIGAMI, best_score
        return matched_slot, shiki_name, best_score
