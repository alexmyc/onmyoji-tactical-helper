"""Turn and Skill Bar Geometric Detector Module for Onmyoji Tactical Helper.

Restores the proven high-recall CLAHE + HoughCircles + circumferential Sobel ring
turn detector across `SKILL_BAR_ROI` (robust to resolution/aspect shifts and single-button
VFX occlusion), while upgrading leftmost 4th-skill (`slot_1`) detection via:
1. Reusing horizontally aligned circles already detected by full-bar `HoughCircles`
   (with radial Sobel bezel verification against background clutter).
2. Geometry-guided radial Sobel bezel probing extrapolated from the live `(cy, radius, pitch)`
   of the right-side skill buttons (`slot_2`..`slot_4`), rescuing dim/low-contrast or
   aspect-shifted 4th skills that single-pass Hough misses.
3. Dynamic multi-frame 3-vs-4 skill mode updates (never permanently stuck at 3 on Frame 1
   fade-ins or back-to-back 3-skill -> 4-skill ally turns).
4. Circular-mask HSV evaluation preserving proven colored-skill recall plus monochrome
   ink-style active-skill rescue when the golden outer bezel is brightly lit.
"""

import math
import time

import cv2
import numpy as np


class TurnDetector:
    """Detects active player turns and skill button availability via geometric CV."""

    # Radial Sobel bezel verification thresholds for leftmost 4th skill (`slot_1`)
    _SLOT1_ROW_RADIAL_HIT_MIN: float = 0.48
    _SLOT1_ROW_RADIAL_MED_MIN: float = 40.0
    _SLOT1_EXTRAP_RADIAL_HIT_MIN: float = 0.625
    _SLOT1_EXTRAP_QUADRANT_MIN: float = 0.50
    _SLOT1_EXTRAP_RADIAL_MED_MIN: float = 62.0
    _SLOT1_FALLBACK_RADIAL_HIT_MIN: float = 0.54
    _SLOT1_FALLBACK_RADIAL_MED_MIN: float = 45.0
    _SLOT1_MIN_RADIUS_RATIO: float = 0.245
    _SLOT1_DEADZONE_POS_PX: float = 4.0
    _SLOT1_DEADZONE_RAD_PX: float = 3.0
    _SLOT1_EMA_ALPHA: float = 0.25
    _SLOT1_MAX_STEP_PX: float = 4.0

    def __init__(self) -> None:
        """Initializes normalized skill-bar ROIs, debouncing thresholds, and Sobel ring LUTs."""
        self.SKILL_BAR_ROI: tuple[float, float, float, float] = (0.665, 0.85, 0.998, 0.995)
        self.PHYSICAL_SLOTS: dict[str, tuple[float, float, float, float]] = {
            "slot_1": (0.693, 0.875, 0.759, 0.990),
            "slot_2": (0.771, 0.875, 0.837, 0.990),
            "slot_3": (0.849, 0.875, 0.915, 0.990),
            "slot_4": (0.927, 0.875, 0.993, 0.990),
        }

        self.norm_size: tuple[int, int] = (64, 64)

        self.turn_start_time: float = 0.0
        self.turn_loss_time: float = 0.0
        self.is_turn_confirmed: bool = False
        self.lockout_end_time: float = 0.0
        self.locked_skill_mode: int | None = None
        self._raw_turn_streak: int = 0
        self._mode_vote_candidate: int | None = None
        self._mode_vote_streak: int = 0
        self._last_mode_vote_seq: int | None = None

        self.ACTIVATION_THRESHOLD: float = 0.15
        self.MIN_ACTIVATION_FRAMES: int = 2
        self.DEACTIVATION_GRACE: float = 0.15
        self.MODE_SWITCH_CONFIRM_FRAMES: int = 2

        self._clahe: cv2.CLAHE = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))

        # Proven 16-point perimeter LUT for high-recall full-bar turn confirmation
        angles16 = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
        self._ring_cos: np.ndarray = np.cos(angles16)
        self._ring_sin: np.ndarray = np.sin(angles16)

        # 32-point radial-aligned perimeter LUT for background-resistant `slot_1` verification
        angles32 = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False, dtype=np.float32)
        self._ring32_cos: np.ndarray = np.cos(angles32)
        self._ring32_sin: np.ndarray = np.sin(angles32)

        # Precomputed 64x64 circular interior & outer-bezel masks for HSV availability
        yy, xx = np.mgrid[0:64, 0:64]
        dist2_center = (xx - 32) ** 2 + (yy - 32) ** 2
        self._core_circle_mask: np.ndarray = dist2_center <= (20 ** 2)
        self._rim_ring_mask: np.ndarray = (dist2_center >= (24 ** 2)) & (dist2_center <= (30 ** 2))

        self._prev_bar_small: np.ndarray | None = None
        self._prev_bar_shape: tuple[int, int] | None = None
        self._last_raw_turn: bool = False
        self._last_eval_time: float = 0.0
        self._last_frame_seq: int | None = None
        self._eval_gen: int = 0
        # Full-screen (cx, cy, cr) circles of the aligned skill-button row from the last evaluation
        self._last_aligned_circles: list[tuple[int, int, int]] = []
        self._last_slot1_circle: tuple[int, int, int] | None = None
        self._stable_slot1_circle: tuple[float, float, float] | None = None
        self._last_has_slot1: bool = False
        self._last_slot1_eval_gen: int = -1
        self._last_stable_skill_mode: int = 3
        self._last_confirmed_skill_states: dict[str, bool] = {
            "s1": False,
            "s2": False,
            "s3": False,
            "s4": False,
        }
        self.ROI_STATIC_DIFF_THRESH: float = 2.0
        self.ROI_CACHE_MAX_AGE: float = 1.5

    def reset_cache(self) -> None:
        """Clears cached skill-bar ROI diff, confirmation timers, and slot-mode state on match reset."""
        self._prev_bar_small = None
        self._prev_bar_shape = None
        self._last_raw_turn = False
        self._last_eval_time = 0.0
        self._last_frame_seq = None
        self._raw_turn_streak = 0
        self._last_aligned_circles = []
        self._last_slot1_circle = None
        self._stable_slot1_circle = None
        self._last_has_slot1 = False
        self._last_slot1_eval_gen = -1
        self._last_stable_skill_mode = 3
        self._mode_vote_candidate = None
        self._mode_vote_streak = 0
        self._last_mode_vote_seq = None
        self.is_turn_confirmed = False
        self.turn_start_time = 0.0
        self.turn_loss_time = 0.0
        self.lockout_end_time = 0.0
        self.locked_skill_mode = None
        self._last_confirmed_skill_states = {"s1": False, "s2": False, "s3": False, "s4": False}

    def invalidate_skill_mode(self) -> None:
        """Unlocks cached 3/4-skill mode and resets diff cache when consecutive ally turns switch."""
        self.locked_skill_mode = None
        self._mode_vote_candidate = None
        self._mode_vote_streak = 0
        self._last_mode_vote_seq = None
        self._last_slot1_eval_gen = -1
        self._stable_slot1_circle = None
        self._prev_bar_small = None
        self._last_frame_seq = None

    def _verify_circle_ring_edge(
        self,
        gray_img: np.ndarray,
        cx: int,
        cy: int,
        r: int,
        grad_mag: np.ndarray | None = None,
    ) -> bool:
        """Verifies circumferential Sobel gradient density along a candidate circle perimeter."""
        h, w = gray_img.shape[:2]
        if grad_mag is None:
            sobelx = cv2.Sobel(gray_img, cv2.CV_64F, 1, 0, ksize=3)
            sobely = cv2.Sobel(gray_img, cv2.CV_64F, 0, 1, ksize=3)
            grad_mag = np.hypot(sobelx, sobely)

        pxs = (cx + r * self._ring_cos).astype(np.int32)
        pys = (cy + r * self._ring_sin).astype(np.int32)
        valid_mask = (pxs >= 0) & (pxs < w) & (pys >= 0) & (pys < h)
        if not np.any(valid_mask):
            return False

        hit_count = int(np.count_nonzero(grad_mag[pys[valid_mask], pxs[valid_mask]] >= 32.0))
        return hit_count >= 7

    def _radial_ring_metrics(
        self,
        gx: np.ndarray,
        gy: np.ndarray,
        grad_mag: np.ndarray,
        cx: float,
        cy: float,
        r: float,
    ) -> tuple[float, float, float]:
        """Computes 32-point radial-aligned Sobel metrics `(hit_frac, min_quadrant, median_radial)`."""
        h, w = grad_mag.shape[:2]
        if r < 6.0 or h == 0 or w == 0:
            return 0.0, 0.0, 0.0

        pxs = np.rint(cx + r * self._ring32_cos).astype(np.int32)
        pys = np.rint(cy + r * self._ring32_sin).astype(np.int32)
        valid = (pxs >= 0) & (pxs < w) & (pys >= 0) & (pys < h)
        valid_cnt = int(np.count_nonzero(valid))
        if valid_cnt < 24:
            return 0.0, 0.0, 0.0

        vx, vy = pxs[valid], pys[valid]
        vc, vs = self._ring32_cos[valid], self._ring32_sin[valid]
        m = grad_mag[vy, vx]
        abs_rad = np.abs(gx[vy, vx] * vc + gy[vy, vx] * vs)
        cos_align = abs_rad / (m + 1e-6)

        hits = (m >= 32.0) & (cos_align >= 0.62)
        hit_frac = float(np.mean(hits))
        med_rad = float(np.median(np.where(cos_align >= 0.60, np.minimum(abs_rad, 250.0), 0.0)))

        if valid_cnt == 32:
            min_q = float(np.min(np.mean(hits.reshape(4, 8), axis=1)))
        else:
            full_hits = np.zeros(32, dtype=np.float32)
            full_hits[valid] = hits.astype(np.float32)
            min_q = float(np.min(np.mean(full_hits.reshape(4, 8), axis=1)))

        return hit_frac, min_q, med_rad

    @staticmethod
    def _extract_aligned_button_row(
        valid_circles: list[tuple[int, int, int]],
        roi_h: int,
    ) -> list[tuple[int, int, int]]:
        """Finds the largest horizontally aligned row of same-sized circular skill buttons."""
        best_row: list[tuple[int, int, int]] = []
        for c in valid_circles:
            row = [
                other
                for other in valid_circles
                if abs(other[1] - c[1]) / float(max(1, roi_h)) <= 0.08
                and abs(other[2] - c[2]) / float(max(1, max(other[2], c[2]))) <= 0.14
            ]
            if len(row) > len(best_row):
                best_row = row
        if len(best_row) < 2:
            return []
        best_row.sort(key=lambda item: item[0])
        return best_row

    def _eval_single_frame_turn(
        self,
        screen_color: np.ndarray | None,
        frame_seq: int | None = None,
    ) -> bool:
        """Evaluates a single frame for active skill bar buttons using HoughCircles + pixel-diff gating."""
        if screen_color is None:
            return False

        now = time.time()
        if frame_seq is not None and frame_seq == self._last_frame_seq:
            return self._last_raw_turn

        h, w = screen_color.shape[:2]
        rx1, ry1, rx2, ry2 = self.SKILL_BAR_ROI
        x1, y1 = int(w * rx1), int(h * ry1)
        x2, y2 = int(w * rx2), int(h * ry2)

        bar_roi = screen_color[y1:y2, x1:x2]
        if bar_roi.size == 0:
            return False

        roi_h, roi_w = bar_roi.shape[:2]
        gray = cv2.cvtColor(bar_roi, cv2.COLOR_BGR2GRAY)

        curr_small = cv2.resize(gray, (64, 32), interpolation=cv2.INTER_NEAREST)
        if (
            self._prev_bar_small is not None
            and self._prev_bar_shape == (roi_h, roi_w)
            and (now - self._last_eval_time) < self.ROI_CACHE_MAX_AGE
        ):
            abs_delta = cv2.absdiff(curr_small, self._prev_bar_small)
            diff = cv2.mean(abs_delta)[0]
            left_diff = cv2.mean(abs_delta[:, :16])[0]
            if diff < self.ROI_STATIC_DIFF_THRESH and left_diff < self.ROI_STATIC_DIFF_THRESH:
                if frame_seq is not None:
                    self._last_frame_seq = frame_seq
                return self._last_raw_turn

        self._prev_bar_small = curr_small
        self._prev_bar_shape = (roi_h, roi_w)
        self._last_eval_time = now
        self._eval_gen += 1
        if frame_seq is not None:
            self._last_frame_seq = frame_seq

        enhanced = self._clahe.apply(gray)
        blur = cv2.GaussianBlur(enhanced, (5, 5), 0)

        min_r = int(roi_h * 0.20)
        max_r = int(roi_h * 0.42)
        hough_param2 = 42 if roi_h >= 110 else max(34, int(round(42.0 * (roi_h / 110.0))))

        circles = cv2.HoughCircles(
            blur,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=int(roi_w * 0.15),
            param1=120,
            param2=hough_param2,
            minRadius=min_r,
            maxRadius=max_r,
        )

        if circles is None:
            self._last_raw_turn = False
            self._last_aligned_circles = []
            return False

        circles_arr: np.ndarray = np.asarray(np.around(circles[0]), dtype=np.uint16)
        valid_circles: list[tuple[int, int, int]] = []

        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        grad_mag = np.hypot(sobelx, sobely)

        for c in circles_arr:
            cx, cy, cr = int(c[0]), int(c[1]), int(c[2])
            if int(roi_h * 0.20) <= cy <= int(roi_h * 0.80):
                if self._verify_circle_ring_edge(gray, cx, cy, cr, grad_mag=grad_mag):
                    valid_circles.append((cx, cy, cr))

        if len(valid_circles) < 2:
            self._last_raw_turn = False
            self._last_aligned_circles = []
            return False

        valid_structure = False
        for i in range(len(valid_circles)):
            for j in range(i + 1, len(valid_circles)):
                c1, c2 = valid_circles[i], valid_circles[j]
                r_diff = abs(c1[2] - c2[2]) / float(max(c1[2], c2[2]))
                y_diff = abs(c1[1] - c2[1]) / float(roi_h)
                if r_diff <= 0.12 and y_diff <= 0.08:
                    valid_structure = True
                    break
            if valid_structure:
                break

        if valid_structure:
            aligned_local = self._extract_aligned_button_row(valid_circles, roi_h)
            self._last_aligned_circles = [(x1 + cx, y1 + cy, cr) for cx, cy, cr in aligned_local]
        else:
            self._last_aligned_circles = []

        self._last_raw_turn = valid_structure
        return valid_structure

    def is_my_turn(
        self,
        screen_color: np.ndarray | None,
        frame_seq: int | None = None,
    ) -> bool:
        """Determines if it is currently the player's turn with temporal debouncing & lockout."""
        current_time = time.time()

        if current_time < self.lockout_end_time:
            self.turn_start_time = 0.0
            self._raw_turn_streak = 0
            self.is_turn_confirmed = False
            self.invalidate_skill_mode()
            return False

        raw_turn = self._eval_single_frame_turn(screen_color, frame_seq=frame_seq)

        if raw_turn:
            self.turn_loss_time = 0.0
            self._raw_turn_streak += 1
            if self.turn_start_time == 0.0:
                self.turn_start_time = current_time
            if (
                self._raw_turn_streak >= self.MIN_ACTIVATION_FRAMES
                and (current_time - self.turn_start_time) >= self.ACTIVATION_THRESHOLD
            ):
                self.is_turn_confirmed = True
        else:
            self.turn_start_time = 0.0
            self._raw_turn_streak = 0
            if self.turn_loss_time == 0.0:
                self.turn_loss_time = current_time
            if (
                self.is_turn_confirmed
                and (current_time - self.turn_loss_time) >= self.DEACTIVATION_GRACE
            ):
                self.is_turn_confirmed = False
                self._last_confirmed_skill_states = {"s1": False, "s2": False, "s3": False, "s4": False}
                self.invalidate_skill_mode()
                self.lockout_end_time = current_time + 0.50

        return self.is_turn_confirmed

    def _check_button_exists(self, roi_color: np.ndarray | None) -> bool:
        """Checks for a valid circular skill button inside a slot ROI using CLAHE + radial Sobel."""
        if roi_color is None or roi_color.size == 0:
            return False

        norm = cv2.resize(roi_color, self.norm_size, interpolation=cv2.INTER_LINEAR)
        gray = cv2.cvtColor(norm, cv2.COLOR_BGR2GRAY)
        enhanced = self._clahe.apply(gray)
        blur = cv2.GaussianBlur(enhanced, (5, 5), 0)

        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.hypot(gx, gy)

        circles = cv2.HoughCircles(
            blur,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=20,
            param1=100,
            param2=26,
            minRadius=18,
            maxRadius=31,
        )
        if circles is not None:
            circles_arr: np.ndarray = np.asarray(np.around(circles[0]), dtype=np.uint16)
            for c in circles_arr:
                cx, cy, cr = int(c[0]), int(c[1]), int(c[2])
                if abs(cx - 32) <= 9 and abs(cy - 31) <= 9:
                    hit, min_q, med_rad = self._radial_ring_metrics(gx, gy, grad_mag, cx, cy, cr)
                    if (
                        hit >= self._SLOT1_FALLBACK_RADIAL_HIT_MIN
                        and min_q >= self._SLOT1_EXTRAP_QUADRANT_MIN
                        and med_rad >= self._SLOT1_FALLBACK_RADIAL_MED_MIN
                    ):
                        return True

        # Direct radial bezel fallback for dark/low-contrast buttons missed by HoughCircles
        for cr in (21, 23, 25, 27, 29):
            for cy in (29, 31, 33):
                for cx in (30, 32, 34):
                    hit, min_q, med_rad = self._radial_ring_metrics(gx, gy, grad_mag, cx, cy, cr)
                    if (
                        hit >= self._SLOT1_EXTRAP_RADIAL_HIT_MIN
                        and min_q >= self._SLOT1_EXTRAP_QUADRANT_MIN
                        and med_rad >= self._SLOT1_EXTRAP_RADIAL_MED_MIN
                    ):
                        return True
        return False

    @staticmethod
    def _estimate_button_pitch(
        right_anchors: list[tuple[int, int, int]],
        frame_w: int,
    ) -> float:
        """Estimates live horizontal inter-button spacing from adjacent right-side circles."""
        default_dx = frame_w * 0.078
        if len(right_anchors) < 2:
            return default_dx
        gaps = [
            float(right_anchors[i + 1][0] - right_anchors[i][0])
            for i in range(len(right_anchors) - 1)
        ]
        single_step_gaps = [g for g in gaps if (default_dx * 0.70) <= g <= (default_dx * 1.35)]
        return float(np.median(single_step_gaps)) if single_step_gaps else default_dx

    @staticmethod
    def _has_valid_button_interior(
        strip_bgr: np.ndarray,
        local_cx: int,
        local_cy: int,
        radius: int,
    ) -> bool:
        """Verifies non-flat button interior brightness/contrast so faint bg edges cannot fake `slot_1`."""
        sh, sw = strip_bgr.shape[:2]
        if radius <= 0 or sh <= 0 or sw <= 0:
            return False
        y1 = max(0, local_cy - radius)
        y2 = min(sh, local_cy + radius)
        x1 = max(0, local_cx - radius)
        x2 = min(sw, local_cx + radius)
        patch = strip_bgr[y1:y2, x1:x2]
        if patch.size == 0 or patch.shape[0] < 8 or patch.shape[1] < 8:
            return False
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        if float(np.std(gray)) < 14.0:
            return False
        v_ch = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)[:, :, 2]
        return float(np.percentile(v_ch, 90)) >= 70.0

    def _match_aligned_slot1_candidate(
        self,
        left_candidates: list[tuple[int, int, int]],
        right_anchors: list[tuple[int, int, int]],
        pitch_dx: float,
        roi_h: int,
        strip_bgr: np.ndarray,
        gx: np.ndarray,
        gy: np.ndarray,
        grad_mag: np.ndarray,
        strip_x1: int,
        strip_y1: int,
    ) -> tuple[int, int, int] | None:
        """Pathway 1: verifies a leftmost aligned circle already detected by full-bar HoughCircles."""
        if not left_candidates or not right_anchors:
            return None
        row_cy = int(round(float(np.median([c[1] for c in right_anchors]))))
        row_r = float(np.median([c[2] for c in right_anchors]))
        min_r = max(14, int(roi_h * self._SLOT1_MIN_RADIUS_RATIO))

        expected_left_x = right_anchors[0][0] - pitch_dx
        best_left = min(left_candidates, key=lambda c: abs(c[0] - expected_left_x))
        lx, ly, lr = best_left
        if lr < min_r:
            return None
        if abs(ly - row_cy) > max(6, int(round(row_r * 0.25))):
            return None
        if not ((row_r * 0.80) <= lr <= (row_r * 1.22)):
            return None
        dist_to_anchor = float(right_anchors[0][0] - lx)
        if not ((pitch_dx * 0.60) <= dist_to_anchor <= (pitch_dx * 1.45)):
            return None

        local_cx = lx - strip_x1
        local_cy = ly - strip_y1
        if not self._has_valid_button_interior(strip_bgr, local_cx, local_cy, lr):
            return None

        hit, min_q, med_rad = self._radial_ring_metrics(
            gx, gy, grad_mag, local_cx, local_cy, lr
        )
        if (
            hit >= self._SLOT1_ROW_RADIAL_HIT_MIN
            and min_q >= 0.375
            and med_rad >= self._SLOT1_ROW_RADIAL_MED_MIN
        ):
            return best_left
        return None

    def _probe_extrapolated_slot1(
        self,
        right_anchors: list[tuple[int, int, int]],
        pitch_dx: float,
        frame_w: int,
        roi_h: int,
        canon_cx: int,
        strip_bgr: np.ndarray,
        gx: np.ndarray,
        gy: np.ndarray,
        grad_mag: np.ndarray,
        strip_x1: int,
        strip_y1: int,
    ) -> tuple[int, int, int] | None:
        """Pathway 2: vectorized geometry-guided radial bezel probe extrapolated from right anchors."""
        sh, sw = grad_mag.shape[:2]
        row_cy = int(round(float(np.median([c[1] for c in right_anchors]))))
        row_r = int(round(float(np.median([c[2] for c in right_anchors]))))
        min_r = max(14, int(roi_h * self._SLOT1_MIN_RADIUS_RATIO))
        if row_r < min_r:
            return None
        leftmost_rx = right_anchors[0][0]

        if int(frame_w * 0.768) <= leftmost_rx <= int(frame_w * 0.845):
            target_cxs = [int(round(leftmost_rx - pitch_dx))]
            if abs(target_cxs[0] - canon_cx) > max(12, int(row_r * 0.35)):
                target_cxs.append(canon_cx)
        else:
            target_cxs = [canon_cx]
            two_step_cx = int(round(leftmost_rx - 2.0 * pitch_dx))
            if (
                int(frame_w * 0.65) <= two_step_cx <= int(frame_w * 0.765)
                and abs(two_step_cx - canon_cx) > max(12, int(row_r * 0.35))
            ):
                target_cxs.append(two_step_cx)

        dx_span = max(8, int(round(row_r * 0.28)))
        dx_step = max(2, dx_span // 4)
        dy_step = max(2, int(round(row_r * 0.07)))
        dr_step = max(2, int(round(row_r * 0.06)))

        cand_cx_list = sorted(
            {base_cx + dcx for base_cx in target_cxs for dcx in range(-dx_span, dx_span + 1, dx_step)}
        )
        cand_cy_arr = np.array([row_cy - dy_step, row_cy, row_cy + dy_step], dtype=np.float32)
        cand_r_arr = np.array(
            [max(min_r, row_r - dr_step), row_r, row_r + dr_step], dtype=np.float32
        )
        cx_grid, cy_grid, r_grid = np.meshgrid(
            np.array(cand_cx_list, dtype=np.float32), cand_cy_arr, cand_r_arr, indexing="ij"
        )
        cxs_f = cx_grid.reshape(-1)
        cys_f = cy_grid.reshape(-1)
        rs_f = r_grid.reshape(-1)

        local_cx = cxs_f - float(strip_x1)
        local_cy = cys_f - float(strip_y1)
        px = np.rint(local_cx[:, None] + rs_f[:, None] * self._ring32_cos[None, :]).astype(np.int32)
        py = np.rint(local_cy[:, None] + rs_f[:, None] * self._ring32_sin[None, :]).astype(np.int32)
        valid_pts = (px >= 0) & (px < sw) & (py >= 0) & (py < sh)
        valid_counts = np.count_nonzero(valid_pts, axis=1)

        px_safe = np.clip(px, 0, sw - 1)
        py_safe = np.clip(py, 0, sh - 1)
        m = grad_mag[py_safe, px_safe]
        abs_rad = np.abs(
            gx[py_safe, px_safe] * self._ring32_cos[None, :]
            + gy[py_safe, px_safe] * self._ring32_sin[None, :]
        )
        cos_align = abs_rad / (m + 1e-6)

        hits = valid_pts & (m >= 32.0) & (cos_align >= 0.62)
        denom = np.maximum(valid_counts.astype(np.float32), 1.0)
        hit_fracs = np.sum(hits, axis=1).astype(np.float32) / denom
        min_qs = np.min(np.mean(hits.reshape(-1, 4, 8), axis=2), axis=1)
        proj_vals = np.where(valid_pts & (cos_align >= 0.60), np.minimum(abs_rad, 250.0), 0.0)
        med_rads = np.median(proj_vals, axis=1)

        scores = np.where(valid_counts >= 24, hit_fracs + (med_rads / 250.0), -1.0)
        best_idx = int(np.argmax(scores))
        if (
            scores[best_idx] > 0.0
            and float(hit_fracs[best_idx]) >= self._SLOT1_EXTRAP_RADIAL_HIT_MIN
            and float(min_qs[best_idx]) >= self._SLOT1_EXTRAP_QUADRANT_MIN
            and float(med_rads[best_idx]) >= self._SLOT1_EXTRAP_RADIAL_MED_MIN
        ):
            cand_cx = int(cxs_f[best_idx])
            cand_cy = int(cys_f[best_idx])
            cand_r = int(rs_f[best_idx])
            if not self._has_valid_button_interior(
                strip_bgr, cand_cx - strip_x1, cand_cy - strip_y1, cand_r
            ):
                return None
            return (cand_cx, cand_cy, cand_r)
        return None

    def _detect_slot1_button(
        self,
        screen_color: np.ndarray,
    ) -> tuple[bool, tuple[int, int, int] | None]:
        """Detects whether the leftmost 4th skill (`slot_1`) is present using live row geometry.

        Combines two background-resistant pathways:
        1. Direct reuse of a leftmost circle already found in `_last_aligned_circles` by
           full-bar CLAHE `HoughCircles`, verified via 32-pt radial Sobel alignment & interior check.
        2. Geometry-guided radial Sobel bezel probing extrapolated from the right-side buttons'
           live `(cy, radius, horizontal_pitch)`, rejecting sub-button radius/flat-bg artifacts.
        """
        h, w = screen_color.shape[:2]
        if h <= 0 or w <= 0:
            return False, None

        # Extract a compact left-side strip (`x: 0.62..0.80`) covering canonical & aspect-shifted `slot_1`
        # so Sobel runs on <18% of frame width and 16:10 / 3:2 shifted 4th skills remain unclipped.
        strip_x1 = max(0, int(w * 0.62))
        strip_y1 = max(0, int(h * self.SKILL_BAR_ROI[1]))
        strip_x2 = min(w, int(w * 0.80))
        strip_y2 = min(h, int(h * self.SKILL_BAR_ROI[3]))
        roi_h = max(1, int(h * self.SKILL_BAR_ROI[3]) - int(h * self.SKILL_BAR_ROI[1]))
        strip_bgr = screen_color[strip_y1:strip_y2, strip_x1:strip_x2]
        if strip_bgr.size == 0:
            return False, None

        strip_gray = cv2.cvtColor(strip_bgr, cv2.COLOR_BGR2GRAY)
        gx = cv2.Sobel(strip_gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(strip_gray, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.hypot(gx, gy)

        aligned = self._last_aligned_circles
        right_anchors = [c for c in aligned if c[0] >= int(w * 0.768)]
        left_candidates = [c for c in aligned if int(w * 0.655) <= c[0] < int(w * 0.768)]
        pitch_dx = self._estimate_button_pitch(right_anchors, w)

        matched_left = self._match_aligned_slot1_candidate(
            left_candidates, right_anchors, pitch_dx, roi_h, strip_bgr, gx, gy, grad_mag, strip_x1, strip_y1
        )
        if matched_left is not None:
            return True, matched_left

        s1_rx1, s1_ry1, s1_rx2, s1_ry2 = self.PHYSICAL_SLOTS["slot_1"]
        canon_cx = int(round(w * (s1_rx1 + s1_rx2) * 0.5))
        canon_cy = int(round(h * (s1_ry1 + s1_ry2) * 0.5))

        if right_anchors:
            probed = self._probe_extrapolated_slot1(
                right_anchors, pitch_dx, w, roi_h, canon_cx, strip_bgr, gx, gy, grad_mag, strip_x1, strip_y1
            )
            return (probed is not None), probed

        # Isolated call fallback (e.g., direct `get_skill_mapping()` call without prior `_eval_single_frame_turn`)
        x1, y1 = int(w * s1_rx1), int(h * s1_ry1)
        x2, y2 = int(w * s1_rx2), int(h * s1_ry2)
        slot1_roi = screen_color[y1:y2, x1:x2]
        if slot1_roi.size > 0 and self._check_button_exists(slot1_roi):
            est_r = max(12, int(round(min(x2 - x1, y2 - y1) * 0.42)))
            return True, (canon_cx, canon_cy, est_r)
        return False, None

    def _update_stable_slot1_circle(
        self,
        has_slot1: bool,
        raw_circle: tuple[int, int, int] | None,
    ) -> None:
        """Applies deadzone lock + clamped EMA smoothing to `slot_1` coordinates to prevent S1 jitter."""
        if not has_slot1 or raw_circle is None:
            self._stable_slot1_circle = None
            return

        cx, cy, r = float(raw_circle[0]), float(raw_circle[1]), float(raw_circle[2])
        if self._stable_slot1_circle is None:
            self._stable_slot1_circle = (cx, cy, r)
            return

        sx, sy, sr = self._stable_slot1_circle
        dx, dy = cx - sx, cy - sy
        dist = math.hypot(dx, dy)
        dr = r - sr

        if dist <= self._SLOT1_DEADZONE_POS_PX and abs(dr) <= self._SLOT1_DEADZONE_RAD_PX:
            return
        if dist > 45.0:
            self._stable_slot1_circle = (cx, cy, r)
            return

        step_x = dx * self._SLOT1_EMA_ALPHA
        step_y = dy * self._SLOT1_EMA_ALPHA
        step_len = math.hypot(step_x, step_y)
        if step_len > self._SLOT1_MAX_STEP_PX and step_len > 1e-6:
            scale = self._SLOT1_MAX_STEP_PX / step_len
            step_x *= scale
            step_y *= scale
        new_r = sr + max(-2.0, min(2.0, dr * self._SLOT1_EMA_ALPHA))
        self._stable_slot1_circle = (sx + step_x, sy + step_y, new_r)

    def _resolve_skill_mode(
        self,
        has_slot1: bool,
        frame_seq: int | None = None,
    ) -> int:
        """Resolves 3-vs-4 skill layout with 2-frame anti-flicker dynamic transitions."""
        detected_mode = 4 if has_slot1 else 3
        vote_seq = self._eval_gen if frame_seq is None else frame_seq

        if self.locked_skill_mode is None:
            self.locked_skill_mode = detected_mode
            self._last_stable_skill_mode = detected_mode
            self._mode_vote_candidate = None
            self._mode_vote_streak = 0
            self._last_mode_vote_seq = vote_seq
            return self.locked_skill_mode

        if detected_mode == self.locked_skill_mode:
            self._mode_vote_candidate = None
            self._mode_vote_streak = 0
            self._last_stable_skill_mode = self.locked_skill_mode
            return self.locked_skill_mode

        if vote_seq != self._last_mode_vote_seq:
            self._last_mode_vote_seq = vote_seq
            if self._mode_vote_candidate == detected_mode:
                self._mode_vote_streak += 1
            else:
                self._mode_vote_candidate = detected_mode
                self._mode_vote_streak = 1

            if self._mode_vote_streak >= self.MODE_SWITCH_CONFIRM_FRAMES:
                self.locked_skill_mode = detected_mode
                self._last_stable_skill_mode = detected_mode
                self._mode_vote_candidate = None
                self._mode_vote_streak = 0

        return self.locked_skill_mode

    def get_skill_mapping(
        self,
        screen_color: np.ndarray | None,
        frame_seq: int | None = None,
    ) -> dict[str, str | None]:
        """Maps logical skills ('s1'..'s4') to physical slots ('slot_1'..'slot_4') for 3/4-skill units."""
        default_4_mapping: dict[str, str | None] = {
            "s1": "slot_1",
            "s2": "slot_2",
            "s3": "slot_3",
            "s4": "slot_4",
        }
        mapping_3: dict[str, str | None] = {
            "s1": "slot_2",
            "s2": "slot_3",
            "s3": "slot_4",
            "s4": None,
        }

        if not self.is_turn_confirmed or screen_color is None:
            return mapping_3 if self._last_stable_skill_mode == 3 else default_4_mapping

        raw_ok = self._eval_single_frame_turn(screen_color, frame_seq=frame_seq)
        if not raw_ok:
            if self.locked_skill_mode == 3 or (
                self.locked_skill_mode is None and self._last_stable_skill_mode == 3
            ):
                return mapping_3
            return default_4_mapping

        if self._last_slot1_eval_gen != self._eval_gen:
            has_slot1, slot1_circle = self._detect_slot1_button(screen_color)
            self._last_has_slot1 = has_slot1
            self._last_slot1_circle = slot1_circle
            self._update_stable_slot1_circle(has_slot1, slot1_circle)
            self._last_slot1_eval_gen = self._eval_gen
        else:
            has_slot1 = self._last_has_slot1

        mode = self._resolve_skill_mode(has_slot1, frame_seq=frame_seq)
        return default_4_mapping if mode == 4 else mapping_3

    def _evaluate_slot_hsv_available(self, roi_bgr: np.ndarray) -> bool:
        """Evaluates lit/available skill status on a button ROI with monochrome lit-bezel rescue."""
        norm_roi = cv2.resize(roi_bgr, self.norm_size, interpolation=cv2.INTER_LINEAR)
        hsv = cv2.cvtColor(norm_roi, cv2.COLOR_BGR2HSV)

        s_in = hsv[:, :, 1][self._core_circle_mask]
        v_in = hsv[:, :, 2][self._core_circle_mask]

        v_mean = float(np.mean(v_in))
        v_90 = float(np.percentile(v_in, 90))
        s_mean = float(np.mean(s_in))
        s_85 = float(np.percentile(s_in, 85))

        if v_mean < 75.0 or v_90 < 110.0:
            return False

        if s_mean >= 30.0 or s_85 >= 45.0:
            return True

        # Rescue bright monochrome/ink active skills whose outer golden bezel is still brightly lit,
        # while rejecting grayed-out/desaturated cooldown skills whose bezel also turns dim/gray.
        if v_mean >= 115.0 and v_90 >= 180.0:
            rim_v = float(np.mean(hsv[:, :, 2][self._rim_ring_mask]))
            rim_s = float(np.mean(hsv[:, :, 1][self._rim_ring_mask]))
            if rim_v >= 120.0 and rim_s >= 45.0:
                return True

        return False

    def get_effective_physical_slots(
        self,
        img_w: int,
        img_h: int,
    ) -> dict[str, tuple[float, float, float, float]]:
        """Returns normalized physical slot boxes using the stabilized `slot_1` circle when active."""
        slots = dict(self.PHYSICAL_SLOTS)
        circle_ref = self._stable_slot1_circle or self._last_slot1_circle
        if self._last_has_slot1 and circle_ref is not None and img_w > 0 and img_h > 0:
            s1_cx, s1_cy, s1_r = circle_ref
            half = max(16.0, float(s1_r) * 1.15)
            slots["slot_1"] = (
                max(0.0, (s1_cx - half) / float(img_w)),
                max(0.0, (s1_cy - half) / float(img_h)),
                min(1.0, (s1_cx + half) / float(img_w)),
                min(1.0, (s1_cy + half) / float(img_h)),
            )
        return slots

    def detect_available_skills(
        self,
        screen_color: np.ndarray | None,
        frame_seq: int | None = None,
    ) -> dict[str, bool]:
        """Evaluates skill availability (lit vs. grayed-out/cooldown) via normalized HSV metrics."""
        if screen_color is None or not self.is_turn_confirmed:
            return {"s1": False, "s2": False, "s3": False, "s4": False}

        # Preserve last confirmed skill states during the 0.15s DEACTIVATION_GRACE VFX flicker
        if not self._eval_single_frame_turn(screen_color, frame_seq=frame_seq):
            return dict(self._last_confirmed_skill_states)

        h, w = screen_color.shape[:2]
        mapping = self.get_skill_mapping(screen_color, frame_seq=frame_seq)
        skill_states: dict[str, bool] = {}

        for logical_name in ("s1", "s2", "s3", "s4"):
            physical_slot = mapping[logical_name]
            if physical_slot is None:
                skill_states[logical_name] = False
                continue

            # For `slot_1`, never evaluate empty background if `slot_1` is absent on the current frame;
            # when present, crop around its stabilized detected circle center to tolerate aspect shifts.
            if physical_slot == "slot_1":
                if not self._last_has_slot1:
                    skill_states[logical_name] = False
                    continue
                circle_ref = self._stable_slot1_circle or self._last_slot1_circle
                if circle_ref is not None:
                    s1_cx = int(round(circle_ref[0]))
                    s1_cy = int(round(circle_ref[1]))
                    half_box = max(16, int(round(circle_ref[2] * 1.15)))
                    x1 = max(0, s1_cx - half_box)
                    y1 = max(0, s1_cy - half_box)
                    x2 = min(w, s1_cx + half_box)
                    y2 = min(h, s1_cy + half_box)
                    roi = screen_color[y1:y2, x1:x2]
                else:
                    rx1, ry1, rx2, ry2 = self.PHYSICAL_SLOTS["slot_1"]
                    roi = screen_color[int(h * ry1) : int(h * ry2), int(w * rx1) : int(w * rx2)]
            else:
                rx1, ry1, rx2, ry2 = self.PHYSICAL_SLOTS[physical_slot]
                roi = screen_color[int(h * ry1) : int(h * ry2), int(w * rx1) : int(w * rx2)]

            if roi.size == 0:
                skill_states[logical_name] = False
                continue

            skill_states[logical_name] = self._evaluate_slot_hsv_available(roi)

        self._last_confirmed_skill_states = dict(skill_states)
        return skill_states
