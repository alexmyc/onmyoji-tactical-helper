"""Spatial Unit Tracker Module for Onmyoji Tactical Helper.

Maps YOLOv8 bounding boxes to 5v5 ally and enemy formation slots with zero-drift protection:
1. Formation-coherent 5-unit baseline refresh for BOTH enemy and ally camps (rejecting mid-dash
   vertical/horizontal outliers so attack animations never corrupt canonical anchors).
2. Rigid camera-pan pre-alignment (`_compute_rigid_shift_hints`) for mid/late battle (`< 5`
   alive units) so turn-to-turn `±150 px` camera pans never cause off-by-one slot stealing.
3. Sanity-bounded RANSAC 2D partial affine (`scale ∈ [0.72, 1.38]`, `|rot| <= 18 deg`) with
   outlier-proof median-translation fallback.
4. Exact `O(5 * K)` order-preserving minimum-cost DP slot assignment (zero slot swaps).
5. Velocity-adaptive EMA (smooth `0.30/0.40` on `±4 px` static jitter, rapid `0.85–0.95` snap
   on genuine camera motion) + symmetric 3.5s VFX occlusion grace memory.
"""

import math
import time
from typing import Any

import cv2
import numpy as np


class StateParser:
    """Tracks real-time 5v5 ally and enemy slot coordinates across camera motion and VFX occlusions."""

    OPP_GRACE_PERIOD: float = 3.5
    MY_GRACE_PERIOD: float = 3.5

    # Sanity limits for 2D partial affine matrix (rejects outlier-induced blowups)
    AFFINE_MIN_SCALE: float = 0.72
    AFFINE_MAX_SCALE: float = 1.38
    AFFINE_MAX_ROT_DEG: float = 18.0
    AFFINE_MAX_MEAN_RESIDUAL_RATIO: float = 0.045

    def __init__(self) -> None:
        """Initializes slot anchor ratios, 2D affine baselines, EMA buffers, and diagnostics."""
        self.MY_SLOT_ANCHORS: list[tuple[str, float]] = [
            ("Slot 4", 0.130),
            ("Slot 1", 0.315),
            ("Slot 2", 0.495),
            ("Slot 3", 0.665),
            ("Slot 5", 0.835),
        ]

        self.OPP_SLOT_ANCHORS: list[tuple[str, float]] = [
            ("Slot 5", 0.48),
            ("Slot 3", 0.57),
            ("Slot 2", 0.66),
            ("Slot 1", 0.75),
            ("Slot 4", 0.84),
        ]

        self.baseline_opp: dict[str, tuple[float, float]] = {}
        self.is_opp_baseline_set: bool = False

        self.baseline_my: dict[str, tuple[float, float]] = {}
        self.is_my_baseline_set: bool = False

        self.baseline_w: int = 0
        self.baseline_h: int = 0

        self.smooth_pos_my: dict[str, tuple[float, float]] = {}
        self.smooth_pos_opp: dict[str, tuple[float, float]] = {}
        self.last_seen_opp: dict[str, float] = {}
        self.last_seen_my: dict[str, float] = {}
        self.last_parse_stats: dict[str, Any] = {}

    def reset_baseline(self) -> None:
        """Clears stored baseline positions, EMA buffers, and occlusion timers for BOTH camps."""
        self.reset_opp_camp()
        self.reset_my_camp()
        self.baseline_w = 0
        self.baseline_h = 0

    def reset_opp_camp(self) -> None:
        """Clears enemy baseline, EMA coordinates, and occlusion timers cleanly."""
        self.baseline_opp.clear()
        self.is_opp_baseline_set = False
        self.smooth_pos_opp.clear()
        self.last_seen_opp.clear()

    def reset_my_camp(self) -> None:
        """Clears ally baseline, EMA coordinates, and occlusion timers cleanly."""
        self.baseline_my.clear()
        self.is_my_baseline_set = False
        self.smooth_pos_my.clear()
        self.last_seen_my.clear()

    def _rescale_baselines_if_resized(self, screen_width: int, screen_height: int) -> None:
        """Proportionally rescales baselines and both EMA coordinate maps on live window resize."""
        if (
            screen_width <= 0
            or screen_height <= 0
            or self.baseline_w <= 0
            or self.baseline_h <= 0
        ):
            return
        if screen_width == self.baseline_w and screen_height == self.baseline_h:
            return

        sx = screen_width / float(self.baseline_w)
        sy = screen_height / float(self.baseline_h)

        for k, (bx, by) in list(self.baseline_opp.items()):
            self.baseline_opp[k] = (bx * sx, by * sy)
        for k, (bx, by) in list(self.baseline_my.items()):
            self.baseline_my[k] = (bx * sx, by * sy)
        for k, (mx, my) in list(self.smooth_pos_my.items()):
            self.smooth_pos_my[k] = (mx * sx, my * sy)
        for k, (ox, oy) in list(self.smooth_pos_opp.items()):
            self.smooth_pos_opp[k] = (ox * sx, oy * sy)

        self.baseline_w = screen_width
        self.baseline_h = screen_height

    @staticmethod
    def _is_valid_five_unit_formation(
        boxes: list[dict[str, Any]],
        screen_width: int,
        screen_height: int,
        is_enemy: bool,
        tight_coherence: bool = False,
    ) -> bool:
        """Verifies 5 X-sorted detections form a coherent resting combat formation (not mid-dash or summon)."""
        if len(boxes) != 5 or screen_width <= 0 or screen_height <= 0:
            return False

        xs = [float(b["cx"]) for b in boxes]
        ys = [float(b["cy"]) for b in boxes]
        gaps = [xs[i + 1] - xs[i] for i in range(4)]
        if not all(g >= (screen_width * 0.03) for g in gaps):
            return False

        min_gap = min(gaps)
        max_gap = max(gaps)
        max_gap_ratio = 2.8 if tight_coherence else 3.5
        if max_gap > (min_gap * max_gap_ratio):
            return False

        x_span = xs[4] - xs[0]
        y_span = max(ys) - min(ys)
        if is_enemy:
            max_y_span = screen_height * (0.18 if tight_coherence else 0.26)
            return (screen_width * 0.22) <= x_span <= (screen_width * 0.85) and y_span <= max_y_span
        max_y_span = screen_height * (0.22 if tight_coherence else 0.32)
        return (screen_width * 0.34) <= x_span <= (screen_width * 0.88) and y_span <= max_y_span

    @staticmethod
    def _adaptive_ema_alpha(delta_px: float, base_alpha: float) -> float:
        """Uses smooth `base_alpha` on `±4 px` static jitter, ramping up rapidly on camera pans."""
        if delta_px <= 10.0:
            return base_alpha
        if delta_px >= 42.0:
            return 0.95
        frac = (delta_px - 10.0) / 32.0
        return base_alpha + frac * (0.90 - base_alpha)

    @staticmethod
    def _compute_rigid_shift_hints(
        boxes: list[dict[str, Any]],
        slot_anchors: list[tuple[str, float]],
        ref_positions: dict[str, tuple[float, float]],
        screen_width: int,
        screen_height: int,
        last_seen: dict[str, float],
        current_time: float,
        grace_period: float,
    ) -> dict[str, tuple[float, float]]:
        """Computes rigid camera-pan pre-aligned hints for `< 5` visible units to prevent slot stealing.

        When a camera pan shifts the whole formation by `25..240 px`, matching directly against
        stale `smooth_pos` can associate Slot `i` with Slot `i+1`. This helper tests candidate
        contiguous order-preserving translations `(dx, dy)` and applies the shift only when it
        slashes residual error dramatically while staying within realistic camera-pan bounds.
        """
        if len(boxes) < 2 or len(ref_positions) < 2 or screen_width <= 0 or screen_height <= 0:
            return ref_positions

        # Strictly prioritize currently alive / within-grace slots so defeated slots NEVER absorb a panned ally/enemy!
        ordered_slots = [
            s
            for s, _ in slot_anchors
            if s in ref_positions
            and (not last_seen or (current_time - last_seen.get(s, 0.0)) < grace_period)
        ]
        if len(ordered_slots) < len(boxes):
            ordered_slots = [s for s, _ in slot_anchors if s in ref_positions]
        if len(ordered_slots) < len(boxes) or len(ordered_slots) < 2:
            return ref_positions

        k = len(boxes)
        m = len(ordered_slots)

        def _unshifted_err_for_subset(sub_slots: list[str]) -> float:
            return sum(
                math.hypot(
                    float(boxes[i]["cx"]) - ref_positions[sub_slots[i]][0],
                    float(boxes[i]["cy"]) - ref_positions[sub_slots[i]][1],
                )
                for i in range(k)
            ) / float(k)

        # Evaluate unshifted nearest-slot baseline error
        raw_nn_err = sum(
            min(
                math.hypot(float(b["cx"]) - ref_positions[s][0], float(b["cy"]) - ref_positions[s][1])
                for s in ordered_slots
            )
            for b in boxes
        ) / float(k)

        # Only invoke rigid pan alignment if raw detections are noticeably shifted (> 24 px)
        if raw_nn_err < max(24.0, screen_width * 0.022):
            return ref_positions

        best_shift: tuple[float, float] | None = None
        best_res = float("inf")
        max_dx = screen_width * 0.24
        max_dy = screen_height * 0.16

        # Enumerate order-preserving subsets of size k from m <= 5 slots (at most C(5,3)=10 subsets!)
        def _iter_subsets(start: int, chosen: list[str]) -> Any:
            if len(chosen) == k:
                yield list(chosen)
                return
            need = k - len(chosen)
            for idx in range(start, m - need + 1):
                chosen.append(ordered_slots[idx])
                yield from _iter_subsets(idx + 1, chosen)
                chosen.pop()

        for sub in _iter_subsets(0, []):
            dxs = [float(boxes[i]["cx"]) - ref_positions[sub[i]][0] for i in range(k)]
            dys = [float(boxes[i]["cy"]) - ref_positions[sub[i]][1] for i in range(k)]
            med_dx = float(np.median(dxs))
            med_dy = float(np.median(dys))
            if abs(med_dx) > max_dx or abs(med_dy) > max_dy:
                continue
            residuals = [
                math.hypot(dxs[i] - med_dx, dys[i] - med_dy)
                for i in range(k)
            ]
            mean_res = sum(residuals) / float(k)
            max_res = max(residuals)
            if max_res <= (screen_width * 0.048) and mean_res < best_res:
                # Ensure shift is truly better than unshifted subset alignment
                if mean_res < _unshifted_err_for_subset(sub) * 0.55 and mean_res < raw_nn_err * 0.55:
                    best_res = mean_res
                    best_shift = (med_dx, med_dy)

        if best_shift is None:
            return ref_positions

        sdx, sdy = best_shift
        return {s: (pos[0] + sdx, pos[1] + sdy) for s, pos in ref_positions.items()}

    @classmethod
    def _estimate_affine_predictions(
        cls,
        boxes: list[dict[str, Any]],
        baseline: dict[str, tuple[float, float]],
        match_radius: float,
        screen_width: int = 1280,
        match_hints: dict[str, tuple[float, float]] | None = None,
        active_slots: set[str] | None = None,
    ) -> tuple[dict[str, tuple[float, float]], bool]:
        """Estimates sanity-bounded 2D partial affine transform (with median-shift fallback)."""
        predicted: dict[str, tuple[float, float]] = {}
        if len(boxes) < 2 or not baseline:
            return predicted, False

        eligible_slots = (
            active_slots
            if (active_slots is not None and len(active_slots) >= 2)
            else set(baseline.keys())
        )
        src_pts: list[tuple[float, float]] = []
        dst_pts: list[tuple[float, float]] = []
        used_slots: set[str] = set()
        for b in boxes:
            best_slot: str | None = None
            min_d = float("inf")
            for slot_key, base_pos in baseline.items():
                if slot_key in used_slots or slot_key not in eligible_slots:
                    continue
                ref_pos = match_hints.get(slot_key, base_pos) if match_hints else base_pos
                d = float(math.hypot(float(b["cx"]) - ref_pos[0], float(b["cy"]) - ref_pos[1]))
                if d < min_d:
                    min_d = d
                    best_slot = slot_key
            if min_d < match_radius and best_slot:
                used_slots.add(best_slot)
                src_pts.append(baseline[best_slot])
                dst_pts.append((float(b["cx"]), float(b["cy"])))

        if len(src_pts) >= 3:
            src_arr = np.array(src_pts, dtype=np.float32)
            dst_arr = np.array(dst_pts, dtype=np.float32)
            reproj_thresh = max(8.0, float(screen_width) * 0.025)
            matrix_h, _ = cv2.estimateAffinePartial2D(
                src_arr,
                dst_arr,
                method=cv2.RANSAC,
                ransacReprojThreshold=reproj_thresh,
            )
            if matrix_h is not None:
                a00, a10 = float(matrix_h[0, 0]), float(matrix_h[1, 0])
                scale = math.hypot(a00, a10)
                rot_deg = abs(math.degrees(math.atan2(a10, a00)))
                residuals = [
                    math.hypot(
                        float(matrix_h[0, 0] * sx + matrix_h[0, 1] * sy + matrix_h[0, 2]) - dx,
                        float(matrix_h[1, 0] * sx + matrix_h[1, 1] * sy + matrix_h[1, 2]) - dy,
                    )
                    for (sx, sy), (dx, dy) in zip(src_pts, dst_pts, strict=True)
                ]
                mean_res = sum(residuals) / float(len(residuals))
                if (
                    cls.AFFINE_MIN_SCALE <= scale <= cls.AFFINE_MAX_SCALE
                    and rot_deg <= cls.AFFINE_MAX_ROT_DEG
                    and mean_res <= max(28.0, float(screen_width) * cls.AFFINE_MAX_MEAN_RESIDUAL_RATIO)
                ):
                    for slot_key, base_pos in baseline.items():
                        px = float(matrix_h[0, 0] * base_pos[0] + matrix_h[0, 1] * base_pos[1] + matrix_h[0, 2])
                        py = float(matrix_h[1, 0] * base_pos[0] + matrix_h[1, 1] * base_pos[1] + matrix_h[1, 2])
                        predicted[slot_key] = (px, py)
                    return predicted, True

        # Outlier-proof median-translation fallback when < 3 points or affine exceeded sanity bounds
        if len(src_pts) >= 2:
            med_dx = float(np.median([d[0] - s[0] for s, d in zip(src_pts, dst_pts, strict=True)]))
            med_dy = float(np.median([d[1] - s[1] for s, d in zip(src_pts, dst_pts, strict=True)]))
            if abs(med_dx) <= (screen_width * 0.28) and abs(med_dy) <= (screen_width * 0.18):
                for slot_key, base_pos in baseline.items():
                    predicted[slot_key] = (base_pos[0] + med_dx, base_pos[1] + med_dy)
                return predicted, False

        return predicted, False

    @staticmethod
    def _solve_order_preserving_assignment(
        slot_targets: list[tuple[str, float, float, float, bool]],
        boxes: list[dict[str, Any]],
    ) -> list[tuple[str, int, float]]:
        """Solves exact O(5 * K) monotonic left-to-right minimum-cost slot-to-box assignment.

        Each tuple in `slot_targets` is `(slot_name, tx, ty, radius, has_2d_target)`.
        Unmatched slots incur cost `radius + 1.0`, so every feasible match (`dist < radius`)
        strictly reduces total cost while mathematically forbidding left-to-right slot swaps.
        """
        n_slots = len(slot_targets)
        n_boxes = len(boxes)
        if n_slots == 0 or n_boxes == 0:
            return []

        # Uniform skip penalty prevents outer wider-radius slots from stealing closer inner boxes
        uniform_skip_cost = max(t[3] for t in slot_targets) + 1.0

        # dp[i][j] = minimum total cost for slots[0..i-1] and boxes[0..j-1]
        inf = 1e12
        dp = [[inf] * (n_boxes + 1) for _ in range(n_slots + 1)]
        parent: list[list[tuple[int, int, float] | None]] = [
            [None] * (n_boxes + 1) for _ in range(n_slots + 1)
        ]

        for j in range(n_boxes + 1):
            dp[0][j] = 0.0
        for i in range(1, n_slots + 1):
            dp[i][0] = dp[i - 1][0] + uniform_skip_cost
            parent[i][0] = (i - 1, 0, -1.0)

        for i in range(1, n_slots + 1):
            _, tx, ty, radius, has_2d = slot_targets[i - 1]
            for j in range(1, n_boxes + 1):
                # Option 1: skip slot i-1
                best_val = dp[i - 1][j] + uniform_skip_cost
                best_step: tuple[int, int, float] = (i - 1, j, -1.0)

                # Option 2: skip box j-1
                if dp[i][j - 1] < best_val:
                    best_val = dp[i][j - 1]
                    best_step = (i, j - 1, -1.0)

                # Option 3: match slot i-1 to box j-1 if within radius
                box = boxes[j - 1]
                bx, by = float(box["cx"]), float(box["cy"])
                dist = math.hypot(bx - tx, by - ty) if has_2d else abs(bx - tx)
                if dist < radius:
                    cand = dp[i - 1][j - 1] + dist
                    if cand < best_val:
                        best_val = cand
                        best_step = (i - 1, j - 1, dist)

                dp[i][j] = best_val
                parent[i][j] = best_step

        matches: list[tuple[str, int, float]] = []
        ci, cj = n_slots, n_boxes
        while ci > 0 or cj > 0:
            step = parent[ci][cj]
            if step is None:
                break
            pi, pj, m_dist = step
            if m_dist >= 0.0:
                matches.append((slot_targets[ci - 1][0], cj - 1, m_dist))
            ci, cj = pi, pj

        matches.reverse()
        return matches

    @staticmethod
    def _opp_slot_radius(slot_order_idx: int, tx: float, screen_width: int) -> float:
        """Returns a wider association radius for outer left/right enemy slots under 3D camera zoom."""
        center_offset = abs((tx / float(max(1, screen_width))) - 0.56)
        if slot_order_idx in (0, 4) or center_offset >= 0.16:
            return screen_width * 0.115
        if slot_order_idx in (1, 3) or center_offset >= 0.08:
            return screen_width * 0.090
        return screen_width * 0.075

    @staticmethod
    def _ally_slot_radius(slot_order_idx: int, screen_width: int) -> float:
        """Returns perspective-aware association radius for ally slots (wider on far left/right)."""
        if slot_order_idx in (0, 4):
            return screen_width * 0.115
        return screen_width * 0.090

    @staticmethod
    def _filter_camp_boxes(
        yolo_boxes: list[dict[str, Any]],
        screen_width: int,
        actual_h: int,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Filters and X-sorts raw YOLO detections into valid enemy and ally arena bands."""
        # Enemy band: wide X (0.02..0.98) + realistic arena Y (0.12..0.68) rejects top banners & skill bar
        enemy_boxes = sorted(
            [
                b
                for b in yolo_boxes
                if b.get("cls") == 0
                and (screen_width * 0.02) <= float(b.get("cx", 0.0)) <= (screen_width * 0.98)
                and (actual_h * 0.12) <= float(b.get("cy", 0.0)) <= (actual_h * 0.68)
            ],
            key=lambda b: float(b.get("cx", 0.0)),
        )
        # Ally band: widened X right limit (0.91w) prevents clipping Ally Slot 5 during right-panned turns
        ally_boxes = sorted(
            [
                b
                for b in yolo_boxes
                if b.get("cls") == 1
                and float(b.get("cy", 0.0)) > (actual_h * 0.40)
                and (screen_width * 0.02) <= float(b.get("cx", 0.0)) <= (screen_width * 0.91)
            ],
            key=lambda b: float(b.get("cx", 0.0)),
        )
        return enemy_boxes, ally_boxes

    @staticmethod
    def _init_camp_status(
        my_draft: list[str],
        opp_draft: list[str],
    ) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
        """Builds default 5-slot alive/position status maps for ally and enemy camps."""
        my_status: dict[str, dict[str, Any]] = {
            f"Slot {i}": {
                "name": my_draft[i - 1] if i - 1 < len(my_draft) else f"我方{i}號",
                "alive": False,
                "pos": (0, 0),
            }
            for i in range(1, 6)
        }
        opp_status: dict[str, dict[str, Any]] = {
            f"Slot {i}": {
                "name": opp_draft[i - 1] if i - 1 < len(opp_draft) else f"敵方{i}號",
                "alive": False,
                "pos": (0, 0),
            }
            for i in range(1, 6)
        }
        return my_status, opp_status

    def _refresh_five_unit_baseline(
        self,
        boxes: list[dict[str, Any]],
        slot_anchors: list[tuple[str, float]],
        baseline: dict[str, tuple[float, float]],
        smooth_pos: dict[str, tuple[float, float]],
        screen_width: int,
        actual_h: int,
        is_enemy: bool,
        last_seen: dict[str, float] | None = None,
        current_time: float = 0.0,
        grace_period: float = 3.5,
    ) -> bool:
        """Refreshes canonical 5-unit camp baseline when all 5 detections form a coherent resting line."""
        has_expired_ko = bool(
            len(baseline) == 5
            and last_seen
            and any(
                ts > 0.0 and (current_time - ts) >= grace_period
                for ts in last_seen.values()
            )
        )
        if not self._is_valid_five_unit_formation(
            boxes,
            screen_width,
            actual_h,
            is_enemy=is_enemy,
            tight_coherence=has_expired_ko,
        ):
            return False

        if is_enemy or self.baseline_w <= 0:
            self.baseline_w, self.baseline_h = screen_width, actual_h

        collective_shift = 0.0
        if len(smooth_pos) == 5:
            collective_shift = sum(
                math.hypot(
                    float(boxes[i]["cx"]) - smooth_pos[slot_anchors[i][0]][0],
                    float(boxes[i]["cy"]) - smooth_pos[slot_anchors[i][0]][1],
                )
                for i in range(5)
            ) / 5.0

        for i, box in enumerate(boxes[:5]):
            slot_name = slot_anchors[i][0]
            bx, by = float(box["cx"]), float(box["cy"])
            baseline[slot_name] = (bx, by)
            if collective_shift > (screen_width * 0.03):
                smooth_pos[slot_name] = (bx, by)

        if is_enemy:
            self.is_opp_baseline_set = True
        else:
            self.is_my_baseline_set = True
        return True

    def _predict_camp_positions(
        self,
        boxes: list[dict[str, Any]],
        slot_anchors: list[tuple[str, float]],
        baseline: dict[str, tuple[float, float]],
        smooth_pos: dict[str, tuple[float, float]],
        last_seen: dict[str, float],
        current_time: float,
        grace_period: float,
        screen_width: int,
        actual_h: int,
        five_refreshed: bool,
    ) -> tuple[dict[str, tuple[float, float]], dict[str, tuple[float, float]], bool]:
        """Computes rigid camera-pan pre-alignment hints and sanity-bounded 2D affine predictions."""
        ref_hints = smooth_pos if smooth_pos else baseline
        aligned_hints = (
            baseline
            if five_refreshed
            else self._compute_rigid_shift_hints(
                boxes,
                slot_anchors,
                ref_hints,
                screen_width,
                actual_h,
                last_seen,
                current_time,
                grace_period,
            )
        )
        predicted_pos: dict[str, tuple[float, float]] = {}
        affine_used = False
        if len(baseline) >= 3:
            active_slots = {
                s
                for s in baseline
                if not last_seen or (current_time - last_seen.get(s, 0.0)) < grace_period
            }
            predicted_pos, affine_used = self._estimate_affine_predictions(
                boxes,
                baseline,
                screen_width * 0.115,
                screen_width=screen_width,
                match_hints=aligned_hints,
                active_slots=active_slots if len(active_slots) >= 2 else None,
            )
        return aligned_hints, predicted_pos, affine_used

    def _assign_camp_slots(
        self,
        boxes: list[dict[str, Any]],
        slot_anchors: list[tuple[str, float]],
        status_dict: dict[str, dict[str, Any]],
        baseline: dict[str, tuple[float, float]],
        smooth_pos: dict[str, tuple[float, float]],
        last_seen: dict[str, float],
        predicted_pos: dict[str, tuple[float, float]],
        aligned_hints: dict[str, tuple[float, float]],
        current_time: float,
        grace_period: float,
        screen_width: int,
        actual_h: int,
        five_refreshed: bool,
        is_enemy: bool,
        base_alpha: float,
    ) -> tuple[set[str], set[int], list[float]]:
        """Assigns detections to camp slots via exact order-preserving DP and velocity-adaptive EMA."""
        # Exclude genuinely defeated slots when visible boxes fit inside remaining non-defeated slots
        defeated_slots = {
            s
            for s, ts in last_seen.items()
            if ts > 0.0 and (current_time - ts) >= grace_period
        }
        exclude_defeated = (
            not five_refreshed
            and bool(defeated_slots)
            and len(boxes) <= (5 - len(defeated_slots))
        )

        slot_targets: list[tuple[str, float, float, float, bool]] = []
        for slot_idx, (slot_name, anchor_ratio) in enumerate(slot_anchors):
            if exclude_defeated and slot_name in defeated_slots:
                continue
            target_pos = (
                predicted_pos.get(slot_name)
                or aligned_hints.get(slot_name)
                or smooth_pos.get(slot_name)
                or baseline.get(slot_name)
            )
            tx = target_pos[0] if target_pos else (anchor_ratio * screen_width)
            ty = target_pos[1] if target_pos else 0.0
            slot_radius = (
                self._opp_slot_radius(slot_idx, tx, screen_width)
                if is_enemy
                else self._ally_slot_radius(slot_idx, screen_width)
            )
            slot_targets.append((slot_name, tx, ty, slot_radius, target_pos is not None))

        matches = self._solve_order_preserving_assignment(slot_targets, boxes)

        # Cold-start partial-frame recovery: when no baseline is locked yet and 2..4 units appear
        # on an off-center zoomed/wide arena angle leaving unmatched boxes, try bounded horizontal
        # formation alignment and adopt ONLY if it strictly increases matched detections.
        if not baseline and 2 <= len(boxes) <= 4 and len(matches) < len(boxes) and len(slot_targets) >= len(boxes):
            box_xs = [float(b["cx"]) for b in boxes]
            best_matches = matches
            best_score = (len(matches), -sum(m[2] for m in matches) if matches else -1e9, 0.0)
            k = len(box_xs)
            n_t = len(slot_targets)
            min_dx = -screen_width * 0.24
            max_dx = screen_width * 0.18
            for start in range(n_t - k + 1):
                sub_targets = slot_targets[start : start + k]
                sub_med_x = float(np.median([t[1] for t in sub_targets]))
                box_med_x = float(np.median(box_xs))
                dx_shift = max(min_dx, min(max_dx, box_med_x - sub_med_x))
                if abs(dx_shift) < 12.0:
                    continue
                shifted_targets = [
                    (
                        s_name,
                        max(screen_width * 0.02, min(screen_width * 0.98, tx + dx_shift)),
                        ty,
                        rad,
                        h2d,
                    )
                    for (s_name, tx, ty, rad, h2d) in slot_targets
                ]
                cand_matches = self._solve_order_preserving_assignment(shifted_targets, boxes)
                cand_score = (
                    len(cand_matches),
                    -sum(m[2] for m in cand_matches) if cand_matches else -1e9,
                    -abs(dx_shift),
                )
                if len(cand_matches) > len(matches) and cand_score > best_score:
                    best_score = cand_score
                    best_matches = cand_matches
            matches = best_matches

        assigned_slots: set[str] = set()
        assigned_boxes: set[int] = set()
        residuals: list[float] = []

        for slot_name, b_idx, m_dist in matches:
            assigned_slots.add(slot_name)
            assigned_boxes.add(b_idx)
            residuals.append(m_dist)
            box = boxes[b_idx]
            raw_x, raw_y = float(box["cx"]), float(box["cy"])
            if slot_name in smooth_pos:
                old_x, old_y = smooth_pos[slot_name]
                delta_px = math.hypot(raw_x - old_x, raw_y - old_y)
                alpha = self._adaptive_ema_alpha(delta_px, base_alpha=base_alpha)
                sm_x = alpha * raw_x + (1.0 - alpha) * old_x
                sm_y = alpha * raw_y + (1.0 - alpha) * old_y
            else:
                sm_x, sm_y = raw_x, raw_y

            smooth_pos[slot_name] = (sm_x, sm_y)
            if slot_name not in baseline:
                if self.baseline_w <= 0:
                    self.baseline_w, self.baseline_h = screen_width, actual_h
                baseline[slot_name] = (sm_x, sm_y)
            status_dict[slot_name]["alive"] = True
            status_dict[slot_name]["pos"] = (int(round(sm_x)), int(round(sm_y)))
            last_seen[slot_name] = current_time

        # Pass 2: rescue genuinely revived or >3.5s occluded units via strict order-consistent anchor match
        if exclude_defeated and len(assigned_boxes) < len(boxes):
            leftover_boxes = [i for i in range(len(boxes)) if i not in assigned_boxes]
            slot_order_map = {s: idx for idx, (s, _) in enumerate(slot_anchors)}
            assigned_order_xs = sorted(
                (slot_order_map[s], float(boxes[bi]["cx"]))
                for s, bi, _ in matches
                if s in slot_order_map
            )
            revival_targets: list[tuple[str, float, float, float, bool]] = []
            for slot_idx, (slot_name, anchor_ratio) in enumerate(slot_anchors):
                if slot_name not in defeated_slots or slot_name in assigned_slots:
                    continue
                target_pos = (
                    predicted_pos.get(slot_name)
                    or aligned_hints.get(slot_name)
                    or baseline.get(slot_name)
                    or smooth_pos.get(slot_name)
                )
                tx = target_pos[0] if target_pos else (anchor_ratio * screen_width)
                ty = target_pos[1] if target_pos else 0.0
                base_r = (
                    self._opp_slot_radius(slot_idx, tx, screen_width)
                    if is_enemy
                    else self._ally_slot_radius(slot_idx, screen_width)
                )
                revive_radius = min(base_r * 0.65, screen_width * 0.065)
                revival_targets.append((slot_name, tx, ty, revive_radius, target_pos is not None))

            if revival_targets and leftover_boxes:
                leftover_box_dicts = [boxes[i] for i in leftover_boxes]
                revival_matches = self._solve_order_preserving_assignment(revival_targets, leftover_box_dicts)
                for slot_name, rel_idx, m_dist in revival_matches:
                    orig_b_idx = leftover_boxes[rel_idx]
                    box = boxes[orig_b_idx]
                    raw_x, raw_y = float(box["cx"]), float(box["cy"])
                    s_ord = slot_order_map.get(slot_name, -1)
                    prev_xs = [px for p_ord, px in assigned_order_xs if p_ord < s_ord]
                    next_xs = [nx for n_ord, nx in assigned_order_xs if n_ord > s_ord]
                    if prev_xs and raw_x <= max(prev_xs):
                        continue
                    if next_xs and raw_x >= min(next_xs):
                        continue
                    assigned_slots.add(slot_name)
                    assigned_boxes.add(orig_b_idx)
                    residuals.append(m_dist)
                    smooth_pos[slot_name] = (raw_x, raw_y)
                    if slot_name not in baseline:
                        baseline[slot_name] = (raw_x, raw_y)
                    status_dict[slot_name]["alive"] = True
                    status_dict[slot_name]["pos"] = (int(round(raw_x)), int(round(raw_y)))
                    last_seen[slot_name] = current_time

        return assigned_slots, assigned_boxes, residuals

    def _backfill_enemy_edge_slots(
        self,
        enemy_boxes: list[dict[str, Any]],
        opp_status: dict[str, dict[str, Any]],
        assigned_opp_slots: set[str],
        assigned_opp_boxes: set[int],
        screen_width: int,
        current_time: float,
    ) -> None:
        """Dynamically backfills outer left/right enemy slots revealed after partial initialization."""
        if not (assigned_opp_slots and len(assigned_opp_boxes) < len(enemy_boxes) and len(assigned_opp_slots) < 5):
            return

        assigned_xs = [float(enemy_boxes[i]["cx"]) for i in assigned_opp_boxes]
        min_assigned_x = min(assigned_xs)
        max_assigned_x = max(assigned_xs)
        min_sep = screen_width * 0.035

        unassigned_left = [
            i
            for i in range(len(enemy_boxes))
            if i not in assigned_opp_boxes and float(enemy_boxes[i]["cx"]) <= (min_assigned_x - min_sep)
        ]
        if unassigned_left:
            first_assigned_ord = min(
                idx for idx, (s, _) in enumerate(self.OPP_SLOT_ANCHORS) if s in assigned_opp_slots
            )
            missing_left_slots = [
                self.OPP_SLOT_ANCHORS[idx][0]
                for idx in range(first_assigned_ord - 1, -1, -1)
                if self.OPP_SLOT_ANCHORS[idx][0] not in assigned_opp_slots
            ]
            for b_idx, slot_name in zip(reversed(unassigned_left), missing_left_slots, strict=False):
                bx, by = float(enemy_boxes[b_idx]["cx"]), float(enemy_boxes[b_idx]["cy"])
                assigned_opp_slots.add(slot_name)
                assigned_opp_boxes.add(b_idx)
                self.baseline_opp[slot_name] = (bx, by)
                self.smooth_pos_opp[slot_name] = (bx, by)
                opp_status[slot_name]["alive"] = True
                opp_status[slot_name]["pos"] = (int(round(bx)), int(round(by)))
                self.last_seen_opp[slot_name] = current_time

        unassigned_right = [
            i
            for i in range(len(enemy_boxes))
            if i not in assigned_opp_boxes and float(enemy_boxes[i]["cx"]) >= (max_assigned_x + min_sep)
        ]
        if unassigned_right:
            last_assigned_ord = max(
                idx for idx, (s, _) in enumerate(self.OPP_SLOT_ANCHORS) if s in assigned_opp_slots
            )
            missing_right_slots = [
                self.OPP_SLOT_ANCHORS[idx][0]
                for idx in range(last_assigned_ord + 1, len(self.OPP_SLOT_ANCHORS))
                if self.OPP_SLOT_ANCHORS[idx][0] not in assigned_opp_slots
            ]
            for b_idx, slot_name in zip(unassigned_right, missing_right_slots, strict=False):
                bx, by = float(enemy_boxes[b_idx]["cx"]), float(enemy_boxes[b_idx]["cy"])
                assigned_opp_slots.add(slot_name)
                assigned_opp_boxes.add(b_idx)
                self.baseline_opp[slot_name] = (bx, by)
                self.smooth_pos_opp[slot_name] = (bx, by)
                opp_status[slot_name]["alive"] = True
                opp_status[slot_name]["pos"] = (int(round(bx)), int(round(by)))
                self.last_seen_opp[slot_name] = current_time

    @staticmethod
    def _apply_grace_recovery(
        status_dict: dict[str, dict[str, Any]],
        last_seen: dict[str, float],
        predicted_pos: dict[str, tuple[float, float]],
        aligned_hints: dict[str, tuple[float, float]],
        smooth_pos: dict[str, tuple[float, float]],
        baseline: dict[str, tuple[float, float]],
        current_time: float,
        grace_period: float,
    ) -> None:
        """Restores temporarily occluded units within `grace_period` using affine/EMA/baseline fallbacks."""
        for slot_name, info in status_dict.items():
            if not info["alive"]:
                last_time = last_seen.get(slot_name, 0.0)
                if last_time > 0.0 and (current_time - last_time < grace_period):
                    info["alive"] = True
                    fallback_pos = (
                        predicted_pos.get(slot_name)
                        or aligned_hints.get(slot_name)
                        or smooth_pos.get(slot_name)
                        or baseline.get(slot_name)
                    )
                    if fallback_pos is not None:
                        info["pos"] = (int(round(fallback_pos[0])), int(round(fallback_pos[1])))

    def parse_frame(
        self,
        my_draft: list[str],
        opp_draft: list[str],
        yolo_boxes: list[dict[str, Any]],
        screen_width: int,
        screen_height: int | None = None,
        now: float | None = None,
    ) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
        """Maps single-frame YOLO detections to ally and enemy slot state dictionaries."""
        current_time = time.time() if now is None else float(now)
        actual_h = (
            screen_height
            if (screen_height is not None and screen_height > 0)
            else (int(screen_width * 0.5625) if screen_width > 0 else 0)
        )

        if screen_width > 0 and actual_h > 0:
            self._rescale_baselines_if_resized(screen_width, actual_h)

        enemy_boxes, ally_boxes = self._filter_camp_boxes(yolo_boxes, screen_width, actual_h)
        my_status, opp_status = self._init_camp_status(my_draft, opp_draft)
        if screen_width <= 0:
            return my_status, opp_status

        # 1. Formation-coherent 5-unit canonical baseline refresh for both camps
        opp_five_refreshed = self._refresh_five_unit_baseline(
            enemy_boxes, self.OPP_SLOT_ANCHORS, self.baseline_opp, self.smooth_pos_opp,
            screen_width, actual_h, is_enemy=True,
            last_seen=self.last_seen_opp, current_time=current_time, grace_period=self.OPP_GRACE_PERIOD,
        )
        my_five_refreshed = self._refresh_five_unit_baseline(
            ally_boxes, self.MY_SLOT_ANCHORS, self.baseline_my, self.smooth_pos_my,
            screen_width, actual_h, is_enemy=False,
            last_seen=self.last_seen_my, current_time=current_time, grace_period=self.MY_GRACE_PERIOD,
        )

        # 2. Rigid camera-pan pre-alignment + sanity-bounded 2D partial affine predictions
        opp_aligned_hints, predicted_opp_pos, affine_opp_used = self._predict_camp_positions(
            enemy_boxes, self.OPP_SLOT_ANCHORS, self.baseline_opp, self.smooth_pos_opp,
            self.last_seen_opp, current_time, self.OPP_GRACE_PERIOD,
            screen_width, actual_h, opp_five_refreshed,
        )
        my_aligned_hints, predicted_my_pos, affine_my_used = self._predict_camp_positions(
            ally_boxes, self.MY_SLOT_ANCHORS, self.baseline_my, self.smooth_pos_my,
            self.last_seen_my, current_time, self.MY_GRACE_PERIOD,
            screen_width, actual_h, my_five_refreshed,
        )

        # 3. Exact order-preserving DP slot assignment + velocity-adaptive EMA + edge backfill
        assigned_opp_slots, assigned_opp_boxes, opp_residuals = self._assign_camp_slots(
            enemy_boxes, self.OPP_SLOT_ANCHORS, opp_status, self.baseline_opp, self.smooth_pos_opp,
            self.last_seen_opp, predicted_opp_pos, opp_aligned_hints, current_time,
            self.OPP_GRACE_PERIOD, screen_width, actual_h, opp_five_refreshed,
            is_enemy=True, base_alpha=0.40,
        )
        self._backfill_enemy_edge_slots(
            enemy_boxes, opp_status, assigned_opp_slots, assigned_opp_boxes, screen_width, current_time
        )
        if len(self.baseline_opp) == 5:
            if self.baseline_w <= 0:
                self.baseline_w, self.baseline_h = screen_width, actual_h
            self.is_opp_baseline_set = True

        _, assigned_my_boxes, my_residuals = self._assign_camp_slots(
            ally_boxes, self.MY_SLOT_ANCHORS, my_status, self.baseline_my, self.smooth_pos_my,
            self.last_seen_my, predicted_my_pos, my_aligned_hints, current_time,
            self.MY_GRACE_PERIOD, screen_width, actual_h, my_five_refreshed,
            is_enemy=False, base_alpha=0.30,
        )
        if len(self.baseline_my) == 5:
            if self.baseline_w <= 0:
                self.baseline_w, self.baseline_h = screen_width, actual_h
            self.is_my_baseline_set = True

        # 4. Symmetric temporal grace period recovery for both camps during VFX occlusions
        self._apply_grace_recovery(
            opp_status, self.last_seen_opp, predicted_opp_pos, opp_aligned_hints,
            self.smooth_pos_opp, self.baseline_opp, current_time, self.OPP_GRACE_PERIOD,
        )
        self._apply_grace_recovery(
            my_status, self.last_seen_my, predicted_my_pos, my_aligned_hints,
            self.smooth_pos_my, self.baseline_my, current_time, self.MY_GRACE_PERIOD,
        )

        self.last_parse_stats = {
            "opp_boxes": len(enemy_boxes),
            "opp_matched": len(assigned_opp_boxes),
            "opp_unmatched": max(0, len(enemy_boxes) - len(assigned_opp_boxes)),
            "opp_mean_residual_px": (
                round(sum(opp_residuals) / float(len(opp_residuals)), 2) if opp_residuals else 0.0
            ),
            "my_boxes": len(ally_boxes),
            "my_matched": len(assigned_my_boxes),
            "my_unmatched": max(0, len(ally_boxes) - len(assigned_my_boxes)),
            "my_mean_residual_px": (
                round(sum(my_residuals) / float(len(my_residuals)), 2) if my_residuals else 0.0
            ),
            "affine_opp_used": affine_opp_used,
            "affine_my_used": affine_my_used,
            "opp_five_refreshed": opp_five_refreshed,
            "my_five_refreshed": my_five_refreshed,
        }
        return my_status, opp_status
