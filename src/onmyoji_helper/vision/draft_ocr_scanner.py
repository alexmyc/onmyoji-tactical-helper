"""Draft Screen OCR Scanner Module for Onmyoji Tactical Helper.

Encapsulates RapidOCR lazy initialization (DirectML/CPU memory-isolated, `use_cls=False`
with high-recall DBNet parameters `det_thresh=0.14` / `det_unclip_ratio=2.0`),
4-zone dark-aware LAB-CLAHE + adaptive Gamma + unsharp preprocessing, adaptive target-height
scaling across shrunk/native/enlarged windows, dark seam separation between stitched ally/opp
ROIs, vertical multi-box name merging, 8x4 local-grid motion-diff gating, and sliding-window
two-tier confidence verification.
"""

import logging
import time
from collections import deque
from collections.abc import Callable, Iterable
from typing import Any

import cv2
import numpy as np

from onmyoji_helper.domain.draft_matcher import (
    clean_ocr_text,
    strip_ban_ui_phrases,
)

logger = logging.getLogger("OnmyojiHelper")

# Adaptive target height band for `roi_opp_color` (`h_opp ≈ 0.56 * client_h`):
# - Shrunk window (e.g. 540p, h_opp≈297, glyph≈15px): upscales to 400px (glyph≈21px) via INTER_LINEAR.
# - Native window (e.g. 720p–833p, h_opp≈380–460, glyph≈20–25px): kept 1:1 without blur!
# - Enlarged/1080p+ window (h_opp>460, glyph≈30–45px): area-downscales to 440px via INTER_AREA,
#   suppressing high-res background filigree and preventing over-stretched brush strokes.
MIN_TARGET_OPP_ROI_HEIGHT: int = 380
UPSCALED_OPP_ROI_HEIGHT: int = 400
MAX_TARGET_OPP_ROI_HEIGHT: int = 460
DOWNSCALED_OPP_ROI_HEIGHT: int = 440

OCR_FALLBACK_INTERVAL: float = 1.2
IN_BATTLE_DIFF_INTERVAL: float = 4.5
POST_PICK_BAN_SCAN_SEC: float = 25.0
TOP_BAN_PAD_PX: int = 10
STITCH_GAP_PX: int = 12
DRAFT_MEAN_DIFF_THRESH: float = 3.2
DRAFT_PEAK_DIFF_THRESH: float = 12.0
DRAFT_GRID_DIFF_THRESH: float = 2.0
DRAFT_GRID_CHANGED_RATIO: float = 0.022
DRAFT_GRID_PIXEL_DELTA: int = 10
DEFAULT_MIN_OCR_CONFIDENCE: float = 0.42
DEFAULT_KNOWN_TOKEN_MIN_CONFIDENCE: float = 0.28
DEFAULT_MIN_CONSECUTIVE_FRAMES: int = 2
TEMPORAL_VOTE_WINDOW_SEC: float = 3.0

# Dark-frame / localized shadowed-zone enhancement thresholds
DARK_FRAME_MEAN_THRESH: float = 105.0
DARK_ZONE_MEAN_THRESH: float = 75.0
FLAT_FRAME_STD_THRESH: float = 2.2

_CLAHE_MILD = cv2.createCLAHE(clipLimit=2.6, tileGridSize=(8, 8))
_CLAHE_STRONG = cv2.createCLAHE(clipLimit=3.4, tileGridSize=(8, 8))
_GAMMA_LUT_CACHE: dict[int, np.ndarray] = {}

# UI-structural Ban / Post-Pick Extra-Ban header keywords
_DRAFT_HEADER_KEYWORDS: frozenset[str] = frozenset(
    {"禁", "禁選", "禁选", "禁用", "加禁", "已禁", "被禁", "對方禁", "对方禁"}
)


def _get_gamma_lut(gamma: float) -> np.ndarray:
    key = int(round(gamma * 100))
    lut = _GAMMA_LUT_CACHE.get(key)
    if lut is None:
        g = max(0.25, min(gamma, 1.5))
        lut = np.array([((i / 255.0) ** g) * 255.0 for i in range(256)], dtype=np.uint8)
        _GAMMA_LUT_CACHE[key] = lut
    return lut


def preprocess_draft_roi_for_ocr(
    roi_bgr: np.ndarray,
    dark_mean_thresh: float = DARK_FRAME_MEAN_THRESH,
    dark_zone_thresh: float = DARK_ZONE_MEAN_THRESH,
) -> tuple[np.ndarray, bool]:
    """Applies localized 4-zone dark-frame rescue (percentile LUT + LAB-CLAHE + Gamma + unsharp).

    - Well-lit native frames (`mean >= 105` and all 4 horizontal zones `>= 75`) pass through
      unmodified with minimal overhead.
    - Pure flat/black synthetic frames (`std < 2.2`) pass through untouched without amplifying noise.
    - Dimmed draft panels or locally shadowed columns automatically receive LAB-CLAHE, adaptive
      Gamma lift, and gentle unsharp masking to clarify stylized calligraphy strokes.
    """
    if roi_bgr is None or roi_bgr.size == 0 or roi_bgr.ndim < 3:
        return roi_bgr, False

    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    mean_arr, std_arr = cv2.meanStdDev(gray)
    mean_val = float(mean_arr[0][0])
    std_val = float(std_arr[0][0])

    if std_val < FLAT_FRAME_STD_THRESH:
        return roi_bgr, False

    gw = gray.shape[1]
    if gw >= 16:
        q = gw // 4
        min_zone_mean = min(
            float(np.mean(gray[:, 0:q])),
            float(np.mean(gray[:, q : 2 * q])),
            float(np.mean(gray[:, 2 * q : 3 * q])),
            float(np.mean(gray[:, 3 * q : gw])),
        )
    else:
        min_zone_mean = mean_val

    if mean_val >= dark_mean_thresh and min_zone_mean >= dark_zone_thresh:
        return roi_bgr, False

    work = roi_bgr
    stretched = False
    if mean_val < 48.0:
        sample_g = gray[::2, ::2] if gray.size > 65536 else gray
        p_lo, p_hi = np.percentile(sample_g, (2.0, 99.6))
        span = float(p_hi - p_lo)
        if span >= 6.0:
            lut_idx = np.arange(256, dtype=np.float32)
            stretch_lut = np.clip((lut_idx - float(p_lo)) * (235.0 / span), 0.0, 255.0).astype(np.uint8)
            work = cv2.LUT(work, stretch_lut)
            stretched = True

    eff_dark_mean = min(mean_val, min_zone_mean)
    lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = _CLAHE_STRONG if eff_dark_mean < 58.0 else _CLAHE_MILD
    l_clahe = clahe.apply(l_ch)
    work_clahe = cv2.cvtColor(cv2.merge((l_clahe, a_ch, b_ch)), cv2.COLOR_LAB2BGR)

    if (48.0 <= mean_val < dark_mean_thresh) or (not stretched and mean_val < dark_mean_thresh):
        norm_mean = max(mean_val, 14.0) / 255.0
        gamma = float(np.clip(np.log(142.0 / 255.0) / np.log(norm_mean), 0.34, 0.80))
        work_lit = cv2.LUT(work_clahe, _get_gamma_lut(gamma))
    else:
        work_lit = work_clahe

    blur = cv2.GaussianBlur(work_lit, (0, 0), sigmaX=1.0)
    enhanced = cv2.addWeighted(work_lit, 1.30, blur, -0.30, 0)
    return enhanced, True


def merge_vertical_ocr_boxes(
    raw_items: list[Any],
    min_box_conf: float = 0.25,
) -> list[Any]:
    """Merges vertically stacked single/short OCR boxes into joined vertical shikigami names.

    When DBNet splits a vertical nameplate (e.g. `['禪', '心', '雲', '外', '鏡']` or
    `['大夜摩', '天閻魔']`) into separate boxes aligned along X and contiguous along Y,
    appends the assembled vertical box alongside the original items so recall rises sharply
    without ever disturbing horizontal labels.
    """
    if len(raw_items) < 2:
        return list(raw_items)

    vertical_boxes: list[dict[str, Any]] = []
    for item in raw_items:
        if not isinstance(item, (list, tuple)) or len(item) < 3 or item[0] is None or item[1] is None:
            continue
        try:
            conf = float(item[2])
        except (TypeError, ValueError):
            continue
        if conf < min_box_conf:
            continue
        raw_s = str(item[1]).strip()
        if not raw_s:
            continue
        cleaned_norm = strip_ban_ui_phrases(raw_s)
        if not cleaned_norm:
            continue
        # Keep readable raw glyphs (with punctuation/spaces trimmed) while letting matcher canonicalize Trad/Simp
        cleaned = raw_s.replace(" ", "")
        poly = item[0]
        if not isinstance(poly, (list, tuple)) or len(poly) < 4:
            continue
        try:
            xs = [float(pt[0]) for pt in poly]
            ys = [float(pt[1]) for pt in poly]
        except (TypeError, ValueError, IndexError):
            continue
        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        w = max(1.0, x2 - x1)
        h = max(1.0, y2 - y1)
        # Skip clearly horizontal multi-character labels so they never merge vertically
        if len(cleaned) >= 2 and w > h * 1.75:
            continue
        char_h = (h / float(max(1, len(cleaned)))) if (len(cleaned) >= 2 and h > w * 1.25) else h
        vertical_boxes.append(
            {
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "w": w,
                "h": h,
                "cx": (x1 + x2) * 0.5,
                "cy": (y1 + y2) * 0.5,
                "char_h": max(10.0, char_h),
                "text": cleaned,
                "conf": conf,
            }
        )

    if len(vertical_boxes) < 2:
        return list(raw_items)

    vertical_boxes.sort(key=lambda b: (b["y1"], b["cx"]))
    columns: list[list[dict[str, Any]]] = []
    for box in vertical_boxes:
        best_col_idx = -1
        best_dx = 1e9
        for idx, col in enumerate(columns):
            last = col[-1]
            col_cx = sum(c["cx"] for c in col) / float(len(col))
            ref_w = max(box["w"], max(c["w"] for c in col))
            ref_ch = max(box["char_h"], last["char_h"], 14.0)

            dx = abs(box["cx"] - col_cx)
            horiz_overlap = min(box["x2"], last["x2"]) - max(box["x1"], last["x1"])
            x_ok = (dx <= max(12.0, ref_w * 0.70)) or (horiz_overlap >= -0.25 * min(box["w"], last["w"]))
            if not x_ok:
                continue

            gap_y = box["y1"] - last["y2"]
            y_ok = (-0.45 * ref_ch) <= gap_y <= (1.75 * ref_ch)
            if not y_ok:
                continue

            if dx < best_dx:
                best_dx = dx
                best_col_idx = idx

        if best_col_idx >= 0:
            columns[best_col_idx].append(box)
        else:
            columns.append([box])

    result: list[Any] = list(raw_items)
    for col in columns:
        if len(col) < 2:
            continue
        col.sort(key=lambda b: (b["cy"], b["y1"]))
        joined = "".join(b["text"] for b in col)
        if len(joined) < 2:
            continue
        total_chars = sum(max(1, len(b["text"])) for b in col)
        avg_conf = sum(b["conf"] * max(1, len(b["text"])) for b in col) / float(max(1, total_chars))
        mx1 = min(b["x1"] for b in col)
        my1 = min(b["y1"] for b in col)
        mx2 = max(b["x2"] for b in col)
        my2 = max(b["y2"] for b in col)
        merged_poly = [[mx1, my1], [mx2, my1], [mx2, my2], [mx1, my2]]
        result.append((merged_poly, joined, avg_conf))

    return result


def _normalize_matched_known_token(
    text: str,
    known_whitelist: frozenset[str],
    multi_char_known: tuple[str, ...] = (),
) -> str | None:
    """Returns a canonical token key if `text` matches injected `known_tokens` or Ban headers."""
    cleaned = clean_ocr_text(text)
    if not cleaned:
        return None
    if cleaned in known_whitelist or cleaned in _DRAFT_HEADER_KEYWORDS:
        return cleaned

    stripped = strip_ban_ui_phrases(text)
    if stripped and stripped != cleaned:
        if stripped in known_whitelist:
            return stripped
        for mk in multi_char_known:
            if mk in stripped:
                return mk
    elif any(kw in cleaned for kw in ("禁用", "禁選", "禁选", "加禁", "已禁", "被禁")):
        return cleaned

    for mk in multi_char_known:
        if mk in cleaned:
            return mk
    return None


def get_downsampled_blur(img_gray: np.ndarray | None) -> np.ndarray | None:
    """Generates a 120x80 area-averaged Gaussian-blurred thumbnail so 1080p thin strokes never alias."""
    if img_gray is None or img_gray.size == 0:
        return None
    small = cv2.resize(img_gray, (120, 80), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(small, (5, 5), 0)


def compute_adaptive_opp_size(w_opp: int, h_opp: int) -> tuple[int, int, int]:
    """Computes `(target_w_opp, target_h_opp, cv2_interp)` keeping glyphs in the 20–25px sweet spot."""
    if w_opp <= 0 or h_opp <= 0:
        return max(1, w_opp), max(1, h_opp), cv2.INTER_LINEAR

    if h_opp < MIN_TARGET_OPP_ROI_HEIGHT:
        scale = min(1.65, float(UPSCALED_OPP_ROI_HEIGHT) / float(h_opp))
        return max(1, int(round(w_opp * scale))), max(1, int(round(h_opp * scale))), cv2.INTER_LINEAR

    if h_opp > MAX_TARGET_OPP_ROI_HEIGHT:
        scale = float(DOWNSCALED_OPP_ROI_HEIGHT) / float(h_opp)
        return max(1, int(round(w_opp * scale))), max(1, int(round(h_opp * scale))), cv2.INTER_AREA

    return w_opp, h_opp, cv2.INTER_LINEAR


class DraftOcrScanner:
    """Performs motion-throttled dual-column RapidOCR scanning with adaptive height & dark rescue."""

    def __init__(
        self,
        ocr_callable: Callable[[np.ndarray], tuple[Any, Any]] | None = None,
        min_confidence: float = DEFAULT_MIN_OCR_CONFIDENCE,
        known_token_min_confidence: float = DEFAULT_KNOWN_TOKEN_MIN_CONFIDENCE,
        min_consecutive_frames: int = DEFAULT_MIN_CONSECUTIVE_FRAMES,
        known_tokens: Iterable[str] | None = None,
    ) -> None:
        """Initializes motion-diff buffers, injected domain whitelist, and temporal vote state."""
        self._ocr_engine: Callable[[np.ndarray], tuple[Any, Any]] | None = ocr_callable
        self.min_confidence: float = float(min_confidence)
        self.known_token_min_confidence: float = float(known_token_min_confidence)
        self.min_consecutive_frames: int = max(1, int(min_consecutive_frames))

        normalized_tokens: set[str] = set()
        for tok in known_tokens or ():
            if tok and tok.strip():
                normalized_tokens.add(tok.strip())
                cleaned_tok = clean_ocr_text(tok)
                if cleaned_tok:
                    normalized_tokens.add(cleaned_tok)

        self.known_whitelist: frozenset[str] = frozenset(normalized_tokens)
        self._multi_char_known: tuple[str, ...] = tuple(
            sorted((t for t in self.known_whitelist if len(t) >= 2), key=len, reverse=True)
        )

        self.prev_opp_small_blur: np.ndarray | None = None
        self.prev_my_small_blur: np.ndarray | None = None
        self.last_ocr_time: float = 0.0
        self.last_window_size: tuple[int, int] = (0, 0)
        self._five_picks_enter_ts: float = 0.0
        self._token_votes: dict[str, dict[str, deque[float]]] = {}
        self._pending_latest_cols: dict[str, bool] = {}

    def _ensure_ocr_engine(self) -> Callable[[np.ndarray], tuple[Any, Any]]:
        """Lazily initializes RapidOCR (`use_cls=False` with high-recall DBNet parameters)."""
        if self._ocr_engine is None:
            from rapidocr_onnxruntime import RapidOCR

            self._ocr_engine = RapidOCR(
                providers=["DmlExecutionProvider", "CPUExecutionProvider"],
                intra_op_num_threads=2,
                inter_op_num_threads=1,
                use_cls=False,
                det_limit_type="max",
                det_limit_side_len=1152,
                det_box_thresh=0.14,
                det_unclip_ratio=2.0,
                det_thresh=0.14,
            )
        return self._ocr_engine

    def reset_motion_cache(self) -> None:
        """Resets ROI blur buffers and multi-frame OCR vote history on match reset or resize."""
        self.prev_opp_small_blur = None
        self.prev_my_small_blur = None
        self._five_picks_enter_ts = 0.0
        self._token_votes.clear()
        self._pending_latest_cols.clear()

    def _has_pending_verifications(self) -> bool:
        """Returns True if the most recent scan observed a medium-confidence token awaiting confirmation."""
        if self.min_consecutive_frames <= 1:
            return False
        return any(self._pending_latest_cols.values())

    @staticmethod
    def _is_roi_static(curr_blur: np.ndarray, prev_blur: np.ndarray) -> bool:
        """Checks global mean diff, 99.5th-percentile peak diff, and 8x4 local grid max diff."""
        delta = cv2.absdiff(curr_blur, prev_blur)
        mean_diff = float(cv2.mean(delta)[0])
        if mean_diff >= DRAFT_MEAN_DIFF_THRESH:
            return False
        peak_diff = float(np.percentile(delta, 99.5))
        if peak_diff >= DRAFT_PEAK_DIFF_THRESH:
            return False
        # 8x4 local grid check (120x80 -> 4 rows of 20px, 8 cols of 15px) catches localized card flips
        if delta.shape == (80, 120):
            tiled = delta.reshape(4, 20, 8, 15)
            grid_max_mean = float(tiled.mean(axis=(1, 3)).max())
            if grid_max_mean >= DRAFT_GRID_DIFF_THRESH:
                return False
            grid_max_ratio = float((tiled > DRAFT_GRID_PIXEL_DELTA).mean(axis=(1, 3)).max())
            if grid_max_ratio >= DRAFT_GRID_CHANGED_RATIO:
                return False
        return True

    def _filter_column_temporal(
        self,
        column_key: str,
        raw_items: list[Any],
        min_conf: float,
        known_conf: float,
        now_ts: float,
    ) -> tuple[list[Any], int]:
        """Applies two-tier + sliding-window multi-frame verification to a single ROI column.

        - `score >= min_conf` (default `0.42`): immediate single-frame pass.
        - `known_conf <= score < min_conf` (`0.28..0.42`) AND in `known_whitelist`: confirms once
          seen `min_consecutive_frames` (`2`) times within `TEMPORAL_VOTE_WINDOW_SEC` (`3.0s`),
          surviving brief single-frame sparkle flickers while still rejecting 1-frame noise.
        - Otherwise: dropped immediately.
        """
        if min_conf <= 0.0:
            self._pending_latest_cols[column_key] = False
            return list(raw_items), 0

        col_votes = self._token_votes.setdefault(column_key, {})
        cutoff = now_ts - TEMPORAL_VOTE_WINDOW_SEC
        for tok in list(col_votes.keys()):
            dq = col_votes[tok]
            while dq and dq[0] < cutoff:
                dq.popleft()
            if not dq:
                del col_votes[tok]

        kept: list[Any] = []
        dropped = 0
        required_frames = self.min_consecutive_frames
        recorded_this_frame: set[str] = set()
        has_pending_this_frame = False

        for res in raw_items:
            if not isinstance(res, (list, tuple)) or len(res) < 3 or res[2] is None:
                kept.append(res)
                continue
            try:
                score = float(res[2])
            except (TypeError, ValueError):
                kept.append(res)
                continue

            raw_text = str(res[1]) if len(res) >= 2 and res[1] is not None else ""
            matched_tok = _normalize_matched_known_token(
                raw_text, self.known_whitelist, self._multi_char_known
            )

            if score >= min_conf:
                if matched_tok is not None and matched_tok not in recorded_this_frame:
                    dq = col_votes.setdefault(matched_tok, deque(maxlen=8))
                    dq.append(now_ts)
                    recorded_this_frame.add(matched_tok)
                kept.append(res)
            elif score >= known_conf and matched_tok is not None:
                dq = col_votes.setdefault(matched_tok, deque(maxlen=8))
                if matched_tok not in recorded_this_frame:
                    dq.append(now_ts)
                    recorded_this_frame.add(matched_tok)
                if len(dq) >= required_frames:
                    kept.append(res)
                else:
                    has_pending_this_frame = True
                    dropped += 1
            else:
                dropped += 1

        self._pending_latest_cols[column_key] = has_pending_this_frame
        return kept, dropped

    def _update_five_picks_window(self, in_battle_five_picks: bool, now_ts: float) -> bool:
        """Tracks the 25s post-5-pick extra-ban window and returns True when still inside it."""
        if in_battle_five_picks:
            if self._five_picks_enter_ts == 0.0:
                self._five_picks_enter_ts = now_ts
        else:
            self._five_picks_enter_ts = 0.0

        return (
            in_battle_five_picks
            and self._five_picks_enter_ts > 0.0
            and (now_ts - self._five_picks_enter_ts) < POST_PICK_BAN_SCAN_SEC
        )

    def _should_skip_static_ocr(
        self,
        use_settle_lowres_mode: bool,
        is_active_state: bool,
        has_locked_opp_ban: bool,
        in_post_pick_ban_window: bool,
        curr_opp_small_blur: np.ndarray | None,
        curr_my_small_blur: np.ndarray | None,
        now_ts: float,
    ) -> bool:
        """Returns True when motion-diff gating permits skipping redundant OCR on static frames."""
        if use_settle_lowres_mode:
            if self.prev_opp_small_blur is not None and curr_opp_small_blur is not None:
                diff_opp = cv2.mean(cv2.absdiff(curr_opp_small_blur, self.prev_opp_small_blur))[0]
                return diff_opp < 6.0 and (now_ts - self.last_ocr_time) < IN_BATTLE_DIFF_INTERVAL
            return False

        # Never skip OCR before Ban lock, during post-pick extra-ban window, or while pending vote
        if not (
            is_active_state
            and has_locked_opp_ban
            and not in_post_pick_ban_window
            and not self._has_pending_verifications()
            and self.prev_opp_small_blur is not None
            and curr_opp_small_blur is not None
            and self.prev_my_small_blur is not None
            and curr_my_small_blur is not None
        ):
            return False

        return (
            self._is_roi_static(curr_opp_small_blur, self.prev_opp_small_blur)
            and self._is_roi_static(curr_my_small_blur, self.prev_my_small_blur)
            and (now_ts - self.last_ocr_time) < OCR_FALLBACK_INTERVAL
        )

    def _scan_settlement_roi(
        self,
        ocr_fn: Callable[[np.ndarray], tuple[Any, Any]],
        roi_opp_color: np.ndarray,
        conf_thresh: float,
        known_thresh: float,
        now_ts: float,
    ) -> list[Any]:
        """Runs lightweight downscaled settlement-screen OCR during active 5v5 combat."""
        h_opp, w_opp = roi_opp_color.shape[:2] if roi_opp_color.ndim >= 2 else (0, 0)
        if h_opp <= 0 or w_opp <= 0:
            return []

        if w_opp > 640:
            scale = 640.0 / float(w_opp)
            settle_img = cv2.resize(
                roi_opp_color,
                (640, max(1, int(h_opp * scale))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            settle_img = roi_opp_color

        ocr_settle, _ = ocr_fn(settle_img)
        raw_settle = list(ocr_settle) if ocr_settle else []
        ocr_opp, dropped = self._filter_column_temporal(
            "settle", raw_settle, conf_thresh, known_thresh, now_ts
        )
        if dropped > 0:
            logger.debug(
                f"[DraftOcrScanner] Filtered {dropped} unverified/low-confidence settlement OCR boxes."
            )
        return ocr_opp

    def _scan_dual_draft_columns(
        self,
        ocr_fn: Callable[[np.ndarray], tuple[Any, Any]],
        roi_opp_color: np.ndarray,
        roi_my_color: np.ndarray | None,
        conf_thresh: float,
        known_thresh: float,
        now_ts: float,
    ) -> tuple[list[Any], list[Any]]:
        """Preprocesses, stitches, and runs single-pass dual-column OCR on ally & opponent ROIs."""
        h_opp, w_opp = roi_opp_color.shape[:2] if roi_opp_color.ndim >= 2 else (0, 0)
        h_my, w_my = (
            roi_my_color.shape[:2]
            if roi_my_color is not None and roi_my_color.ndim >= 2
            else (0, 0)
        )
        if h_opp <= 0 or w_opp <= 0 or h_my <= 0 or w_my <= 0 or roi_my_color is None:
            return [], []

        target_w_opp, target_h_opp, opp_interp = compute_adaptive_opp_size(w_opp, h_opp)
        img_opp_resized = (
            roi_opp_color
            if (target_w_opp, target_h_opp) == (w_opp, h_opp)
            else cv2.resize(roi_opp_color, (target_w_opp, target_h_opp), interpolation=opp_interp)
        )

        target_h_my = target_h_opp
        target_w_my = max(1, int(round(w_my * (target_h_my / float(h_my)))))
        my_interp = cv2.INTER_AREA if target_h_my < h_my else cv2.INTER_LINEAR
        img_my_resized = (
            roi_my_color
            if (target_w_my, target_h_my) == (w_my, h_my)
            else cv2.resize(roi_my_color, (target_w_my, target_h_my), interpolation=my_interp)
        )

        # Dark-frame / shadowed-zone rescue before stitching (pass-through on well-lit frames)
        img_my_proc, _ = preprocess_draft_roi_for_ocr(img_my_resized)
        img_opp_proc, _ = preprocess_draft_roi_for_ocr(img_opp_resized)

        # Pad top & outer borders + 12px dark seam bar so DBNet (unclip=2.0) never fuses ally/opp text
        img_my_padded = cv2.copyMakeBorder(
            img_my_proc, TOP_BAN_PAD_PX, 4, 4, 0, cv2.BORDER_REPLICATE
        )
        img_opp_padded = cv2.copyMakeBorder(
            img_opp_proc, TOP_BAN_PAD_PX, 4, 0, TOP_BAN_PAD_PX, cv2.BORDER_REPLICATE
        )
        seam_bar = np.zeros((img_my_padded.shape[0], STITCH_GAP_PX, 3), dtype=np.uint8)
        combined_roi = np.hstack((img_my_padded, seam_bar, img_opp_padded))
        x_border = img_my_padded.shape[1] + (STITCH_GAP_PX * 0.5)

        ocr_combined, _ = ocr_fn(combined_roi)
        raw_my: list[Any] = []
        raw_opp: list[Any] = []
        if ocr_combined:
            for res in ocr_combined:
                box = res[0]
                x_center = sum(pt[0] for pt in box) / 4.0
                if x_center < x_border:
                    raw_my.append(res)
                else:
                    raw_opp.append(res)

        merged_my = merge_vertical_ocr_boxes(raw_my, min_box_conf=known_thresh)
        merged_opp = merge_vertical_ocr_boxes(raw_opp, min_box_conf=known_thresh)

        ocr_my, dropped_my = self._filter_column_temporal(
            "my", merged_my, conf_thresh, known_thresh, now_ts
        )
        ocr_opp, dropped_opp = self._filter_column_temporal(
            "opp", merged_opp, conf_thresh, known_thresh, now_ts
        )

        total_dropped = dropped_my + dropped_opp
        if total_dropped > 0:
            logger.debug(
                f"[DraftOcrScanner] Held/filtered {total_dropped} draft OCR boxes pending confidence/temporal gate."
            )
        return ocr_opp, ocr_my

    def scan_draft_rois(
        self,
        screen_color: np.ndarray,
        screen_gray: np.ndarray | None,
        is_active_state: bool,
        has_locked_opp_ban: bool,
        in_battle_five_picks: bool,
        now: float | None = None,
        min_confidence: float | None = None,
        known_token_min_confidence: float | None = None,
    ) -> tuple[list[Any], list[Any], bool]:
        """Scans ally and opponent draft columns (or lightweight settlement ROI in battle)."""
        now_ts = time.time() if now is None else float(now)
        h, w = screen_color.shape[:2]
        if (w, h) != self.last_window_size:
            if self.last_window_size != (0, 0):
                self.reset_motion_cache()
            self.last_window_size = (w, h)

        if screen_gray is None:
            screen_gray = cv2.cvtColor(screen_color, cv2.COLOR_BGR2GRAY)

        in_post_pick_ban_window = self._update_five_picks_window(in_battle_five_picks, now_ts)
        use_settle_lowres_mode = in_battle_five_picks and not in_post_pick_ban_window

        # Top y=0 is completely unclipped; extend x to 0.32..0.99 during Ban & Post-Pick Extra-Ban
        opp_x_start = (
            int(w * 0.32) if (not has_locked_opp_ban or in_post_pick_ban_window) else int(w * 0.44)
        )
        opp_x_end = int(w * 0.99)
        opp_y_end = int(h * 0.56)
        roi_opp_color = screen_color[0:opp_y_end, opp_x_start:opp_x_end]
        curr_opp_small_blur = get_downsampled_blur(screen_gray[0:opp_y_end, int(w * 0.32) : opp_x_end])

        roi_my_color: np.ndarray | None = None
        curr_my_small_blur: np.ndarray | None = None
        if not use_settle_lowres_mode:
            # Gently widened ally column (0.05..0.26) prevents clipping 5–6 char shikigami names
            my_y_start, my_y_end = int(h * 0.08), opp_y_end
            my_x_start, my_x_end = int(w * 0.05), int(w * 0.26)
            roi_my_color = screen_color[my_y_start:my_y_end, my_x_start:my_x_end]
            curr_my_small_blur = get_downsampled_blur(screen_gray[my_y_start:my_y_end, my_x_start:my_x_end])

        if self._should_skip_static_ocr(
            use_settle_lowres_mode=use_settle_lowres_mode,
            is_active_state=is_active_state,
            has_locked_opp_ban=has_locked_opp_ban,
            in_post_pick_ban_window=in_post_pick_ban_window,
            curr_opp_small_blur=curr_opp_small_blur,
            curr_my_small_blur=curr_my_small_blur,
            now_ts=now_ts,
        ):
            return [], [], False

        ocr_fn = self._ensure_ocr_engine()
        self.prev_opp_small_blur = curr_opp_small_blur
        self.last_ocr_time = now_ts

        conf_thresh = self.min_confidence if min_confidence is None else float(min_confidence)
        known_thresh = (
            self.known_token_min_confidence
            if known_token_min_confidence is None
            else float(known_token_min_confidence)
        )

        if use_settle_lowres_mode:
            ocr_opp = self._scan_settlement_roi(ocr_fn, roi_opp_color, conf_thresh, known_thresh, now_ts)
            return ocr_opp, [], True

        self.prev_my_small_blur = curr_my_small_blur
        ocr_opp, ocr_my = self._scan_dual_draft_columns(
            ocr_fn, roi_opp_color, roi_my_color, conf_thresh, known_thresh, now_ts
        )
        return ocr_opp, ocr_my, True
