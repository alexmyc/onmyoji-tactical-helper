"""Draft Screen OCR Scanner Module for Onmyoji Tactical Helper.

Encapsulates RapidOCR lazy initialization (DirectML/CPU memory-isolated, `use_cls=False`
with high-recall DBNet parameters `det_thresh=0.14` / `det_unclip_ratio=2.0`),
4-zone dark-aware LAB-CLAHE + adaptive Gamma + unsharp preprocessing, adaptive target-height
scaling across shrunk/native/enlarged windows, dark seam separation between stitched ally/opp
ROIs, vertical multi-box name merging, 8x4 local-grid motion-diff gating, and sliding-window
two-tier confidence verification.
"""

import logging
import math
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable
from typing import Any

import cv2
import numpy as np

from onmyoji_helper.domain.draft_matcher import (
    clean_ocr_text,
    levenshtein_within_one,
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

OCR_FALLBACK_INTERVAL: float = 1.0
IN_BATTLE_DIFF_INTERVAL: float = 4.5
POST_PICK_BAN_SCAN_SEC: float = 25.0
TOP_BAN_PAD_PX: int = 10
STITCH_GAP_PX: int = 12
DRAFT_MEAN_DIFF_THRESH: float = 3.0
DRAFT_PEAK_DIFF_THRESH: float = 11.0
DRAFT_GRID_DIFF_THRESH: float = 1.8
DRAFT_GRID_CHANGED_RATIO: float = 0.020
DRAFT_GRID_PIXEL_DELTA: int = 10
DEFAULT_MIN_OCR_CONFIDENCE: float = 0.42
DEFAULT_KNOWN_TOKEN_MIN_CONFIDENCE: float = 0.28
DEFAULT_MIN_CONSECUTIVE_FRAMES: int = 2
TEMPORAL_VOTE_WINDOW_SEC: float = 3.0
SETTLE_TEMPORAL_VOTE_WINDOW_SEC: float = 10.0
PICK_TOP_MARQUEE_MAX_Y: float = 0.055
BAN_UPPER_Y_RATIO: float = 0.56
PICK_UPPER_Y_RATIO: float = 0.54
RAPIDOCR_DET_LIMIT_SIDE_LEN: int = 1440

# Dark-frame / localized shadowed-zone enhancement thresholds
DARK_FRAME_MEAN_THRESH: float = 105.0
DARK_ZONE_MEAN_THRESH: float = 75.0
FLAT_FRAME_STD_THRESH: float = 2.2

_CLAHE_MILD = cv2.createCLAHE(clipLimit=2.6, tileGridSize=(8, 8))
_CLAHE_STRONG = cv2.createCLAHE(clipLimit=3.4, tileGridSize=(8, 8))
_GAMMA_LUT_CACHE: dict[int, np.ndarray] = {}

# UI-structural Ban / Post-Pick Extra-Ban & global phase-control keywords
_DRAFT_HEADER_KEYWORDS: frozenset[str] = frozenset(
    {
        "禁",
        "禁選",
        "禁选",
        "禁用",
        "加禁",
        "已禁",
        "被禁",
        "對方禁",
        "对方禁",
        "勝利",
        "胜利",
        "失敗",
        "失败",
        "名士",
        "配對中",
        "配对中",
        "匹配成功",
    }
)
_OPP_BAN_CUE_KEYWORDS: tuple[str, ...] = (
    "敵方禁選",
    "敌方禁选",
    "對手禁選",
    "对手禁选",
    "對方禁選",
    "对方禁选",
    "敵方禁用",
    "敌方禁用",
    "對手禁用",
    "对手禁用",
    "對方禁用",
    "对方禁用",
    "對方禁中",
    "对方禁中",
    "敵方禁中",
    "敌方禁中",
    "對方加禁",
    "对方加禁",
    "敵方禁",
    "敌方禁",
    "對手禁",
    "对手禁",
    "對方禁",
    "对方禁",
    "敵方Ban",
    "敌方Ban",
    "對手Ban",
    "对手Ban",
    "對方Ban",
    "对方Ban",
)
_MY_BAN_CUE_KEYWORDS: tuple[str, ...] = (
    "我方禁選",
    "我方禁选",
    "我方禁用",
    "我方禁",
    "我方Ban",
)
_GLOBAL_CONTROL_KEYWORDS: tuple[str, ...] = (
    "配對中",
    "配对中",
    "匹配成功",
    "配對成功",
    "配对成功",
    "勝利",
    "胜利",
    "失敗",
    "失败",
    "點擊螢幕繼續",
    "點擊屏幕繼續",
    "点击屏幕继续",
    "點擊任意",
    "点击任意",
    "智慧戰報",
    "智能戰報",
    "智能战报",
    "智慧战报",
    "數據統計",
    "数据统计",
    "連勝",
    "连胜",
    "名士",
    "陰陽師",
    "阴阳师",
    "不能上",
)
_FAST_SETTLE_CENTER_KEYWORDS: tuple[str, ...] = (
    "勝利",
    "胜利",
    "失敗",
    "失败",
    "戰鬥勝利",
    "战斗胜利",
    "戰鬥失敗",
    "战斗失败",
)
_FAST_SETTLE_UNAMBIGUOUS_KEYWORDS: tuple[str, ...] = (
    "點擊螢幕繼續",
    "點擊屏幕繼續",
    "点击屏幕继续",
    "點擊任意",
    "点击任意",
    "智慧戰報",
    "智能戰報",
    "智能战报",
    "智慧战报",
    "數據統計",
    "数据统计",
    "連勝",
    "连胜",
)
_GENERIC_BAN_HEADER_KEYWORDS: tuple[str, ...] = (
    "禁選",
    "禁选",
    "禁用",
    "加禁",
    "已禁",
    "被禁",
)
_WORLD_CHAT_MARQUEE_KEYWORDS: tuple[str, ...] = (
    "鴻運",
    "鸿运",
    "抽中",
    "歐氣",
    "欧气",
    "召喚出",
    "召唤出",
    "獲得了",
    "获得了",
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

    merged_entries: list[Any] = []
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
        merged_entries.append((merged_poly, joined, avg_conf))

    # Place assembled full vertical names BEFORE raw fragments so downstream matching prioritizes complete names
    return merged_entries + list(raw_items)


def _normalize_matched_known_token(
    text: str,
    known_whitelist: frozenset[str],
    multi_char_known: tuple[str, ...] = (),
    fuzzy_known_by_len: dict[int, tuple[str, ...]] | None = None,
) -> str | None:
    """Returns a canonical token key if `text` matches injected `known_tokens` or UI control headers."""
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
    elif any(
        kw in cleaned
        for kw in (
            "禁用",
            "禁選",
            "禁选",
            "加禁",
            "已禁",
            "被禁",
            "對方禁",
            "对方禁",
            "我方禁",
            "雙方禁",
            "双方禁",
            "請禁",
            "请禁",
            "翻牌階段",
            "翻牌阶段",
            "選擇出戰",
            "选择出战",
            "請選擇出戰",
            "请选择出战",
        )
    ):
        return cleaned
    elif any(
        kw in cleaned
        for kw in (
            "胜利",
            "失败",
            "连胜",
            "點擊螢幕",
            "點擊屏幕",
            "点击屏幕",
            "點擊任意",
            "点击任意",
            "智慧戰報",
            "智慧战报",
            "智能戰報",
            "智能战报",
            "數據統計",
            "数据统计",
            "配对中",
            "匹配成功",
            "名士",
        )
    ):
        return cleaned

    for mk in multi_char_known:
        if mk in cleaned:
            return mk

    # Safe edit-distance-1 rescue for stylized >= 3-char calligraphy names in the 0.28..0.42 vote band
    if fuzzy_known_by_len:
        for cand in (stripped, cleaned):
            clen = len(cand)
            if not (3 <= clen <= 8):
                continue
            target_lens = (clen,) if clen == 3 else (clen, clen - 1, clen + 1)
            for tlen in target_lens:
                for known_tok in fuzzy_known_by_len.get(tlen, ()):
                    if levenshtein_within_one(cand, known_tok):
                        return known_tok
    return None


def detect_settlement_screen_banner(
    screen_color: np.ndarray | None,
    ocr_fn: Callable[[np.ndarray], tuple[Any, Any]] | None,
    min_confidence: float = 0.45,
) -> tuple[bool, str, float]:
    """Detects post-battle Victory/Defeat settlement overlays via bottom prompt & center banner OCR.

    Scans two targeted settlement regions cleanly separated from transformation cutscenes:
    1) Bottom prompt strip (`0.12..0.88W, 0.72..0.99H`) for explicit settlement prompts such as
       `"點擊螢幕繼續"`, `"智慧戰報"`, or `"數據統計"` (returns immediately if matched);
    2) Center banner strip (`0.15..0.85W, 0.08..0.52H`) for `"連勝"` or stylized `"勝利"` / `"失敗"`.
    """
    if (
        screen_color is None
        or ocr_fn is None
        or screen_color.ndim < 2
        or screen_color.shape[0] < 100
        or screen_color.shape[1] < 100
    ):
        return False, "", 0.0

    h, w = screen_color.shape[:2]

    def _run_band(rx1: float, ry1: float, rx2: float, ry2: float) -> list[Any]:
        x1, y1 = max(0, int(w * rx1)), max(0, int(h * ry1))
        x2, y2 = min(w, int(w * rx2)), min(h, int(h * ry2))
        roi = screen_color[y1:y2, x1:x2]
        if roi.size == 0 or roi.shape[0] < 12 or roi.shape[1] < 12:
            return []
        rh, rw = roi.shape[:2]
        if rw > 720:
            scale = 720.0 / float(rw)
            work = cv2.resize(
                roi,
                (720, max(1, int(round(rh * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        elif rh < 120:
            work = cv2.resize(roi, (0, 0), fx=1.5, fy=1.5, interpolation=cv2.INTER_LINEAR)
        else:
            work = roi
        try:
            items, _ = ocr_fn(work)
            return list(items) if items else []
        except Exception as exc:
            logger.debug(f"[SettlementBanner] Fast OCR band scan skipped: {exc}")
            return []

    def _match_band(
        items: list[Any],
        keywords: tuple[str, ...],
        prefix: str,
    ) -> tuple[bool, str, float]:
        best_kw = ""
        best_score = 0.0
        for item in items:
            if not isinstance(item, (list, tuple)) or len(item) < 2 or item[1] is None:
                continue
            compact_txt = "".join(str(item[1]).split())
            if not compact_txt:
                continue
            matched_kw = next((kw for kw in keywords if kw in compact_txt), "")
            if not matched_kw:
                continue
            score = 1.0
            if len(item) >= 3 and item[2] is not None:
                try:
                    score = float(item[2])
                except (TypeError, ValueError):
                    score = 0.0
            if score >= min_confidence and score > best_score:
                best_score = score
                best_kw = matched_kw
        if best_kw:
            return True, f"{prefix}:{best_kw}", best_score
        return False, "", 0.0

    # Pass 1: bottom-center/right settlement prompt strip (never appears during combat cutscenes)
    bottom_items = _run_band(0.12, 0.72, 0.88, 0.99)
    hit, label, conf = _match_band(bottom_items, _FAST_SETTLE_UNAMBIGUOUS_KEYWORDS, "unambiguous")
    if hit:
        return True, label, conf

    # Pass 2: upper/center settlement banner (`2 連勝`, `勝利`, `失敗`)
    center_items = _run_band(0.15, 0.08, 0.85, 0.52)
    hit_u, label_u, conf_u = _match_band(center_items, _FAST_SETTLE_UNAMBIGUOUS_KEYWORDS, "unambiguous")
    if hit_u:
        return True, label_u, conf_u
    return _match_band(center_items, _FAST_SETTLE_CENTER_KEYWORDS, "center")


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
        fuzzy_buckets: dict[int, list[str]] = {}
        for tok in self.known_whitelist:
            if 3 <= len(tok) <= 8:
                fuzzy_buckets.setdefault(len(tok), []).append(tok)
        self._fuzzy_known_by_len: dict[int, tuple[str, ...]] = {
            k: tuple(sorted(v)) for k, v in fuzzy_buckets.items()
        }

        self.prev_opp_small_blur: np.ndarray | None = None
        self.prev_my_small_blur: np.ndarray | None = None
        self.last_ocr_time: float = 0.0
        self._last_scan_gap: float = 0.0
        self.last_window_size: tuple[int, int] = (0, 0)
        self._five_picks_enter_ts: float = 0.0
        self._token_votes: dict[str, dict[str, deque[float]]] = {}
        self._pending_latest_cols: dict[str, bool] = {}
        self._engine_lock: threading.Lock = threading.Lock()
        self._warmed_up: bool = False
        self._ocr_unavailable: bool = False

    @property
    def is_ocr_available(self) -> bool:
        """Returns False when `rapidocr_onnxruntime` is absent and no-op fallback is active."""
        return not self._ocr_unavailable

    @staticmethod
    def _configure_ort_sessions(ocr_engine: Any) -> None:
        """Configures non-spinning ONNX Runtime sessions on CPU/DirectML without touching CUDA VRAM."""
        try:
            import onnxruntime as ort

            ort.set_default_logger_severity(3)
            det_path = getattr(
                getattr(getattr(ocr_engine, "text_det", None), "infer", None), "session", None
            )
            det_model_path = getattr(det_path, "_model_path", None)
            rec_sess_holder = getattr(getattr(ocr_engine, "text_rec", None), "session", None)
            rec_model_path = getattr(getattr(rec_sess_holder, "session", None), "_model_path", None)
            if not det_model_path or not rec_model_path:
                return

            avail = ort.get_available_providers()
            so = ort.SessionOptions()
            so.log_severity_level = 3
            so.enable_cpu_mem_arena = False
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            so.intra_op_num_threads = 2
            so.inter_op_num_threads = 1
            so.add_session_config_entry("session.intra_op.allow_spinning", "0")
            so.add_session_config_entry("session.inter_op.allow_spinning", "0")

            cpu_opts = {"arena_extend_strategy": "kSameAsRequested"}
            providers: list[Any] = (
                ["DmlExecutionProvider", ("CPUExecutionProvider", cpu_opts)]
                if "DmlExecutionProvider" in avail
                else [("CPUExecutionProvider", cpu_opts)]
            )
            ocr_engine.text_det.infer.session = ort.InferenceSession(
                str(det_model_path), sess_options=so, providers=providers
            )
            ocr_engine.text_rec.session.session = ort.InferenceSession(
                str(rec_model_path), sess_options=so, providers=providers
            )
        except Exception as exc:
            logger.debug(f"[DraftOcrScanner] Non-spinning ORT session tuning skipped: {exc}")

    def _ensure_ocr_engine(self) -> Callable[[np.ndarray], tuple[Any, Any]]:
        """Lazily initializes RapidOCR (`use_cls=False`, low `text_score` for two-tier rescue)."""
        with self._engine_lock:
            if self._ocr_engine is None:
                try:
                    from rapidocr_onnxruntime import RapidOCR

                    rec_floor = min(0.25, max(0.15, self.known_token_min_confidence))
                    engine = RapidOCR(
                        det_use_cuda=False,
                        rec_use_cuda=False,
                        intra_op_num_threads=2,
                        inter_op_num_threads=1,
                        use_cls=False,
                        text_score=rec_floor,
                        det_limit_type="max",
                        det_limit_side_len=RAPIDOCR_DET_LIMIT_SIDE_LEN,
                        det_box_thresh=0.14,
                        det_unclip_ratio=2.0,
                        det_thresh=0.14,
                    )
                    self._configure_ort_sessions(engine)
                    self._ocr_engine = engine
                except ImportError as exc:
                    self._ocr_unavailable = True
                    logger.warning(
                        f"⚠️ [DraftOcrScanner] rapidocr_onnxruntime 無法載入 ({exc})，已啟用靜默降級模式。"
                    )
                    self._ocr_engine = lambda _img: (None, None)
            return self._ocr_engine

    def warmup(self) -> bool:
        """Eagerly initializes RapidOCR and runs a synthetic pass to warm ORT/DirectML kernels."""
        with self._engine_lock:
            if self._warmed_up:
                return True
        try:
            ocr_fn = self._ensure_ocr_engine()
            if self._ocr_unavailable:
                return False
            warmup_canvas = np.full((416, 960, 3), (24, 24, 28), dtype=np.uint8)
            for idx, x0 in enumerate((90, 290, 520, 730)):
                y0 = 100 + (idx % 2) * 36
                cv2.line(warmup_canvas, (x0, y0), (x0 + 88, y0), (240, 242, 245), 3)
                cv2.line(warmup_canvas, (x0 + 44, y0 - 12), (x0 + 44, y0 + 28), (240, 242, 245), 3)
                cv2.putText(
                    warmup_canvas,
                    f"W{idx}X",
                    (x0 + 6, y0 + 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (242, 244, 248),
                    2,
                    cv2.LINE_AA,
                )
            ocr_fn(warmup_canvas)
            with self._engine_lock:
                self._warmed_up = True
            return True
        except Exception as exc:
            logger.debug(f"[DraftOcrScanner] OCR warmup skipped: {exc}")
            return False

    def reset_motion_cache(self) -> None:
        """Resets ROI blur buffers and multi-frame OCR vote history on match reset or resize."""
        self.prev_opp_small_blur = None
        self.prev_my_small_blur = None
        self._last_scan_gap = 0.0
        self._five_picks_enter_ts = 0.0
        self._token_votes.clear()
        self._pending_latest_cols.clear()

    def _has_pending_verifications(self) -> bool:
        """Returns True if the most recent scan observed a medium-confidence token awaiting confirmation."""
        if self.min_consecutive_frames <= 1:
            return False
        return any(self._pending_latest_cols.values())

    @property
    def has_pending_verifications(self) -> bool:
        """Returns True if any medium-confidence token is awaiting confirmation."""
        return self._has_pending_verifications()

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
        vote_window = (
            SETTLE_TEMPORAL_VOTE_WINDOW_SEC
            if column_key == "settle"
            else TEMPORAL_VOTE_WINDOW_SEC
        )
        if column_key != "settle" and self._last_scan_gap > 1.5:
            vote_window = max(vote_window, min(7.0, self._last_scan_gap + 2.0))
        cutoff = now_ts - vote_window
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
                raw_text,
                self.known_whitelist,
                self._multi_char_known,
                self._fuzzy_known_by_len,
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
            if self._has_pending_verifications():
                return False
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
        ):
            return False

        if not self._is_roi_static(curr_opp_small_blur, self.prev_opp_small_blur):
            return False
        if (
            self.prev_my_small_blur is not None
            and curr_my_small_blur is not None
            and not self._is_roi_static(curr_my_small_blur, self.prev_my_small_blur)
        ):
            return False
        return (now_ts - self.last_ocr_time) < OCR_FALLBACK_INTERVAL

    def _scan_settlement_roi(
        self,
        ocr_fn: Callable[[np.ndarray], tuple[Any, Any]],
        roi_opp_color: np.ndarray,
        conf_thresh: float,
        known_thresh: float,
        now_ts: float,
    ) -> tuple[list[Any], list[Any]]:
        """Runs lightweight downscaled settlement and new-draft preemption OCR during combat."""
        h_opp, w_opp = roi_opp_color.shape[:2] if roi_opp_color.ndim >= 2 else (0, 0)
        if h_opp <= 0 or w_opp <= 0:
            return [], []

        if w_opp > 640:
            scale = 640.0 / float(w_opp)
            settle_img = cv2.resize(
                roi_opp_color,
                (640, max(1, int(h_opp * scale))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            settle_img = roi_opp_color

        settle_h = int(settle_img.shape[0]) if settle_img.ndim >= 2 else 0
        settle_w = int(settle_img.shape[1]) if settle_img.ndim >= 2 else 0
        ocr_settle, _ = ocr_fn(settle_img)
        raw_settle = list(ocr_settle) if ocr_settle else []
        confirmed, dropped = self._filter_column_temporal(
            "settle", raw_settle, conf_thresh, known_thresh, now_ts
        )
        if dropped > 0:
            logger.debug(
                f"[DraftOcrScanner] Filtered {dropped} unverified/low-confidence settlement OCR boxes."
            )

        ocr_opp: list[Any] = []
        ocr_my: list[Any] = []
        for item in confirmed:
            txt = str(item[1] or "")
            if any(mq in txt for mq in _WORLD_CHAT_MARQUEE_KEYWORDS):
                continue
            center = self._extract_box_center(item)
            if (
                center is not None
                and settle_h > 0
                and ((center[1] / float(settle_h)) * BAN_UPPER_Y_RATIO) < PICK_TOP_MARQUEE_MAX_Y
                and not (
                    any(kw in txt for kw in _OPP_BAN_CUE_KEYWORDS)
                    or any(kw in txt for kw in _MY_BAN_CUE_KEYWORDS)
                )
            ):
                continue
            if any(kw in txt for kw in _MY_BAN_CUE_KEYWORDS):
                ocr_my.append(item)
                continue
            if (
                any(kw in txt for kw in _GLOBAL_CONTROL_KEYWORDS)
                or any(kw in txt for kw in _OPP_BAN_CUE_KEYWORDS)
                or any(kw in txt for kw in _GENERIC_BAN_HEADER_KEYWORDS)
            ):
                ocr_opp.append(item)
                continue
            if center is not None and settle_w > 0 and (center[0] / float(settle_w)) < 0.45:
                ocr_my.append(item)
            else:
                ocr_opp.append(item)
        return ocr_opp, ocr_my

    @staticmethod
    def _extract_box_center(res: Any) -> tuple[float, float] | None:
        if not isinstance(res, (list, tuple)) or len(res) < 2 or not res[0]:
            return None
        try:
            poly = res[0]
            xs = [float(pt[0]) for pt in poly]
            ys = [float(pt[1]) for pt in poly]
            if not xs or not ys:
                return None
            return (min(xs) + max(xs)) * 0.5, (min(ys) + max(ys)) * 0.5
        except (TypeError, ValueError, IndexError):
            return None

    @classmethod
    def _split_ban_phase_ocr(
        cls,
        ocr_items: list[Any],
        roi_w: int,
        roi_h: int,
        upper_y_ratio: float = BAN_UPPER_Y_RATIO,
        target_h: int = 0,
        filter_left_marquee: bool = False,
    ) -> tuple[list[Any], list[Any]]:
        """Splits full-width Ban-phase OCR boxes into `(raw_my, raw_opp)` using semantic cues + cx.

        Prioritizes spatial proximity to explicit enemy-ban vs. ally-ban UI anchors before falling
        back to horizontal geometry, while always routing global phase/control headers to `raw_opp`
        so DraftFSM never misses Ban phase entry, match start, or settlement.
        """
        if not ocr_items or roi_w <= 0 or roi_h <= 0:
            return [], []

        parsed: list[tuple[Any, float, float, str]] = []
        opp_cues: list[tuple[float, float]] = []
        my_cues: list[tuple[float, float]] = []

        for item in ocr_items:
            center = cls._extract_box_center(item)
            if center is None:
                continue
            cx, cy = center
            txt = str(item[1] or "")
            if any(mq in txt for mq in _WORLD_CHAT_MARQUEE_KEYWORDS):
                continue
            parsed.append((item, cx, cy, txt))
            has_opp_cue = any(kw in txt for kw in _OPP_BAN_CUE_KEYWORDS)
            has_my_cue = any(kw in txt for kw in _MY_BAN_CUE_KEYWORDS)
            if has_opp_cue and not has_my_cue:
                opp_cues.append((cx, cy))
            elif has_my_cue and not has_opp_cue:
                my_cues.append((cx, cy))

        inv_w = 1.0 / float(max(roi_w, 1))
        inv_h = 1.0 / float(max(roi_h, 1))

        def _min_cue_dist(cues: list[tuple[float, float]], cx: float, cy: float) -> tuple[float, float, float]:
            best_d = 999.0
            best_dx = 999.0
            best_dy = 999.0
            for qx, qy in cues:
                dx = abs(cx - qx) * inv_w
                dy = abs(cy - qy) * inv_h
                d = math.hypot(dx, dy * 1.35)
                if d < best_d:
                    best_d, best_dx, best_dy = d, dx, dy
            return best_d, best_dx, best_dy

        raw_my: list[Any] = []
        raw_opp: list[Any] = []
        eff_target_h = target_h if target_h > 0 else max(1, roi_h - TOP_BAN_PAD_PX - 4)
        inv_target_h = 1.0 / float(eff_target_h)

        for item, cx, cy, txt in parsed:
            if any(mq in txt for mq in _WORLD_CHAT_MARQUEE_KEYWORDS):
                continue
            cx_ratio = cx * inv_w
            has_opp_cue = any(kw in txt for kw in _OPP_BAN_CUE_KEYWORDS)
            has_my_cue = any(kw in txt for kw in _MY_BAN_CUE_KEYWORDS)

            if has_opp_cue and not has_my_cue:
                raw_opp.append(item)
                continue
            if has_my_cue and not has_opp_cue:
                raw_my.append(item)
                continue
            if any(kw in txt for kw in _GLOBAL_CONTROL_KEYWORDS):
                raw_opp.append(item)
                continue

            if filter_left_marquee and cx_ratio < 0.48:
                cy_game = max(0.0, (cy - TOP_BAN_PAD_PX) * inv_target_h) * upper_y_ratio
                if cy_game < PICK_TOP_MARQUEE_MAX_Y:
                    continue
            if any(kw in txt for kw in _GENERIC_BAN_HEADER_KEYWORDS):
                if cx_ratio < 0.32:
                    raw_my.append(item)
                else:
                    raw_opp.append(item)
                continue

            if opp_cues and my_cues:
                od, odx, ody = _min_cue_dist(opp_cues, cx, cy)
                md, mdx, mdy = _min_cue_dist(my_cues, cx, cy)
                if (odx <= 0.30 and ody <= 0.25) or (mdx <= 0.30 and mdy <= 0.25):
                    if od < md:
                        raw_opp.append(item)
                    else:
                        raw_my.append(item)
                    continue
            elif opp_cues:
                _, odx, ody = _min_cue_dist(opp_cues, cx, cy)
                if odx <= 0.22 and ody <= 0.20:
                    raw_opp.append(item)
                    continue
            elif my_cues:
                _, mdx, mdy = _min_cue_dist(my_cues, cx, cy)
                if mdx <= 0.22 and mdy <= 0.20:
                    raw_my.append(item)
                    continue

            if cx_ratio < 0.46:
                raw_my.append(item)
            elif cx_ratio >= 0.50:
                raw_opp.append(item)

        return raw_my, raw_opp

    @classmethod
    def _split_pick_phase_ocr(
        cls,
        ocr_items: list[Any],
        roi_w: int,
        target_h: int,
        upper_y_ratio: float,
    ) -> tuple[list[Any], list[Any]]:
        """Splits full-width Pick-phase OCR boxes into `(raw_my, raw_opp)` without blind zones.

        Covers the full left half (`cx < 0.48`) for ally picks and right half (`cx >= 0.51`) for
        enemy picks while ignoring the center VS badge (`[0.48, 0.51)`) and filtering out top
        world-chat summon announcements (`y < 0.055 * h`).
        """
        if not ocr_items or roi_w <= 0 or target_h <= 0:
            return [], []

        raw_my: list[Any] = []
        raw_opp: list[Any] = []
        inv_w = 1.0 / float(max(roi_w, 1))
        inv_h = 1.0 / float(max(target_h, 1))

        for item in ocr_items:
            center = cls._extract_box_center(item)
            if center is None:
                continue
            cx, cy = center
            txt = str(item[1] or "")
            if any(mq in txt for mq in _WORLD_CHAT_MARQUEE_KEYWORDS):
                continue

            # Only bypass Y-axis marquee filtering for global controls or explicit Extra-Ban ('加禁') banners;
            # Pick-phase corner Ban badges must not leak world-chat or invert left/right halves.
            if any(kw in txt for kw in _GLOBAL_CONTROL_KEYWORDS) or any(
                kw in txt for kw in ("加禁", "額外禁", "额外禁")
            ):
                raw_opp.append(item)
                continue

            cy_game = max(0.0, (cy - TOP_BAN_PAD_PX) * inv_h) * upper_y_ratio
            if cy_game < PICK_TOP_MARQUEE_MAX_Y:
                continue

            cx_ratio = cx * inv_w
            if cx_ratio < 0.48:
                raw_my.append(item)
            elif cx_ratio >= 0.51:
                raw_opp.append(item)

        return raw_my, raw_opp

    def _scan_unified_draft_frame(
        self,
        ocr_fn: Callable[[np.ndarray], tuple[Any, Any]],
        upper_roi_color: np.ndarray,
        is_ban_mode: bool,
        upper_y_ratio: float,
        conf_thresh: float,
        known_thresh: float,
        now_ts: float,
        filter_left_marquee: bool = False,
    ) -> tuple[list[Any], list[Any]]:
        """Runs distortion-free single-pass OCR across the full upper draft board (`x: 0.01..0.99`)."""
        h_u, w_u = upper_roi_color.shape[:2] if upper_roi_color.ndim >= 2 else (0, 0)
        if h_u <= 0 or w_u <= 0:
            return [], []

        target_w, target_h, interp = compute_adaptive_opp_size(w_u, h_u)
        img_resized = (
            upper_roi_color
            if (target_w, target_h) == (w_u, h_u)
            else cv2.resize(upper_roi_color, (target_w, target_h), interpolation=interp)
        )

        # Uniform 4-zone dark-frame rescue across the full upper draft width
        img_proc, _ = preprocess_draft_roi_for_ocr(img_resized)
        padded_roi = cv2.copyMakeBorder(
            img_proc, TOP_BAN_PAD_PX, 4, 4, TOP_BAN_PAD_PX, cv2.BORDER_REPLICATE
        )
        pad_h, pad_w = padded_roi.shape[:2]

        ocr_all, _ = ocr_fn(padded_roi)
        all_items = list(ocr_all) if ocr_all else []

        if is_ban_mode:
            raw_my, raw_opp = self._split_ban_phase_ocr(
                all_items,
                pad_w,
                pad_h,
                upper_y_ratio=upper_y_ratio,
                target_h=target_h,
                filter_left_marquee=filter_left_marquee,
            )
        else:
            raw_my, raw_opp = self._split_pick_phase_ocr(all_items, pad_w, target_h, upper_y_ratio)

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
        ally_picks_complete: bool = True,
    ) -> tuple[list[Any], list[Any], bool]:
        """Scans the full upper draft board (or lightweight settlement ROI in active combat)."""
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
        is_ban_mode = (not has_locked_opp_ban) or in_post_pick_ban_window

        if use_settle_lowres_mode:
            # Widen ROI across full upper strip (0.02..0.99) so left-side draft headers,
            # centered settlement banners, and right-side Ban headers are all captured cleanly.
            opp_x_start, opp_x_end = int(w * 0.02), int(w * 0.99)
            opp_y_end = int(h * BAN_UPPER_Y_RATIO)
            roi_settle_color = screen_color[0:opp_y_end, opp_x_start:opp_x_end]
            curr_opp_small_blur = get_downsampled_blur(
                screen_gray[0:opp_y_end, opp_x_start:opp_x_end]
            )
            curr_my_small_blur: np.ndarray | None = None
        else:
            upper_y_ratio = BAN_UPPER_Y_RATIO if is_ban_mode else PICK_UPPER_Y_RATIO
            upper_y_end = int(h * upper_y_ratio)
            upper_x_start = int(w * 0.01)
            upper_x_end = int(w * 0.99)
            upper_roi_color = screen_color[0:upper_y_end, upper_x_start:upper_x_end]
            # Unified motion-diff thumbnail covers BOTH ally and opponent halves with zero blind zone
            curr_opp_small_blur = get_downsampled_blur(
                screen_gray[0:upper_y_end, upper_x_start:upper_x_end]
            )
            curr_my_small_blur = None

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
        self._last_scan_gap = (now_ts - self.last_ocr_time) if self.last_ocr_time > 0.0 else 0.0
        self.last_ocr_time = now_ts

        conf_thresh = self.min_confidence if min_confidence is None else float(min_confidence)
        known_thresh = (
            self.known_token_min_confidence
            if known_token_min_confidence is None
            else float(known_token_min_confidence)
        )

        if use_settle_lowres_mode:
            ocr_opp, ocr_my = self._scan_settlement_roi(
                ocr_fn, roi_settle_color, conf_thresh, known_thresh, now_ts
            )
            return ocr_opp, ocr_my, True

        self.prev_my_small_blur = None
        ocr_opp, ocr_my = self._scan_unified_draft_frame(
            ocr_fn=ocr_fn,
            upper_roi_color=upper_roi_color,
            is_ban_mode=is_ban_mode,
            upper_y_ratio=upper_y_ratio,
            conf_thresh=conf_thresh,
            known_thresh=known_thresh,
            now_ts=now_ts,
            filter_left_marquee=(in_post_pick_ban_window and not ally_picks_complete),
        )
        return ocr_opp, ocr_my, True
