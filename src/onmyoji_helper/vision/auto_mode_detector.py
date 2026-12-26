"""On-Demand Bottom-Left Manual/Auto Toggle & Auto-Bar Detector.

Uses RapidOCR over the aspect-tolerant bottom-left corner `(0.00..0.18W, 0.78..0.995H)`
to classify `MANUAL`, `AUTO`, or `HIDDEN` across 16:9 and 21:9 aspect ratios and all game UI
themes, while cross-validating the bottom-right 6-portrait `妖术`/`普攻` auto-skill bar
(`0.50..0.995W, 0.925..0.998H`) so the Red Mode bypass state machine never misclicks the
auto-bar while waiting for stalled turns to advance.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import Any

import cv2
import numpy as np

from onmyoji_helper.domain.models import AutoModeDetection, AutoModeState

logger = logging.getLogger("OnmyojiHelper")

_AUTO_KEYWORDS: tuple[str, ...] = ("自動", "自动", "白动", "白動", "Auto")
_MANUAL_KEYWORDS: tuple[str, ...] = ("手動", "手动", "手勳", "Manual")
_AUTO_BAR_KEYWORDS: tuple[str, ...] = ("妖术", "妖術", "普攻")


class AutoModeButtonDetector:
    """Detects the bottom-left Manual/Auto combat toggle and bottom-right Auto bar."""

    BUTTON_SEARCH_ROI: tuple[float, float, float, float] = (0.00, 0.78, 0.18, 0.995)
    AUTO_BAR_STRIP_ROI: tuple[float, float, float, float] = (0.50, 0.925, 0.995, 0.998)
    DEFAULT_BUTTON_CENTER_NORM: tuple[float, float] = (0.0485, 0.920)
    MIN_CONTRAST_STD: float = 10.0

    def __init__(self, ocr_fn: Callable[[np.ndarray], tuple[Any, Any]] | None = None) -> None:
        self._ocr_fn: Callable[[np.ndarray], tuple[Any, Any]] | None = ocr_fn
        self._ocr_lock: threading.Lock = threading.Lock()
        self._ocr_unavailable: bool = False
        self.last_known_button_norm: tuple[float, float] | None = None

    def reset(self) -> None:
        """Clears cached button coordinates on match end."""
        self.last_known_button_norm = None

    def _ensure_ocr_engine(self) -> Callable[[np.ndarray], tuple[Any, Any]] | None:
        if self._ocr_fn is not None:
            return self._ocr_fn
        if self._ocr_unavailable:
            return None
        with self._ocr_lock:
            if self._ocr_fn is not None:
                return self._ocr_fn
            if self._ocr_unavailable:
                return None
            try:
                from rapidocr_onnxruntime import RapidOCR

                engine = RapidOCR(
                    det_use_cuda=False,
                    rec_use_cuda=False,
                    intra_op_num_threads=2,
                    inter_op_num_threads=1,
                    use_cls=False,
                    det_limit_type="max",
                    det_limit_side_len=960,
                )
                self._ocr_fn = lambda img: engine(img)
                return self._ocr_fn
            except Exception as exc:
                self._ocr_unavailable = True
                logger.debug(f"[AutoModeDetector] RapidOCR unavailable: {exc}")
                return None

    def _scan_bottom_left_button(
        self,
        frame: np.ndarray,
        w: int,
        h: int,
        ocr_fn: Callable[[np.ndarray], tuple[Any, Any]],
    ) -> tuple[AutoModeState, tuple[float, float] | None, float]:
        rx1, ry1, rx2, ry2 = self.BUTTON_SEARCH_ROI
        bx1, by1 = max(0, int(w * rx1)), max(0, int(h * ry1))
        bx2, by2 = min(w, int(w * rx2)), min(h, int(h * ry2))
        bl_roi = frame[by1:by2, bx1:bx2]
        if bl_roi.size == 0 or float(np.std(bl_roi)) < self.MIN_CONTRAST_STD:
            return AutoModeState.HIDDEN, None, 0.0

        up = cv2.resize(bl_roi, (0, 0), fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
        try:
            items, _ = ocr_fn(up)
        except Exception as exc:
            logger.debug(f"[AutoModeDetector] Bottom-left OCR error: {exc}")
            return AutoModeState.HIDDEN, None, 0.0

        best_state = AutoModeState.HIDDEN
        best_center: tuple[float, float] | None = None
        best_score = -1.0

        for item in items or ():
            if not item or len(item) < 2:
                continue
            box = item[0]
            txt = str(item[1] or "").strip()
            score = float(item[2]) if len(item) >= 3 else 0.8
            if not txt or len(txt) > 7:
                continue

            cand_state: AutoModeState | None = None
            if any(kw in txt for kw in _AUTO_KEYWORDS):
                cand_state = AutoModeState.AUTO
            elif any(kw in txt for kw in _MANUAL_KEYWORDS):
                cand_state = AutoModeState.MANUAL
            if cand_state is None:
                continue

            try:
                cx_local = float(np.mean([pt[0] for pt in box])) / 2.5
                cy_local = float(np.mean([pt[1] for pt in box])) / 2.5
            except Exception:
                continue
            cx_norm = max(0.0, min(1.0, (bx1 + cx_local) / float(w)))
            cy_norm = max(0.0, min(1.0, (by1 + cy_local) / float(h)))

            if score > best_score:
                best_score = score
                best_state = cand_state
                best_center = (cx_norm, cy_norm)

        return best_state, best_center, max(0.0, best_score)

    def _scan_bottom_right_auto_bar(
        self,
        frame: np.ndarray,
        w: int,
        h: int,
        ocr_fn: Callable[[np.ndarray], tuple[Any, Any]],
    ) -> bool:
        rx1, ry1, rx2, ry2 = self.AUTO_BAR_STRIP_ROI
        ax1, ay1 = max(0, int(w * rx1)), max(0, int(h * ry1))
        ax2, ay2 = min(w, int(w * rx2)), min(h, int(h * ry2))
        br_roi = frame[ay1:ay2, ax1:ax2]
        if br_roi.size == 0 or float(np.std(br_roi)) < self.MIN_CONTRAST_STD:
            return False

        up = cv2.resize(br_roi, (0, 0), fx=1.8, fy=1.8, interpolation=cv2.INTER_CUBIC)
        try:
            items, _ = ocr_fn(up)
        except Exception as exc:
            logger.debug(f"[AutoModeDetector] Auto-bar OCR error: {exc}")
            return False

        hits = 0
        for item in items or ():
            if not item or len(item) < 2:
                continue
            txt = str(item[1] or "").strip()
            if any(kw in txt for kw in _AUTO_BAR_KEYWORDS):
                hits += 1
        return hits >= 2

    def detect(self, frame: np.ndarray | None, check_auto_bar: bool = True) -> AutoModeDetection:
        """Detects Manual / Auto / Hidden state and exact normalized click center."""
        if frame is None or frame.ndim < 2:
            return AutoModeDetection(state=AutoModeState.HIDDEN)
        h, w = frame.shape[:2]
        if h < 100 or w < 100:
            return AutoModeDetection(state=AutoModeState.HIDDEN)

        ocr_fn = self._ensure_ocr_engine()
        if ocr_fn is None:
            return AutoModeDetection(state=AutoModeState.HIDDEN)

        state, btn_norm, conf = self._scan_bottom_left_button(frame, w, h, ocr_fn)
        if btn_norm is not None:
            self.last_known_button_norm = btn_norm

        has_auto_bar = (
            self._scan_bottom_right_auto_bar(frame, w, h, ocr_fn)
            if (check_auto_bar and state != AutoModeState.MANUAL)
            else False
        )
        if has_auto_bar:
            state = AutoModeState.AUTO
            if btn_norm is None:
                btn_norm = self.last_known_button_norm or self.DEFAULT_BUTTON_CENTER_NORM
            conf = max(conf, 0.90)

        btn_px = (
            (int(round(btn_norm[0] * w)), int(round(btn_norm[1] * h)))
            if btn_norm is not None
            else None
        )
        return AutoModeDetection(
            state=state,
            button_center_norm=btn_norm,
            button_center_px=btn_px,
            has_auto_bar=has_auto_bar,
            confidence=conf,
        )
