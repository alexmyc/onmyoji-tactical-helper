"""Skin-Proof Onmyoji Skill Badge OCR & Tactical Profile Resolver.

Reads the built-in 2-character skill category badges rendered directly above S1/S2/S3
on the bottom-right skill bar (e.g., `傷害`, `回合`, `推條`, `護盾`, `控制`, `減益`, `增益`)
using a single full-width horizontal strip scan so DBNet detects all badges cleanly
across any aspect ratio, skin, or customized S2/S3 skill slot swap.
"""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Callable
from typing import Any

import cv2
import numpy as np

from onmyoji_helper.domain.models import DEFAULT_ONMYOJI_NAME, OnmyojiSkillProfile

logger = logging.getLogger("OnmyojiHelper")

_STRIP_JUNK_RE = re.compile(r"[0-9A-Za-z\s_\-.,:;!?/\\|()\[\]{}·•+*]+")

# Canonical badge dictionary + Simplified Chinese & empirically observed RapidOCR typo aliases
_BADGE_ALIASES: dict[str, str] = {
    "回合": "回合",
    "回今": "回合",
    "護盾": "護盾",
    "护盾": "護盾",
    "防禦": "防禦",
    "防御": "防禦",
    "減傷": "減傷",
    "减伤": "減傷",
    "推條": "推條",
    "推条": "推條",
    "推修": "推條",
    "控制": "控制",
    "空制": "控制",
    "增益": "增益",
    "保護": "保護",
    "保护": "保護",
    "復活": "復活",
    "复活": "復活",
    "治療": "治療",
    "治疗": "治療",
    "減益": "減益",
    "减益": "減益",
    "召喚": "召喚",
    "召唤": "召喚",
    "傷害": "傷害",
    "伤害": "傷害",
    "楊害": "傷害",
    "杨害": "傷害",
    "售害": "傷害",
    "借害": "傷害",
    "傷": "傷害",
    "伤": "傷害",
    "驅散": "驅散",
    "驱散": "驅散",
    "散": "驅散",
}

_ALLY_CORE_PREF: list[str] = ["輸出", "控制", "拉條", "輔助", "供火"]
_ENEMY_ATK_PREF: list[str] = ["輸出", "控制", "拉條", "供火", "輔助"]
_ENEMY_CTRL_PREF: list[str] = ["控制", "拉條", "輸出", "供火", "輔助"]

# Maps normalized 2-char badge -> (priority_rank, scope, target_role_pref)
_BADGE_RULES: dict[str, tuple[int, str, list[str]]] = {
    "回合": (1, "我方單體", _ALLY_CORE_PREF),
    "護盾": (2, "我方全體", _ALLY_CORE_PREF),
    "防禦": (2, "我方全體", _ALLY_CORE_PREF),
    "減傷": (2, "我方全體", _ALLY_CORE_PREF),
    "推條": (2, "敵方單體", _ENEMY_CTRL_PREF),
    "控制": (3, "敵方全體", _ENEMY_CTRL_PREF),
    "增益": (3, "我方全體", _ALLY_CORE_PREF),
    "保護": (4, "我方單體", _ALLY_CORE_PREF),
    "復活": (4, "我方單體", _ALLY_CORE_PREF),
    "治療": (4, "我方單體", _ALLY_CORE_PREF),
    "驅散": (4, "我方全體", _ALLY_CORE_PREF),
    "召喚": (4, "我方全體", []),
    "減益": (4, "敵方全體", _ENEMY_ATK_PREF),
    "傷害": (5, "敵方單體", _ENEMY_ATK_PREF),
}


def normalize_skill_badge(raw_text: str) -> str | None:
    """Normalizes a raw OCR badge string (including SC/TC variants and common glyphs) cleanly."""
    cleaned = _STRIP_JUNK_RE.sub("", str(raw_text or "")).strip()
    if not cleaned:
        return None
    if cleaned in _BADGE_ALIASES:
        return _BADGE_ALIASES[cleaned]
    for alias, canon in _BADGE_ALIASES.items():
        if len(alias) >= 2 and alias in cleaned:
            return canon
    return None


def _infer_onmyoji_name(badges: dict[str, str]) -> str:
    vals = set(badges.values())
    if not vals:
        return DEFAULT_ONMYOJI_NAME
    if "回合" in vals:
        return "神樂"
    if "推條" in vals:
        return "藤原道長"
    if vals & {"護盾", "防禦", "減傷"}:
        return "晴明"
    if vals & {"復活", "控制", "驅散"}:
        return "八百比丘尼"
    if "召喚" in vals:
        return "源博雅"
    if len(badges) >= 2 and all(v == "傷害" for v in badges.values()):
        return "源賴光"
    return DEFAULT_ONMYOJI_NAME


def build_onmyoji_skill_profile(badges: dict[str, str]) -> OnmyojiSkillProfile:
    """Constructs a camp-safe `OnmyojiSkillProfile` with explicit badge priority ranks."""
    clean_badges: dict[str, str] = {}
    for sk in ("S1", "S2", "S3"):
        raw = badges.get(sk)
        if raw:
            canon = normalize_skill_badge(raw) or raw
            if canon in _BADGE_RULES:
                clean_badges[sk] = canon

    if not clean_badges:
        # Unknown/unreadable badges fall back safely to S1 enemy single target
        safe_details: dict[str, dict[str, object]] = {
            "S1": {"scope": "敵方單體", "target_role_pref": list(_ENEMY_ATK_PREF), "rank": 6},
            "S2": {"scope": "被動", "target_role_pref": [], "rank": 99},
            "S3": {"scope": "被動", "target_role_pref": [], "rank": 99},
        }
        return OnmyojiSkillProfile(
            inferred_onmyoji=DEFAULT_ONMYOJI_NAME,
            badges={},
            suggested_skill="S1",
            skill_details=safe_details,
        )

    skill_details: dict[str, dict[str, object]] = {
        "S1": {"scope": "敵方單體", "target_role_pref": list(_ENEMY_ATK_PREF), "rank": 6},
    }
    best_skill = "S1"
    best_key = (99, 9)

    # Order tie-breaks so S3 >= S2 >= S1 on equal rank
    tie_pref = {"S3": 0, "S2": 1, "S1": 2}
    for sk in ("S3", "S2", "S1"):
        badge = clean_badges.get(sk)
        if badge is None:
            continue
        rank, scope, role_pref = _BADGE_RULES[badge]
        if sk == "S1":
            # Normal attacks remain safe enemy-targeting S1 at base priority
            skill_details["S1"] = {
                "badge": badge,
                "scope": "敵方單體" if badge == "傷害" else scope,
                "target_role_pref": list(_ENEMY_ATK_PREF if badge == "傷害" else role_pref),
                "rank": 6,
            }
            continue
        skill_details[sk] = {
            "badge": badge,
            "scope": scope,
            "target_role_pref": list(role_pref),
            "rank": rank,
        }
        cand_key = (rank, tie_pref[sk])
        if cand_key < best_key:
            best_key = cand_key
            best_skill = sk

    return OnmyojiSkillProfile(
        inferred_onmyoji=_infer_onmyoji_name(clean_badges),
        badges=clean_badges,
        suggested_skill=best_skill,
        skill_details=skill_details,
    )


class OnmyojiSkillBadgeDetector:
    """Reads skill-type badges above S1/S2/S3 via single horizontal strip OCR."""

    BADGE_STRIP_ROI: tuple[float, float, float, float] = (0.72, 0.78, 0.995, 0.90)
    FALLBACK_SLOT_CENTERS_X: tuple[tuple[str, float], ...] = (
        ("S1", 0.804),
        ("S2", 0.882),
        ("S3", 0.960),
    )
    MIN_CONTRAST_STD: float = 10.0

    def __init__(self, ocr_fn: Callable[[np.ndarray], tuple[Any, Any]] | None = None) -> None:
        self._ocr_fn: Callable[[np.ndarray], tuple[Any, Any]] | None = ocr_fn
        self._ocr_lock: threading.Lock = threading.Lock()
        self._ocr_unavailable: bool = False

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
                )
                self._ocr_fn = lambda img: engine(img)
                return self._ocr_fn
            except Exception as exc:
                self._ocr_unavailable = True
                logger.debug(f"[OnmyojiBadge] RapidOCR unavailable: {exc}")
                return None

    def _compute_strip_and_centers(
        self,
        frame_w: int,
        frame_h: int,
        turn_detector: Any | None,
    ) -> tuple[tuple[int, int, int, int], list[tuple[str, float]]]:
        aligned = list(getattr(turn_detector, "_last_aligned_circles", []) or []) if turn_detector else []
        if len(aligned) >= 2:
            circles = sorted(aligned, key=lambda c: c[0])
            if len(circles) == 2:
                pitch = circles[1][0] - circles[0][0]
                circles = [(circles[0][0] - pitch, circles[0][1], circles[0][2])] + circles
            three = circles[-3:]
            row_cy = float(np.median([c[1] for c in three]))
            row_r = float(np.median([c[2] for c in three]))
            x1 = max(0, int(round(three[0][0] - 1.55 * row_r)))
            x2 = min(frame_w, int(round(three[-1][0] + 1.55 * row_r)))
            y1 = max(0, int(round(row_cy - 2.30 * row_r)))
            y2 = min(frame_h, int(round(row_cy - 0.35 * row_r)))
            if (x2 - x1) >= 40 and (y2 - y1) >= 12:
                centers = [(sk, float(cx)) for sk, (cx, _, _) in zip(("S1", "S2", "S3"), three, strict=True)]
                return (x1, y1, x2, y2), centers

        rx1, ry1, rx2, ry2 = self.BADGE_STRIP_ROI
        x1 = max(0, int(frame_w * rx1))
        y1 = max(0, int(frame_h * ry1))
        x2 = min(frame_w, int(frame_w * rx2))
        y2 = min(frame_h, int(frame_h * ry2))
        centers = [(sk, frame_w * rx) for sk, rx in self.FALLBACK_SLOT_CENTERS_X]
        return (x1, y1, x2, y2), centers

    def detect_profile(
        self,
        frame: np.ndarray | None,
        turn_detector: Any | None = None,
    ) -> OnmyojiSkillProfile:
        """Scans the bottom-right skill badge strip once and builds a normalized skill profile."""
        if frame is None or frame.ndim < 2:
            return build_onmyoji_skill_profile({})
        h, w = frame.shape[:2]
        if h < 100 or w < 100:
            return build_onmyoji_skill_profile({})

        (x1, y1, x2, y2), slot_centers = self._compute_strip_and_centers(w, h, turn_detector)
        strip = frame[y1:y2, x1:x2]
        if strip.size == 0 or float(np.std(strip)) < self.MIN_CONTRAST_STD:
            return build_onmyoji_skill_profile({})

        ocr_fn = self._ensure_ocr_engine()
        if ocr_fn is None:
            return build_onmyoji_skill_profile({})

        up = cv2.resize(strip, (0, 0), fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
        try:
            raw_items, _ = ocr_fn(up)
        except Exception as exc:
            logger.debug(f"[OnmyojiBadge] OCR execution skipped: {exc}")
            return build_onmyoji_skill_profile({})

        badges: dict[str, str] = {}
        if raw_items:
            for item in raw_items:
                if not item or len(item) < 2:
                    continue
                box = item[0]
                text = str(item[1] or "")
                badge = normalize_skill_badge(text)
                if badge is None:
                    continue
                try:
                    local_cx = float(np.mean([pt[0] for pt in box])) / 2.5
                except Exception:
                    continue
                abs_cx = float(x1) + local_cx
                nearest_slot = min(slot_centers, key=lambda sc: abs(abs_cx - sc[1]))[0]
                badges.setdefault(nearest_slot, badge)

        return build_onmyoji_skill_profile(badges)
