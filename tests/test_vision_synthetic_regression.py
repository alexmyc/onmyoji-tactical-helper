"""Synthetic Vision Regression Suite (Noisy Tracking, Occlusion, Sobel Turn & OCR Confidence).

Offline deterministic verification of:
1. `TurnDetector`: CLAHE + HoughCircles + 16-point circumferential Sobel ring gradient + HSV
   skill-availability classification across 3-skill/4-skill layouts, temporal debouncing, and
   full-screen VFX flashbang false-positive rejection.
2. `StateParser` (`SpatialTracker`): Multi-frame camera pan/zoom (`estimateAffinePartial2D`)
   under realistic `±4 px` Gaussian detection jitter, random single-frame dropouts, and
   continuous `3.0s` (`< 3.5s` grace) ultimate-VFX occlusion.
3. `DraftOcrScanner`: Configurable `min_confidence=0.65` filtering of low-confidence background
   OCR noise without dropping genuine *Onmyoji* Ban/Pick text.
"""

import math
import random
from typing import Any

import cv2
import numpy as np
import pytest

import onmyoji_helper.vision.turn_detector as turn_mod
from onmyoji_helper.decision.draft_fsm import DraftStateMachine
from onmyoji_helper.domain.public_demo_data import get_public_demo_bundle
from onmyoji_helper.domain.shikigami_repository import ShikigamiRepository
from onmyoji_helper.vision.draft_ocr_scanner import (
    DEFAULT_MIN_OCR_CONFIDENCE,
    TOP_BAN_PAD_PX,
    DraftOcrScanner,
    compute_adaptive_opp_size,
    merge_vertical_ocr_boxes,
    preprocess_draft_roi_for_ocr,
)
from onmyoji_helper.vision.spatial_tracker import StateParser
from onmyoji_helper.vision.turn_detector import TurnDetector

FRAME_W: int = 1280
FRAME_H: int = 720
MY_LINEUP: list[str] = ["葛", "帝", "骷", "閻", "連"]
OPP_LINEUP: list[str] = ["玲", "SP桃", "葛", "酒吞", "季"]


def _slot_center_px(detector: TurnDetector, slot_key: str, w: int = FRAME_W, h: int = FRAME_H) -> tuple[int, int]:
    rx1, ry1, rx2, ry2 = detector.PHYSICAL_SLOTS[slot_key]
    cx = int(round(w * (rx1 + rx2) * 0.5))
    cy = int(round(h * (ry1 + ry2) * 0.5))
    return cx, cy


def _render_synthetic_combat_frame(
    detector: TurnDetector,
    slot_configs: dict[str, bool],
    w: int = FRAME_W,
    h: int = FRAME_H,
) -> np.ndarray:
    """Synthesizes a 1280x720 BGR combat frame with dark arena background and circular skill buttons."""
    frame = np.full((h, w, 3), (18, 20, 24), dtype=np.uint8)
    radius = 28

    for slot_key, is_available in slot_configs.items():
        cx, cy = _slot_center_px(detector, slot_key, w, h)
        if is_available:
            cv2.circle(frame, (cx, cy), radius - 1, (38, 178, 245), thickness=-1, lineType=cv2.LINE_AA)
            cv2.circle(frame, (cx, cy), radius - 9, (65, 205, 255), thickness=-1, lineType=cv2.LINE_AA)
            cv2.circle(frame, (cx, cy), radius, (235, 245, 255), thickness=2, lineType=cv2.LINE_AA)
        else:
            cv2.circle(frame, (cx, cy), radius - 1, (54, 54, 54), thickness=-1, lineType=cv2.LINE_AA)
            cv2.circle(frame, (cx, cy), radius, (158, 158, 158), thickness=2, lineType=cv2.LINE_AA)

    return frame


def test_turn_detector_3skill_and_4skill_ring_sobel_and_hsv_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    detector = TurnDetector()
    sim_clock = [100.0]
    monkeypatch.setattr(turn_mod.time, "time", lambda: sim_clock[0])

    frame_3skill = _render_synthetic_combat_frame(
        detector,
        {"slot_2": True, "slot_3": False, "slot_4": True},
    )

    assert detector.is_my_turn(frame_3skill, frame_seq=1) is False
    # 0.15s debounce boundary + 2nd frame confirms turn rapidly
    sim_clock[0] = 100.16
    assert detector.is_my_turn(frame_3skill, frame_seq=2) is True

    mapping_3 = detector.get_skill_mapping(frame_3skill)
    assert mapping_3 == {"s1": "slot_2", "s2": "slot_3", "s3": "slot_4", "s4": None}

    skills_3 = detector.detect_available_skills(frame_3skill, frame_seq=2)
    assert skills_3 == {"s1": True, "s2": False, "s3": True, "s4": False}

    dark_frame = _render_synthetic_combat_frame(detector, {})
    sim_clock[0] = 100.50
    detector.is_my_turn(dark_frame, frame_seq=3)
    sim_clock[0] = 100.70
    assert detector.is_my_turn(dark_frame, frame_seq=4) is False

    detector.reset_cache()
    frame_4skill = _render_synthetic_combat_frame(
        detector,
        {"slot_1": True, "slot_2": False, "slot_3": False, "slot_4": True},
    )
    sim_clock[0] = 102.00
    assert detector.is_my_turn(frame_4skill, frame_seq=10) is False
    sim_clock[0] = 102.16
    assert detector.is_my_turn(frame_4skill, frame_seq=11) is True

    mapping_4 = detector.get_skill_mapping(frame_4skill)
    assert mapping_4 == {"s1": "slot_1", "s2": "slot_2", "s3": "slot_3", "s4": "slot_4"}

    skills_4 = detector.detect_available_skills(frame_4skill, frame_seq=11)
    assert skills_4 == {"s1": True, "s2": False, "s3": False, "s4": True}


def test_turn_detector_rejects_vfx_flashbang_and_enforces_temporal_debounce(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    detector = TurnDetector()
    sim_clock = [200.0]
    monkeypatch.setattr(turn_mod.time, "time", lambda: sim_clock[0])

    vfx_flash = np.full((FRAME_H, FRAME_W, 3), (225, 240, 255), dtype=np.uint8)
    for offset in range(860, 1260, 35):
        cv2.line(vfx_flash, (offset, 610), (offset + 40, 718), (40, 90, 180), thickness=4)

    assert detector.is_my_turn(vfx_flash, frame_seq=1) is False
    sim_clock[0] = 200.60
    assert detector.is_my_turn(vfx_flash, frame_seq=2) is False
    assert detector.detect_available_skills(vfx_flash, frame_seq=2) == {
        "s1": False,
        "s2": False,
        "s3": False,
        "s4": False,
    }

    detector.reset_cache()
    active_frame = _render_synthetic_combat_frame(
        detector,
        {"slot_2": True, "slot_3": True, "slot_4": True},
    )
    sim_clock[0] = 202.00
    detector.is_my_turn(active_frame, frame_seq=3)
    sim_clock[0] = 202.45
    assert detector.is_my_turn(active_frame, frame_seq=4) is True

    sim_clock[0] = 202.50
    assert detector.is_my_turn(vfx_flash, frame_seq=5) is True
    sim_clock[0] = 202.60
    assert detector.is_my_turn(vfx_flash, frame_seq=6) is True


def test_turn_detector_rejects_colorful_slot1_background_and_handles_monochrome_and_4skill_switch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies textured colorful background in empty `slot_1` is never marked available,
    monochrome ink skills with lit golden bezels are recognized, bright desaturated cooldowns
    are rejected, and back-to-back 3-skill -> 4-skill ally turns dynamically unlock `slot_1`.
    """
    detector = TurnDetector()
    sim_clock = [300.0]
    monkeypatch.setattr(turn_mod.time, "time", lambda: sim_clock[0])

    # Build busy bright golden/floral arena background (similar to real glowing petals in slot_1)
    rng = np.random.default_rng(2026)
    noisy_bg = rng.integers(110, 235, size=(FRAME_H, FRAME_W, 3), dtype=np.uint8)
    noisy_bg = cv2.GaussianBlur(noisy_bg, (7, 7), 0)
    # Paint colorful bright blobs right inside empty slot_1
    s1_cx, s1_cy = _slot_center_px(detector, "slot_1")
    cv2.ellipse(noisy_bg, (s1_cx - 8, s1_cy + 5), (18, 12), 25, 0, 360, (60, 215, 250), -1)
    cv2.ellipse(noisy_bg, (s1_cx + 12, s1_cy - 6), (14, 10), -20, 0, 360, (45, 190, 245), -1)

    # Non-turn busy background MUST be rejected completely
    assert detector.is_my_turn(noisy_bg, frame_seq=1) is False
    sim_clock[0] = 300.30
    assert detector.is_my_turn(noisy_bg, frame_seq=2) is False
    assert detector.detect_available_skills(noisy_bg, frame_seq=2) == {
        "s1": False,
        "s2": False,
        "s3": False,
        "s4": False,
    }

    # 3-skill unit on the same busy background:
    # - slot_2 (s1): colorful active orange/cyan button -> True
    # - slot_3 (s2): darkened charcoal cooldown button -> False
    # - slot_4 (s3): monochrome silver-ink active button with brightly lit golden outer bezel -> True
    frame_3skill_noisy = noisy_bg.copy()
    radius = 28
    for sk, mode in (("slot_2", "color"), ("slot_3", "dark"), ("slot_4", "mono_gold")):
        cx, cy = _slot_center_px(detector, sk)
        if mode == "color":
            cv2.circle(frame_3skill_noisy, (cx, cy), radius - 1, (38, 178, 245), -1, cv2.LINE_AA)
            cv2.circle(frame_3skill_noisy, (cx, cy), radius, (235, 245, 255), 2, cv2.LINE_AA)
        elif mode == "dark":
            cv2.circle(frame_3skill_noisy, (cx, cy), radius - 1, (36, 36, 36), -1, cv2.LINE_AA)
            cv2.circle(frame_3skill_noisy, (cx, cy), radius, (115, 105, 85), 2, cv2.LINE_AA)
        else:
            # Silver/white monochrome ink interior (low saturation) + dark outer bevel + bright lit golden rim
            cv2.circle(frame_3skill_noisy, (cx, cy), radius + 1, (28, 24, 20), 2, cv2.LINE_AA)
            cv2.circle(frame_3skill_noisy, (cx, cy), radius - 2, (165, 165, 165), -1, cv2.LINE_AA)
            cv2.circle(frame_3skill_noisy, (cx, cy), radius - 11, (225, 225, 225), -1, cv2.LINE_AA)
            cv2.circle(frame_3skill_noisy, (cx, cy), radius - 1, (45, 175, 230), 3, cv2.LINE_AA)

    detector.reset_cache()
    sim_clock[0] = 301.00
    assert detector.is_my_turn(frame_3skill_noisy, frame_seq=10) is False
    sim_clock[0] = 301.20
    assert detector.is_my_turn(frame_3skill_noisy, frame_seq=11) is True
    assert detector.get_skill_mapping(frame_3skill_noisy, frame_seq=11) == {
        "s1": "slot_2",
        "s2": "slot_3",
        "s3": "slot_4",
        "s4": None,
    }
    assert detector.detect_available_skills(frame_3skill_noisy, frame_seq=11) == {
        "s1": True,
        "s2": False,
        "s3": True,
        "s4": False,
    }

    # Back-to-back ally turn switches to a 4-skill unit WITHOUT dropping `is_turn_confirmed`:
    # - slot_1 (s1): real 4th skill button (lit) -> True
    # - slot_2 (s2): bright desaturated gray cooldown (gray rim, S=0) -> False
    # - slot_3 (s3): lit -> True
    # - slot_4 (s4): lit -> True
    frame_4skill_noisy = noisy_bg.copy()
    for sk, kind in (
        ("slot_1", "lit"),
        ("slot_2", "desat_gray"),
        ("slot_3", "lit"),
        ("slot_4", "lit"),
    ):
        cx, cy = _slot_center_px(detector, sk)
        if kind == "lit":
            cv2.circle(frame_4skill_noisy, (cx, cy), radius - 1, (45, 160, 235), -1, cv2.LINE_AA)
            cv2.circle(frame_4skill_noisy, (cx, cy), radius, (235, 245, 255), 2, cv2.LINE_AA)
        else:
            cv2.circle(frame_4skill_noisy, (cx, cy), radius - 1, (140, 140, 140), -1, cv2.LINE_AA)
            cv2.circle(frame_4skill_noisy, (cx, cy), radius, (210, 210, 210), 2, cv2.LINE_AA)

    # Frame 1 of 4-skill unit votes 4 (held 1 frame against single-frame flicker), Frame 2 confirms 3 -> 4!
    sim_clock[0] = 301.40
    assert detector.is_my_turn(frame_4skill_noisy, frame_seq=12) is True
    _ = detector.detect_available_skills(frame_4skill_noisy, frame_seq=12)
    sim_clock[0] = 301.60
    assert detector.is_my_turn(frame_4skill_noisy, frame_seq=13) is True
    assert detector.get_skill_mapping(frame_4skill_noisy, frame_seq=13) == {
        "s1": "slot_1",
        "s2": "slot_2",
        "s3": "slot_3",
        "s4": "slot_4",
    }
    assert detector.detect_available_skills(frame_4skill_noisy, frame_seq=13) == {
        "s1": True,
        "s2": False,
        "s3": True,
        "s4": True,
    }

    # Explicit `invalidate_skill_mode()` immediately re-evaluates on Frame 1 when active ally switches
    detector.invalidate_skill_mode()
    assert detector.get_skill_mapping(frame_3skill_noisy, frame_seq=14) == {
        "s1": "slot_2",
        "s2": "slot_3",
        "s3": "slot_4",
        "s4": None,
    }


def test_turn_detector_preserves_head_two_button_occlusion_recall_and_shifted_4th_skill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies restored HEAD recall when 1 of 3 buttons is occluded by VFX, plus aspect-shifted
    leftmost 4th-skill (`slot_1`) detection via right-anchored pitch extrapolation.
    """
    detector = TurnDetector()
    sim_clock = [400.0]
    monkeypatch.setattr(turn_mod.time, "time", lambda: sim_clock[0])

    # 1. Even if slot_3 is occluded by VFX leaving only 2 right buttons (slot_2 & slot_4),
    #    turn confirmation MUST still succeed with high recall (restored HEAD behavior).
    occluded_2btn = _render_synthetic_combat_frame(detector, {"slot_2": True, "slot_4": True})
    assert detector.is_my_turn(occluded_2btn, frame_seq=1) is False
    sim_clock[0] = 400.20
    assert detector.is_my_turn(occluded_2btn, frame_seq=2) is True
    assert detector.get_skill_mapping(occluded_2btn, frame_seq=2) == {
        "s1": "slot_2",
        "s2": "slot_3",
        "s3": "slot_4",
        "s4": None,
    }

    # 2. Aspect-shifted 16:10-like 4-skill bar where slot_1 shifts left of canonical `0.726 * w`
    detector.reset_cache()
    detector.is_turn_confirmed = False
    detector.invalidate_skill_mode()
    w, h = 1280, 800
    shifted_4 = np.full((h, w, 3), (20, 22, 26), dtype=np.uint8)
    cy = int(round(h * 0.932))
    radius = 30
    # Right-anchored 16:10 centers: pitch = 0.086 * w -> slot_1 sits at 0.695 * w (shifted ~40px left!)
    for cx_ratio in (0.695, 0.781, 0.867, 0.953):
        cx = int(round(w * cx_ratio))
        cv2.circle(shifted_4, (cx, cy), radius - 1, (45, 165, 240), -1, cv2.LINE_AA)
        cv2.circle(shifted_4, (cx, cy), radius, (235, 245, 255), 2, cv2.LINE_AA)

    sim_clock[0] = 401.00
    assert detector.is_my_turn(shifted_4, frame_seq=10) is False
    sim_clock[0] = 401.20
    assert detector.is_my_turn(shifted_4, frame_seq=11) is True
    assert detector.get_skill_mapping(shifted_4, frame_seq=11) == {
        "s1": "slot_1",
        "s2": "slot_2",
        "s3": "slot_3",
        "s4": "slot_4",
    }
    assert detector.detect_available_skills(shifted_4, frame_seq=11) == {
        "s1": True,
        "s2": True,
        "s3": True,
        "s4": True,
    }


def test_spatial_tracker_noisy_gaussian_jitter_and_random_single_frame_dropouts() -> None:
    """Verifies EMA jitter suppression and affine occlusion recovery under ±4 px noise & random dropouts."""
    rng = random.Random(20261125)
    parser = StateParser()
    w, h = 1144, 640

    opp_base = {
        "Slot 5": (w * 0.48, h * 0.30),
        "Slot 3": (w * 0.57, h * 0.29),
        "Slot 2": (w * 0.66, h * 0.28),
        "Slot 1": (w * 0.75, h * 0.30),
        "Slot 4": (w * 0.84, h * 0.32),
    }
    my_base = {
        "Slot 4": (w * 0.130, h * 0.61),
        "Slot 1": (w * 0.315, h * 0.63),
        "Slot 2": (w * 0.495, h * 0.65),
        "Slot 3": (w * 0.665, h * 0.63),
        "Slot 5": (w * 0.835, h * 0.60),
    }

    def transform_pt(pt: tuple[float, float], scale: float, dx: float, dy: float) -> tuple[float, float]:
        cx0, cy0 = w * 0.5, h * 0.5
        return cx0 + (pt[0] - cx0) * scale + dx, cy0 + (pt[1] - cy0) * scale + dy

    def bounded_jitter() -> float:
        return max(-4.0, min(4.0, rng.gauss(0.0, 2.6)))

    raw_step_deltas: list[float] = []
    ema_step_deltas: list[float] = []
    occlusion_errors_px: list[float] = []
    prev_raw_my1: tuple[float, float] | None = None
    prev_ema_my1: tuple[int, int] | None = None

    # 24 frames (t = 50.0s .. 56.9s at 0.30s cadence):
    # - Frame 0: clean 5v5 baseline lock
    # - Frames 1..10 (3.0s < 3.5s grace): Enemy Slot 1 continuously occluded + ±4 px noise + random single-frame dropouts
    # - Frames 11..23: Static camera with ±4 px detection jitter to measure EMA variance reduction
    for frame_idx in range(24):
        t_sec = 50.0 + frame_idx * 0.30
        in_camera_pan = 1 <= frame_idx <= 10
        occlude_opp_slot1 = 1 <= frame_idx <= 10

        phase = frame_idx * 0.40
        scale = 1.0 + (0.02 * math.sin(phase) if in_camera_pan else 0.0)
        dx = 14.0 * math.sin(phase) if in_camera_pan else 0.0
        dy = -8.0 * math.sin(phase) if in_camera_pan else 0.0

        yolo_boxes: list[dict[str, float | int]] = []
        gt_opp_slot1 = transform_pt(opp_base["Slot 1"], scale, dx, dy)

        # Deterministically drop at most 1 extra non-Slot-1 unit on alternating frames to simulate detector flicker
        dropped_opp_extra = "Slot 4" if (in_camera_pan and frame_idx % 3 == 2) else None
        dropped_my_extra = "Slot 5" if (in_camera_pan and frame_idx % 4 == 1) else None

        for slot_name, b_pt in opp_base.items():
            if (occlude_opp_slot1 and slot_name == "Slot 1") or slot_name == dropped_opp_extra:
                continue
            tx, ty = transform_pt(b_pt, scale, dx, dy)
            jx = tx + (bounded_jitter() if frame_idx > 0 else 0.0)
            jy = ty + (bounded_jitter() if frame_idx > 0 else 0.0)
            yolo_boxes.append({"cls": 0, "cx": jx, "cy": jy})

        curr_raw_my1: tuple[float, float] | None = None
        for slot_name, b_pt in my_base.items():
            if slot_name == dropped_my_extra:
                continue
            tx, ty = transform_pt(b_pt, scale, dx, dy)
            jx = tx + (bounded_jitter() if frame_idx > 0 else 0.0)
            jy = ty + (bounded_jitter() if frame_idx > 0 else 0.0)
            yolo_boxes.append({"cls": 1, "cx": jx, "cy": jy})
            if slot_name == "Slot 1":
                curr_raw_my1 = (jx, jy)

        my_status, opp_status = parser.parse_frame(
            MY_LINEUP, OPP_LINEUP, yolo_boxes, screen_width=w, screen_height=h, now=t_sec
        )

        # 100% slot retention across both continuous 3.0s occlusion and random single-frame dropouts
        assert all(u["alive"] and u["pos"] != (0, 0) for u in opp_status.values())
        assert all(u["alive"] and u["pos"] != (0, 0) for u in my_status.values())

        if occlude_opp_slot1:
            est_opp1 = opp_status["Slot 1"]["pos"]
            err_px = math.hypot(est_opp1[0] - gt_opp_slot1[0], est_opp1[1] - gt_opp_slot1[1])
            occlusion_errors_px.append(err_px)
            # Even under worst-case cantilever extrapolation (2 rightmost anchors dropped + ±4 px noise), stays well inside ~50 px unit hitbox
            assert err_px <= 22.0, f"Noisy affine occlusion prediction drifted by {err_px:.2f} px"

        # Measure frame-to-frame jitter suppression on static-camera noisy frames (12..23)
        if frame_idx >= 12 and curr_raw_my1 is not None:
            curr_ema_my1 = my_status["Slot 1"]["pos"]
            if prev_raw_my1 is not None and prev_ema_my1 is not None:
                raw_step_deltas.append(
                    math.hypot(curr_raw_my1[0] - prev_raw_my1[0], curr_raw_my1[1] - prev_raw_my1[1])
                )
                ema_step_deltas.append(
                    math.hypot(curr_ema_my1[0] - prev_ema_my1[0], curr_ema_my1[1] - prev_ema_my1[1])
                )
            prev_raw_my1 = curr_raw_my1
            prev_ema_my1 = curr_ema_my1

    assert (sum(occlusion_errors_px) / len(occlusion_errors_px)) <= 10.0
    # EMA smoothing must measurably reduce frame-to-frame jitter compared to raw noisy detections
    mean_raw_jitter = sum(raw_step_deltas) / len(raw_step_deltas)
    mean_ema_jitter = sum(ema_step_deltas) / len(ema_step_deltas)
    assert mean_ema_jitter < mean_raw_jitter * 0.65


def test_spatial_tracker_grace_expiry_marks_defeated_unit_cleanly() -> None:
    """Verifies that absence >= 3.5s marks a defeated unit `alive=False`."""
    parser = StateParser()
    w, h = 1144, 640
    full_boxes: list[dict[str, float | int]] = [
        {"cls": 0, "cx": w * r, "cy": h * 0.30} for r in (0.48, 0.57, 0.66, 0.75, 0.84)
    ] + [
        {"cls": 1, "cx": w * r, "cy": h * 0.62} for r in (0.130, 0.315, 0.495, 0.665, 0.835)
    ]

    parser.parse_frame(MY_LINEUP, OPP_LINEUP, full_boxes, w, h, now=10.0)
    post_ko_boxes = [
        b for b in full_boxes if not (b["cls"] == 0 and abs(float(b["cx"]) - w * 0.75) < 5.0)
    ]

    _, opp_grace = parser.parse_frame(MY_LINEUP, OPP_LINEUP, post_ko_boxes, w, h, now=13.4)
    assert opp_grace["Slot 1"]["alive"] is True
    assert opp_grace["Slot 1"]["pos"] != (0, 0)

    _, opp_ko = parser.parse_frame(MY_LINEUP, OPP_LINEUP, post_ko_boxes, w, h, now=13.6)
    assert opp_ko["Slot 1"]["alive"] is False
    assert opp_ko["Slot 1"]["pos"] == (0, 0)
    assert sum(1 for u in opp_ko.values() if u["alive"]) == 4


def test_draft_ocr_scanner_min_confidence_filters_noise_without_dropping_picks() -> None:
    """Verifies 2-frame temporal consistency: filters 1-frame 0.52 noise, confirms 2-frame 0.55 '季'."""
    _, dict_map, multi_shorts, tags_db = get_public_demo_bundle()
    repo = ShikigamiRepository(tags_db=tags_db, full_to_short_map=dict_map, multi_char_shorts=multi_shorts)

    call_idx = [0]

    def fake_rapidocr(stitched_img: np.ndarray) -> tuple[list[Any], None]:
        call_idx[0] += 1
        _h, total_w = stitched_img.shape[:2]
        opp_x = float(total_w - 150)

        if call_idx[0] == 1:
            return (
                [
                    # High-confidence (>= 0.65) -> passes immediately on Frame 1
                    ([[20.0, 40.0], [80.0, 40.0], [80.0, 70.0], [20.0, 70.0]], "不知火", 0.96),
                    ([[opp_x, 20.0], [opp_x + 90, 20.0], [opp_x + 90, 50.0], [opp_x, 50.0]], "禁用封陽君", 0.94),
                    # Single-frame transient background spark hallucination ('火' @ 0.52) -> held on Frame 1, disappears on Frame 2 -> FILTERED
                    ([[25.0, 90.0], [55.0, 90.0], [55.0, 118.0], [25.0, 118.0]], "火", 0.52),
                    # Genuine single-char shikigami '季' @ 0.55 -> Frame 1 streak=1 (held), Frame 2 streak=2 -> CONFIRMED
                    ([[opp_x, 95.0], [opp_x + 40.0, 95.0], [opp_x + 40.0, 125.0], [opp_x, 125.0]], "季", 0.55),
                    # Non-whitelisted garbled noise (< 0.65) -> immediately dropped
                    ([[25.0, 140.0], [55.0, 140.0], [55.0, 165.0], [25.0, 165.0]], "※亂碼#", 0.42),
                ],
                None,
            )
        return (
            [
                ([[20.0, 40.0], [80.0, 40.0], [80.0, 70.0], [20.0, 70.0]], "不知火", 0.95),
                # '季' persists on 2nd consecutive frame at 0.55 -> reaches min_consecutive_frames=2 and passes!
                ([[opp_x, 95.0], [opp_x + 40.0, 95.0], [opp_x + 40.0, 125.0], [opp_x, 125.0]], "季", 0.55),
                # New single-frame flicker '白' @ 0.52 on Frame 2 -> streak=1 < 2 -> FILTERED
                ([[opp_x, 150.0], [opp_x + 40.0, 150.0], [opp_x + 40.0, 180.0], [opp_x, 180.0]], "白", 0.52),
            ],
            None,
        )

    scanner = DraftOcrScanner(
        ocr_callable=fake_rapidocr,
        min_confidence=0.65,
        known_token_min_confidence=0.35,
        min_consecutive_frames=2,
        known_tokens=repo.known_ocr_tokens,
    )
    dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    fsm = DraftStateMachine()

    # Frame 1: High-confidence '不知火' & '禁用封陽君' pass immediately; 1-frame '火' (0.52) and '季' (0.55, 1st frame) are held
    ocr_opp_1, ocr_my_1, invoked_1 = scanner.scan_draft_rois(
        screen_color=dummy_frame,
        screen_gray=None,
        is_active_state=True,
        has_locked_opp_ban=False,
        in_battle_five_picks=False,
        now=10.0,
    )
    assert invoked_1 is True
    assert [r[1] for r in ocr_my_1] == ["不知火"]
    assert [r[1] for r in ocr_opp_1] == ["禁用封陽君"]

    snap1, _ = fsm.step(ocr_opp_1, ocr_my_1, repo.sorted_full_to_short, my_ban="禪", now=10.0)
    assert snap1.opp_ban == "封"

    # Frame 2 (even on a static dummy_frame, pending '季' streak bypasses motion-diff skip!):
    # Transient '火' (0.52) vanished and never leaked; persistent '季' (0.55) is confirmed on Frame 2!
    ocr_opp_2, ocr_my_2, invoked_2 = scanner.scan_draft_rois(
        screen_color=dummy_frame,
        screen_gray=None,
        is_active_state=True,
        has_locked_opp_ban=True,
        in_battle_five_picks=False,
        now=11.0,
    )
    assert invoked_2 is True
    assert [r[1] for r in ocr_my_2] == ["不知火"]
    assert [r[1] for r in ocr_opp_2] == ["季"]

    snap2, _ = fsm.step(ocr_opp_2, ocr_my_2, repo.sorted_full_to_short, my_ban="禪", now=11.0)
    assert snap2.opp_draft == ["季"]
    assert snap2.my_draft == ["離"]


def test_draft_ocr_adaptive_resolution_scaling_and_1080p_localized_flip_motion() -> None:
    """Verifies adaptive ROI height scaling across 540p/720p/1080p and localized Pick-5 motion sensitivity."""
    assert 0.40 <= DEFAULT_MIN_OCR_CONFIDENCE <= 0.45

    # 1. Shrunk 540p window (h_opp = 297 < 380) -> upscales to ~400px with INTER_LINEAR
    w540, h540, interp540 = compute_adaptive_opp_size(470, 297)
    assert h540 == 400 and w540 > 470 and interp540 == cv2.INTER_LINEAR

    # 2. Native 720p/800p window (h_opp = 396..440 in [380, 460]) -> 1:1 native pixels (no 1.30x blur!)
    w720, h720, _ = compute_adaptive_opp_size(627, 396)
    assert (w720, h720) == (627, 396)

    # 3. Enlarged 1080p window (h_opp = 594 > 460) -> downscales to 440px with INTER_AREA
    w1080, h1080, interp1080 = compute_adaptive_opp_size(940, 594)
    assert h1080 == 440 and w1080 < 940 and interp1080 == cv2.INTER_AREA

    # 4. At 1920x1080, a localized Pick-5 name flip at y=0.50*h (~2% of ROI area, mean diff < 2.0)
    #    MUST still trigger OCR immediately via the 98th-percentile peak diff gate AND pass at score=0.46!
    _, dict_map, multi_shorts, tags_db = get_public_demo_bundle()
    repo = ShikigamiRepository(tags_db=tags_db, full_to_short_map=dict_map, multi_char_shorts=multi_shorts)

    seen_shapes: list[tuple[int, int]] = []

    def fake_1080p_ocr(stitched: np.ndarray) -> tuple[list[Any], None]:
        seen_shapes.append((int(stitched.shape[0]), int(stitched.shape[1])))
        opp_x = float(stitched.shape[1] - 120)
        return ([([[opp_x, 360.0], [opp_x + 80, 360.0], [opp_x + 80, 390.0], [opp_x, 390.0]], "八岐大蛇", 0.46)], None)

    scanner = DraftOcrScanner(ocr_callable=fake_1080p_ocr, known_tokens=repo.known_ocr_tokens)
    base_1080p = np.full((1080, 1920, 3), 30, dtype=np.uint8)
    _, _, ran1 = scanner.scan_draft_rois(
        base_1080p, None, is_active_state=True, has_locked_opp_ban=True, in_battle_five_picks=False, now=1.0
    )
    expected_h = 440 + TOP_BAN_PAD_PX + 4
    assert ran1 is True and seen_shapes[-1][0] == expected_h

    # Flip Pick 5 label in a small localized patch at y = 530..570 (0.49..0.53 * 1080) only 0.4s later!
    flip_1080p = base_1080p.copy()
    flip_1080p[530:570, 1450:1620] = 210
    opp_res, _, ran2 = scanner.scan_draft_rois(
        flip_1080p, None, is_active_state=True, has_locked_opp_ban=True, in_battle_five_picks=False, now=1.4
    )
    assert ran2 is True
    assert [r[1] for r in opp_res] == ["八岐大蛇"]

    # 5. Post-5-Pick Extra-Ban ('加禁') window: stays at full dual-column resolution for 25s, then 640px settle mode
    _, _, ran_post_ban = scanner.scan_draft_rois(
        flip_1080p, None, is_active_state=True, has_locked_opp_ban=True, in_battle_five_picks=True, now=10.0
    )
    _, _, ran_post_ban_2 = scanner.scan_draft_rois(
        flip_1080p, None, is_active_state=True, has_locked_opp_ban=True, in_battle_five_picks=True, now=15.0
    )
    assert ran_post_ban is True and ran_post_ban_2 is True
    assert seen_shapes[-1][0] == expected_h and seen_shapes[-1][1] > 640

    # After 25s post-pick extra-ban window expires (now=40.0 -> 30s elapsed), switches to 640px settle ROI
    _, _, ran_settle = scanner.scan_draft_rois(
        flip_1080p, None, is_active_state=True, has_locked_opp_ban=True, in_battle_five_picks=True, now=40.0
    )
    assert ran_settle is True and seen_shapes[-1][1] == 640


def test_dark_roi_rescue_vertical_box_merging_and_flicker_resilient_temporal_vote() -> None:
    """Verifies 4-zone dark-frame CLAHE/Gamma rescue, vertical OCR merging, and 1-frame flicker resilience."""
    # 1. Severely dark shadowed draft ROI gets strong text contrast stretch; mid-dark gets Gamma lift; bright passes through
    dark_roi = np.full((240, 320, 3), 24, dtype=np.uint8)
    cv2.putText(dark_roi, "BAN", (40, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (72, 72, 72), 3)
    proc_dark, enhanced_dark = preprocess_draft_roi_for_ocr(dark_roi)
    assert enhanced_dark is True
    assert float(np.max(proc_dark)) - float(np.median(proc_dark)) > (
        float(np.max(dark_roi)) - float(np.median(dark_roi))
    ) * 2.5

    dim_roi = np.full((240, 320, 3), 65, dtype=np.uint8)
    cv2.putText(dim_roi, "PICK", (40, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (130, 130, 130), 3)
    proc_dim, enhanced_dim = preprocess_draft_roi_for_ocr(dim_roi)
    assert enhanced_dim is True
    assert float(np.mean(proc_dim)) > float(np.mean(dim_roi)) + 20.0

    bright_roi = np.full((240, 320, 3), 165, dtype=np.uint8)
    cv2.rectangle(bright_roi, (20, 20), (140, 140), (220, 220, 220), -1)
    _, enhanced_bright = preprocess_draft_roi_for_ocr(bright_roi)
    assert enhanced_bright is False

    # 2. Vertical box merging joins stacked single-character boxes without merging horizontal text
    stacked = [
        ([[50.0, 20.0], [74.0, 20.0], [74.0, 44.0], [50.0, 44.0]], "禪", 0.72),
        ([[51.0, 48.0], [73.0, 48.0], [73.0, 72.0], [51.0, 72.0]], "心", 0.74),
        ([[50.0, 76.0], [74.0, 76.0], [74.0, 100.0], [50.0, 100.0]], "雲", 0.70),
        ([[50.0, 104.0], [74.0, 104.0], [74.0, 128.0], [50.0, 128.0]], "外", 0.75),
        ([[51.0, 132.0], [75.0, 132.0], [75.0, 156.0], [51.0, 156.0]], "鏡", 0.73),
        ([[140.0, 30.0], [230.0, 30.0], [230.0, 58.0], [140.0, 58.0]], "不知火", 0.95),
    ]
    merged = merge_vertical_ocr_boxes(stacked)
    texts = [r[1] for r in merged]
    assert "禪心雲外鏡" in texts
    assert "不知火" in texts

    # 3. Sliding-window vote survives a 1-frame sparkle dropout within 3.0s window!
    _, dict_map, multi_shorts, tags_db = get_public_demo_bundle()
    repo = ShikigamiRepository(tags_db=tags_db, full_to_short_map=dict_map, multi_char_shorts=multi_shorts)
    step_idx = [0]

    def flicker_ocr(stitched: np.ndarray) -> tuple[list[Any], None]:
        step_idx[0] += 1
        opp_x = float(stitched.shape[1] - 120)
        if step_idx[0] in (1, 3):
            return ([([[opp_x, 80.0], [opp_x + 36, 80.0], [opp_x + 36, 112.0], [opp_x, 112.0]], "季", 0.36)], None)
        return ([], None)

    scanner = DraftOcrScanner(ocr_callable=flicker_ocr, known_tokens=repo.known_ocr_tokens)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    opp1, _, _ = scanner.scan_draft_rois(frame, None, True, False, False, now=10.0)
    assert opp1 == []  # 1st vote held
    opp2, _, _ = scanner.scan_draft_rois(frame, None, True, False, False, now=10.8)
    assert opp2 == []  # brief 1-frame dropout
    opp3, _, _ = scanner.scan_draft_rois(frame, None, True, False, False, now=11.6)
    assert [r[1] for r in opp3] == ["季"]  # 2nd vote within 3.0s confirms cleanly!


def test_unified_ban_semantic_split_wide_ally_pick_and_low_conf_fuzzy_rescue() -> None:
    """Verifies unified upper-frame Ban semantic split, elimination of the 0.26..0.44 ally blind zone,
    world-chat marquee filtering, merged-first vertical ordering, and 0.28..0.42 fuzzy rescue."""
    _, dict_map, multi_shorts, tags_db = get_public_demo_bundle()
    repo = ShikigamiRepository(tags_db=tags_db, full_to_short_map=dict_map, multi_char_shorts=multi_shorts)

    # 1. merge_vertical_ocr_boxes places assembled full vertical name BEFORE raw sub-fragments
    split_vert = [
        ([[60.0, 20.0], [92.0, 20.0], [92.0, 48.0], [60.0, 48.0]], "大夜摩", 0.60),
        ([[60.0, 52.0], [92.0, 52.0], [92.0, 82.0], [60.0, 82.0]], "天閻魔", 0.62),
    ]
    merged_vert = merge_vertical_ocr_boxes(split_vert)
    assert merged_vert[0][1] == "大夜摩天閻魔"

    # 2. Ban Phase: semantic cues isolate '我方禁選'+'不知火' on the left from '敵方禁選'+split '封陽君' on the right
    phase_idx = [0]

    def fake_unified_ocr(img: np.ndarray) -> tuple[list[Any], None]:
        phase_idx[0] += 1
        ih, iw = img.shape[:2]
        if phase_idx[0] == 1:
            return (
                [
                    ([[iw * 0.14, ih * 0.20], [iw * 0.24, ih * 0.20], [iw * 0.24, ih * 0.28], [iw * 0.14, ih * 0.28]], "我方禁選", 0.92),
                    ([[iw * 0.15, ih * 0.32], [iw * 0.24, ih * 0.32], [iw * 0.24, ih * 0.42], [iw * 0.15, ih * 0.42]], "不知火", 0.94),
                    ([[iw * 0.54, ih * 0.20], [iw * 0.64, ih * 0.20], [iw * 0.64, ih * 0.28], [iw * 0.54, ih * 0.28]], "敵方禁選", 0.95),
                    ([[iw * 0.56, ih * 0.32], [iw * 0.59, ih * 0.32], [iw * 0.59, ih * 0.38], [iw * 0.56, ih * 0.38]], "封", 0.55),
                    ([[iw * 0.56, ih * 0.40], [iw * 0.59, ih * 0.40], [iw * 0.59, ih * 0.46], [iw * 0.56, ih * 0.46]], "陽君", 0.58),
                ],
                None,
            )
        # Pick Phase (Frames 2 & 3):
        # - Top world-chat marquee at y=0.02*h ('鴻運當頭抽中八岐大蛇') MUST be ignored
        # - Ally pick at cx=0.35*w (previously inside 0.26..0.44 blind zone!) MUST be captured
        # - Enemy stylized 1-char typo '大夜摩天間魔' @ 0.34 MUST be rescued on Frame 2 via 3.0s fuzzy vote
        return (
            [
                ([[iw * 0.58, 12.0], [iw * 0.80, 12.0], [iw * 0.80, 22.0], [iw * 0.58, 22.0]], "鴻運當頭抽中八岐大蛇", 0.95),
                ([[iw * 0.32, ih * 0.45], [iw * 0.38, ih * 0.45], [iw * 0.38, ih * 0.55], [iw * 0.32, ih * 0.55]], "須佐之男", 0.91),
                ([[iw * 0.68, ih * 0.45], [iw * 0.78, ih * 0.45], [iw * 0.78, ih * 0.55], [iw * 0.68, ih * 0.55]], "大夜摩天間魔", 0.34),
            ],
            None,
        )

    scanner = DraftOcrScanner(ocr_callable=fake_unified_ocr, known_tokens=repo.known_ocr_tokens)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    ban_opp, ban_my, _ = scanner.scan_draft_rois(frame, None, True, False, False, now=1.0)
    assert "封陽君" in [r[1] for r in ban_opp]
    assert "不知火" not in [r[1] for r in ban_opp]
    assert "不知火" in [r[1] for r in ban_my]

    # Pick Frame 1: wide ally pick captured immediately; world-chat marquee filtered; 0.34 fuzzy enemy held (1/2)
    pick_opp_1, pick_my_1, _ = scanner.scan_draft_rois(frame, None, True, True, False, now=2.0)
    assert "須佐之男" in [r[1] for r in pick_my_1]
    assert all("八岐大蛇" not in str(r[1]) for r in pick_opp_1)
    assert pick_opp_1 == []

    # Pick Frame 2: pending fuzzy enemy vote bypasses static gate and confirms on 2nd scan!
    pick_opp_2, pick_my_2, _ = scanner.scan_draft_rois(frame, None, True, True, False, now=2.8)
    assert "須佐之男" in [r[1] for r in pick_my_2]
    assert [r[1] for r in pick_opp_2] == ["大夜摩天間魔"]


def test_p0_settlement_vote_window_and_turn_detector_cross_match_reset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BUG-P0-4 & BUG-P0-6: Low-confidence settlement '勝利' confirms across a 4.5s battle poll,
    and TurnDetector.reset_cache() clears is_turn_confirmed across match transitions."""
    _, dict_map, multi_shorts, tags_db = get_public_demo_bundle()
    repo = ShikigamiRepository(tags_db=tags_db, full_to_short_map=dict_map, multi_char_shorts=multi_shorts)
    settle_idx = [0]

    def _settle_ocr(img: np.ndarray) -> tuple[list[Any], None]:
        settle_idx[0] += 1
        h_i, w_i = img.shape[:2]
        return ([([[w_i * 0.4, h_i * 0.4], [w_i * 0.6, h_i * 0.4], [w_i * 0.6, h_i * 0.6], [w_i * 0.4, h_i * 0.6]], "勝利", 0.34)], None)

    scanner = DraftOcrScanner(ocr_callable=_settle_ocr, known_tokens=repo.known_ocr_tokens)
    static_frame = np.full((720, 1280, 3), 40, dtype=np.uint8)
    # Prime the 25s post-pick window at t=10.0, then verify settlement polling at t=50.0 and t=54.5
    scanner.scan_draft_rois(static_frame, None, True, True, True, now=10.0)
    opp_1, _, ran_1 = scanner.scan_draft_rois(static_frame, None, True, True, True, now=50.0)
    assert ran_1 is True and opp_1 == []
    assert scanner.has_pending_verifications is True

    # 4.5s later (standard in-battle poll gap > old 3.0s cutoff): confirms cleanly!
    opp_2, _, ran_2 = scanner.scan_draft_rois(static_frame, None, True, True, True, now=54.5)
    assert ran_2 is True
    assert [r[1] for r in opp_2] == ["勝利"]

    # TurnDetector.reset_cache() MUST clear is_turn_confirmed even if called during active turn
    td = TurnDetector()
    sim_clock = [600.0]
    monkeypatch.setattr(turn_mod.time, "time", lambda: sim_clock[0])
    active_f = _render_synthetic_combat_frame(td, {"slot_2": True, "slot_3": True, "slot_4": True})
    td.is_my_turn(active_f, frame_seq=1)
    sim_clock[0] = 600.20
    assert td.is_my_turn(active_f, frame_seq=2) is True
    td.reset_cache()
    assert td.is_turn_confirmed is False
    blank_f = np.zeros((720, 1280, 3), dtype=np.uint8)
    sim_clock[0] = 600.25
    assert td.is_my_turn(blank_f, frame_seq=3) is False


def test_p1_turn_grace_skill_retention_world_marquee_and_centered_settlement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DRIFT-P1-1, BUG-P1-5, BUG-P1-7: DEACTIVATION_GRACE keeps last confirmed skills during 1-frame
    VFX flicker, left-quarter slot_1 change wakes static diff cache, centered '勝利' is captured
    without 0.44x bisection, and world-chat marquee stays filtered even when ally picks < 5."""
    td = TurnDetector()
    sim_clock = [700.0]
    monkeypatch.setattr(turn_mod.time, "time", lambda: sim_clock[0])

    frame_3 = _render_synthetic_combat_frame(td, {"slot_2": True, "slot_3": False, "slot_4": True})
    assert td.is_my_turn(frame_3, frame_seq=1) is False
    sim_clock[0] = 700.18
    assert td.is_my_turn(frame_3, frame_seq=2) is True
    assert td.detect_available_skills(frame_3, frame_seq=2) == {
        "s1": True,
        "s2": False,
        "s3": True,
        "s4": False,
    }

    # Single-frame VFX flash during DEACTIVATION_GRACE (< 0.15s) keeps is_turn_confirmed=True AND skill states!
    flash = np.full((FRAME_H, FRAME_W, 3), (235, 245, 255), dtype=np.uint8)
    sim_clock[0] = 700.24
    assert td.is_my_turn(flash, frame_seq=3) is True
    assert td.detect_available_skills(flash, frame_seq=3) == {
        "s1": True,
        "s2": False,
        "s3": True,
        "s4": False,
    }

    # Centered settlement banner (x=0.35w..0.42w) + world-chat marquee in post-5-pick when ally < 5
    _, dict_map, multi_shorts, tags_db = get_public_demo_bundle()
    repo = ShikigamiRepository(tags_db=tags_db, full_to_short_map=dict_map, multi_char_shorts=multi_shorts)
    captured_rois: list[tuple[int, int]] = []

    def _roi_probe_ocr(img: np.ndarray) -> tuple[list[Any], None]:
        ih, iw = img.shape[:2]
        captured_rois.append((iw, ih))
        return (
            [
                ([[iw * 0.15, 10.0], [iw * 0.35, 10.0], [iw * 0.35, 22.0], [iw * 0.15, 22.0]], "鴻運當頭抽中八岐大蛇", 0.95),
                ([[iw * 0.30, ih * 0.4], [iw * 0.45, ih * 0.4], [iw * 0.45, ih * 0.6], [iw * 0.30, ih * 0.6]], "勝利", 0.95),
            ],
            None,
        )

    scanner = DraftOcrScanner(ocr_callable=_roi_probe_ocr, known_tokens=repo.known_ocr_tokens)
    full_1080 = np.full((1080, 1920, 3), 30, dtype=np.uint8)
    # Post-5-pick window active with ally_picks_complete=False -> marquee MUST NOT leak into ocr_my!
    _, post_my, _ = scanner.scan_draft_rois(
        full_1080, None, True, True, True, now=10.0, ally_picks_complete=False
    )
    assert post_my == []

    # Settle ROI captures width starting from 0.22w..0.99w (= 1478px before 640px downscale -> > 0.75 * 1920)
    # Test directly that x=0.35w is inside the settle ROI by checking a pixel diff only at x=0.30w wakes it!
    scanner.scan_draft_rois(full_1080, None, True, True, True, now=40.0)
    center_banner_change = full_1080.copy()
    center_banner_change[120:260, int(1920 * 0.28) : int(1920 * 0.42)] = 230
    ocr_settle, _, ran_settle = scanner.scan_draft_rois(
        center_banner_change, None, True, True, True, now=41.0
    )
    assert ran_settle is True
    assert any(r[1] == "勝利" for r in ocr_settle)


def test_draft_ocr_warmup_and_stutter_expanded_vote_window() -> None:
    """Verifies `DraftOcrScanner.warmup()` runs cleanly without dirtying vote/motion caches,
    and lag-resilient voting confirms a pending Pick 3 token across a 3.6s first-match stutter."""
    _, dict_map, multi_shorts, tags_db = get_public_demo_bundle()
    repo = ShikigamiRepository(tags_db=tags_db, full_to_short_map=dict_map, multi_char_shorts=multi_shorts)
    seen_shapes: list[tuple[int, int]] = []

    def _spy_ocr(img: np.ndarray) -> tuple[list[Any], None]:
        ih, iw = img.shape[:2]
        seen_shapes.append((iw, ih))
        if (iw, ih) == (960, 416):
            return ([], None)
        return (
            [
                ([[iw * 0.65, ih * 0.4], [iw * 0.78, ih * 0.4], [iw * 0.78, ih * 0.55], [iw * 0.65, ih * 0.55]], "須佐之男", 0.34),
            ],
            None,
        )

    scanner = DraftOcrScanner(ocr_callable=_spy_ocr, known_tokens=repo.known_ocr_tokens)
    assert scanner.warmup() is True
    assert scanner.warmup() is True  # Idempotent second call
    assert seen_shapes == [(960, 416)]
    assert scanner.prev_opp_small_blur is None
    assert scanner.last_ocr_time == 0.0
    assert scanner._token_votes == {}

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    opp1, _, _ = scanner.scan_draft_rois(frame, None, True, True, False, now=10.0)
    assert opp1 == []  # 0.34 held (1/2)

    # Simulate a 3.6s stutter (> base 3.0s vote window): gap-expanded vote window MUST rescue Pick 3!
    opp2, _, _ = scanner.scan_draft_rois(frame, None, True, True, False, now=13.6)
    assert [r[1] for r in opp2] == ["須佐之男"]

