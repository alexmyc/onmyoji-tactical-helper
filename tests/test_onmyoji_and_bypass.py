"""Tests for Yellow Mode HUD spec, Onmyoji Spatial Add-On, 6th-Unit Identification,
6-Protagonist Decision Rules, and Red Mode Manual->Auto->Manual Auto-Bypass Recovery.
"""

from __future__ import annotations

import sys
import time
from typing import Any

import cv2
import numpy as np
import pytest

from onmyoji_helper.decision.battle_context import BattleContextBuilder
from onmyoji_helper.decision.target_selector import TargetSelector
from onmyoji_helper.domain.models import (
    DEFAULT_ONMYOJI_NAME,
    ONMYOJI_SLOT,
    AutoModeState,
    CropOffset,
    OperatingMode,
)
from onmyoji_helper.domain.public_demo_data import get_public_demo_bundle
from onmyoji_helper.domain.shikigami_repository import ShikigamiRepository
from onmyoji_helper.vision.action_bar_detector import ActionBarDetector
from onmyoji_helper.vision.auto_mode_detector import AutoModeButtonDetector
from onmyoji_helper.vision.onmyoji_skill_badge import (
    OnmyojiSkillBadgeDetector,
    build_onmyoji_skill_profile,
    normalize_skill_badge,
)
from onmyoji_helper.vision.onmyoji_spatial_addon import (
    estimate_onmyoji_positions,
    separate_backrow_onmyoji_boxes,
)
from onmyoji_helper.vision.spatial_tracker import StateParser


def _paint_textured_unit(
    canvas: np.ndarray, x: int, y: int, w: int, h: int, pattern_id: int
) -> None:
    """Renders high-contrast textured avatar tiles with unique inner colors and shapes."""
    palettes = [
        ((240, 80, 40), (30, 30, 60)),
        ((40, 220, 90), (20, 50, 25)),
        ((60, 125, 245), (50, 25, 20)),
        ((245, 220, 40), (35, 35, 20)),
        ((235, 65, 210), (45, 20, 45)),
        ((240, 245, 250), (25, 95, 195)),  # Pattern 5: distinct Onmyoji avatar
    ]
    fg, bg = palettes[pattern_id % len(palettes)]
    tile = np.full((h, w, 3), bg, dtype=np.uint8)
    cx, cy = w // 2, h // 2
    if pattern_id == 0:
        cv2.circle(tile, (cx, cy), min(w, h) // 3, fg, -1)
    elif pattern_id == 1:
        cv2.rectangle(tile, (10, 10), (w - 10, h - 10), fg, 5)
    elif pattern_id == 2:
        pts = np.array([[cx, 6], [6, h - 6], [w - 6, h - 6]], dtype=np.int32)
        cv2.fillPoly(tile, [pts], fg)
    elif pattern_id == 3:
        cv2.line(tile, (0, cy), (w, cy), fg, 6)
        cv2.line(tile, (cx, 0), (cx, h), (255, 110, 40), 6)
    elif pattern_id == 4:
        for step in range(4, w, 10):
            cv2.line(tile, (step, 0), (step, h), fg, 3)
    else:
        cv2.circle(tile, (cx, cy), min(w, h) // 3, fg, 3)
        cv2.line(tile, (12, 12), (w - 12, h - 12), (40, 180, 250), 5)
        cv2.line(tile, (w - 12, 12), (12, h - 12), (40, 180, 250), 5)
    canvas[y : y + h, x : x + w] = tile


# ---------------------------------------------------------------------------
# 1. Non-Destructive Onmyoji Spatial Add-On Tests
# ---------------------------------------------------------------------------


def test_onmyoji_spatial_addon_separates_backrow_and_infers_u_arc_positions() -> None:
    w, h = 1012, 472
    # Empirical U-arc 5v5 front-row positions (matching YouTube measurements)
    opp_front = [
        {"cls": 0, "cx": w * 0.341, "cy": h * 0.240},  # Slot 5
        {"cls": 0, "cx": w * 0.433, "cy": h * 0.285},  # Slot 3
        {"cls": 0, "cx": w * 0.523, "cy": h * 0.344},  # Slot 2 (lowest enemy Y)
        {"cls": 0, "cx": w * 0.612, "cy": h * 0.322},  # Slot 1
        {"cls": 0, "cx": w * 0.706, "cy": h * 0.263},  # Slot 4
    ]
    ally_front = [
        {"cls": 1, "cx": w * 0.236, "cy": h * 0.696},  # Slot 4
        {"cls": 1, "cx": w * 0.383, "cy": h * 0.655},  # Slot 1
        {"cls": 1, "cx": w * 0.518, "cy": h * 0.591},  # Slot 2 (highest ally Y)
        {"cls": 1, "cx": w * 0.648, "cy": h * 0.653},  # Slot 3
        {"cls": 1, "cx": w * 0.777, "cy": h * 0.700},  # Slot 5
    ]

    # Case A: Clean 5v5 -> ZERO boxes stripped; Onmyoji coordinates inferred accurately from U-arc
    boxes_clean = opp_front + ally_front
    filtered_clean, d_ally, d_opp = separate_backrow_onmyoji_boxes(boxes_clean, w, h)
    assert len(filtered_clean) == 10
    assert d_ally is None and d_opp is None

    parser = StateParser()
    my_draft = ["葛", "帝", "骷", "閻", "連"]
    opp_draft = ["玲", "SP桃", "葛", "酒吞", "季"]
    my_s, opp_s = parser.parse_frame(my_draft, opp_draft, filtered_clean, w, h, now=1.0)
    est = estimate_onmyoji_positions(my_s, opp_s, w, h)
    assert est.ally_source == "inferred" and est.opp_source == "inferred"
    assert est.ally_pos is not None and est.opp_pos is not None
    # Ally Onmyoji horizontally between Slot 1 & Slot 3 and strictly behind (below) Slot 2
    assert (w * 0.48) <= est.ally_pos[0] <= (w * 0.55)
    assert est.ally_pos[1] > my_s["Slot 2"]["pos"][1]
    # Enemy Onmyoji horizontally between Slot 3 & Slot 1 and strictly behind (above) Enemy Slot 2
    assert (w * 0.49) <= est.opp_pos[0] <= (w * 0.55)
    assert est.opp_pos[1] < opp_s["Slot 2"]["pos"][1]

    # Case B: Both back-row Onmyoji detected alongside all 10 front units (12 boxes)
    ally_back = {"cls": 1, "cx": w * 0.494, "cy": h * 0.785}
    opp_back = {"cls": 0, "cx": w * 0.520, "cy": h * 0.165}
    filtered_12, d_ally_12, d_opp_12 = separate_backrow_onmyoji_boxes(
        opp_front + ally_front + [ally_back, opp_back], w, h
    )
    assert len(filtered_12) == 10
    assert d_ally_12 is not None and abs(float(d_ally_12["cy"]) - h * 0.785) < 1.0
    assert d_opp_12 is not None and abs(float(d_opp_12["cy"]) - h * 0.165) < 1.0

    # Case C: Exact YouTube `turn_kagura` occluded frame: Slot 4 + Slot 5 + back-row Kagura (0.519, 0.717)
    kagura_occl_allies = [
        {"cls": 1, "cx": w * 0.306, "cy": h * 0.610},  # Slot 4
        {"cls": 1, "cx": w * 0.519, "cy": h * 0.717},  # Back-row Kagura stealing center X
        {"cls": 1, "cx": w * 0.732, "cy": h * 0.627},  # Slot 5
    ]
    filtered_kag, d_kag, _ = separate_backrow_onmyoji_boxes(opp_front + kagura_occl_allies, w, h)
    remaining_allies = [b for b in filtered_kag if b["cls"] == 1]
    assert d_kag is not None and abs(float(d_kag["cx"]) - w * 0.519) < 1.0
    assert len(remaining_allies) == 2
    assert {round(float(b["cx"]) / w, 3) for b in remaining_allies} == {0.306, 0.732}

    # Case D: Late-game <=2 survivors with locked Slot 2 depth ref -> lone back-row Onmyoji still stripped!
    lone_survivors = [
        {"cls": 1, "cx": w * 0.236, "cy": h * 0.696},  # Slot 4
        {"cls": 1, "cx": w * 0.505, "cy": h * 0.785},  # Lone ally Onmyoji (no right neighbor!)
    ]
    filtered_late, d_late, _ = separate_backrow_onmyoji_boxes(
        opp_front[:2] + lone_survivors,
        w,
        h,
        ally_slot2_ref=(w * 0.518, h * 0.591),
    )
    assert d_late is not None and abs(float(d_late["cx"]) - w * 0.505) < 1.0
    assert len([b for b in filtered_late if b["cls"] == 1]) == 1


# ---------------------------------------------------------------------------
# 2. Skin-Proof ActionBar 6th-Unit Learning & Inner-Circle + HSV Veto Tests
# ---------------------------------------------------------------------------


def test_action_bar_inner_circle_veto_and_skin_proof_6th_unit_learning() -> None:
    detector = ActionBarDetector()
    w, h = 1280, 720
    picks = ["離", "封", "葛", "百羽", "連"]

    prep_frame = np.full((h, w, 3), 20, dtype=np.uint8)
    box_w, box_h = int(w * detector.pw), int(h * detector.ph)
    y_top, gap = int(h * detector.py), int(w * detector.pgap)
    for i in range(5):
        _paint_textured_unit(prep_frame, int(w * detector.px) + i * gap, y_top, box_w, box_h, i)
    assert detector.capture_prep_templates(prep_frame, our_picks=picks, lock_on_success=True) is True

    # Construct an Onmyoji turn frame with the completely distinct 6th portrait (pattern_id=5)
    onmyoji_frame = np.full((h, w, 3), 20, dtype=np.uint8)
    rx, ry = int(w * detector.rx), int(h * detector.ry)
    rw, rh = int(w * detector.rw), int(h * detector.rh)
    _paint_textured_unit(onmyoji_frame, rx, ry, rw, rh, 5)

    # Without allow_onmyoji_learning: must reject all 5 shikigami templates
    slot0, name0, _ = detector.identify_active_turn(onmyoji_frame, allow_onmyoji_learning=False)
    assert slot0 is None and name0 == "未知"

    # With allow_onmyoji_learning=True: Frame 1 builds streak=1 (still None), Frame 2 locks Onmyoji!
    slot1, _, _ = detector.identify_active_turn(onmyoji_frame, allow_onmyoji_learning=True)
    assert slot1 is None and detector.onmyoji_template is None

    slot2, name2, score2 = detector.identify_active_turn(onmyoji_frame, allow_onmyoji_learning=True)
    assert slot2 == ONMYOJI_SLOT and name2 == DEFAULT_ONMYOJI_NAME and score2 >= 0.99
    assert detector.onmyoji_template is not None

    # Subsequent turn with a slightly shifted/noisy frame of the same Onmyoji matches immediately!
    noisy_onm = np.clip(onmyoji_frame.astype(np.int16) + 5, 0, 255).astype(np.uint8)
    slot3, name3, score3 = detector.identify_active_turn(noisy_onm, allow_onmyoji_learning=True)
    assert slot3 == ONMYOJI_SLOT and name3 == DEFAULT_ONMYOJI_NAME and score3 >= 0.62

    # Reset clears 6th-unit template cleanly
    detector.reset()
    assert detector.onmyoji_template is None


# ---------------------------------------------------------------------------
# 3. Skin-Proof Skill Badges + All 6 Onmyoji Protagonists Decision Tests
# ---------------------------------------------------------------------------


def test_onmyoji_skill_badge_normalization_and_six_protagonists_camp_safety() -> None:
    assert normalize_skill_badge("楊害") == "傷害"
    assert normalize_skill_badge("推修") == "推條"
    assert normalize_skill_badge("回今") == "回合"
    assert normalize_skill_badge("空制C") == "控制"
    assert normalize_skill_badge("减益") == "減益"

    _, dict_map, multi_shorts, tags_db = get_public_demo_bundle()
    repo = ShikigamiRepository(tags_db=tags_db, full_to_short_map=dict_map, multi_char_shorts=multi_shorts)
    builder = BattleContextBuilder(repo=repo)
    selector = TargetSelector(repo=repo)

    my_status = {
        "Slot 1": {"name": "追月", "alive": True, "pos": (300, 500)},
        "Slot 2": {"name": "SP06", "alive": True, "pos": (520, 480)},  # priority=1 輸出
    }
    opp_status = {
        "Slot 1": {"name": "連", "alive": True, "pos": (720, 240)},    # priority=3 輔助
        "Slot 2": {"name": "閻", "alive": True, "pos": (520, 260)},    # priority=1 控制
    }
    avail = {"s1": True, "s2": True, "s3": True, "s4": False}

    # Test all 6 protagonists (including swapped S2/S3 slots!)
    cases = [
        # 神樂 with 疾風 ('回合') equipped in S3 (as seen on YouTube) -> Ally Core SP06 (Slot 2)
        ({"S1": "傷害", "S2": "減益", "S3": "回合"}, "神樂", "S3", False, "Slot 2"),
        # 神樂 with 疾風 ('回合') swapped to S2 -> S2 beats S3 '減益'!
        ({"S1": "傷害", "S2": "回合", "S3": "減益"}, "神樂", "S2", False, "Slot 2"),
        # 晴明 ('護盾' in S2, '傷害' in S3) -> Ally AoE S2!
        ({"S1": "傷害", "S2": "護盾", "S3": "傷害"}, "晴明", "S2", False, None),
        # 藤原道長 ('推條' in S3) -> Enemy Core Control 閻 (Slot 2)!
        ({"S1": "傷害", "S2": "傷害", "S3": "推條"}, "藤原道長", "S3", True, "Slot 2"),
        # 八百比丘尼 ('控制' 敵方全體 AoE + '保護') -> Enemy AoE S2 beats S3!
        ({"S1": "控制", "S2": "控制", "S3": "保護"}, "八百比丘尼", "S2", True, None),
        # 源賴光 (triple '傷害') -> Enemy DPS/Control 閻 (Slot 2)!
        ({"S1": "傷害", "S2": "傷害", "S3": "傷害"}, "源賴光", "S3", True, "Slot 2"),
        # 源博雅 ('召喚' + '增益') -> Ally S3 (增益 rank 3 < 召喚 rank 4)!
        ({"S1": "傷害", "S2": "召喚", "S3": "增益"}, "源博雅", "S3", False, None),
        # Unreadable/empty badges -> Safe S1 enemy single-target fallback!
        ({}, DEFAULT_ONMYOJI_NAME, "S1", True, "Slot 2"),
    ]
    for badges, exp_name, exp_skill, exp_enemy, exp_slot in cases:
        prof = build_onmyoji_skill_profile(badges)
        assert prof.inferred_onmyoji == exp_name
        res = selector.select_target(
            active_shiki_name=prof.inferred_onmyoji,
            active_slot=ONMYOJI_SLOT,
            skill_states=avail,
            my_status=my_status,
            opp_status=opp_status,
            tags_db=repo,
            is_my_turn=True,
            override_skill_details=prof.skill_details,
            override_suggested_skill=prof.suggested_skill,
        )
        assert res["chosen_skill"] == exp_skill
        assert res["target_is_enemy"] is exp_enemy
        if exp_slot is not None:
            assert res["target_slot"] == exp_slot

    # Verify horizontal strip OCR mapping & BattleContextBuilder payload formatting
    fake_frame = np.full((720, 1280, 3), 80, dtype=np.uint8)
    fake_frame[560:650, 920:1270] = np.random.default_rng(7).integers(
        20, 220, size=(90, 350, 3), dtype=np.uint8
    )

    def _mock_ocr(img: np.ndarray) -> tuple[list[Any], None]:
        ih, iw = img.shape[:2]
        return [
            ([[iw * 0.25, 10], [iw * 0.35, 10], [iw * 0.35, 40], [iw * 0.25, 40]], "傷害", 0.90),
            ([[iw * 0.50, 10], [iw * 0.60, 10], [iw * 0.60, 40], [iw * 0.50, 40]], "减益", 0.92),
            ([[iw * 0.80, 10], [iw * 0.90, 10], [iw * 0.90, 40], [iw * 0.80, 40]], "回今", 0.88),
        ], None

    detector = OnmyojiSkillBadgeDetector(ocr_fn=_mock_ocr)
    det_prof = detector.detect_profile(fake_frame)
    assert det_prof.inferred_onmyoji == "神樂"
    assert det_prof.badges == {"S1": "傷害", "S2": "減益", "S3": "回合"}
    payload = builder.build_payload(
        my_status=my_status,
        opp_status=opp_status,
        is_my_turn=True,
        skill_states=avail,
        active_slot=ONMYOJI_SLOT,
        active_shiki_name=det_prof.inferred_onmyoji,
        override_skill_details=det_prof.skill_details,
        override_suggested_skill=det_prof.suggested_skill,
    )
    assert payload["chosen_skill"] == "S3"
    assert payload["target_is_enemy"] is False
    assert payload["recommended_target_slot"] == "Slot 2"
    assert "我方 [陰陽師] 神樂 回合！" in payload["fallback_advice"]


# ---------------------------------------------------------------------------
# 4. AutoModeButtonDetector Tests
# ---------------------------------------------------------------------------


def test_auto_mode_button_detector_classifies_manual_auto_hidden_and_auto_bar() -> None:
    w, h = 1280, 720
    # Flat blank frame -> fast HIDDEN without invoking OCR
    ocr_calls = [0]

    def _counting_ocr(_img: np.ndarray) -> tuple[list[Any], None]:
        ocr_calls[0] += 1
        return [], None

    det_blank = AutoModeButtonDetector(ocr_fn=_counting_ocr).detect(
        np.full((h, w, 3), 25, dtype=np.uint8)
    )
    assert det_blank.state == AutoModeState.HIDDEN
    assert ocr_calls[0] == 0

    # Non-flat combat frame supporting bottom-left MANUAL, bottom-left AUTO, and VFX-occluded + 妖术 bar
    textured = np.full((h, w, 3), 30, dtype=np.uint8)
    rng = np.random.default_rng(11)
    textured[int(h * 0.78) :, : int(w * 0.18)] = rng.integers(30, 190, size=(h - int(h * 0.78), int(w * 0.18), 3), dtype=np.uint8)
    textured[int(h * 0.925) :, int(w * 0.50) :] = rng.integers(30, 190, size=(h - int(h * 0.925), w - int(w * 0.50), 3), dtype=np.uint8)

    # Mode 1: 16:9 MANUAL
    def _ocr_manual(img: np.ndarray) -> tuple[list[Any], None]:
        ih, iw = img.shape[:2]
        return [([[iw * 0.20, ih * 0.55], [iw * 0.34, ih * 0.55], [iw * 0.34, ih * 0.75], [iw * 0.20, ih * 0.75]], "手動", 0.98)], None

    am = AutoModeButtonDetector(ocr_fn=_ocr_manual)
    res_m = am.detect(textured, check_auto_bar=True)
    assert res_m.state == AutoModeState.MANUAL
    assert res_m.button_center_norm is not None
    assert abs(res_m.button_center_norm[0] - (0.18 * 0.27)) <= 0.01

    # Mode 1b: 16:9 Global/English 6-char 'Manual'
    def _ocr_manual_en(img: np.ndarray) -> tuple[list[Any], None]:
        ih, iw = img.shape[:2]
        return [([[iw * 0.20, ih * 0.55], [iw * 0.34, ih * 0.55], [iw * 0.34, ih * 0.75], [iw * 0.20, ih * 0.75]], "Manual", 0.96)], None

    am._ocr_fn = _ocr_manual_en
    res_m_en = am.detect(textured, check_auto_bar=True)
    assert res_m_en.state == AutoModeState.MANUAL

    # Mode 2: VFX covers bottom-left button (0 hits), while bottom-right shows 6x 妖术 -> MUST force AUTO!
    call_seq = [0]

    def _ocr_bar_override(img: np.ndarray) -> tuple[list[Any], None]:
        call_seq[0] += 1
        if call_seq[0] == 1:
            return [], None  # Bottom-left occluded by VFX
        return [
            ([[20, 10], [60, 10], [60, 30], [20, 30]], "妖术", 0.95),
            ([[120, 10], [160, 10], [160, 30], [120, 30]], "妖术", 0.95),
        ], None

    am._ocr_fn = _ocr_bar_override
    res_auto = am.detect(textured, check_auto_bar=True)
    assert res_auto.state == AutoModeState.AUTO
    assert res_auto.has_auto_bar is True
    assert res_auto.button_center_norm is not None  # Reuses last known bottom-left coord!


# ---------------------------------------------------------------------------
# 5. Coordinator Win32 Tests: Yellow 0-HUD, Red Auto-Bypass Recovery & Safety Cap
# ---------------------------------------------------------------------------


@pytest.mark.skipif(sys.platform != "win32", reason="Coordinator tests require Win32")
def test_yellow_zero_overlay_red_onmyoji_turn_and_manual_auto_manual_bypass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("win32gui")
    import onmyoji_helper.app.battle_coordinator as coord_mod
    from onmyoji_helper.app.battle_coordinator import AITacticalManager
    from onmyoji_helper.app.mode_controller import ModeController
    from onmyoji_helper.automation.battle_executor import AutoBattleExecutor

    _, dict_map, multi_shorts, tags_db = get_public_demo_bundle()
    repo = ShikigamiRepository(tags_db=tags_db, full_to_short_map=dict_map, multi_char_shorts=multi_shorts)
    mgr = AITacticalManager(repository=repo)
    monkeypatch.setattr(mgr.models, "warmup_in_background", lambda: None)

    # 1. Yellow Mode MUST keep show_overlay == False & destroy overlay when downgraded from Red -> Yellow
    class _SyncRoot:
        def after(self, _ms: int, fn: Any, *args: Any) -> str:
            fn(*args)
            return "ok"

    class _OverlaySpy:
        def __init__(self) -> None:
            self.closed = False

        def winfo_exists(self) -> bool:
            return not self.closed

        def close(self) -> None:
            self.closed = True

    class _AdviceSpy:
        def __init__(self) -> None:
            self.exists = True

        def winfo_exists(self) -> bool:
            return self.exists

        def update_advice(self, _txt: str) -> None:
            pass

    mgr.root_window = _SyncRoot()  # type: ignore[assignment]
    ai_spy = _AdviceSpy()
    ov_spy = _OverlaySpy()
    mgr.presenter.ai_ui = ai_spy  # type: ignore[assignment]
    mgr.presenter.overlay_ui = ov_spy  # type: ignore[assignment]

    mgr.enable_mode(OperatingMode.YELLOW.value, has_locked_draft=True)
    assert mgr.show_overlay is False and mgr.auto_battle_enabled is False
    assert ov_spy.closed is True and mgr.presenter.overlay_ui is None
    assert ai_spy.exists is True and mgr.presenter.ai_ui is ai_spy

    mgr.enable_mode(OperatingMode.RED.value, has_locked_draft=False)
    assert mgr.show_overlay is True and mgr.auto_battle_enabled is True
    mgr.disable_auto_battle("test")
    assert mgr.show_overlay is False and mgr.auto_battle_enabled is False

    # 2. Full E2E test of Manual->Auto->Manual Stall Bypass inside AITacticalManager._dispatch_reasoning_and_auto_execution
    mgr2 = AITacticalManager(repository=repo)
    monkeypatch.setattr(mgr2.models, "warmup_in_background", lambda: None)
    mgr2.POLL_MY_TURN = 0.01
    mgr2.BYPASS_MIN_DWELL_SEC = 0.04
    mgr2.BYPASS_MAX_DWELL_SEC = 0.30
    mgr2.BYPASS_CLICK_COOLDOWN_SEC = 0.02

    clicks: list[tuple[str, int, int]] = []
    mgr2.auto_executor = AutoBattleExecutor(
        min_turn_cooldown=0.01,
        retry_cooldown_range=(0.01, 0.015),
        reaction_delay_range=(0.0, 0.001),
        inter_click_delay_range=(0.0, 0.001),
        target_jitter_px=0.0,
        skill_jitter_px=0.0,
        input_backend=lambda act, x, y: (clicks.append((act, x, y)) or True),
        foreground_checker=lambda _h: True,
        client_to_screen_fn=lambda _h, ix, iy, iw, ih: (ix, iy, (0, 0, iw, ih)),
        key_checker=lambda _vk: False,
        uipi_checker=lambda _h: False,
    )
    monkeypatch.setattr(mgr2.models, "has_active_gpu_llm", lambda: False)
    monkeypatch.setattr(mgr2.models, "run_llm_advice", lambda _p: None)

    w, h = 1280, 720
    # Frame A: stalled unit Turn (pattern 1) with MANUAL mode bottom-left
    frame_a = np.full((h, w, 3), 25, dtype=np.uint8)
    _paint_textured_unit(
        frame_a, int(w * mgr2.action_bar_detector.rx), int(h * mgr2.action_bar_detector.ry),
        int(w * mgr2.action_bar_detector.rw), int(h * mgr2.action_bar_detector.rh), 1
    )
    # Frame B: next unit Turn (pattern 3) after Auto cleared the stalled unit!
    frame_b = np.full((h, w, 3), 25, dtype=np.uint8)
    _paint_textured_unit(
        frame_b, int(w * mgr2.action_bar_detector.rx), int(h * mgr2.action_bar_detector.ry),
        int(w * mgr2.action_bar_detector.rw), int(h * mgr2.action_bar_detector.rh), 3
    )

    game_auto_on = [False]

    def _fake_auto_detect(_img: np.ndarray, check_auto_bar: bool = True) -> Any:
        from onmyoji_helper.domain.models import AutoModeDetection

        if game_auto_on[0]:
            return AutoModeDetection(
                state=AutoModeState.AUTO,
                button_center_norm=(0.0485, 0.920),
                button_center_px=(62, 662),
                has_auto_bar=True,
                confidence=0.98,
            )
        return AutoModeDetection(
            state=AutoModeState.MANUAL,
            button_center_norm=(0.0485, 0.920),
            button_center_px=(62, 662),
            has_auto_bar=False,
            confidence=0.98,
        )

    monkeypatch.setattr(mgr2.auto_mode_detector, "detect", _fake_auto_detect)
    mgr2.context_builder = BattleContextBuilder(repo=repo)
    mgr2.enable_mode("red", has_locked_draft=False)
    mgr2.is_active_session = True
    mgr2.auto_battle_enabled = True
    mgr2._decision_ready_ts = time.time() - 5.0

    my_s = {"Slot 1": {"name": "追月", "alive": True, "pos": (320, 480)}}
    opp_s = {"Slot 1": {"name": "玲", "alive": True, "pos": (840, 260)}}
    skill_map = {"s1": "slot_2", "s2": "slot_3", "s3": "slot_4", "s4": None}
    plan = coord_mod._TurnActionPlan(
        payload=mgr2.context_builder.build_payload(
            my_s, opp_s, is_my_turn=True, skill_states={"s1": True, "s2": False, "s3": True, "s4": False}
        ),
        skill_states={"s1": True, "s2": False, "s3": True, "s4": False},
        turn_key=(True, "Slot 1"),
        active_shiki="追月",
        chosen_skill="S3",
        skill_scope="敵方單體",
        rec_slot="Slot 1",
        rec_name="玲",
        target_is_enemy=True,
    )

    # Simulate 3 failed normal dispatches (6 skill/target clicks) -> attempts_in_current_turn == 3
    for _ in range(3):
        mgr2.auto_executor.safety.mark_action_executed()
    assert mgr2.auto_executor.attempts_in_current_turn == 3
    pre_clicks = len(clicks)

    now = time.time() + 0.05
    # Dispatch #1 at attempts==3 -> MUST click bottom-left MANUAL button (0.0485*1280=62, 0.920*720=662) once!
    mgr2._dispatch_reasoning_and_auto_execution(
        999, w, h, CropOffset(0, 0, w, h), frame_a, my_s, opp_s, True, plan, skill_map, now
    )
    assert mgr2._bypass_state == "TRIGGERING"
    assert len(clicks) == pre_clicks + 1
    assert abs(clicks[-1][1] - 62) <= 3 and abs(clicks[-1][2] - 662) <= 3

    # Game toggles AUTO ON! Even though `is_my_turn=True` (simulating TurnDetector false positive on 妖术 bar),
    # WAITING_ADVANCE MUST NOT emit any skill/target clicks!
    game_auto_on[0] = True
    mgr2._dispatch_reasoning_and_auto_execution(
        999, w, h, CropOffset(0, 0, w, h), frame_a, my_s, opp_s, True, plan, skill_map, now + 0.03
    )
    assert mgr2._bypass_state == "WAITING_ADVANCE"
    assert len(clicks) == pre_clicks + 1  # Zero clicks during WAITING_ADVANCE!

    # After min dwell (0.05s > 0.04s), ActionBar switches from frame_a -> frame_b (turn advanced!):
    # bypass transitions WAITING_ADVANCE -> RESTORING, then emits single click to restore MANUAL!
    mgr2._dispatch_reasoning_and_auto_execution(
        999, w, h, CropOffset(0, 0, w, h), frame_b, my_s, opp_s, True, plan, skill_map, now + 0.09
    )
    assert mgr2._bypass_state == "RESTORING"
    mgr2._dispatch_reasoning_and_auto_execution(
        999, w, h, CropOffset(0, 0, w, h), frame_b, my_s, opp_s, True, plan, skill_map, now + 0.10
    )
    assert len(clicks) == pre_clicks + 2  # Exactly 1 restore click!
    assert abs(clicks[-1][1] - 62) <= 3 and abs(clicks[-1][2] - 662) <= 3

    # Game toggles back to MANUAL -> bypass returns cleanly to IDLE & resets retry counter to 0!
    game_auto_on[0] = False
    mgr2._dispatch_reasoning_and_auto_execution(
        999, w, h, CropOffset(0, 0, w, h), frame_b, my_s, opp_s, True, plan, skill_map, now + 0.14
    )
    assert mgr2._bypass_state == "IDLE"
    assert mgr2.auto_executor.attempts_in_current_turn == 0
    assert "手動→自動→手動" in mgr2.latest_auto_action_text

    # 3. Verify consecutive bypass safety cap (MAX_CONSECUTIVE_BYPASSES=2) downgrades to Yellow with 0 overlay!
    ctrl = ModeController(mgr2)
    ctrl.current_mode = "red"
    mgr2._consecutive_bypass_turns = mgr2.MAX_CONSECUTIVE_BYPASSES
    mgr2._bypass_count_this_turn = 0
    for _ in range(3):
        mgr2.auto_executor.safety.mark_action_executed()
    time.sleep(0.02)
    mgr2._dispatch_reasoning_and_auto_execution(
        999, w, h, CropOffset(0, 0, w, h), frame_b, my_s, opp_s, True, plan, skill_map, time.time()
    )
    assert ctrl.current_mode == "yellow"
    assert mgr2.auto_battle_enabled is False
    assert mgr2.show_overlay is False

    # 4. Coordinator-level 6th-unit Onmyoji ActionBar -> first-turn badge OCR caching -> Ally S3 decision
    mgr3 = AITacticalManager(repository=repo)
    mgr3.context_builder = BattleContextBuilder(repo=repo)
    mgr3.turn_detector.locked_skill_mode = 3

    w, h = 1280, 720
    prep_f = np.full((h, w, 3), 20, dtype=np.uint8)
    for i in range(5):
        _paint_textured_unit(
            prep_f,
            int(w * mgr3.action_bar_detector.px) + i * int(w * mgr3.action_bar_detector.pgap),
            int(h * mgr3.action_bar_detector.py),
            int(w * mgr3.action_bar_detector.pw),
            int(h * mgr3.action_bar_detector.ph),
            i,
        )
    mgr3.capture_draft_templates(prep_f, ["離", "封", "葛", "SP06", "連"])

    onm_f = np.full((h, w, 3), 20, dtype=np.uint8)
    _paint_textured_unit(
        onm_f,
        int(w * mgr3.action_bar_detector.rx),
        int(h * mgr3.action_bar_detector.ry),
        int(w * mgr3.action_bar_detector.rw),
        int(h * mgr3.action_bar_detector.rh),
        5,
    )
    badge_calls = [0]

    def _stub_detect_profile(_img: np.ndarray, turn_detector: Any = None) -> Any:
        badge_calls[0] += 1
        return build_onmyoji_skill_profile({"S1": "傷害", "S2": "減益", "S3": "回合"})

    monkeypatch.setattr(mgr3.onmyoji_badge_detector, "detect_profile", _stub_detect_profile)

    my_s_6 = {
        "Slot 1": {"name": "離", "alive": True, "pos": (300, 500)},
        "Slot 2": {"name": "SP06", "alive": True, "pos": (520, 480)},  # Priority 1 DPS in PUBLIC_DEMO_TAGS
    }
    opp_s_6 = {"Slot 1": {"name": "SP熊", "alive": True, "pos": (840, 260)}}

    # Frame 1 -> miss streak 1; Frame 2 -> locks 6th-unit Onmyoji & runs first-turn badge OCR ONCE!
    mgr3._sync_turn_and_resolve_action(onm_f, 1, my_s_6, opp_s_6, True, {"s1": True, "s2": True, "s3": True, "s4": False}, 10.0)
    plan_kagura = mgr3._sync_turn_and_resolve_action(onm_f, 2, my_s_6, opp_s_6, True, {"s1": True, "s2": True, "s3": True, "s4": False}, 10.2)
    assert plan_kagura.active_shiki == "神樂"
    assert plan_kagura.chosen_skill == "S3"
    assert plan_kagura.target_is_enemy is False
    assert plan_kagura.rec_slot == "Slot 2"
    assert badge_calls[0] == 1

    # Second Onmyoji turn reuses cached `_cached_onmyoji_profile` with zero additional OCR calls!
    plan_kagura_2 = mgr3._sync_turn_and_resolve_action(onm_f, 3, my_s_6, opp_s_6, True, {"s1": True, "s2": True, "s3": True, "s4": False}, 20.0)
    assert plan_kagura_2.active_shiki == "神樂"
    assert badge_calls[0] == 1


@pytest.mark.skipif(sys.platform != "win32", reason="Coordinator tests require Win32")
def test_bypass_restore_pending_timeout_and_manual_interrupt_warnings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fix #1: Verifies RESTORING HIDDEN long-animation guard (`pending_auto_restore` + 12s cap)
    and explicit manual-restore warning on F12 / Yellow / Green interruption during bypass."""
    pytest.importorskip("win32gui")
    from onmyoji_helper.app.battle_coordinator import AITacticalManager
    from onmyoji_helper.app.mode_controller import ModeController
    from onmyoji_helper.automation.battle_executor import AutoBattleExecutor
    from onmyoji_helper.domain.models import AutoModeDetection

    _, dict_map, multi_shorts, tags_db = get_public_demo_bundle()
    repo = ShikigamiRepository(tags_db=tags_db, full_to_short_map=dict_map, multi_char_shorts=multi_shorts)

    status_updates: list[str] = []
    clicks: list[tuple[str, int, int]] = []
    w, h = 1280, 720
    frame = np.full((h, w, 3), 20, dtype=np.uint8)
    sim_state = [AutoModeState.HIDDEN]

    def _build_mgr() -> tuple[AITacticalManager, ModeController]:
        mgr = AITacticalManager(repository=repo)
        monkeypatch.setattr(mgr.models, "warmup_in_background", lambda: None)
        ctrl = ModeController(mgr)
        ctrl.current_mode = "red"
        monkeypatch.setattr(ctrl, "update_status_text", status_updates.append)
        mgr.auto_executor = AutoBattleExecutor(
            min_turn_cooldown=0.05,
            retry_cooldown_range=None,
            reaction_delay_range=(0.0, 0.001),
            inter_click_delay_range=(0.0, 0.001),
            target_jitter_px=0.0,
            skill_jitter_px=0.0,
            input_backend=lambda act, x, y: (clicks.append((act, x, y)) or True),
            foreground_checker=lambda _h: True,
            client_to_screen_fn=lambda _h, ix, iy, iw, ih: (ix, iy, (0, 0, iw, ih)),
            key_checker=lambda _vk: False,
            uipi_checker=lambda _h: False,
        )
        mgr.enable_mode("red", has_locked_draft=True)

        def _det(_img: np.ndarray, check_auto_bar: bool = True) -> AutoModeDetection:
            st = sim_state[0]
            return AutoModeDetection(
                state=st,
                button_center_norm=(0.05, 0.92),
                has_auto_bar=(st == AutoModeState.AUTO),
                confidence=0.95,
            )

        monkeypatch.setattr(mgr.auto_mode_detector, "detect", _det)
        return mgr, ctrl

    # 1a. RESTORING sees HIDDEN > 3.0s -> keeps pending_auto_restore=True, then restores when AUTO returns!
    mgr, ctrl = _build_mgr()
    mgr._bypass_state = "RESTORING"
    mgr._bypass_restore_started_ts = 100.0
    sim_state[0] = AutoModeState.HIDDEN
    assert mgr._step_red_mode_auto_bypass(999, frame, w, h, CropOffset(0, 0, w, h), True, 104.0) is True
    assert mgr._pending_auto_restore is True
    assert mgr._bypass_state == "RESTORING"
    assert ctrl.current_mode == "red"
    assert "待還原為手動模式" in mgr.latest_auto_action_text

    # Button reappears as AUTO -> emits click, then confirms MANUAL cleanly
    sim_state[0] = AutoModeState.AUTO
    clicks_before = len(clicks)
    assert mgr._step_red_mode_auto_bypass(999, frame, w, h, CropOffset(0, 0, w, h), True, 104.5) is True
    assert len(clicks) == clicks_before + 1
    sim_state[0] = AutoModeState.MANUAL
    assert mgr._step_red_mode_auto_bypass(999, frame, w, h, CropOffset(0, 0, w, h), True, 105.0) is True
    assert mgr._bypass_state == "IDLE"
    assert mgr._pending_auto_restore is False

    # 1b. HIDDEN exceeds BYPASS_PENDING_RESTORE_MAX_SEC (12.0s) -> triggers safe downgrade + warning
    mgr._bypass_state = "RESTORING"
    mgr._bypass_restore_started_ts = 200.0
    sim_state[0] = AutoModeState.HIDDEN
    assert mgr._step_red_mode_auto_bypass(999, frame, w, h, CropOffset(0, 0, w, h), True, 213.0) is True
    assert ctrl.current_mode == "yellow"
    assert mgr.auto_battle_enabled is False
    assert mgr._bypass_state == "IDLE"
    assert mgr._pending_auto_restore is False
    assert "無法確認切回手動" in mgr.latest_auto_action_text

    # 2a. Emergency stop (F12 / ESC) during WAITING_ADVANCE emits manual-restore warning
    mgr2, _ctrl2 = _build_mgr()
    status_updates.clear()
    mgr2._bypass_state = "WAITING_ADVANCE"
    mgr2.disable_auto_battle("F12")
    assert mgr2._bypass_state == "IDLE"
    assert mgr2._pending_auto_restore is False
    assert mgr2.AUTO_MODE_MANUAL_RESTORE_WARN in mgr2.latest_auto_action_text
    assert any(mgr2.AUTO_MODE_MANUAL_RESTORE_WARN in s for s in status_updates)

    # 2b. Manual switch Red -> Yellow via enable_mode() during RESTORING emits warning
    mgr3, _ctrl3 = _build_mgr()
    status_updates.clear()
    mgr3._bypass_state = "RESTORING"
    mgr3.enable_mode("yellow", has_locked_draft=True)
    assert mgr3._bypass_state == "IDLE"
    assert mgr3.AUTO_MODE_MANUAL_RESTORE_WARN in mgr3.latest_auto_action_text
    assert any(mgr3.AUTO_MODE_MANUAL_RESTORE_WARN in s for s in status_updates)

    # 2c. Manual switch Red -> Green via close_ui_sync() during pending_auto_restore emits warning
    mgr4, _ctrl4 = _build_mgr()
    status_updates.clear()
    mgr4._pending_auto_restore = True
    mgr4.close_ui_sync(unload_models=False)
    assert mgr4._pending_auto_restore is False
    assert mgr4.AUTO_MODE_MANUAL_RESTORE_WARN in mgr4.latest_auto_action_text
    assert any(mgr4.AUTO_MODE_MANUAL_RESTORE_WARN in s for s in status_updates)

    # 3. `v2.1.1` Fix #2: TRIGGERING -> HIDDEN (cutscene immediately after Auto click)
    #    transfers cleanly into RESTORING with _pending_auto_restore=True and restores MANUAL.
    mgr5, ctrl5 = _build_mgr()
    clicks.clear()
    mgr5._bypass_state = "TRIGGERING"
    mgr5._bypass_last_click_ts = 0.0
    mgr5._bypass_saw_hidden = False
    mgr5._bypass_turn_advanced = False
    sim_state[0] = AutoModeState.HIDDEN
    assert mgr5._step_red_mode_auto_bypass(999, frame, w, h, CropOffset(0, 0, w, h), True, 300.0) is True
    assert mgr5._bypass_state == "RESTORING"
    assert mgr5._pending_auto_restore is True
    assert mgr5._bypass_saw_hidden is True
    assert "切換自動後進入動畫過場" in mgr5.latest_auto_action_text

    # Reappearing AUTO triggers restore click -> next frame MANUAL exits bypass cleanly
    sim_state[0] = AutoModeState.AUTO
    assert mgr5._step_red_mode_auto_bypass(999, frame, w, h, CropOffset(0, 0, w, h), True, 301.0) is True
    assert len(clicks) == 1
    sim_state[0] = AutoModeState.MANUAL
    assert mgr5._step_red_mode_auto_bypass(999, frame, w, h, CropOffset(0, 0, w, h), True, 301.5) is True
    assert mgr5._bypass_state == "IDLE"
    assert mgr5._pending_auto_restore is False
    assert ctrl5.current_mode == "red"

    # 3b. TRIGGERING -> HIDDEN followed by >= 12.0s prolonged HIDDEN triggers safe downgrade + warn
    mgr5._bypass_state = "TRIGGERING"
    mgr5._bypass_last_click_ts = 0.0
    sim_state[0] = AutoModeState.HIDDEN
    assert mgr5._step_red_mode_auto_bypass(999, frame, w, h, CropOffset(0, 0, w, h), True, 400.0) is True
    assert mgr5._bypass_state == "RESTORING"
    assert mgr5._step_red_mode_auto_bypass(999, frame, w, h, CropOffset(0, 0, w, h), True, 412.5) is True
    assert ctrl5.current_mode == "yellow"
    assert mgr5.auto_battle_enabled is False
    assert mgr5.AUTO_MODE_RESTORE_FAIL_WARN in mgr5.latest_auto_action_text

    # 3c. TRIGGERING -> HIDDEN followed by F12 emergency brake warns user to restore manual control
    mgr6, _ctrl6 = _build_mgr()
    status_updates.clear()
    mgr6._bypass_state = "TRIGGERING"
    mgr6._bypass_last_click_ts = 0.0
    sim_state[0] = AutoModeState.HIDDEN
    assert mgr6._step_red_mode_auto_bypass(999, frame, w, h, CropOffset(0, 0, w, h), True, 500.0) is True
    mgr6.disable_auto_battle("F12")
    assert mgr6._bypass_state == "IDLE"
    assert mgr6._pending_auto_restore is False
    assert mgr6.AUTO_MODE_MANUAL_RESTORE_WARN in mgr6.latest_auto_action_text
    assert any(mgr6.AUTO_MODE_MANUAL_RESTORE_WARN in s for s in status_updates)


