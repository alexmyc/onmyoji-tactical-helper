"""Cross-platform regression tests covering DPI mapping, draft interlock, and async lifecycle.

All tests in this module are cross-platform safe (no native Win32/Tk display required)
so they execute unconditionally across both native Windows hosts and headless Linux CI.
"""

from __future__ import annotations

import inspect
import json
import threading
import time
from pathlib import Path
from typing import Any, cast

import cv2
import numpy as np
import pytest

import onmyoji_helper.app.battle_coordinator as battle_coord_mod
import onmyoji_helper.app.bootstrap as bootstrap_mod
import onmyoji_helper.automation.battle_executor as exec_mod
import onmyoji_helper.automation.coordinate_mapper as coord_mod
import onmyoji_helper.automation.safety_guard as safety_mod
import onmyoji_helper.infra.capture_engine as cap_mod
import onmyoji_helper.infra.sheets_sync_store as sync_mod
import onmyoji_helper.infra.win32_input as win32_input_mod
from onmyoji_helper.app.battle_coordinator import AITacticalManager
from onmyoji_helper.app.mode_controller import ModeController
from onmyoji_helper.automation.battle_executor import AutoBattleExecutor
from onmyoji_helper.automation.coordinate_mapper import (
    CoordinateMapper,
    project_cropped_to_physical_client,
)
from onmyoji_helper.decision.battle_context import BattleContextBuilder
from onmyoji_helper.decision.draft_engine import build_database, get_recommendation
from onmyoji_helper.decision.draft_fsm import DraftStateMachine, has_combat_reset_candidate
from onmyoji_helper.decision.llm_engine import TacticalEngine
from onmyoji_helper.domain.draft_matcher import ShikigamiDraftMatcher
from onmyoji_helper.domain.models import (
    AutoModeDetection,
    AutoModeState,
    CropOffset,
    DraftPhase,
    LLMAdviceResult,
)
from onmyoji_helper.domain.public_demo_data import (
    PUBLIC_DEMO_MULTI_SHORTS,
    get_public_demo_bundle,
)
from onmyoji_helper.domain.shikigami_repository import ShikigamiRepository
from onmyoji_helper.infra.capture_engine import (
    CaptureFrame,
    crop_black_borders,
    crop_video_viewport,
)
from onmyoji_helper.infra.model_lifecycle import ModelLifecycleManager
from onmyoji_helper.ui.hud_overlay import BattleOverlayUI
from onmyoji_helper.ui.main_window import MODE_COLORS, OnmyojiHelperUI
from onmyoji_helper.vision.draft_ocr_scanner import (
    DraftOcrScanner,
    _normalize_matched_known_token,
    detect_settlement_screen_banner,
)
from onmyoji_helper.vision.turn_detector import TurnDetector


def test_multi_monitor_negative_origin_dpi_and_asymmetric_dark_crop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Negative secondary-monitor origins, mixed DPI, pillarbox/letterbox 1:1 HUD-to-click
    alignment, and immunity against asymmetric dark-cutscene fake scaling."""
    img_w, img_h = 1280, 720
    crop_pb = CropOffset(x0=120, y0=0, client_w=1520, client_h=720)
    origin_x, origin_y = -1920, -240

    for dpi_scale in (1.0, 1.25, 1.5, 2.0):
        client_w = int(round(1520 * dpi_scale))
        client_h = int(round(720 * dpi_scale))
        ov_x, ov_y = BattleOverlayUI._project_point(
            960.0, 610.0, client_w, client_h, img_w, img_h, crop_pb
        )
        cx, cy = project_cropped_to_physical_client(
            960.0, 610.0, img_w, img_h, client_w, client_h, crop=crop_pb
        )
        assert abs(ov_x - cx) <= 1.0
        assert abs(ov_y - cy) <= 1.0

        def _make_win32_stub(w_val: int, h_val: int) -> type:
            class _NegMonWin32:
                @staticmethod
                def IsWindow(_h: int) -> bool:
                    return True

                @staticmethod
                def GetClientRect(_h: int) -> tuple[int, int, int, int]:
                    return (0, 0, w_val, h_val)

                @staticmethod
                def ClientToScreen(_h: int, _pt: tuple[int, int]) -> tuple[int, int]:
                    return (origin_x, origin_y)

                @staticmethod
                def GetWindowRect(_h: int) -> tuple[int, int, int, int]:
                    return (origin_x, origin_y, origin_x + w_val, origin_y + h_val)

            return _NegMonWin32

        monkeypatch.setattr(coord_mod, "win32gui", _make_win32_stub(client_w, client_h)())
        monkeypatch.setattr(coord_mod, "get_root_hwnd", lambda h: h)
        mapped = CoordinateMapper().map_image_to_screen(404, 960.0, 610.0, img_w, img_h, crop=crop_pb)
        assert mapped is not None
        sx, sy, bounds = mapped
        assert sx == origin_x + int(round(cx))
        assert sy == origin_y + int(round(cy))
        jx, jy = CoordinateMapper.apply_gaussian_jitter(origin_x, origin_y, 12.0, bounds)
        assert bounds[0] + 4 <= jx <= bounds[2] - 4
        assert bounds[1] + 4 <= jy <= bounds[3] - 4

    # Asymmetric dark cuts & total blackout must stay 1:1 uncropped
    w, h = 1280, 720
    for variant in ("all_black", "left_dark", "right_dark", "top_dark"):
        bgr = np.zeros((h, w, 3), dtype=np.uint8)
        gray = np.zeros((h, w), dtype=np.uint8)
        if variant == "left_dark":
            bgr[:, 260:] = 95
            gray[:, 260:] = 95
        elif variant == "right_dark":
            bgr[:, :980] = 95
            gray[:, :980] = 95
        elif variant == "top_dark":
            bgr[180:, :] = 95
            gray[180:, :] = 95
        out_bgr, _, crop_out = crop_black_borders(bgr, gray, need_gray=False)
        assert out_bgr.shape[:2] == (h, w), f"Distorted crop triggered on {variant}"
        assert crop_out == CropOffset(x0=0, y0=0, client_w=w, client_h=h)


def test_alt_tab_foreground_loss_uipi_block_and_mouse_takeover_control(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`mouse_takeover_px=0.0` ignores large cursor bumps and re-anchors before click, while
    positive `mouse_takeover_px=50.0` aborts on the same bump; Alt-Tab/UIPI halt with 0 clicks."""
    sent_events: list[tuple[int, int, int]] = []
    takeover_callbacks: list[int] = [0]
    cursor_pos: list[int] = [100, 100]
    get_calls: list[int] = [0]

    def _mock_set_cursor(x: int, y: int) -> bool:
        cursor_pos[0], cursor_pos[1] = x, y
        return True

    def _mock_get_cursor() -> tuple[int, int]:
        # Call 1 = start pos, Call 2 = end of interpolation step 1, Call 3+ = +250px hand bump
        get_calls[0] += 1
        if get_calls[0] >= 3:
            return (cursor_pos[0] + 250, cursor_pos[1] + 250)
        return (cursor_pos[0], cursor_pos[1])

    def _mock_abs_mouse(x: int, y: int) -> tuple[int, int]:
        return (x, y)

    def _mock_send_mouse(flags: int, ax: int = 0, ay: int = 0) -> bool:
        sent_events.append((flags, ax, ay))
        return True

    def _mock_sleep(_s: float) -> None:
        return None

    def _no_abort() -> bool:
        return False

    def _on_takeover() -> None:
        takeover_callbacks[0] += 1

    monkeypatch.setattr(win32_input_mod, "set_cursor_pos", _mock_set_cursor)
    monkeypatch.setattr(win32_input_mod, "get_cursor_pos", _mock_get_cursor)
    monkeypatch.setattr(win32_input_mod, "screen_to_absolute_mouse", _mock_abs_mouse)
    monkeypatch.setattr(win32_input_mod, "send_mouse_event", _mock_send_mouse)
    monkeypatch.setattr(win32_input_mod.time, "sleep", _mock_sleep)

    # 1a. mouse_takeover_px=0.0 tolerates +250px hand bump, re-anchors onto (640, 420), and clicks
    ok_zero = win32_input_mod.perform_humanized_click(
        target_x=640,
        target_y=420,
        mouse_takeover_px=0.0,
        abort_check_fn=_no_abort,
        on_takeover_fn=_on_takeover,
    )
    assert ok_zero is True
    assert takeover_callbacks[0] == 0
    assert cursor_pos == [640, 420]
    assert sent_events[-2:] == [
        (win32_input_mod.MOUSEEVENTF_LEFTDOWN, 0, 0),
        (win32_input_mod.MOUSEEVENTF_LEFTUP, 0, 0),
    ]

    # 1b. Positive control: identical +250px hand bump under mouse_takeover_px=50.0 MUST abort cleanly
    sent_events.clear()
    takeover_callbacks[0] = 0
    cursor_pos[:] = [100, 100]
    get_calls[0] = 0
    ok_strict = win32_input_mod.perform_humanized_click(
        target_x=640,
        target_y=420,
        mouse_takeover_px=50.0,
        abort_check_fn=_no_abort,
        on_takeover_fn=_on_takeover,
    )
    assert ok_strict is False
    assert takeover_callbacks[0] == 1
    assert not any(
        ev[0] in (win32_input_mod.MOUSEEVENTF_LEFTDOWN, win32_input_mod.MOUSEEVENTF_LEFTUP)
        for ev in sent_events
    )

    # 2. Foreground loss (Alt+Tab) or UIPI block aborts cleanly with 0 dispatched clicks
    slots = {"slot_1": (0.72, 0.80, 0.78, 0.92), "slot_3": (0.88, 0.80, 0.95, 0.92)}
    mapping = {"s1": "slot_1", "s2": None, "s3": "slot_3", "s4": None}
    my_st = {"Slot 4": {"name": "閻", "alive": True, "pos": (710, 455)}}
    opp_st = {"Slot 1": {"name": "玲", "alive": True, "pos": (420, 210)}}
    avail = {"s1": True, "s2": False, "s3": True, "s4": False}

    def _build_gated_executor(
        log: list[tuple[str, int, int]], fg_ok: bool, uipi_blocked: bool
    ) -> AutoBattleExecutor:
        def _record_input(action: str, x: int, y: int) -> bool:
            log.append((action, x, y))
            return True

        def _fg(_hwnd: int) -> bool:
            return fg_ok

        def _uipi(_hwnd: int) -> bool:
            return uipi_blocked

        def _c2s(_h: int, ix: int, iy: int, iw: int, ih: int) -> tuple[int, int, tuple[int, int, int, int]]:
            return (ix, iy, (0, 0, iw, ih))

        return AutoBattleExecutor(
            min_turn_cooldown=0.0,
            retry_cooldown_range=(0.0, 0.0),
            reaction_delay_range=(0.0, 0.0),
            inter_click_delay_range=(0.0, 0.0),
            input_backend=_record_input,
            foreground_checker=_fg,
            client_to_screen_fn=_c2s,
            uipi_checker=_uipi,
        )

    for fg_ok, uipi_blocked in ((False, False), (True, True)):
        dispatched: list[tuple[str, int, int]] = []
        exe = _build_gated_executor(dispatched, fg_ok=fg_ok, uipi_blocked=uipi_blocked)
        assert exe.mouse_takeover_px == 0.0
        exe.observe_turn_state(True)
        res_ok, _ = exe.execute_turn_action(
            hwnd=123,
            img_w=1280,
            img_h=720,
            active_shiki_name="閻",
            chosen_skill="S3",
            scope="敵方單體",
            target_slot="Slot 1",
            target_name="玲",
            target_is_enemy=True,
            available_skills=avail,
            skill_mapping=mapping,
            physical_slots=slots,
            my_status=my_st,
            opp_status=opp_st,
            skip_initial_reaction_sleep=True,
        )
        assert res_ok is False
        assert dispatched == [] and exe.physical_clicks_count == 0


def test_slot1_deadzone_exact_boundaries_and_offturn_suppression() -> None:
    """Deterministic points inside ±4px/±3px keep `slot_1` locked at 0.0 px drift, points just
    outside (`(3, 3)` hypot=4.24 & `dr=4`) step smoothly <= 4.0 px, and off-turn frames stay False."""
    td = TurnDetector()
    td._update_stable_slot1_circle(True, (810, 576, 30))
    assert td._stable_slot1_circle == (810.0, 576.0, 30.0)

    # 15 deterministic offsets strictly inside hypot <= 4.0 px and |dr| <= 3 px
    inside_offsets = [
        (0, 0, 0),
        (1, 0, 1),
        (-1, 0, -1),
        (0, 1, 2),
        (0, -1, -2),
        (4, 0, 0),
        (-4, 0, 0),
        (0, 4, 0),
        (0, -4, 0),
        (3, 2, 3),   # hypot = sqrt(13) = 3.61 <= 4.0, dr = 3 <= 3.0
        (-3, 2, -3),
        (2, -3, 2),
        (-2, -3, -2),
        (2, 2, 1),   # hypot = sqrt(8) = 2.83 <= 4.0
        (-2, 2, -1),
    ]
    assert len(inside_offsets) == 15
    for dx, dy, dr in inside_offsets:
        assert float(np.hypot(dx, dy)) <= td._SLOT1_DEADZONE_POS_PX + 1e-9
        assert abs(dr) <= td._SLOT1_DEADZONE_RAD_PX
        td._update_stable_slot1_circle(True, (810 + dx, 576 + dy, 30 + dr))
        assert td._stable_slot1_circle == (810.0, 576.0, 30.0)

    # Diagonal point (3, 3) -> hypot = 4.243 > 4.0 MUST break position deadzone (smoothly capped <= 4.0 px)
    td._update_stable_slot1_circle(True, (813, 579, 30))
    assert td._stable_slot1_circle is not None
    diag_dx = td._stable_slot1_circle[0] - 810.0
    diag_dy = td._stable_slot1_circle[1] - 576.0
    assert 0.0 < float(np.hypot(diag_dx, diag_dy)) <= td._SLOT1_MAX_STEP_PX + 1e-6

    # Re-lock center, verify radius delta +4 (> _SLOT1_DEADZONE_RAD_PX=3.0) breaks radius deadzone
    td._update_stable_slot1_circle(True, (810, 576, 30))
    td._stable_slot1_circle = (810.0, 576.0, 30.0)
    td._update_stable_slot1_circle(True, (810, 576, 34))
    assert td._stable_slot1_circle[2] > 30.0

    # Large smooth camera offset (+20px X) steps smoothly capped <= _SLOT1_MAX_STEP_PX (4.0px)
    td._stable_slot1_circle = (810.0, 576.0, 30.0)
    td._update_stable_slot1_circle(True, (830, 576, 30))
    step_dx = td._stable_slot1_circle[0] - 810.0
    assert 0.0 < step_dx <= td._SLOT1_MAX_STEP_PX + 1e-6

    # Off-turn blank frame suppresses skill availability cleanly
    blank = np.full((720, 1280, 3), 24, dtype=np.uint8)
    assert td.is_my_turn(blank, frame_seq=1) is False
    assert td.detect_available_skills(blank, frame_seq=1) == {
        "s1": False,
        "s2": False,
        "s3": False,
        "s4": False,
    }


def test_full_5pick_interlock_rapid_swaps_toast_and_clipped_substring() -> None:
    """Full 5-pick cycle enforces `len(my_draft) <= len(opp_draft)`, permits rapid unconfirmed
    ally swaps, filters '不能上'/'禁療' noise, and suppresses late substrings past 3.5s."""
    f2s = [
        ("鬼王酒吞童子", "鬼吞"),
        ("流光追月神", "追月"),
        ("大夜摩天閻魔", "閻"),
        ("不見岳", "岳"),
        ("酒吞童子", "吞"),
        ("禪心雲外鏡", "禪"),
        ("桃花妖", "桃"),
        ("輝夜姬", "輝"),
        ("雪女", "雪"),
        ("山兔", "兔"),
        ("千姬", "千"),
        ("封陽君", "封"),
        ("葛葉", "葛"),
    ]
    shorts = ["鬼吞", "追月"]
    fsm = DraftStateMachine()
    fsm.reset(target_phase=DraftPhase.BAN_WAITING)

    def _box(x: float, text: str, conf: float = 0.96) -> tuple[list[list[float]], str, float]:
        return ([[x - 20, 120.0], [x + 20, 120.0], [x + 20, 220.0], [x - 20, 220.0]], text, conf)

    t = 100.0
    # 1. Opening Ban lock
    fsm.step([_box(300.0, "封陽君")], [], f2s, my_ban="葛", now=t, multi_char_shorts=shorts)
    assert fsm.remembered_opp_ban == "封"
    assert fsm.phase == DraftPhase.ACTIVE_DRAFT

    opp_picks = [("流光追月神", 100.0), ("不見岳", 220.0), ("桃花妖", 340.0), ("輝夜姬", 460.0), ("雪女", 580.0)]
    my_picks = [("大夜摩天閻魔", 1100.0), ("鬼王酒吞童子", 980.0), ("禪心雲外鏡", 860.0), ("山兔", 740.0), ("千姬", 620.0)]

    opp_items: list[Any] = []
    my_items: list[Any] = []
    for round_idx in range(5):
        t += 1.0
        my_name, my_x = my_picks[round_idx]
        preview_alt1 = "桃花妖" if my_name != "桃花妖" else "不見岳"
        preview_alt2 = "雪女" if my_name != "雪女" else "輝夜姬"
        for hover_card in (preview_alt1, preview_alt2):
            t += 0.4
            fsm.step(
                opp_items + [_box(400.0, "禁療")],
                my_items + [_box(my_x, hover_card), _box(900.0, "不能上")],
                f2s,
                my_ban="葛",
                now=t,
                multi_char_shorts=shorts,
            )
            assert len(fsm.opp_draft) == round_idx
            assert len(fsm.my_draft) == round_idx
            assert len(fsm.my_draft) <= len(fsm.opp_draft)

        t += 0.5
        opp_name, opp_x = opp_picks[round_idx]
        opp_items.append(_box(opp_x, opp_name))
        fsm.step(opp_items, my_items, f2s, my_ban="葛", now=t, multi_char_shorts=shorts)
        assert len(fsm.opp_draft) == round_idx + 1
        assert len(fsm.my_draft) == round_idx
        assert len(fsm.my_draft) <= len(fsm.opp_draft)

        t += 0.5
        my_items.append(_box(my_x, my_name))
        fsm.step(opp_items, my_items, f2s, my_ban="葛", now=t, multi_char_shorts=shorts)
        assert len(fsm.my_draft) == round_idx + 1
        assert len(fsm.my_draft) <= len(fsm.opp_draft)

        # After Pick 2 ('鬼王酒吞童子' at x=980) settles past 3.5s, clipped '酒吞童子' must not insert a phantom pick
        if round_idx == 2:
            t += 10.0
            clipped_my = [my_items[0], _box(985.0, "酒吞童子"), my_items[2]]
            fsm.step(opp_items, clipped_my, f2s, my_ban="葛", now=t, multi_char_shorts=shorts)
            assert fsm.my_draft == ["閻", "鬼吞", "禪"]

    assert fsm.opp_draft == ["追月", "岳", "桃", "輝", "雪"]
    assert fsm.my_draft == ["閻", "鬼吞", "禪", "兔", "千"]
    assert fsm.has_triggered_five_picks is True


def test_xmind_five_pick_completion_banner_and_no_enemy_leak() -> None:
    """5-pick banner returned cleanly, banned cards never recommended/predicted, and enemy-only
    branch cards never leak into `my_recs`."""
    raw = """
Ban禪
葛吞骷禍鬼 離封葛摩平
葛思閻吞須 追毘吸禪桃
"""
    db = build_database(raw, PUBLIC_DEMO_MULTI_SHORTS)
    recs_done, preds_done, msg_done = get_recommendation(
        db, current_ban="Ban禪", opp_draft=["離", "封", "葛", "摩", "平"], my_draft=["葛", "吞", "骷", "禍", "鬼"]
    )
    assert recs_done == ["【武運亨通，旗開得勝】"] and preds_done == []
    assert "選卡結束" in msg_done

    recs, preds, _ = get_recommendation(
        db, current_ban="Ban禪", opp_draft=["追", "毘"], my_draft=["葛"], my_ban="閻"
    )
    assert "閻" not in recs and "禪" not in recs
    assert "閻" not in preds and "禪" not in preds
    for opp_only in ("離", "摩", "平", "追", "毘", "吸"):
        assert opp_only not in recs


def test_llm_forbidden_words_filter_and_structural_isolation() -> None:
    """Rejects forbidden terms ('奧義'/'必殺技'/JSON leaks), preserves safe prose with '提示',
    and enforces LLMAdviceResult has no executable click attributes."""
    engine = TacticalEngine(force_rule_only=True)
    payload = {
        "is_my_turn": True,
        "active_shikigami_slot": "Slot 4",
        "active_shikigami_name": "閻",
        "chosen_skill": "S3",
        "recommended_target_slot": "Slot 1",
        "recommended_target_name": "玲",
        "recommended_target_tag": "控制",
        "available_skills": {"s1": True, "s2": False, "s3": True, "s4": False},
        "recommended_skill_order": ["s3", "s2", "s1"],
    }

    class _StubLLM:
        def __init__(self, reply: str) -> None:
            self._reply = reply

        def create_chat_completion(self, **_kwargs: Any) -> dict[str, Any]:
            return {"choices": [{"message": {"content": self._reply}}]}

    engine.device_mode = "GPU Test"
    for bad_reply in (
        '{"advice": "立即施放奧義秒殺敵方控制"}',
        '{"advice": "釋放必殺技壓制"}',
        '{"target": "Slot 5"}',
        '{"advice": "{\\"target\\": \\"Slot 5 leak\\"}"}',
    ):
        engine.llm = _StubLLM(bad_reply)
        res = engine.get_tactical_advice(payload, mode="LLM")
        assert isinstance(res, LLMAdviceResult)
        assert res.is_fallback is True
        assert "奧義" not in res.advice and "必殺技" not in res.advice
        assert not hasattr(res, "chosen_skill") and not hasattr(res, "target_slot")

    engine.llm = _StubLLM('{"advice": "提示：[S3大招] 優先壓制 [Slot 1] 玲，中斷對方推條節奏。"}')
    good_res = engine.get_tactical_advice(payload, mode="LLM")
    assert good_res.is_fallback is False
    assert "提示：" in good_res.advice


def test_mode_controller_rapid_click_busy_lock_and_mainwindow_invariants() -> None:
    """`ModeController.set_mode()` drops rapid concurrent clicks under `is_busy`, and `OnmyojiHelperUI`
    runtime window setup enforces `-alpha == 1.0`, `-topmost == True`, and 520px compact width."""
    entered = threading.Event()
    allow_exit = threading.Event()

    class _BlockingMgr:
        def set_mode_controller(self, _c: Any) -> None:
            pass

        def enable_mode(self, _m: str, has_locked_draft: bool = False) -> None:
            entered.set()
            assert allow_exit.wait(timeout=2.0)

        def hide_battle_windows(self) -> None:
            pass

    ctrl = ModeController(_BlockingMgr())
    assert ctrl.set_mode("yellow") is True
    assert entered.wait(timeout=2.0) is True
    assert ctrl.is_busy is True
    assert ctrl.set_mode("red") is False
    assert ctrl.set_mode("green") is False

    allow_exit.set()
    deadline = time.perf_counter() + 2.0
    while ctrl.is_busy and time.perf_counter() < deadline:
        time.sleep(0.01)
    assert ctrl.current_mode == "yellow" and ctrl.is_busy is False

    # Headless runtime setup probe (executes real __init__ layout logic without display/Tcl server)
    sig_params = tuple(inspect.signature(OnmyojiHelperUI.__init__).parameters)
    assert sig_params == ("self", "root", "available_bans", "mode_change_callback", "sandbox_callback")

    class _StopAfterWindowSetup(Exception):
        pass

    class _WindowSetupProbeRoot:
        def __init__(self) -> None:
            self.attrs: list[tuple[Any, ...]] = []
            self.geom: str = ""
            self.min_sz: tuple[int, int] | None = None
            self.max_sz: tuple[int, int] | None = None
            self.resizable_args: tuple[bool, bool] | None = None

        def title(self, _txt: str) -> None:
            pass

        def attributes(self, *args: Any) -> None:
            self.attrs.append(args)

        def winfo_screenwidth(self) -> int:
            return 1920

        def geometry(self, spec: str) -> None:
            self.geom = spec

        def minsize(self, w: int, h: int) -> None:
            self.min_sz = (w, h)

        def maxsize(self, w: int, h: int) -> None:
            self.max_sz = (w, h)

        def resizable(self, w: bool, h: bool) -> None:
            self.resizable_args = (w, h)

        def configure(self, **_kw: Any) -> None:
            raise _StopAfterWindowSetup

    for sb_cb, exp_h in ((None, 500), ((lambda: None), 535)):
        probe = _WindowSetupProbeRoot()
        with pytest.raises(_StopAfterWindowSetup):
            OnmyojiHelperUI(cast(Any, probe), ["Ban禪"], sandbox_callback=sb_cb)
        assert ("-alpha", 1.0) in probe.attrs
        assert ("-topmost", True) in probe.attrs
        assert probe.geom.startswith(f"520x{exp_h}+")
        assert probe.min_sz == (520, exp_h) and probe.max_sz == (520, exp_h)
        assert probe.resizable_args == (False, False)

    assert MODE_COLORS["green"] and MODE_COLORS["yellow"] and MODE_COLORS["red"]


def test_sequential_async_llm_cancel_and_restart_no_clobber(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Slow async worker #1 cancelled by `unload_all()` + rapid fresh worker #2 restart mounts
    engine #2 cleanly while releasing stale engine #1 without clobbering `_llm_loading`."""
    w1_started = threading.Event()
    w1_release = threading.Event()
    w1_released = threading.Event()
    created: list[Any] = []

    class _Eng:
        def __init__(self, tag: int) -> None:
            self.tag = tag
            self.llm = object()
            self.released = False
            created.append(self)

        def get_tactical_advice(self, payload: dict[str, Any], mode: str = "LLM") -> dict[str, Any]:
            return {"advice": f"#{self.tag}", "mode": mode, "is_fallback": False}

        def release(self) -> None:
            self.released = True
            self.llm = None
            if self.tag == 1:
                w1_released.set()

    calls = [0]

    def _fac() -> _Eng:
        calls[0] += 1
        idx = calls[0]
        if idx == 1:
            w1_started.set()
            assert w1_release.wait(timeout=3.0)
        return _Eng(idx)

    lm = ModelLifecycleManager(engine_factory=_fac)
    monkeypatch.setattr(lm, "purge_cuda_cache", lambda: None)
    monkeypatch.setattr("onmyoji_helper.infra.model_lifecycle.trim_process_memory", lambda: None)

    e0 = lm.get_epoch()
    lm.ensure_llm_loaded_async()
    assert w1_started.wait(timeout=2.0) is True
    lm.unload_all(expected_epoch=e0)
    assert lm.get_epoch() > e0

    # Restart fresh worker #2 immediately while stale worker #1 is still blocked inside factory()
    lm.ensure_llm_loaded_async()
    deadline = time.perf_counter() + 2.0
    while lm.tactical_engine is None and time.perf_counter() < deadline:
        time.sleep(0.005)
    eng2 = lm.tactical_engine
    assert isinstance(eng2, _Eng) and eng2.tag == 2

    # Unblock stale worker #1 -> wait deterministically for release event + loading flag clear
    w1_release.set()
    assert w1_released.wait(timeout=2.0) is True
    deadline2 = time.perf_counter() + 2.0
    while lm._llm_loading and time.perf_counter() < deadline2:
        time.sleep(0.005)
    eng1 = next(e for e in created if e.tag == 1)
    assert eng1.released is True
    assert eng2.released is False
    assert lm.tactical_engine is eng2
    assert lm._llm_loading is False


def test_leading_zero_token_and_empty_cloud_csv_cache_retention(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Leading-zero token `'06` stays intact in matcher & tags CSV parser, and empty remote CSV
    (`[]`) raises ConnectionError inside `download_and_encrypt_all` without overwriting disk cache."""
    # Note: Header-only CSV validation (1 row with 0 data rows) is deferred for a separate production fix.
    rows = [
        ["Shikigami_Name", "Role_Class", "Static_Priority", "Suggested_Skill"],
        ["'06", "輸出", "1", "S3"],
    ]
    parsed = sync_mod._parse_shikigami_tags_table(rows)
    assert "06" in parsed and parsed["06"]["suggested_skill"] == "S3"
    matcher = ShikigamiDraftMatcher([("鈴彥姬", "06")], multi_char_shorts=["06"])
    hit_strip = matcher.match_text("06", strip_ban_ui=True)
    hit_raw = matcher.match_text("06", strip_ban_ui=False)
    assert hit_strip is not None and hit_strip.short_name == "06"
    assert hit_raw is not None and hit_raw.short_name == "06"

    cache_file = tmp_path / "sync_cache.enc"
    payload = {
        "VERSION": "1.0.0",
        "SYSTEMS": {"Ban離": {"my_ban": "離", "raw_data": "Ban禪\n離千 追雪"}},
        "FULL_TO_SHORT_MAP": {"不知火": "離"},
        "MULTI_CHAR_SHORTS": ["SP追"],
        "SHIKIGAMI_TAGS": {"離": {"role": "輔助", "priority": 2, "suggested_skill": "S2"}},
    }
    orig_cipher = sync_mod.xor_transform_bytes(json.dumps(payload).encode("utf-8"))
    cache_file.write_bytes(orig_cipher)

    def _has_cloud() -> bool:
        return True

    def _cache_path() -> str:
        return str(cache_file)

    def _dummy_urls() -> dict[str, str]:
        return {
            "dict_map": "https://example.invalid/dict",
            "db_export": "https://example.invalid/db",
            "multi_shorts": "https://example.invalid/multi",
            "shikigami_tags": "https://example.invalid/tags",
            "version_ctrl": "https://example.invalid/ver",
        }

    def _remote_ver() -> str | None:
        return "2.0.0"

    def _empty_csv(_url: str, timeout: float = 5.0) -> list[list[str]]:
        return []

    monkeypatch.setattr(sync_mod, "_MEMORY_PAYLOAD_CACHE", None)
    monkeypatch.setattr(sync_mod, "has_cloud_sheets_configured", _has_cloud)
    monkeypatch.setattr(sync_mod, "get_appdata_cache_path", _cache_path)
    monkeypatch.setattr(sync_mod, "get_configured_sheet_urls", _dummy_urls)
    monkeypatch.setattr(sync_mod, "fetch_remote_version", _remote_ver)
    monkeypatch.setattr(sync_mod, "fetch_csv_from_google", _empty_csv)

    try:
        # 1. Direct download_and_encrypt_all on empty CSV raises ConnectionError and keeps disk cache intact
        with pytest.raises(ConnectionError, match="DictMap"):
            sync_mod.download_and_encrypt_all(remote_version="2.0.0", timeout=1.0)
        assert cache_file.read_bytes() == orig_cipher

        # 2. High-level load_all_cached_bundle catches empty remote response and serves intact cache
        systems, f2s, ms, tags = sync_mod.load_all_cached_bundle(demo_mode=False)
        assert cache_file.read_bytes() == orig_cipher
        assert "Ban離" in systems and f2s["不知火"] == "離" and ms == ["SP追"] and "離" in tags
    finally:
        sync_mod.clear_memory_cache()


def test_occlusion_overlay_ignore_and_light_default_youtube_crop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multi-point WindowFromPoint ignores transparent HUD overlay while flagging 2+ corner or
    center occlusions, and crops Light-Mode Default YouTube watch layouts cleanly."""
    pt_map: dict[int, tuple[int, str]] = {}

    class _FakeW32:
        @staticmethod
        def ClientToScreen(_h: int, _pt: tuple[int, int]) -> tuple[int, int]:
            return (0, 0)

        @staticmethod
        def GetAncestor(h: int, _flag: int) -> int:
            return h

        @staticmethod
        def WindowFromPoint(pt: tuple[int, int]) -> int:
            for idx, (sx, sy) in enumerate(
                ((640, 360), (384, 252), (896, 252), (384, 468), (896, 468))
            ):
                if abs(pt[0] - sx) <= 2 and abs(pt[1] - sy) <= 2:
                    return pt_map.get(idx, (101, "YouTube"))[0]
            return 101

        @staticmethod
        def GetWindowText(h: int) -> str:
            for hid, title in pt_map.values():
                if hid == h:
                    return title
            return "YouTube - Chrome"

    monkeypatch.setattr(cap_mod, "win32gui", _FakeW32())
    monkeypatch.setattr(cap_mod, "win32con", type("_Con", (), {"GA_ROOT": 2})())

    pt_map.clear()
    for i in range(5):
        pt_map[i] = (900 + i, "Onmyoji Target Overlay")
    assert cap_mod.CaptureEngine.is_client_region_occluded(101, 1280, 720) is False

    pt_map.clear()
    pt_map[1] = (777, "Small Tooltip")
    assert cap_mod.CaptureEngine.is_client_region_occluded(101, 1280, 720) is False

    pt_map[2] = (778, "Floating Window")
    assert cap_mod.CaptureEngine.is_client_region_occluded(101, 1280, 720) is True

    pt_map.clear()
    pt_map[0] = (888, "Notepad")
    assert cap_mod.CaptureEngine.is_client_region_occluded(101, 1280, 720) is True

    rng = np.random.default_rng(99)
    page = np.full((720, 1280, 3), 255, dtype=np.uint8)
    page[0:48, :1265] = (18, 18, 18)
    page[48:500, 32:832] = rng.integers(30, 225, size=(452, 800, 3), dtype=np.uint8)
    page[48:180, 860:1240] = rng.integers(40, 210, size=(132, 380, 3), dtype=np.uint8)
    page[200:340, 860:1240] = rng.integers(40, 210, size=(140, 380, 3), dtype=np.uint8)
    out_bgr, _, crop_meta = crop_video_viewport(
        page, cv2.cvtColor(page, cv2.COLOR_BGR2GRAY), window_title="YouTube - Microsoft Edge"
    )
    assert abs(out_bgr.shape[1] - 800) <= 20
    assert abs(out_bgr.shape[0] - 452) <= 20
    assert abs(crop_meta.x0 - 32) <= 10 and abs(crop_meta.y0 - 48) <= 10


def test_red_mode_bypass_single_per_turn_latch_cooldown_and_click_debounce(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bypass completes Manual->Auto->Manual with transition click debounce, latches single use
    per turn + 10s post-restore cooldown, and prevents Auto<->Manual oscillation on repeated stalls."""
    _, dict_map, multi_shorts, tags_db = get_public_demo_bundle()
    repo = ShikigamiRepository(
        tags_db=tags_db, full_to_short_map=dict_map, multi_char_shorts=multi_shorts
    )
    mgr = AITacticalManager(repository=repo)
    mgr.context_builder = BattleContextBuilder(repo=repo)
    monkeypatch.setattr(mgr.models, "warmup_in_background", lambda: None)
    monkeypatch.setattr(mgr.models, "has_active_gpu_llm", lambda: False)
    monkeypatch.setattr(mgr.models, "run_llm_advice", lambda _p: None)
    monkeypatch.setattr(battle_coord_mod.time, "sleep", lambda _s: None)

    sim_clock = [100.0]
    monkeypatch.setattr(battle_coord_mod.time, "time", lambda: sim_clock[0])
    monkeypatch.setattr(safety_mod.time, "time", lambda: sim_clock[0])
    monkeypatch.setattr(exec_mod.time, "time", lambda: sim_clock[0])
    monkeypatch.setattr(exec_mod.time, "sleep", lambda _s: None)

    clicks: list[tuple[str, int, int]] = []

    def _record_click(act: str, x: int, y: int) -> bool:
        clicks.append((act, x, y))
        return True

    mgr.auto_executor = AutoBattleExecutor(
        min_turn_cooldown=0.0,
        retry_cooldown_range=None,
        reaction_delay_range=(0.0, 0.0),
        inter_click_delay_range=(0.0, 0.0),
        target_jitter_px=0.0,
        skill_jitter_px=0.0,
        input_backend=_record_click,
        foreground_checker=lambda _h: True,
        client_to_screen_fn=lambda _h, ix, iy, iw, ih: (ix, iy, (0, 0, iw, ih)),
        key_checker=lambda _vk: False,
        uipi_checker=lambda _h: False,
    )

    auto_state = [AutoModeState.MANUAL]

    def _fake_detect(_img: np.ndarray, check_auto_bar: bool = True) -> AutoModeDetection:
        st = auto_state[0]
        return AutoModeDetection(
            state=st,
            button_center_norm=(0.05, 0.92),
            has_auto_bar=(st == AutoModeState.AUTO),
            confidence=0.95,
        )

    monkeypatch.setattr(mgr.auto_mode_detector, "detect", _fake_detect)

    ctrl = ModeController(mgr)
    ctrl.current_mode = "red"
    mgr.enable_mode("red", has_locked_draft=True)
    mgr.is_active_session = True
    mgr.auto_battle_enabled = True
    mgr._decision_ready_ts = 90.0

    w, h = 1280, 720
    frame = np.full((h, w, 3), 25, dtype=np.uint8)
    crop = CropOffset(0, 0, w, h)
    my_s = {"Slot 1": {"name": "離", "alive": True, "pos": (320, 480)}}
    opp_s = {"Slot 1": {"name": "玲", "alive": True, "pos": (840, 260)}}
    skill_map: dict[str, str | None] = {"s1": "slot_2", "s2": "slot_3", "s3": "slot_4", "s4": None}
    plan = battle_coord_mod._TurnActionPlan(
        payload=mgr.context_builder.build_payload(
            my_s, opp_s, is_my_turn=True, skill_states={"s1": True, "s2": False, "s3": True, "s4": False}
        ),
        skill_states={"s1": True, "s2": False, "s3": True, "s4": False},
        turn_key=(True, "Slot 1"),
        active_shiki="離",
        chosen_skill="S3",
        skill_scope="敵方單體",
        rec_slot="Slot 1",
        rec_name="玲",
        target_is_enemy=True,
    )

    # 1. Trigger bypass at attempts == 3 (click #1 toggles Manual -> Auto)
    for _ in range(3):
        mgr.auto_executor.safety.mark_action_executed(now=sim_clock[0])
    sim_clock[0] = 100.05
    mgr._dispatch_reasoning_and_auto_execution(
        101, w, h, crop, frame, my_s, opp_s, True, plan, skill_map, sim_clock[0]
    )
    assert mgr._bypass_state == "TRIGGERING"
    assert mgr._bypass_used_this_turn is True
    assert len(clicks) == 1

    # Animation transition inside click debounce (< 0.85s) must NOT emit a second TRIGGERING click
    sim_clock[0] = 100.35
    mgr._dispatch_reasoning_and_auto_execution(
        101, w, h, crop, frame, my_s, opp_s, True, plan, skill_map, sim_clock[0]
    )
    assert mgr._bypass_state == "TRIGGERING"
    assert len(clicks) == 1

    # Cutscene HIDDEN carries TRIGGERING -> RESTORING while preserving TRIGGERING click debounce
    auto_state[0] = AutoModeState.HIDDEN
    sim_clock[0] = 100.45
    mgr._dispatch_reasoning_and_auto_execution(
        101, w, h, crop, frame, my_s, opp_s, True, plan, skill_map, sim_clock[0]
    )
    assert mgr._bypass_state == "RESTORING"

    # Early AUTO reappearance at 100.65 (0.60s after click #1) is debounced; emits restore at 100.95
    auto_state[0] = AutoModeState.AUTO
    sim_clock[0] = 100.65
    mgr._dispatch_reasoning_and_auto_execution(
        101, w, h, crop, frame, my_s, opp_s, True, plan, skill_map, sim_clock[0]
    )
    assert len(clicks) == 1

    sim_clock[0] = 100.95
    mgr._dispatch_reasoning_and_auto_execution(
        101, w, h, crop, frame, my_s, opp_s, True, plan, skill_map, sim_clock[0]
    )
    assert len(clicks) == 2

    # RESTORING -> MANUAL clears turn attempt counter to 0 while latching per-turn use & 10s cooldown
    auto_state[0] = AutoModeState.MANUAL
    sim_clock[0] = 101.05
    mgr._dispatch_reasoning_and_auto_execution(
        101, w, h, crop, frame, my_s, opp_s, True, plan, skill_map, sim_clock[0]
    )
    assert mgr._bypass_state == "IDLE"
    assert mgr.auto_executor.attempts_in_current_turn == 0
    assert mgr._bypass_used_this_turn is True
    assert mgr._bypass_count_this_turn == 1
    assert mgr._bypass_cooldown_until == pytest.approx(101.05 + mgr.BYPASS_POST_RESTORE_COOLDOWN_SEC)

    # 2. Same turn remains stalled: neither attempts == 2 nor attempts == 3 may toggle Auto/Manual again!
    toggle_clicks_before = len(clicks)
    for dt in (101.25, 101.45, 101.65, 101.85):
        sim_clock[0] = dt
        mgr._dispatch_reasoning_and_auto_execution(
            101, w, h, crop, frame, my_s, opp_s, True, plan, skill_map, sim_clock[0]
        )
    bottom_left_clicks = [c for c in clicks[toggle_clicks_before:] if c[1] < 150 and c[2] > 550]
    assert bottom_left_clicks == []
    assert ctrl.current_mode == "yellow"
    assert mgr.auto_battle_enabled is False

    # 3. Re-arm Red Mode inside the 10s cooldown; brief off-turn flicker clears turn flag but
    #    cooldown still blocks bottom-left re-triggering (< 111.05s)
    ctrl.current_mode = "red"
    mgr.auto_battle_enabled = True
    mgr.auto_executor.reset_for_match()
    mgr._bypass_state = "IDLE"
    mgr._bypass_used_this_turn = False
    mgr._bypass_count_this_turn = 0
    mgr._consecutive_bypass_turns = 0
    mgr._bypass_cooldown_until = 111.05

    sim_clock[0] = 103.00
    assert mgr._step_red_mode_auto_bypass(101, frame, w, h, crop, False, sim_clock[0]) is False
    for _ in range(3):
        mgr.auto_executor.safety.mark_action_executed(now=sim_clock[0])
    assert mgr._begin_manual_to_auto_bypass(
        101, frame, w, h, crop, sim_clock[0]
    ) == "cooldown"
    assert "冷卻保護" in mgr.latest_auto_action_text
    sim_clock[0] = 103.50
    clicks_pre_cd = len(clicks)
    mgr._dispatch_reasoning_and_auto_execution(
        101, w, h, crop, frame, my_s, opp_s, True, plan, skill_map, sim_clock[0]
    )
    bl_cd_clicks = [c for c in clicks[clicks_pre_cd:] if c[1] < 150 and c[2] > 550]
    assert bl_cd_clicks == []
    assert mgr._bypass_state == "IDLE"
    assert mgr.auto_executor.attempts_in_current_turn == 4

    # 4. Once cooldown expires on a genuinely new turn, bypass triggers cleanly once
    sim_clock[0] = 112.10
    mgr._step_red_mode_auto_bypass(101, frame, w, h, crop, False, sim_clock[0])
    mgr.auto_executor.observe_turn_state(False)
    for _ in range(3):
        mgr.auto_executor.safety.mark_action_executed(now=sim_clock[0])
    sim_clock[0] = 112.50
    mgr._dispatch_reasoning_and_auto_execution(
        101, w, h, crop, frame, my_s, opp_s, True, plan, skill_map, sim_clock[0]
    )
    assert mgr._bypass_state == "TRIGGERING"


def test_yolo_unit_wipe_settlement_criteria_triggers_match_end_and_unload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Authoritative raw-YOLO settlement ends battle immediately on sustained total_units==0 (1.8s)
    or enemy/ally==0 (2.5s when off-turn) regardless of 3.5s grace, halts Red clicks, and unloads."""
    _, dict_map, multi_shorts, tags_db = get_public_demo_bundle()
    repo = ShikigamiRepository(
        tags_db=tags_db, full_to_short_map=dict_map, multi_char_shorts=multi_shorts
    )
    mgr = AITacticalManager(repository=repo)

    # 1. Pure _evaluate_yolo_match_end timing checks (Option 1 confirm + Option A settle)
    mgr.battle_has_started = True
    # Confirm both enemy and ally units across 2 consecutive frames first
    assert mgr._evaluate_yolo_match_end(5, 5, False, 10.0) == (False, "")
    assert mgr._evaluate_yolo_match_end(5, 5, False, 10.2) == (False, "")
    assert mgr._combat_targets_confirmed is True

    # 1a. total_units == 0 requires 2.0s when controls are visible, even while _bypass_state is non-IDLE
    mgr._bypass_state = "WAITING_ADVANCE"
    assert mgr._evaluate_yolo_match_end(0, 0, False, 11.0, auto_mode_state=AutoModeState.MANUAL) == (False, "")
    assert mgr._evaluate_yolo_match_end(0, 0, False, 12.9, auto_mode_state=AutoModeState.MANUAL) == (False, "")
    assert mgr._evaluate_yolo_match_end(0, 0, False, 13.05, auto_mode_state=AutoModeState.MANUAL) == (True, "total_units == 0")

    # 1b. Single-side enemy wipe protects 1.9s cinematic ult & resets on is_my_turn=True, confirms at 2.0s
    mgr._reset_entry_gate_state()
    mgr.no_box_start_time = 0.0
    assert mgr._evaluate_yolo_match_end(5, 5, True, 20.0) == (False, "")
    assert mgr._combat_targets_confirmed is True
    assert mgr._evaluate_yolo_match_end(0, 5, False, 21.0, auto_mode_state=AutoModeState.MANUAL) == (False, "")
    assert mgr._evaluate_yolo_match_end(0, 5, False, 22.9, auto_mode_state=AutoModeState.MANUAL) == (False, "")
    assert mgr._evaluate_yolo_match_end(0, 5, True, 23.1, auto_mode_state=AutoModeState.MANUAL) == (False, "")
    assert mgr._single_wipe_start_time == 0.0
    assert mgr._evaluate_yolo_match_end(0, 5, False, 23.5, auto_mode_state=AutoModeState.MANUAL) == (False, "")
    assert mgr._evaluate_yolo_match_end(0, 5, False, 25.55, auto_mode_state=AutoModeState.MANUAL) == (True, "enemy_count == 0")

    # 1c. Single-side ally wipe confirms at 2.0s
    mgr._reset_entry_gate_state()
    mgr.no_box_start_time = 0.0
    assert mgr._evaluate_yolo_match_end(4, 4, True, 30.0) == (False, "")
    assert mgr._evaluate_yolo_match_end(4, 0, False, 31.0, auto_mode_state=AutoModeState.MANUAL) == (False, "")
    assert mgr._evaluate_yolo_match_end(4, 0, False, 32.9, auto_mode_state=AutoModeState.MANUAL) == (False, "")
    assert mgr._evaluate_yolo_match_end(4, 0, False, 33.05, auto_mode_state=AutoModeState.MANUAL) == (True, "ally_count == 0")

    # 2. Full _battle_loop integration verifying full cleanup chain before 3.5s StateParser grace expires
    mgr2 = AITacticalManager(repository=repo)
    mgr2.POLL_MY_TURN = 0.005
    mgr2.POLL_OPP_TURN = 0.005
    mgr2.POLL_ENTRY_SETTLE = 0.005
    mgr2.MATCH_END_SINGLE_CAMP_WIPE_SEC = 0.08
    mgr2.MATCH_END_TOTAL_ZERO_SEC = 0.06
    monkeypatch.setattr(
        mgr2.auto_mode_detector,
        "detect",
        lambda _img, check_auto_bar=True: AutoModeDetection(
            state=AutoModeState.MANUAL,
            button_center_norm=(0.05, 0.92),
            has_auto_bar=False,
            confidence=0.95,
        ),
    )

    w, h = 1280, 720
    blank_frame = np.full((h, w, 3), 25, dtype=np.uint8)

    class _Tensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def cpu(self) -> _Tensor:
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

    class _Box:
        def __init__(self, cls_id: int, cx: float, cy: float) -> None:
            self.cls = [cls_id]
            self.xyxy = [_Tensor(np.array([cx - 20.0, cy - 30.0, cx + 20.0, cy + 30.0], dtype=np.float32))]

    class _Res:
        def __init__(self, boxes: list[_Box]) -> None:
            self.boxes = boxes

    sim_now = [100.0]
    enemy_wiped_phase = [False]

    class _FakeCap:
        def find_windows(self) -> list[Any]:
            return []

        def capture_frame(
            self, hwnd: int, need_gray: bool = False, window_title: str = ""
        ) -> CaptureFrame:
            return CaptureFrame(
                bgr=blank_frame,
                gray=None,
                hwnd=hwnd,
                window_title=window_title,
                crop=CropOffset(0, 0, w, h),
            )

    monkeypatch.setattr(battle_coord_mod, "CaptureEngine", _FakeCap)
    monkeypatch.setattr(battle_coord_mod, "win32gui", None)
    monkeypatch.setattr(battle_coord_mod.time, "time", lambda: sim_now[0])
    monkeypatch.setattr(mgr2.models, "warmup_in_background", lambda: None)

    def _yolo_predict(_img: np.ndarray) -> list[_Res]:
        sim_now[0] += 0.05
        ally_pts = [(w * r, h * 0.63) for r in (0.13, 0.315, 0.495, 0.665, 0.835)]
        opp_pts = [] if enemy_wiped_phase[0] else [(w * r, h * 0.31) for r in (0.25, 0.35, 0.45, 0.55, 0.65)]
        return [_Res([_Box(0, x, y) for x, y in opp_pts] + [_Box(1, x, y) for x, y in ally_pts])]

    unload_calls: list[int | None] = []
    destroy_calls: list[str] = []
    stop_calls: list[str] = []

    monkeypatch.setattr(mgr2.models, "ensure_battle_ready", lambda should_abort_fn=None: True)
    monkeypatch.setattr(mgr2.models, "predict_yolo", _yolo_predict)
    monkeypatch.setattr(mgr2.models, "has_active_gpu_llm", lambda: False)

    def _fake_unload(expected_epoch: int | None = None) -> bool:
        unload_calls.append(expected_epoch)
        return True

    monkeypatch.setattr(mgr2.models, "unload_all", _fake_unload)
    monkeypatch.setattr(mgr2.presenter, "ensure_windows", lambda **_kw: None)
    monkeypatch.setattr(mgr2.presenter, "sync_tactical_panel", lambda **_kw: None)
    monkeypatch.setattr(mgr2.presenter, "schedule_advice_text", lambda *_a, **_kw: None)
    monkeypatch.setattr(mgr2.presenter, "schedule_overlay_frame", lambda **_kw: None)
    monkeypatch.setattr(
        mgr2.presenter, "destroy_all", lambda _rw: destroy_calls.append("destroyed")
    )
    monkeypatch.setattr(
        mgr2.auto_executor, "stop_immediately", lambda: stop_calls.append("stopped")
    )

    mgr2.battle_has_started = True
    mgr2.has_calibrated_on_my_turn = True
    mgr2.enable_mode("red", has_locked_draft=True)
    mgr2.is_active_session = True
    mgr2._bypass_state = "WAITING_ADVANCE"

    call_count = [0]

    def _turn_is_false(_img: np.ndarray, frame_seq: int = 0) -> bool:
        call_count[0] += 1
        if call_count[0] >= 3:
            enemy_wiped_phase[0] = True
        return False

    monkeypatch.setattr(mgr2.turn_detector, "is_my_turn", _turn_is_false)
    monkeypatch.setattr(
        mgr2.turn_detector,
        "detect_available_skills",
        lambda _img, frame_seq=0: {"s1": False, "s2": False, "s3": False, "s4": False},
    )

    mgr2._battle_loop(
        cast(Any, None),
        ["離", "封", "葛", "SP06", "連"],
        ["玲", "SP桃", "葛", "酒吞", "季"],
        preferred_hwnd=1234,
        from_five_picks_lock=True,
    )

    assert unload_calls
    assert "destroyed" in destroy_calls
    assert "stopped" in stop_calls
    assert mgr2.consume_match_ended() is True
    assert mgr2.parser.is_opp_baseline_set is False
    assert mgr2.action_bar_detector.has_locked_templates is False


def test_draft_phase_preemption_aborts_stale_combat_and_captures_next_match(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ban/Pick preemption resets active combat FSM unconditionally when a new draft appears,
    widens in-battle ROI scanning to capture left-side cues without ally bleed, and unloads."""
    assert bootstrap_mod.INTERVAL_IN_BATTLE_MODE == 2.0

    _, dict_map, multi_shorts, tags_db = get_public_demo_bundle()
    repo = ShikigamiRepository(
        tags_db=tags_db, full_to_short_map=dict_map, multi_char_shorts=multi_shorts
    )
    sorted_dict = sorted(dict_map.items(), key=lambda x: len(x[0]), reverse=True)

    def _tok(*texts: str) -> list[Any]:
        return [([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]], t, 0.96) for t in texts]

    fsm = DraftStateMachine()
    fsm.step(_tok("禁選封陽君"), [], sorted_dict, my_ban="禪", now=10.0, multi_char_shorts=multi_shorts)
    picks_opp = ["不知火", "龍吟鈴鹿御前", "須佐之男", "大夜摩天閻魔", "天照"]
    picks_my = ["須佐之男", "不知火", "荒骷髏", "帝釋天", "一目連"]
    for idx in range(5):
        fsm.step(
            _tok(*picks_opp[: idx + 1]),
            _tok(*picks_my[: idx + 1]),
            sorted_dict,
            my_ban="禪",
            now=12.0 + idx,
            multi_char_shorts=multi_shorts,
        )
    assert fsm.has_triggered_five_picks is True

    # Preemption MUST remain blocked inside the 25s post-5-pick guard (even if provisional combat is active)
    choose_onmyoji_snap, _ = fsm.step(
        _tok("禁選式神", "選擇出戰"),
        _tok("我方禁選"),
        sorted_dict,
        my_ban="禪",
        now=20.0,
        is_combat_active=True,
        multi_char_shorts=multi_shorts,
    )
    assert choose_onmyoji_snap.should_reset_battle is False
    assert len(choose_onmyoji_snap.opp_draft) == 5
    assert len(choose_onmyoji_snap.my_draft) == 5

    # Combat debuffs past guard while active still never reset
    debuff_snap, _ = fsm.step(
        _tok("名士 禁療 禁錮"),
        [],
        sorted_dict,
        my_ban="禪",
        now=45.0,
        is_combat_active=True,
        multi_char_shorts=multi_shorts,
    )
    assert debuff_snap.should_reset_battle is False
    assert debuff_snap.phase == DraftPhase.IN_BATTLE

    # Previous match ended silently -> is_combat_active stays True while new Match 2 Ban banner appears!
    preempt_snap, _ = fsm.step(
        _tok("禁選式神"),
        _tok("我方禁選"),
        sorted_dict,
        my_ban="禪",
        now=50.0,
        is_combat_active=True,
        multi_char_shorts=multi_shorts,
    )
    assert preempt_snap.should_reset_battle is True
    assert preempt_snap.phase == DraftPhase.BAN_WAITING
    assert preempt_snap.opp_ban is None
    assert preempt_snap.opp_draft == []
    assert preempt_snap.my_draft == []

    # Same-frame preemption + Opening Ban reveal locks Match 2's Ban cleanly while wiping Match 1
    fsm_reveal = DraftStateMachine()
    fsm_reveal.step(_tok("禁選封陽君"), [], sorted_dict, my_ban="禪", now=10.0, multi_char_shorts=multi_shorts)
    for idx in range(5):
        fsm_reveal.step(
            _tok(*picks_opp[: idx + 1]),
            _tok(*picks_my[: idx + 1]),
            sorted_dict,
            my_ban="禪",
            now=12.0 + idx,
            multi_char_shorts=multi_shorts,
        )
    reveal_snap, _ = fsm_reveal.step(
        _tok("禁選不知火"),
        _tok("我方禁選"),
        sorted_dict,
        my_ban="禪",
        now=52.0,
        is_combat_active=True,
        multi_char_shorts=multi_shorts,
    )
    assert reveal_snap.should_reset_battle is True
    assert reveal_snap.opp_ban == "離"
    assert reveal_snap.phase == DraftPhase.ACTIVE_DRAFT
    assert reveal_snap.opp_draft == []
    assert reveal_snap.my_draft == []

    # Left-only Ban header preempts too even with empty opp column
    fsm2 = DraftStateMachine()
    fsm2.step(_tok("禁選封陽君"), [], sorted_dict, my_ban="禪", now=10.0, multi_char_shorts=multi_shorts)
    for idx in range(5):
        fsm2.step(
            _tok(*picks_opp[: idx + 1]),
            _tok(*picks_my[: idx + 1]),
            sorted_dict,
            my_ban="禪",
            now=12.0 + idx,
            multi_char_shorts=multi_shorts,
        )
    left_only_preempt, _ = fsm2.step(
        [],
        _tok("我方禁選"),
        sorted_dict,
        my_ban="禪",
        now=55.0,
        is_combat_active=True,
        multi_char_shorts=multi_shorts,
    )
    assert left_only_preempt.should_reset_battle is True
    assert left_only_preempt.phase == DraftPhase.BAN_WAITING

    # Post-5-pick Extra Ban (< 25s when not in combat) still does NOT false-reset
    fsm3 = DraftStateMachine()
    fsm3.step(_tok("禁選封陽君"), [], sorted_dict, my_ban="禪", now=10.0, multi_char_shorts=multi_shorts)
    for idx in range(5):
        fsm3.step(
            _tok(*picks_opp[: idx + 1]),
            _tok(*picks_my[: idx + 1]),
            sorted_dict,
            my_ban="禪",
            now=12.0 + idx,
            multi_char_shorts=multi_shorts,
        )
    extra_ban_snap, _ = fsm3.step(
        _tok("對方加禁", "荒骷髏", *picks_opp),
        _tok(*picks_my),
        sorted_dict,
        my_ban="禪",
        now=20.0,
        is_combat_active=False,
        multi_char_shorts=multi_shorts,
    )
    assert extra_ban_snap.should_reset_battle is False
    assert extra_ban_snap.opp_ban == "封+骷"

    # DraftOcrScanner widened low-res ROI captures left-side ally Ban header into ocr_my and centered settlement into ocr_opp
    def _mock_roi_ocr(img: np.ndarray) -> tuple[list[Any], None]:
        ih, iw = img.shape[:2]
        return (
            [
                ([[iw * 0.04, 15.0], [iw * 0.16, 15.0], [iw * 0.16, 40.0], [iw * 0.04, 40.0]], "我方禁選", 0.96),
                ([[iw * 0.10, 60.0], [iw * 0.22, 60.0], [iw * 0.22, 85.0], [iw * 0.10, 85.0]], "不知火", 0.96),
                ([[iw * 0.35, 80.0], [iw * 0.45, 80.0], [iw * 0.45, 110.0], [iw * 0.35, 110.0]], "勝利", 0.96),
                ([[iw * 0.75, 20.0], [iw * 0.88, 20.0], [iw * 0.88, 45.0], [iw * 0.75, 45.0]], "對方禁選", 0.96),
            ],
            None,
        )

    scanner = DraftOcrScanner(ocr_callable=_mock_roi_ocr, known_tokens=repo.known_ocr_tokens)
    dummy_frame = np.full((720, 1280, 3), 30, dtype=np.uint8)
    scanner.scan_draft_rois(dummy_frame, None, True, True, True, now=1.0)
    opp_res, my_res, ran = scanner.scan_draft_rois(dummy_frame, None, True, True, True, now=40.0)
    assert ran is True
    assert any("勝利" in str(r[1]) for r in opp_res)
    assert any("對方禁選" in str(r[1]) for r in opp_res)
    assert any("我方禁選" in str(r[1]) for r in my_res)
    assert all("不知火" not in str(r[1]) for r in opp_res)

    # Preemption resets stale combat coordinator: stops Red Mode, destroys HUD, calls unload_all()
    mgr = AITacticalManager(repository=repo)
    unload_epochs: list[int | None] = []
    destroy_events: list[str] = []
    stop_events: list[str] = []

    def _record_unload(expected_epoch: int | None = None) -> bool:
        unload_epochs.append(expected_epoch)
        return True

    monkeypatch.setattr(mgr.models, "unload_all", _record_unload)
    monkeypatch.setattr(mgr.presenter, "destroy_all", lambda _rw: destroy_events.append("hud_destroyed"))
    monkeypatch.setattr(mgr.auto_executor, "stop_immediately", lambda: stop_events.append("red_halted"))

    mgr.is_active_session = True
    mgr.battle_has_started = True
    mgr.enable_mode("red", has_locked_draft=True)
    mgr.reset_for_next_match()
    assert unload_epochs
    assert "hud_destroyed" in destroy_events
    assert "red_halted" in stop_events


def test_prebattle_onmyoji_select_zero_targets_never_triggers_premature_reset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Zero/partial/1-frame stray YOLO detections during 5-pick -> Choose Onmyoji pre-battle never
    trigger match-end or wipe advice/HUD; settlement unlocks only after both camps confirm combat."""
    _, dict_map, multi_shorts, tags_db = get_public_demo_bundle()
    repo = ShikigamiRepository(
        tags_db=tags_db, full_to_short_map=dict_map, multi_char_shorts=multi_shorts
    )
    mgr = AITacticalManager(repository=repo)
    mgr.battle_has_started = True

    # 1. Pre-battle Choose-Onmyoji & fade screens: > 5s of 0 units + ally-only + 1-frame stray glitch
    for dt in (1.0, 3.0, 6.5):
        assert mgr._evaluate_yolo_match_end(0, 0, False, dt) == (False, "")
        assert mgr.no_box_start_time == 0.0
    assert mgr._evaluate_yolo_match_end(0, 5, False, 8.0) == (False, "")
    assert mgr._evaluate_yolo_match_end(0, 5, False, 12.0) == (False, "")
    assert mgr._combat_targets_confirmed is False

    # 1-frame stray box glitch when not is_my_turn increments streak to 1 then decays back to 0 cleanly
    assert mgr._evaluate_yolo_match_end(1, 1, False, 13.0) == (False, "")
    assert mgr._combat_confirm_streak == 1 and mgr._combat_targets_confirmed is False
    assert mgr._evaluate_yolo_match_end(0, 0, False, 13.5) == (False, "")
    assert mgr._combat_confirm_streak == 0 and mgr._combat_targets_confirmed is False
    assert mgr._evaluate_yolo_match_end(0, 0, False, 20.0) == (False, "")
    assert mgr.no_box_start_time == 0.0

    # Real combat: 2 consecutive off-turn both-camp frames latch _combat_targets_confirmed = True
    assert mgr._evaluate_yolo_match_end(5, 5, False, 21.0, tracked_enemy_alive=5, tracked_ally_alive=5) == (False, "")
    assert mgr._evaluate_yolo_match_end(5, 5, False, 21.2, tracked_enemy_alive=5, tracked_ally_alive=5) == (False, "")
    assert mgr._combat_targets_confirmed is True

    # Once confirmed, visible MANUAL + 2.0s total==0 cleanly triggers MATCH_ENDED
    assert mgr._evaluate_yolo_match_end(0, 0, False, 22.0, auto_mode_state=AutoModeState.MANUAL) == (False, "")
    assert mgr._evaluate_yolo_match_end(0, 0, False, 23.9, auto_mode_state=AutoModeState.MANUAL) == (False, "")
    assert mgr._evaluate_yolo_match_end(0, 0, False, 24.05, auto_mode_state=AutoModeState.MANUAL) == (True, "total_units == 0")

    # 2. Full _battle_loop verification: Choose-Onmyoji >4s keeps advice/draft intact, real battle -> hidden failsafe wipe resets!
    mgr2 = AITacticalManager(repository=repo)
    mgr2.POLL_MY_TURN = 0.005
    mgr2.POLL_OPP_TURN = 0.005
    mgr2.POLL_ENTRY_SETTLE = 0.005
    mgr2.MATCH_END_TOTAL_ZERO_SEC = 2.0
    mgr2.MATCH_END_SINGLE_CAMP_WIPE_SEC = 2.0
    mgr2.MATCH_END_HIDDEN_ZERO_SEC = 4.8

    w, h = 1280, 720
    blank_frame = np.full((h, w, 3), 25, dtype=np.uint8)

    class _Tensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def cpu(self) -> _Tensor:
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

    class _Box:
        def __init__(self, cls_id: int, cx: float, cy: float) -> None:
            self.cls = [cls_id]
            self.xyxy = [_Tensor(np.array([cx - 20.0, cy - 30.0, cx + 20.0, cy + 30.0], dtype=np.float32))]

    class _Res:
        def __init__(self, boxes: list[_Box]) -> None:
            self.boxes = boxes

    frame_step = [0]
    sim_now = [200.0]

    class _FakeCap:
        def find_windows(self) -> list[Any]:
            return []

        def capture_frame(
            self, hwnd: int, need_gray: bool = False, window_title: str = ""
        ) -> CaptureFrame:
            return CaptureFrame(
                bgr=blank_frame,
                gray=None,
                hwnd=hwnd,
                window_title=window_title,
                crop=CropOffset(0, 0, w, h),
            )

    prebattle_preserved: list[tuple[bool, str, list[str], list[str]]] = []

    def _yolo_scripted(_img: np.ndarray) -> list[_Res]:
        sim_now[0] += 0.8
        step = frame_step[0]
        frame_step[0] += 1
        # Steps 0..6 (> 4.5s at 0.8s/step): Choose Onmyoji / pre-battle (0 boxes, ally-only, 1 stray frame)
        if step in (0, 1, 2, 5, 6):
            return [_Res([])]
        if step == 3:
            return [_Res([_Box(1, w * 0.495, h * 0.63)])]
        if step == 4:
            return [_Res([_Box(0, w * 0.45, h * 0.31), _Box(1, w * 0.495, h * 0.63)])]
        # Checkpoint right before real combat starts: pre-battle MUST NOT have reset!
        if step == 7:
            prebattle_preserved.append(
                (
                    mgr2._combat_targets_confirmed,
                    mgr2.latest_advice_text,
                    list(mgr2.my_draft_live),
                    list(mgr2.opp_draft_live),
                )
            )
            assert unload_calls == []
            assert destroy_calls == []
        # Steps 7..8: both camps live on battlefield -> confirms real combat started
        if step in (7, 8):
            opp_pts = [(w * r, h * 0.31) for r in (0.25, 0.35, 0.45, 0.55, 0.65)]
            ally_pts = [(w * r, h * 0.63) for r in (0.13, 0.315, 0.495, 0.665, 0.835)]
            return [_Res([_Box(0, x, y) for x, y in opp_pts] + [_Box(1, x, y) for x, y in ally_pts])]
        # Steps 9+: post-combat victory empty screen -> triggers clean settlement!
        return [_Res([])]

    unload_calls: list[int | None] = []
    destroy_calls: list[str] = []

    def _record_unload2(expected_epoch: int | None = None) -> bool:
        unload_calls.append(expected_epoch)
        return True

    monkeypatch.setattr(battle_coord_mod, "CaptureEngine", _FakeCap)
    monkeypatch.setattr(battle_coord_mod, "win32gui", None)
    monkeypatch.setattr(battle_coord_mod.time, "time", lambda: sim_now[0])
    monkeypatch.setattr(mgr2.models, "warmup_in_background", lambda: None)
    monkeypatch.setattr(mgr2.models, "ensure_battle_ready", lambda should_abort_fn=None: True)
    monkeypatch.setattr(mgr2.models, "predict_yolo", _yolo_scripted)
    monkeypatch.setattr(mgr2.models, "has_active_gpu_llm", lambda: False)
    monkeypatch.setattr(mgr2.models, "unload_all", _record_unload2)
    monkeypatch.setattr(mgr2.presenter, "ensure_windows", lambda **_kw: None)
    monkeypatch.setattr(mgr2.presenter, "sync_tactical_panel", lambda **_kw: None)
    monkeypatch.setattr(mgr2.presenter, "schedule_advice_text", lambda *_a, **_kw: None)
    monkeypatch.setattr(mgr2.presenter, "schedule_overlay_frame", lambda **_kw: None)
    monkeypatch.setattr(
        mgr2.presenter, "destroy_all", lambda _rw: destroy_calls.append("destroyed")
    )
    monkeypatch.setattr(
        mgr2.turn_detector, "is_my_turn", lambda _img, frame_seq=0: False
    )
    monkeypatch.setattr(
        mgr2.turn_detector,
        "detect_available_skills",
        lambda _img, frame_seq=0: {"s1": False, "s2": False, "s3": False, "s4": False},
    )

    mgr2.battle_has_started = True
    mgr2.latest_advice_text = "Pre-battle LLM tactical plan"
    mgr2.enable_mode("red", has_locked_draft=True)
    mgr2.is_active_session = True

    mgr2._battle_loop(
        cast(Any, None),
        ["離", "封", "葛", "SP06", "連"],
        ["玲", "SP桃", "葛", "酒吞", "季"],
        preferred_hwnd=1234,
        from_five_picks_lock=True,
    )

    assert len(prebattle_preserved) == 1
    confirmed_before, advice_before, my_before, opp_before = prebattle_preserved[0]
    assert confirmed_before is False
    assert "戰術對策" in advice_before or "Pre-battle LLM tactical plan" in advice_before
    assert my_before == ["離", "封", "葛", "SP06", "連"]
    assert opp_before == ["玲", "SP桃", "葛", "酒吞", "季"]
    assert unload_calls
    assert "destroyed" in destroy_calls
    assert mgr2.consume_match_ended() is True


def test_yellow_mode_transformation_cutscene_preserves_advice_and_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In Yellow Mode, a 4.2s transformation/ultimate cutscene (AutoModeState.HIDDEN with 0 or
    single-camp zoomed YOLO detections) preserves LLM tactical advice and draft state cleanly."""
    _, dict_map, multi_shorts, tags_db = get_public_demo_bundle()
    repo = ShikigamiRepository(
        tags_db=tags_db, full_to_short_map=dict_map, multi_char_shorts=multi_shorts
    )
    mgr = AITacticalManager(repository=repo)
    mgr.POLL_MY_TURN = 0.005
    mgr.POLL_OPP_TURN = 0.005
    mgr.POLL_ENTRY_SETTLE = 0.005

    w, h = 1280, 720
    blank_frame = np.full((h, w, 3), 25, dtype=np.uint8)

    class _Tensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def cpu(self) -> _Tensor:
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

    class _Box:
        def __init__(self, cls_id: int, cx: float, cy: float) -> None:
            self.cls = [cls_id]
            self.xyxy = [_Tensor(np.array([cx - 20.0, cy - 30.0, cx + 20.0, cy + 30.0], dtype=np.float32))]

    class _Res:
        def __init__(self, boxes: list[_Box]) -> None:
            self.boxes = boxes

    class _FakeCap:
        def find_windows(self) -> list[Any]:
            return []

        def capture_frame(
            self, hwnd: int, need_gray: bool = False, window_title: str = ""
        ) -> CaptureFrame:
            return CaptureFrame(
                bgr=blank_frame,
                gray=None,
                hwnd=hwnd,
                window_title=window_title,
                crop=CropOffset(0, 0, w, h),
            )

    step_idx = [0]
    sim_now = [300.0]
    auto_state = [AutoModeState.MANUAL]
    unload_calls: list[int | None] = []
    destroy_calls: list[str] = []
    scheduled_advices: list[str] = []
    post_cutscene_state: list[tuple[bool, str, list[str], list[str]]] = []

    def _yolo_scripted(_img: np.ndarray) -> list[_Res]:
        sim_now[0] += 0.85
        step = step_idx[0]
        step_idx[0] += 1
        opp_pts = [(w * r, h * 0.31) for r in (0.25, 0.35, 0.45, 0.55, 0.65)]
        ally_pts = [(w * r, h * 0.63) for r in (0.13, 0.315, 0.495, 0.665, 0.835)]

        if step in (0, 1):
            # Confirmed live combat
            auto_state[0] = AutoModeState.MANUAL
            return [_Res([_Box(0, x, y) for x, y in opp_pts] + [_Box(1, x, y) for x, y in ally_pts])]
        if step == 2:
            # Capture pre-cutscene LLM advice right as transformation starts
            mgr.latest_advice_text = "Keep S3 pressure on Enemy Slot 1 after transformation."
            auto_state[0] = AutoModeState.HIDDEN
            return [_Res([])]
        if step in (3, 4, 5, 6, 7):
            # 0.85s * 5 intervals = 4.25s cutscene HIDDEN (> 3.5s, < 6.5s, mixed 0 units & close-up 1 ally)
            auto_state[0] = AutoModeState.HIDDEN
            return [_Res([_Box(1, w * 0.495, h * 0.63)])] if step == 4 else [_Res([])]
        if step in (8, 9):
            # Transformation ends -> controls visible again & both camps reappear
            auto_state[0] = AutoModeState.MANUAL
            return [_Res([_Box(0, x, y) for x, y in opp_pts] + [_Box(1, x, y) for x, y in ally_pts])]

        post_cutscene_state.append(
            (
                mgr._combat_targets_confirmed,
                mgr.latest_advice_text,
                list(mgr.my_draft_live),
                list(mgr.opp_draft_live),
            )
        )
        mgr.stop_requested = True
        return [_Res([_Box(0, x, y) for x, y in opp_pts] + [_Box(1, x, y) for x, y in ally_pts])]

    monkeypatch.setattr(battle_coord_mod, "CaptureEngine", _FakeCap)
    monkeypatch.setattr(battle_coord_mod, "win32gui", None)
    monkeypatch.setattr(battle_coord_mod.time, "time", lambda: sim_now[0])
    monkeypatch.setattr(mgr.models, "warmup_in_background", lambda: None)
    monkeypatch.setattr(mgr.models, "ensure_battle_ready", lambda should_abort_fn=None: True)
    monkeypatch.setattr(mgr.models, "predict_yolo", _yolo_scripted)
    monkeypatch.setattr(mgr.models, "has_active_gpu_llm", lambda: False)
    monkeypatch.setattr(
        mgr.models,
        "run_llm_advice",
        lambda _p: LLMAdviceResult(advice="Keep S3 pressure on Enemy Slot 1 after transformation.", mode="Rule"),
    )
    def _rec_unload_y(expected_epoch: int | None = None) -> bool:
        unload_calls.append(expected_epoch)
        return True

    monkeypatch.setattr(mgr.models, "unload_all", _rec_unload_y)
    monkeypatch.setattr(mgr.presenter, "ensure_windows", lambda **_kw: None)
    monkeypatch.setattr(mgr.presenter, "sync_tactical_panel", lambda **_kw: None)
    monkeypatch.setattr(
        mgr.presenter,
        "schedule_advice_text",
        lambda _rw, txt, _fn: scheduled_advices.append(str(txt)),
    )
    monkeypatch.setattr(mgr.presenter, "schedule_overlay_frame", lambda **_kw: None)
    monkeypatch.setattr(mgr.presenter, "destroy_all", lambda _rw: destroy_calls.append("destroyed"))
    monkeypatch.setattr(
        mgr.auto_mode_detector,
        "detect",
        lambda _img, check_auto_bar=True: AutoModeDetection(
            state=auto_state[0],
            button_center_norm=(0.05, 0.92),
            has_auto_bar=False,
            confidence=0.95,
        ),
    )
    monkeypatch.setattr(mgr.turn_detector, "is_my_turn", lambda _img, frame_seq=0: step_idx[0] == 1)
    monkeypatch.setattr(
        mgr.turn_detector,
        "detect_available_skills",
        lambda _img, frame_seq=0: (
            {"s1": True, "s2": True, "s3": True, "s4": False}
            if step_idx[0] == 1
            else {"s1": False, "s2": False, "s3": False, "s4": False}
        ),
    )

    mgr.battle_has_started = True
    mgr.enable_mode("yellow", has_locked_draft=True)
    mgr.is_active_session = True

    mgr._battle_loop(
        cast(Any, None),
        ["離", "封", "葛", "SP06", "連"],
        ["玲", "SP桃", "葛", "酒吞", "季"],
        preferred_hwnd=1234,
        from_five_picks_lock=True,
    )

    assert len(post_cutscene_state) == 1
    confirmed, advice_after, my_after, opp_after = post_cutscene_state[0]
    assert confirmed is True
    assert "Keep S3 pressure" in advice_after
    assert my_after == ["離", "封", "葛", "SP06", "連"]
    assert opp_after == ["玲", "SP桃", "葛", "酒吞", "季"]
    assert any("Keep S3 pressure" in msg for msg in scheduled_advices)
    assert unload_calls == []
    assert destroy_calls == []
    assert mgr.consume_match_ended() is False


def test_red_mode_transformation_cutscene_immune_and_real_settlement_resets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In Red Mode, a 4.0s transformation cutscene (`HIDDEN`) or active ally VFX (`is_my_turn=True`)
    never prematurely ends combat, while real visible wipe (>=3.5s) or 6.5s hidden timeout resets cleanly."""
    _, dict_map, multi_shorts, tags_db = get_public_demo_bundle()
    repo = ShikigamiRepository(
        tags_db=tags_db, full_to_short_map=dict_map, multi_char_shorts=multi_shorts
    )

    # 1. Red Mode survives 4.0s HIDDEN cutscene + is_my_turn=True 0-unit VFX, then resets at >=3.5s MANUAL wipe
    mgr = AITacticalManager(repository=repo)
    mgr.POLL_MY_TURN = 0.005
    mgr.POLL_OPP_TURN = 0.005
    mgr.POLL_ENTRY_SETTLE = 0.005

    w, h = 1280, 720
    blank_frame = np.full((h, w, 3), 25, dtype=np.uint8)

    class _Tensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def cpu(self) -> _Tensor:
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

    class _Box:
        def __init__(self, cls_id: int, cx: float, cy: float) -> None:
            self.cls = [cls_id]
            self.xyxy = [_Tensor(np.array([cx - 20.0, cy - 30.0, cx + 20.0, cy + 30.0], dtype=np.float32))]

    class _Res:
        def __init__(self, boxes: list[_Box]) -> None:
            self.boxes = boxes

    class _FakeCap:
        def find_windows(self) -> list[Any]:
            return []

        def capture_frame(
            self, hwnd: int, need_gray: bool = False, window_title: str = ""
        ) -> CaptureFrame:
            return CaptureFrame(
                bgr=blank_frame,
                gray=None,
                hwnd=hwnd,
                window_title=window_title,
                crop=CropOffset(0, 0, w, h),
            )

    step_idx = [0]
    sim_now = [400.0]
    auto_state = [AutoModeState.MANUAL]
    mid_battle_survived: list[bool] = []
    unload_calls: list[int | None] = []
    destroy_calls: list[str] = []
    stop_calls: list[str] = []

    def _yolo_scripted(_img: np.ndarray) -> list[_Res]:
        sim_now[0] += 0.85
        step = step_idx[0]
        step_idx[0] += 1
        opp_pts = [(w * r, h * 0.31) for r in (0.25, 0.35, 0.45, 0.55, 0.65)]
        ally_pts = [(w * r, h * 0.63) for r in (0.13, 0.315, 0.495, 0.665, 0.835)]

        if step in (0, 1):
            auto_state[0] = AutoModeState.MANUAL
            return [_Res([_Box(0, x, y) for x, y in opp_pts] + [_Box(1, x, y) for x, y in ally_pts])]
        if step in (2, 3, 4, 5, 6, 7):
            # 0.85s * 5 intervals = 4.25s transformation cutscene with HIDDEN controls & 0 YOLO boxes
            auto_state[0] = AutoModeState.HIDDEN
            return [_Res([])]
        if step == 8:
            # Active ally VFX with skill bar open (`is_my_turn=True`) and 0 boxes is also immune
            auto_state[0] = AutoModeState.MANUAL
            return [_Res([])]
        if step in (9, 10):
            # Resumed combat after cutscene: session & models MUST still be alive!
            if step == 9:
                mid_battle_survived.append(unload_calls == [] and destroy_calls == [])
            auto_state[0] = AutoModeState.MANUAL
            return [_Res([_Box(0, x, y) for x, y in opp_pts] + [_Box(1, x, y) for x, y in ally_pts])]
        # Steps 11+: genuine post-combat empty screen under visible MANUAL controls (>= 3.5s)
        auto_state[0] = AutoModeState.MANUAL
        return [_Res([])]

    monkeypatch.setattr(battle_coord_mod, "CaptureEngine", _FakeCap)
    monkeypatch.setattr(battle_coord_mod, "win32gui", None)
    monkeypatch.setattr(battle_coord_mod.time, "time", lambda: sim_now[0])
    monkeypatch.setattr(mgr.models, "warmup_in_background", lambda: None)
    monkeypatch.setattr(mgr.models, "ensure_battle_ready", lambda should_abort_fn=None: True)
    monkeypatch.setattr(mgr.models, "predict_yolo", _yolo_scripted)
    monkeypatch.setattr(mgr.models, "has_active_gpu_llm", lambda: False)
    monkeypatch.setattr(mgr.models, "run_llm_advice", lambda _p: None)
    def _rec_unload_r(expected_epoch: int | None = None) -> bool:
        unload_calls.append(expected_epoch)
        return True

    monkeypatch.setattr(mgr.models, "unload_all", _rec_unload_r)
    monkeypatch.setattr(mgr.presenter, "ensure_windows", lambda **_kw: None)
    monkeypatch.setattr(mgr.presenter, "sync_tactical_panel", lambda **_kw: None)
    monkeypatch.setattr(mgr.presenter, "schedule_advice_text", lambda *_a, **_kw: None)
    monkeypatch.setattr(mgr.presenter, "schedule_overlay_frame", lambda **_kw: None)
    monkeypatch.setattr(mgr.presenter, "destroy_all", lambda _rw: destroy_calls.append("destroyed"))
    monkeypatch.setattr(mgr.auto_executor, "stop_immediately", lambda: stop_calls.append("stopped"))
    monkeypatch.setattr(
        mgr.auto_mode_detector,
        "detect",
        lambda _img, check_auto_bar=True: AutoModeDetection(
            state=auto_state[0],
            button_center_norm=(0.05, 0.92),
            has_auto_bar=False,
            confidence=0.95,
        ),
    )
    monkeypatch.setattr(mgr.turn_detector, "is_my_turn", lambda _img, frame_seq=0: step_idx[0] == 8)
    monkeypatch.setattr(
        mgr.turn_detector,
        "detect_available_skills",
        lambda _img, frame_seq=0: {"s1": False, "s2": False, "s3": False, "s4": False},
    )

    mgr.battle_has_started = True
    mgr.enable_mode("red", has_locked_draft=True)
    mgr.is_active_session = True

    mgr._battle_loop(
        cast(Any, None),
        ["離", "封", "葛", "SP06", "連"],
        ["玲", "SP桃", "葛", "酒吞", "季"],
        preferred_hwnd=1234,
        from_five_picks_lock=True,
    )

    assert mid_battle_survived == [True]
    assert unload_calls
    assert "destroyed" in destroy_calls
    assert "stopped" in stop_calls
    assert mgr.consume_match_ended() is True

    # 2. Pure unit boundary verification for 4.8s HIDDEN failsafe vs 2.0s short timer isolation
    mgr_b = AITacticalManager(repository=repo)
    mgr_b.battle_has_started = True
    assert mgr_b._evaluate_yolo_match_end(5, 5, True, 10.0) == (False, "")
    assert mgr_b._evaluate_yolo_match_end(0, 0, False, 11.0, auto_mode_state=AutoModeState.HIDDEN) == (False, "")
    assert mgr_b._evaluate_yolo_match_end(0, 0, False, 15.2, auto_mode_state=AutoModeState.HIDDEN) == (False, "")
    # Short visible timer must start fresh when controls reappear at t=16.0 (never inheriting t=11.0)
    assert mgr_b._evaluate_yolo_match_end(0, 0, False, 16.0, auto_mode_state=AutoModeState.MANUAL) == (False, "")
    assert mgr_b._evaluate_yolo_match_end(0, 0, False, 17.9, auto_mode_state=AutoModeState.MANUAL) == (False, "")
    assert mgr_b._evaluate_yolo_match_end(0, 0, False, 18.05, auto_mode_state=AutoModeState.MANUAL) == (
        True,
        "total_units == 0",
    )

    # Reset and verify sustained HIDDEN >= 4.8s triggers deep failsafe
    mgr_b._reset_entry_gate_state()
    mgr_b.no_box_start_time = 0.0
    assert mgr_b._evaluate_yolo_match_end(5, 5, True, 30.0) == (False, "")
    assert mgr_b._evaluate_yolo_match_end(0, 0, False, 31.0, auto_mode_state=AutoModeState.HIDDEN) == (False, "")
    assert mgr_b._evaluate_yolo_match_end(0, 0, False, 35.7, auto_mode_state=AutoModeState.HIDDEN) == (False, "")
    ended_hidden, reason_hidden = mgr_b._evaluate_yolo_match_end(
        0, 0, False, 35.85, auto_mode_state=AutoModeState.HIDDEN
    )
    assert ended_hidden is True and "hidden_cutscene_timeout" in reason_hidden


def test_yellow_mode_post_25s_combat_ocr_noise_never_preempts_active_match() -> None:
    """Past 25s in Yellow Mode combat, loose combat/skill text, low-confidence tokens, top-marquee
    spans, and any token observed while combat controls remain visible never falsely reset the match."""
    _, dict_map, multi_shorts, tags_db = get_public_demo_bundle()
    repo = ShikigamiRepository(
        tags_db=tags_db, full_to_short_map=dict_map, multi_char_shorts=multi_shorts
    )
    sorted_dict = sorted(dict_map.items(), key=lambda x: len(x[0]), reverse=True)

    def _tok(conf: float, *texts: str) -> list[Any]:
        return [([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]], t, conf) for t in texts]

    def _make_locked_fsm() -> DraftStateMachine:
        fsm = DraftStateMachine()
        fsm.step(_tok(0.96, "禁選封陽君"), [], sorted_dict, my_ban="禪", now=10.0, multi_char_shorts=multi_shorts)
        picks_opp = ["不知火", "龍吟鈴鹿御前", "須佐之男", "大夜摩天閻魔", "天照"]
        picks_my = ["須佐之男", "不知火", "荒骷髏", "帝釋天", "一目連"]
        for idx in range(5):
            fsm.step(
                _tok(0.96, *picks_opp[: idx + 1]),
                _tok(0.96, *picks_my[: idx + 1]),
                sorted_dict,
                my_ban="禪",
                now=12.0 + idx,
                multi_char_shorts=multi_shorts,
            )
        assert fsm.has_triggered_five_picks is True
        return fsm

    # 1. Loose combat/transformation words and single-word badges past 25s must NOT trigger preemption
    fsm = _make_locked_fsm()
    for bad_txt in ("禁用", "選擇式神", "我方選擇", "敵方選擇", "我方選中", "敵方選中", "禁療", "不能上"):
        snap, _ = fsm.step(
            _tok(0.98, bad_txt),
            _tok(0.98, bad_txt),
            sorted_dict,
            my_ban="禪",
            now=48.0,
            is_combat_active=True,
            combat_control_visible=False,
            multi_char_shorts=multi_shorts,
        )
        assert snap.should_reset_battle is False
        assert snap.phase == DraftPhase.IN_BATTLE
        assert len(snap.opp_draft) == 5

    # 2. Low-confidence (< 0.72 preemption / < 0.70 settlement) tokens during active combat never reset
    low_preempt, _ = fsm.step(
        _tok(0.58, "禁選式神"),
        _tok(0.58, "我方禁選"),
        sorted_dict,
        my_ban="禪",
        now=50.0,
        is_combat_active=True,
        combat_control_visible=False,
        multi_char_shorts=multi_shorts,
    )
    assert low_preempt.should_reset_battle is False

    low_settle, _ = fsm.step(
        _tok(0.55, "勝利"),
        [],
        sorted_dict,
        my_ban="禪",
        now=51.0,
        is_combat_active=True,
        combat_control_visible=False,
        multi_char_shorts=multi_shorts,
    )
    assert low_settle.should_reset_battle is False

    low_queue, _ = fsm.step(
        _tok(0.55, "配對中"),
        [],
        sorted_dict,
        my_ban="禪",
        now=52.0,
        is_combat_active=True,
        combat_control_visible=False,
        multi_char_shorts=multi_shorts,
    )
    assert low_queue.should_reset_battle is False

    # 3. High-confidence header/settlement while bottom-left combat controls remain visible is vetoed!
    for reset_txt in ("禁選式神", "勝利", "失敗", "配對中"):
        veto_snap, _ = fsm.step(
            _tok(0.96, reset_txt),
            _tok(0.96, "我方禁選"),
            sorted_dict,
            my_ban="禪",
            now=54.0,
            is_combat_active=True,
            combat_control_visible=True,
            multi_char_shorts=multi_shorts,
        )
        assert veto_snap.should_reset_battle is False
        assert veto_snap.phase == DraftPhase.IN_BATTLE

    # 4. Top-strip marquee filter in _scan_settlement_roi() drops top-banner '勝利' while keeping centered settlement,
    #    and _normalize_matched_known_token no longer whitelists loose '選擇式神'/'我方選擇' tokens.
    assert _normalize_matched_known_token("選擇式神", frozenset(), ()) is None
    assert _normalize_matched_known_token("我方選擇", frozenset(), ()) is None
    assert has_combat_reset_candidate(_tok(0.95, "選擇式神"), _tok(0.95, "我方選擇")) is False

    def _marquee_ocr(img: np.ndarray) -> tuple[list[Any], None]:
        ih, iw = img.shape[:2]
        return (
            [
                # Top marquee strip (cy/ih = 12/207 -> 0.032 < 0.055): MUST be dropped!
                ([[iw * 0.42, 6.0], [iw * 0.58, 6.0], [iw * 0.58, 18.0], [iw * 0.42, 18.0]], "勝利", 0.96),
                # Centered settlement (cy/ih = 95/207 -> 0.257 >= 0.055): kept cleanly
                ([[iw * 0.60, 80.0], [iw * 0.72, 80.0], [iw * 0.72, 110.0], [iw * 0.60, 110.0]], "失敗", 0.96),
            ],
            None,
        )

    scanner = DraftOcrScanner(ocr_callable=_marquee_ocr, known_tokens=repo.known_ocr_tokens)
    dummy = np.full((720, 1280, 3), 30, dtype=np.uint8)
    scanner.scan_draft_rois(dummy, None, True, True, True, now=1.0)
    opp_res, _my_res, ran = scanner.scan_draft_rois(dummy, None, True, True, True, now=40.0)
    assert ran is True
    assert all("勝利" not in str(r[1]) for r in opp_res)
    assert any("失敗" in str(r[1]) for r in opp_res)

    # 5. Bootstrap _evaluate_combat_reset_veto skips detector when no candidate keyword matches
    #    and vetoes reset when bottom-left combat controls are visible
    detect_calls: list[int] = []

    class _FakeCtrlDetector:
        def __init__(self, state: AutoModeState) -> None:
            self._state = state

        def detect(self, _img: Any, check_auto_bar: bool = True) -> AutoModeDetection:
            detect_calls.append(1)
            return AutoModeDetection(state=self._state, confidence=0.95)

    class _FakeMgr:
        is_active_session = True
        battle_has_started = True

    assert bootstrap_mod._evaluate_combat_reset_veto(
        fsm, _FakeMgr(), cast(Any, _FakeCtrlDetector(AutoModeState.MANUAL)), dummy, _tok(0.95, "禁用"), []
    ) == (True, False)
    assert detect_calls == []
    assert bootstrap_mod._evaluate_combat_reset_veto(
        fsm, _FakeMgr(), cast(Any, _FakeCtrlDetector(AutoModeState.MANUAL)), dummy, _tok(0.95, "勝利"), []
    ) == (True, True)
    assert len(detect_calls) == 1
    assert bootstrap_mod._evaluate_combat_reset_veto(
        fsm, _FakeMgr(), cast(Any, _FakeCtrlDetector(AutoModeState.HIDDEN)), dummy, _tok(0.95, "禁選式神"), []
    ) == (True, False)

    # 6. Genuine post-combat new draft (high-conf + no combat controls) cleanly resets (including '敵方禁中')
    real_preempt, _ = fsm.step(
        _tok(0.94, "敵方禁中"),
        [],
        sorted_dict,
        my_ban="禪",
        now=60.0,
        is_combat_active=True,
        combat_control_visible=False,
        multi_char_shorts=multi_shorts,
    )
    assert real_preempt.should_reset_battle is True
    assert real_preempt.phase == DraftPhase.BAN_WAITING

    fsm2 = _make_locked_fsm()
    real_settle, _ = fsm2.step(
        _tok(0.94, "勝利"),
        [],
        sorted_dict,
        my_ban="禪",
        now=60.0,
        is_combat_active=True,
        combat_control_visible=False,
        multi_char_shorts=multi_shorts,
    )
    assert real_settle.should_reset_battle is True
    assert real_settle.phase == DraftPhase.SLEEP


def test_settlement_screen_fast_banner_and_portrait_flicker_resets_within_bounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Victory settlement ('勝利'/'2 連勝'/'點擊螢幕繼續'/'智慧戰報') settles in <= 1.5s via
    fast banner OCR (both Yellow and Red modes) and settles in <= 5.0s even without OCR hits
    while ignoring stray 1-box portrait-card flickers under AutoModeState.HIDDEN."""
    _, dict_map, multi_shorts, tags_db = get_public_demo_bundle()
    repo = ShikigamiRepository(
        tags_db=tags_db, full_to_short_map=dict_map, multi_char_shorts=multi_shorts
    )
    w, h = 1280, 720
    frame_img = np.full((h, w, 3), 25, dtype=np.uint8)

    # 1. Pure banner detection & low-conf 2-hit center rule vs unambiguous bottom prompt
    bottom_hit = detect_settlement_screen_banner(
        frame_img,
        lambda roi: (
            [([[10.0, 10.0], [180.0, 10.0], [180.0, 40.0], [10.0, 40.0]], "點擊螢幕繼續 智慧戰報", 0.50)]
            if roi.shape[0] < int(h * 0.35)
            else [],
            None,
        ),
        min_confidence=0.45,
    )
    assert bottom_hit[0] is True and bottom_hit[1].startswith("unambiguous:") and bottom_hit[2] == pytest.approx(0.50)

    streak_hit = detect_settlement_screen_banner(
        frame_img,
        lambda roi: (
            []
            if roi.shape[0] < int(h * 0.35)
            else [([[100.0, 60.0], [240.0, 60.0], [240.0, 100.0], [100.0, 100.0]], "2 連勝", 0.48)],
            None,
        ),
        min_confidence=0.45,
    )
    assert streak_hit[0] is True and streak_hit[1] == "unambiguous:連勝"

    mgr_probe = AITacticalManager(repository=repo)
    monkeypatch.setattr(
        mgr_probe.auto_mode_detector,
        "_ensure_ocr_engine",
        lambda: (
            lambda roi: (
                []
                if roi.shape[0] < int(h * 0.35)
                else [([[120.0, 40.0], [240.0, 40.0], [240.0, 90.0], [120.0, 90.0]], "勝利", 0.52)],
                None,
            )
        ),
    )
    assert mgr_probe._probe_fast_settlement_banner(frame_img, 10.0) == (False, "")
    # Throttled inside 0.45s
    assert mgr_probe._probe_fast_settlement_banner(frame_img, 10.2) == (False, "")
    ok_2hit, reason_2hit = mgr_probe._probe_fast_settlement_banner(frame_img, 10.6)
    assert ok_2hit is True and "fast_settlement_banner_2hit" in reason_2hit

    class _Tensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def cpu(self) -> _Tensor:
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

    class _Box:
        def __init__(self, cls_id: int, cx: float, cy: float) -> None:
            self.cls = [cls_id]
            self.xyxy = [_Tensor(np.array([cx - 20.0, cy - 30.0, cx + 20.0, cy + 30.0], dtype=np.float32))]

    class _Res:
        def __init__(self, boxes: list[_Box]) -> None:
            self.boxes = boxes

    class _FakeCap:
        def find_windows(self) -> list[Any]:
            return []

        def capture_frame(
            self, hwnd: int, need_gray: bool = False, window_title: str = ""
        ) -> CaptureFrame:
            return CaptureFrame(
                bgr=frame_img,
                gray=None,
                hwnd=hwnd,
                window_title=window_title,
                crop=CropOffset(0, 0, w, h),
            )

    # 2. Full _battle_loop verification for BOTH Yellow and Red modes:
    #    (a) Fast banner with 1-box portrait flickers resets <= 1.5s & triggers wait_for_match_end_or_timeout
    #    (b) No-OCR fallback with intermittent (1,0)/(0,1)/(1,1) portrait flickers resets <= 5.0s
    for mode_name in ("yellow", "red"):
        # (a) Fast banner settlement path
        mgr_fast = AITacticalManager(repository=repo)
        mgr_fast.POLL_MY_TURN = 0.005
        mgr_fast.POLL_OPP_TURN = 0.005
        mgr_fast.POLL_ENTRY_SETTLE = 0.005
        sim_now_f = [500.0]
        step_f = [0]
        settle_enter_ts = [0.0]
        unloads_f: list[int | None] = []
        destroys_f: list[str] = []

        def _yolo_fast(_img: np.ndarray, _s=step_f, _clk=sim_now_f, _ent=settle_enter_ts) -> list[_Res]:
            _clk[0] += 0.35
            st = _s[0]
            _s[0] += 1
            opp_pts = [(w * r, h * 0.31) for r in (0.25, 0.35, 0.45, 0.55, 0.65)]
            ally_pts = [(w * r, h * 0.63) for r in (0.13, 0.315, 0.495, 0.665, 0.835)]
            if st < 2:
                return [_Res([_Box(0, x, y) for x, y in opp_pts] + [_Box(1, x, y) for x, y in ally_pts])]
            if _ent[0] == 0.0:
                _ent[0] = _clk[0]
            # Victory portrait screen flickering 1 stray opponent/ally card box!
            if st % 2 == 0:
                return [_Res([_Box(0, w * 0.45, h * 0.31)])]
            return [_Res([_Box(1, w * 0.495, h * 0.63)])]

        monkeypatch.setattr(battle_coord_mod, "CaptureEngine", _FakeCap)
        monkeypatch.setattr(battle_coord_mod, "win32gui", None)
        monkeypatch.setattr(battle_coord_mod.time, "time", lambda _c=sim_now_f: _c[0])
        monkeypatch.setattr(mgr_fast.models, "warmup_in_background", lambda: None)
        monkeypatch.setattr(mgr_fast.models, "ensure_battle_ready", lambda should_abort_fn=None: True)
        monkeypatch.setattr(mgr_fast.models, "predict_yolo", _yolo_fast)
        monkeypatch.setattr(mgr_fast.models, "has_active_gpu_llm", lambda: False)
        monkeypatch.setattr(mgr_fast.models, "run_llm_advice", lambda _p: None)

        def _u_f(expected_epoch: int | None = None, _acc: list[int | None] = unloads_f) -> bool:
            _acc.append(expected_epoch)
            return True

        monkeypatch.setattr(mgr_fast.models, "unload_all", _u_f)
        monkeypatch.setattr(mgr_fast.presenter, "ensure_windows", lambda **_kw: None)
        monkeypatch.setattr(mgr_fast.presenter, "sync_tactical_panel", lambda **_kw: None)
        monkeypatch.setattr(mgr_fast.presenter, "schedule_advice_text", lambda *_a, **_kw: None)
        monkeypatch.setattr(mgr_fast.presenter, "schedule_overlay_frame", lambda **_kw: None)
        monkeypatch.setattr(mgr_fast.presenter, "destroy_all", lambda _rw, _d=destroys_f: _d.append("destroyed"))
        monkeypatch.setattr(
            mgr_fast.auto_mode_detector,
            "detect",
            lambda _img, check_auto_bar=True, _s=step_f: AutoModeDetection(
                state=(AutoModeState.MANUAL if _s[0] <= 2 else AutoModeState.HIDDEN),
                confidence=0.95,
            ),
        )
        monkeypatch.setattr(
            mgr_fast.auto_mode_detector,
            "_ensure_ocr_engine",
            lambda _s=step_f: (
                lambda roi: (
                    [([[10.0, 10.0], [180.0, 10.0], [180.0, 40.0], [10.0, 40.0]], "點擊螢幕繼續 智慧戰報", 0.50)]
                    if (_s[0] > 2 and roi.shape[0] < int(h * 0.35))
                    else [],
                    None,
                )
            ),
        )
        monkeypatch.setattr(mgr_fast.turn_detector, "is_my_turn", lambda _img, frame_seq=0: False)
        monkeypatch.setattr(
            mgr_fast.turn_detector,
            "detect_available_skills",
            lambda _img, frame_seq=0: {"s1": False, "s2": False, "s3": False, "s4": False},
        )

        mgr_fast.battle_has_started = True
        mgr_fast.enable_mode(mode_name, has_locked_draft=True)
        mgr_fast.is_active_session = True
        mgr_fast._battle_loop(
            cast(Any, None),
            ["離", "封", "葛", "SP06", "連"],
            ["玲", "SP桃", "葛", "酒吞", "季"],
            preferred_hwnd=1234,
            from_five_picks_lock=True,
        )
        assert unloads_f
        assert "destroyed" in destroys_f
        assert (sim_now_f[0] - settle_enter_ts[0]) <= 1.5
        assert mgr_fast.wait_for_match_end_or_timeout(0.05) is True
        assert mgr_fast.consume_match_ended() is True

        # (b) No-OCR fallback under continuous 1-box portrait flickers must reset <= 5.0s
        mgr_fb = AITacticalManager(repository=repo)
        mgr_fb.POLL_MY_TURN = 0.005
        mgr_fb.POLL_OPP_TURN = 0.005
        mgr_fb.POLL_ENTRY_SETTLE = 0.005
        sim_now_b = [600.0]
        step_b = [0]
        enter_b = [0.0]
        unloads_b: list[int | None] = []

        def _yolo_flicker(_img: np.ndarray, _s=step_b, _clk=sim_now_b, _ent=enter_b) -> list[_Res]:
            _clk[0] += 0.50
            st = _s[0]
            _s[0] += 1
            opp_pts = [(w * r, h * 0.31) for r in (0.25, 0.35, 0.45, 0.55, 0.65)]
            ally_pts = [(w * r, h * 0.63) for r in (0.13, 0.315, 0.495, 0.665, 0.835)]
            if st < 2:
                return [_Res([_Box(0, x, y) for x, y in opp_pts] + [_Box(1, x, y) for x, y in ally_pts])]
            if _ent[0] == 0.0:
                _ent[0] = _clk[0]
            # Portrait cards flicker (1, 0), (0, 1), and even (1, 1) — must NEVER reset 4.8s timer!
            mod = (st - 2) % 3
            if mod == 0:
                return [_Res([_Box(0, w * 0.35, h * 0.31)])]
            if mod == 1:
                return [_Res([_Box(1, w * 0.315, h * 0.63)])]
            return [_Res([_Box(0, w * 0.45, h * 0.31), _Box(1, w * 0.495, h * 0.63)])]

        monkeypatch.setattr(battle_coord_mod.time, "time", lambda _c=sim_now_b: _c[0])
        monkeypatch.setattr(mgr_fb.models, "warmup_in_background", lambda: None)
        monkeypatch.setattr(mgr_fb.models, "ensure_battle_ready", lambda should_abort_fn=None: True)
        monkeypatch.setattr(mgr_fb.models, "predict_yolo", _yolo_flicker)
        monkeypatch.setattr(mgr_fb.models, "has_active_gpu_llm", lambda: False)
        monkeypatch.setattr(mgr_fb.models, "run_llm_advice", lambda _p: None)

        def _u_b(expected_epoch: int | None = None, _acc: list[int | None] = unloads_b) -> bool:
            _acc.append(expected_epoch)
            return True

        monkeypatch.setattr(mgr_fb.models, "unload_all", _u_b)
        monkeypatch.setattr(mgr_fb.presenter, "ensure_windows", lambda **_kw: None)
        monkeypatch.setattr(mgr_fb.presenter, "sync_tactical_panel", lambda **_kw: None)
        monkeypatch.setattr(mgr_fb.presenter, "schedule_advice_text", lambda *_a, **_kw: None)
        monkeypatch.setattr(mgr_fb.presenter, "schedule_overlay_frame", lambda **_kw: None)
        monkeypatch.setattr(mgr_fb.presenter, "destroy_all", lambda _rw: None)
        monkeypatch.setattr(
            mgr_fb.auto_mode_detector,
            "detect",
            lambda _img, check_auto_bar=True, _s=step_b: AutoModeDetection(
                state=(AutoModeState.MANUAL if _s[0] <= 2 else AutoModeState.HIDDEN),
                confidence=0.95,
            ),
        )
        monkeypatch.setattr(mgr_fb.auto_mode_detector, "_ensure_ocr_engine", lambda: None)
        monkeypatch.setattr(mgr_fb.turn_detector, "is_my_turn", lambda _img, frame_seq=0: False)
        monkeypatch.setattr(
            mgr_fb.turn_detector,
            "detect_available_skills",
            lambda _img, frame_seq=0: {"s1": False, "s2": False, "s3": False, "s4": False},
        )

        mgr_fb.battle_has_started = True
        mgr_fb.enable_mode(mode_name, has_locked_draft=True)
        mgr_fb.is_active_session = True
        mgr_fb._battle_loop(
            cast(Any, None),
            ["離", "封", "葛", "SP06", "連"],
            ["玲", "SP桃", "葛", "酒吞", "季"],
            preferred_hwnd=1234,
            from_five_picks_lock=True,
        )
        elapsed_fb = sim_now_b[0] - enter_b[0]
        assert unloads_b
        assert 4.8 <= elapsed_fb <= 5.0
        assert mgr_fb.consume_match_ended() is True

    # 3. DraftFSM: bottom-only '點擊螢幕繼續' / '智慧戰報' settles at conf=0.50 when hidden, vetoes when visible
    sorted_dict = sorted(dict_map.items(), key=lambda x: len(x[0]), reverse=True)

    def _tok(conf: float, *texts: str) -> list[Any]:
        return [([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]], t, conf) for t in texts]

    fsm = DraftStateMachine()
    fsm.step(_tok(0.96, "禁選封陽君"), [], sorted_dict, my_ban="禪", now=10.0, multi_char_shorts=multi_shorts)
    picks_opp = ["不知火", "龍吟鈴鹿御前", "須佐之男", "大夜摩天閻魔", "天照"]
    picks_my = ["須佐之男", "不知火", "荒骷髏", "帝釋天", "一目連"]
    for idx in range(5):
        fsm.step(
            _tok(0.96, *picks_opp[: idx + 1]),
            _tok(0.96, *picks_my[: idx + 1]),
            sorted_dict,
            my_ban="禪",
            now=12.0 + idx,
            multi_char_shorts=multi_shorts,
        )
    assert has_combat_reset_candidate([], _tok(0.50, "點擊螢幕繼續", "智慧戰報")) is True
    veto_snap, _ = fsm.step(
        [],
        _tok(0.95, "點擊螢幕繼續", "智慧戰報"),
        sorted_dict,
        my_ban="禪",
        now=50.0,
        is_combat_active=True,
        combat_control_visible=True,
        multi_char_shorts=multi_shorts,
    )
    assert veto_snap.should_reset_battle is False and veto_snap.phase == DraftPhase.IN_BATTLE

    settle_snap, _ = fsm.step(
        [],
        _tok(0.48, "點擊螢幕繼續", "智慧戰報"),
        sorted_dict,
        my_ban="禪",
        now=51.0,
        is_combat_active=True,
        combat_control_visible=False,
        multi_char_shorts=multi_shorts,
    )
    assert settle_snap.should_reset_battle is True and settle_snap.phase == DraftPhase.SLEEP


def test_overlay_tracked_zero_units_under_visible_controls_resets_in_two_seconds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When visible controls are present, zero followable units reported by tracking (even when a
    stray raw box remains unmapped) resets Yellow & Red modes at >= 2.0s while keeping pre-battle Onmyoji selection safe."""
    _, dict_map, multi_shorts, tags_db = get_public_demo_bundle()
    repo = ShikigamiRepository(
        tags_db=tags_db, full_to_short_map=dict_map, multi_char_shorts=multi_shorts
    )
    mgr = AITacticalManager(repository=repo)
    mgr.battle_has_started = True

    # 1. Pre-battle (Choose Onmyoji) must never arm even with 0 tracked/raw units
    assert mgr._evaluate_yolo_match_end(0, 0, False, 5.0, tracked_enemy_alive=0, tracked_ally_alive=0) == (False, "")
    assert mgr._combat_targets_confirmed is False

    # 2. Confirm 2-frame combat lock
    assert mgr._evaluate_yolo_match_end(5, 5, False, 10.0, tracked_enemy_alive=5, tracked_ally_alive=5) == (False, "")
    assert mgr._evaluate_yolo_match_end(5, 5, False, 10.2, tracked_enemy_alive=5, tracked_ally_alive=5) == (False, "")
    assert mgr._combat_targets_confirmed is True

    # Stray raw_enemy=1 / raw_ally=1 yet StateParser tracks 0 followable enemy & ally -> 2.0s triggers reset!
    assert mgr._evaluate_yolo_match_end(
        1, 1, False, 12.0, tracked_enemy_alive=0, tracked_ally_alive=0, auto_mode_state=AutoModeState.MANUAL
    ) == (False, "")
    assert mgr._evaluate_yolo_match_end(
        1, 1, False, 13.9, tracked_enemy_alive=0, tracked_ally_alive=0, auto_mode_state=AutoModeState.MANUAL
    ) == (False, "")
    assert mgr._evaluate_yolo_match_end(
        1, 1, False, 14.05, tracked_enemy_alive=0, tracked_ally_alive=0, auto_mode_state=AutoModeState.MANUAL
    ) == (True, "total_units == 0")

    # Single-camp Overlay zero tracked enemies triggers in 2.0s under visible AUTO bar
    mgr._reset_entry_gate_state()
    mgr.no_box_start_time = 0.0
    assert mgr._evaluate_yolo_match_end(5, 5, True, 20.0, tracked_enemy_alive=5, tracked_ally_alive=5) == (False, "")
    assert mgr._evaluate_yolo_match_end(
        1, 4, False, 21.0, tracked_enemy_alive=0, tracked_ally_alive=4, auto_mode_state=AutoModeState.AUTO
    ) == (False, "")
    assert mgr._evaluate_yolo_match_end(
        1, 4, False, 22.9, tracked_enemy_alive=0, tracked_ally_alive=4, auto_mode_state=AutoModeState.AUTO
    ) == (False, "")
    assert mgr._evaluate_yolo_match_end(
        1, 4, False, 23.05, tracked_enemy_alive=0, tracked_ally_alive=4, auto_mode_state=AutoModeState.AUTO
    ) == (True, "enemy_count == 0")

    # 3. Full Yellow Mode _battle_loop verification with tracked_enemy_alive dropping to 0 under MANUAL
    mgr_y = AITacticalManager(repository=repo)
    mgr_y.POLL_MY_TURN = 0.005
    mgr_y.POLL_OPP_TURN = 0.005
    mgr_y.POLL_ENTRY_SETTLE = 0.005
    w, h = 1280, 720
    blank_frame = np.full((h, w, 3), 25, dtype=np.uint8)

    class _Tensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def cpu(self) -> _Tensor:
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

    class _Box:
        def __init__(self, cls_id: int, cx: float, cy: float) -> None:
            self.cls = [cls_id]
            self.xyxy = [_Tensor(np.array([cx - 20.0, cy - 30.0, cx + 20.0, cy + 30.0], dtype=np.float32))]

    class _Res:
        def __init__(self, boxes: list[_Box]) -> None:
            self.boxes = boxes

    class _FakeCap:
        def find_windows(self) -> list[Any]:
            return []

        def capture_frame(
            self, hwnd: int, need_gray: bool = False, window_title: str = ""
        ) -> CaptureFrame:
            return CaptureFrame(
                bgr=blank_frame,
                gray=None,
                hwnd=hwnd,
                window_title=window_title,
                crop=CropOffset(0, 0, w, h),
            )

    sim_now_y = [700.0]
    step_y = [0]
    wipe_enter_y = [0.0]
    unloads_y: list[int | None] = []

    def _yolo_y(_img: np.ndarray) -> list[_Res]:
        sim_now_y[0] += 0.5
        st = step_y[0]
        step_y[0] += 1
        opp_pts = [(w * r, h * 0.31) for r in (0.25, 0.35, 0.45, 0.55, 0.65)]
        ally_pts = [(w * r, h * 0.63) for r in (0.13, 0.315, 0.495, 0.665, 0.835)]
        if st < 2:
            return [_Res([_Box(0, x, y) for x, y in opp_pts] + [_Box(1, x, y) for x, y in ally_pts])]
        if wipe_enter_y[0] == 0.0:
            wipe_enter_y[0] = sim_now_y[0]
        return [_Res([_Box(1, x, y) for x, y in ally_pts])]

    monkeypatch.setattr(battle_coord_mod, "CaptureEngine", _FakeCap)
    monkeypatch.setattr(battle_coord_mod, "win32gui", None)
    monkeypatch.setattr(battle_coord_mod.time, "time", lambda: sim_now_y[0])
    monkeypatch.setattr(mgr_y.models, "warmup_in_background", lambda: None)
    monkeypatch.setattr(mgr_y.models, "ensure_battle_ready", lambda should_abort_fn=None: True)
    monkeypatch.setattr(mgr_y.models, "predict_yolo", _yolo_y)
    monkeypatch.setattr(mgr_y.models, "has_active_gpu_llm", lambda: False)
    monkeypatch.setattr(mgr_y.models, "run_llm_advice", lambda _p: None)

    def _u_y(expected_epoch: int | None = None) -> bool:
        unloads_y.append(expected_epoch)
        return True

    monkeypatch.setattr(mgr_y.models, "unload_all", _u_y)
    monkeypatch.setattr(mgr_y.presenter, "ensure_windows", lambda **_kw: None)
    monkeypatch.setattr(mgr_y.presenter, "sync_tactical_panel", lambda **_kw: None)
    monkeypatch.setattr(mgr_y.presenter, "schedule_advice_text", lambda *_a, **_kw: None)
    monkeypatch.setattr(mgr_y.presenter, "schedule_overlay_frame", lambda **_kw: None)
    monkeypatch.setattr(mgr_y.presenter, "destroy_all", lambda _rw: None)
    monkeypatch.setattr(
        mgr_y.auto_mode_detector,
        "detect",
        lambda _img, check_auto_bar=True: AutoModeDetection(
            state=AutoModeState.MANUAL,
            button_center_norm=(0.05, 0.92),
            confidence=0.95,
        ),
    )
    monkeypatch.setattr(mgr_y.turn_detector, "is_my_turn", lambda _img, frame_seq=0: False)
    monkeypatch.setattr(
        mgr_y.turn_detector,
        "detect_available_skills",
        lambda _img, frame_seq=0: {"s1": False, "s2": False, "s3": False, "s4": False},
    )

    mgr_y.battle_has_started = True
    mgr_y.enable_mode("yellow", has_locked_draft=True)
    mgr_y.is_active_session = True
    mgr_y._battle_loop(
        cast(Any, None),
        ["離", "封", "葛", "SP06", "連"],
        ["玲", "SP桃", "葛", "酒吞", "季"],
        preferred_hwnd=1234,
        from_five_picks_lock=True,
    )
    assert unloads_y
    assert (sim_now_y[0] - wipe_enter_y[0]) <= 2.5
    assert mgr_y.consume_match_ended() is True
