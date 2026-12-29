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

import onmyoji_helper.automation.coordinate_mapper as coord_mod
import onmyoji_helper.infra.capture_engine as cap_mod
import onmyoji_helper.infra.sheets_sync_store as sync_mod
import onmyoji_helper.infra.win32_input as win32_input_mod
from onmyoji_helper.app.mode_controller import ModeController
from onmyoji_helper.automation.battle_executor import AutoBattleExecutor
from onmyoji_helper.automation.coordinate_mapper import (
    CoordinateMapper,
    project_cropped_to_physical_client,
)
from onmyoji_helper.decision.draft_engine import build_database, get_recommendation
from onmyoji_helper.decision.draft_fsm import DraftStateMachine
from onmyoji_helper.decision.llm_engine import TacticalEngine
from onmyoji_helper.domain.draft_matcher import ShikigamiDraftMatcher
from onmyoji_helper.domain.models import CropOffset, DraftPhase, LLMAdviceResult
from onmyoji_helper.domain.public_demo_data import PUBLIC_DEMO_MULTI_SHORTS
from onmyoji_helper.infra.capture_engine import crop_black_borders, crop_video_viewport
from onmyoji_helper.infra.model_lifecycle import ModelLifecycleManager
from onmyoji_helper.ui.hud_overlay import BattleOverlayUI
from onmyoji_helper.ui.main_window import MODE_COLORS, OnmyojiHelperUI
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
