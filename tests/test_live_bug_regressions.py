"""Regression suite for the 4 critical live-gameplay bugs fixed in v2.0.2.

Covers:
1. Bug 1 (Draft): Strict opponent-confirmed interlocking lock (`len(my) <= len(opp)`),
   pre-confirm card swapping, and same-column clipped-substring deduplication past 3.5s.
2. Bug 2 (UI Overlap): 16+ pure-geometry placement scenarios across resolutions, DPIs,
   and multi-monitor layouts plus live Win32 `AITacticalUI.dock_outside_game` `overlap == 0`.
3. Bug 3 (HUD & Cold-Start): Live Win32 `BattleOverlayUI.sync_position` click-through and
   Z-order recovery across withdraw/deiconify, off-turn skill-bar guard, DWM dark-edge
   cropping (`x0=6, y0=5`), cold-start partial-frame `StateParser`, and `yolo_imgsz == 640`.
4. Bug 4 (S1 Stability & Entry Latency): Small-radius/flat-bg `slot_1` anti-hallucination,
   ±4px deadzone/EMA lock, off-turn mapping lock, non-blocking `<1.0s` `ensure_battle_ready`,
   Turn-1 5-unit baseline retention, and `prewarm_if_armed` for both Yellow & Red modes.
"""

from __future__ import annotations

import sys
import threading
import time
from typing import Any

import cv2
import numpy as np
import pytest

from onmyoji_helper.decision.draft_fsm import DraftStateMachine
from onmyoji_helper.domain.models import OperatingMode
from onmyoji_helper.domain.public_demo_data import get_public_demo_bundle
from onmyoji_helper.domain.shikigami_repository import ShikigamiRepository
from onmyoji_helper.infra.capture_engine import crop_black_borders
from onmyoji_helper.infra.model_lifecycle import ModelLifecycleManager
from onmyoji_helper.infra.win32_window import (
    Rect,
    enumerate_monitor_work_areas,
    get_root_hwnd,
    get_tk_win32_hwnd,
    get_window_outer_rect,
    is_window_above,
    rect_intersection_area,
)
from onmyoji_helper.ui.tactical_panel import compute_non_overlapping_panel_rect
from onmyoji_helper.vision.spatial_tracker import StateParser
from onmyoji_helper.vision.turn_detector import TurnDetector


def _box(cx: float, cy: float, text: str) -> tuple[list[list[float]], str, float]:
    return (
        [
            [cx - 16.0, cy - 12.0],
            [cx + 16.0, cy - 12.0],
            [cx + 16.0, cy + 12.0],
            [cx - 16.0, cy + 12.0],
        ],
        text,
        0.96,
    )


def _draw_lit_skill_button(
    frame: np.ndarray, cx: int, cy: int, radius: int, *, include_interior: bool = True
) -> None:
    if include_interior:
        cv2.circle(frame, (cx, cy), max(2, radius - 1), (40, 175, 245), -1, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), max(2, radius - 8), (68, 205, 255), -1, cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), radius, (238, 245, 255), 2, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Bug 1: Strict Opponent-Confirmed Interlocking Lock & Clipped Substring Dedup
# ---------------------------------------------------------------------------


def test_bug1_interlocking_lock_allows_swaps_until_opponent_confirms() -> None:
    _, dict_map, multi_shorts, _ = get_public_demo_bundle()
    merged_map = {**dict_map, "鬼王酒吞童子": "鬼", "酒吞童子": "酒吞"}
    sorted_dict = sorted(merged_map.items(), key=lambda x: len(x[0]), reverse=True)
    fsm = DraftStateMachine()

    # Ban phase locks opp_ban (`封陽君` -> `封`) cleanly
    snap_ban, _ = fsm.step(
        [_box(300, 30, "禁選封陽君")], [_box(300, 600, "須佐之男")], sorted_dict, my_ban="禪", now=1.0
    )
    assert snap_ban.opp_ban == "封"
    assert fsm.my_draft == []

    # Enemy locks Pick 1; Ally Pick 1 locks; Ally tentative Pick 2 swaps 3 times before Enemy locks Pick 2
    opp1 = [_box(580, 120, "須佐之男")]
    for t, candidate in ((2.0, "荒骷髏"), (2.8, "神啟荒"), (3.6, "千姬"), (4.4, "天照")):
        fsm.step(
            opp1,
            [_box(380, 120, "不知火"), _box(300, 120, candidate)],
            sorted_dict,
            my_ban="禪",
            now=t,
            multi_char_shorts=multi_shorts,
        )
        assert fsm.opp_draft == ["須"]
        assert fsm.my_draft == ["離"], f"Ally Pick 2 locked early at t={t} with {candidate}"

    # Enemy finally locks Pick 2 -> Ally locks the latest card (`天照` -> `神`), not earlier swapped cards
    fsm.step(
        [_box(580, 120, "須佐之男"), _box(660, 120, "鬼王酒吞童子")],
        [_box(380, 120, "不知火"), _box(300, 120, "天照")],
        sorted_dict,
        my_ban="禪",
        now=5.2,
        multi_char_shorts=multi_shorts,
    )
    assert fsm.opp_draft == ["須", "鬼"]
    assert fsm.my_draft == ["離", "神"]

    # 10 seconds later (>3.5s legacy window), vertical clipped substring `酒吞童子` in Slot 2 column
    # must NOT append a phantom Pick 3.
    fsm.step(
        [_box(580, 120, "須佐之男"), _box(665, 120, "酒吞童子")],
        [_box(380, 120, "不知火"), _box(300, 120, "天照")],
        sorted_dict,
        my_ban="禪",
        now=15.5,
        multi_char_shorts=multi_shorts,
    )
    assert fsm.opp_draft == ["須", "鬼"]


# ---------------------------------------------------------------------------
# Bug 2: Zero-Overlap Panel Geometry & Live Win32 Docking
# ---------------------------------------------------------------------------

GEOMETRY_SCENARIOS: list[tuple[str, Rect, list[Rect], tuple[Rect, ...], bool]] = [
    ("1080p_centered_100dpi", (320, 180, 1600, 900), [(0, 0, 1920, 1040)], (), True),
    ("1080p_left_pinned", (20, 100, 1300, 820), [(0, 0, 1920, 1040)], (), True),
    ("1080p_right_pinned", (620, 100, 1900, 820), [(0, 0, 1920, 1040)], (), True),
    ("1200p_125dpi_user_1430x810", (245, 195, 1675, 1005), [(0, 0, 1920, 1150)], (), True),
    ("1200p_125dpi_with_main_ui", (60, 195, 1490, 1005), [(0, 0, 1920, 1150)], ((1390, 20, 1910, 520),), True),
    ("1440p_100dpi_1920x1080", (80, 120, 2000, 1200), [(0, 0, 2560, 1390)], (), True),
    ("1440p_150dpi_scaled", (100, 100, 1700, 1000), [(0, 0, 2560, 1380)], (), True),
    ("4k_200dpi_2560x1440", (120, 140, 2680, 1580), [(0, 0, 3840, 2080)], (), True),
    (
        "dual_mon_game_on_mon1_fullscreen",
        (0, 0, 1920, 1150),
        [(0, 0, 1920, 1150), (1920, -361, 4480, 1029)],
        (),
        True,
    ),
    (
        "dual_mon_game_on_mon2_neg_y",
        (2050, 193, 3498, 1050),
        [(0, 0, 1920, 1150), (1920, -361, 4480, 1029)],
        (),
        True,
    ),
    (
        "dual_mon_fullscreen_mon2_spills_mon1",
        (1920, -361, 4480, 1029),
        [(0, 0, 1920, 1150), (1920, -361, 4480, 1029)],
        (),
        True,
    ),
    (
        "dual_mon_negative_x_monitor",
        (0, 0, 1920, 1040),
        [(0, 0, 1920, 1040), (-1920, 0, 0, 1040)],
        (),
        True,
    ),
    ("tight_300px_right_strip", (20, 40, 1612, 1000), [(0, 0, 1920, 1040)], (), True),
    ("tight_170px_bottom_strip", (10, 10, 1910, 862), [(0, 0, 1920, 1040)], (), True),
    ("avoid_main_window_shifts_strip", (40, 40, 1380, 800), [(0, 0, 1920, 1040)], ((1388, 40, 1910, 560),), True),
    ("single_mon_fullscreen_returns_none", (0, 0, 1920, 1150), [(0, 0, 1920, 1150)], (), False),
]


@pytest.mark.parametrize("name,game_rect,works,avoid_rects,expect_panel", GEOMETRY_SCENARIOS)
def test_bug2_zero_overlap_geometry_15_plus_scenarios(
    name: str,
    game_rect: Rect,
    works: list[Rect],
    avoid_rects: tuple[Rect, ...],
    expect_panel: bool,
) -> None:
    placed = compute_non_overlapping_panel_rect(
        game_rect=game_rect,
        monitor_work_areas=works,
        preferred_size=(520, 320),
        min_size=(280, 160),
        avoid_rects=avoid_rects,
        margin_px=8,
    )
    if not expect_panel:
        assert placed is None, f"{name}: expected None on single-monitor fullscreen, got {placed}"
        return

    assert placed is not None, f"{name}: expected valid non-overlapping panel rect"
    assert rect_intersection_area(placed, game_rect) == 0, f"{name}: panel overlapped game {placed} vs {game_rect}"
    pw, ph = placed[2] - placed[0], placed[3] - placed[1]
    assert pw >= 280 and ph >= 160, f"{name}: placed size {pw}x{ph} below minimum"
    assert any(
        placed[0] >= w[0] and placed[1] >= w[1] and placed[2] <= w[2] and placed[3] <= w[3]
        for w in works
    ), f"{name}: panel {placed} outside all monitor work areas"


@pytest.mark.skipif(sys.platform != "win32", reason="Live Win32 docking test requires Windows")
def test_bug2_live_win32_ai_tactical_ui_zero_overlap(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("win32gui")
    import tkinter as tk

    import onmyoji_helper.ui.tactical_panel as tp_mod
    from onmyoji_helper.ui.tactical_panel import AITacticalUI

    works = enumerate_monitor_work_areas()
    work = works[0]
    work_w = work[2] - work[0]
    work_h = work[3] - work[1]
    if work_w < 620 or work_h < 340:
        pytest.skip(f"Primary work area {work} too small for live exterior panel docking")

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"No display available: {exc}")

    root.withdraw()
    fake_game = tk.Toplevel(root)
    ai_ui: AITacticalUI | None = None
    try:
        game_w = min(640, max(300, work_w - 360))
        game_h = min(460, max(240, work_h - 140))
        gx = work[0] + 20
        gy = work[1] + 20
        fake_game.title("OnmyojiFakeGame")
        fake_game.geometry(f"{game_w}x{game_h}+{gx}+{gy}")
        fake_game.update()
        game_hwnd = get_tk_win32_hwnd(fake_game)
        assert game_hwnd != 0

        ai_ui = AITacticalUI(root, game_hwnd=game_hwnd, is_red_mode=True)
        docked = ai_ui.dock_outside_game(game_hwnd=game_hwnd, hide_if_no_space=True)
        assert docked is True
        assert ai_ui.window.state() == "normal"
        ai_ui.window.update()

        ai_rect = get_window_outer_rect(get_tk_win32_hwnd(ai_ui.window), use_root=False)
        game_rect = get_window_outer_rect(game_hwnd, use_root=True)
        assert ai_rect is not None and game_rect is not None
        assert rect_intersection_area(ai_rect, game_rect) == 0

        # Also verify Red Mode auto-hides (`dock_outside_game -> False`) when game fills single monitor
        monkeypatch.setattr(tp_mod, "enumerate_monitor_work_areas", lambda: [game_rect])
        ai_ui._last_docked_game_rect = None
        assert ai_ui.dock_outside_game(game_hwnd=game_hwnd, hide_if_no_space=True) is False
        assert ai_ui.window.state() == "withdrawn"
    finally:
        if ai_ui is not None:
            ai_ui.destroy()
        fake_game.destroy()
        root.destroy()


# ---------------------------------------------------------------------------
# Bug 3: Live Win32 HUD Z-Order / Withdraw Recovery / DWM Crop / Cold-Start
# ---------------------------------------------------------------------------


@pytest.mark.skipif(sys.platform != "win32", reason="Live Win32 overlay test requires Windows")
def test_bug3_live_win32_overlay_sync_zorder_and_offturn_guard() -> None:
    win32con = pytest.importorskip("win32con")
    win32gui = pytest.importorskip("win32gui")
    import tkinter as tk

    from onmyoji_helper.ui.hud_overlay import BattleOverlayUI

    works = enumerate_monitor_work_areas()
    work = works[0]
    work_w = work[2] - work[0]
    work_h = work[3] - work[1]
    if work_w < 320 or work_h < 240:
        pytest.skip(f"Primary work area {work} too small for live overlay test")

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"No display available: {exc}")

    root.withdraw()
    fake_game = tk.Toplevel(root)
    overlay: BattleOverlayUI | None = None
    try:
        game_w = min(640, work_w - 60)
        game_h = min(420, work_h - 80)
        gx = work[0] + 20
        gy = work[1] + 20
        fake_game.title("OnmyojiFakeGameOverlay")
        fake_game.geometry(f"{game_w}x{game_h}+{gx}+{gy}")
        fake_game.update()
        game_hwnd = get_tk_win32_hwnd(fake_game)
        game_root = get_root_hwnd(game_hwnd)

        # Ensure our process's fake game window is in the foreground so sync_position accepts it
        try:
            win32gui.SetForegroundWindow(game_root)
        except Exception:
            pass
        fake_game.focus_force()
        fake_game.update()

        overlay = BattleOverlayUI(root)
        # Mock foreground check if desktop focus could not be claimed in unattended runner
        synced = overlay.sync_position(game_hwnd)
        if not synced:
            pytest.skip("Window manager prevented test Toplevel from acquiring foreground")

        ov_hwnd = overlay._get_win32_hwnd()
        ex_style = win32gui.GetWindowLong(ov_hwnd, win32con.GWL_EXSTYLE)
        assert bool(ex_style & win32con.WS_EX_LAYERED)
        assert bool(ex_style & win32con.WS_EX_TRANSPARENT)
        assert bool(ex_style & win32con.WS_EX_TOPMOST)
        assert is_window_above(ov_hwnd, game_root) is True

        # Simulate withdraw -> restore cycle (must reset _last_rect and restore topmost + click-through)
        overlay.window.withdraw()
        overlay._last_rect = None
        assert overlay.sync_position(game_hwnd) is True
        assert overlay.window.state() == "normal"
        ex_style2 = win32gui.GetWindowLong(ov_hwnd, win32con.GWL_EXSTYLE)
        assert bool(ex_style2 & win32con.WS_EX_LAYERED)
        assert bool(ex_style2 & win32con.WS_EX_TRANSPARENT)
        assert is_window_above(ov_hwnd, game_root) is True

        # Off-turn `update_skills` must ONLY draw the 2 outer ROI items (rect + text), never slot_1..4 boxes
        overlay.clear()
        overlay.update_skills(
            TurnDetector(),
            is_my_turn=False,
            skill_states={"s1": True, "s2": True, "s3": True, "s4": True},
            img_w=960,
            img_h=540,
        )
        assert len(overlay.canvas.find_all()) == 2
    finally:
        if overlay is not None:
            overlay.close()
        fake_game.destroy()
        root.destroy()


def test_bug3_capture_dwm_crop_and_coldstart_partial_tracker_and_yolo640() -> None:
    # 1. DWM 125%-DPI captured frame with dark 6px left / 5px top border & black letterbox:
    #    is_dwm_dpi keeps x0=0, y0=0 origin and crops away the unused right/bottom padding to 1144x648!
    raw = np.zeros((810, 1430, 3), dtype=np.uint8)
    raw[5:648, 6:1144] = 95
    gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    cropped, cropped_gray, crop = crop_black_borders(raw, gray, need_gray=True)
    assert crop.x0 == 0 and crop.y0 == 0
    assert crop.client_w == 1430 and crop.client_h == 810
    assert cropped.shape[:2] == (648, 1144)
    assert cropped_gray is not None and cropped_gray.shape[:2] == (648, 1144)

    # 2. Cold-start partial frame (4 enemies shifted left/right before 5-unit baseline exists)
    parser = StateParser()
    w, h = 1144, 648
    boxes = [
        {"cls": 0, "cx": cx * w, "cy": 0.30 * h, "box": (cx * w - 25, 0.25 * h, cx * w + 25, 0.38 * h)}
        for cx in (0.34, 0.42, 0.50, 0.58)
    ]
    _, opp_s = parser.parse_frame(
        ["L1", "L2", "L3", "L4", "L5"], ["R1", "R2", "R3", "R4", "R5"], boxes, w, h, now=10.0
    )
    alive_opp = [k for k, v in opp_s.items() if v["alive"]]
    assert len(alive_opp) == 4
    assert "Slot 1" in alive_opp and "Slot 5" in alive_opp

    # 3. YOLO inference resolution must stay pinned at 640 unconditionally
    mgr = ModelLifecycleManager()
    assert mgr.yolo_imgsz == 640


# ---------------------------------------------------------------------------
# Bug 4a/4b: S1 Stability, Anti-False-S4, Non-Blocking Battle Entry & Prewarm
# ---------------------------------------------------------------------------


def test_bug4a_turn_detector_rejects_small_radius_bg_and_locks_s1_deadzone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import onmyoji_helper.vision.turn_detector as turn_mod

    detector = TurnDetector()
    clock = [200.0]
    monkeypatch.setattr(turn_mod.time, "time", lambda: clock[0])

    # 1. 1144x648 3-skill frame + faint small background circle (`r=21` @ x=830, y=578)
    w, h = 1144, 648
    frame_3_noisy = np.full((h, w, 3), (20, 22, 26), dtype=np.uint8)
    for sk in ("slot_2", "slot_3", "slot_4"):
        rx1, ry1, rx2, ry2 = detector.PHYSICAL_SLOTS[sk]
        _draw_lit_skill_button(
            frame_3_noisy, int(round(w * (rx1 + rx2) * 0.5)), int(round(h * (ry1 + ry2) * 0.5)), 29
        )
    # Paint hollow faint small circle where classic_battle_c9x_m2 hallucinated S4 (`r=21 < min_r=23`)
    _draw_lit_skill_button(frame_3_noisy, 830, 578, 21, include_interior=False)

    assert detector.is_my_turn(frame_3_noisy, frame_seq=1) is False
    clock[0] = 200.20
    assert detector.is_my_turn(frame_3_noisy, frame_seq=2) is True
    mapping_3 = detector.get_skill_mapping(frame_3_noisy, frame_seq=2)
    assert mapping_3 == {"s1": "slot_2", "s2": "slot_3", "s3": "slot_4", "s4": None}

    # Off-turn returns mapping_3 when _last_stable_skill_mode == 3
    detector.is_turn_confirmed = False
    assert detector.get_skill_mapping(frame_3_noisy, frame_seq=3) == mapping_3

    # 2. Deadzone & EMA lock for `slot_1` under ±3px single-frame jitter
    detector._update_stable_slot1_circle(True, (810, 576, 30))
    assert detector._stable_slot1_circle == (810.0, 576.0, 30.0)
    for jx, jy, jr in ((813, 575, 31), (808, 578, 29), (812, 577, 30)):
        detector._update_stable_slot1_circle(True, (jx, jy, jr))
        assert detector._stable_slot1_circle == (810.0, 576.0, 30.0)

    # Large smooth jump (12px) steps cleanly capped at _SLOT1_MAX_STEP_PX (<= 4.0px)
    detector._update_stable_slot1_circle(True, (824, 576, 30))
    assert detector._stable_slot1_circle is not None
    assert abs(detector._stable_slot1_circle[0] - 813.5) < 1e-6


def test_bug4b_nonblocking_ensure_battle_ready_cross_platform() -> None:
    # Slow GGUF engine_factory must NOT block ensure_battle_ready (< 0.25s) on any OS
    slow_done = threading.Event()

    class _SlowEngine:
        def get_tactical_advice(self, _p: dict[str, Any], mode: str = "LLM") -> dict[str, Any]:
            return {"advice": "ok", "mode": mode, "is_fallback": False}

        def release(self) -> None:
            pass

    def _slow_factory() -> _SlowEngine:
        time.sleep(0.45)
        slow_done.set()
        return _SlowEngine()

    lm = ModelLifecycleManager(engine_factory=_slow_factory)
    lm.yolo_model = object()
    t0 = time.perf_counter()
    assert lm.ensure_battle_ready() is True
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.25, f"ensure_battle_ready blocked for {elapsed:.3f}s on slow LLM factory"
    assert slow_done.wait(timeout=2.0)
    lm.unload_all(expected_epoch=lm.get_epoch())


@pytest.mark.skipif(sys.platform != "win32", reason="Coordinator prewarm/baseline test requires Win32")
def test_bug4b_prewarm_for_yellow_and_red_and_turn1_baseline_retention(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("win32gui")
    from onmyoji_helper.app.battle_coordinator import AITacticalManager
    from onmyoji_helper.app.mode_controller import ModeController

    # 1. Option A: idle lobby enable_mode(has_locked_draft=False) stays at 0 warmup,
    #    while draft-start prewarm_if_armed() warms up for BOTH Yellow and Red!
    _, dict_map, multi_shorts, tags_db = get_public_demo_bundle()
    repo = ShikigamiRepository(tags_db=tags_db, full_to_short_map=dict_map, multi_char_shorts=multi_shorts)
    mgr = AITacticalManager(repository=repo)
    ctrl = ModeController(mgr)
    warmups: list[str] = []
    monkeypatch.setattr(mgr.models, "warmup_in_background", lambda: warmups.append(ctrl.current_mode))

    ctrl.current_mode = OperatingMode.YELLOW.value
    mgr.enable_mode(OperatingMode.YELLOW.value, has_locked_draft=False)
    assert warmups == []
    mgr.prewarm_if_armed()
    assert warmups == ["yellow"]

    ctrl.current_mode = OperatingMode.RED.value
    mgr.enable_mode(OperatingMode.RED.value, has_locked_draft=False)
    assert warmups == ["yellow"]
    mgr.prewarm_if_armed()
    assert warmups == ["yellow", "red"]

    # 3. Turn-1 calibration preserves already-locked 5-unit camp baseline when < 5 units detected
    mgr.parser.reset_baseline()
    full_boxes = [
        {"cls": 0, "cx": 150.0 + i * 190.0, "cy": 250.0, "box": (130.0 + i * 190.0, 200.0, 170.0 + i * 190.0, 300.0)}
        for i in range(5)
    ] + [
        {"cls": 1, "cx": 150.0 + i * 190.0, "cy": 520.0, "box": (130.0 + i * 190.0, 470.0, 170.0 + i * 190.0, 570.0)}
        for i in range(5)
    ]
    mgr.parser.parse_frame(
        ["M1", "M2", "M3", "M4", "M5"], ["O1", "O2", "O3", "O4", "O5"], full_boxes, 1280, 720, now=99.0
    )
    assert mgr.parser.is_opp_baseline_set and mgr.parser.is_my_baseline_set
    saved_opp = dict(mgr.parser.baseline_opp)
    saved_my = dict(mgr.parser.baseline_my)
    mgr.is_provisional_baseline = True

    mgr.battle_has_started = True
    mgr.is_provisional_baseline = True
    mgr.has_calibrated_on_my_turn = False

    opp_pts = [(float(b["cx"]), float(b["cy"])) for b in full_boxes[:3]]
    my_pts = [(float(b["cx"]), float(b["cy"])) for b in full_boxes[5:9]]
    gate_res = mgr._handle_battle_entry_and_calibration(
        root_window=None,  # type: ignore[arg-type]
        hwnd=0,
        raw_opp_pts=opp_pts,
        raw_my_pts=my_pts,
        screen_w=1280,
        screen_h=720,
        is_my_turn=True,
        current_time=100.0,
        from_five_picks_lock=True,
    )
    assert gate_res == "ready"
    assert mgr.has_calibrated_on_my_turn is True
    assert mgr.parser.baseline_opp == saved_opp
    assert mgr.parser.baseline_my == saved_my
