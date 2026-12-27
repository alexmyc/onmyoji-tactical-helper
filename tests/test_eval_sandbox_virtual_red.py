"""Regression & Isolation Tests for HR Evaluation Sandbox (`v2.1.1`), Virtual Red Mode & Capture."""

from __future__ import annotations

import builtins
import sys
import tkinter as tk
from typing import Any

import cv2
import numpy as np
import pytest

from onmyoji_helper.app.battle_coordinator import AITacticalManager
from onmyoji_helper.automation.battle_executor import AutoBattleExecutor
from onmyoji_helper.automation.coordinate_mapper import MappedScreenPoint
from onmyoji_helper.domain.models import PipelineTelemetrySnapshot, VirtualActionRecord
from onmyoji_helper.domain.public_demo_data import get_public_demo_bundle
from onmyoji_helper.domain.shikigami_repository import ShikigamiRepository
from onmyoji_helper.infra.capture_engine import crop_video_viewport
from onmyoji_helper.vision.draft_ocr_scanner import DraftOcrScanner
from onmyoji_helper.vision.onmyoji_spatial_addon import (
    detect_weightless_combat_boxes,
    estimate_onmyoji_positions,
)
from onmyoji_helper.vision.spatial_tracker import StateParser


def _stub_mapper(hwnd: int, ix: float, iy: float, iw: int, ih: int) -> MappedScreenPoint:
    return int(round(ix)), int(round(iy)), (0, 0, iw, ih)


def _sample_combat_data() -> tuple[dict[str, str | None], dict[str, tuple[float, float, float, float]], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    mapping = {"s1": "slot_1", "s2": "slot_2", "s3": "slot_3", "s4": None}
    slots = {
        "slot_1": (0.72, 0.80, 0.78, 0.92),
        "slot_2": (0.80, 0.80, 0.86, 0.92),
        "slot_3": (0.88, 0.80, 0.95, 0.92),
    }
    my_status = {
        "Slot 1": {"name": "葛", "alive": True, "pos": (220, 440)},
        "Slot 2": {"name": "帝", "alive": True, "pos": (380, 460)},
        "Slot 3": {"name": "骷", "alive": True, "pos": (540, 470)},
        "Slot 4": {"name": "閻", "alive": True, "pos": (710, 455)},
        "Slot 5": {"name": "連", "alive": True, "pos": (870, 435)},
    }
    opp_status = {
        "Slot 1": {"name": "玲", "alive": True, "pos": (420, 210)},
        "Slot 2": {"name": "SP桃", "alive": True, "pos": (520, 195)},
        "Slot 3": {"name": "葛", "alive": True, "pos": (635, 190)},
        "Slot 4": {"name": "酒吞", "alive": True, "pos": (745, 205)},
        "Slot 5": {"name": "季", "alive": True, "pos": (860, 225)},
    }
    return mapping, slots, my_status, opp_status


def test_virtual_red_executor_hard_blocks_all_physical_clicks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`sandbox_virtual_mode=True` must guarantee `0` OS clicks even across all skill paths."""
    physical_trap_calls: list[tuple[Any, ...]] = []

    def _forbidden_click(*args: Any, **kwargs: Any) -> bool:
        physical_trap_calls.append((args, kwargs))
        raise AssertionError("Physical SendInput click MUST never execute in sandbox_virtual_mode!")

    monkeypatch.setattr(
        "onmyoji_helper.automation.battle_executor.perform_humanized_click",
        _forbidden_click,
    )

    executor = AutoBattleExecutor(
        min_turn_cooldown=0.0,
        retry_cooldown_range=(0.0, 0.0),
        client_to_screen_fn=_stub_mapper,
        foreground_checker=lambda _hwnd: True,
        sandbox_virtual_mode=True,
    )
    mapping, slots, my_status, opp_status = _sample_combat_data()

    # 1. Single-target Enemy S3
    executor.observe_turn_state(True)
    ok_st, msg_st = executor.execute_turn_action(
        hwnd=101,
        img_w=1280,
        img_h=720,
        active_shiki_name="閻",
        chosen_skill="S3",
        scope="敵方單體",
        target_slot="Slot 1",
        target_name="玲",
        target_is_enemy=True,
        available_skills={"s1": True, "s2": False, "s3": True, "s4": False},
        skill_mapping=mapping,
        physical_slots=slots,
        my_status=my_status,
        opp_status=opp_status,
        frame_latency_ms=4.2,
    )
    assert ok_st is True
    assert "SANDBOX DRY-RUN: Physical Click Blocked" in msg_st
    assert executor.last_virtual_action is not None
    assert executor.last_virtual_action.physical_clicks == 0
    assert executor.last_virtual_action.chosen_skill == "S3"
    assert executor.last_virtual_action.target_slot == "Slot 1"
    assert executor.last_virtual_action.latency_ms == pytest.approx(4.2)

    # 2. Enemy AoE S3 + Ally Buff fallback + Orb-Shortage S1 fallback
    executor.observe_turn_state(False)
    executor.observe_turn_state(True)
    ok_aoe, msg_aoe = executor.execute_turn_action(
        hwnd=101,
        img_w=1280,
        img_h=720,
        active_shiki_name="神荒",
        chosen_skill="S3",
        scope="敵方全體",
        target_slot=None,
        target_name="敵方全體",
        target_is_enemy=True,
        available_skills={"s1": True, "s2": False, "s3": True, "s4": False},
        skill_mapping=mapping,
        physical_slots=slots,
        my_status=my_status,
        opp_status=opp_status,
        frame_latency_ms=3.1,
    )
    assert ok_aoe is True and "SANDBOX DRY-RUN: Physical Click Blocked" in msg_aoe

    executor.observe_turn_state(False)
    executor.observe_turn_state(True)
    ok_fb, _ = executor.execute_turn_action(
        hwnd=101,
        img_w=1280,
        img_h=720,
        active_shiki_name="SP06",
        chosen_skill="S3",
        scope="敵方單體",
        target_slot="Slot 1",
        target_name="玲",
        target_is_enemy=True,
        available_skills={"s1": True, "s2": False, "s3": False, "s4": False},
        skill_mapping=mapping,
        physical_slots=slots,
        my_status=my_status,
        opp_status=opp_status,
        frame_latency_ms=2.8,
    )
    assert ok_fb is True
    assert executor.last_virtual_action is not None
    assert executor.last_virtual_action.chosen_skill == "S1"
    assert "Fallback" in executor.last_virtual_action.rule_reason

    # 3. Single-target with no alive target still aborts pre-click cleanly
    dead_opp = {k: {"name": v["name"], "alive": False, "pos": (0, 0)} for k, v in opp_status.items()}
    executor.observe_turn_state(False)
    executor.observe_turn_state(True)
    ok_empty, _ = executor.execute_turn_action(
        hwnd=101,
        img_w=1280,
        img_h=720,
        active_shiki_name="閻",
        chosen_skill="S3",
        scope="敵方單體",
        target_slot="Slot 1",
        target_name="玲",
        target_is_enemy=True,
        available_skills={"s1": True, "s2": False, "s3": True, "s4": False},
        skill_mapping=mapping,
        physical_slots=slots,
        my_status=my_status,
        opp_status=dead_opp,
    )
    assert ok_empty is False

    # 4. Normalized toggle clicks are also hard-blocked
    assert executor.click_normalized_point(101, 0.05, 0.92, 1280, 720) is False
    assert executor.physical_clicks_count == 0
    assert executor.virtual_clicks_count == 3
    assert physical_trap_calls == []


def test_live_executor_default_unchanged_by_sandbox_flag() -> None:
    """Default `AutoBattleExecutor()` (`sandbox_virtual_mode=False`) keeps live dispatch intact."""
    dispatched: list[tuple[str, int, int]] = []
    executor = AutoBattleExecutor(
        min_turn_cooldown=0.0,
        retry_cooldown_range=(0.0, 0.0),
        target_jitter_px=0.0,
        skill_jitter_px=0.0,
        reaction_delay_range=(0.0, 0.0),
        inter_click_delay_range=(0.0, 0.0),
        input_backend=lambda action, x, y: dispatched.append((action, x, y)) or True,
        foreground_checker=lambda _hwnd: True,
        client_to_screen_fn=_stub_mapper,
        uipi_checker=lambda _hwnd: False,
    )
    assert executor.sandbox_virtual_mode is False
    mapping, slots, my_status, opp_status = _sample_combat_data()
    executor.observe_turn_state(True)
    ok, msg = executor.execute_turn_action(
        hwnd=101,
        img_w=1280,
        img_h=720,
        active_shiki_name="閻",
        chosen_skill="S3",
        scope="敵方單體",
        target_slot="Slot 1",
        target_name="玲",
        target_is_enemy=True,
        available_skills={"s1": True, "s2": False, "s3": True, "s4": False},
        skill_mapping=mapping,
        physical_slots=slots,
        my_status=my_status,
        opp_status=opp_status,
        skip_initial_reaction_sleep=True,
    )
    assert ok is True
    assert "[紅色全自動]" in msg
    assert len(dispatched) == 2
    assert executor.physical_clicks_count == 2
    assert executor.virtual_clicks_count == 0


def test_weightless_combat_detector_feeds_state_parser_and_rejects_flat() -> None:
    """Weightless detector recovers 5v5 slots + back-row Onmyoji bounds while rejecting flat screens."""
    blank = np.full((720, 1280, 3), 24, dtype=np.uint8)
    assert detect_weightless_combat_boxes(blank, is_my_turn=False) == []

    synth = np.zeros((720, 1280, 3), dtype=np.uint8)
    synth[:, :] = (32, 28, 30)
    # Draw synthetic combat silhouettes & red/cyan HP bars near enemy and ally anchors
    for ax in (0.48, 0.57, 0.66, 0.75, 0.84):
        px, py = int(ax * 1280), int(0.39 * 720)
        cv2.circle(synth, (px, py), 24, (190, 170, 160), -1)
        cv2.rectangle(synth, (px - 22, py - 48), (px + 22, py - 38), (30, 35, 240), -1)
    for ax in (0.130, 0.315, 0.495, 0.665, 0.835):
        px, py = int(ax * 1280), int(0.66 * 720)
        cv2.circle(synth, (px, py), 28, (200, 210, 190), -1)
        cv2.rectangle(synth, (px - 26, py - 56), (px + 26, py - 44), (240, 210, 30), -1)

    boxes = detect_weightless_combat_boxes(synth, is_my_turn=False)
    assert len(boxes) == 10
    opp_boxes = [b for b in boxes if b["cls"] == 0]
    my_boxes = [b for b in boxes if b["cls"] == 1]
    assert len(opp_boxes) == 5 and len(my_boxes) == 5

    parser = StateParser()
    my_st, opp_st = parser.parse_frame(
        ["葛", "帝", "骷", "閻", "連"],
        ["玲", "SP桃", "葛", "酒吞", "季"],
        boxes,
        screen_width=1280,
        screen_height=720,
    )
    assert sum(1 for info in my_st.values() if info["alive"]) == 5
    assert sum(1 for info in opp_st.values() if info["alive"]) == 5

    onm = estimate_onmyoji_positions(my_st, opp_st, 1280, 720)
    assert onm.ally_pos is not None and onm.opp_pos is not None


def test_crop_video_viewport_browser_vs_fullscreen() -> None:
    """Browser YouTube pages crop cleanly to the 16:9 video rectangle; fullscreen frames stay 1:1."""
    # 1. Fullscreen 1280x720 noisy gameplay frame must stay 1:1 untouched
    rng = np.random.default_rng(7)
    full_bgr = rng.integers(35, 225, size=(720, 1280, 3), dtype=np.uint8)
    full_gray = cv2.cvtColor(full_bgr, cv2.COLOR_BGR2GRAY)
    out_fs, _, crop_fs = crop_video_viewport(full_bgr, full_gray, window_title="YouTube - Google Chrome")
    assert out_fs.shape == (720, 1280, 3)
    assert crop_fs.x0 == 0 and crop_fs.y0 == 0

    # 2. Chrome dark-mode YouTube watch frame (1600x960 browser enclosing a 16:9 video at (48..1168, 120..750))
    page = np.full((960, 1600, 3), (18, 18, 18), dtype=np.uint8)
    # Top chrome bar
    page[0:105, :] = (36, 36, 38)
    cv2.line(page, (0, 105), (1600, 105), (65, 65, 70), 2)
    # Active 16:9 gameplay video region
    vid_patch = rng.integers(30, 235, size=(630, 1120, 3), dtype=np.uint8)
    page[120:750, 48:1168] = vid_patch
    # Faint title row below a blank gap
    page[785:805, 48:460] = (90, 90, 95)

    page_gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    out_br, _, crop_br = crop_video_viewport(page, page_gray, window_title="YouTube - Google Chrome")
    assert out_br.shape[1] < 1600 and out_br.shape[0] < 960
    assert abs(out_br.shape[1] - 1120) <= 60
    assert abs(out_br.shape[0] - 630) <= 50
    assert abs(crop_br.x0 - 48) <= 35
    assert abs(crop_br.y0 - 120) <= 35
    assert crop_br.client_w == 1600 and crop_br.client_h == 960

    # 3. Light-mode Theater YouTube watch frame (dark header + full-width player + pure-white description + scrollbar)
    th = np.full((640, 1024, 3), 255, dtype=np.uint8)
    th[0:44, :1012] = (15, 15, 15)
    th[44:470, :1012] = rng.integers(30, 220, size=(426, 1012, 3), dtype=np.uint8)
    th[470:473, :1012] = (20, 20, 20)
    th[:, 1012:1024] = (225, 225, 225)
    th_gray = cv2.cvtColor(th, cv2.COLOR_BGR2GRAY)
    out_th, _, crop_th = crop_video_viewport(th, th_gray, window_title="YouTube - Google Chrome")
    assert crop_th.y0 >= 40 and crop_th.x0 == 0
    assert out_th.shape[1] == 1012 and 420 <= out_th.shape[0] <= 430


def test_draft_ocr_scanner_graceful_when_rapidocr_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DraftOcrScanner degrades silently to no-op mode if `rapidocr_onnxruntime` is absent."""
    real_import = builtins.__import__

    def _no_rapidocr(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "rapidocr_onnxruntime":
            raise ImportError("Simulated missing rapidocr_onnxruntime")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_rapidocr)
    scanner = DraftOcrScanner(known_tokens=["封陽君"])
    assert scanner.warmup() is False
    assert scanner.is_ocr_available is False

    frame = np.full((720, 1280, 3), 80, dtype=np.uint8)
    gray = np.full((720, 1280), 80, dtype=np.uint8)
    opp_res, my_res, did_run = scanner.scan_draft_rois(
        screen_color=frame,
        screen_gray=gray,
        is_active_state=True,
        has_locked_opp_ban=False,
        in_battle_five_picks=False,
        now=100.0,
    )
    assert opp_res == [] and my_res == []
    assert isinstance(did_run, bool)


def test_sandbox_coordinator_weightless_fallback_and_telemetry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`AITacticalManager(sandbox_mode=True)` runs without `best.pt`, emits telemetry, and logs 0 OS clicks."""
    _, dict_map, multi_shorts, tags_db = get_public_demo_bundle()
    repo = ShikigamiRepository(
        tags_db=tags_db,
        full_to_short_map=dict_map,
        multi_char_shorts=multi_shorts,
    )
    monkeypatch.setattr(
        "onmyoji_helper.app.battle_coordinator.resolve_asset_path",
        lambda fn: f"Z:/nonexistent/{fn}",
    )
    telemetry_events: list[PipelineTelemetrySnapshot] = []
    mgr = AITacticalManager(
        repository=repo,
        sandbox_mode=True,
        telemetry_callback=telemetry_events.append,
    )
    assert mgr.sandbox_mode is True
    assert mgr.auto_executor.sandbox_virtual_mode is True
    mgr.set_bound_window_title("Onmyoji PvP - YouTube - Chrome")
    assert mgr._bound_window_title == "Onmyoji PvP - YouTube - Chrome"
    assert mgr._vision_backend == "Weightless Geometric/CV"

    # Verify weightless detection + turn resolution produces virtual dry-run record with 0 physical clicks
    synth = np.full((720, 1280, 3), 36, dtype=np.uint8)
    for ax in (0.48, 0.57, 0.66, 0.75, 0.84):
        cv2.circle(synth, (int(ax * 1280), int(0.39 * 720)), 22, (190, 180, 170), -1)
    for ax in (0.130, 0.315, 0.495, 0.665, 0.835):
        cv2.circle(synth, (int(ax * 1280), int(0.66 * 720)), 26, (200, 210, 195), -1)
    boxes = detect_weightless_combat_boxes(synth, is_my_turn=True)
    my_st, opp_st = mgr.parser.parse_frame(
        ["葛", "帝", "骷", "閻", "連"],
        ["玲", "SP桃", "葛", "酒吞", "季"],
        boxes,
        screen_width=1280,
        screen_height=720,
    )
    mapping, slots, _, _ = _sample_combat_data()
    mgr.auto_executor.mapper = AutoBattleExecutor(
        client_to_screen_fn=_stub_mapper, sandbox_virtual_mode=True
    ).mapper
    mgr.auto_executor._foreground_checker = lambda _h: True
    mgr.auto_executor.observe_turn_state(True)
    ok, msg = mgr.auto_executor.execute_turn_action(
        hwnd=202,
        img_w=1280,
        img_h=720,
        active_shiki_name="閻",
        chosen_skill="S3",
        scope="敵方單體",
        target_slot="Slot 1",
        target_name="玲",
        target_is_enemy=True,
        available_skills={"s1": True, "s2": False, "s3": True, "s4": False},
        skill_mapping=mapping,
        physical_slots=slots,
        my_status=my_st,
        opp_status=opp_st,
        frame_latency_ms=1.9,
    )
    assert ok is True and "SANDBOX DRY-RUN: Physical Click Blocked" in msg
    assert mgr.auto_executor.physical_clicks_count == 0
    assert isinstance(telemetry_events, list)


@pytest.mark.skipif(sys.platform != "win32", reason="Win32 HUD & docking test requires Windows")
def test_sandbox_ui_telemetry_strip_and_virtual_hud_plan() -> None:
    """Win32 live check for `AITacticalUI(show_telemetry_strip=True)` and `BattleOverlayUI.draw_virtual_click_plan`."""
    pytest.importorskip("win32gui")
    from onmyoji_helper.infra.win32_window import enumerate_monitor_work_areas
    from onmyoji_helper.ui.hud_overlay import BattleOverlayUI
    from onmyoji_helper.ui.tactical_panel import AITacticalUI

    works = enumerate_monitor_work_areas()
    wx1, wy1, wx2, wy2 = works[0]
    gw = max(460, min(680, (wx2 - wx1) - 340))
    gh = max(320, min(420, (wy2 - wy1) - 180))

    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("No interactive GUI display available for Tkinter Win32 test")
    root.withdraw()
    fake_target = tk.Toplevel(root)
    fake_target.title("YouTube Preview Window")
    fake_target.geometry(f"{gw}x{gh}+{wx1 + 20}+{wy1 + 20}")
    fake_target.update_idletasks()
    fake_target.update()
    target_hwnd = int(fake_target.winfo_id())

    ai_ui = AITacticalUI(
        root,
        game_hwnd=target_hwnd,
        is_red_mode=True,
        show_telemetry_strip=True,
    )
    ov_ui = BattleOverlayUI(root)
    try:
        assert ai_ui.show_telemetry_strip is True
        assert ai_ui.lbl_telemetry_top is not None
        snap = PipelineTelemetrySnapshot(
            mode="virtual_red",
            frame_ms=5.4,
            vision_backend="Weightless Geometric/CV",
            is_my_turn=True,
            virtual_clicks=2,
            physical_clicks=0,
        )
        ai_ui.update_telemetry(snap)
        root.update_idletasks()
        assert "VIRTUAL_RED" in ai_ui.lbl_telemetry_top.cget("text")
        assert "5.4 ms" in ai_ui.lbl_telemetry_top.cget("text")

        shown = ov_ui.sync_position(target_hwnd, allow_background_target=True)
        assert shown is True
        vrec = VirtualActionRecord(
            timestamp=1000.0,
            actor_name="閻",
            active_slot="Slot 4",
            chosen_skill="S3",
            skill_scope="敵方單體",
            target_slot="Slot 1",
            target_name="玲",
            target_is_enemy=True,
            skill_img_pos=(920.0, 620.0),
            target_img_pos=(420.0, 210.0),
            rule_reason="Priority Enemy Single-Target",
            latency_ms=5.4,
            physical_clicks=0,
        )
        ov_ui.draw_virtual_click_plan(
            virtual_action=vrec,
            img_w=1280,
            img_h=720,
            show_sandbox_banner=True,
        )
        root.update_idletasks()
        assert len(ov_ui.canvas.find_all()) >= 6
    finally:
        ov_ui.close()
        ai_ui.destroy()
        fake_target.destroy()
        root.destroy()


def test_unload_cancels_pending_async_llm_load(monkeypatch: pytest.MonkeyPatch) -> None:
    """`v2.1.1` Fix #1: `unload_all()` cancels in-flight async GGUF loads cleanly without deadlock."""
    import threading
    import time

    from onmyoji_helper.infra.model_lifecycle import ModelLifecycleManager

    started = threading.Event()
    allow_finish = threading.Event()
    created: list[Any] = []
    factory_calls = [0]

    class _SlowEngine:
        def __init__(self, should_fail_release: bool = False) -> None:
            self.llm = object()
            self.released = False
            self.should_fail_release = should_fail_release
            created.append(self)

        def get_tactical_advice(self, payload: dict[str, Any], mode: str = "LLM") -> dict[str, Any]:
            return {"advice": "ok", "mode": mode, "is_fallback": False}

        def release(self) -> None:
            self.released = True
            self.llm = None
            if self.should_fail_release:
                raise RuntimeError("Simulated release cleanup failure")

    def _blocking_factory() -> _SlowEngine:
        factory_calls[0] += 1
        started.set()
        assert allow_finish.wait(timeout=3.0)
        return _SlowEngine()

    lm = ModelLifecycleManager(engine_factory=_blocking_factory)
    monkeypatch.setattr(lm, "purge_cuda_cache", lambda: None)
    monkeypatch.setattr("onmyoji_helper.infra.model_lifecycle.trim_process_memory", lambda: None)

    # 1. Start async LLM load, then trigger unload_all(expected_epoch) while factory() is blocked
    stale_epoch = lm.get_epoch()
    lm.ensure_llm_loaded_async()
    assert started.wait(timeout=2.0) is True
    assert lm.unload_all(expected_epoch=stale_epoch) is False  # No attached object yet, STILL bumps epoch!
    assert lm.get_epoch() > stale_epoch

    # Unblock slow factory -> stale engine MUST be released and NEVER mounted
    allow_finish.set()
    deadline = time.perf_counter() + 3.0
    while time.perf_counter() < deadline:
        if created and created[0].released and not lm._llm_loading:
            break
        time.sleep(0.01)

    assert factory_calls[0] == 1
    assert created[0].released is True
    assert lm.tactical_engine is None
    assert lm.has_active_gpu_llm() is False

    # 2. Epoch bump / abort before factory() prevents factory() from running at all
    pre_calls = [0]
    abort_checks = [0]

    def _guarded_abort() -> bool:
        abort_checks[0] += 1
        return abort_checks[0] >= 2

    def _never_factory() -> _SlowEngine:
        pre_calls[0] += 1
        return _SlowEngine()

    lm2 = ModelLifecycleManager(engine_factory=_never_factory)
    monkeypatch.setattr(lm2, "purge_cuda_cache", lambda: None)
    monkeypatch.setattr("onmyoji_helper.infra.model_lifecycle.trim_process_memory", lambda: None)
    lm2.ensure_llm_loaded_async(should_abort_fn=_guarded_abort)
    deadline2 = time.perf_counter() + 2.0
    while time.perf_counter() < deadline2 and lm2._llm_loading:
        time.sleep(0.01)
    assert pre_calls[0] == 0
    assert lm2.tactical_engine is None

    # 3. Release exception is captured cleanly into last_release_error without propagating
    bad_engine_llm = _SlowEngine(should_fail_release=True)
    lm._lifecycle_epoch += 1
    lm.tactical_engine = bad_engine_llm
    assert lm.unload_llm(expected_epoch=lm.get_epoch()) is True
    assert lm.tactical_engine is None
    assert lm.last_release_error is not None and "Simulated release cleanup failure" in lm.last_release_error

    bad_engine_all = _SlowEngine(should_fail_release=True)
    lm._lifecycle_epoch += 1
    lm.tactical_engine = bad_engine_all
    assert lm.unload_all(expected_epoch=lm.get_epoch()) is True
    assert lm.tactical_engine is None
    assert lm.last_release_error is not None and "Simulated release cleanup failure" in lm.last_release_error


def test_capture_engine_occlusion_guard_blocks_occluded_imagegrab(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`v2.1.1` Fix #3a: Occluded browser falls back cleanly to warning & skips ImageGrab capture."""
    import onmyoji_helper.infra.capture_engine as cap_mod
    from onmyoji_helper.infra.capture_engine import OCCLUDED_BROWSER_WARNING, CaptureEngine

    h, w = 240, 400
    flat_bgra = np.zeros((h, w, 4), dtype=np.uint8).tobytes()

    class _FakeBitmap:
        def CreateCompatibleBitmap(self, *_args: Any) -> None:
            pass

        def GetBitmapBits(self, _as_bytes: bool) -> bytes:
            return flat_bgra

        def GetHandle(self) -> int:
            return 11

    class _FakeDC:
        def CreateCompatibleDC(self) -> _FakeDC:
            return self

        def SelectObject(self, _obj: Any) -> None:
            pass

        def BitBlt(self, *_args: Any) -> None:
            pass

        def GetSafeHdc(self) -> int:
            return 22

        def DeleteDC(self) -> None:
            pass

    class _FakeWin32UI:
        def CreateDCFromHandle(self, _hdc: int) -> _FakeDC:
            return _FakeDC()

        def CreateBitmap(self) -> _FakeBitmap:
            return _FakeBitmap()

    top_hwnd_at_point = [999]  # Other foreground window covering center initially
    grab_calls = [0]

    class _FakeWin32Gui:
        def IsWindow(self, _h: int) -> bool:
            return True

        def GetClientRect(self, _h: int) -> tuple[int, int, int, int]:
            return (0, 0, w, h)

        def GetDC(self, _h: int) -> int:
            return 33

        def ReleaseDC(self, _h: int, _dc: int) -> None:
            pass

        def DeleteObject(self, _h: int) -> None:
            pass

        def ClientToScreen(self, _h: int, _pt: tuple[int, int]) -> tuple[int, int]:
            return (100, 100)

        def GetAncestor(self, hwnd: int, _flag: int) -> int:
            return hwnd

        def WindowFromPoint(self, _pt: tuple[int, int]) -> int:
            return top_hwnd_at_point[0]

        def GetWindowText(self, hwnd: int) -> str:
            return "Other Foreground App" if hwnd != 101 else "YouTube - Chrome"

    class _FakeWin32Con:
        SRCCOPY = 1
        GA_ROOT = 2

    class _FakeImageGrab:
        @staticmethod
        def grab(bbox: tuple[int, int, int, int], all_screens: bool = True) -> np.ndarray:
            grab_calls[0] += 1
            rng = np.random.default_rng(19)
            return rng.integers(30, 220, size=(h, w, 3), dtype=np.uint8)

    class _NoPrintWindowCtypes:
        windll = None

    monkeypatch.setattr(cap_mod, "win32gui", _FakeWin32Gui())
    monkeypatch.setattr(cap_mod, "win32ui", _FakeWin32UI())
    monkeypatch.setattr(cap_mod, "win32con", _FakeWin32Con())
    monkeypatch.setattr(cap_mod, "ImageGrab", _FakeImageGrab())
    monkeypatch.setattr(cap_mod, "ctypes", _NoPrintWindowCtypes())

    engine = CaptureEngine()
    # 1. Occluded target window -> returns None, sets last_capture_occluded, does NOT call ImageGrab
    res_occ = engine.capture_frame(101, allow_dwm_fallback=True, window_title="YouTube - Chrome")
    assert res_occ is None
    assert engine.last_capture_occluded is True
    assert grab_calls[0] == 0
    assert "occluded" in OCCLUDED_BROWSER_WARNING.lower()

    # 2. Foreground unobstructed target window -> proceeds with ImageGrab cleanly
    top_hwnd_at_point[0] = 101
    res_ok = engine.capture_frame(101, allow_dwm_fallback=True, window_title="YouTube - Chrome")
    assert res_ok is not None
    assert engine.last_capture_occluded is False
    assert grab_calls[0] == 1


def test_capture_engine_linux_pygetwindow_not_implemented_safe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`v2.1.1` Fix #3b: Importing `capture_engine` on Linux where `pygetwindow` raises
    `NotImplementedError` completes cleanly without collection errors."""
    import importlib

    import onmyoji_helper.infra.capture_engine as cap_mod

    real_import = builtins.__import__

    def _linux_pygetwindow(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "pygetwindow" or name.startswith("win32"):
            raise NotImplementedError("PyGetWindow currently does not support Linux.")
        return real_import(name, *args, **kwargs)

    try:
        monkeypatch.setattr(builtins, "__import__", _linux_pygetwindow)
        reloaded = importlib.reload(cap_mod)
        assert reloaded.gw is None
        assert reloaded.CaptureEngine().find_windows() == []
    finally:
        monkeypatch.undo()
        importlib.reload(cap_mod)
