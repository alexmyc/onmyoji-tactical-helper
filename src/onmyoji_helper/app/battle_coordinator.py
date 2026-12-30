"""5v5 Real-Time Battle Coordinator for Onmyoji Tactical Helper.

Orchestrates screen capture, YOLOv8 spatial tracking, turn/skill geometric detection,
draft-avatar vs. action-bar template matching (`ActionBarDetector`), asynchronous Gemma-4
reasoning, click-through HUD presentation, and Red Mode skill-first auto-execution under
RLock-protected thread-safe session state.
"""

import ctypes
import logging
import os
import random
import threading
import time
import tkinter as tk
from collections import deque
from collections.abc import Callable
from typing import Any

import cv2
import numpy as np

from onmyoji_helper.automation.battle_executor import AutoBattleExecutor
from onmyoji_helper.decision.battle_context import BattleContextBuilder
from onmyoji_helper.decision.llm_engine import TacticalEngine
from onmyoji_helper.domain.models import (
    ONMYOJI_SLOT,
    UNKNOWN_SHIKIGAMI,
    AutoModeState,
    DeterministicActionPlan,
    LLMAdviceResult,
    OnmyojiSkillProfile,
    OnmyojiSpatialEstimate,
    OperatingMode,
    PipelineTelemetrySnapshot,
)
from onmyoji_helper.domain.shikigami_repository import ShikigamiRepository
from onmyoji_helper.infra.capture_engine import OCCLUDED_BROWSER_WARNING, CaptureEngine
from onmyoji_helper.infra.model_lifecycle import ModelLifecycleManager, TacticalEngineProtocol
from onmyoji_helper.infra.paths import resolve_asset_path
from onmyoji_helper.ui.battle_presenter import BattlePresenter
from onmyoji_helper.vision.action_bar_detector import ActionBarDetector
from onmyoji_helper.vision.auto_mode_detector import AutoModeButtonDetector
from onmyoji_helper.vision.draft_ocr_scanner import detect_settlement_screen_banner
from onmyoji_helper.vision.onmyoji_skill_badge import OnmyojiSkillBadgeDetector
from onmyoji_helper.vision.onmyoji_spatial_addon import (
    detect_weightless_combat_boxes,
    estimate_onmyoji_positions,
    separate_backrow_onmyoji_boxes,
)
from onmyoji_helper.vision.spatial_tracker import StateParser
from onmyoji_helper.vision.turn_detector import TurnDetector

win32gui: Any = None
try:
    import win32gui as _win32gui

    win32gui = _win32gui
except (ImportError, NotImplementedError, OSError):
    pass

logger = logging.getLogger("OnmyojiHelper")

_TurnActionPlan = DeterministicActionPlan


class AITacticalManager:
    """Thread-safe coordinator binding CV detectors, LLM/rule engines, HUD UI, and auto-executor."""

    POLL_MY_TURN: float = 0.20
    POLL_OPP_TURN: float = 0.35
    POLL_ENTRY_SETTLE: float = 0.20
    POST_DECISION_BUFFER_RANGE: tuple[float, float] = (1.0, 1.5)
    MAX_TURN_RETRIES: int = 5
    DRAFT_FADE_GRACE_SEC: float = 0.8
    PROVISIONAL_OPENING_DELAY_SEC: float = 1.2
    STEALTH_FALLBACK_DELAY_SEC: float = 2.8
    PARTIAL_CAMP_RESET_COOLDOWN_SEC: float = 2.5
    MY_TURN_MEAN_DRIFT_RATIO: float = 0.025
    MY_TURN_MAX_DRIFT_RATIO: float = 0.045
    BYPASS_TRIGGER_ATTEMPTS: int = 3
    MAX_BYPASS_PER_TURN: int = 1
    MAX_CONSECUTIVE_BYPASSES: int = 2
    BYPASS_MIN_DWELL_SEC: float = 0.85
    BYPASS_MAX_DWELL_SEC: float = 2.60
    BYPASS_RESTORE_WAIT_MAX_SEC: float = 3.0
    BYPASS_PENDING_RESTORE_MAX_SEC: float = 12.0
    BYPASS_CLICK_COOLDOWN_SEC: float = 0.85
    BYPASS_POST_RESTORE_COOLDOWN_SEC: float = 10.0
    BYPASS_AVATAR_ADVANCE_THRESH: float = 0.72
    MATCH_END_TOTAL_ZERO_SEC: float = 2.0
    MATCH_END_SINGLE_CAMP_WIPE_SEC: float = 2.0
    MATCH_END_HIDDEN_ZERO_SEC: float = 4.8
    FAST_SETTLE_PROBE_INTERVAL_SEC: float = 0.45
    FAST_SETTLE_MIN_CONFIDENCE: float = 0.45
    FAST_SETTLE_CENTER_SINGLE_CONF: float = 0.65
    FAST_SETTLE_CENTER_VOTE_WINDOW_SEC: float = 1.8
    COMBAT_CONFIRM_FRAMES: int = 2
    AUTO_MODE_MANUAL_RESTORE_WARN: str = "⚠️ 遊戲目前仍處於內建「自動」模式，請手動點擊左下角切回"
    AUTO_MODE_RESTORE_FAIL_WARN: str = "⚠️ 無法確認切回手動（遊戲可能仍在自動模式），已觸發安全降級"

    def __init__(
        self,
        repository: ShikigamiRepository | None = None,
        engine_factory: Callable[[], TacticalEngineProtocol] | None = None,
        sandbox_mode: bool = False,
        telemetry_callback: Callable[[PipelineTelemetrySnapshot], None] | None = None,
    ) -> None:
        self.sandbox_mode: bool = bool(sandbox_mode)
        self._telemetry_callback: Callable[[PipelineTelemetrySnapshot], None] | None = telemetry_callback
        self.models: ModelLifecycleManager = ModelLifecycleManager(
            engine_factory=engine_factory or TacticalEngine
        )
        self.repository: ShikigamiRepository | None = repository
        self.context_builder: BattleContextBuilder | None = None
        self.parser: StateParser = StateParser()
        self.turn_detector: TurnDetector = TurnDetector()
        self.action_bar_detector: ActionBarDetector = ActionBarDetector()
        self.onmyoji_badge_detector: OnmyojiSkillBadgeDetector = OnmyojiSkillBadgeDetector()
        self.auto_mode_detector: AutoModeButtonDetector = AutoModeButtonDetector()
        self.presenter: BattlePresenter = BattlePresenter()
        self.auto_executor: AutoBattleExecutor = AutoBattleExecutor(
            sandbox_virtual_mode=self.sandbox_mode
        )
        self.mode_controller: Any = None
        self._vision_backend: str = (
            "Weightless Geometric/CV" if self.sandbox_mode else "YOLOv8n (best.pt)"
        )
        self._virtual_action_history: deque[str] = deque(maxlen=4)
        self._bound_window_title: str = ""
        self._last_virtual_sig: tuple[Any, ...] | None = None

        self.session_lock: threading.RLock = threading.RLock()
        self._state_lock: threading.RLock = threading.RLock()
        self.model_ready_event: threading.Event = threading.Event()
        self._wake_event: threading.Event = threading.Event()
        self.battle_thread: threading.Thread | None = None
        self.root_window: tk.Tk | None = None

        self.user_closed: bool = False
        self.stop_requested: bool = False
        self.is_active_session: bool = False
        self.battle_has_started: bool = False
        self.show_overlay: bool = False
        self.auto_battle_enabled: bool = False
        self._armed_mode: str = OperatingMode.GREEN.value

        self.no_box_start_time: float = 0.0
        self._single_wipe_start_time: float = 0.0
        self._hidden_zero_start_time: float = 0.0
        self._last_fast_settle_probe_ts: float = 0.0
        self._fast_settle_center_first_ts: float = 0.0
        self._observed_enemy_in_battle: bool = False
        self._observed_ally_in_battle: bool = False
        self._combat_targets_confirmed: bool = False
        self._combat_confirm_streak: int = 0
        self.session_start_time: float = 0.0
        self.has_calibrated_on_my_turn: bool = False
        self.is_provisional_baseline: bool = False
        self._frame_seq: int = 0
        self._opp_drift_streak: int = 0
        self._my_drift_streak: int = 0
        self._last_opp_partial_reset_ts: float = 0.0
        self._last_my_partial_reset_ts: float = 0.0
        self._last_my_turn_flag: bool = False

        self.is_ai_reasoning: bool = False
        self.latest_advice_text: str = ""
        self.latest_auto_action_text: str = ""
        self.last_llm_time: float = 0.0
        self.my_draft_live: list[str] = []
        self.opp_draft_live: list[str] = []
        self.my_slot_map: dict[str, str] = {}
        self.last_turn_key: tuple[bool, str | None] | None = None

        self._decision_ready_ts: float = 0.0
        self._turn_settle_delay: float = 1.2
        self._match_ended_event: threading.Event = threading.Event()
        self.latest_onmyoji_spatial: OnmyojiSpatialEstimate | None = None
        self._cached_onmyoji_profile: OnmyojiSkillProfile | None = None

        self._bypass_state: str = "IDLE"
        self._pending_auto_restore: bool = False
        self._bypass_started_ts: float = 0.0
        self._bypass_last_click_ts: float = 0.0
        self._bypass_restore_started_ts: float = 0.0
        self._bypass_pre_avatar: np.ndarray | None = None
        self._bypass_btn_norm: tuple[float, float] = AutoModeButtonDetector.DEFAULT_BUTTON_CENTER_NORM
        self._bypass_count_this_turn: int = 0
        self._bypass_used_this_turn: bool = False
        self._bypass_cooldown_until: float = 0.0
        self._consecutive_bypass_turns: int = 0
        self._bypass_trigger_attempts: int = 0
        self._bypass_restore_attempts: int = 0
        self._bypass_saw_hidden: bool = False
        self._bypass_turn_advanced: bool = False
        self._had_normal_attempt_this_turn: bool = False

    def consume_match_ended(self) -> bool:
        """Returns True once when a battle session ended naturally via YOLO unit-wipe or no-box criteria."""
        if self._match_ended_event.is_set():
            self._match_ended_event.clear()
            return True
        return False

    def wait_for_match_end_or_timeout(self, timeout_sec: float) -> bool:
        """Waits until battle settlement fires or `timeout_sec` elapses for zero-lag draft wakeup."""
        return self._match_ended_event.wait(timeout=max(0.0, float(timeout_sec)))

    def set_repository(self, repository: ShikigamiRepository) -> None:
        """Injects the shared `ShikigamiRepository` initialized at startup."""
        self.repository = repository
        if self.context_builder is not None:
            self.context_builder.repo = repository

    def set_mode_controller(self, mode_controller: Any) -> None:
        self.mode_controller = mode_controller

    def set_bound_window_title(self, title: str) -> None:
        """Records the captured window title for viewport cropping and telemetry strips."""
        with self._state_lock:
            self._bound_window_title = str(title or "")

    def _is_cancelled(self) -> bool:
        return self.user_closed or self.stop_requested or not self.is_active_session

    def wake_loop(self) -> None:
        """Immediately wakes `_battle_loop` from poll sleep for zero-lag mode switches."""
        self._wake_event.set()

    def hide_battle_windows(self) -> None:
        """Hides and destroys floating tactical/HUD windows when outside an active battle."""
        self.presenter.destroy_all(self.root_window)

    def capture_draft_templates(
        self,
        draft_frame: np.ndarray | None,
        my_draft: list[str],
    ) -> bool:
        """Captures and locks the 5 ally portrait templates on the 5-pick draft screen."""
        if draft_frame is None or len(my_draft) != 5:
            return False
        with self.models.yolo_lock:
            self.action_bar_detector.reset()
            ok = self.action_bar_detector.capture_prep_templates(
                draft_frame,
                our_picks=my_draft,
                lock_on_success=True,
            )
            if ok:
                logger.info(
                    f"📸 [ActionBar] 已於 5 手翻牌階段擷取並鎖定我方頭像模板: {self.action_bar_detector.slot_to_shiki}"
                )
            return ok

    def update_live_draft(self, my_draft: list[str], opp_draft: list[str]) -> None:
        """Updates 5v5 draft names in-place under `_state_lock`."""
        with self._state_lock:
            self.my_draft_live = list(my_draft)
            self.opp_draft_live = list(opp_draft)
            self.my_slot_map = {f"Slot {i + 1}": name for i, name in enumerate(my_draft)}
        with self.models.yolo_lock:
            self.action_bar_detector.bind_picks(my_draft)
        self.wake_loop()

    def enable_mode(self, mode_name: str, has_locked_draft: bool = True) -> None:
        """Configures HUD overlay and Red Mode auto-executor flags on mode switch."""
        target = mode_name.value if isinstance(mode_name, OperatingMode) else str(mode_name)
        with self.session_lock, self._state_lock:
            self.user_closed = False
            self.stop_requested = False
            self._armed_mode = target
            self.show_overlay = target == OperatingMode.RED.value
            self.auto_battle_enabled = target == OperatingMode.RED.value
            self.latest_auto_action_text = ""
            self._decision_ready_ts = 0.0
            active_combat = self.is_active_session and self.battle_has_started

        if not self.show_overlay:
            self.presenter.destroy_overlay(self.root_window)

        if (has_locked_draft or active_combat) and target in (
            OperatingMode.YELLOW.value,
            OperatingMode.RED.value,
        ):
            if not self.sandbox_mode or os.path.isfile(resolve_asset_path(self.models.yolo_filename)):
                self.models.warmup_in_background()
            else:
                self.models.ensure_llm_loaded_async()

        if target == OperatingMode.RED.value:
            self.auto_executor.reset_for_match()
            self._reset_bypass_state()
            if has_locked_draft or active_combat:
                self.auto_executor.start_kill_switch_monitor(on_emergency_stop=self._handle_emergency_stop)
                if not self.sandbox_mode:
                    try:
                        wins = CaptureEngine().find_windows()
                        if wins:
                            game_hwnd = int(wins[0]._hWnd)
                            if self.auto_executor.check_uipi_privilege_block(game_hwnd):
                                uipi_warn = "⚠️ 遊戲以管理員運行，請以系統管理員身分啟動助手"
                                with self._state_lock:
                                    self.latest_auto_action_text = uipi_warn
                                if self.mode_controller and hasattr(self.mode_controller, "update_status_text"):
                                    self.mode_controller.update_status_text(uipi_warn)
                            else:
                                self.auto_executor.is_game_window_foreground(
                                    game_hwnd, allow_reclaim_from_self=True, force_reclaim_from_self=True
                                )
                    except Exception as exc:
                        logger.debug(f"[BattleCoordinator] Initial Red Mode window check skipped: {exc}")
        else:
            was_in_auto_bypass = self._is_game_possibly_in_auto_bypass()
            self._reset_bypass_state()
            self.auto_executor.stop_immediately()
            if was_in_auto_bypass:
                logger.warning(f"🛑 [AutoBypass] {self.AUTO_MODE_MANUAL_RESTORE_WARN}")
                with self._state_lock:
                    self.latest_auto_action_text = self.AUTO_MODE_MANUAL_RESTORE_WARN
                    adv = self.latest_advice_text
                    display_txt = (
                        f"{self.AUTO_MODE_MANUAL_RESTORE_WARN}\n\n{adv}"
                        if adv
                        else self.AUTO_MODE_MANUAL_RESTORE_WARN
                    )
                if self.mode_controller and hasattr(self.mode_controller, "update_status_text"):
                    self.mode_controller.update_status_text(self.AUTO_MODE_MANUAL_RESTORE_WARN)
                if target == OperatingMode.YELLOW.value:
                    self.presenter.schedule_advice_text(
                        self.root_window, display_txt, self._is_cancelled
                    )

        self.wake_loop()

    def disable_auto_battle(self, reason: str = "") -> None:
        """Immediately stops Red Mode clicking and tears down HUD overlay while keeping AI advice active."""
        was_in_auto_bypass = self._is_game_possibly_in_auto_bypass()
        self.auto_battle_enabled = False
        self.show_overlay = False
        self._reset_bypass_state()
        self.auto_executor.stop_immediately()
        self.presenter.destroy_overlay(self.root_window)
        msg = (
            f"⚠️ 已手動緊急煞車，切回黃色模式 ({reason})"
            if reason
            else "⚠️ 已手動緊急煞車，切回黃色模式"
        )
        if (
            was_in_auto_bypass
            and "無法確認切回手動" not in reason
            and "請手動點擊左下角切回" not in reason
        ):
            logger.warning(f"🛑 [AutoBypass] {self.AUTO_MODE_MANUAL_RESTORE_WARN}")
            msg = f"{msg}\n{self.AUTO_MODE_MANUAL_RESTORE_WARN}"
            if self.mode_controller and hasattr(self.mode_controller, "update_status_text"):
                self.mode_controller.update_status_text(self.AUTO_MODE_MANUAL_RESTORE_WARN)
        with self._state_lock:
            self.latest_auto_action_text = msg
            adv = self.latest_advice_text
            display_txt = f"{msg}\n\n{adv}" if adv else msg

        self.presenter.schedule_advice_text(self.root_window, display_txt, self._is_cancelled)

    def _handle_emergency_stop(self, reason: str) -> None:
        self.disable_auto_battle(reason)
        if self.mode_controller and hasattr(self.mode_controller, "emergency_downgrade_to_yellow"):
            self.mode_controller.emergency_downgrade_to_yellow(reason)

    def _wait_for_ai_reasoning_idle(self, timeout_sec: float = 2.0) -> None:
        """Waits briefly for any in-flight asynchronous LLM call to settle before unloading."""
        deadline = time.time() + max(0.0, timeout_sec)
        while time.time() < deadline:
            with self._state_lock:
                if not self.is_ai_reasoning:
                    return
            time.sleep(0.05)

    def _release_match_models(self, expected_epoch: int) -> None:
        """Safely releases local LLM and YOLO memory after any in-flight reasoning settles."""
        self._wait_for_ai_reasoning_idle(timeout_sec=2.0)
        self.models.unload_all(expected_epoch=expected_epoch)

    def close_ui_sync(self, unload_models: bool = True) -> None:
        """Synchronously halts active battle threads, resets tracker baselines, and releases models."""
        was_in_auto_bypass = self._is_game_possibly_in_auto_bypass()
        self.auto_battle_enabled = False
        self.show_overlay = False
        self._reset_bypass_state()
        self.auto_executor.stop_immediately()
        if was_in_auto_bypass:
            logger.warning(f"🛑 [AutoBypass] {self.AUTO_MODE_MANUAL_RESTORE_WARN}")
            with self._state_lock:
                self.latest_auto_action_text = self.AUTO_MODE_MANUAL_RESTORE_WARN
            if self.mode_controller and hasattr(self.mode_controller, "update_status_text"):
                self.mode_controller.update_status_text(self.AUTO_MODE_MANUAL_RESTORE_WARN)
        self.wake_loop()

        with self.session_lock:
            self.user_closed = True
            self.stop_requested = True
            self.is_active_session = False
            self.battle_has_started = False
            self._armed_mode = OperatingMode.GREEN.value
            self._reset_entry_gate_state()
            self.latest_onmyoji_spatial = None
            self._cached_onmyoji_profile = None
            self.presenter.destroy_all(self.root_window)

        if self.battle_thread and self.battle_thread.is_alive():
            if self.battle_thread != threading.current_thread():
                self.battle_thread.join(timeout=1.5)

        with self.models.yolo_lock:
            self.parser.reset_baseline()
            self.turn_detector.reset_cache()
            self.auto_mode_detector.reset()

        if unload_models and not self.is_active_session:
            self._wait_for_ai_reasoning_idle(timeout_sec=2.0)
            unload_epoch = self.models.get_epoch()
            self.models.unload_all(expected_epoch=unload_epoch)
        elif not unload_models:
            self.models.purge_cuda_cache()

    def close_ui(self) -> None:
        threading.Thread(target=self.close_ui_sync, daemon=True).start()

    def on_ui_closed_by_user(self) -> None:
        if self.mode_controller and hasattr(self.mode_controller, "set_mode"):
            if not self.mode_controller.set_mode(OperatingMode.GREEN.value):
                self.close_ui()
        else:
            self.close_ui()

    def prewarm_if_armed(self) -> None:
        """Starts background model warmup once Ban/Pick begins whenever Yellow or Red mode is armed."""
        cur_mode = (
            self.mode_controller.current_mode
            if self.mode_controller is not None and hasattr(self.mode_controller, "current_mode")
            else self._armed_mode
        )
        if cur_mode in (OperatingMode.YELLOW.value, OperatingMode.RED.value) and not self.user_closed:
            self.models.warmup_in_background()

    def _on_fullscreen_panel_hidden(self) -> None:
        """Reports cleanly when Red Mode hides `AITacticalUI` on single-monitor fullscreen."""
        msg = "ℹ️ [紅色全自動] 全螢幕無側邊空間，已自動隱藏 AI 面板避免遮擋點擊"
        logger.info(msg)
        if self.mode_controller and hasattr(self.mode_controller, "update_status_text"):
            self.mode_controller.update_status_text(msg)

    def _reset_entry_gate_state(self) -> None:
        """Clears turn-calibration, provisional baseline, and partial-drift streak flags across resets."""
        self.has_calibrated_on_my_turn = False
        self.is_provisional_baseline = False
        self._opp_drift_streak = 0
        self._my_drift_streak = 0
        self._last_opp_partial_reset_ts = 0.0
        self._last_my_partial_reset_ts = 0.0
        self._last_my_turn_flag = False
        self._single_wipe_start_time = 0.0
        self._hidden_zero_start_time = 0.0
        self._last_fast_settle_probe_ts = 0.0
        self._fast_settle_center_first_ts = 0.0
        self._observed_enemy_in_battle = False
        self._observed_ally_in_battle = False
        self._combat_targets_confirmed = False
        self._combat_confirm_streak = 0

    def _reset_bypass_state(self, reset_consecutive: bool = True) -> None:
        """Clears Red Mode Manual->Auto->Manual bypass state cleanly."""
        self._bypass_state = "IDLE"
        self._pending_auto_restore = False
        self._bypass_started_ts = 0.0
        self._bypass_last_click_ts = 0.0
        self._bypass_restore_started_ts = 0.0
        self._bypass_pre_avatar = None
        self._bypass_count_this_turn = 0
        self._bypass_used_this_turn = False
        self._bypass_cooldown_until = 0.0
        self._bypass_trigger_attempts = 0
        self._bypass_restore_attempts = 0
        self._bypass_saw_hidden = False
        self._bypass_turn_advanced = False
        self._had_normal_attempt_this_turn = False
        if reset_consecutive:
            self._consecutive_bypass_turns = 0

    def _probe_fast_settlement_banner(
        self,
        screen_color: np.ndarray,
        current_time: float,
    ) -> tuple[bool, str]:
        """Scans center/bottom settlement overlays on HIDDEN no-followable-unit frames (~1.0-1.5s exit)."""
        if (
            self._last_fast_settle_probe_ts > 0.0
            and (current_time - self._last_fast_settle_probe_ts) < self.FAST_SETTLE_PROBE_INTERVAL_SEC
        ):
            return False, ""
        self._last_fast_settle_probe_ts = current_time

        ocr_fn = self.auto_mode_detector._ensure_ocr_engine()
        if ocr_fn is None:
            return False, ""

        hit, label, conf = detect_settlement_screen_banner(
            screen_color,
            ocr_fn,
            min_confidence=self.FAST_SETTLE_MIN_CONFIDENCE,
        )
        if not hit:
            if (
                self._fast_settle_center_first_ts > 0.0
                and (current_time - self._fast_settle_center_first_ts) > self.FAST_SETTLE_CENTER_VOTE_WINDOW_SEC
            ):
                self._fast_settle_center_first_ts = 0.0
            return False, ""

        if label.startswith("unambiguous:") or conf >= self.FAST_SETTLE_CENTER_SINGLE_CONF:
            return True, f"fast_settlement_banner ({label}, conf={conf:.2f})"

        if (
            self._fast_settle_center_first_ts > 0.0
            and (current_time - self._fast_settle_center_first_ts) <= self.FAST_SETTLE_CENTER_VOTE_WINDOW_SEC
        ):
            return True, f"fast_settlement_banner_2hit ({label}, conf={conf:.2f})"

        self._fast_settle_center_first_ts = current_time
        return False, ""

    def _evaluate_yolo_match_end(
        self,
        raw_enemy_count: int,
        raw_ally_count: int,
        is_my_turn: bool,
        current_time: float,
        tracked_enemy_alive: int | None = None,
        tracked_ally_alive: int | None = None,
        auto_mode_state: AutoModeState = AutoModeState.MANUAL,
    ) -> tuple[bool, str]:
        """Evaluates Overlay followable-unit & HIDDEN-cutscene-safe settlement criteria (HBUG-30/31/32/33).

        1) `_combat_targets_confirmed` remains False until both enemy (`>= 1`) and ally (`>= 1`)
           combat units are detected & tracked for `COMBAT_CONFIRM_FRAMES` consecutive frames
           (or immediately on an active `is_my_turn` frame with both camps present).
        2) Active `is_my_turn` resets all settlement timers cleanly.
        3) Under `AutoModeState.HIDDEN`, short `2.0s` visible timers are cleared and stray 1-box
           settlement portrait flickers do NOT reset `_hidden_zero_start_time`; only resuming both
           sides (`>= 2` followable units each) resets the timer, otherwise `>= 4.8s` settles cleanly.
        4) Under visible controls (`MANUAL`/`AUTO`) and `not is_my_turn`, zero followable units on
           either camp or both camps sustained `>= 2.0s` triggers `MATCH_ENDED`.
        """
        if not self.battle_has_started:
            return False, ""

        eff_enemy_tracked = raw_enemy_count if tracked_enemy_alive is None else tracked_enemy_alive
        eff_ally_tracked = raw_ally_count if tracked_ally_alive is None else tracked_ally_alive
        both_sides_ready = (
            raw_enemy_count >= 1
            and raw_ally_count >= 1
            and eff_enemy_tracked >= 1
            and eff_ally_tracked >= 1
        )

        if not self._combat_targets_confirmed:
            if both_sides_ready:
                self._observed_enemy_in_battle = True
                self._observed_ally_in_battle = True
                if is_my_turn:
                    self._combat_confirm_streak = self.COMBAT_CONFIRM_FRAMES
                else:
                    self._combat_confirm_streak += 1
                if self._combat_confirm_streak >= self.COMBAT_CONFIRM_FRAMES:
                    self._combat_targets_confirmed = True
                    logger.info(
                        "⚔️ [BattleLoop] 已確認敵我雙方戰鬥單位定位（開戰鎖存完成），啟用 YOLO 完場監測。"
                    )
            else:
                self._combat_confirm_streak = 0
            self.no_box_start_time = 0.0
            self._single_wipe_start_time = 0.0
            self._hidden_zero_start_time = 0.0
            self._last_fast_settle_probe_ts = 0.0
            self._fast_settle_center_first_ts = 0.0
            return False, ""

        if raw_enemy_count > 0:
            self._observed_enemy_in_battle = True
        if raw_ally_count > 0:
            self._observed_ally_in_battle = True

        if is_my_turn:
            self.no_box_start_time = 0.0
            self._single_wipe_start_time = 0.0
            self._hidden_zero_start_time = 0.0
            self._fast_settle_center_first_ts = 0.0
            return False, ""

        no_followable_enemy = raw_enemy_count == 0 or eff_enemy_tracked == 0
        no_followable_ally = raw_ally_count == 0 or eff_ally_tracked == 0
        both_sides_followable = (not no_followable_enemy) and (not no_followable_ally)
        both_sides_multi_unit = (
            raw_enemy_count >= 2
            and raw_ally_count >= 2
            and eff_enemy_tracked >= 2
            and eff_ally_tracked >= 2
        )

        if auto_mode_state == AutoModeState.HIDDEN:
            # Cutscene / settlement screen: freeze short timers & ignore 1-box portrait flickers
            self.no_box_start_time = 0.0
            self._single_wipe_start_time = 0.0
            if both_sides_multi_unit:
                self._hidden_zero_start_time = 0.0
                self._fast_settle_center_first_ts = 0.0
            elif self._hidden_zero_start_time == 0.0:
                if no_followable_enemy or no_followable_ally:
                    self._hidden_zero_start_time = current_time
            elif (current_time - self._hidden_zero_start_time) >= self.MATCH_END_HIDDEN_ZERO_SEC:
                return True, "hidden_cutscene_timeout (no_followable_units)"
            return False, ""

        self._hidden_zero_start_time = 0.0
        self._fast_settle_center_first_ts = 0.0
        if both_sides_followable:
            self.no_box_start_time = 0.0
            self._single_wipe_start_time = 0.0
            return False, ""

        if no_followable_enemy and no_followable_ally:
            if self.no_box_start_time == 0.0:
                self.no_box_start_time = current_time
            elif (current_time - self.no_box_start_time) >= self.MATCH_END_TOTAL_ZERO_SEC:
                return True, "total_units == 0"
            if (
                self._single_wipe_start_time > 0.0
                and (current_time - self._single_wipe_start_time) >= self.MATCH_END_SINGLE_CAMP_WIPE_SEC
            ):
                return True, "total_units == 0"
            return False, ""

        self.no_box_start_time = 0.0
        enemy_wiped = no_followable_enemy and self._observed_enemy_in_battle
        ally_wiped = no_followable_ally and self._observed_ally_in_battle
        if enemy_wiped or ally_wiped:
            if self._single_wipe_start_time == 0.0:
                self._single_wipe_start_time = current_time
            elif (current_time - self._single_wipe_start_time) >= self.MATCH_END_SINGLE_CAMP_WIPE_SEC:
                return True, ("enemy_count == 0" if enemy_wiped else "ally_count == 0")
        else:
            self._single_wipe_start_time = 0.0
        return False, ""

    def _is_game_possibly_in_auto_bypass(self) -> bool:
        """Returns True if Red Mode may have left the client toggle in built-in Auto mode."""
        return (
            self._bypass_state in ("TRIGGERING", "WAITING_ADVANCE", "RESTORING")
            or self._pending_auto_restore
        )

    @staticmethod
    def _extract_valid_combat_points(
        boxes_data: list[dict[str, Any]],
        screen_w: int,
        screen_h: int,
    ) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        """Extracts valid enemy and ally center points without mutating `StateParser` baselines."""
        opp_pts = sorted(
            [
                (float(b["cx"]), float(b["cy"]))
                for b in boxes_data
                if b.get("cls") == 0
                and (screen_w * 0.02) <= float(b.get("cx", 0.0)) <= (screen_w * 0.98)
                and (screen_h * 0.12) <= float(b.get("cy", 0.0)) <= (screen_h * 0.68)
            ],
            key=lambda p: p[0],
        )
        my_pts = sorted(
            [
                (float(b["cx"]), float(b["cy"]))
                for b in boxes_data
                if b.get("cls") == 1
                and float(b.get("cy", 0.0)) > (screen_h * 0.40)
                and (screen_w * 0.02) <= float(b.get("cx", 0.0)) <= (screen_w * 0.91)
            ],
            key=lambda p: p[0],
        )
        return opp_pts, my_pts

    def _should_open_provisional_before_my_turn(
        self,
        raw_opp: list[tuple[float, float]],
        raw_my: list[tuple[float, float]],
        now: float,
        from_five_picks_lock: bool,
    ) -> bool:
        """Determines whether enemy-first provisional tracking may start while awaiting our first turn."""
        if self.sandbox_mode and not from_five_picks_lock:
            return len(raw_opp) >= 1 or len(raw_my) >= 1
        elapsed = max(0.0, now - self.session_start_time)
        required_delay = self.PROVISIONAL_OPENING_DELAY_SEC if from_five_picks_lock else 0.0
        if len(raw_opp) >= 1 and elapsed >= required_delay:
            return True
        stealth_delay = self.STEALTH_FALLBACK_DELAY_SEC if from_five_picks_lock else 1.5
        return len(raw_my) >= 1 and elapsed >= stealth_delay

    def _recalibrate_opp_if_drifted_on_my_turn(
        self,
        raw_opp: list[tuple[float, float]],
        screen_w: int,
    ) -> bool:
        """Self-heals enemy baseline on `is_my_turn` when all 5 distinct enemies are visible and drifted."""
        if screen_w <= 0 or len(raw_opp) != 5:
            return False
        if not all((raw_opp[i + 1][0] - raw_opp[i][0]) >= (screen_w * 0.03) for i in range(4)):
            return False

        drifts: list[float] = []
        missing_slot = False
        for idx, (slot_name, _) in enumerate(self.parser.OPP_SLOT_ANCHORS):
            tracked = self.parser.smooth_pos_opp.get(slot_name) or self.parser.baseline_opp.get(slot_name)
            if tracked is None:
                missing_slot = True
                break
            rx, ry = raw_opp[idx]
            drifts.append(float(np.hypot(rx - tracked[0], ry - tracked[1])))

        should_refresh = missing_slot or (
            bool(drifts)
            and (
                (sum(drifts) / float(len(drifts))) > (screen_w * self.MY_TURN_MEAN_DRIFT_RATIO)
                or max(drifts) > (screen_w * self.MY_TURN_MAX_DRIFT_RATIO)
            )
        )
        if should_refresh:
            with self.models.yolo_lock:
                self.parser.reset_opp_camp()
            self._opp_drift_streak = 0
            logger.info("🔄 [BattleLoop] 我方回合 5 敵基準自檢發現偏移，已自動刷新敵方標準基準。")
            return True
        return False

    def _recalibrate_my_if_drifted_on_my_turn(
        self,
        raw_my: list[tuple[float, float]],
        screen_w: int,
        screen_h: int,
    ) -> bool:
        """Self-heals ally baseline on `is_my_turn` when all 5 distinct allies are visible and drifted."""
        if screen_w <= 0 or screen_h <= 0 or len(raw_my) != 5:
            return False
        if not all((raw_my[i + 1][0] - raw_my[i][0]) >= (screen_w * 0.03) for i in range(4)):
            return False
        ys = [p[1] for p in raw_my]
        if (max(ys) - min(ys)) > (screen_h * 0.32):
            return False

        drifts: list[float] = []
        missing_slot = False
        for idx, (slot_name, _) in enumerate(self.parser.MY_SLOT_ANCHORS):
            tracked = self.parser.smooth_pos_my.get(slot_name) or self.parser.baseline_my.get(slot_name)
            if tracked is None:
                missing_slot = True
                break
            rx, ry = raw_my[idx]
            drifts.append(float(np.hypot(rx - tracked[0], ry - tracked[1])))

        should_refresh = missing_slot or (
            bool(drifts)
            and (
                (sum(drifts) / float(len(drifts))) > (screen_w * self.MY_TURN_MEAN_DRIFT_RATIO)
                or max(drifts) > (screen_w * self.MY_TURN_MAX_DRIFT_RATIO)
            )
        )
        if should_refresh:
            with self.models.yolo_lock:
                self.parser.reset_my_camp()
            self._my_drift_streak = 0
            logger.info("🔄 [BattleLoop] 我方回合 5 友基準自檢發現偏移，已自動刷新我方標準基準。")
            return True
        return False

    def _self_heal_partial_camp_drift(
        self,
        screen_w: int,
        is_my_turn: bool,
        turn_just_returned: bool,
    ) -> tuple[bool, bool]:
        """Auto-recovers drifted Enemy or Ally tracking even when `< 5` units remain alive after KOs.

        Monitors `StateParser.last_parse_stats` for persistent unmatched live YOLO detections or
        high matching residuals (`>= 2` consecutive frames, or `>= 1` on a fresh `is_my_turn`
        camera-return edge) and resets ONLY the drifted camp so it re-locks cleanly on the current frame.
        """
        stats = self.parser.last_parse_stats
        if not stats or screen_w <= 0:
            return False, False

        high_res_px = screen_w * self.MY_TURN_MAX_DRIFT_RATIO
        req_streak = 1 if turn_just_returned else 2

        opp_drifted_now = (
            (int(stats.get("opp_boxes", 0)) >= 2 and int(stats.get("opp_matched", 0)) == 0)
            or (is_my_turn and int(stats.get("opp_unmatched", 0)) >= 1 and int(stats.get("opp_boxes", 0)) >= 2)
            or (is_my_turn and float(stats.get("opp_mean_residual_px", 0.0)) > high_res_px)
        )
        if opp_drifted_now:
            self._opp_drift_streak += 1
        else:
            self._opp_drift_streak = 0

        my_drifted_now = (
            (int(stats.get("my_boxes", 0)) >= 2 and int(stats.get("my_matched", 0)) == 0)
            or (is_my_turn and int(stats.get("my_unmatched", 0)) >= 1 and int(stats.get("my_boxes", 0)) >= 2)
            or (is_my_turn and float(stats.get("my_mean_residual_px", 0.0)) > high_res_px)
        )
        if my_drifted_now:
            self._my_drift_streak += 1
        else:
            self._my_drift_streak = 0

        reset_opp = False
        reset_my = False
        now_ts = time.time()
        if (
            self._opp_drift_streak >= req_streak
            and (now_ts - self._last_opp_partial_reset_ts) >= self.PARTIAL_CAMP_RESET_COOLDOWN_SEC
        ):
            with self.models.yolo_lock:
                self.parser.reset_opp_camp()
            self._opp_drift_streak = 0
            self._last_opp_partial_reset_ts = now_ts
            reset_opp = True
            logger.info("🔄 [BattleLoop] 偵測到敵方減員追蹤殘留偏移/漏框，已自動執行敵方單側重定位。")

        if (
            self._my_drift_streak >= req_streak
            and (now_ts - self._last_my_partial_reset_ts) >= self.PARTIAL_CAMP_RESET_COOLDOWN_SEC
        ):
            with self.models.yolo_lock:
                self.parser.reset_my_camp()
            self._my_drift_streak = 0
            self._last_my_partial_reset_ts = now_ts
            reset_my = True
            logger.info("🔄 [BattleLoop] 偵測到我方減員追蹤殘留偏移/漏框，已自動執行我方單側重定位。")

        return reset_opp, reset_my

    def reset_to_blank(self, root_window: tk.Tk | None) -> None:
        """Resets battle session state, closes HUD/advice panels, and releases LLM/YOLO RAM on match end."""
        was_in_auto_bypass = self._is_game_possibly_in_auto_bypass()
        self.stop_requested = True
        self.is_active_session = False
        self.battle_has_started = False
        self.no_box_start_time = 0.0
        self._reset_entry_gate_state()
        self._reset_bypass_state()
        self.auto_executor.stop_immediately()
        self.wake_loop()
        if was_in_auto_bypass:
            logger.warning(f"🛑 [AutoBypass] {self.AUTO_MODE_MANUAL_RESTORE_WARN}")

        with self._state_lock:
            self.latest_advice_text = ""
            self.latest_auto_action_text = ""
            self.last_llm_time = 0.0
            self.my_slot_map.clear()
            self.last_turn_key = None
            self._decision_ready_ts = 0.0
            self.latest_onmyoji_spatial = None
            self._cached_onmyoji_profile = None

        with self.models.yolo_lock:
            self.action_bar_detector.reset()
            self.parser.reset_baseline()
            self.turn_detector.reset_cache()
            self.auto_mode_detector.reset()

        if self.mode_controller and hasattr(self.mode_controller, "clear_draft_data"):
            self.mode_controller.clear_draft_data()
        self.presenter.destroy_all(root_window or self.root_window)
        self._match_ended_event.set()
        if not self.is_active_session:
            self._wait_for_ai_reasoning_idle(timeout_sec=2.0)
            unload_epoch = self.models.get_epoch()
            self.models.unload_all(expected_epoch=unload_epoch)

    def reset_for_next_match(self) -> None:
        """Hides floating windows, clears templates/baselines, and releases LLM/YOLO RAM for a fresh match."""
        self._match_ended_event.clear()
        with self.session_lock, self._state_lock:
            self.stop_requested = True
            self.is_active_session = False
            self.battle_has_started = False
            self._reset_entry_gate_state()
            self._reset_bypass_state()
            self.no_box_start_time = 0.0
            self.latest_advice_text = ""
            self.latest_auto_action_text = ""
            self.my_slot_map.clear()
            self.last_turn_key = None
            self._decision_ready_ts = 0.0
            self.latest_onmyoji_spatial = None
            self._cached_onmyoji_profile = None
            self.user_closed = False
        self.auto_executor.stop_immediately()
        self.presenter.destroy_all(self.root_window)
        self.wake_loop()

        if self.battle_thread and self.battle_thread.is_alive():
            if self.battle_thread != threading.current_thread():
                self.battle_thread.join(timeout=1.5)

        with self.models.yolo_lock:
            self.action_bar_detector.reset()
            self.parser.reset_baseline()
            self.turn_detector.reset_cache()
            self.auto_mode_detector.reset()

        if not self.is_active_session:
            self._wait_for_ai_reasoning_idle(timeout_sec=2.0)
            unload_epoch = self.models.get_epoch()
            self.models.unload_all(expected_epoch=unload_epoch)

    def _async_llm_reasoning(self, payload: dict[str, Any], turn_key: tuple[bool, str | None]) -> None:
        """Runs Gemma-4 / rule reasoning asynchronously for UI tactical guidance only."""
        try:
            if self._is_cancelled():
                return
            advice_res = self.models.run_llm_advice(payload)
            if advice_res is None or self._is_cancelled():
                return

            if isinstance(advice_res, LLMAdviceResult):
                advice_msg = str(advice_res.advice)
                mode_desc = str(advice_res.mode)
            else:
                advice_msg = str(advice_res.get("advice", ""))
                mode_desc = str(advice_res.get("mode", ""))
            mode_tag = f" [{mode_desc}]" if mode_desc else ""

            with self._state_lock:
                slot_map_snapshot = dict(self.my_slot_map)

            for slot_key, shiki_name in slot_map_snapshot.items():
                if shiki_name:
                    target_str = f"我方 [{slot_key}]"
                    replacement_str = f"我方 [{slot_key}] {shiki_name}"
                    if target_str in advice_msg and replacement_str not in advice_msg:
                        advice_msg = advice_msg.replace(target_str, replacement_str)

            display_slot = payload.get("recommended_target_slot")
            target_name = str(payload.get("recommended_target_name", "目標單位"))

            if display_slot and target_name and "全體" not in target_name:
                final_text = f"🎯 建議優先處理：[{display_slot}] {target_name}\n\n💡 戰術對策{mode_tag}：\n{advice_msg}"
            else:
                final_text = f"💡 戰術對策{mode_tag}：\n{advice_msg}"

            with self._state_lock:
                if not self._is_cancelled() and self.last_turn_key == turn_key:
                    self.latest_advice_text = final_text
                    if turn_key[0] and self._decision_ready_ts == 0.0:
                        self._decision_ready_ts = time.time()
            self.wake_loop()
        except Exception as exc:
            logger.debug(f"⚠️ [BattleCoordinator] Async LLM thread error: {exc}")
        finally:
            with self._state_lock:
                self.is_ai_reasoning = False
                if turn_key[0] and self._decision_ready_ts == 0.0:
                    self._decision_ready_ts = time.time()

    @staticmethod
    def _resolve_battle_hwnd(clicker: CaptureEngine, preferred_hwnd: int | None) -> int | None:
        if preferred_hwnd:
            if win32gui is None:
                return int(preferred_hwnd)
            try:
                if win32gui.IsWindow(preferred_hwnd) and win32gui.IsWindowVisible(preferred_hwnd):
                    return int(preferred_hwnd)
            except Exception as exc:
                logger.debug(f"[BattleCoordinator] Preferred HWND check skipped: {exc}")

        if win32gui is None:
            return None
        windows = clicker.find_windows()
        if not windows:
            return None

        try:
            fg_hwnd = win32gui.GetForegroundWindow()
            for w in windows:
                if w._hWnd == fg_hwnd:
                    return int(w._hWnd)
        except Exception as exc:
            logger.debug(f"[BattleCoordinator] Foreground HWND lookup skipped: {exc}")
        return int(windows[0]._hWnd)

    def _try_capture_fallback_draft_templates(
        self,
        screen_color: np.ndarray,
        cur_my_draft: list[str],
        from_five_picks_lock: bool,
        is_my_turn: bool,
        current_time: float,
    ) -> None:
        """Fallback avatar template capture right after 5-pick lock while still on the draft screen."""
        if not (
            from_five_picks_lock
            and len(cur_my_draft) == 5
            and not self.battle_has_started
            and (current_time - self.session_start_time) <= 2.2
            and not is_my_turn
        ):
            return
        with self.models.yolo_lock:
            if self.action_bar_detector.has_locked_templates:
                return
            if self.action_bar_detector.capture_prep_templates(
                screen_color, our_picks=cur_my_draft, lock_on_success=True
            ):
                logger.info(
                    f"📸 [ActionBar] 已擷取並鎖定我方 5 隻式神頭像模板: {self.action_bar_detector.slot_to_shiki}"
                )

    @staticmethod
    def _extract_yolo_boxes(results: Any) -> list[dict[str, Any]]:
        """Converts raw Ultralytics YOLO box tensors into lightweight center-coordinate dicts."""
        boxes_data: list[dict[str, Any]] = []
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            xyxy = box.xyxy[0].cpu().numpy()
            boxes_data.append(
                {
                    "cls": cls_id,
                    "cx": float((xyxy[0] + xyxy[2]) / 2.0),
                    "cy": float((xyxy[1] + xyxy[3]) / 2.0),
                }
            )
        return boxes_data

    def _handle_battle_entry_and_calibration(
        self,
        root_window: tk.Tk,
        hwnd: int,
        raw_opp_pts: list[tuple[float, float]],
        raw_my_pts: list[tuple[float, float]],
        screen_w: int,
        screen_h: int,
        is_my_turn: bool,
        current_time: float,
        from_five_picks_lock: bool,
    ) -> str:
        """Enforces the Actionable Turn-UI baseline gate and ally-turn drift recalibration.

        Returns:
            `"ready"` to continue parsing the current frame, `"continue"` to sleep and retry,
            or `"break"` when the session timed out and was reset.
        """
        if not self.battle_has_started:
            can_enter_provisional = not is_my_turn and self._should_open_provisional_before_my_turn(
                raw_opp_pts, raw_my_pts, current_time, from_five_picks_lock
            )
            if not is_my_turn and not can_enter_provisional:
                if (current_time - self.session_start_time) >= 90.0:
                    self.reset_to_blank(root_window)
                    return "break"
                self._wake_event.wait(timeout=self.POLL_ENTRY_SETTLE)
                self._wake_event.clear()
                return "continue"

            with self.models.yolo_lock:
                self.parser.reset_baseline()
            self.battle_has_started = True
            self.has_calibrated_on_my_turn = bool(is_my_turn)
            self.is_provisional_baseline = not bool(is_my_turn)
            self.no_box_start_time = 0.0
            if self.is_provisional_baseline:
                logger.info(
                    "⏳ [BattleLoop] 敵方先手行動中，啟用臨時追蹤基準（待首個我方回合技能欄就緒後強制重校準）。"
                )
            if self.auto_battle_enabled:
                self.auto_executor.reset_for_match()
                self.auto_executor.start_kill_switch_monitor(on_emergency_stop=self._handle_emergency_stop)
                if not self.sandbox_mode:
                    self.auto_executor.is_game_window_foreground(
                        hwnd, allow_reclaim_from_self=True, force_reclaim_from_self=True
                    )
            return "ready"

        if is_my_turn and not self.has_calibrated_on_my_turn:
            # Recalibrate each camp on the FIRST ally skill-bar turn while preserving already-locked
            # 5-unit baselines if camera zoom temporarily hides `< 5` units on Turn 1.
            if not self.parser.is_opp_baseline_set or len(raw_opp_pts) == 5:
                with self.models.yolo_lock:
                    self.parser.reset_opp_camp()
            else:
                self._recalibrate_opp_if_drifted_on_my_turn(raw_opp_pts, screen_w)

            if not self.parser.is_my_baseline_set or len(raw_my_pts) == 5:
                with self.models.yolo_lock:
                    self.parser.reset_my_camp()
            else:
                self._recalibrate_my_if_drifted_on_my_turn(raw_my_pts, screen_w, screen_h)

            self.has_calibrated_on_my_turn = True
            self.is_provisional_baseline = False
            logger.info(
                "🎯 [BattleLoop] 首個我方回合技能欄已出現，已完成標準敵我基準校準！"
            )
        elif is_my_turn and self.has_calibrated_on_my_turn:
            self._recalibrate_opp_if_drifted_on_my_turn(raw_opp_pts, screen_w)
            self._recalibrate_my_if_drifted_on_my_turn(raw_my_pts, screen_w, screen_h)

        return "ready"

    def _sync_turn_and_resolve_action(
        self,
        screen_color: np.ndarray,
        seq: int,
        my_status: dict[str, dict[str, Any]],
        opp_status: dict[str, dict[str, Any]],
        is_my_turn: bool,
        skill_states: dict[str, bool],
        current_time: float,
        preserve_advice_on_empty: bool = False,
    ) -> DeterministicActionPlan:
        """Identifies the acting unit, synchronizes turn-edge state, and resolves deterministic skill/target."""
        active_slot: str | None = None
        active_shiki: str = UNKNOWN_SHIKIGAMI
        match_score: float = 0.0
        tpl_count: int = 0
        if is_my_turn:
            with self.models.yolo_lock:
                res_slot, matched_name, match_score = self.action_bar_detector.identify_active_turn(
                    screen_color,
                    allow_onmyoji_learning=(self.turn_detector.locked_skill_mode == 3),
                )
                tpl_count = len(self.action_bar_detector.prep_templates)
            if res_slot:
                active_slot = res_slot
                if res_slot == ONMYOJI_SLOT:
                    active_shiki = matched_name
                else:
                    with self._state_lock:
                        active_shiki = self.my_slot_map.get(active_slot, matched_name)

        current_turn_key = (is_my_turn, active_slot)
        turn_key_changed = False
        prev_was_my_turn = False
        prev_active_slot: str | None = None
        with self._state_lock:
            if current_turn_key != self.last_turn_key:
                prev_was_my_turn = bool(self.last_turn_key[0]) if self.last_turn_key else False
                prev_active_slot = self.last_turn_key[1] if self.last_turn_key else None
                turn_key_changed = True
                self.last_turn_key = current_turn_key
                if not (preserve_advice_on_empty and not is_my_turn):
                    self.latest_advice_text = ""
                    self.last_llm_time = 0.0
                if is_my_turn:
                    if prev_was_my_turn and self._bypass_state == "IDLE":
                        if self._had_normal_attempt_this_turn and self._bypass_count_this_turn == 0:
                            self._consecutive_bypass_turns = 0
                        self._bypass_count_this_turn = 0
                        self._had_normal_attempt_this_turn = False
                    if active_slot == ONMYOJI_SLOT:
                        logger.info(
                            f"🧙 [ActionBar] 識別為第 6 單位陰陽師回合 (相似度={match_score:.3f})"
                        )
                    elif active_slot:
                        logger.info(
                            f"🎯 [ActionBar] 行動條頭像比對成功：當前行動式神 = [{active_slot}] {active_shiki} "
                            f"(相似度={match_score:.3f})"
                        )
                    else:
                        logger.info(
                            f"⚠️ [ActionBar] 行動條頭像未匹配高信心式神 (最高相似度={match_score:.3f}, "
                            f"已存模板={tpl_count}/5)"
                        )
                    self._turn_settle_delay = random.uniform(*self.POST_DECISION_BUFFER_RANGE)
                    # Deterministic TargetSelector decides immediately; no LLM wait stall
                    self._decision_ready_ts = current_time
                else:
                    self._decision_ready_ts = 0.0
                    if self._bypass_state == "IDLE":
                        self.latest_auto_action_text = ""

        # Re-verify 3-vs-4 skill layout ONLY when two distinct non-None ally units switch turns
        if (
            turn_key_changed
            and is_my_turn
            and prev_was_my_turn
            and prev_active_slot is not None
            and active_slot is not None
        ):
            self.turn_detector.invalidate_skill_mode()
            skill_states = self.turn_detector.detect_available_skills(screen_color, frame_seq=seq)

        override_skill_details: dict[str, Any] | None = None
        override_suggested_skill: str | None = None
        if is_my_turn and active_slot == ONMYOJI_SLOT:
            active_prof = self._cached_onmyoji_profile
            if active_prof is None:
                detected_prof = self.onmyoji_badge_detector.detect_profile(
                    screen_color, turn_detector=self.turn_detector
                )
                if detected_prof.badges:
                    self._cached_onmyoji_profile = detected_prof
                    logger.info(
                        f"🧙 [Onmyoji] 首回合技能標籤識別完成：主角={detected_prof.inferred_onmyoji}, "
                        f"標籤={detected_prof.badges}, 主力技能={detected_prof.suggested_skill}"
                    )
                active_prof = detected_prof
            else:
                logger.debug(
                    f"[Onmyoji] Using cached skill profile: {active_prof.inferred_onmyoji} {active_prof.badges}"
                )
            active_shiki = active_prof.inferred_onmyoji
            override_skill_details = dict(active_prof.skill_details)
            override_suggested_skill = active_prof.suggested_skill

        assert self.context_builder is not None
        payload = self.context_builder.build_payload(
            my_status,
            opp_status,
            is_my_turn=is_my_turn,
            skill_states=skill_states,
            locked_target_slot=None,
            active_slot=active_slot,
            active_shiki_name=active_shiki,
            override_skill_details=override_skill_details,
            override_suggested_skill=override_suggested_skill,
        )

        rec_slot = payload.get("recommended_target_slot")
        rec_name = str(payload.get("recommended_target_name", ""))
        target_is_enemy = bool(payload.get("target_is_enemy", True))
        chosen_skill = str(payload.get("chosen_skill", "S1"))
        skill_scope = str(payload.get("skill_scope", "敵方單體"))

        return DeterministicActionPlan(
            payload=payload,
            skill_states=skill_states,
            turn_key=current_turn_key,
            active_shiki=active_shiki,
            chosen_skill=chosen_skill,
            skill_scope=skill_scope,
            rec_slot=rec_slot,
            rec_name=rec_name,
            target_is_enemy=target_is_enemy,
        )

    def _set_auto_status_message(self, message: str) -> None:
        """Records Red Mode status message and pushes it to the primary status bar."""
        with self._state_lock:
            self.latest_auto_action_text = message
        if self.mode_controller and hasattr(self.mode_controller, "update_status_text"):
            self.mode_controller.update_status_text(message)

    def _begin_manual_to_auto_bypass(
        self,
        hwnd: int,
        screen_color: np.ndarray,
        screen_w: int,
        screen_h: int,
        frame_crop: Any,
        current_time: float,
    ) -> str:
        """Inspects bottom-left Manual/Auto button on stall and initiates Manual->Auto->Manual recovery.

        Returns `"claimed"` if bypass handled the frame (including per-turn latch downgrade),
        `"cooldown"` if post-restore hysteresis blocked toggling so normal retry/circuit-breaker runs,
        or `"hidden"` if the bottom-left button is not visible on screen.
        """
        det = self.auto_mode_detector.detect(screen_color, check_auto_bar=True)
        if det.button_center_norm is not None:
            self._bypass_btn_norm = det.button_center_norm

        if det.state == AutoModeState.HIDDEN and not det.has_auto_bar:
            return "hidden"

        if self._consecutive_bypass_turns >= self.MAX_CONSECUTIVE_BYPASSES:
            reason_msg = (
                f"連續 {self.MAX_CONSECUTIVE_BYPASSES} 回合自動繞過仍卡頓，"
                "疑似客戶端/網路異常，已安全退回黃色模式"
            )
            logger.warning(f"🛑 [AutoBypass] {reason_msg}")
            self._handle_emergency_stop(reason_msg)
            return "claimed"

        if self._bypass_used_this_turn or self._bypass_count_this_turn >= self.MAX_BYPASS_PER_TURN:
            reason_msg = "本回合已執行自動繞過但仍停滯，禁止重複切換「自動／手動」，已安全退回黃色模式"
            logger.warning(f"🛑 [AutoBypass] {reason_msg}")
            self._handle_emergency_stop(reason_msg)
            return "claimed"

        if current_time < self._bypass_cooldown_until:
            self._set_auto_status_message("⏳ [紅色全自動] 自動繞過冷卻保護中，跳過「自動／手動」切換")
            return "cooldown"

        with self.models.yolo_lock:
            self._bypass_pre_avatar = self.action_bar_detector.extract_active_avatar_crop(screen_color)

        self._bypass_used_this_turn = True
        self._bypass_count_this_turn += 1
        self._consecutive_bypass_turns += 1
        self._bypass_saw_hidden = False
        self._bypass_turn_advanced = False

        if det.state == AutoModeState.AUTO or det.has_auto_bar:
            self._bypass_state = "WAITING_ADVANCE"
            self._bypass_started_ts = current_time
            self._set_auto_status_message("🔄 [紅色全自動] 偵測遊戲處於「自動」，等待推進後切回手動...")
            return "claimed"

        bx, by = self._bypass_btn_norm
        clicked = self.auto_executor.click_normalized_point(
            hwnd, bx, by, screen_w, screen_h, crop=frame_crop
        )
        if not clicked:
            self._bypass_used_this_turn = False
            self._bypass_count_this_turn = max(0, self._bypass_count_this_turn - 1)
            self._consecutive_bypass_turns = max(0, self._consecutive_bypass_turns - 1)
            return "hidden"

        self._bypass_state = "TRIGGERING"
        self._bypass_trigger_attempts = 1
        self._bypass_last_click_ts = current_time
        self._set_auto_status_message("🔄 [紅色全自動] 回合操作卡頓，切換「自動」繞過本回合...")
        return "claimed"

    def _step_red_mode_auto_bypass(
        self,
        hwnd: int,
        screen_color: np.ndarray,
        screen_w: int,
        screen_h: int,
        frame_crop: Any,
        is_my_turn: bool,
        current_time: float,
    ) -> bool:
        """Advances the non-blocking Manual->Auto->Manual bypass state machine.

        Returns True when bypass owns this frame and normal skill/target clicking MUST be suppressed.
        """
        if self._bypass_state == "IDLE":
            if self._pending_auto_restore:
                self._bypass_state = "RESTORING"
            else:
                if not is_my_turn:
                    if self._had_normal_attempt_this_turn and self._bypass_count_this_turn == 0:
                        self._consecutive_bypass_turns = 0
                    self._bypass_used_this_turn = False
                    self._bypass_count_this_turn = 0
                    self._had_normal_attempt_this_turn = False
                return False

        if self._bypass_state == "TRIGGERING":
            det = self.auto_mode_detector.detect(screen_color, check_auto_bar=True)
            if det.button_center_norm is not None:
                self._bypass_btn_norm = det.button_center_norm
            if det.state == AutoModeState.AUTO or det.has_auto_bar:
                self._bypass_state = "WAITING_ADVANCE"
                self._bypass_started_ts = current_time
                return True
            if det.state == AutoModeState.HIDDEN and not det.has_auto_bar:
                self._bypass_saw_hidden = True
                self._bypass_turn_advanced = True
                self._pending_auto_restore = True
                self._bypass_state = "RESTORING"
                self._bypass_restore_started_ts = current_time
                self._bypass_restore_attempts = 0
                self._set_auto_status_message(
                    "⏳ [紅色全自動] 切換自動後進入動畫過場，待按鈕恢復後自動切回手動..."
                )
                return True
            if det.state == AutoModeState.MANUAL:
                if (current_time - self._bypass_last_click_ts) < self.BYPASS_CLICK_COOLDOWN_SEC:
                    return True
                if self._bypass_trigger_attempts < 2:
                    bx, by = self._bypass_btn_norm
                    self.auto_executor.click_normalized_point(
                        hwnd, bx, by, screen_w, screen_h, crop=frame_crop
                    )
                    self._bypass_trigger_attempts += 1
                    self._bypass_last_click_ts = current_time
                    return True
            self._bypass_state = "IDLE"
            return False

        if self._bypass_state == "WAITING_ADVANCE":
            det = self.auto_mode_detector.detect(screen_color, check_auto_bar=True)
            if det.button_center_norm is not None:
                self._bypass_btn_norm = det.button_center_norm
            if det.state == AutoModeState.HIDDEN and not det.has_auto_bar:
                self._bypass_saw_hidden = True

            dwell = current_time - self._bypass_started_ts
            avatar_changed = False
            if self._bypass_pre_avatar is not None:
                with self.models.yolo_lock:
                    live_av = self.action_bar_detector.extract_active_avatar_crop(screen_color)
                    if live_av is not None:
                        _, std_av = cv2.meanStdDev(live_av)
                        if float(np.mean(std_av)) < 10.0:
                            avatar_changed = True
                        else:
                            sim = self.action_bar_detector.compute_avatar_similarity(
                                self._bypass_pre_avatar, live_av
                            )
                            avatar_changed = sim < self.BYPASS_AVATAR_ADVANCE_THRESH

            if avatar_changed or self._bypass_saw_hidden or not is_my_turn:
                self._bypass_turn_advanced = True

            if dwell >= self.BYPASS_MIN_DWELL_SEC and (
                avatar_changed
                or self._bypass_saw_hidden
                or (det.state == AutoModeState.MANUAL and not det.has_auto_bar)
                or dwell >= self.BYPASS_MAX_DWELL_SEC
            ):
                self._bypass_state = "RESTORING"
                self._bypass_restore_started_ts = current_time
                self._bypass_restore_attempts = 0
            return True

        if self._bypass_state == "RESTORING":
            det = self.auto_mode_detector.detect(screen_color, check_auto_bar=True)
            if det.button_center_norm is not None:
                self._bypass_btn_norm = det.button_center_norm

            if det.state == AutoModeState.MANUAL and not det.has_auto_bar:
                self._bypass_state = "IDLE"
                self._pending_auto_restore = False
                self.turn_detector.invalidate_skill_mode()
                self.auto_executor.observe_turn_state(False)
                self._had_normal_attempt_this_turn = False
                self._bypass_used_this_turn = True
                self._bypass_count_this_turn = max(1, self._bypass_count_this_turn)
                self._bypass_cooldown_until = current_time + self.BYPASS_POST_RESTORE_COOLDOWN_SEC
                restore_msg = "🔄 [紅色全自動] 已透過「手動→自動→手動」繞過卡死回合，恢復助手接管"
                logger.info(restore_msg)
                self._set_auto_status_message(restore_msg)
                return True

            if det.state == AutoModeState.HIDDEN and not det.has_auto_bar:
                restore_wait = current_time - self._bypass_restore_started_ts
                if restore_wait >= self.BYPASS_PENDING_RESTORE_MAX_SEC:
                    self._bypass_state = "IDLE"
                    self._pending_auto_restore = False
                    logger.warning(f"🛑 [AutoBypass] {self.AUTO_MODE_RESTORE_FAIL_WARN}")
                    self._handle_emergency_stop(self.AUTO_MODE_RESTORE_FAIL_WARN)
                    return True
                if restore_wait >= self.BYPASS_RESTORE_WAIT_MAX_SEC:
                    self._pending_auto_restore = True
                    self._set_auto_status_message(
                        "⏳ [紅色全自動] 動畫過場遮擋按鈕，待還原為手動模式..."
                    )
                return True

            if (current_time - self._bypass_last_click_ts) < self.BYPASS_CLICK_COOLDOWN_SEC:
                return True

            if self._bypass_restore_attempts < 2:
                bx, by = self._bypass_btn_norm
                self.auto_executor.click_normalized_point(
                    hwnd, bx, by, screen_w, screen_h, crop=frame_crop
                )
                self._bypass_restore_attempts += 1
                self._bypass_last_click_ts = current_time
                return True

            self._bypass_state = "IDLE"
            self._pending_auto_restore = False
            logger.warning(f"🛑 [AutoBypass] {self.AUTO_MODE_RESTORE_FAIL_WARN}")
            self._handle_emergency_stop(self.AUTO_MODE_RESTORE_FAIL_WARN)
            return True

        self._bypass_state = "IDLE"
        return False

    def _dispatch_reasoning_and_auto_execution(
        self,
        hwnd: int,
        screen_w: int,
        screen_h: int,
        frame_crop: Any,
        screen_color: np.ndarray,
        my_status: dict[str, dict[str, Any]],
        opp_status: dict[str, dict[str, Any]],
        is_my_turn: bool,
        plan: DeterministicActionPlan,
        skill_mapping_snapshot: dict[str, str | None],
        current_time: float,
        frame_latency_ms: float = 0.0,
    ) -> None:
        """Schedules asynchronous LLM reasoning and executes Red Mode settle/retry/bypass/circuit-breaker."""
        fallback_msg = str(plan.payload.get("fallback_advice", ""))
        with self._state_lock:
            if not self.latest_advice_text:
                if plan.rec_slot and plan.rec_name and "全體" not in plan.rec_name:
                    self.latest_advice_text = (
                        f"🎯 建議優先處理：[{plan.rec_slot}] {plan.rec_name}\n\n💡 戰術對策：\n{fallback_msg}"
                    )
                else:
                    self.latest_advice_text = f"💡 戰術對策：\n{fallback_msg}"

        should_spawn_llm = False
        with self._state_lock:
            if not self.is_ai_reasoning and (
                current_time - self.last_llm_time >= 3.0 or self.last_llm_time == 0.0
            ):
                self.is_ai_reasoning = True
                self.last_llm_time = current_time
                should_spawn_llm = True

        if should_spawn_llm:
            threading.Thread(
                target=self._async_llm_reasoning,
                args=(plan.payload, plan.turn_key),
                name="AsyncGemmaWorker",
                daemon=True,
            ).start()

        # Cap GPU LLM wait to 0.75s so slow prefill never delays turn decision indefinitely
        with self._state_lock:
            if (
                is_my_turn
                and self._decision_ready_ts == 0.0
                and self.last_llm_time > 0.0
                and (current_time - self.last_llm_time) >= 0.75
            ):
                self._decision_ready_ts = current_time
            ready_ts = self._decision_ready_ts
            settle_req = self._turn_settle_delay

        if not (
            self.auto_battle_enabled
            and not self._is_cancelled()
            and not self.auto_executor.emergency_stopped
        ):
            return

        if not self.sandbox_mode and self._step_red_mode_auto_bypass(
            hwnd, screen_color, screen_w, screen_h, frame_crop, is_my_turn, current_time
        ):
            return

        if not is_my_turn:
            return

        attempts_done = self.auto_executor.attempts_in_current_turn
        settle_elapsed = (current_time - ready_ts) if ready_ts > 0.0 else 0.0

        if (
            not self.sandbox_mode
            and attempts_done == 0
            and (ready_ts == 0.0 or settle_elapsed < settle_req)
        ):
            rem = max(0.1, settle_req - settle_elapsed) if ready_ts > 0.0 else settle_req
            wait_msg = (
                f"⏳ [紅色全自動] 已決策 [{plan.chosen_skill}] → {plan.rec_name}，"
                f"等待鏡頭與技能欄穩定 ({rem:.1f}s)..."
            )
            with self._state_lock:
                self.latest_auto_action_text = wait_msg
        elif self.auto_executor.can_execute_this_turn(now=current_time):
            if not self.sandbox_mode and attempts_done == self.BYPASS_TRIGGER_ATTEMPTS:
                outcome = self._begin_manual_to_auto_bypass(
                    hwnd, screen_color, screen_w, screen_h, frame_crop, current_time
                )
                if outcome == "claimed":
                    return

            if (
                not self.sandbox_mode
                and attempts_done == 2
                and not self._bypass_used_this_turn
                and self._bypass_count_this_turn == 0
                and current_time >= self._bypass_cooldown_until
            ):
                det_auto = self.auto_mode_detector.detect(screen_color, check_auto_bar=True)
                if det_auto.state == AutoModeState.AUTO or det_auto.has_auto_bar:
                    if det_auto.button_center_norm is not None:
                        self._bypass_btn_norm = det_auto.button_center_norm
                    self._bypass_state = "RESTORING"
                    self._bypass_restore_started_ts = current_time
                    self._bypass_restore_attempts = 0
                    self._bypass_turn_advanced = False
                    self._bypass_used_this_turn = True
                    self._bypass_count_this_turn = 1
                    self._step_red_mode_auto_bypass(
                        hwnd, screen_color, screen_w, screen_h, frame_crop, is_my_turn, current_time
                    )
                    return

            if not self.sandbox_mode and attempts_done > self.MAX_TURN_RETRIES:
                reason_msg = (
                    f"單回合連續重試達上限 ({self.MAX_TURN_RETRIES} 次)，"
                    "疑似畫面無回應，已自動暫停點擊"
                )
                logger.warning(f"🛑 [AutoExecutor] {reason_msg}")
                self._handle_emergency_stop(reason_msg)
            else:
                self._had_normal_attempt_this_turn = True
                repo_ref = self.repository
                priority_fn: Any = (
                    (lambda name, r=repo_ref: int(r.get_tag_info(name).get("priority", 99)))
                    if repo_ref is not None
                    else None
                )
                try:
                    _, action_msg = self.auto_executor.execute_turn_action(
                        hwnd=hwnd,
                        img_w=screen_w,
                        img_h=screen_h,
                        active_shiki_name=plan.active_shiki,
                        chosen_skill=plan.chosen_skill,
                        scope=plan.skill_scope,
                        target_slot=plan.rec_slot,
                        target_name=plan.rec_name,
                        target_is_enemy=plan.target_is_enemy,
                        available_skills=plan.skill_states,
                        skill_mapping=skill_mapping_snapshot,
                        physical_slots=self.turn_detector.get_effective_physical_slots(screen_w, screen_h),
                        my_status=my_status,
                        opp_status=opp_status,
                        crop=frame_crop,
                        skip_initial_reaction_sleep=True,
                        skills_detail=plan.payload.get("active_shikigami_skills"),
                        priority_fn=priority_fn,
                        frame_latency_ms=frame_latency_ms,
                    )
                    if action_msg:
                        if self.sandbox_mode and self.auto_executor.last_virtual_action is not None:
                            vrec = self.auto_executor.last_virtual_action
                            sig = (vrec.actor_name, vrec.chosen_skill, vrec.target_slot, vrec.target_name)
                            if sig != self._last_virtual_sig or not self._virtual_action_history:
                                self._last_virtual_sig = sig
                                slot_desc = f"{vrec.target_slot} " if vrec.target_slot else ""
                                entry = (
                                    f"• {vrec.actor_name} [{vrec.chosen_skill}] -> {slot_desc}{vrec.target_name} "
                                    f"({vrec.rule_reason}, {vrec.latency_ms:.1f}ms)"
                                )
                                self._virtual_action_history.appendleft(entry)
                            hist_block = "\n".join(self._virtual_action_history)
                            combined_virtual = f"{action_msg}\n[Virtual Execution Log]\n{hist_block}"
                            self._set_auto_status_message(combined_virtual)
                        else:
                            self._set_auto_status_message(action_msg)
                except Exception as exec_err:
                    logger.warning(
                        f"⚠️ [AutoExecutor] 回合執行異常 (已隔離恢復): {exec_err}", exc_info=True
                    )

    def _schedule_combined_advice_text(self, root_window: tk.Tk) -> None:
        """Combines Red Mode status prefix with tactical advice and schedules a UI refresh."""
        with self._state_lock:
            auto_txt = self.latest_auto_action_text
            adv_txt = self.latest_advice_text
            if auto_txt and adv_txt:
                advice_to_show = f"{auto_txt}\n\n{adv_txt}"
            else:
                advice_to_show = auto_txt or adv_txt

        if advice_to_show and not self._is_cancelled():
            self.presenter.schedule_advice_text(root_window, advice_to_show, self._is_cancelled)

    def _battle_loop(
        self,
        root_window: tk.Tk,
        my_draft: list[str],
        opp_draft: list[str],
        preferred_hwnd: int | None = None,
        from_five_picks_lock: bool = False,
    ) -> None:
        clicker = CaptureEngine()
        with self._state_lock:
            self.my_draft_live = list(my_draft)
            self.opp_draft_live = list(opp_draft)
            self.my_slot_map = {f"Slot {i + 1}": name for i, name in enumerate(my_draft)}
            self.last_turn_key = None
            self._decision_ready_ts = 0.0

        try:
            self.model_ready_event.clear()
            has_yolo_weights = os.path.isfile(resolve_asset_path(self.models.yolo_filename))
            if self.sandbox_mode and not has_yolo_weights and self.models.yolo_model is None:
                self.models.ensure_llm_loaded_async(
                    should_abort_fn=lambda: self.stop_requested or self.user_closed
                )
                self._vision_backend = "Weightless Geometric/CV"
            else:
                ready_ok = self.models.ensure_battle_ready(
                    should_abort_fn=lambda: self.stop_requested or self.user_closed
                )
                if not ready_ok:
                    if not self.sandbox_mode:
                        self.is_active_session = False
                        return
                    self._vision_backend = "Weightless Geometric/CV"

            if self.context_builder is None:
                self.context_builder = BattleContextBuilder(repo=self.repository)

            self.model_ready_event.set()
            windows_ensured = False
            logged_battle_entry = False

            while not self._is_cancelled():
                hwnd = self._resolve_battle_hwnd(clicker, preferred_hwnd)
                if not hwnd:
                    self._wake_event.wait(timeout=0.4)
                    self._wake_event.clear()
                    continue

                windll = getattr(ctypes, "windll", None)
                user32 = getattr(windll, "user32", None)
                if user32 is not None and user32.IsIconic(hwnd):
                    self.presenter.hide_overlay(root_window)
                    self._wake_event.wait(timeout=0.8)
                    self._wake_event.clear()
                    continue

                with self._state_lock:
                    win_title = self._bound_window_title
                if not win_title and win32gui is not None:
                    try:
                        win_title = str(win32gui.GetWindowText(hwnd) or "")
                    except Exception:
                        win_title = ""

                if self.sandbox_mode:
                    frame = clicker.capture_frame(
                        hwnd,
                        need_gray=False,
                        window_title=win_title,
                        allow_dwm_fallback=True,
                        allow_video_viewport_crop=True,
                    )
                else:
                    frame = clicker.capture_frame(hwnd, need_gray=False)
                if frame is None:
                    if self.sandbox_mode and getattr(clicker, "last_capture_occluded", False):
                        if not windows_ensured:
                            self.presenter.ensure_windows(
                                root_window=root_window,
                                show_overlay=False,
                                on_closed_by_user=self.on_ui_closed_by_user,
                                is_cancelled_fn=self._is_cancelled,
                                game_hwnd=hwnd,
                                is_red_mode=self.auto_battle_enabled,
                                on_panel_hidden=self._on_fullscreen_panel_hidden,
                                show_telemetry_strip=True,
                                allow_background_overlay=True,
                            )
                            windows_ensured = True
                        if self.show_overlay:
                            self.presenter.hide_overlay(root_window)
                        self.presenter.schedule_advice_text(
                            root_window,
                            f"⚠️ {OCCLUDED_BROWSER_WARNING}",
                            is_cancelled_fn=self._is_cancelled,
                        )
                        occ_telem = PipelineTelemetrySnapshot(
                            mode="virtual_red" if self.auto_battle_enabled else "yellow",
                            frame_ms=0.0,
                            vision_backend=OCCLUDED_BROWSER_WARNING,
                            target_window=win_title,
                            is_my_turn=False,
                            virtual_clicks=int(self.auto_executor.virtual_clicks_count),
                            physical_clicks=0,
                        )
                        self.presenter.schedule_telemetry(
                            root_window, occ_telem, self._is_cancelled
                        )
                        if callable(self._telemetry_callback):
                            try:
                                self._telemetry_callback(occ_telem)
                            except Exception:
                                pass
                        self._wake_event.wait(timeout=0.35)
                        self._wake_event.clear()
                        continue
                    self._wake_event.wait(timeout=0.25)
                    self._wake_event.clear()
                    continue

                frame_t0 = time.perf_counter()
                self._frame_seq += 1
                seq = self._frame_seq
                screen_color = frame.bgr
                screen_w, screen_h = frame.width, frame.height

                with self._state_lock:
                    cur_my_draft = list(self.my_draft_live)
                    cur_opp_draft = list(self.opp_draft_live)

                is_my_turn = self.turn_detector.is_my_turn(screen_color, frame_seq=seq)
                skill_states = self.turn_detector.detect_available_skills(screen_color, frame_seq=seq)
                if self._is_cancelled():
                    break

                self._try_capture_fallback_draft_templates(
                    screen_color, cur_my_draft, from_five_picks_lock, is_my_turn, time.time()
                )

                if not self.sandbox_mode or "predict_yolo" in self.models.__dict__ or self.models.yolo_model is not None:
                    results = self.models.predict_yolo(screen_color)
                    if results is None or self._is_cancelled():
                        break
                    boxes_data = self._extract_yolo_boxes(results)
                    self._vision_backend = "YOLOv8n (best.pt)"
                else:
                    boxes_data = detect_weightless_combat_boxes(screen_color, is_my_turn=is_my_turn)
                    self._vision_backend = "Weightless Geometric/CV"
                filtered_boxes, det_ally_onm, det_opp_onm = separate_backrow_onmyoji_boxes(
                    boxes_data,
                    screen_w,
                    screen_h,
                    ally_slot2_ref=(
                        self.parser.smooth_pos_my.get("Slot 2")
                        or self.parser.baseline_my.get("Slot 2")
                    ),
                    opp_slot2_ref=(
                        self.parser.smooth_pos_opp.get("Slot 2")
                        or self.parser.baseline_opp.get("Slot 2")
                    ),
                )
                current_time = time.time()

                # Brief fade-out guard ONLY right after 5th pick so Ban/Pick card exit doesn't flash early
                if (
                    from_five_picks_lock
                    and not self.battle_has_started
                    and not is_my_turn
                    and (current_time - self.session_start_time) < self.DRAFT_FADE_GRACE_SEC
                ):
                    self._wake_event.wait(timeout=self.POLL_ENTRY_SETTLE)
                    self._wake_event.clear()
                    continue

                raw_opp_pts, raw_my_pts = self._extract_valid_combat_points(
                    filtered_boxes, screen_w, screen_h
                )
                gate_action = self._handle_battle_entry_and_calibration(
                    root_window, hwnd, raw_opp_pts, raw_my_pts, screen_w, screen_h,
                    is_my_turn, current_time, from_five_picks_lock,
                )
                if gate_action == "break":
                    break
                if gate_action == "continue":
                    continue

                turn_just_returned = bool(is_my_turn and not self._last_my_turn_flag)
                self._last_my_turn_flag = bool(is_my_turn)

                my_status, opp_status = self.parser.parse_frame(
                    cur_my_draft, cur_opp_draft, filtered_boxes, screen_w, screen_height=screen_h
                )
                if self.has_calibrated_on_my_turn:
                    reset_opp, reset_my = self._self_heal_partial_camp_drift(
                        screen_w=screen_w,
                        is_my_turn=is_my_turn,
                        turn_just_returned=turn_just_returned,
                    )
                    if reset_opp or reset_my:
                        my_status, opp_status = self.parser.parse_frame(
                            cur_my_draft, cur_opp_draft, filtered_boxes, screen_w, screen_height=screen_h
                        )

                self.latest_onmyoji_spatial = estimate_onmyoji_positions(
                    my_status,
                    opp_status,
                    screen_w,
                    screen_h,
                    detected_ally_box=det_ally_onm,
                    detected_opp_box=det_opp_onm,
                )

                my_alive_count = sum(1 for info in my_status.values() if info.get("alive", False))
                opp_alive_count = sum(1 for info in opp_status.values() if info.get("alive", False))
                total_alive = my_alive_count + opp_alive_count
                current_time = time.time()

                if not windows_ensured or self.presenter.needs_windows(self.show_overlay):
                    self.presenter.ensure_windows(
                        root_window=root_window,
                        show_overlay=self.show_overlay,
                        on_closed_by_user=self.on_ui_closed_by_user,
                        is_cancelled_fn=self._is_cancelled,
                        game_hwnd=hwnd,
                        is_red_mode=self.auto_battle_enabled,
                        on_panel_hidden=self._on_fullscreen_panel_hidden,
                        show_telemetry_strip=self.sandbox_mode,
                        allow_background_overlay=self.sandbox_mode,
                    )
                    windows_ensured = True
                else:
                    self.presenter.sync_tactical_panel(
                        root_window=root_window,
                        game_hwnd=hwnd,
                        is_red_mode=self.auto_battle_enabled,
                        is_cancelled_fn=self._is_cancelled,
                        on_panel_hidden=self._on_fullscreen_panel_hidden,
                    )

                if not logged_battle_entry:
                    logged_battle_entry = True
                    with self.models.yolo_lock:
                        tpl_cnt = len(self.action_bar_detector.prep_templates)
                    logger.info(
                        f"⚔️ [BattleLoop] 已進入實戰追蹤 | hwnd={hwnd} | 畫面={screen_w}x{screen_h} "
                        f"| 我方存活={my_alive_count} 敵方存活={opp_alive_count} "
                        f"| 頭像模板={tpl_cnt}/5 "
                        f"| overlay={self.show_overlay} auto_red={self.auto_battle_enabled}"
                    )

                raw_enemy_count = len(raw_opp_pts)
                raw_ally_count = len(raw_my_pts)
                plan = self._sync_turn_and_resolve_action(
                    screen_color,
                    seq,
                    my_status,
                    opp_status,
                    is_my_turn,
                    skill_states,
                    current_time,
                    preserve_advice_on_empty=(
                        not is_my_turn and (raw_enemy_count + raw_ally_count) == 0
                    ),
                )
                if not self.sandbox_mode and self._bypass_state == "IDLE":
                    self.auto_executor.observe_turn_state(is_my_turn)
                elif self.sandbox_mode:
                    self.auto_executor.observe_turn_state(is_my_turn)
                skill_mapping_snapshot = dict(
                    self.turn_detector.get_skill_mapping(screen_color, frame_seq=seq)
                )

                frame_ms = (time.perf_counter() - frame_t0) * 1000.0
                if self.sandbox_mode:
                    if total_alive >= 1 or is_my_turn:
                        self.no_box_start_time = 0.0
                        self._dispatch_reasoning_and_auto_execution(
                            hwnd, screen_w, screen_h, frame.crop, screen_color, my_status, opp_status,
                            is_my_turn, plan, skill_mapping_snapshot, current_time,
                            frame_latency_ms=frame_ms,
                        )
                    if self.show_overlay:
                        self.presenter.schedule_overlay_frame(
                            root_window=root_window,
                            hwnd=hwnd,
                            my_status=my_status,
                            opp_status=opp_status,
                            total_alive=total_alive,
                            img_w=screen_w,
                            img_h=screen_h,
                            is_my_turn=is_my_turn,
                            target_slot=plan.rec_slot,
                            target_is_enemy=plan.target_is_enemy,
                            turn_detector=self.turn_detector,
                            skill_states=plan.skill_states,
                            skill_mapping=skill_mapping_snapshot,
                            crop=frame.crop,
                            is_cancelled_fn=self._is_cancelled,
                            virtual_action=self.auto_executor.last_virtual_action,
                            show_sandbox_banner=True,
                            allow_background_overlay=True,
                        )
                    telem = PipelineTelemetrySnapshot(
                        mode="virtual_red" if self.auto_battle_enabled else "yellow",
                        frame_ms=float(frame_ms),
                        vision_backend=self._vision_backend,
                        target_window=win_title,
                        is_my_turn=bool(is_my_turn),
                        virtual_clicks=int(self.auto_executor.virtual_clicks_count),
                        physical_clicks=0,
                    )
                    self.presenter.schedule_telemetry(root_window, telem, self._is_cancelled)
                    if callable(self._telemetry_callback):
                        try:
                            self._telemetry_callback(telem)
                        except Exception:
                            pass
                else:
                    if self.show_overlay:
                        self.presenter.schedule_overlay_frame(
                            root_window=root_window,
                            hwnd=hwnd,
                            my_status=my_status,
                            opp_status=opp_status,
                            total_alive=total_alive,
                            img_w=screen_w,
                            img_h=screen_h,
                            is_my_turn=is_my_turn,
                            target_slot=plan.rec_slot,
                            target_is_enemy=plan.target_is_enemy,
                            turn_detector=self.turn_detector,
                            skill_states=plan.skill_states,
                            skill_mapping=skill_mapping_snapshot,
                            crop=frame.crop,
                            is_cancelled_fn=self._is_cancelled,
                        )

                    need_match_end_probe = bool(
                        self._combat_targets_confirmed
                        and not is_my_turn
                        and (
                            raw_enemy_count == 0
                            or raw_ally_count == 0
                            or opp_alive_count == 0
                            or my_alive_count == 0
                            or self._hidden_zero_start_time > 0.0
                        )
                    )
                    match_end_auto_state = AutoModeState.MANUAL
                    if need_match_end_probe:
                        auto_det = self.auto_mode_detector.detect(screen_color, check_auto_bar=True)
                        match_end_auto_state = (
                            AutoModeState.AUTO
                            if (auto_det.state == AutoModeState.AUTO or auto_det.has_auto_bar)
                            else auto_det.state
                        )
                    match_ended, match_end_reason = self._evaluate_yolo_match_end(
                        raw_enemy_count,
                        raw_ally_count,
                        is_my_turn,
                        current_time,
                        tracked_enemy_alive=opp_alive_count,
                        tracked_ally_alive=my_alive_count,
                        auto_mode_state=match_end_auto_state,
                    )
                    if (
                        not match_ended
                        and need_match_end_probe
                        and match_end_auto_state == AutoModeState.HIDDEN
                    ):
                        fast_hit, fast_reason = self._probe_fast_settlement_banner(
                            screen_color, current_time
                        )
                        if fast_hit:
                            match_ended = True
                            match_end_reason = fast_reason
                    if match_ended:
                        logger.info(
                            f"🏁 [BattleLoop] YOLO 完場判定觸發 ({match_end_reason})，"
                            "自動停止紅燈操作、隱藏戰術面板與 HUD 並釋放模型。"
                        )
                        self.reset_to_blank(root_window)
                        break

                    if (raw_enemy_count + raw_ally_count) >= 1 and self._single_wipe_start_time == 0.0:
                        self._dispatch_reasoning_and_auto_execution(
                            hwnd, screen_w, screen_h, frame.crop, screen_color, my_status, opp_status,
                            is_my_turn, plan, skill_mapping_snapshot, current_time,
                            frame_latency_ms=frame_ms,
                        )

                self._schedule_combined_advice_text(root_window)
                poll_sec = (
                    self.POLL_MY_TURN
                    if (is_my_turn or self._bypass_state != "IDLE")
                    else self.POLL_OPP_TURN
                )
                self._wake_event.wait(timeout=poll_sec)
                self._wake_event.clear()

        except Exception as loop_exc:
            logger.exception(f"❌ [BattleLoop] 主循環發生未預期異常: {loop_exc}")
        finally:
            self.auto_executor.stop_immediately()
            self.is_active_session = False
            self.model_ready_event.set()

    def trigger_analysis(
        self,
        root_window: tk.Tk,
        my_draft: list[str],
        opp_draft: list[str],
        screen_color: Any = None,
        hwnd: int = 0,
        sync_wait: bool = False,
        from_five_picks_lock: bool = False,
    ) -> None:
        current_time = time.time()
        self.root_window = root_window

        with self.session_lock:
            if self.user_closed:
                return

            if self.battle_thread and self.battle_thread.is_alive():
                self.stop_requested = True
                self.wake_loop()
                self.battle_thread.join(timeout=1.0)

            self.battle_has_started = False
            self._reset_entry_gate_state()
            self._reset_bypass_state()
            self.no_box_start_time = 0.0

            with self._state_lock:
                self.latest_advice_text = ""
                self.latest_auto_action_text = ""
                self.my_slot_map.clear()
                self.last_turn_key = None
                self._decision_ready_ts = 0.0
                self.latest_onmyoji_spatial = None
                self._cached_onmyoji_profile = None
                self._virtual_action_history.clear()
                self._last_virtual_sig = None

            if self.auto_battle_enabled:
                self.auto_executor.reset_for_match()
                self.auto_executor.start_kill_switch_monitor(on_emergency_stop=self._handle_emergency_stop)
            else:
                self.auto_executor.stop_immediately()

            with self.models.yolo_lock:
                # CRITICAL: Preserve locked 5-pick draft portrait templates across battle entry & mode toggles!
                if not self.action_bar_detector.has_locked_templates:
                    self.action_bar_detector.reset()
                    if isinstance(screen_color, np.ndarray) and len(my_draft) == 5:
                        self.action_bar_detector.capture_prep_templates(
                            screen_color, our_picks=my_draft, lock_on_success=True
                        )
                else:
                    self.action_bar_detector.bind_picks(my_draft)
                self.parser.reset_baseline()
                self.turn_detector.reset_cache()

            self._match_ended_event.clear()
            self.is_active_session = True
            self.stop_requested = False
            self.session_start_time = current_time
            self._wake_event.clear()

            self.battle_thread = threading.Thread(
                target=self._battle_loop,
                args=(root_window, list(my_draft), list(opp_draft), int(hwnd), bool(from_five_picks_lock)),
                name="BattleCoordinatorLoop",
                daemon=True,
            )
            self.battle_thread.start()

        if sync_wait:
            self.model_ready_event.wait(timeout=3.0)
