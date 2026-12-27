"""Thread-Safe Battle UI Presenter for Onmyoji Tactical Helper.

Marshals tactical text updates and HUD overlay rendering onto the Tkinter main thread
via `.after(0, ...)` with strict error isolation so UI glitches never disrupt CV or auto-clicks.
"""

from __future__ import annotations

import logging
import time
import tkinter as tk
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from onmyoji_helper.domain.models import CropOffset, PipelineTelemetrySnapshot, VirtualActionRecord
from onmyoji_helper.infra.win32_window import Rect, get_window_outer_rect
from onmyoji_helper.ui.tactical_panel import AITacticalUI

if TYPE_CHECKING:
    from onmyoji_helper.ui.hud_overlay import BattleOverlayUI

logger = logging.getLogger("OnmyojiHelper")


class BattlePresenter:
    """Manages lifecycle and main-thread updates for `AITacticalUI` and `BattleOverlayUI`."""

    def __init__(self) -> None:
        self.ai_ui: AITacticalUI | None = None
        self.overlay_ui: BattleOverlayUI | None = None
        self._last_warn_ts: float = 0.0
        self._session_epoch: int = 0
        self._overlay_generation: int = 0
        self._ai_ui_alive: bool = False
        self._overlay_ui_alive: bool = False
        self._ai_ui_internal: bool = False
        self._overlay_ui_internal: bool = False
        self._last_docked_game_rect: Rect | None = None
        self._last_docked_red_mode: bool | None = None
        self._fullscreen_hide_notified: bool = False

    def bump_epoch(self) -> int:
        """Advances the UI session epoch so stale queued `.after(0, ...)` callbacks are dropped."""
        self._session_epoch += 1
        self._overlay_generation += 1
        self._last_docked_game_rect = None
        self._last_docked_red_mode = None
        self._fullscreen_hide_notified = False
        return self._session_epoch

    def needs_windows(self, show_overlay: bool) -> bool:
        """Thread-safe check (zero Tkinter calls) whether advice/HUD creation should be scheduled."""
        ai_ok = (
            self._ai_ui_alive
            if self._ai_ui_internal
            else (self.ai_ui is not None)
        )
        if not ai_ok:
            return True
        if show_overlay:
            ov_ok = (
                self._overlay_ui_alive
                if self._overlay_ui_internal
                else (self.overlay_ui is not None)
            )
            if not ov_ok:
                return True
        return False

    def _warn_throttled(self, message: str) -> None:
        now = time.time()
        if now - self._last_warn_ts >= 5.0:
            self._last_warn_ts = now
            logger.warning(message)

    def ensure_windows(
        self,
        root_window: tk.Tk,
        show_overlay: bool,
        on_closed_by_user: Callable[[], None],
        is_cancelled_fn: Callable[[], bool],
        game_hwnd: int = 0,
        is_red_mode: bool = False,
        on_panel_hidden: Callable[[], None] | None = None,
        show_telemetry_strip: bool = False,
        allow_background_overlay: bool = False,
    ) -> None:
        """Schedules creation or refresh of tactical and HUD windows on the main thread."""
        req_epoch = self._session_epoch
        req_ov_gen = self._overlay_generation

        def _create() -> None:
            if req_epoch != self._session_epoch or is_cancelled_fn():
                return
            try:
                if self.ai_ui is None or not self.ai_ui.winfo_exists():
                    self.ai_ui = AITacticalUI(
                        root_window,
                        close_callback=on_closed_by_user,
                        game_hwnd=game_hwnd,
                        is_red_mode=is_red_mode,
                        show_telemetry_strip=show_telemetry_strip,
                    )
                    self._ai_ui_internal = True
                    docked = not getattr(self.ai_ui, "_hidden_for_no_space", False)
                else:
                    docked = (
                        self.ai_ui.dock_outside_game(
                            game_hwnd=game_hwnd,
                            hide_if_no_space=is_red_mode,
                        )
                        if game_hwnd
                        else True
                    )
                    if docked:
                        self.ai_ui.update_advice("⏳ 正在分析新對局戰術...")
                if game_hwnd:
                    self._last_docked_game_rect = get_window_outer_rect(game_hwnd, use_root=True)
                    self._last_docked_red_mode = bool(is_red_mode)
                if not docked and is_red_mode and not self._fullscreen_hide_notified:
                    self._fullscreen_hide_notified = True
                    if callable(on_panel_hidden):
                        on_panel_hidden()
                self._ai_ui_alive = True
            except Exception as exc:
                self._ai_ui_alive = False
                self._warn_throttled(f"⚠️ [BattlePresenter] 建立 AI 戰術面板異常 (不影響主循環): {exc}")

            if show_overlay:
                if req_ov_gen != self._overlay_generation:
                    return
                try:
                    from onmyoji_helper.ui.hud_overlay import BattleOverlayUI

                    if self.overlay_ui is None or not self.overlay_ui.winfo_exists():
                        self.overlay_ui = BattleOverlayUI(root_window)
                        self._overlay_ui_internal = True
                    if game_hwnd and hasattr(self.overlay_ui, "sync_position"):
                        if allow_background_overlay:
                            self.overlay_ui.sync_position(game_hwnd, allow_background_target=True)
                        else:
                            self.overlay_ui.sync_position(game_hwnd)
                    self._overlay_ui_alive = True
                except Exception as exc:
                    self._overlay_ui_alive = False
                    self._warn_throttled(f"⚠️ [BattlePresenter] 建立 Overlay 覆蓋層異常 (不影響主循環): {exc}")
            elif self.overlay_ui is not None:
                self._overlay_generation += 1
                ov_to_close = self.overlay_ui
                self.overlay_ui = None
                self._overlay_ui_alive = False
                self._overlay_ui_internal = False
                try:
                    ov_to_close.close()
                except Exception as exc:
                    logger.debug(f"[BattlePresenter] Overlay close on non-overlay mode skipped: {exc}")

        try:
            root_window.after(0, _create)
        except Exception as exc:
            self._warn_throttled(f"⚠️ [BattlePresenter] 排程 UI 初始化失敗: {exc}")

    def sync_tactical_panel(
        self,
        root_window: tk.Tk | None,
        game_hwnd: int,
        is_red_mode: bool,
        is_cancelled_fn: Callable[[], bool],
        on_panel_hidden: Callable[[], None] | None = None,
    ) -> None:
        """Re-docks `AITacticalUI` outside `game_hwnd` when the game moves, resizes, or changes mode."""
        if root_window is None or not game_hwnd or self.ai_ui is None or not self._ai_ui_internal:
            return
        game_rect = get_window_outer_rect(game_hwnd, use_root=True)
        if (
            game_rect == self._last_docked_game_rect
            and bool(is_red_mode) == self._last_docked_red_mode
        ):
            return
        self._last_docked_game_rect = game_rect
        self._last_docked_red_mode = bool(is_red_mode)
        req_epoch = self._session_epoch

        def _dock() -> None:
            if req_epoch != self._session_epoch or is_cancelled_fn() or self.ai_ui is None:
                return
            if not self.ai_ui.winfo_exists():
                self._ai_ui_alive = False
                return
            docked = self.ai_ui.dock_outside_game(
                game_hwnd=game_hwnd,
                hide_if_no_space=is_red_mode,
            )
            if not docked and is_red_mode and not self._fullscreen_hide_notified:
                self._fullscreen_hide_notified = True
                if callable(on_panel_hidden):
                    on_panel_hidden()

        try:
            root_window.after(0, _dock)
        except Exception as exc:
            logger.debug(f"[BattlePresenter] Tactical panel sync skipped: {exc}")

    def schedule_overlay_frame(
        self,
        root_window: tk.Tk,
        hwnd: int,
        my_status: dict[str, dict[str, Any]],
        opp_status: dict[str, dict[str, Any]],
        total_alive: int,
        img_w: int,
        img_h: int,
        is_my_turn: bool,
        target_slot: str | None,
        target_is_enemy: bool,
        turn_detector: Any,
        skill_states: dict[str, bool],
        skill_mapping: dict[str, str | None],
        crop: CropOffset | None,
        is_cancelled_fn: Callable[[], bool],
        virtual_action: VirtualActionRecord | None = None,
        show_sandbox_banner: bool = False,
        allow_background_overlay: bool = False,
    ) -> None:
        """Snapshots frame state (without retaining the 6MB image array) and schedules HUD draw."""
        req_epoch = self._session_epoch
        req_ov_gen = self._overlay_generation
        my_snap = {k: dict(v) for k, v in my_status.items()}
        opp_snap = {k: dict(v) for k, v in opp_status.items()}
        skills_snap = dict(skill_states)
        mapping_snap = dict(skill_mapping)

        def _draw() -> None:
            if (
                req_epoch != self._session_epoch
                or req_ov_gen != self._overlay_generation
                or is_cancelled_fn()
                or self.overlay_ui is None
                or not self.overlay_ui.winfo_exists()
            ):
                if self._overlay_ui_internal and (self.overlay_ui is None or not self.overlay_ui.winfo_exists()):
                    self._overlay_ui_alive = False
                return
            try:
                sync_ok = (
                    self.overlay_ui.sync_position(hwnd, allow_background_target=True)
                    if allow_background_overlay
                    else self.overlay_ui.sync_position(hwnd)
                )
                if sync_ok is False:
                    return
                self.overlay_ui.clear()
                if total_alive > 0:
                    self.overlay_ui.update_targets(
                        my_snap,
                        is_enemy=False,
                        img_w=img_w,
                        img_h=img_h,
                        target_slot=(target_slot if not target_is_enemy else None),
                        crop=crop,
                    )
                    self.overlay_ui.update_targets(
                        opp_snap,
                        is_enemy=True,
                        img_w=img_w,
                        img_h=img_h,
                        target_slot=(target_slot if target_is_enemy else None),
                        crop=crop,
                    )
                self.overlay_ui.update_skills(
                    detector=turn_detector,
                    is_my_turn=is_my_turn,
                    skill_states=skills_snap,
                    img_w=img_w,
                    img_h=img_h,
                    skill_mapping=mapping_snap,
                    crop=crop,
                )
                if show_sandbox_banner or virtual_action is not None:
                    self.overlay_ui.draw_virtual_click_plan(
                        virtual_action=virtual_action,
                        img_w=img_w,
                        img_h=img_h,
                        crop=crop,
                        show_sandbox_banner=show_sandbox_banner,
                    )
            except Exception as exc:
                self._warn_throttled(f"⚠️ [Overlay] 繪圖更新異常 (不影響辨識與自動戰鬥): {exc}")

        try:
            root_window.after(0, _draw)
        except Exception as exc:
            self._warn_throttled(f"⚠️ [Overlay] 排程繪圖異常: {exc}")

    def schedule_telemetry(
        self,
        root_window: tk.Tk | None,
        snapshot: PipelineTelemetrySnapshot,
        is_cancelled_fn: Callable[[], bool],
    ) -> None:
        """Schedules telemetry strip updates on `AITacticalUI` on the Tkinter main thread."""
        if root_window is None:
            return
        req_epoch = self._session_epoch

        def _apply() -> None:
            if req_epoch != self._session_epoch or is_cancelled_fn():
                return
            if self.ai_ui is not None and self.ai_ui.winfo_exists():
                self.ai_ui.update_telemetry(snapshot)

        try:
            root_window.after(0, _apply)
        except Exception as exc:
            logger.debug(f"[BattlePresenter] Telemetry schedule skipped: {exc}")

    def schedule_advice_text(
        self,
        root_window: tk.Tk | None,
        text: str,
        is_cancelled_fn: Callable[[], bool],
    ) -> None:
        """Schedules tactical advice text update on the main thread."""
        if root_window is None:
            return
        req_epoch = self._session_epoch

        def _apply() -> None:
            if req_epoch != self._session_epoch or is_cancelled_fn():
                return
            if self.ai_ui is not None and self.ai_ui.winfo_exists():
                self.ai_ui.update_advice(text)
            elif self._ai_ui_internal:
                self._ai_ui_alive = False

        try:
            root_window.after(0, _apply)
        except Exception as exc:
            logger.debug(f"[BattlePresenter] Advice text schedule skipped: {exc}")

    def hide_overlay(self, root_window: tk.Tk | None) -> None:
        """Hides the HUD overlay safely on the main thread when the game is minimized."""
        ov_ref = self.overlay_ui
        if root_window is None or ov_ref is None:
            return
        req_epoch = self._session_epoch
        req_ov_gen = self._overlay_generation

        def _hide() -> None:
            if req_epoch != self._session_epoch or req_ov_gen != self._overlay_generation:
                return
            try:
                if ov_ref.winfo_exists():
                    ov_ref.clear()
                    if ov_ref.window.state() == "normal":
                        ov_ref.window.withdraw()
            except Exception as exc:
                logger.debug(f"[BattlePresenter] Overlay hide skipped: {exc}")

        try:
            root_window.after(0, _hide)
        except Exception as exc:
            logger.debug(f"[BattlePresenter] Overlay hide schedule skipped: {exc}")

    def destroy_overlay(self, root_window: tk.Tk | None) -> None:
        """Destroys ONLY `overlay_ui` on the main thread while preserving `ai_ui` and `_session_epoch`."""
        self._overlay_generation += 1
        ov_to_destroy = self.overlay_ui
        self.overlay_ui = None
        self._overlay_ui_alive = False
        self._overlay_ui_internal = False
        if root_window is None or ov_to_destroy is None:
            return

        def _destroy_ov() -> None:
            try:
                ov_to_destroy.close()
            except Exception as exc:
                logger.debug(f"[BattlePresenter] Overlay destroy skipped: {exc}")

        try:
            root_window.after(0, _destroy_ov)
        except Exception as exc:
            logger.debug(f"[BattlePresenter] Overlay destroy schedule skipped: {exc}")

    def reset_blank(self, root_window: tk.Tk | None) -> None:
        """Clears text and overlay canvas elements on match completion."""
        self.bump_epoch()
        ui_ref = self.ai_ui
        ov_ref = self.overlay_ui
        if root_window is None:
            return

        def _clear() -> None:
            if ui_ref is not None and ui_ref.winfo_exists():
                ui_ref.reset_to_blank()
            if ov_ref is not None and ov_ref.winfo_exists():
                ov_ref.clear()

        try:
            root_window.after(0, _clear)
        except Exception as exc:
            logger.debug(f"[BattlePresenter] Blank reset schedule skipped: {exc}")

    def destroy_all(self, root_window: tk.Tk | None) -> None:
        """Destroys both floating windows safely on the main thread."""
        self.bump_epoch()
        ui_to_destroy = self.ai_ui
        ov_to_destroy = self.overlay_ui
        self.ai_ui = None
        self.overlay_ui = None
        self._ai_ui_alive = False
        self._overlay_ui_alive = False
        self._ai_ui_internal = False
        self._overlay_ui_internal = False
        if root_window is None:
            return

        def _destroy() -> None:
            if ui_to_destroy is not None:
                ui_to_destroy.destroy()
            if ov_to_destroy is not None:
                ov_to_destroy.close()

        try:
            root_window.after(0, _destroy)
        except Exception as exc:
            logger.debug(f"[BattlePresenter] Window destroy schedule skipped: {exc}")
