"""AI Tactical Advice Floating Panel for Onmyoji Tactical Helper.

Displays real-time Gemma-4 or rule-based tactical advice inside a topmost non-activating
(`WS_EX_NOACTIVATE`) Tkinter Toplevel window without stealing keyboard/mouse focus from the game.
"""

import logging
import math
import tkinter as tk
from collections.abc import Callable, Sequence

from onmyoji_helper.domain.models import PipelineTelemetrySnapshot
from onmyoji_helper.infra.win32_window import (
    WS_EX_NOACTIVATE,
    Rect,
    apply_extended_window_style,
    enumerate_monitor_work_areas,
    get_tk_win32_hwnd,
    get_window_outer_rect,
    rect_intersection_area,
    set_window_outer_rect,
)

logger = logging.getLogger("OnmyojiHelper")

DEFAULT_PANEL_WIDTH: int = 520
DEFAULT_PANEL_HEIGHT: int = 320
MIN_PANEL_WIDTH: int = 280
MIN_PANEL_HEIGHT: int = 160


def _clamp(val: int, lo: int, hi: int) -> int:
    if hi < lo:
        return lo
    return max(lo, min(hi, val))


def _rect_center(rect: Rect) -> tuple[float, float]:
    return ((rect[0] + rect[2]) * 0.5, (rect[1] + rect[3]) * 0.5)


def compute_non_overlapping_panel_rect(
    game_rect: Rect,
    monitor_work_areas: Sequence[Rect],
    preferred_size: tuple[int, int] = (DEFAULT_PANEL_WIDTH, DEFAULT_PANEL_HEIGHT),
    min_size: tuple[int, int] = (MIN_PANEL_WIDTH, MIN_PANEL_HEIGHT),
    avoid_rects: Sequence[Rect] = (),
    margin_px: int = 8,
) -> Rect | None:
    """Computes an outer `(left, top, right, bottom)` panel rect with zero overlap against `game_rect`.

    Searches exterior strips on the game's monitor first (`Right -> Left -> Below -> Above`),
    then adjacent monitors in multi-monitor setups, then shrunk exterior strips (`>= min_size`)
    while avoiding `avoid_rects` (such as `MainWindow`) when space permits.
    Returns `None` only when no non-overlapping exterior region `>= min_size` exists anywhere.
    """
    works = [
        (int(w[0]), int(w[1]), int(w[2]), int(w[3]))
        for w in monitor_work_areas
        if w[2] > w[0] and w[3] > w[1]
    ]
    if not works:
        return None

    pw = max(1, int(preferred_size[0]))
    ph = max(1, int(preferred_size[1]))
    mw = max(1, min(pw, int(min_size[0])))
    mh = max(1, min(ph, int(min_size[1])))
    g = (int(game_rect[0]), int(game_rect[1]), int(game_rect[2]), int(game_rect[3]))
    if g[2] <= g[0] or g[3] <= g[1]:
        w0 = works[0]
        if (w0[2] - w0[0]) >= mw and (w0[3] - w0[1]) >= mh:
            cw, ch = min(pw, w0[2] - w0[0]), min(ph, w0[3] - w0[1])
            return (w0[2] - cw - margin_px if w0[2] - w0[0] >= cw + margin_px else w0[0], w0[3] - ch, (w0[2] - margin_px if w0[2] - w0[0] >= cw + margin_px else w0[0] + cw), w0[3])
        return None

    gcx, gcy = _rect_center(g)
    clean_avoid = [
        (int(a[0]), int(a[1]), int(a[2]), int(a[3]))
        for a in avoid_rects
        if a[2] > a[0] and a[3] > a[1]
    ]

    # Rank monitors: primary containing monitor (largest intersection with game_rect) first
    def _monitor_sort_key(work: Rect) -> tuple[int, float]:
        ov = rect_intersection_area(work, g)
        mcx, mcy = _rect_center(work)
        dist = math.hypot(mcx - gcx, mcy - gcy)
        return (0 if ov > 0 else 1, -float(ov) if ov > 0 else dist)

    sorted_works = sorted(works, key=_monitor_sort_key)

    candidates: list[tuple[tuple[int, int, int, int, int, int, int, int], Rect]] = []

    def _try_add(cand: Rect, work: Rect, monitor_rank: int, side_rank: int, gap_used: int) -> None:
        cw = cand[2] - cand[0]
        ch = cand[3] - cand[1]
        if cw < mw or ch < mh:
            return
        if cand[0] < work[0] or cand[1] < work[1] or cand[2] > work[2] or cand[3] > work[3]:
            return
        if rect_intersection_area(cand, g) != 0:
            return
        is_full = cw >= pw and ch >= ph
        avoid_ov = sum(rect_intersection_area(cand, ar) for ar in clean_avoid)
        # Edge proximity to game_rect (prefer docking close to the game client when on same side)
        dx_edge = max(0, max(g[0] - cand[2], cand[0] - g[2]))
        dy_edge = max(0, max(g[1] - cand[3], cand[1] - g[3]))
        edge_dist = dx_edge + dy_edge
        key = (
            0 if is_full else 1,
            monitor_rank,
            1 if avoid_ov > 0 else 0,
            avoid_ov,
            -(cw * ch),
            side_rank,
            0 if gap_used > 0 else 1,
            edge_dist,
        )
        candidates.append((key, cand))

    for mon_rank, work in enumerate(sorted_works):
        wl, wt, wr, wb = work
        ww, wh = wr - wl, wb - wt
        if ww < mw or wh < mh:
            continue

        # Build anchor hints for X and Y (including docking cleanly below avoided panels like MainWindow)
        avoid_bottom_ys = [ar[3] + margin_px for ar in clean_avoid if wt <= ar[3] <= wb]

        if rect_intersection_area(work, g) == 0:
            # Whole monitor is completely disjoint from game_rect (secondary monitor)
            cw = min(pw, ww)
            ch = min(ph, wh)
            x_opts = {
                _clamp(wl + margin_px, wl, wr - cw),
                _clamp(wr - cw - margin_px, wl, wr - cw),
                _clamp(g[0], wl, wr - cw),
            }
            y_opts = {
                _clamp(g[1], wt, wb - ch),
                _clamp(g[3] - ch, wt, wb - ch),
                _clamp(wt + margin_px, wt, wb - ch),
                _clamp(wb - ch - margin_px, wt, wb - ch),
                *(_clamp(ay, wt, wb - ch) for ay in avoid_bottom_ys),
            }
            side_pref = 0 if wl >= g[2] else (1 if wr <= g[0] else (2 if wt >= g[3] else 3))
            for cx in x_opts:
                for cy in y_opts:
                    _try_add((cx, cy, cx + cw, cy + ch), work, mon_rank, side_pref, margin_px)
            continue

        gaps = (margin_px, 0) if margin_px > 0 else (0,)
        for gap in gaps:
            strips: list[tuple[int, Rect]] = [
                (0, (max(wl, g[2] + gap), wt, wr, wb)),  # Right of game
                (1, (wl, wt, min(wr, g[0] - gap), wb)),  # Left of game
                (2, (wl, max(wt, g[3] + gap), wr, wb)),  # Below game
                (3, (wl, wt, wr, min(wb, g[1] - gap))),  # Above game
            ]
            for side_rank, strip in strips:
                sl, st, sr, sb = strip
                sw, sh = sr - sl, sb - st
                if sw < mw or sh < mh:
                    continue
                cw = min(pw, sw)
                ch = min(ph, sh)
                if side_rank in (0, 1):
                    x = sl if side_rank == 0 else (sr - cw)
                    y_opts = {
                        _clamp(g[1], st, sb - ch),
                        _clamp(g[3] - ch, st, sb - ch),
                        _clamp(st + (margin_px if st == wt else 0), st, sb - ch),
                        _clamp(sb - ch - (margin_px if sb == wb else 0), st, sb - ch),
                        *(_clamp(ay, st, sb - ch) for ay in avoid_bottom_ys),
                    }
                    for y in y_opts:
                        _try_add((x, y, x + cw, y + ch), work, mon_rank, side_rank, gap)
                else:
                    y = st if side_rank == 2 else (sb - ch)
                    x_opts = {
                        _clamp(g[0], sl, sr - cw),
                        _clamp((g[0] + g[2] - cw) // 2, sl, sr - cw),
                        _clamp(g[2] - cw, sl, sr - cw),
                        _clamp(sl + (margin_px if sl == wl else 0), sl, sr - cw),
                        _clamp(sr - cw - (margin_px if sr == wr else 0), sl, sr - cw),
                    }
                    for x in x_opts:
                        _try_add((x, y, x + cw, y + ch), work, mon_rank, side_rank, gap)

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    chosen = candidates[0][1]
    if rect_intersection_area(chosen, g) != 0:
        return None
    return chosen


class AITacticalUI:
    """Floating topmost window displaying real-time tactical recommendations."""

    def __init__(
        self,
        parent_root: tk.Tk,
        close_callback: Callable[[], None] | None = None,
        game_hwnd: int = 0,
        avoid_hwnd: int = 0,
        is_red_mode: bool = False,
        show_telemetry_strip: bool = False,
    ) -> None:
        """Initializes the non-activating Toplevel window, docking outside `game_hwnd` when supplied."""
        self.parent_root: tk.Tk = parent_root
        self.window: tk.Toplevel = tk.Toplevel(parent_root)
        self.window.title("AI 助手")
        self.window.geometry(f"{DEFAULT_PANEL_WIDTH}x{DEFAULT_PANEL_HEIGHT}")
        self.window.resizable(True, True)
        self.window.minsize(MIN_PANEL_WIDTH, MIN_PANEL_HEIGHT)
        self.window.attributes("-topmost", True)
        self.window.configure(bg="#121212")
        self.close_callback: Callable[[], None] | None = close_callback
        self.show_telemetry_strip: bool = bool(show_telemetry_strip)
        self._last_docked_game_rect: Rect | None = None
        self._hidden_for_no_space: bool = False
        self._warned_fullscreen_hidden: bool = False

        if game_hwnd:
            # Keep hidden until docked cleanly outside the game client area so it never flashes on top
            self.window.withdraw()

        self.window.protocol("WM_DELETE_WINDOW", self._on_close)

        self.box_frame: tk.Frame = tk.Frame(
            self.window,
            bg="#121212",
            highlightbackground="#FFFFFF",
            highlightthickness=1,
        )
        self.box_frame.pack(fill=tk.BOTH, expand=True, padx=15, pady=(15, 6 if self.show_telemetry_strip else 15))

        self.lbl_advice: tk.Label = tk.Label(
            self.box_frame,
            text="",
            font=("Microsoft JhengHei", 10),
            fg="#FFFFFF",
            bg="#1C1C1E",
            wraplength=430,
            justify="left",
            anchor="nw",
        )
        self.lbl_advice.pack(fill=tk.BOTH, expand=True, padx=12, pady=12)

        self.telemetry_frame: tk.Frame | None = None
        self.lbl_telemetry_top: tk.Label | None = None
        self.lbl_telemetry_bot: tk.Label | None = None
        if self.show_telemetry_strip:
            self.telemetry_frame = tk.Frame(
                self.window,
                bg="#161618",
                highlightbackground="#2C2C2E",
                highlightthickness=1,
            )
            self.telemetry_frame.pack(fill=tk.X, padx=15, pady=(0, 10))
            self.lbl_telemetry_top = tk.Label(
                self.telemetry_frame,
                text="Mode: -- | Frame: -- ms | Vision: --",
                font=("Consolas", 8),
                fg="#64D2FF",
                bg="#161618",
                wraplength=460,
                justify="left",
                anchor="w",
            )
            self.lbl_telemetry_top.pack(fill=tk.X, padx=8, pady=(4, 1))
            self.lbl_telemetry_bot = tk.Label(
                self.telemetry_frame,
                text="Isolation: Deterministic Rule Plan != Advisory Text | Guard: Zero-Log | No Credentials | Virtual Input",
                font=("Consolas", 8),
                fg="#8E8E93",
                bg="#161618",
                wraplength=460,
                justify="left",
                anchor="w",
            )
            self.lbl_telemetry_bot.pack(fill=tk.X, padx=8, pady=(0, 4))

        if game_hwnd:
            self.dock_outside_game(
                game_hwnd=game_hwnd,
                avoid_hwnd=avoid_hwnd,
                hide_if_no_space=is_red_mode,
            )
            return

        # Complete normal Tkinter mapping first, then apply 64-bit safe WS_EX_NOACTIVATE
        self.window.deiconify()
        self.window.update_idletasks()
        try:
            hwnd = get_tk_win32_hwnd(self.window)
            apply_extended_window_style(hwnd, WS_EX_NOACTIVATE, topmost=True)
        except Exception as exc:
            logger.debug(f"⚠️ [AITacticalUI] Failed to apply WS_EX_NOACTIVATE: {exc}")

    def _collect_avoid_rects(self, avoid_hwnd: int) -> list[Rect]:
        rects: list[Rect] = []
        if avoid_hwnd:
            r = get_window_outer_rect(avoid_hwnd, use_root=True)
            if r is not None:
                rects.append(r)
            return rects
        try:
            if self.parent_root is not None and self.parent_root.winfo_exists() and self.parent_root.winfo_viewable():
                pr_hwnd = get_tk_win32_hwnd(self.parent_root)
                r = get_window_outer_rect(pr_hwnd, use_root=True)
                if r is not None:
                    rects.append(r)
        except Exception:
            pass
        return rects

    def dock_outside_game(
        self,
        game_hwnd: int,
        avoid_hwnd: int = 0,
        hide_if_no_space: bool = True,
    ) -> bool:
        """Places or resizes `AITacticalUI` strictly outside `game_hwnd` (`intersection_area == 0`).

        Returns True when docked cleanly on screen, or False when hidden in Red Mode due to zero
        available exterior space (e.g., borderless fullscreen on a single monitor).
        """
        if not self.winfo_exists():
            return False

        self.window.update_idletasks()
        game_rect = get_window_outer_rect(game_hwnd, use_root=True)
        if game_rect is None:
            if self.window.state() != "normal":
                self.window.deiconify()
            self.window.update_idletasks()
            try:
                apply_extended_window_style(get_tk_win32_hwnd(self.window), WS_EX_NOACTIVATE, topmost=True)
            except Exception:
                pass
            return True

        ai_hwnd = get_tk_win32_hwnd(self.window)
        curr_ai_rect = get_window_outer_rect(ai_hwnd, use_root=False)
        still_clear = (
            curr_ai_rect is not None
            and rect_intersection_area(curr_ai_rect, game_rect) == 0
        )
        if (
            game_rect == self._last_docked_game_rect
            and still_clear
            and self.window.state() == "normal"
            and not self._hidden_for_no_space
        ):
            return True

        work_areas = enumerate_monitor_work_areas()
        avoid_rects = self._collect_avoid_rects(avoid_hwnd)
        target_rect = compute_non_overlapping_panel_rect(
            game_rect=game_rect,
            monitor_work_areas=work_areas,
            preferred_size=(DEFAULT_PANEL_WIDTH, DEFAULT_PANEL_HEIGHT),
            min_size=(MIN_PANEL_WIDTH, MIN_PANEL_HEIGHT),
            avoid_rects=avoid_rects,
        )

        self._last_docked_game_rect = game_rect

        if target_rect is None:
            if hide_if_no_space:
                self._hidden_for_no_space = True
                if self.window.state() != "withdrawn":
                    self.window.withdraw()
                return False

            # Yellow Mode fallback (zero auto-clicks): minimize overlap by parking top-right off-center
            self._hidden_for_no_space = False
            w0 = work_areas[0] if work_areas else (0, 0, 1920, 1080)
            fx = max(w0[0], w0[2] - DEFAULT_PANEL_WIDTH - 12)
            fy = w0[1] + 12
            target_rect = (fx, fy, fx + DEFAULT_PANEL_WIDTH, fy + DEFAULT_PANEL_HEIGHT)

        self._hidden_for_no_space = False
        tx1, ty1, tx2, ty2 = target_rect
        tw = max(MIN_PANEL_WIDTH, tx2 - tx1)
        th = max(MIN_PANEL_HEIGHT, ty2 - ty1)

        self.lbl_advice.config(wraplength=max(160, tw - 76))
        if self.lbl_telemetry_top is not None:
            self.lbl_telemetry_top.config(wraplength=max(180, tw - 56))
        if self.lbl_telemetry_bot is not None:
            self.lbl_telemetry_bot.config(wraplength=max(180, tw - 56))
        # Seed approximate Tk client geometry first so Tk's layout mirrors the target outer dimensions,
        # then snap exact outer Win32 bounds via SetWindowPos.
        approx_cw = max(220, tw - 20)
        approx_ch = max(110, th - 48)
        self.window.geometry(f"{approx_cw}x{approx_ch}+{tx1}+{ty1}")
        if self.window.state() != "normal":
            self.window.deiconify()
        self.window.update_idletasks()

        ai_hwnd = get_tk_win32_hwnd(self.window)
        try:
            apply_extended_window_style(ai_hwnd, WS_EX_NOACTIVATE, topmost=True)
            set_window_outer_rect(ai_hwnd, target_rect, topmost=True, show=True)
            self.window.update_idletasks()
            actual_rect = get_window_outer_rect(ai_hwnd, use_root=False)
            if actual_rect is not None and rect_intersection_area(actual_rect, game_rect) > 0:
                if hide_if_no_space:
                    self._hidden_for_no_space = True
                    self.window.withdraw()
                    return False
        except Exception as exc:
            logger.debug(f"⚠️ [AITacticalUI] Win32 dock_outside_game skipped: {exc}")

        return True

    def winfo_exists(self) -> bool:
        """Returns True if the underlying Tkinter Toplevel still exists."""
        try:
            return bool(self.window.winfo_exists())
        except Exception:
            return False

    def update_advice(self, advice_text: str) -> None:
        """Updates the tactical advice text inside the display box."""
        try:
            if self.winfo_exists():
                self.lbl_advice.config(text=advice_text)
        except Exception as exc:
            logger.debug(f"[AITacticalUI] Advice label update skipped: {exc}")

    def update_telemetry(self, snapshot: PipelineTelemetrySnapshot) -> None:
        """Updates the compact pipeline telemetry strip when enabled."""
        if not self.show_telemetry_strip:
            return
        try:
            if not self.winfo_exists():
                return
            if self.lbl_telemetry_top is not None:
                turn_txt = "My Turn" if snapshot.is_my_turn else "Waiting"
                self.lbl_telemetry_top.config(
                    text=(
                        f"Mode: {snapshot.mode.upper()} | Frame: {snapshot.frame_ms:.1f} ms | "
                        f"Vision: {snapshot.vision_backend} | Turn: {turn_txt}"
                    )
                )
            if self.lbl_telemetry_bot is not None:
                self.lbl_telemetry_bot.config(
                    text=(
                        f"Isolation: {snapshot.decision_isolation} | "
                        f"Guard: {snapshot.guardrails} (V:{snapshot.virtual_clicks} P:{snapshot.physical_clicks})"
                    )
                )
        except Exception as exc:
            logger.debug(f"[AITacticalUI] Telemetry update skipped: {exc}")

    def reset_to_blank(self) -> None:
        """Clears the tactical advice text."""
        try:
            if self.winfo_exists():
                self.lbl_advice.config(text="")
        except Exception as exc:
            logger.debug(f"[AITacticalUI] Reset to blank skipped: {exc}")

    def _on_close(self) -> None:
        if callable(self.close_callback):
            try:
                self.close_callback()
            except Exception as exc:
                logger.warning(f"⚠️ [AITacticalUI] Close callback exception: {exc}")
        self.destroy()

    def destroy(self) -> None:
        """Safely destroys the Toplevel window."""
        try:
            if self.winfo_exists():
                self.window.destroy()
        except Exception as exc:
            logger.debug(f"[AITacticalUI] Window destroy skipped: {exc}")
