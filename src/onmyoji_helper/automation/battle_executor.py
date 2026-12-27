"""Auto-Battle Executor for Onmyoji Tactical Helper (Red Mode).

Executes Onmyoji combat turns in strict **Skill-First → Target-Second** order:
1. Clicks the chosen skill button (`S1 / S2 / S3 / S4`).
2. Pauses `0.20 ~ 0.28s` for the game UI to enter target-selection highlight mode.
3. Clicks the resolved target unit coordinate (enemy single-target, ally single-target,
   enemy AoE primary target, ally AoE center/alive unit, or active self unit).

Pairs a `1.0 ~ 1.5s` post-decision settle buffer on turn entry with a `1.2 ~ 1.8s`
automatic retry loop whenever the skill bar remains active (`TurnDetector.is_my_turn`),
while preserving `< 50 ms` `F12` / `ESC` emergency downgrade controls.
"""

import logging
import os
import random
import time
from collections.abc import Callable
from typing import Any

from onmyoji_helper.automation.coordinate_mapper import CoordinateMapper, MappedScreenPoint
from onmyoji_helper.automation.safety_guard import SafetyGuard
from onmyoji_helper.domain.models import UNKNOWN_SHIKIGAMI, CropOffset, VirtualActionRecord
from onmyoji_helper.infra.win32_input import perform_humanized_click
from onmyoji_helper.infra.win32_privilege import is_uipi_blocked_for_hwnd
from onmyoji_helper.infra.win32_window import (
    focus_game_root_window,
    get_root_hwnd,
    get_window_pid,
    get_window_title,
    matches_game_foreground,
)

win32gui: Any = None
try:
    import win32gui as _win32gui

    win32gui = _win32gui
except (ImportError, NotImplementedError, OSError):
    pass

logger = logging.getLogger("OnmyojiHelper")


class AutoBattleExecutor:
    """Executes skill-first, target-second mouse dispatch with automatic unfinished-turn retries."""

    def __init__(
        self,
        min_turn_cooldown: float = 1.2,
        retry_cooldown_range: tuple[float, float] | None = (1.2, 1.8),
        target_jitter_px: float = 6.0,
        skill_jitter_px: float = 4.0,
        reaction_delay_range: tuple[float, float] = (1.0, 1.5),
        inter_click_delay_range: tuple[float, float] = (0.20, 0.28),
        mouse_takeover_px: float = 0.0,
        input_backend: Callable[[str, int, int], bool] | None = None,
        foreground_checker: Callable[[int], bool] | None = None,
        client_to_screen_fn: Callable[[int, int, int, int, int], MappedScreenPoint | None] | None = None,
        key_checker: Callable[[int], bool] | None = None,
        uipi_checker: Callable[[int], bool] | None = None,
        sandbox_virtual_mode: bool = False,
    ) -> None:
        """Initializes skill-first executor, `1.2~1.8s` retry guard, and DPI coordinate mapper."""
        self.sandbox_virtual_mode: bool = bool(sandbox_virtual_mode)
        self.virtual_clicks_count: int = 0
        self.physical_clicks_count: int = 0
        self.last_virtual_action: VirtualActionRecord | None = None

        self.target_jitter_px: float = float(target_jitter_px)
        self.skill_jitter_px: float = float(skill_jitter_px)
        self.reaction_delay_range: tuple[float, float] = reaction_delay_range
        self.inter_click_delay_range: tuple[float, float] = inter_click_delay_range
        self.mouse_takeover_px: float = float(mouse_takeover_px)

        self._input_backend = input_backend
        self._foreground_checker = foreground_checker
        self._uipi_checker = uipi_checker

        self.mapper: CoordinateMapper = CoordinateMapper(custom_mapper=client_to_screen_fn)
        self.safety: SafetyGuard = SafetyGuard(
            min_turn_cooldown=min_turn_cooldown,
            retry_cooldown_range=retry_cooldown_range,
            key_checker=key_checker,
        )

        self._logged_non_fg_key: tuple[int, int] | None = None
        self._uipi_cache: dict[int, bool] = {}
        self._logged_uipi_pid: int | None = None
        self._last_self_reclaim_ts: float = 0.0
        self._self_reclaim_cooldown_sec: float = 3.0

    @property
    def emergency_stopped(self) -> bool:
        return self.safety.emergency_stopped

    @property
    def attempts_in_current_turn(self) -> int:
        return self.safety.attempts_in_current_turn

    def reset_for_match(self) -> None:
        self._last_self_reclaim_ts = 0.0
        self.virtual_clicks_count = 0
        self.physical_clicks_count = 0
        self.last_virtual_action = None
        self.safety.reset_for_match()

    def stop_immediately(self) -> None:
        self.safety.stop_immediately()

    def start_kill_switch_monitor(self, on_emergency_stop: Callable[[str], None] | None = None) -> None:
        self.safety.start_kill_switch_monitor(on_emergency_stop=on_emergency_stop)

    def stop_kill_switch_monitor(self) -> None:
        self.safety.stop_kill_switch_monitor()

    def trigger_emergency_stop(self, reason: str = "按下緊急煞車熱鍵") -> None:
        self.safety.trigger_emergency_stop(reason=reason)

    def poll_kill_switch_once(self) -> bool:
        return self.safety.poll_kill_switch_once()

    def observe_turn_state(self, is_my_turn: bool) -> None:
        self.safety.observe_turn_state(is_my_turn)

    def can_execute_this_turn(self, now: float | None = None) -> bool:
        return self.safety.can_execute_this_turn(now=now)

    def check_uipi_privilege_block(self, hwnd: int) -> bool:
        """Checks (with per-PID caching) if Windows UIPI blocks SendInput to an elevated game."""
        if self._uipi_checker is not None:
            return bool(self._uipi_checker(hwnd))
        game_pid = get_window_pid(hwnd)
        if game_pid <= 0:
            return False
        if game_pid not in self._uipi_cache:
            self._uipi_cache[game_pid] = is_uipi_blocked_for_hwnd(hwnd)
        blocked = self._uipi_cache[game_pid]
        if blocked and self._logged_uipi_pid != game_pid:
            self._logged_uipi_pid = game_pid
            logger.warning(
                f"⚠️ [AutoExecutor] UIPI 權限隔離偵測：遊戲進程 (pid={game_pid}) 以系統管理員運行，"
                "但目前助手為一般權限，SendInput 將被 Windows 攔截！請以系統管理員身分啟動助手。"
            )
        return blocked

    @staticmethod
    def _is_cursor_inside_hwnd(fg_hwnd: int) -> bool:
        """Returns True if the mouse cursor currently rests over `fg_hwnd` (e.g., helper UI)."""
        try:
            if not fg_hwnd or not win32gui.IsWindow(fg_hwnd):
                return False
            cx, cy = win32gui.GetCursorPos()
            left, top, right, bottom = win32gui.GetWindowRect(fg_hwnd)
            return left <= cx <= right and top <= cy <= bottom
        except Exception:
            return False

    def is_game_window_foreground(
        self,
        hwnd: int,
        allow_reclaim_from_self: bool = False,
        force_reclaim_from_self: bool = False,
    ) -> bool:
        """Verifies game visibility & foreground state (cooldown-guarded focus return from self)."""
        if self._foreground_checker is not None:
            return bool(self._foreground_checker(hwnd))
        try:
            if not hwnd or not win32gui.IsWindow(hwnd):
                return False
            game_root = get_root_hwnd(hwnd)
            if (
                win32gui.IsIconic(hwnd)
                or win32gui.IsIconic(game_root)
                or not win32gui.IsWindowVisible(game_root)
            ):
                return False

            game_pid = get_window_pid(game_root) or get_window_pid(hwnd)
            fg_hwnd = win32gui.GetForegroundWindow()

            if matches_game_foreground(fg_hwnd, hwnd, game_root, game_pid):
                self._logged_non_fg_key = None
                return True

            fg_pid = get_window_pid(fg_hwnd) if fg_hwnd else 0

            if allow_reclaim_from_self and fg_pid == os.getpid():
                now_ts = time.time()
                cursor_on_helper = self._is_cursor_inside_hwnd(fg_hwnd)
                cooldown_elapsed = (now_ts - self._last_self_reclaim_ts) >= self._self_reclaim_cooldown_sec
                if force_reclaim_from_self or (cooldown_elapsed and not cursor_on_helper):
                    self._last_self_reclaim_ts = now_ts
                    logger.info(
                        f"🔄 [AutoExecutor] 前景為助手自身視窗 (pid={fg_pid})，自動將焦點交還給遊戲視窗 (hwnd={game_root})..."
                    )
                    if focus_game_root_window(game_root):
                        time.sleep(0.08)
                        fg_after = win32gui.GetForegroundWindow()
                        if matches_game_foreground(fg_after, hwnd, game_root, game_pid):
                            self._logged_non_fg_key = None
                            return True
                        fg_hwnd = fg_after
                        fg_pid = get_window_pid(fg_after) if fg_after else 0

            non_fg_key = (int(fg_hwnd or 0), int(fg_pid))
            if non_fg_key != self._logged_non_fg_key:
                self._logged_non_fg_key = non_fg_key
                fg_title = get_window_title(fg_hwnd) if fg_hwnd else "(無)"
                game_title = get_window_title(game_root) or get_window_title(hwnd)
                logger.info(
                    f"⏸️ [AutoExecutor] 遊戲非前景暫停 | "
                    f"前景='{fg_title}' (hwnd={fg_hwnd}, pid={fg_pid}) | "
                    f"遊戲='{game_title}' (hwnd={hwnd}, root={game_root}, pid={game_pid})"
                )
            return False
        except Exception as exc:
            logger.debug(f"[AutoExecutor] Foreground check skipped: {exc}")
            return False

    def map_image_to_screen(
        self,
        hwnd: int,
        img_x: float,
        img_y: float,
        img_w: int,
        img_h: int,
        crop: CropOffset | None = None,
    ) -> MappedScreenPoint | None:
        """Delegates coordinate transformation (with optional black-border crop offset)."""
        return self.mapper.map_image_to_screen(hwnd, img_x, img_y, img_w, img_h, crop=crop)

    def _interruptible_sleep(self, duration: float, hwnd: int) -> bool:
        """Sleeps in short slices while checking `F12` / `ESC` kill-switch and foreground guard."""
        if duration <= 0.0:
            return (
                not self.poll_kill_switch_once()
                and not self.safety.stop_event.is_set()
                and self.is_game_window_foreground(hwnd)
            )
        end_ts = time.time() + duration
        while time.time() < end_ts:
            if self.safety.stop_event.is_set() or self.poll_kill_switch_once():
                return False
            if not self.is_game_window_foreground(hwnd):
                return False
            time.sleep(min(0.03, max(0.005, end_ts - time.time())))
        return True

    def _humanized_click(self, hwnd: int, target_x: int, target_y: int) -> bool:
        """Dispatches a smooth click via injectable test backend or Win32 SendInput."""
        if self.sandbox_virtual_mode:
            return False
        if self.safety.stop_event.is_set() or self.poll_kill_switch_once():
            return False
        if not self.is_game_window_foreground(hwnd):
            return False

        if self._input_backend is not None:
            ok = bool(self._input_backend("click", target_x, target_y))
            if ok:
                self.physical_clicks_count += 1
            return ok

        ok = perform_humanized_click(
            target_x=target_x,
            target_y=target_y,
            mouse_takeover_px=self.mouse_takeover_px,
            abort_check_fn=lambda: (
                self.safety.stop_event.is_set()
                or self.poll_kill_switch_once()
                or not self.is_game_window_foreground(hwnd)
            ),
            on_takeover_fn=(
                (lambda: self.trigger_emergency_stop("偵測到手動滑鼠接管"))
                if self.mouse_takeover_px > 0.0
                else None
            ),
        )
        if ok:
            self.physical_clicks_count += 1
        return ok

    @staticmethod
    def _pick_alive_slot(
        pool: dict[str, dict[str, Any]],
        preferred_slot: str | None = None,
        priority_fn: Callable[[str], int] | None = None,
    ) -> tuple[str | None, str, tuple[int, int]]:
        """Selects an alive unit with valid non-zero coordinates (`preferred_slot` -> highest priority)."""
        if not pool:
            return None, "", (0, 0)

        if preferred_slot and preferred_slot in pool:
            pref_info = pool[preferred_slot]
            pref_pos = pref_info.get("pos", (0, 0))
            if pref_info.get("alive", False) and pref_pos and pref_pos != (0, 0):
                return (
                    preferred_slot,
                    str(pref_info.get("name", preferred_slot)),
                    (int(pref_pos[0]), int(pref_pos[1])),
                )

        alive_candidates: list[tuple[int, int, str, str, tuple[int, int]]] = []
        canonical_order = {"Slot 1": 0, "Slot 2": 1, "Slot 3": 2, "Slot 4": 3, "Slot 5": 4}
        for idx, (slot_k, info) in enumerate(pool.items()):
            pos = info.get("pos", (0, 0))
            if not (info.get("alive", False) and pos and pos != (0, 0)):
                continue
            unit_name = str(info.get("name", slot_k))
            prio = int(priority_fn(unit_name)) if priority_fn is not None else 99
            ord_idx = canonical_order.get(slot_k, 10 + idx)
            alive_candidates.append((prio, ord_idx, slot_k, unit_name, (int(pos[0]), int(pos[1]))))

        if not alive_candidates:
            return None, "", (0, 0)
        alive_candidates.sort(key=lambda item: (item[0], item[1]))
        _, _, best_slot, best_name, best_pos = alive_candidates[0]
        return best_slot, best_name, best_pos

    @staticmethod
    def resolve_effective_skill(
        chosen_skill: str,
        available_skills: dict[str, bool],
        skill_mapping: dict[str, str | None],
        skills_detail: dict[str, Any] | None = None,
    ) -> tuple[str, bool]:
        """Validates chosen skill and falls back `S3 -> S2 -> S4 -> S1` when `skills_detail` is supplied."""
        desired = str(chosen_skill or "S1").strip().lower()
        if desired not in ("s1", "s2", "s3", "s4"):
            desired = "s1"

        if skill_mapping.get(desired) is not None and bool(available_skills.get(desired, False)):
            return desired.upper(), False

        if skills_detail is not None:
            for cand in ("s3", "s2", "s4", "s1"):
                if skill_mapping.get(cand) is None or not bool(available_skills.get(cand, False)):
                    continue
                if cand != "s1":
                    sk_info = skills_detail.get(cand.upper(), {}) or skills_detail.get(cand, {})
                    sk_scope = str(sk_info.get("scope", "")).strip()
                    if any(kw in sk_scope for kw in ("被動", "無")):
                        continue
                return cand.upper(), (cand != desired)

        if desired != "s1" and skill_mapping.get("s1") is not None:
            return "S1", True

        for candidate in ("s1", "s2", "s3", "s4"):
            if skill_mapping.get(candidate) is not None and bool(available_skills.get(candidate, False)):
                return candidate.upper(), (candidate != desired)

        return "S1", (desired != "s1")

    def execute_turn_action(
        self,
        hwnd: int,
        img_w: int,
        img_h: int,
        active_shiki_name: str,
        chosen_skill: str,
        scope: str,
        target_slot: str | None,
        target_name: str,
        target_is_enemy: bool,
        available_skills: dict[str, bool],
        skill_mapping: dict[str, str | None],
        physical_slots: dict[str, tuple[float, float, float, float]],
        my_status: dict[str, dict[str, Any]],
        opp_status: dict[str, dict[str, Any]],
        crop: CropOffset | None = None,
        skip_initial_reaction_sleep: bool = False,
        skills_detail: dict[str, Any] | None = None,
        priority_fn: Callable[[str], int] | None = None,
        frame_latency_ms: float = 0.0,
    ) -> tuple[bool, str]:
        """Executes one complete Onmyoji turn in **Skill-First → Target-Second** order."""
        if not self.can_execute_this_turn():
            return False, ""

        if not self.sandbox_virtual_mode:
            if self.check_uipi_privilege_block(hwnd):
                return False, "⚠️ 遊戲以管理員運行，請以系統管理員身分啟動助手"

            if not self.is_game_window_foreground(hwnd, allow_reclaim_from_self=True):
                return False, "⏸️ [紅色全自動] 遊戲視窗非前景，暫停自動點擊"
        elif self._foreground_checker is not None and not bool(self._foreground_checker(hwnd)):
            return False, "⏸️ [SANDBOX DRY-RUN] Target window not ready"

        effective_skill, downgraded = self.resolve_effective_skill(
            chosen_skill=chosen_skill,
            available_skills=available_skills,
            skill_mapping=skill_mapping,
            skills_detail=skills_detail,
        )
        phys_slot = skill_mapping.get(effective_skill.lower())
        if not phys_slot or phys_slot not in physical_slots:
            return False, f"⚠️ [紅色全自動] 找不到技能 {effective_skill} 對應按鈕位置"

        effective_scope = str(scope or "").strip()
        effective_target_is_enemy = bool(target_is_enemy)
        effective_target_slot = target_slot
        effective_target_name = target_name

        if downgraded and effective_skill == "S1":
            effective_scope = "敵方單體"
            effective_target_is_enemy = True
            if not effective_target_slot or not target_is_enemy:
                picked_slot, picked_name, _ = self._pick_alive_slot(opp_status, priority_fn=priority_fn)
                effective_target_slot = picked_slot
                effective_target_name = picked_name
        elif downgraded and skills_detail is not None:
            fb_info = (
                skills_detail.get(effective_skill, {})
                or skills_detail.get(effective_skill.lower(), {})
            )
            fb_scope = str(fb_info.get("scope", "")).strip()
            if fb_scope:
                effective_scope = fb_scope
                if "我方" in fb_scope or "友方" in fb_scope or fb_scope == "自己":
                    effective_target_is_enemy = False
                elif "敵方" in fb_scope:
                    effective_target_is_enemy = True
                if bool(effective_target_is_enemy) != bool(target_is_enemy):
                    effective_target_slot = None
                    effective_target_name = ""

        is_aoe_skill = ("全體" in effective_scope) or ("群" in effective_scope)
        if is_aoe_skill:
            if "我方" in effective_scope or "友方" in effective_scope:
                effective_target_is_enemy = False
            elif "敵方" in effective_scope:
                effective_target_is_enemy = True

        rx1, ry1, rx2, ry2 = physical_slots[phys_slot]
        skill_img_x = ((rx1 + rx2) * 0.5) * img_w
        skill_img_y = ((ry1 + ry2) * 0.5) * img_h
        skill_mapped = self.map_image_to_screen(hwnd, skill_img_x, skill_img_y, img_w, img_h, crop=crop)
        if skill_mapped is None:
            return False, "⚠️ [紅色全自動] 技能按鈕座標轉換失敗"
        skill_sx, skill_sy, win_bounds = skill_mapped

        # Resolve confirmation target across single-target, AoE (enemy/ally), and self scopes
        pool = my_status if effective_scope == "自己" else (opp_status if effective_target_is_enemy else my_status)
        picked_slot, picked_name, pos = self._pick_alive_slot(
            pool, preferred_slot=effective_target_slot, priority_fn=priority_fn
        )
        target_mapped: MappedScreenPoint | None = None
        if picked_slot is not None and pos != (0, 0):
            effective_target_slot = picked_slot
            if not is_aoe_skill or not effective_target_name or "全體" in effective_target_name:
                effective_target_name = picked_name
            target_mapped = self.map_image_to_screen(hwnd, pos[0], pos[1], img_w, img_h, crop=crop)

        is_self_skill = effective_scope == "自己"
        is_single_target_skill = (not is_aoe_skill) and (not is_self_skill)
        if is_single_target_skill and target_mapped is None:
            return False, f"⚠️ [紅色全自動] 單體技能 {effective_skill} 無有效存活目標座標，已中止本次點擊"

        if self.sandbox_virtual_mode:
            if downgraded and effective_skill == "S1":
                rule_reason = "Orb-Shortage / Cooldown S1 Fallback"
            elif downgraded:
                rule_reason = "Skill Availability Fallback"
            elif is_aoe_skill and effective_target_is_enemy:
                rule_reason = "Deterministic Enemy AoE"
            elif is_aoe_skill:
                rule_reason = "Deterministic Ally Buff/AoE"
            elif is_self_skill:
                rule_reason = "Deterministic Self Skill"
            elif effective_target_is_enemy:
                rule_reason = "Priority Enemy Single-Target"
            else:
                rule_reason = "Priority Ally Single-Target"

            target_img_pos = (
                (float(pos[0]), float(pos[1]))
                if (picked_slot is not None and pos != (0, 0))
                else None
            )
            actor_label = (
                active_shiki_name
                if (active_shiki_name and active_shiki_name != UNKNOWN_SHIKIGAMI)
                else "Allied Unit"
            )
            record = VirtualActionRecord(
                timestamp=time.time(),
                actor_name=actor_label,
                active_slot=None,
                chosen_skill=effective_skill,
                skill_scope=effective_scope,
                target_slot=effective_target_slot,
                target_name=effective_target_name,
                target_is_enemy=effective_target_is_enemy,
                skill_img_pos=(float(skill_img_x), float(skill_img_y)),
                target_img_pos=target_img_pos,
                rule_reason=rule_reason,
                latency_ms=float(frame_latency_ms),
                physical_clicks=0,
            )
            self.last_virtual_action = record
            self.virtual_clicks_count += 1
            self.safety.mark_action_executed()

            side_en = "Enemy" if effective_target_is_enemy else "Ally"
            if is_aoe_skill:
                target_desc = (
                    f"{side_en} AoE ({effective_target_slot})"
                    if effective_target_slot
                    else f"{side_en} AoE"
                )
            elif effective_target_slot and effective_scope != "自己":
                target_desc = f"{side_en} {effective_target_slot} ({effective_target_name})"
            else:
                target_desc = effective_target_name or effective_scope or "Self"

            virtual_msg = (
                f"🟡 SANDBOX DRY-RUN: Physical Click Blocked | "
                f"{actor_label} [{effective_skill}] -> {target_desc} | "
                f"Rule: {rule_reason} | Frame: {frame_latency_ms:.1f} ms"
            )
            logger.info(virtual_msg)
            return True, virtual_msg

        attempt_num = self.attempts_in_current_turn
        if attempt_num == 0 and not skip_initial_reaction_sleep:
            reaction_sec = random.uniform(*self.reaction_delay_range)
            if not self._interruptible_sleep(reaction_sec, hwnd):
                return False, ""

        # STEP 1: Click chosen Skill Button FIRST (S1 / S2 / S3 / S4)
        jsx, jsy = CoordinateMapper.apply_gaussian_jitter(skill_sx, skill_sy, self.skill_jitter_px, win_bounds)
        if not self._humanized_click(hwnd, jsx, jsy):
            return False, ""

        # STEP 2: Pause 0.20 ~ 0.28s for target-selection highlight, then click Target Unit SECOND
        if target_mapped is not None:
            inter_sec = random.uniform(*self.inter_click_delay_range)
            if not self._interruptible_sleep(inter_sec, hwnd):
                if not self.safety.emergency_stopped and not self.safety.stop_event.is_set():
                    self.safety.mark_action_executed()
                return False, ""

            tx, ty, t_bounds = target_mapped
            jtx, jty = CoordinateMapper.apply_gaussian_jitter(tx, ty, self.target_jitter_px, t_bounds)
            if not self._humanized_click(hwnd, jtx, jty):
                if not self.safety.emergency_stopped and not self.safety.stop_event.is_set():
                    self.safety.mark_action_executed()
                return False, ""

        self.safety.mark_action_executed()

        actor_label = (
            active_shiki_name
            if (active_shiki_name and active_shiki_name != UNKNOWN_SHIKIGAMI)
            else "我方式神"
        )
        downgrade_tag = " (缺火/冷卻降級S1)" if downgraded else ""
        retry_tag = f" [重試#{attempt_num}]" if attempt_num >= 1 else ""
        side_label = "敵方" if effective_target_is_enemy else "我方"

        if is_aoe_skill:
            aoe_label = "敵方全體" if effective_target_is_enemy else "我方全體"
            if effective_target_slot:
                action_msg = (
                    f"🤖 [紅色全自動]{retry_tag} 已執行：{actor_label} {effective_skill}{downgrade_tag} "
                    f"({aoe_label}) → {side_label} {effective_target_slot}"
                )
            else:
                action_msg = (
                    f"🤖 [紅色全自動]{retry_tag} 已執行：{actor_label} {effective_skill}{downgrade_tag} → {aoe_label}"
                )
        elif effective_scope != "自己" and effective_target_slot:
            action_msg = (
                f"🤖 [紅色全自動]{retry_tag} 已執行：{actor_label} {effective_skill}{downgrade_tag}"
                f" → {side_label} {effective_target_slot} ({effective_target_name})"
            )
        else:
            scope_label = effective_target_name or effective_scope or "自身"
            action_msg = (
                f"🤖 [紅色全自動]{retry_tag} 已執行：{actor_label} {effective_skill}{downgrade_tag} → {scope_label}"
            )

        logger.info(action_msg)
        return True, action_msg

    def click_normalized_point(
        self,
        hwnd: int,
        norm_x: float,
        norm_y: float,
        img_w: int,
        img_h: int,
        crop: CropOffset | None = None,
        jitter_px: float = 3.0,
    ) -> bool:
        """Executes a single safe, DPI-mapped click (used for Manual/Auto bypass toggles)."""
        if self.sandbox_virtual_mode:
            return False
        if (
            self.safety.stop_event.is_set()
            or self.poll_kill_switch_once()
            or img_w <= 0
            or img_h <= 0
        ):
            return False
        if self.check_uipi_privilege_block(hwnd):
            return False
        if not self.is_game_window_foreground(hwnd, allow_reclaim_from_self=True):
            return False

        mapped = self.map_image_to_screen(
            hwnd, float(norm_x) * img_w, float(norm_y) * img_h, img_w, img_h, crop=crop
        )
        if mapped is None:
            return False
        sx, sy, win_bounds = mapped
        jx, jy = CoordinateMapper.apply_gaussian_jitter(sx, sy, float(jitter_px), win_bounds)
        return self._humanized_click(hwnd, jx, jy)
