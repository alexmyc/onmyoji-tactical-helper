"""Deterministic Ban/Pick Draft Finite-State Machine for Onmyoji Tactical Helper.

Decouples pure drafting transition rules (Opening Ban hard-gate, 1..5 sequential pick locking,
Post-5-Pick Extra Ban / '加禁' detection, rarity/full-name pick upgrades, rematch/settlement
resets, and idle sleep timeouts) from Win32 screen capture and OCR, enabling 100% offline
unit testing.
"""

import logging
import time
from collections.abc import Iterable, Sequence
from typing import Any

from onmyoji_helper.domain.draft_matcher import (
    DraftMatchHit,
    ShikigamiDraftMatcher,
    clean_ocr_text,
)
from onmyoji_helper.domain.models import DraftPhase, DraftSnapshot

logger = logging.getLogger("OnmyojiHelper")

BAN_KEYWORDS: tuple[str, ...] = ("禁", "禁選", "禁选", "禁用", "加禁", "已禁", "被禁")
EXTRA_BAN_KEYWORDS: tuple[str, ...] = ("加禁", "額外禁", "额外禁")
# Explicit multi-char Ban headers only (never bare '禁', which appears in combat debuffs like '禁療')
BAN_RESET_KEYWORDS: tuple[str, ...] = ("禁選", "禁选", "禁用", "對方禁", "对方禁", "我方禁")
QUEUE_KEYWORDS: tuple[str, ...] = ("配對中", "配对中", "匹配成功")
LOBBY_KEYWORDS: tuple[str, ...] = ("名士", "陰陽師")
SETTLE_KEYWORDS: tuple[str, ...] = ("勝利", "失敗", "胜利", "失败")


class DraftStateMachine:
    """Manages Ban/Pick draft state transitions, Opening Ban, and Post-5-Pick Extra Ban ('加禁')."""

    IDLE_SLEEP_TIMEOUT: float = 25.0
    PARTIAL_DRAFT_TIMEOUT: float = 90.0
    POST_FIVE_PICK_LOBBY_GUARD_SEC: float = 45.0
    POST_FIVE_PICK_BAN_GUARD_SEC: float = 25.0
    POST_PICK_EXTRA_BAN_WINDOW_SEC: float = 25.0
    PICK_UPGRADE_WINDOW_SEC: float = 3.5

    def __init__(self) -> None:
        """Initializes an empty draft state machine in `SLEEP` phase."""
        self.phase: DraftPhase = DraftPhase.SLEEP
        self.remembered_opp_ban: str | None = None
        self.base_opp_ban: str | None = None
        self.extra_opp_ban: str | None = None
        self.opp_draft: list[str] = []
        self.my_draft: list[str] = []
        self._opp_pick_meta: list[tuple[float, str]] = []
        self._my_pick_meta: list[tuple[float, str]] = []
        self.has_triggered_five_picks: bool = False
        self.five_picks_locked_time: float = 0.0
        self.in_ban_waiting: bool = False
        self.logged_ban_enter: bool = False
        self.last_wakeup_time: float = time.time()
        self.last_draft_change_time: float = time.time()
        self._cached_matcher_sig: tuple[int, str, str, int] | None = None
        self._cached_matcher: ShikigamiDraftMatcher | None = None

    def _get_matcher(
        self,
        sorted_full_to_short: Sequence[tuple[str, str]],
        multi_char_shorts: Iterable[str] | None = None,
    ) -> ShikigamiDraftMatcher:
        multi_tuple = tuple(multi_char_shorts) if multi_char_shorts is not None else ()
        first_k = sorted_full_to_short[0][0] if sorted_full_to_short else ""
        last_k = sorted_full_to_short[-1][0] if sorted_full_to_short else ""
        sig = (len(sorted_full_to_short), first_k, last_k, len(multi_tuple))
        if self._cached_matcher is None or self._cached_matcher_sig != sig:
            self._cached_matcher = ShikigamiDraftMatcher(sorted_full_to_short, multi_tuple)
            self._cached_matcher_sig = sig
        return self._cached_matcher

    def reset(self, target_phase: DraftPhase = DraftPhase.SLEEP) -> None:
        """Clears all remembered Ban/Pick state and resets phase."""
        self.phase = target_phase
        self.remembered_opp_ban = None
        self.base_opp_ban = None
        self.extra_opp_ban = None
        self.opp_draft.clear()
        self.my_draft.clear()
        self._opp_pick_meta.clear()
        self._my_pick_meta.clear()
        self.has_triggered_five_picks = False
        self.five_picks_locked_time = 0.0
        self.in_ban_waiting = target_phase == DraftPhase.BAN_WAITING
        self.logged_ban_enter = False
        now = time.time()
        self.last_wakeup_time = now
        self.last_draft_change_time = now

    def get_recommended_poll_interval(
        self,
        sleep_sec: float = 2.5,
        ban_wait_sec: float = 0.9,
        active_sec: float = 1.3,
        in_battle_sec: float = 4.5,
        now: float | None = None,
    ) -> float:
        """Returns the adaptive OCR polling interval (staying fast for 25s post-5-pick for '加禁')."""
        now_ts = time.time() if now is None else float(now)
        if self.has_triggered_five_picks:
            if (
                self.five_picks_locked_time > 0.0
                and (now_ts - self.five_picks_locked_time) < self.POST_PICK_EXTRA_BAN_WINDOW_SEC
            ):
                return ban_wait_sec
            return in_battle_sec
        if self.in_ban_waiting and not self.remembered_opp_ban:
            return ban_wait_sec
        return sleep_sec if self.phase == DraftPhase.SLEEP else active_sec

    @property
    def is_active_phase(self) -> bool:
        """Returns True when actively scanning Ban or 1..5 picks."""
        return self.phase in (DraftPhase.BAN_WAITING, DraftPhase.ACTIVE_DRAFT)

    def _try_upgrade_or_append_pick(
        self,
        hit: DraftMatchHit,
        draft: list[str],
        pick_meta: list[tuple[float, str]],
        matcher: ShikigamiDraftMatcher,
        my_ban: str,
        now_ts: float,
        max_len: int,
    ) -> str:
        """Upgrades a recently clipped pick in-place or appends a new unique pick.

        Returns `"upgraded"`, `"appended"`, or `""` (ignored).
        """
        short_name = hit.short_name
        if (
            not short_name
            or short_name == self.base_opp_ban
            or short_name == self.extra_opp_ban
            or short_name == self.remembered_opp_ban
            or short_name == my_ban
            or short_name in draft
        ):
            return ""

        # Check recent picks for rarity-prefix ('閻' -> 'SP閻') or clipped-prefix ('酒吞童子' -> '鬼王酒吞童子') upgrade
        new_key = clean_ocr_text(hit.matched_key)
        for idx, existing_short in enumerate(draft):
            locked_ts, old_key = pick_meta[idx] if idx < len(pick_meta) else (0.0, "")
            age = now_ts - locked_ts
            if age > self.PICK_UPGRADE_WINDOW_SEC:
                continue

            if matcher.is_same_rarity_variant(existing_short, short_name):
                if len(short_name) > len(existing_short):
                    draft[idx] = short_name
                    pick_meta[idx] = (now_ts, new_key)
                    return "upgraded"
                return ""

            if old_key and new_key:
                if len(new_key) > len(old_key) and old_key in new_key:
                    draft[idx] = short_name
                    pick_meta[idx] = (now_ts, new_key)
                    return "upgraded"
                if len(old_key) > len(new_key) and new_key in old_key:
                    return ""

        if len(draft) < max_len:
            draft.append(short_name)
            pick_meta.append((now_ts, new_key))
            return "appended"
        return ""

    def step(
        self,
        ocr_opp: Sequence[Any],
        ocr_my: Sequence[Any],
        sorted_full_to_short: Sequence[tuple[str, str]],
        my_ban: str,
        now: float | None = None,
        is_combat_active: bool = False,
        multi_char_shorts: Iterable[str] | None = None,
    ) -> tuple[DraftSnapshot, bool]:
        """Advances the draft FSM given OCR token results from opponent and ally columns."""
        now_ts = time.time() if now is None else float(now)
        should_reset_battle = False
        just_completed_five = False

        matcher = self._get_matcher(sorted_full_to_short, multi_char_shorts=multi_char_shorts)

        opp_texts = [str(res[1]) for res in ocr_opp] if ocr_opp else []
        my_texts = [str(res[1]) for res in ocr_my] if ocr_my else []
        full_text_opp = "".join(opp_texts)

        if full_text_opp:
            has_ban_kw = any(kw in full_text_opp for kw in BAN_KEYWORDS)
            has_extra_ban_kw = any(kw in full_text_opp for kw in EXTRA_BAN_KEYWORDS)
            has_explicit_ban_reset = any(kw in full_text_opp for kw in BAN_RESET_KEYWORDS)

            # 1. Explicit queue / rematch screens: reset any leftover partial/full draft
            if any(kw in full_text_opp for kw in QUEUE_KEYWORDS):
                self.last_wakeup_time = now_ts
                had_state = bool(
                    self.remembered_opp_ban
                    or self.opp_draft
                    or self.my_draft
                    or self.has_triggered_five_picks
                )
                if had_state:
                    logger.info(f"🔄 [DraftFSM] 偵測到配對畫面，重置對局狀態 (OCR='{full_text_opp[:36]}')")
                    self.reset(
                        DraftPhase.BAN_WAITING if "匹配成功" in full_text_opp else DraftPhase.ACTIVE_DRAFT
                    )
                    should_reset_battle = True
                else:
                    self.phase = (
                        DraftPhase.BAN_WAITING if "匹配成功" in full_text_opp else DraftPhase.ACTIVE_DRAFT
                    )
                    if "匹配成功" in full_text_opp:
                        self.in_ban_waiting = True

            # 2. Settlement screen (victory / defeat / early surrender)
            elif any(kw in full_text_opp for kw in SETTLE_KEYWORDS):
                had_state = bool(
                    self.remembered_opp_ban
                    or self.opp_draft
                    or self.my_draft
                    or self.has_triggered_five_picks
                )
                if had_state:
                    logger.info(f"🏁 [DraftFSM] 偵測到對局結算畫面，重置狀態 (OCR='{full_text_opp[:36]}')")
                self.reset(DraftPhase.SLEEP)
                if had_state:
                    should_reset_battle = True

            # 3. Lobby / rank labels: NEVER reset on VS banner or while 5v5 combat is actively tracked!
            elif any(kw in full_text_opp for kw in LOBBY_KEYWORDS):
                self.last_wakeup_time = now_ts
                completed_five = (
                    self.has_triggered_five_picks
                    or len(self.opp_draft) >= 5
                    or len(self.my_draft) >= 5
                )
                post_lock_elapsed = (
                    (now_ts - self.five_picks_locked_time)
                    if self.five_picks_locked_time > 0.0
                    else float("inf")
                )
                if completed_five:
                    if not is_combat_active and post_lock_elapsed >= self.POST_FIVE_PICK_LOBBY_GUARD_SEC:
                        logger.info(
                            f"🏠 [DraftFSM] 對局已結束並返回鬥技大廳，重置狀態 (OCR='{full_text_opp[:36]}')"
                        )
                        self.reset(DraftPhase.ACTIVE_DRAFT)
                        should_reset_battle = True
                else:
                    self.phase = DraftPhase.ACTIVE_DRAFT
                    if has_ban_kw and not self.remembered_opp_ban:
                        self.in_ban_waiting = True
                        self.phase = DraftPhase.BAN_WAITING

            # 4. Ban phase header detected
            elif has_ban_kw:
                self.last_wakeup_time = now_ts
                if not self.remembered_opp_ban:
                    self.in_ban_waiting = True
                    self.phase = DraftPhase.BAN_WAITING
                    if not self.logged_ban_enter:
                        self.logged_ban_enter = True
                        logger.info(f"⏳ 已進入禁選階段，等待對手鎖定 Ban 位 (OCR='{full_text_opp[:40]}')")

            # Idle / stale partial-draft sleep protection
            if self.is_active_phase:
                if not self.remembered_opp_ban and not self.opp_draft and not self.my_draft:
                    if (now_ts - self.last_wakeup_time) > self.IDLE_SLEEP_TIMEOUT:
                        self.phase = DraftPhase.SLEEP
                        self.in_ban_waiting = False
                        self.logged_ban_enter = False
                elif 0 < len(self.opp_draft) < 5:
                    if (now_ts - self.last_draft_change_time) > self.PARTIAL_DRAFT_TIMEOUT:
                        self.phase = DraftPhase.SLEEP

            if "不能上" in full_text_opp:
                return self._make_snapshot(False, should_reset_battle), True

            # Match all opponent OCR spans via collision-safe multi-stage `ShikigamiDraftMatcher`
            matched_opp_hits: list[DraftMatchHit] = []
            for text in opp_texts:
                hit = matcher.match_text(text, strip_ban_ui=True)
                if hit is not None:
                    matched_opp_hits.append(hit)

            # Count how many already-drafted opponent picks remain visible on the draft board
            visible_existing_picks = 0
            if self.opp_draft:
                seen_existing = {h.short_name for h in matched_opp_hits if h.short_name in self.opp_draft}
                visible_existing_picks = len(seen_existing)

            in_post_pick_ban_phase = bool(
                (self.has_triggered_five_picks or len(self.opp_draft) >= 5)
                and not is_combat_active
                and (
                    has_extra_ban_kw
                    or visible_existing_picks >= 2
                    or (
                        self.five_picks_locked_time > 0.0
                        and (now_ts - self.five_picks_locked_time) < self.POST_FIVE_PICK_BAN_GUARD_SEC
                    )
                )
            )

            # New Ban phase starting right after an earlier match (NEVER reset during Post-Pick '加禁'!)
            if (
                has_explicit_ban_reset
                and not has_extra_ban_kw
                and not in_post_pick_ban_phase
                and (self.opp_draft or self.my_draft or self.has_triggered_five_picks)
            ):
                logger.info(
                    f"🔄 [DraftFSM] 偵測到新對局禁選階段，重置上一場陣容 (OCR='{full_text_opp[:36]}')"
                )
                self.reset(DraftPhase.BAN_WAITING)
                self.last_wakeup_time = now_ts
                should_reset_battle = True

            # A. Post-5-Pick Extra Ban ('加禁') detection: updates enemy Ban without wiping picks!
            if in_post_pick_ban_phase and has_ban_kw and self.extra_opp_ban is None:
                extra_candidate: DraftMatchHit | None = None
                # Priority 1: text box explicitly tagged with a Ban/加禁 keyword
                for hit in matched_opp_hits:
                    if (
                        any(bkw in hit.raw_text for bkw in BAN_KEYWORDS)
                        and hit.short_name != self.base_opp_ban
                        and hit.short_name != my_ban
                    ):
                        extra_candidate = hit
                        break
                # Priority 2: newly revealed shikigami in Ban slot not belonging to the 5 existing picks
                if extra_candidate is None:
                    for hit in matched_opp_hits:
                        if (
                            hit.short_name not in self.opp_draft
                            and hit.short_name != self.base_opp_ban
                            and hit.short_name != my_ban
                        ):
                            extra_candidate = hit
                            break

                if extra_candidate is not None:
                    extra_short = extra_candidate.short_name
                    self.extra_opp_ban = extra_short
                    if self.base_opp_ban and self.base_opp_ban != extra_short:
                        self.remembered_opp_ban = f"{self.base_opp_ban}+{extra_short}"
                    else:
                        self.remembered_opp_ban = extra_short
                    logger.info(
                        f"🚫 [DraftFSM] 偵測到敵方 5 選後加禁: {extra_short} "
                        f"(敵方禁用='{self.remembered_opp_ban}', OCR原文='{extra_candidate.raw_text}', "
                        f"匹配={extra_candidate.match_stage})"
                    )

            # B. Opening Ban & 1..5 sequential picks
            unique_opp_shorts = list(dict.fromkeys(h.short_name for h in matched_opp_hits))
            can_lock_from_ban_waiting = (
                self.in_ban_waiting and not self.opp_draft and len(unique_opp_shorts) == 1
            )

            for hit in matched_opp_hits:
                if not self.remembered_opp_ban:
                    if has_ban_kw or can_lock_from_ban_waiting:
                        self.remembered_opp_ban = hit.short_name
                        self.base_opp_ban = hit.short_name
                        self.in_ban_waiting = False
                        self.phase = DraftPhase.ACTIVE_DRAFT
                        self.last_draft_change_time = now_ts
                        logger.info(
                            f"🚫 偵測到敵方 Ban 位: {hit.short_name} "
                            f"(OCR原文='{hit.raw_text}', 匹配={hit.match_stage})"
                        )
                        if hit.short_name in self.opp_draft:
                            idx = self.opp_draft.index(hit.short_name)
                            self.opp_draft.pop(idx)
                            if idx < len(self._opp_pick_meta):
                                self._opp_pick_meta.pop(idx)

                if self.remembered_opp_ban and len(self.opp_draft) <= 5:
                    if not any(bkw in full_text_opp for bkw in ("禁", "禁選", "禁选", "禁用", "加禁")):
                        outcome = self._try_upgrade_or_append_pick(
                            hit=hit,
                            draft=self.opp_draft,
                            pick_meta=self._opp_pick_meta,
                            matcher=matcher,
                            my_ban=my_ban,
                            now_ts=now_ts,
                            max_len=5,
                        )
                        if outcome:
                            self.last_draft_change_time = now_ts
                            logger.info(
                                f"⚔️ 敵方上陣 ({len(self.opp_draft)}/5): {self.opp_draft} "
                                f"[{outcome}:{hit.match_stage}]"
                            )

        # Parse ally picks bounded by revealed opponent pick count
        if self.remembered_opp_ban and len(self.my_draft) <= len(self.opp_draft):
            for text in my_texts:
                hit = matcher.match_text(text, strip_ban_ui=True)
                if hit is None:
                    continue
                outcome = self._try_upgrade_or_append_pick(
                    hit=hit,
                    draft=self.my_draft,
                    pick_meta=self._my_pick_meta,
                    matcher=matcher,
                    my_ban=my_ban,
                    now_ts=now_ts,
                    max_len=min(5, len(self.opp_draft)),
                )
                if outcome:
                    self.last_draft_change_time = now_ts
                    logger.info(
                        f"⛨ 我方上陣 ({len(self.my_draft)}/5): {self.my_draft} "
                        f"[{outcome}:{hit.match_stage}]"
                    )

        if len(self.opp_draft) == 5:
            self.phase = DraftPhase.IN_BATTLE
            if not self.has_triggered_five_picks:
                self.has_triggered_five_picks = True
                self.five_picks_locked_time = now_ts
                just_completed_five = True

        return self._make_snapshot(just_completed_five, should_reset_battle), False

    def _make_snapshot(
        self,
        just_completed_five_picks: bool,
        should_reset_battle: bool,
    ) -> DraftSnapshot:
        return DraftSnapshot(
            phase=self.phase,
            opp_ban=self.remembered_opp_ban,
            opp_draft=list(self.opp_draft),
            my_draft=list(self.my_draft),
            just_completed_five_picks=just_completed_five_picks,
            should_reset_battle=should_reset_battle,
        )
