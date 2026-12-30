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
# Explicit multi-char Ban-phase phrases only (never bare '禁', which appears on Pick-phase top Ban badges & player names!)
BAN_PHASE_BLOCK_KEYWORDS: tuple[str, ...] = (
    "禁選",
    "禁选",
    "禁用",
    "加禁",
    "已禁選",
    "已禁选",
    "對方禁",
    "对方禁",
    "敵方禁",
    "敌方禁",
    "對手禁",
    "对手禁",
    "我方禁",
    "雙方禁",
    "双方禁",
    "請禁",
    "请禁",
)
EXTRA_BAN_KEYWORDS: tuple[str, ...] = ("加禁", "額外禁", "额外禁")
# Explicit multi-char Ban headers only (never bare '禁', which appears in combat debuffs like '禁療')
BAN_RESET_KEYWORDS: tuple[str, ...] = ("禁選", "禁选", "禁用", "對方禁", "对方禁", "我方禁")
# Explicit multi-char Ban / Pick phase headers allowed to preempt stale combat on match transition
DRAFT_PREEMPTION_KEYWORDS: tuple[str, ...] = (
    "禁選式神",
    "禁选式神",
    "對方禁選",
    "对方禁选",
    "敵方禁選",
    "敌方禁选",
    "對手禁選",
    "对手禁选",
    "對方禁中",
    "对方禁中",
    "敵方禁中",
    "敌方禁中",
    "我方禁選",
    "我方禁选",
    "雙方禁選",
    "双方禁选",
    "請選擇禁",
    "请选择禁",
    "選擇要禁用",
    "选择要禁用",
    "禁選階段",
    "禁选阶段",
    "翻牌階段",
    "翻牌阶段",
    "選擇出戰",
    "选择出战",
    "請選擇出戰",
    "请选择出战",
)
QUEUE_KEYWORDS: tuple[str, ...] = ("配對中", "配对中", "匹配成功")
LOBBY_KEYWORDS: tuple[str, ...] = ("名士", "陰陽師", "阴阳师")
SETTLE_KEYWORDS: tuple[str, ...] = ("勝利", "失敗", "胜利", "失败")
UNAMBIGUOUS_SETTLE_KEYWORDS: tuple[str, ...] = (
    "點擊螢幕繼續",
    "點擊屏幕繼續",
    "点击屏幕继续",
    "點擊任意",
    "点击任意",
    "智慧戰報",
    "智能戰報",
    "智能战报",
    "智慧战报",
    "數據統計",
    "数据统计",
    "連勝",
    "连胜",
)


def has_combat_reset_candidate(ocr_opp: Sequence[Any], ocr_my: Sequence[Any]) -> bool:
    """Returns True if combat OCR tokens contain a candidate draft-preemption, settlement, or queue keyword."""
    opp_text = "".join(
        str(item[1])
        for item in ocr_opp
        if isinstance(item, (list, tuple)) and len(item) >= 2 and item[1] is not None
    )
    my_text = "".join(
        str(item[1])
        for item in ocr_my
        if isinstance(item, (list, tuple)) and len(item) >= 2 and item[1] is not None
    )
    combined = opp_text + my_text
    if not combined:
        return False
    return (
        any(kw in combined for kw in DRAFT_PREEMPTION_KEYWORDS)
        or any(kw in combined for kw in UNAMBIGUOUS_SETTLE_KEYWORDS)
        or any(kw in opp_text for kw in SETTLE_KEYWORDS)
        or any(kw in opp_text for kw in QUEUE_KEYWORDS)
    )


class DraftStateMachine:
    """Manages Ban/Pick draft state transitions, Opening Ban, and Post-5-Pick Extra Ban ('加禁')."""

    IDLE_SLEEP_TIMEOUT: float = 25.0
    PARTIAL_DRAFT_TIMEOUT: float = 90.0
    POST_FIVE_PICK_LOBBY_GUARD_SEC: float = 45.0
    POST_FIVE_PICK_BAN_GUARD_SEC: float = 25.0
    POST_PICK_EXTRA_BAN_WINDOW_SEC: float = 25.0
    PICK_UPGRADE_WINDOW_SEC: float = 3.5
    PREEMPTION_MIN_CONFIDENCE: float = 0.72
    COMBAT_SETTLE_MIN_CONFIDENCE: float = 0.70
    UNAMBIGUOUS_SETTLE_MIN_CONFIDENCE: float = 0.45

    @staticmethod
    def _has_confident_keyword(
        ocr_items: Sequence[Any],
        keywords: Sequence[str],
        min_conf: float,
    ) -> bool:
        """Returns True if any OCR token matching `keywords` meets `min_conf`."""
        for item in ocr_items:
            if not isinstance(item, (list, tuple)) or len(item) < 2 or item[1] is None:
                continue
            txt = str(item[1])
            if not any(kw in txt for kw in keywords):
                continue
            score = 1.0
            if len(item) >= 3 and item[2] is not None:
                try:
                    score = float(item[2])
                except (TypeError, ValueError):
                    score = 0.0
            if score >= min_conf:
                return True
        return False

    def __init__(self) -> None:
        """Initializes an empty draft state machine in `SLEEP` phase."""
        self.phase: DraftPhase = DraftPhase.SLEEP
        self.remembered_opp_ban: str | None = None
        self.base_opp_ban: str | None = None
        self.extra_opp_ban: str | None = None
        self._base_ban_locked_ts: float = 0.0
        self._base_ban_key: str = ""
        self.opp_draft: list[str] = []
        self.my_draft: list[str] = []
        self._opp_pick_meta: list[tuple[float, str, float | None]] = []
        self._my_pick_meta: list[tuple[float, str, float | None]] = []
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
        self._base_ban_locked_ts = 0.0
        self._base_ban_key = ""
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

    @staticmethod
    def _collect_hits(
        texts: Sequence[str],
        matcher: ShikigamiDraftMatcher,
    ) -> list[DraftMatchHit]:
        """Matches OCR spans while preserving original pick order and deduplicating per short name."""
        exact_stages = frozenset({"exact_full", "exact_multi_short", "rarity_full"})
        best_by_short: dict[str, DraftMatchHit] = {}
        order_index: dict[str, int] = {}

        for idx, text in enumerate(texts):
            hit = matcher.match_text(text, strip_ban_ui=True)
            if hit is None:
                continue
            prev = best_by_short.get(hit.short_name)
            hit_rank = (len(clean_ocr_text(hit.matched_key)), 1 if hit.match_stage in exact_stages else 0)
            if prev is None:
                best_by_short[hit.short_name] = hit
                order_index[hit.short_name] = idx
            else:
                prev_rank = (
                    len(clean_ocr_text(prev.matched_key)),
                    1 if prev.match_stage in exact_stages else 0,
                )
                if hit_rank > prev_rank:
                    best_by_short[hit.short_name] = hit

        hits = list(best_by_short.values())
        hits.sort(key=lambda h: order_index.get(h.short_name, 0))
        return hits

    @staticmethod
    def _prune_subsumed_ban_hits(
        hits: Sequence[DraftMatchHit],
        matcher: ShikigamiDraftMatcher,
    ) -> list[DraftMatchHit]:
        """Ranks longest/exact Ban hits first and drops shorter vertical-fragment subsumed hits."""
        exact_stages = frozenset({"exact_full", "exact_multi_short", "rarity_full"})
        ranked = sorted(
            hits,
            key=lambda h: (
                -len(clean_ocr_text(h.matched_key)),
                0 if h.match_stage in exact_stages else 1,
            ),
        )
        kept: list[DraftMatchHit] = []
        for hit in ranked:
            h_key = clean_ocr_text(hit.matched_key)
            subsumed = False
            for stronger in kept:
                s_key = clean_ocr_text(stronger.matched_key)
                if matcher.is_same_rarity_variant(hit.short_name, stronger.short_name) and len(
                    stronger.short_name
                ) > len(hit.short_name):
                    subsumed = True
                    break
                if h_key and s_key and len(s_key) > len(h_key) and h_key in s_key:
                    subsumed = True
                    break
            if not subsumed:
                kept.append(hit)
        return kept

    def _try_upgrade_base_ban(
        self,
        hit: DraftMatchHit,
        matcher: ShikigamiDraftMatcher,
        now_ts: float,
    ) -> bool:
        """Upgrades a recently clipped Opening Ban in-place within the 3.5s settle window."""
        if (
            not self.base_opp_ban
            or self.opp_draft
            or self.extra_opp_ban is not None
            or hit.short_name == self.base_opp_ban
            or (now_ts - self._base_ban_locked_ts) > self.PICK_UPGRADE_WINDOW_SEC
        ):
            return False

        new_key = clean_ocr_text(hit.matched_key)
        is_rarity_up = matcher.is_same_rarity_variant(self.base_opp_ban, hit.short_name) and len(
            hit.short_name
        ) > len(self.base_opp_ban)
        is_key_up = bool(
            self._base_ban_key
            and new_key
            and len(new_key) > len(self._base_ban_key)
            and self._base_ban_key in new_key
        )
        if not (is_rarity_up or is_key_up):
            return False

        old_ban = self.base_opp_ban
        self.base_opp_ban = hit.short_name
        self.remembered_opp_ban = hit.short_name
        self._base_ban_locked_ts = now_ts
        self._base_ban_key = new_key
        self.last_draft_change_time = now_ts
        logger.info(
            f"🚫 敵方 Ban 位精準升級: {old_ban} -> {hit.short_name} "
            f"(OCR原文='{hit.raw_text}', 匹配={hit.match_stage})"
        )
        return True

    def _try_upgrade_or_append_pick(
        self,
        hit: DraftMatchHit,
        draft: list[str],
        pick_meta: list[tuple[float, str, float | None]],
        matcher: ShikigamiDraftMatcher,
        my_ban: str,
        now_ts: float,
        max_len: int,
        spatial_following_shorts: set[str] | None = None,
        hit_cx: float | None = None,
    ) -> str:
        """Upgrades a recently clipped pick in-place or inserts/appends a new unique pick.

        When `spatial_following_shorts` is supplied (cards already to the downstream side of `hit`
        on the current board), a newly caught-up Pick 3 inserts strictly ahead of an already-recorded
        Pick 4 instead of appending out of order.

        Returns `"upgraded"`, `"appended"`, `"inserted"`, or `""` (ignored).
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

        # Check recent picks (or same horizontal card column) for rarity-prefix ('閻' -> 'SP閻')
        # or clipped-prefix ('酒吞童子' -> '鬼王酒吞童子') upgrade/deduplication.
        new_key = clean_ocr_text(hit.matched_key)
        for idx, existing_short in enumerate(draft):
            meta_item = pick_meta[idx] if idx < len(pick_meta) else (0.0, "", None)
            locked_ts = meta_item[0]
            old_key = meta_item[1]
            old_cx = meta_item[2] if len(meta_item) >= 3 else None
            age = now_ts - locked_ts
            same_col = bool(
                old_cx is not None and hit_cx is not None and abs(hit_cx - old_cx) <= 28.0
            )
            if age > self.PICK_UPGRADE_WINDOW_SEC and not same_col:
                continue

            if matcher.is_same_rarity_variant(existing_short, short_name):
                if len(short_name) > len(existing_short):
                    draft[idx] = short_name
                    pick_meta[idx] = (now_ts, new_key, hit_cx if hit_cx is not None else old_cx)
                    return "upgraded"
                return ""

            if old_key and new_key:
                if len(new_key) > len(old_key) and old_key in new_key:
                    draft[idx] = short_name
                    pick_meta[idx] = (now_ts, new_key, hit_cx if hit_cx is not None else old_cx)
                    return "upgraded"
                if len(old_key) > len(new_key) and new_key in old_key:
                    return ""

        if len(draft) < max_len:
            if spatial_following_shorts:
                for idx, existing_short in enumerate(draft):
                    if existing_short in spatial_following_shorts:
                        draft.insert(idx, short_name)
                        pick_meta.insert(idx, (now_ts, new_key, hit_cx))
                        return "inserted"
            draft.append(short_name)
            pick_meta.append((now_ts, new_key, hit_cx))
            return "appended"
        return ""

    @staticmethod
    def _sort_ally_ocr_right_to_left(ocr_my: Sequence[Any]) -> list[Any]:
        """Orders ally draft OCR items right-to-left (`Slot 1` -> `Slot 5`) when geometry varies."""
        items = list(ocr_my)
        if len(items) < 2:
            return items
        cxs: list[float] = []
        valid_coords = True
        for item in items:
            try:
                poly = item[0]
                xs = [float(pt[0]) for pt in poly]
                cxs.append((min(xs) + max(xs)) * 0.5)
            except (TypeError, ValueError, IndexError):
                valid_coords = False
                break
        if not valid_coords or len({int(cx // 20) for cx in cxs}) <= 1:
            return items
        indexed = list(zip(items, cxs, strict=True))
        indexed.sort(key=lambda pair: -int(pair[1] // 20))
        return [item for item, _ in indexed]

    @staticmethod
    def _sort_opp_ocr_left_to_right(ocr_opp: Sequence[Any]) -> list[Any]:
        """Orders opponent draft OCR items left-to-right (`Slot 1` -> `Slot 5`) when geometry varies."""
        items = list(ocr_opp)
        if len(items) < 2:
            return items
        cxs: list[float] = []
        valid_coords = True
        for item in items:
            try:
                poly = item[0]
                xs = [float(pt[0]) for pt in poly]
                cxs.append((min(xs) + max(xs)) * 0.5)
            except (TypeError, ValueError, IndexError):
                valid_coords = False
                break
        if not valid_coords or len({int(cx // 20) for cx in cxs}) <= 1:
            return items
        indexed = list(zip(items, cxs, strict=True))
        indexed.sort(key=lambda pair: int(pair[1] // 20))
        return [item for item, _ in indexed]

    @staticmethod
    def _extract_ordered_hit_cxs(
        ordered_ocr: Sequence[Any],
        hits: Sequence[DraftMatchHit],
        matcher: ShikigamiDraftMatcher,
    ) -> dict[str, float]:
        """Maps matched `short_name -> cx` when OCR boxes span multiple horizontal columns."""
        if len(ordered_ocr) < 2 or len(hits) < 2:
            return {}
        cxs: list[float] = []
        for item in ordered_ocr:
            try:
                poly = item[0]
                xs = [float(pt[0]) for pt in poly]
                cxs.append((min(xs) + max(xs)) * 0.5)
            except (TypeError, ValueError, IndexError):
                return {}
        if len({int(cx // 20) for cx in cxs}) <= 1:
            return {}

        short_to_cx: dict[str, float] = {}
        target_shorts = {h.short_name for h in hits}
        for item, cx in zip(ordered_ocr, cxs, strict=True):
            txt = str(item[1]) if len(item) >= 2 else ""
            hit = matcher.match_text(txt, strip_ban_ui=True)
            if hit is not None and hit.short_name in target_shorts:
                short_to_cx.setdefault(hit.short_name, cx)
        return short_to_cx if len(short_to_cx) >= 2 else {}

    def step(
        self,
        ocr_opp: Sequence[Any],
        ocr_my: Sequence[Any],
        sorted_full_to_short: Sequence[tuple[str, str]],
        my_ban: str,
        now: float | None = None,
        is_combat_active: bool = False,
        multi_char_shorts: Iterable[str] | None = None,
        combat_control_visible: bool = False,
    ) -> tuple[DraftSnapshot, bool]:
        """Advances the draft FSM given OCR token results from opponent and ally columns."""
        now_ts = time.time() if now is None else float(now)
        should_reset_battle = False
        just_completed_five = False

        matcher = self._get_matcher(sorted_full_to_short, multi_char_shorts=multi_char_shorts)

        ordered_ocr_opp = self._sort_opp_ocr_left_to_right(ocr_opp)
        ordered_ocr_my = self._sort_ally_ocr_right_to_left(ocr_my)
        opp_texts = [str(res[1]) for res in ordered_ocr_opp] if ordered_ocr_opp else []
        my_texts = [str(res[1]) for res in ordered_ocr_my] if ordered_ocr_my else []
        full_text_opp = "".join(opp_texts)
        full_text_my = "".join(my_texts)
        combined_text = full_text_opp + full_text_my

        # Draft-Phase Preemption Failsafe: if the previous match ended too quickly to catch settlement
        # and a new match's Ban/Pick UI appears (even left-only ally Ban header), unconditionally
        # preempt lingering combat (`is_combat_active=True`) and reset into the new draft immediately.
        completed_five = bool(
            self.has_triggered_five_picks or len(self.opp_draft) >= 5 or len(self.my_draft) >= 5
        )
        post_lock_elapsed = (
            (now_ts - self.five_picks_locked_time)
            if self.five_picks_locked_time > 0.0
            else float("inf")
        )
        all_ocr_items = list(ordered_ocr_opp) + list(ordered_ocr_my)
        combat_reset_vetoed = bool(is_combat_active and combat_control_visible)
        has_confident_queue = (
            not combat_reset_vetoed
            and (
                self._has_confident_keyword(
                    ordered_ocr_opp, QUEUE_KEYWORDS, self.COMBAT_SETTLE_MIN_CONFIDENCE
                )
                if is_combat_active
                else any(kw in full_text_opp for kw in QUEUE_KEYWORDS)
            )
        )
        has_unambiguous_settle = (
            not combat_reset_vetoed
            and (
                self._has_confident_keyword(
                    all_ocr_items,
                    UNAMBIGUOUS_SETTLE_KEYWORDS,
                    self.UNAMBIGUOUS_SETTLE_MIN_CONFIDENCE,
                )
                if is_combat_active
                else any(kw in combined_text for kw in UNAMBIGUOUS_SETTLE_KEYWORDS)
            )
        )
        has_confident_settle = (
            not combat_reset_vetoed
            and (
                self._has_confident_keyword(
                    ordered_ocr_opp, SETTLE_KEYWORDS, self.COMBAT_SETTLE_MIN_CONFIDENCE
                )
                if is_combat_active
                else any(kw in full_text_opp for kw in SETTLE_KEYWORDS)
            )
        ) or has_unambiguous_settle
        has_preempt_kw = (
            self._has_confident_keyword(
                all_ocr_items,
                DRAFT_PREEMPTION_KEYWORDS,
                self.PREEMPTION_MIN_CONFIDENCE,
            )
            if is_combat_active
            else any(kw in combined_text for kw in DRAFT_PREEMPTION_KEYWORDS)
        )
        has_extra_ban_combined = any(kw in combined_text for kw in EXTRA_BAN_KEYWORDS)
        has_queue_or_settle = has_confident_queue or has_confident_settle
        if (
            completed_five
            and not combat_reset_vetoed
            and has_preempt_kw
            and not has_extra_ban_combined
            and not has_queue_or_settle
            and post_lock_elapsed >= self.POST_FIVE_PICK_BAN_GUARD_SEC
        ):
            is_ban_preempt = any(kw in combined_text for kw in BAN_RESET_KEYWORDS) or any(
                kw in combined_text
                for kw in (
                    "請禁",
                    "请禁",
                    "雙方禁",
                    "双方禁",
                    "對方禁中",
                    "对方禁中",
                    "敵方禁中",
                    "敌方禁中",
                    "請選擇禁",
                    "请选择禁",
                    "選擇要禁用",
                    "选择要禁用",
                )
            )
            logger.warning(
                f"🚨 [DraftFSM] 實戰期間偵測到新對局禁選/翻牌介面，無條件搶佔中止殘留戰鬥 (OCR='{combined_text[:36]}')"
            )
            self.reset(DraftPhase.BAN_WAITING if is_ban_preempt else DraftPhase.ACTIVE_DRAFT)
            self.in_ban_waiting = is_ban_preempt
            self.last_wakeup_time = now_ts
            should_reset_battle = True

        if has_confident_settle and not has_confident_queue:
            had_state = bool(
                self.remembered_opp_ban
                or self.opp_draft
                or self.my_draft
                or self.has_triggered_five_picks
            )
            if had_state:
                logger.info(
                    f"🏁 [DraftFSM] 偵測到對局結算畫面，重置狀態 (OCR='{combined_text[:36]}')"
                )
            self.reset(DraftPhase.SLEEP)
            if had_state:
                should_reset_battle = True
            return self._make_snapshot(False, should_reset_battle), False

        # Even if only the left-side '我方禁選' banner appears on Frame 1, wake up into BAN_WAITING immediately
        if (
            not self.remembered_opp_ban
            and not full_text_opp
            and full_text_my
            and any(kw in full_text_my for kw in BAN_PHASE_BLOCK_KEYWORDS)
        ):
            self.last_wakeup_time = now_ts
            self.in_ban_waiting = True
            self.phase = DraftPhase.BAN_WAITING

        if full_text_opp:
            has_ban_kw = any(kw in full_text_opp for kw in BAN_KEYWORDS)
            has_extra_ban_kw = any(kw in full_text_opp for kw in EXTRA_BAN_KEYWORDS)
            has_explicit_ban_reset = any(kw in full_text_opp for kw in BAN_RESET_KEYWORDS)

            # 1. Explicit queue / rematch screens: reset any leftover partial/full draft
            if has_confident_queue:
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

            # 2. Lobby / rank labels: NEVER reset on VS banner or while 5v5 combat is actively tracked!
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

            if "不能上" in full_text_opp:
                return self._make_snapshot(False, should_reset_battle), True

            # Match all opponent and ally OCR spans cleanly before evaluating mid-draft Ban reset
            matched_opp_hits = self._collect_hits(opp_texts, matcher)
            matched_my_hits = self._collect_hits(my_texts, matcher)

            # Count how many already-drafted picks remain visible on the draft board
            visible_existing_picks = 0
            if self.opp_draft:
                seen_existing = {h.short_name for h in matched_opp_hits if h.short_name in self.opp_draft}
                visible_existing_picks = len(seen_existing)
            visible_existing_my = 0
            if self.my_draft:
                seen_existing_my = {h.short_name for h in matched_my_hits if h.short_name in self.my_draft}
                visible_existing_my = len(seen_existing_my)
            has_visible_board_picks = (visible_existing_picks >= 1) or (visible_existing_my >= 1)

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

            # Guard Picks 1..4 from corner Ban badges ('禁用'/'禁選'): require explicit full-screen Ban cues
            # or an 8s change gap when board picks are hidden, never resetting while board picks remain visible.
            has_fullscreen_ban_phrase = any(
                phrase in full_text_opp
                for phrase in (
                    "禁選式神",
                    "禁选式神",
                    "對方禁中",
                    "对方禁中",
                    "請禁",
                    "请禁",
                    "雙方禁",
                    "双方禁",
                    "選擇要禁用",
                    "选择要禁用",
                )
            )
            mid_draft_reset_ok = (
                self.has_triggered_five_picks
                or not (self.opp_draft or self.my_draft)
                or has_fullscreen_ban_phrase
                or (now_ts - self.last_draft_change_time) >= 8.0
            )
            can_reset_to_new_ban = (
                has_explicit_ban_reset
                and not has_extra_ban_kw
                and not in_post_pick_ban_phase
                and not is_combat_active
                and not has_visible_board_picks
                and mid_draft_reset_ok
                and (self.opp_draft or self.my_draft or self.has_triggered_five_picks)
            )

            # New Ban phase starting right after an earlier match (NEVER reset during Post-Pick '加禁' or Picks 1..4!)
            if can_reset_to_new_ban:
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
            ban_candidates = self._prune_subsumed_ban_hits(matched_opp_hits, matcher)
            unique_opp_shorts = list(dict.fromkeys(h.short_name for h in ban_candidates))
            can_lock_from_ban_waiting = (
                self.in_ban_waiting and not self.opp_draft and len(unique_opp_shorts) == 1
            )
            locked_ban_this_frame = False

            if not self.remembered_opp_ban and ban_candidates and (has_ban_kw or can_lock_from_ban_waiting):
                best_ban = ban_candidates[0]
                self.remembered_opp_ban = best_ban.short_name
                self.base_opp_ban = best_ban.short_name
                self._base_ban_locked_ts = now_ts
                self._base_ban_key = clean_ocr_text(best_ban.matched_key)
                self.in_ban_waiting = False
                self.phase = DraftPhase.ACTIVE_DRAFT
                self.last_draft_change_time = now_ts
                locked_ban_this_frame = True
                logger.info(
                    f"🚫 偵測到敵方 Ban 位: {best_ban.short_name} "
                    f"(OCR原文='{best_ban.raw_text}', 匹配={best_ban.match_stage})"
                )
                if best_ban.short_name in self.opp_draft:
                    idx = self.opp_draft.index(best_ban.short_name)
                    self.opp_draft.pop(idx)
                    if idx < len(self._opp_pick_meta):
                        self._opp_pick_meta.pop(idx)
            elif self.remembered_opp_ban and not self.opp_draft and ban_candidates and has_ban_kw:
                for cand in ban_candidates:
                    if self._try_upgrade_base_ban(cand, matcher, now_ts):
                        locked_ban_this_frame = True
                        break

            # Protect Picks 1..4 from top-corner Ban badges blocking pick capture while board picks exist
            is_explicit_ban_screen = (
                locked_ban_this_frame
                or (
                    not self.opp_draft
                    and any(bkw in full_text_opp for bkw in BAN_PHASE_BLOCK_KEYWORDS)
                )
                or in_post_pick_ban_phase
            )
            if self.remembered_opp_ban and len(self.opp_draft) <= 5 and not is_explicit_ban_screen:
                opp_hit_cxs = self._extract_ordered_hit_cxs(ordered_ocr_opp, matched_opp_hits, matcher)
                for hit in matched_opp_hits:
                    following_opp = (
                        {
                            other.short_name
                            for other in matched_opp_hits
                            if other.short_name in opp_hit_cxs
                            and opp_hit_cxs[other.short_name] >= opp_hit_cxs[hit.short_name] + 20.0
                        }
                        if hit.short_name in opp_hit_cxs
                        else None
                    )
                    outcome = self._try_upgrade_or_append_pick(
                        hit=hit,
                        draft=self.opp_draft,
                        pick_meta=self._opp_pick_meta,
                        matcher=matcher,
                        my_ban=my_ban,
                        now_ts=now_ts,
                        max_len=5,
                        spatial_following_shorts=following_opp,
                        hit_cx=opp_hit_cxs.get(hit.short_name),
                    )
                    if outcome:
                        self.last_draft_change_time = now_ts
                        logger.info(
                            f"⚔️ 敵方上陣 ({len(self.opp_draft)}/5): {self.opp_draft} "
                            f"[{outcome}:{hit.match_stage}]"
                        )

        # Idle / stale partial-draft sleep protection (runs even on empty/static frames!)
        if self.is_active_phase:
            if not self.remembered_opp_ban and not self.opp_draft and not self.my_draft:
                if (now_ts - self.last_wakeup_time) > self.IDLE_SLEEP_TIMEOUT:
                    self.phase = DraftPhase.SLEEP
                    self.in_ban_waiting = False
                    self.logged_ban_enter = False
            elif 0 < len(self.opp_draft) < 5:
                if (now_ts - self.last_draft_change_time) > self.PARTIAL_DRAFT_TIMEOUT:
                    self.phase = DraftPhase.SLEEP

        # Strict opponent-confirmed interlocking lock:
        # Ally picks NEVER lock ahead of confirmed opponent picks (`len(my_draft) <= len(opp_draft)`),
        # allowing the player to change hovered/selected cards freely until countdown ends & opponent confirms.
        ally_max_len = min(5, len(self.opp_draft)) if self.opp_draft else 0
        if self.remembered_opp_ban and ally_max_len > 0:
            my_hits_to_apply = matched_my_hits if full_text_opp else self._collect_hits(my_texts, matcher)
            my_hit_cxs = self._extract_ordered_hit_cxs(ordered_ocr_my, my_hits_to_apply, matcher)
            for hit in my_hits_to_apply:
                following_my = (
                    {
                        other.short_name
                        for other in my_hits_to_apply
                        if other.short_name in my_hit_cxs
                        and my_hit_cxs[other.short_name] <= my_hit_cxs[hit.short_name] - 20.0
                    }
                    if hit.short_name in my_hit_cxs
                    else None
                )
                outcome = self._try_upgrade_or_append_pick(
                    hit=hit,
                    draft=self.my_draft,
                    pick_meta=self._my_pick_meta,
                    matcher=matcher,
                    my_ban=my_ban,
                    now_ts=now_ts,
                    max_len=ally_max_len,
                    spatial_following_shorts=following_my,
                    hit_cx=my_hit_cxs.get(hit.short_name),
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
