"""Unit tests for the pure deterministic Ban/Pick DraftStateMachine."""

from onmyoji_helper.decision.draft_engine import build_database, get_recommendation
from onmyoji_helper.decision.draft_fsm import DraftStateMachine
from onmyoji_helper.domain.models import DraftPhase
from onmyoji_helper.domain.public_demo_data import get_public_demo_bundle

SORTED_DICT = [
    ("封陽君", "封"),
    ("不知火", "離"),
    ("荒骷髏", "骷"),
    ("大夜摩天閻魔", "SP閻"),
    ("鈴鹿御前", "06"),
    ("須佐之男", "須"),
    ("八岐大蛇", "蛇"),
]


def _tok(*texts: str) -> list[tuple[list[list[int]], str, float]]:
    return [([[0, 0], [10, 0], [10, 10], [0, 10]], t, 0.98) for t in texts]


def test_ban_hard_gate_blocks_picks_before_ban_locked() -> None:
    fsm = DraftStateMachine()
    # Character names appearing before any Ban keyword must NOT be recorded as picks
    snap, skip = fsm.step(_tok("不知火鈴鹿御前"), _tok("須佐之男"), SORTED_DICT, my_ban="禪", now=100.0)
    assert not skip
    assert snap.opp_ban is None
    assert snap.opp_draft == []
    assert snap.my_draft == []

    # Entering Ban countdown switches to BAN_WAITING (0.9s fast interval)
    snap2, _ = fsm.step(_tok("禁選式神15對方禁中"), [], SORTED_DICT, my_ban="禪", now=101.0)
    assert snap2.phase == DraftPhase.BAN_WAITING
    assert fsm.get_recommended_poll_interval() == 0.9


def test_full_five_pick_progression_and_settlement_reset() -> None:
    fsm = DraftStateMachine()
    # 1. Lock opponent Ban
    snap, _ = fsm.step(_tok("禁選封陽君"), [], SORTED_DICT, my_ban="禪", now=10.0)
    assert snap.opp_ban == "封"
    assert snap.phase == DraftPhase.ACTIVE_DRAFT

    # 2. Tooltip '不能上' skips UI refresh without corrupting picks
    _, skip = fsm.step(_tok("不能上不知火"), [], SORTED_DICT, my_ban="禪", now=11.0)
    assert skip is True
    assert fsm.opp_draft == []

    # 3. Draft 1..5 picks (banned '封' and my_ban '禪' are strictly ignored)
    picks_opp = ["不知火", "鈴鹿御前", "須佐之男", "大夜摩天閻魔", "八岐大蛇"]
    picks_my = ["須佐之男", "不知火", "荒骷髏", "鈴鹿御前", "八岐大蛇"]
    for idx in range(5):
        snap, skip = fsm.step(
            _tok(*picks_opp[: idx + 1]),
            _tok(*picks_my[: idx + 1]),
            SORTED_DICT,
            my_ban="禪",
            now=12.0 + idx,
        )
        assert not skip
        if idx < 4:
            assert not snap.just_completed_five_picks
        else:
            assert snap.just_completed_five_picks is True
            assert snap.phase == DraftPhase.IN_BATTLE
            assert len(snap.opp_draft) == 5
            assert len(snap.my_draft) == 5

    # 4. Victory settlement screen cleanly resets draft & requests battle coordinator reset
    end_snap, _ = fsm.step(_tok("戰鬥勝利"), [], SORTED_DICT, my_ban="禪", now=60.0)
    assert end_snap.phase == DraftPhase.SLEEP
    assert end_snap.opp_ban is None
    assert end_snap.opp_draft == []
    assert end_snap.should_reset_battle is True


def test_vs_banner_lobby_and_combat_debuffs_never_reset_active_five_pick_match() -> None:
    fsm = DraftStateMachine()
    fsm.step(_tok("禁選封陽君"), [], SORTED_DICT, my_ban="禪", now=10.0)
    picks_opp = ["不知火", "鈴鹿御前", "須佐之男", "大夜摩天閻魔", "八岐大蛇"]
    picks_my = ["須佐之男", "不知火", "荒骷髏", "鈴鹿御前", "八岐大蛇"]
    for idx in range(5):
        snap, _ = fsm.step(
            _tok(*picks_opp[: idx + 1]),
            _tok(*picks_my[: idx + 1]),
            SORTED_DICT,
            my_ban="禪",
            now=12.0 + idx,
        )
    assert snap.just_completed_five_picks is True
    assert snap.phase == DraftPhase.IN_BATTLE

    # 1. Right after 5th pick (VS Loading Banner showing '大名士' / '陰陽師'), MUST NOT reset!
    vs_snap, _ = fsm.step(_tok("大名士 陰陽師"), [], SORTED_DICT, my_ban="禪", now=22.0, is_combat_active=False)
    assert vs_snap.should_reset_battle is False
    assert vs_snap.phase == DraftPhase.IN_BATTLE
    assert len(vs_snap.opp_draft) == 5

    # 2. During active 5v5 combat (even >60s later), rank badges or combat debuffs ('禁療', '禁錮') MUST NOT reset!
    combat_snap, _ = fsm.step(
        _tok("名士 禁療 禁錮"), [], SORTED_DICT, my_ban="禪", now=95.0, is_combat_active=True
    )
    assert combat_snap.should_reset_battle is False
    assert combat_snap.phase == DraftPhase.IN_BATTLE
    assert len(combat_snap.my_draft) == 5

    # 3. Once combat has ended (is_combat_active=False) and lobby guard elapsed, returning to lobby resets cleanly
    lobby_snap, _ = fsm.step(_tok("名士"), [], SORTED_DICT, my_ban="禪", now=100.0, is_combat_active=False)
    assert lobby_snap.should_reset_battle is True
    assert lobby_snap.opp_draft == []


def test_opening_ban_icon_only_reveal_and_post_five_pick_extra_ban() -> None:
    fsm = DraftStateMachine()
    # 1. Enter Ban countdown ('對方禁選中'), then on reveal frame banner disappears leaving only '封陽君' + graphical icon
    fsm.step(_tok("18對方禁選中"), [], SORTED_DICT, my_ban="禪", now=5.0)
    assert fsm.in_ban_waiting is True
    ban_snap, _ = fsm.step(_tok("封陽君"), [], SORTED_DICT, my_ban="禪", now=6.0)
    assert ban_snap.opp_ban == "封"
    assert ban_snap.phase == DraftPhase.ACTIVE_DRAFT

    # 2. Complete 5v5 picks
    picks_opp = ["不知火", "鈴鹿御前", "須佐之男", "大夜摩天閻魔", "八岐大蛇"]
    picks_my = ["須佐之男", "不知火", "荒骷髏", "鈴鹿御前", "八岐大蛇"]
    for idx in range(5):
        snap, _ = fsm.step(
            _tok(*picks_opp[: idx + 1]),
            _tok(*picks_my[: idx + 1]),
            SORTED_DICT,
            my_ban="禪",
            now=10.0 + idx,
        )
    assert snap.just_completed_five_picks is True
    # Polling interval stays fast (0.9s) during the post-5-pick '加禁' window!
    assert fsm.get_recommended_poll_interval(now=18.0) == 0.9

    # 3. Opponent locks Post-5-Pick Extra Ban ('加禁荒骷髏') while 5 picks are on board -> updates opp_ban without reset!
    extra_snap, _ = fsm.step(
        _tok("對方加禁", "荒骷髏", *picks_opp),
        _tok(*picks_my),
        SORTED_DICT,
        my_ban="禪",
        now=20.0,
        is_combat_active=False,
    )
    assert extra_snap.should_reset_battle is False
    assert extra_snap.opp_ban == "封+骷"
    assert len(extra_snap.opp_draft) == 5

    # 4. Compound post-pick Ban string ('Ban封+骷') still resolves primary 'Ban封' XMind root & excludes both banned cards
    systems, _, multi_shorts, _ = get_public_demo_bundle()
    first_sys = next(iter(systems.values()))
    db = build_database(first_sys["raw_data"], sorted(multi_shorts, key=len, reverse=True))
    recs, preds, status = get_recommendation(
        db=db,
        current_ban=f"Ban{extra_snap.opp_ban}",
        opp_draft=["葛", "神", "石"],
        my_draft=["離", "百羽"],
        my_ban="禪",
    )
    assert "封" not in recs and "骷" not in recs and "禪" not in recs
    assert "封" not in preds and "骷" not in preds
    assert status != ""


def test_draft_matcher_anti_collision_fuzzy_rescue_and_pick_upgrade() -> None:
    """Verifies ShikigamiDraftMatcher rules: single-char guard, punctuation/variant cleanup,
    bounded 1-char fuzzy rescue, and 3.5s clipped-name / rarity-variant pick upgrade."""
    extended_dict = [
        ("鬼王酒吞童子", "吞"),
        ("大夜摩天閻魔", "SP閻"),
        ("神墮八岐大蛇", "SP蛇"),
        ("妖刀姬·緋夜獵刃", "UR刀"),
        ("百羽鳳凰火", "百羽"),
        ("流光追月神", "追月"),
        ("酒吞童子", "酒吞"),
        ("封陽君", "封"),
        ("不知火", "離"),
        ("閻魔", "閻"),
        ("季", "季"),
        ("陽", "封"),
        ("游", "瀧"),
        ("魔", "閻"),
    ]
    fsm = DraftStateMachine()

    # 1. Single-char dict keys ('陽', '游', '魔') MUST NOT falsely trigger on UI noise or sentences!
    fsm.step(_tok("禁選式神16封陽君"), [], extended_dict, my_ban="禪", now=10.0)
    assert fsm.remembered_opp_ban == "封"

    snap_noise, _ = fsm.step(_tok("遊戲準備", "陰陽師大名士"), [], extended_dict, my_ban="禪", now=11.0)
    assert snap_noise.opp_draft == []

    # 2. Punctuation-free / CJK-variant / bounded 1-char fuzzy rescue recovers stylized OCR misreads!
    snap_fuzzy, _ = fsm.step(
        _tok("妖刀姬緋夜獵刃", "百羽鳯凰火", "大夜摩天間魔", "流光追目神"),
        _tok("不 知 火", "神墮八歧大蛇", "酒吞童子", "季"),
        extended_dict,
        my_ban="禪",
        now=12.0,
    )
    assert snap_fuzzy.opp_draft == ["UR刀", "百羽", "SP閻", "追月"]
    assert snap_fuzzy.my_draft == ["離", "SP蛇", "酒吞", "季"]

    # 3. Clipped pick ('酒吞童子' -> '酒吞') upgraded in-place to '吞' when full '鬼王酒吞童子' arrives within 3.5s!
    snap_upgrade, _ = fsm.step(
        _tok("妖刀姬緋夜獵刃", "百羽鳯凰火", "大夜摩天間魔", "流光追目神"),
        _tok("不 知 火", "神墮八歧大蛇", "鬼王酒吞童子", "季"),
        extended_dict,
        my_ban="禪",
        now=13.2,
    )
    assert snap_upgrade.my_draft == ["離", "SP蛇", "吞", "季"]


def test_ban_fragment_precedence_inplace_ban_upgrade_and_pick_phase_bare_ban_badge() -> None:
    """Verifies vertical Ban fragment pruning, 3.5s Ban upgrade, left-side Ban wake-up,
    and Pick-phase immunity against bare single-char '禁' top badges."""
    extended_dict = [
        ("鬼王酒吞童子", "吞"),
        ("酒吞童子", "酒吞"),
        ("大夜摩天閻魔", "SP閻"),
        ("閻魔", "閻"),
        ("封陽君", "封"),
        ("不知火", "離"),
        ("須佐之男", "須"),
    ]

    # 1. Left-only '我方禁選' wakes FSM into BAN_WAITING without leaking our own Ban into opp_ban
    fsm = DraftStateMachine()
    wake_snap, _ = fsm.step([], _tok("我方禁選", "不知火"), extended_dict, my_ban="離", now=10.0)
    assert wake_snap.phase == DraftPhase.BAN_WAITING
    assert wake_snap.opp_ban is None

    # 2. Icon-only reveal with both raw fragment ('酒吞童子') and merged full name ('鬼王酒吞童子')
    #    prunes the subsumed fragment so unique count stays 1 and locks '吞' cleanly!
    ban_snap, _ = fsm.step(_tok("酒吞童子", "鬼王酒吞童子"), [], extended_dict, my_ban="離", now=11.0)
    assert ban_snap.opp_ban == "吞"
    assert ban_snap.phase == DraftPhase.ACTIVE_DRAFT

    # 3. During Pick Phase, permanent top-right bare '禁' badge (or player ID with '禁') MUST NOT block picks!
    pick_snap, _ = fsm.step(
        _tok("禁", "無禁玩家", "封陽君"),
        _tok("須佐之男"),
        extended_dict,
        my_ban="離",
        now=15.0,
    )
    assert pick_snap.opp_draft == ["封"]
    assert pick_snap.my_draft == ["須"]

    # 4. In-place Opening Ban upgrade within 3.5s when clipped '閻魔' refines to '大夜摩天閻魔'
    fsm2 = DraftStateMachine()
    s1, _ = fsm2.step(_tok("禁選閻魔"), [], extended_dict, my_ban="離", now=20.0)
    assert s1.opp_ban == "閻"
    s2, _ = fsm2.step(_tok("禁選大夜摩天閻魔"), [], extended_dict, my_ban="離", now=21.2)
    assert s2.opp_ban == "SP閻"
    assert s2.opp_draft == []


def test_traditional_canonical_short_name_and_mid_draft_ban_badge_immunity() -> None:
    """DRIFT-P0-3 & DRIFT-P0-4: Traditional multi-char short names never leak Simplified,
    and Pick 1..4 drafts never reset on top-corner '禁用'/'禁選' badges while picks are visible."""
    from onmyoji_helper.domain.draft_matcher import ShikigamiDraftMatcher

    trad_dict = [
        ("紡願緣結神", "SP緣"),
        ("紅葉", "SP葉"),
        ("封陽君", "封"),
        ("不知火", "離"),
        ("天照", "神"),
        ("須佐之男", "須"),
    ]
    matcher = ShikigamiDraftMatcher(trad_dict, multi_char_shorts=["SP缘", "SP叶", "SP06"])
    # Matching Traditional or Simplified OCR text MUST emit canonical Traditional 'SP緣' / 'SP葉'
    assert matcher.match_text("SP緣") is not None and matcher.match_text("SP緣").short_name == "SP緣"  # type: ignore[union-attr]
    assert matcher.match_text("SP缘") is not None and matcher.match_text("SP缘").short_name == "SP緣"  # type: ignore[union-attr]
    assert matcher.match_text("SP葉") is not None and matcher.match_text("SP葉").short_name == "SP葉"  # type: ignore[union-attr]
    assert matcher.match_text("SP叶") is not None and matcher.match_text("SP叶").short_name == "SP葉"  # type: ignore[union-attr]

    # Mid-draft Picks 1..4: visible board picks + corner '禁用'/'禁選'/'我方禁' badge MUST NOT wipe draft!
    fsm = DraftStateMachine()
    fsm.step(_tok("禁選封陽君"), [], trad_dict, my_ban="禪", now=10.0)
    fsm.step(_tok("不知火"), _tok("天照"), trad_dict, my_ban="禪", now=12.0)
    assert fsm.opp_draft == ["離"] and fsm.my_draft == ["神"]

    snap_mid, _ = fsm.step(
        _tok("禁用", "對方禁", "不知火", "須佐之男"),
        _tok("我方禁", "天照", "SP緣"),
        trad_dict,
        my_ban="禪",
        now=13.0,
    )
    assert snap_mid.should_reset_battle is False
    assert snap_mid.opp_draft == ["離", "須"]
    assert snap_mid.my_draft == ["神", "SP緣"]


def test_p1_ally_right_to_left_order_empty_sleep_timeout_and_simplified_lobby() -> None:
    """DRIFT-P1-1 & BUG-P1-7: Real left-to-right ally OCR geometry appends right-to-left (Slot 1 first),
    empty frames honor IDLE_SLEEP_TIMEOUT/PARTIAL_DRAFT_TIMEOUT, and Simplified '阴阳师' resets post-match."""
    fsm = DraftStateMachine()
    fsm.step(_tok("禁選封陽君"), [], SORTED_DICT, my_ban="禪", now=10.0)

    # Leftmost box (cx=120) is Slot 2 '須佐之男'; rightmost box (cx=320) is Slot 1 '不知火' -> '離' MUST precede '須'!
    ally_geom_boxes = [
        ([[100.0, 80.0], [140.0, 80.0], [140.0, 110.0], [100.0, 110.0]], "須佐之男", 0.96),
        ([[300.0, 80.0], [340.0, 80.0], [340.0, 110.0], [300.0, 110.0]], "不知火", 0.96),
    ]
    opp_geom_boxes = [
        ([[700.0, 80.0], [740.0, 80.0], [740.0, 110.0], [700.0, 110.0]], "鈴鹿御前", 0.96),
        ([[820.0, 80.0], [860.0, 80.0], [860.0, 110.0], [820.0, 110.0]], "大夜摩天閻魔", 0.96),
    ]
    snap, _ = fsm.step(opp_geom_boxes, ally_geom_boxes, SORTED_DICT, my_ban="禪", now=12.0)
    assert snap.my_draft == ["離", "須"]

    # Partial draft timeout on completely empty frames transitions ACTIVE_DRAFT -> SLEEP
    fsm.step([], [], SORTED_DICT, my_ban="禪", now=120.0)
    assert fsm.phase == DraftPhase.SLEEP

    # Empty BAN_WAITING wakes up and sleeps cleanly after IDLE_SLEEP_TIMEOUT even with empty OCR
    fsm2 = DraftStateMachine()
    fsm2.step(_tok("禁選中"), [], SORTED_DICT, my_ban="禪", now=10.0)
    assert fsm2.phase == DraftPhase.BAN_WAITING
    fsm2.step([], [], SORTED_DICT, my_ban="禪", now=40.0)
    assert fsm2.phase == DraftPhase.SLEEP

    # Simplified lobby keyword '阴阳师' triggers post-match reset once guard elapsed
    fsm3 = DraftStateMachine()
    fsm3.step(_tok("禁選封陽君"), [], SORTED_DICT, my_ban="禪", now=10.0)
    for i, (oc, mc) in enumerate(
        zip(
            ["不知火", "鈴鹿御前", "須佐之男", "大夜摩天閻魔", "八岐大蛇"],
            ["須佐之男", "不知火", "荒骷髏", "鈴鹿御前", "八岐大蛇"],
            strict=True,
        )
    ):
        fsm3.step(_tok(oc), _tok(mc), SORTED_DICT, my_ban="禪", now=12.0 + i)
    end_snap, _ = fsm3.step(_tok("阴阳师"), [], SORTED_DICT, my_ban="禪", now=90.0, is_combat_active=False)
    assert end_snap.should_reset_battle is True
    assert end_snap.opp_draft == []


def test_stutter_recovery_catch_up_simultaneous_and_out_of_order_pick3() -> None:
    """Simultaneous Pick 3+4 catch-up, out-of-order delayed Pick 3 spatial insertion,
    and +1 ally catch-up allowance after first-match OCR stutter recovery."""

    def _box(cx: float, cy: float, text: str) -> tuple[list[list[float]], str, float]:
        return ([[cx - 15.0, cy - 10.0], [cx + 15.0, cy - 10.0], [cx + 15.0, cy + 10.0], [cx - 15.0, cy + 10.0]], text, 0.96)

    # 1. Simultaneous Pick 3 + Pick 4 recovery (OCR returns Pick 4 before Pick 3 vertically)
    fsm = DraftStateMachine()
    fsm.step(_tok("禁選封陽君"), [], SORTED_DICT, my_ban="禪", now=10.0)
    fsm.step([_box(580, 100, "不知火"), _box(660, 100, "鈴鹿御前")], [_box(380, 100, "須佐之男"), _box(300, 100, "不知火")], SORTED_DICT, my_ban="禪", now=12.0)
    assert fsm.opp_draft == ["離", "06"] and fsm.my_draft == ["須", "離"]

    snap_catchup, _ = fsm.step(
        [_box(580, 100, "不知火"), _box(660, 100, "鈴鹿御前"), _box(820, 90, "大夜摩天閻魔"), _box(740, 140, "須佐之男")],
        [_box(380, 100, "須佐之男"), _box(300, 100, "不知火"), _box(140, 90, "鈴鹿御前"), _box(220, 140, "荒骷髏")],
        SORTED_DICT,
        my_ban="禪",
        now=15.0,
    )
    assert snap_catchup.opp_draft == ["離", "06", "須", "SP閻"]
    assert snap_catchup.my_draft == ["須", "離", "骷", "06"]

    # 2. Out-of-order delayed Pick 3 spatial insertion ahead of already-recorded Pick 4
    fsm2 = DraftStateMachine()
    fsm2.step(_tok("禁選封陽君"), [], SORTED_DICT, my_ban="禪", now=20.0)
    fsm2.step(
        [_box(580, 100, "不知火"), _box(660, 100, "鈴鹿御前"), _box(820, 100, "大夜摩天閻魔")],
        [_box(380, 100, "須佐之男"), _box(300, 100, "不知火"), _box(140, 100, "鈴鹿御前")],
        SORTED_DICT,
        my_ban="禪",
        now=22.0,
    )
    assert fsm2.opp_draft == ["離", "06", "SP閻"] and fsm2.my_draft == ["須", "離", "06"]

    snap_insert, _ = fsm2.step(
        [_box(580, 100, "不知火"), _box(660, 100, "鈴鹿御前"), _box(740, 100, "須佐之男"), _box(820, 100, "大夜摩天閻魔")],
        [_box(380, 100, "須佐之男"), _box(300, 100, "不知火"), _box(220, 100, "荒骷髏"), _box(140, 100, "鈴鹿御前")],
        SORTED_DICT,
        my_ban="禪",
        now=23.5,
    )
    assert snap_insert.opp_draft == ["離", "06", "須", "SP閻"]
    assert snap_insert.my_draft == ["須", "離", "骷", "06"]

    # 3. Strict Opponent-Confirmed Interlocking Lock (Bug 1 regression):
    #    - Ally picks cannot outnumber locked opponent picks during countdown
    #    - Switching ally card before opponent confirms replaces cleanly and locks only after enemy confirms
    #    - Same-column clipped raw substrings (`鬼王酒吞童子` -> `酒吞童子`) never append duplicate picks even >8s later
    ext_dict = sorted(
        list(SORTED_DICT)
        + [
            ("鬼王酒吞童子", "鬼"),
            ("酒吞童子", "酒吞"),
            ("禪心雲外鏡", "禪"),
            ("神啟荒", "SP荒"),
            ("千姬", "千"),
            ("面靈氣", "面"),
        ],
        key=lambda x: len(x[0]),
        reverse=True,
    )
    fsm3 = DraftStateMachine()
    fsm3.step(_tok("禁選封陽君"), _tok("不知火"), ext_dict, my_ban="禪", now=30.0)
    assert fsm3.my_draft == []

    # Opponent locks 2 picks -> ally can lock at most 2 picks (3rd slot candidate held uncommitted while enemy=2)
    fsm3.step(
        [_box(580, 100, "不知火"), _box(660, 100, "鈴鹿御前")],
        [_box(380, 100, "須佐之男"), _box(300, 100, "不知火"), _box(220, 100, "荒骷髏")],
        ext_dict,
        my_ban="禪",
        now=32.0,
    )
    assert fsm3.opp_draft == ["離", "06"]
    assert fsm3.my_draft == ["須", "離"]

    # Ally swaps tentative 3rd slot multiple times before opponent confirms 3rd pick -> still holds at 2 locked
    fsm3.step(
        [_box(580, 100, "不知火"), _box(660, 100, "鈴鹿御前")],
        [_box(380, 100, "須佐之男"), _box(300, 100, "不知火"), _box(220, 100, "神啟荒")],
        ext_dict,
        my_ban="禪",
        now=33.0,
    )
    assert fsm3.my_draft == ["須", "離"]

    # Opponent locks 3rd pick (`鬼王酒吞童子`) -> ally 3rd slot (`神啟荒` -> `SP荒`) now locks!
    fsm3.step(
        [_box(580, 100, "不知火"), _box(660, 100, "鈴鹿御前"), _box(740, 100, "鬼王酒吞童子")],
        [_box(380, 100, "須佐之男"), _box(300, 100, "不知火"), _box(220, 100, "神啟荒")],
        ext_dict,
        my_ban="禪",
        now=35.0,
    )
    assert fsm3.opp_draft == ["離", "06", "鬼"]
    assert fsm3.my_draft == ["須", "離", "SP荒"]

    # Even 8s later, same-column clipped substring `酒吞童子` near Slot 3 x=740 is suppressed instead of becoming Pick 4
    fsm3.step(
        [_box(580, 100, "不知火"), _box(660, 100, "鈴鹿御前"), _box(746, 100, "酒吞童子")],
        [_box(380, 100, "須佐之男"), _box(300, 100, "不知火"), _box(220, 100, "神啟荒")],
        ext_dict,
        my_ban="禪",
        now=43.5,
    )
    assert fsm3.opp_draft == ["離", "06", "鬼"]

    # Stutter recovery: opponent locks Pick 4+5 while ally shows Pick 4+5 -> both catch up in spatial order
    snap3, _ = fsm3.step(
        [
            _box(580, 100, "不知火"),
            _box(660, 100, "鈴鹿御前"),
            _box(740, 100, "鬼王酒吞童子"),
            _box(820, 100, "大夜摩天閻魔"),
            _box(900, 100, "八岐大蛇"),
        ],
        [
            _box(380, 100, "須佐之男"),
            _box(300, 100, "不知火"),
            _box(220, 100, "神啟荒"),
            _box(140, 100, "千姬"),
            _box(60, 100, "面靈氣"),
        ],
        ext_dict,
        my_ban="禪",
        now=45.0,
    )
    assert snap3.opp_draft == ["離", "06", "鬼", "SP閻", "蛇"]
    assert snap3.my_draft == ["須", "離", "SP荒", "千", "面"]


