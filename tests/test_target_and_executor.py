"""Unit tests for TargetSelector, Skill-First AutoBattleExecutor, Unfinished-Turn Retries, and SafetyGuard."""

import time

import pytest

pytest.importorskip("win32gui")

from onmyoji_helper.automation.battle_executor import AutoBattleExecutor  # noqa: E402
from onmyoji_helper.decision.target_selector import TargetSelector  # noqa: E402
from onmyoji_helper.domain.models import LLMAdviceResult  # noqa: E402
from onmyoji_helper.domain.shikigami_repository import ShikigamiRepository  # noqa: E402
from onmyoji_helper.infra.win32_input import VK_F12  # noqa: E402
from onmyoji_helper.vision.turn_detector import TurnDetector  # noqa: E402

MOCK_TAGS = {
    "神啟荒": {
        "role": "輸出",
        "priority": 2,
        "suggested_skill": "S3",
        "skill_details": {"S3": {"scope": "敵方全體"}},
    },
    "追月神": {
        "role": "供火",
        "priority": 3,
        "suggested_skill": "S3",
        "skill_details": {"S3": {"scope": "我方全體"}},
    },
    "帝釋天": {
        "role": "控制",
        "priority": 1,
        "suggested_skill": "S2",
        "skill_details": {"S2": {"scope": "敵方單體", "target_role_pref": ["控制", "輸出"]}},
    },
}


def _expected_skill_px(td: TurnDetector, slot_key: str, w: int = 1136, h: int = 640) -> tuple[int, int]:
    rx1, ry1, rx2, ry2 = td.PHYSICAL_SLOTS[slot_key]
    return int(round(((rx1 + rx2) * 0.5) * w)), int(round(((ry1 + ry2) * 0.5) * h))


def _build_test_executor(
    clicks: list[tuple[str, int, int]],
    uipi_blocked: bool = False,
    pressed_vk: int = 0,
    min_turn_cooldown: float = 1.2,
    retry_cooldown_range: tuple[float, float] | None = (1.2, 1.8),
) -> AutoBattleExecutor:
    return AutoBattleExecutor(
        min_turn_cooldown=min_turn_cooldown,
        retry_cooldown_range=retry_cooldown_range,
        reaction_delay_range=(0.0, 0.002),
        inter_click_delay_range=(0.0, 0.002),
        target_jitter_px=0.0,
        skill_jitter_px=0.0,
        input_backend=lambda act, x, y: (clicks.append((act, x, y)) or True),
        foreground_checker=lambda _h: True,
        client_to_screen_fn=lambda _h, ix, iy, w, hg: (ix, iy, (0, 0, w, hg)),
        key_checker=lambda vk: (vk == pressed_vk),
        uipi_checker=lambda _h: uipi_blocked,
    )


def test_skill_first_target_second_order_across_single_and_aoe_scopes() -> None:
    td = TurnDetector()
    skill_map = {"s1": "slot_2", "s2": "slot_3", "s3": "slot_4", "s4": None}
    avail = {"s1": True, "s2": True, "s3": True, "s4": False}
    s2_xy = _expected_skill_px(td, "slot_3")
    s3_xy = _expected_skill_px(td, "slot_4")

    my_status = {
        "Slot 1": {"name": "追月神", "alive": True, "pos": (350, 500)},
        "Slot 2": {"name": "神啟荒", "alive": True, "pos": (550, 500)},
    }
    opp_status = {
        "Slot 1": {"name": "帝釋天", "alive": False, "pos": (0, 0)},
        "Slot 2": {"name": "神啟荒", "alive": True, "pos": (740, 260)},
    }

    # 1. Single-Target: MUST click S2 button FIRST, then Enemy Slot 2 SECOND
    st_clicks: list[tuple[str, int, int]] = []
    ex_st = _build_test_executor(st_clicks)
    ok_st, _ = ex_st.execute_turn_action(
        hwnd=999,
        img_w=1136,
        img_h=640,
        active_shiki_name="帝釋天",
        chosen_skill="S2",
        scope="敵方單體",
        target_slot="Slot 2",
        target_name="神啟荒",
        target_is_enemy=True,
        available_skills=avail,
        skill_mapping=skill_map,
        physical_slots=td.PHYSICAL_SLOTS,
        my_status=my_status,
        opp_status=opp_status,
    )
    assert ok_st is True
    assert st_clicks == [("click", s2_xy[0], s2_xy[1]), ("click", 740, 260)]

    # 2. Enemy AoE (Slot 1 dead -> resolves alive Enemy Slot 2): clicks S3 FIRST, then Enemy Slot 2 SECOND
    en_clicks: list[tuple[str, int, int]] = []
    ex_en = _build_test_executor(en_clicks)
    ok_en, msg_en = ex_en.execute_turn_action(
        hwnd=999,
        img_w=1136,
        img_h=640,
        active_shiki_name="神啟荒",
        chosen_skill="S3",
        scope="敵方全體",
        target_slot=None,
        target_name="敵方全體",
        target_is_enemy=True,
        available_skills=avail,
        skill_mapping=skill_map,
        physical_slots=td.PHYSICAL_SLOTS,
        my_status=my_status,
        opp_status=opp_status,
    )
    assert ok_en is True
    assert en_clicks == [("click", s3_xy[0], s3_xy[1]), ("click", 740, 260)]
    assert "敵方全體" in msg_en and "敵方 Slot 2" in msg_en

    # 3. Ally AoE: clicks S3 FIRST, then alive Ally Slot 1 SECOND
    al_clicks: list[tuple[str, int, int]] = []
    ex_al = _build_test_executor(al_clicks)
    ok_al, msg_al = ex_al.execute_turn_action(
        hwnd=999,
        img_w=1136,
        img_h=640,
        active_shiki_name="追月神",
        chosen_skill="S3",
        scope="我方全體",
        target_slot=None,
        target_name="我方全體",
        target_is_enemy=False,
        available_skills=avail,
        skill_mapping=skill_map,
        physical_slots=td.PHYSICAL_SLOTS,
        my_status=my_status,
        opp_status=opp_status,
    )
    assert ok_al is True
    assert al_clicks == [("click", s3_xy[0], s3_xy[1]), ("click", 350, 500)]
    assert "我方全體" in msg_al and "我方 Slot 1" in msg_al


def test_orb_shortage_s1_downgrade_and_unfinished_turn_retry_loop() -> None:
    td = TurnDetector()
    skill_map = {"s1": "slot_2", "s2": "slot_3", "s3": "slot_4", "s4": None}
    s1_xy = _expected_skill_px(td, "slot_2")
    no_orb_avail = {"s1": True, "s2": False, "s3": False, "s4": False}
    my_status = {"Slot 1": {"name": "追月神", "alive": True, "pos": (350, 500)}}
    opp_status = {"Slot 1": {"name": "帝釋天", "alive": True, "pos": (850, 260)}}

    clicks: list[tuple[str, int, int]] = []
    ex = _build_test_executor(clicks, min_turn_cooldown=0.05, retry_cooldown_range=(0.05, 0.06))
    ok, msg = ex.execute_turn_action(
        hwnd=999,
        img_w=1136,
        img_h=640,
        active_shiki_name="追月神",
        chosen_skill="S3",
        scope="我方全體",
        target_slot=None,
        target_name="我方全體",
        target_is_enemy=False,
        available_skills=no_orb_avail,
        skill_mapping=skill_map,
        physical_slots=td.PHYSICAL_SLOTS,
        my_status=my_status,
        opp_status=opp_status,
    )
    assert ok is True
    # Downgraded from Ally AoE S3 -> Enemy Single-Target S1: S1 clicked FIRST, Enemy Slot 1 SECOND!
    assert clicks == [("click", s1_xy[0], s1_xy[1]), ("click", 850, 260)]
    assert "缺火/冷卻降級S1" in msg
    assert ex.attempts_in_current_turn == 1

    # Immediate repeat call before retry window expires is blocked
    ok_immediate, _ = ex.execute_turn_action(
        hwnd=999,
        img_w=1136,
        img_h=640,
        active_shiki_name="追月神",
        chosen_skill="S1",
        scope="敵方單體",
        target_slot="Slot 1",
        target_name="帝釋天",
        target_is_enemy=True,
        available_skills=no_orb_avail,
        skill_mapping=skill_map,
        physical_slots=td.PHYSICAL_SLOTS,
        my_status=my_status,
        opp_status=opp_status,
    )
    assert ok_immediate is False
    assert len(clicks) == 2

    # Once retry interval elapses and TurnDetector still reports is_my_turn=True, executor retries automatically!
    time.sleep(0.07)
    ok_retry, retry_msg = ex.execute_turn_action(
        hwnd=999,
        img_w=1136,
        img_h=640,
        active_shiki_name="追月神",
        chosen_skill="S1",
        scope="敵方單體",
        target_slot="Slot 1",
        target_name="帝釋天",
        target_is_enemy=True,
        available_skills=no_orb_avail,
        skill_mapping=skill_map,
        physical_slots=td.PHYSICAL_SLOTS,
        my_status=my_status,
        opp_status=opp_status,
    )
    assert ok_retry is True
    assert len(clicks) == 4
    assert "重試#1" in retry_msg
    assert ex.attempts_in_current_turn == 2

    # Observing turn end (is_my_turn=False) resets retry counter back to 0
    ex.observe_turn_state(False)
    assert ex.attempts_in_current_turn == 0


def test_f12_kill_switch_and_uipi_warning_and_repository_lookup() -> None:
    repo = ShikigamiRepository(tags_db=MOCK_TAGS)
    selector = TargetSelector(repo=repo)
    res = selector.select_target(
        active_shiki_name="帝釋天",
        active_slot="Slot 1",
        skill_states={"s1": True, "s2": True, "s3": False, "s4": False},
        my_status={"Slot 1": {"name": "帝釋天", "alive": True, "pos": (300, 500)}},
        opp_status={
            "Slot 1": {"name": "神啟荒", "alive": True, "pos": (850, 260)},
            "Slot 2": {"name": "帝釋天", "alive": True, "pos": (660, 260)},
        },
        tags_db=repo,
        is_my_turn=True,
    )
    assert res["chosen_skill"] == "S2"
    assert res["target_slot"] == "Slot 2"

    uipi_ex = _build_test_executor([], uipi_blocked=True)
    ok_u, u_msg = uipi_ex.execute_turn_action(
        hwnd=999,
        img_w=1136,
        img_h=640,
        active_shiki_name="帝釋天",
        chosen_skill="S2",
        scope="敵方單體",
        target_slot="Slot 2",
        target_name="帝釋天",
        target_is_enemy=True,
        available_skills={"s1": True, "s2": True},
        skill_mapping={"s1": "slot_2", "s2": "slot_3"},
        physical_slots=TurnDetector().PHYSICAL_SLOTS,
        my_status={},
        opp_status={},
    )
    assert not ok_u and "系統管理員" in u_msg

    reasons: list[str] = []
    f12_ex = _build_test_executor([], pressed_vk=VK_F12)
    f12_ex.start_kill_switch_monitor(on_emergency_stop=reasons.append)
    if f12_ex.safety._kill_monitor_thread is not None:
        f12_ex.safety._kill_monitor_thread.join(timeout=0.5)
    assert f12_ex.poll_kill_switch_once() is True
    assert f12_ex.emergency_stopped is True
    assert reasons and "F12" in reasons[0]
    f12_ex.stop_immediately()


def test_p0_target_selector_defaults_and_llm_override_revocation() -> None:
    """DRIFT-P0-2 & DRIFT-P0-5: Unknown shikigami defaults to S3, alive placeholder enemy is never
    replaced by dead Slot 1, and LLM cannot override TargetSelector slot/skill or corrupt enemy_target."""
    from onmyoji_helper.decision.battle_context import BattleContextBuilder
    from onmyoji_helper.decision.llm_engine import TacticalEngine

    repo = ShikigamiRepository(tags_db=MOCK_TAGS)
    selector = TargetSelector(repo=repo)

    # 1. Unknown shikigami defaults to S3 (not S1), and alive placeholder Enemy Slot 4 is chosen over dead Slot 1
    res = selector.select_target(
        active_shiki_name="未收錄新式神",
        active_slot="Slot 1",
        skill_states={"s1": True, "s2": False, "s3": True, "s4": False},
        my_status={"Slot 1": {"name": "我方1號", "alive": True, "pos": (300, 500)}},
        opp_status={
            "Slot 1": {"name": "帝釋天", "alive": False, "pos": (0, 0)},
            "Slot 4": {"name": "敵方4號", "alive": True, "pos": (950, 260)},
        },
        tags_db=repo,
        is_my_turn=True,
    )
    assert res["chosen_skill"] == "S3"
    assert res["target_slot"] == "Slot 4"

    # 2. BattleContextBuilder ignores locked_target_slot & keeps ally targets out of enemy_target
    builder = BattleContextBuilder(repo=repo)
    ally_payload = builder.build_payload(
        my_status={
            "Slot 1": {"name": "追月神", "alive": True, "pos": (350, 500)},
            "Slot 2": {"name": "帝釋天", "alive": True, "pos": (550, 500)},
        },
        opp_status={"Slot 1": {"name": "神啟荒", "alive": True, "pos": (850, 260)}},
        is_my_turn=True,
        skill_states={"s1": True, "s2": False, "s3": True, "s4": False},
        locked_target_slot="Slot 2",
        active_slot="Slot 1",
        active_shiki_name="追月神",
    )
    assert ally_payload["recommended_target_slot"] is None
    assert ally_payload["enemy_target"] == {}
    assert ally_payload["recommended_target"]["camp"] == "我方"

    # 3. TacticalEngine ignores LLM attempts to override chosen_skill/target_slot & preserves benign '提示' advice
    class _OverrideLlama:
        def create_chat_completion(self, **_kw: object) -> dict[str, object]:
            return {
                "choices": [
                    {
                        "message": {
                            "content": '{"chosen_skill": "S1", "target_slot": "Slot 5", "advice": "先手控制提示：封鎖敵方核心輸出。"}'
                        }
                    }
                ]
            }

    eng = TacticalEngine(force_rule_only=True)
    eng.llm = _OverrideLlama()
    det_payload = builder.build_payload(
        my_status={"Slot 1": {"name": "帝釋天", "alive": True, "pos": (350, 500)}},
        opp_status={
            "Slot 1": {"name": "神啟荒", "alive": True, "pos": (850, 260)},
            "Slot 2": {"name": "帝釋天", "alive": True, "pos": (660, 260)},
        },
        is_my_turn=True,
        skill_states={"s1": True, "s2": True, "s3": False, "s4": False},
        active_slot="Slot 1",
        active_shiki_name="帝釋天",
    )
    llm_res = eng.get_tactical_advice(det_payload, mode="LLM")
    assert isinstance(llm_res, LLMAdviceResult)
    assert not hasattr(llm_res, "chosen_skill")
    assert not hasattr(llm_res, "target_slot")
    assert not hasattr(llm_res, "target_is_enemy")
    assert "先手控制提示" in llm_res.advice


def test_p0_safety_guard_restart_race_and_partial_click_retry_accounting() -> None:
    """BUG-P0-1 & BUG-P0-8: Immediate stop+start keeps kill switch alive, and partial click
    failure still increments attempts_in_current_turn so it cannot bypass MAX_TURN_RETRIES=5."""
    # 1. Rapid stop -> restart kill-switch within 1ms (old thread still sleeping in 50ms window)
    reasons: list[str] = []
    pressed = [False]
    ex = AutoBattleExecutor(
        min_turn_cooldown=0.05,
        retry_cooldown_range=(0.05, 0.06),
        reaction_delay_range=(0.0, 0.001),
        inter_click_delay_range=(0.0, 0.001),
        target_jitter_px=0.0,
        skill_jitter_px=0.0,
        input_backend=lambda _a, _x, _y: True,
        foreground_checker=lambda _h: True,
        client_to_screen_fn=lambda _h, ix, iy, w, hg: (ix, iy, (0, 0, w, hg)),
        key_checker=lambda vk: (vk == VK_F12 and pressed[0]),
        uipi_checker=lambda _h: False,
    )
    ex.start_kill_switch_monitor(on_emergency_stop=reasons.append)
    ex.stop_immediately()
    ex.start_kill_switch_monitor(on_emergency_stop=reasons.append)
    time.sleep(0.08)
    assert ex.safety._kill_monitor_running is True
    pressed[0] = True
    time.sleep(0.08)
    assert ex.emergency_stopped is True
    assert reasons and "F12" in reasons[0]
    ex.stop_immediately()

    # 2. Partial click (Step 1 click True, Step 2 target click False) MUST count toward attempts & cooldown!
    call_num = [0]

    def _partial_click(_act: str, _x: int, _y: int) -> bool:
        call_num[0] += 1
        return (call_num[0] % 2) == 1

    td = TurnDetector()
    partial_ex = AutoBattleExecutor(
        min_turn_cooldown=0.20,
        retry_cooldown_range=(0.20, 0.25),
        reaction_delay_range=(0.0, 0.001),
        inter_click_delay_range=(0.0, 0.001),
        target_jitter_px=0.0,
        skill_jitter_px=0.0,
        input_backend=_partial_click,
        foreground_checker=lambda _h: True,
        client_to_screen_fn=lambda _h, ix, iy, w, hg: (ix, iy, (0, 0, w, hg)),
        key_checker=lambda _vk: False,
        uipi_checker=lambda _h: False,
    )
    ok_part, _ = partial_ex.execute_turn_action(
        hwnd=999,
        img_w=1136,
        img_h=640,
        active_shiki_name="帝釋天",
        chosen_skill="S2",
        scope="敵方單體",
        target_slot="Slot 2",
        target_name="神啟荒",
        target_is_enemy=True,
        available_skills={"s1": True, "s2": True},
        skill_mapping={"s1": "slot_2", "s2": "slot_3"},
        physical_slots=td.PHYSICAL_SLOTS,
        my_status={},
        opp_status={"Slot 2": {"name": "神啟荒", "alive": True, "pos": (740, 260)}},
        skip_initial_reaction_sleep=True,
    )
    assert ok_part is False
    assert partial_ex.attempts_in_current_turn == 1
    assert partial_ex.can_execute_this_turn() is False


def test_p1_skill_fallback_order_priority_sorting_and_16_10_slot1() -> None:
    """DRIFT-P1-2: resolve_effective_skill falls back S3 -> S2 -> S4 -> S1 (skipping passives),
    _pick_alive_slot selects lowest numeric priority, and TurnDetector live slot_1 shifts click coords."""
    skills_detail = {
        "S1": {"scope": "敵方單體"},
        "S2": {"scope": "敵方單體"},
        "S3": {"scope": "敵方全體"},
        "S4": {"scope": "自己"},
    }
    td = TurnDetector()
    skill_map = {"s1": "slot_1", "s2": "slot_2", "s3": "slot_3", "s4": "slot_4"}
    # S3 unavailable, S2 available -> MUST fall back S3 -> S2 (NOT directly S1!)
    eff_skill, downgraded = AutoBattleExecutor.resolve_effective_skill(
        chosen_skill="S3",
        available_skills={"s1": True, "s2": True, "s3": False, "s4": False},
        skill_mapping=skill_map,
        skills_detail=skills_detail,
    )
    assert eff_skill == "S2" and downgraded is True

    # Passive S2 must be skipped in favor of active S4 -> S1
    skills_passive_s2 = {
        "S1": {"scope": "敵方單體"},
        "S2": {"scope": "被動"},
        "S3": {"scope": "敵方全體"},
        "S4": {"scope": "自己"},
    }
    eff_skill_2, _ = AutoBattleExecutor.resolve_effective_skill(
        chosen_skill="S3",
        available_skills={"s1": True, "s2": True, "s3": False, "s4": True},
        skill_mapping=skill_map,
        skills_detail=skills_passive_s2,
    )
    assert eff_skill_2 == "S4"

    # Priority-based fallback target when preferred_slot is None: Slot 2 (prio=1) beats Slot 1 (prio=4)
    prio_map = {"低威脅": 4, "核心控": 1}
    clicks: list[tuple[str, int, int]] = []
    ex = _build_test_executor(clicks)
    # Simulate 16:10 shifted slot_1 center detected at cx=888, cy=746 inside 1280x800 frame
    td._last_has_slot1 = True
    td._last_slot1_circle = (888, 746, 30)
    live_slots = td.get_effective_physical_slots(1280, 800)
    s1_cx_norm = (live_slots["slot_1"][0] + live_slots["slot_1"][2]) * 0.5
    assert abs(s1_cx_norm * 1280 - 888) <= 2.0

    ok, _ = ex.execute_turn_action(
        hwnd=999,
        img_w=1280,
        img_h=800,
        active_shiki_name="追月神",
        chosen_skill="S1",
        scope="敵方單體",
        target_slot=None,
        target_name="敵方單位",
        target_is_enemy=True,
        available_skills={"s1": True, "s2": False, "s3": False, "s4": False},
        skill_mapping=skill_map,
        physical_slots=live_slots,
        my_status={},
        opp_status={
            "Slot 1": {"name": "低威脅", "alive": True, "pos": (960, 240)},
            "Slot 2": {"name": "核心控", "alive": True, "pos": (840, 240)},
        },
        skip_initial_reaction_sleep=True,
        skills_detail=skills_detail,
        priority_fn=lambda n: prio_map.get(n, 99),
    )
    assert ok is True
    assert clicks == [("click", 888, 746), ("click", 840, 240)]


def test_single_target_skill_aborts_before_skill_click_when_target_missing_or_unmapped() -> None:
    """Fix #2: Single-target skill MUST abort BEFORE clicking skill button if no valid target maps."""
    td = TurnDetector()
    skill_map = {"s1": "slot_2", "s2": "slot_3", "s3": "slot_4", "s4": None}
    avail = {"s1": True, "s2": True, "s3": False, "s4": False}
    my_status = {"Slot 1": {"name": "追月神", "alive": True, "pos": (350, 500)}}

    # Case A: All enemies dead / zero coordinates -> MUST NOT click S2 skill button!
    clicks_dead: list[tuple[str, int, int]] = []
    ex_dead = _build_test_executor(clicks_dead)
    ok_dead, msg_dead = ex_dead.execute_turn_action(
        hwnd=999,
        img_w=1136,
        img_h=640,
        active_shiki_name="帝釋天",
        chosen_skill="S2",
        scope="敵方單體",
        target_slot="Slot 1",
        target_name="神啟荒",
        target_is_enemy=True,
        available_skills=avail,
        skill_mapping=skill_map,
        physical_slots=td.PHYSICAL_SLOTS,
        my_status=my_status,
        opp_status={"Slot 1": {"name": "神啟荒", "alive": False, "pos": (0, 0)}},
        skip_initial_reaction_sleep=True,
    )
    assert ok_dead is False
    assert "無有效存活目標座標" in msg_dead
    assert clicks_dead == []
    assert ex_dead.attempts_in_current_turn == 0

    # Case B: Out-of-bounds target pos -> map_image_to_screen returns None -> abort before skill click!
    clicks_oob: list[tuple[str, int, int]] = []
    ex_oob = _build_test_executor(clicks_oob)
    ok_oob, msg_oob = ex_oob.execute_turn_action(
        hwnd=999,
        img_w=1136,
        img_h=640,
        active_shiki_name="帝釋天",
        chosen_skill="S2",
        scope="敵方單體",
        target_slot="Slot 1",
        target_name="神啟荒",
        target_is_enemy=True,
        available_skills=avail,
        skill_mapping=skill_map,
        physical_slots=td.PHYSICAL_SLOTS,
        my_status=my_status,
        opp_status={"Slot 1": {"name": "神啟荒", "alive": True, "pos": (-5, -5)}},
        skip_initial_reaction_sleep=True,
    )
    assert ok_oob is False
    assert "無有效存活目標座標" in msg_oob
    assert clicks_oob == []
    assert ex_oob.attempts_in_current_turn == 0
