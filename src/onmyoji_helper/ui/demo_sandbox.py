"""Interactive Offline Match Sandbox (`--demo`) for Onmyoji Tactical Helper.

Allows technical interviewers, hiring managers, and contributors to step through live Ban/Pick
counter-tree reasoning, dead-branch viability pivots, mirror-match detection, and 5v5 combat
targeting using the real production engines without requiring the game client, GPU, or `.env`.
"""

import logging
import threading
import time
import tkinter as tk
from collections.abc import Callable
from dataclasses import dataclass
from tkinter import font
from typing import Any

from onmyoji_helper.decision.battle_context import BattleContextBuilder
from onmyoji_helper.decision.draft_engine import get_recommendation
from onmyoji_helper.decision.draft_fsm import DraftStateMachine
from onmyoji_helper.decision.llm_engine import TacticalEngine
from onmyoji_helper.domain.models import DraftPhase, OperatingMode, PipelineTelemetrySnapshot
from onmyoji_helper.domain.public_demo_data import (
    format_bilingual_list,
    format_bilingual_token,
)
from onmyoji_helper.domain.shikigami_repository import ShikigamiRepository
from onmyoji_helper.infra.capture_engine import OCCLUDED_BROWSER_WARNING, CaptureEngine
from onmyoji_helper.ui.main_window import OnmyojiHelperUI
from onmyoji_helper.ui.tactical_panel import AITacticalUI
from onmyoji_helper.vision.draft_ocr_scanner import DraftOcrScanner

logger = logging.getLogger("OnmyojiHelper")


@dataclass(frozen=True)
class SandboxStepResult:
    """Structured telemetry emitted after executing a single interactive sandbox step."""

    scenario_index: int
    scenario_title: str
    step_index: int
    total_steps: int
    headline: str
    telemetry_lines: list[str]
    opp_ban: str | None
    opp_draft: list[str]
    my_draft: list[str]
    my_recs: list[str]
    opp_preds: list[str]
    status_text: str
    mode: str
    tactical_advice: str


class DemoSandboxController:
    """Headless-testable orchestrator driving real Draft & Combat engines across 4 curated scenarios."""

    SCENARIO_TITLES: tuple[str, ...] = (
        "1 · XMind Counter-Chain & Shuffled Enemy Set",
        "2 · Banned Core Card → Dead-Branch Viability Pivot",
        "3 · Mirror / Copycat Playbook Detection",
        "4 · 5v5 Combat Targeting & Orb-Shortage Fallback",
    )

    def __init__(
        self,
        compiled_dbs: dict[str, dict[str, Any]],
        repository: ShikigamiRepository,
    ) -> None:
        self.compiled_dbs: dict[str, dict[str, Any]] = compiled_dbs
        self.repository: ShikigamiRepository = repository
        self.fsm: DraftStateMachine = DraftStateMachine()
        self.context_builder: BattleContextBuilder = BattleContextBuilder(repo=repository)
        self.tactical_engine: TacticalEngine = TacticalEngine(force_rule_only=True)

        system_keys = list(compiled_dbs.keys())
        self.primary_sys_name: str = system_keys[0]
        self.control_sys_name: str = system_keys[1] if len(system_keys) > 1 else system_keys[0]
        self.active_sys_name: str = self.primary_sys_name

        self.scenario_idx: int = 0
        self.step_idx: int = -1

    def _get_system(self, name: str | None = None) -> tuple[dict[str, Any], str]:
        target_name = name if (name and name in self.compiled_dbs) else self.active_sys_name
        entry = self.compiled_dbs[target_name]
        return entry["db"], str(entry["my_ban"])

    def set_active_playbook(self, playbook_name: str) -> SandboxStepResult:
        """Switches the active playbook in `--demo` and re-evaluates the current draft scenario."""
        if playbook_name in self.compiled_dbs:
            self.active_sys_name = playbook_name
        curr_step = max(0, self.step_idx)
        if self.scenario_idx == 3:
            return self._exec_scenario_combat_turns(curr_step)
        if self.scenario_idx == 1:
            return self._exec_scenario_stolen_pivot(curr_step)
        if self.scenario_idx == 2:
            return self._exec_scenario_mirror_detection(curr_step)
        return self._exec_scenario_counter_chain(curr_step)

    def switch_demo_mode(self, target_mode: str) -> SandboxStepResult:
        """Jumps interactively to a representative Green, Yellow, or Red state in `--demo`."""
        mode_val = target_mode.value if isinstance(target_mode, OperatingMode) else str(target_mode).lower()
        if mode_val == OperatingMode.GREEN.value:
            self.scenario_idx = 0
            self.step_idx = 3
            return self._exec_scenario_counter_chain(3)
        if mode_val == OperatingMode.YELLOW.value:
            self.scenario_idx = 3
            self.step_idx = 0
            return self._exec_scenario_combat_turns(0)
        self.scenario_idx = 3
        self.step_idx = 1
        return self._exec_scenario_combat_turns(1)

    def total_steps_for_scenario(self, scenario_idx: int) -> int:
        counts = (5, 3, 2, 4)
        return counts[scenario_idx % len(counts)]

    def select_scenario(self, scenario_idx: int) -> SandboxStepResult:
        """Resets state to the start of `scenario_idx` and executes its first step (`step 0`)."""
        self.scenario_idx = scenario_idx % len(self.SCENARIO_TITLES)
        self.step_idx = -1
        self.fsm.reset(DraftPhase.SLEEP)
        return self.next_step()

    def reset(self) -> SandboxStepResult:
        """Resets back to Scenario 1, Step 1."""
        return self.select_scenario(0)

    def next_step(self) -> SandboxStepResult:
        """Advances one step in the active scenario (wrapping cleanly across scenarios)."""
        total = self.total_steps_for_scenario(self.scenario_idx)
        if self.step_idx + 1 >= total:
            self.scenario_idx = (self.scenario_idx + 1) % len(self.SCENARIO_TITLES)
            self.step_idx = 0
            self.fsm.reset(DraftPhase.SLEEP)
        else:
            self.step_idx += 1
            if self.step_idx == 0:
                self.fsm.reset(DraftPhase.SLEEP)

        if self.scenario_idx == 0:
            return self._exec_scenario_counter_chain(self.step_idx)
        if self.scenario_idx == 1:
            return self._exec_scenario_stolen_pivot(self.step_idx)
        if self.scenario_idx == 2:
            return self._exec_scenario_mirror_detection(self.step_idx)
        return self._exec_scenario_combat_turns(self.step_idx)

    def _exec_scenario_counter_chain(self, step: int) -> SandboxStepResult:
        db, my_ban = self._get_system()
        ocr_frames: list[tuple[list[tuple[None, str, float]], list[tuple[None, str, float]], str]] = [
            (
                [(None, "禁選階段", 0.99)],
                [],
                "Ban Phase Entered — Strict Ban Hard-Gate blocks premature pick noise.",
            ),
            (
                [(None, "禁用封陽君", 0.99)],
                [],
                "Enemy Locks Ban [封] — Cold-start tree evaluates Ban封 root openers.",
            ),
            (
                [(None, "石長姬", 0.99), (None, "天照", 0.99)],
                [(None, "不知火", 0.99), (None, "天照", 0.99)],
                "Picks 1–2 — Order-invariant set scorer matches shuffled enemy [石, 神].",
            ),
            (
                [(None, "大夜摩天閻魔", 0.99), (None, "龍吟鈴鹿御前", 0.99)],
                [(None, "葛葉", 0.99), (None, "一目連", 0.99)],
                "Picks 3–4 — Ordered ally backbone [離→神→葛→連] narrows 5th-pick counter.",
            ),
            (
                [(None, "神釀星熊童子", 0.99)],
                [(None, "荒骷髏", 0.99)],
                "Pick 5 Locked — DraftStateMachine triggers 5v5 Battle Handoff (Yellow Mode).",
            ),
        ]

        # Replay FSM deterministically from step 0..step if jumped directly
        self.fsm.reset(DraftPhase.SLEEP)
        snapshot = None
        for idx in range(step + 1):
            ocr_opp, ocr_my, _ = ocr_frames[idx]
            snapshot, _ = self.fsm.step(
                ocr_opp=ocr_opp,
                ocr_my=ocr_my,
                sorted_full_to_short=self.repository.sorted_full_to_short,
                my_ban=my_ban,
                now=1000.0 + idx,
            )

        assert snapshot is not None
        headline = ocr_frames[step][2]

        if snapshot.opp_ban:
            recs, preds, match_type = get_recommendation(
                db=db,
                current_ban=f"Ban{snapshot.opp_ban}",
                opp_draft=snapshot.opp_draft,
                my_draft=snapshot.my_draft,
                my_ban=my_ban,
            )
            opp_ban_ui: str | None = snapshot.opp_ban
        else:
            recs, preds, match_type = get_recommendation(
                db=db,
                current_ban="",
                opp_draft=[],
                my_draft=[],
                my_ban=my_ban,
            )
            opp_ban_ui = "禁選中"

        mode = OperatingMode.YELLOW.value if snapshot.just_completed_five_picks else OperatingMode.GREEN.value
        if snapshot.just_completed_five_picks:
            advice = (
                "⚡ [5v5 Battle Handoff Ready — Yellow Mode]\n"
                "• 5-Pick Portrait Templates Locked (`ActionBarDetector`, 5/5 slots)\n"
                "• Waiting for Deterministic Skill-Bar Ready (`is_my_turn == True`) to calibrate baselines\n\n"
                "🎯 Priority Threat: Enemy [Slot 3] 閻 (SP Enma — Top-speed single-target morph/silence)\n"
                "💡 Opening Plan: Use 連 (Ichimokuren) wind shields & 葛 (Kuzunoha) fox-guard on 骷 (Gashadokuro)."
            )
        else:
            top_recs_bi = format_bilingual_list(recs[:3])
            top_preds_bi = format_bilingual_list(preds[:3]) if preds else "—"
            advice = (
                "🟢 [Green Mode — Draft Decision Support (0 MB GPU VRAM)]\n"
                f"• FSM Phase: {snapshot.phase.value} | Poll Cadence: {self.fsm.get_recommended_poll_interval():.1f}s\n"
                f"• Recommended Next Counter: {top_recs_bi}\n"
                f"• Predicted Opponent Pool: {top_preds_bi}"
            )

        telemetry = [
            f"Playbook: {self.active_sys_name} (My Ban: {format_bilingual_token(my_ban)})",
            f"FSM Phase: {snapshot.phase.value} | Opp Ban: {format_bilingual_token(opp_ban_ui)}",
            f"Ally Backbone (Ordered): {format_bilingual_list(snapshot.my_draft)}",
            f"Enemy Formation (Set):   {format_bilingual_list(snapshot.opp_draft)}",
            f"XMind Top Counters:      {format_bilingual_list(recs[:4])}",
            f"Opponent Predictions:    {format_bilingual_list(preds[:4])}",
            f"Branch Score Telemetry:  {match_type}",
        ]
        return SandboxStepResult(
            scenario_index=0,
            scenario_title=self.SCENARIO_TITLES[0],
            step_index=step,
            total_steps=len(ocr_frames),
            headline=headline,
            telemetry_lines=telemetry,
            opp_ban=opp_ban_ui,
            opp_draft=snapshot.opp_draft,
            my_draft=snapshot.my_draft,
            my_recs=recs,
            opp_preds=preds,
            status_text=match_type,
            mode=mode,
            tactical_advice=advice,
        )

    def _exec_scenario_stolen_pivot(self, step: int) -> SandboxStepResult:
        db, my_ban = self._get_system(self.primary_sys_name)
        states = [
            (
                "封",
                [],
                [],
                "Step 1 — Enemy locks Ban [封]; primary branch [離→神→葛→連→骷] recommends [離].",
            ),
            (
                "封+神",
                ["石", "SP熊"],
                ["離"],
                "Step 2 — Core card [神] is BANNED! Viability penalty (0.12^1) decays dead branch → pivots to [百羽].",
            ),
            (
                "封+神",
                ["石", "SP熊", "連"],
                ["離", "百羽", "酒吞"],
                "Step 3 — Clean pivot onto [離→百羽→酒吞→追月→連] branch; recommends [追月] next.",
            ),
        ]
        opp_ban, opp_draft, my_draft, headline = states[step]
        recs, preds, match_type = get_recommendation(
            db=db,
            current_ban=f"Ban{opp_ban}",
            opp_draft=opp_draft,
            my_draft=my_draft,
            my_ban=my_ban,
        )
        advice = (
            "🧠 [XMind Dead-Branch Viability Decay]\n"
            f"• Formula: γ_viability = 0.12^n_ban (Mirror picks stay legal)\n"
            f"• Status: {headline}\n"
            f"• Active Top Recommendation: [{recs[0]}]"
        )
        telemetry = [
            f"Playbook: {self.primary_sys_name} | Ban: Ban{opp_ban} (My Ban: {my_ban})",
            f"Ally Picks:  {my_draft}",
            f"Enemy Picks: {opp_draft}",
            "Broken Branch [離,神,葛,連,骷]: Penalized by 0.12x after [神] banned",
            f"Surviving Pivot Recommendation: {recs}",
            f"Opponent Remaining Predictions: {preds}",
            f"Engine Match Tag: {match_type}",
        ]
        return SandboxStepResult(
            scenario_index=1,
            scenario_title=self.SCENARIO_TITLES[1],
            step_index=step,
            total_steps=len(states),
            headline=headline,
            telemetry_lines=telemetry,
            opp_ban=opp_ban,
            opp_draft=opp_draft,
            my_draft=my_draft,
            my_recs=recs,
            opp_preds=preds,
            status_text=match_type,
            mode=OperatingMode.GREEN.value,
            tactical_advice=advice,
        )

    def _exec_scenario_mirror_detection(self, step: int) -> SandboxStepResult:
        db, my_ban = self._get_system(self.primary_sys_name)
        states = [
            (
                "禪",
                ["離", "百羽"],
                ["離"],
                "Step 1 — Opponent opens with our own [離 + 百羽] Tempo backbone.",
            ),
            (
                "禪",
                ["離", "百羽", "酒吞"],
                ["離", "石"],
                "Step 2 — 3-card backbone overlap triggers [鏡像/內戰] Mirror Alert & predicts [SP06]!",
            ),
        ]
        opp_ban, opp_draft, my_draft, headline = states[step]
        recs, preds, match_type = get_recommendation(
            db=db,
            current_ban=f"Ban{opp_ban}",
            opp_draft=opp_draft,
            my_draft=my_draft,
            my_ban=my_ban,
        )
        advice = (
            "🪞 [Mirror / Copycat Playbook Detector]\n"
            "• Opponent is drafting our own recorded `my` backbone [離→百羽→酒吞→SP06→連]!\n"
            f"• Engine Status Tag: {match_type}\n"
            f"• Predicted Opponent Follow-up: {' / '.join(preds[:3])}"
        )
        telemetry = [
            f"Playbook: {self.primary_sys_name} | Ban: Ban{opp_ban}",
            f"Opponent Revealed: {opp_draft} (Matches our `my` column!)",
            f"Mirror Detection Tag: {match_type}",
            f"Predicted Mirror Next Card: {preds}",
            f"Recommended Counter Pivot:  {recs}",
        ]
        return SandboxStepResult(
            scenario_index=2,
            scenario_title=self.SCENARIO_TITLES[2],
            step_index=step,
            total_steps=len(states),
            headline=headline,
            telemetry_lines=telemetry,
            opp_ban=opp_ban,
            opp_draft=opp_draft,
            my_draft=my_draft,
            my_recs=recs,
            opp_preds=preds,
            status_text=match_type,
            mode=OperatingMode.GREEN.value,
            tactical_advice=advice,
        )

    def _exec_scenario_combat_turns(self, step: int) -> SandboxStepResult:
        opp_status: dict[str, dict[str, Any]] = {
            "Slot 1": {"name": "玲", "alive": True, "pos": (420, 210)},
            "Slot 2": {"name": "SP桃", "alive": True, "pos": (520, 195)},
            "Slot 3": {"name": "葛", "alive": True, "pos": (635, 190)},
            "Slot 4": {"name": "酒吞", "alive": True, "pos": (745, 205)},
            "Slot 5": {"name": "季", "alive": True, "pos": (860, 225)},
        }
        combat_cases: list[dict[str, Any]] = [
            {
                "mode": OperatingMode.YELLOW.value,
                "headline": "Turn 1 (Yellow HUD) — Single-Target Speed CC: [閻] locks Priority-1 [玲] with [S3].",
                "my_draft": ["葛", "帝", "骷", "閻", "連"],
                "my_status": {
                    "Slot 1": {"name": "葛", "alive": True, "pos": (280, 440)},
                    "Slot 2": {"name": "帝", "alive": True, "pos": (430, 460)},
                    "Slot 3": {"name": "骷", "alive": True, "pos": (590, 470)},
                    "Slot 4": {"name": "閻", "alive": True, "pos": (750, 455)},
                    "Slot 5": {"name": "連", "alive": True, "pos": (900, 435)},
                },
                "active_slot": "Slot 4",
                "active_name": "閻",
                "skills": {"s1": True, "s2": False, "s3": True, "s4": True},
            },
            {
                "mode": OperatingMode.RED.value,
                "headline": "Turn 2 (Red Auto-Exec Sim) — Enemy AoE: [神荒] casts [S3] (2-step alive enemy lock + cast).",
                "my_draft": ["離", "葛", "帝", "連", "神荒"],
                "my_status": {
                    "Slot 1": {"name": "離", "alive": True, "pos": (280, 440)},
                    "Slot 2": {"name": "葛", "alive": True, "pos": (430, 460)},
                    "Slot 3": {"name": "帝", "alive": True, "pos": (590, 470)},
                    "Slot 4": {"name": "連", "alive": True, "pos": (750, 455)},
                    "Slot 5": {"name": "神荒", "alive": True, "pos": (900, 435)},
                },
                "active_slot": "Slot 5",
                "active_name": "神荒",
                "skills": {"s1": True, "s2": False, "s3": True, "s4": False},
            },
            {
                "mode": OperatingMode.RED.value,
                "headline": "Turn 3 (Red Auto-Exec Sim) — Ally AoE: [追月] casts [S3] (2-step alive ally lock + cast).",
                "my_draft": ["追月", "帝", "閻", "SP06", "連"],
                "my_status": {
                    "Slot 1": {"name": "追月", "alive": True, "pos": (280, 440)},
                    "Slot 2": {"name": "帝", "alive": True, "pos": (430, 460)},
                    "Slot 3": {"name": "閻", "alive": True, "pos": (590, 470)},
                    "Slot 4": {"name": "SP06", "alive": True, "pos": (750, 455)},
                    "Slot 5": {"name": "連", "alive": True, "pos": (900, 435)},
                },
                "active_slot": "Slot 1",
                "active_name": "追月",
                "skills": {"s1": True, "s2": False, "s3": True, "s4": False},
            },
            {
                "mode": OperatingMode.RED.value,
                "headline": "Turn 4 (Orb Shortage Safety) — [SP06] S3 greyed out (0 orbs) → auto-downgrades to [S1] on [玲]!",
                "my_draft": ["追月", "帝", "SP06", "閻", "連"],
                "my_status": {
                    "Slot 1": {"name": "追月", "alive": True, "pos": (280, 440)},
                    "Slot 2": {"name": "帝", "alive": True, "pos": (430, 460)},
                    "Slot 3": {"name": "SP06", "alive": True, "pos": (590, 470)},
                    "Slot 4": {"name": "閻", "alive": True, "pos": (750, 455)},
                    "Slot 5": {"name": "連", "alive": True, "pos": (900, 435)},
                },
                "active_slot": "Slot 3",
                "active_name": "SP06",
                "skills": {"s1": True, "s2": False, "s3": False, "s4": False},
            },
        ]

        case = combat_cases[step]
        payload = self.context_builder.build_payload(
            my_status=case["my_status"],
            opp_status=opp_status,
            is_my_turn=True,
            skill_states=case["skills"],
            active_slot=case["active_slot"],
            active_shiki_name=case["active_name"],
        )
        llm_res = self.tactical_engine.get_tactical_advice(payload, mode="RULE")

        chosen_skill = str(payload["chosen_skill"])
        scope = str(payload["skill_scope"])
        target_slot = payload["recommended_target_slot"]
        target_name = str(payload["recommended_target_name"])
        target_is_enemy = bool(payload["target_is_enemy"])
        actor_bi = format_bilingual_token(str(case["active_name"]))
        target_bi = format_bilingual_token(target_name)
        scope_en_map = {
            "敵方單體": "Enemy Single-Target",
            "敵方全體": "Enemy AoE",
            "我方全體": "Ally AoE",
            "我方單體": "Ally Single-Target",
            "自己": "Self",
        }
        scope_en = scope_en_map.get(scope, scope)

        mode_banner = (
            "🔴 [Red Mode Simulation — Skill-First Dry-Run (Zero OS Mouse Injection)]"
            if case["mode"] == OperatingMode.RED.value
            else "🟡 [Yellow Mode — Tactical AI Advisor Only, No HUD Overlay]"
        )
        en_summary = (
            f"• Active Turn (`ActionBarDetector`): [{case['active_slot']}] {actor_bi}\n"
            f"• Decision: Cast [{chosen_skill}] ({scope_en}) → "
            f"{'Enemy' if target_is_enemy else 'Ally'} {f'[{target_slot}] ' if target_slot else ''}{target_bi}"
        )
        advice_text = (
            f"{mode_banner}\n"
            f"{en_summary}\n"
            f"• Available Skill Bar (`TurnDetector`): {case['skills']}\n"
            f"{'─' * 30}\n"
            f"{payload['fallback_advice']}"
        )

        exec_plan = (
            f"Skill-First 2-Step -> [1] Click [{chosen_skill}] -> 0.24s highlight pause -> "
            f"[2] Click {'Enemy' if target_is_enemy else 'Ally'} {target_slot or 'Slot 1'} ({target_bi})"
        )
        telemetry = [
            "Turn-UI Baseline Gate: Calibrated on deterministic skill-bar ready (is_my_turn=True)",
            f"ActionBarDetector Match: [{case['active_slot']}] {actor_bi} (score=0.84 >= 0.15)",
            f"TargetSelector Output: skill={chosen_skill}, scope={scope_en}, is_enemy={target_is_enemy}",
            f"AutoBattleExecutor Plan: {exec_plan}",
            f"Tactical Engine Tier: {llm_res.mode} (+ 1.2–1.8s unfinished-turn retry guard)",
        ]
        return SandboxStepResult(
            scenario_index=3,
            scenario_title=self.SCENARIO_TITLES[3],
            step_index=step,
            total_steps=len(combat_cases),
            headline=str(case["headline"]),
            telemetry_lines=telemetry,
            opp_ban="不相",
            opp_draft=["玲", "SP桃", "葛", "酒吞", "季"],
            my_draft=list(case["my_draft"]),
            my_recs=["【武運亨通，旗開得勝】"],
            opp_preds=[],
            status_text=f"Offline Demo · {case['active_name']} → [{chosen_skill}] → {target_name}",
            mode=str(case["mode"]),
            tactical_advice=advice_text,
        )


class DemoSandboxWindow:
    """Interactive dark-mode controller supporting both Offline Scenarios and Live Window Capture."""

    DEFAULT_LIVE_MY_DRAFT: tuple[str, ...] = ("葛", "帝", "骷", "閻", "連")
    DEFAULT_LIVE_OPP_DRAFT: tuple[str, ...] = ("玲", "SP桃", "葛", "酒吞", "季")

    def __init__(
        self,
        root: tk.Tk,
        ui_app: OnmyojiHelperUI,
        compiled_dbs: dict[str, dict[str, Any]],
        repository: ShikigamiRepository,
        demo_mode: bool = False,
        on_close_callback: Callable[[], None] | None = None,
    ) -> None:
        self.root: tk.Tk = root
        self.ui_app: OnmyojiHelperUI = ui_app
        self.compiled_dbs: dict[str, dict[str, Any]] = compiled_dbs
        self.repository: ShikigamiRepository = repository
        self.demo_mode: bool = demo_mode
        self._on_close_callback: Callable[[], None] | None = on_close_callback
        self.controller: DemoSandboxController = DemoSandboxController(compiled_dbs, repository)
        self.auto_playing: bool = False
        self._after_id: str | None = None
        self._pick_after_id: str | None = None

        # Dual-source state (`"offline"` vs `"live"`)
        self.source_mode: str = "offline"
        self._live_running: bool = False
        self._live_stop_event: threading.Event = threading.Event()
        self._live_thread: threading.Thread | None = None
        self._live_mode: str = OperatingMode.GREEN.value
        self._live_window_choices: dict[str, tuple[int, str]] = {}
        self._selected_win_var: tk.StringVar = tk.StringVar(value="(Click Refresh to list windows)")
        self._bound_hwnd: int = 0
        self._bound_title: str = ""
        self._live_tactical_mgr: Any = None
        self._live_mode_ctrl: Any = None
        self._live_last_snapshot: PipelineTelemetrySnapshot = PipelineTelemetrySnapshot(
            mode="green",
            frame_ms=0.0,
            vision_backend="Built-in Offline Scenarios",
        )

        self.window: tk.Toplevel = tk.Toplevel(root)
        self.window.title("Onmyoji Tactical Helper — Interactive Match Sandbox (--demo)")
        self.window.configure(bg="#121212")
        self.window.attributes("-topmost", True)
        self.window.resizable(False, False)

        # Position MainWindow (top-right), AITacticalUI (bottom-right), and Sandbox (top-left/center)
        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()
        right_x = max(580, screen_w - 555)
        self.root.geometry(f"520x535+{right_x}+40")
        if self.demo_mode:
            self.root.title("Onmyoji Helper — Offline Demo")

        self.ai_panel: AITacticalUI = AITacticalUI(
            self.root,
            close_callback=self._on_ai_panel_closed,
            show_telemetry_strip=True,
        )
        if self.demo_mode:
            self.ai_panel.window.title("AI Tactical Advisor — Offline Demo")
        self.ai_panel.window.geometry(f"520x325+{right_x}+595")

        left_x = max(25, right_x - 600)
        win_h = min(745, max(620, screen_h - 60))
        self.window.geometry(f"575x{win_h}+{left_x}+30")
        self.window.protocol("WM_DELETE_WINDOW", self.close)

        self.h_font = font.Font(family="Segoe UI", size=12, weight="bold")
        self.sub_font = font.Font(family="Segoe UI", size=9)
        self.btn_font = font.Font(family="Segoe UI", size=9, weight="bold")
        self.mono_font = font.Font(family="Consolas", size=9)
        self.telem_font = font.Font(family="Consolas", size=8)

        self._scenario_btns: list[tk.Button] = []
        self._mode_btns: dict[str, tk.Button] = {}
        self._source_btns: dict[str, tk.Button] = {}
        self._build_widgets()
        self.refresh_window_list()
        if self.demo_mode or self.ui_app.mode_change_callback is None:
            self._attach_main_window_hooks()
        self.apply_result(self.controller.select_scenario(0))

    def _attach_main_window_hooks(self) -> None:
        """Wires `MainWindow` mode dot, reset button, and playbook menu directly into the sandbox."""
        self.ui_app.mode_change_callback = self.on_mode_requested
        self.ui_app.enable_mode_click()
        if self.demo_mode:
            self.ui_app.btn_reset.config(command=self._on_reset_clicked)
            orig_on_ban = self.ui_app.on_ban_changed

            def _demo_on_ban_changed(selected: str) -> None:
                orig_on_ban(selected)
                self._stop_autoplay()
                if self.source_mode == "offline":
                    self.apply_result(self.controller.set_active_playbook(selected))

            def _make_pb_cmd(val: str) -> Callable[[], None]:
                def _run() -> None:
                    self.ui_app.selected_ban.set(val)
                    _demo_on_ban_changed(val)

                return _run

            menu = self.ui_app.ban_menu["menu"]
            menu.delete(0, "end")
            for pb_name in self.ui_app.available_bans:
                menu.add_command(label=pb_name, command=_make_pb_cmd(pb_name))

    def on_mode_requested(self, target_mode: str) -> None:
        """Handles mode switches triggered either from `MainWindow`'s status dot or Sandbox buttons."""
        mode_val = target_mode.value if isinstance(target_mode, OperatingMode) else str(target_mode).lower()
        self._stop_autoplay()
        if self.source_mode == "live":
            self._apply_live_mode(mode_val)
            return
        self.apply_result(self.controller.switch_demo_mode(mode_val))

    def _on_ai_panel_closed(self) -> None:
        pass

    def winfo_exists(self) -> bool:
        try:
            return bool(self.window.winfo_exists())
        except Exception:
            return False

    def _ensure_ai_panel(self) -> None:
        if self.source_mode == "live" and self._live_running and self._live_mode in (
            OperatingMode.YELLOW.value,
            OperatingMode.RED.value,
        ):
            return
        if not self.ai_panel.winfo_exists():
            screen_w = self.root.winfo_screenwidth()
            right_x = max(580, screen_w - 555)
            self.ai_panel = AITacticalUI(
                self.root,
                close_callback=self._on_ai_panel_closed,
                show_telemetry_strip=True,
            )
            if self.demo_mode:
                self.ai_panel.window.title("AI Tactical Advisor — Offline Demo")
            self.ai_panel.window.geometry(f"520x325+{right_x}+595")

    def _build_widgets(self) -> None:
        header = tk.Frame(self.window, bg="#1C1C1E")
        header.pack(fill=tk.X, padx=14, pady=(10, 6), ipadx=8, ipady=6)

        tk.Label(
            header,
            text="🧪 Evaluation Sandbox (Offline Scenarios + Live Window Capture)",
            bg="#1C1C1E",
            fg="#4CC2FF",
            font=self.h_font,
        ).pack(anchor="w", padx=10)
        tk.Label(
            header,
            text=(
                "Test built-in scenarios OR attach a Chrome/Edge YouTube Onmyoji PvP window.\n"
                "Virtual Red Mode renders HUD & Virtual Click Reticles with 0 OS physical clicks."
            ),
            bg="#1C1C1E",
            fg="#AEAEB2",
            font=self.sub_font,
            justify="left",
        ).pack(anchor="w", padx=10, pady=(2, 0))

        # Source Toggle Bar (Built-in Offline Scenarios vs Live Window Capture)
        src_bar = tk.Frame(self.window, bg="#121212")
        src_bar.pack(fill=tk.X, padx=14, pady=(0, 4))

        def _make_source_cmd(src_k: str) -> Callable[[], None]:
            return lambda: self.switch_source(src_k)

        for s_key, s_label in (
            ("offline", "📦 Built-in Offline Scenarios"),
            ("live", "🎥 Live Window Capture (YouTube / Video)"),
        ):
            btn = tk.Button(
                src_bar,
                text=s_label,
                bg="#2C3E50" if s_key == "offline" else "#1C1C1E",
                fg="#4CC2FF" if s_key == "offline" else "#F5F5F7",
                activebackground="#2C2C2E",
                activeforeground="#FFFFFF",
                font=self.btn_font,
                relief=tk.FLAT,
                cursor="hand2",
                command=_make_source_cmd(s_key),
            )
            btn.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2, ipady=4)
            self._source_btns[s_key] = btn

        # Live Window Capture Controls Frame
        self.live_frame = tk.Frame(
            self.window, bg="#1C1C1E", highlightbackground="#2C2C2E", highlightthickness=1
        )
        self.live_frame.pack(fill=tk.X, padx=14, pady=(2, 6), ipadx=6, ipady=4)

        win_row = tk.Frame(self.live_frame, bg="#1C1C1E")
        win_row.pack(fill=tk.X, padx=8, pady=(4, 2))
        tk.Label(
            win_row, text="Target Window:", bg="#1C1C1E", fg="#AEAEB2", font=self.sub_font
        ).pack(side=tk.LEFT, padx=(0, 6))
        self.win_menu = tk.OptionMenu(win_row, self._selected_win_var, "(None)")
        self.win_menu.config(
            bg="#2C2C2E",
            fg="#F5F5F7",
            activebackground="#3A3A3C",
            activeforeground="#FFFFFF",
            highlightthickness=0,
            bd=0,
            relief=tk.FLAT,
            font=self.sub_font,
            width=36,
            anchor="w",
        )
        self.win_menu["menu"].config(bg="#1C1C1E", fg="#F5F5F7", font=self.sub_font)
        self.win_menu.pack(side=tk.LEFT, expand=True, fill=tk.X)

        live_btn_row = tk.Frame(self.live_frame, bg="#1C1C1E")
        live_btn_row.pack(fill=tk.X, padx=8, pady=(2, 4))
        self.btn_refresh_win = tk.Button(
            live_btn_row,
            text="↻ Refresh",
            bg="#2C2C2E",
            fg="#F5F5F7",
            font=self.sub_font,
            relief=tk.FLAT,
            cursor="hand2",
            command=self.refresh_window_list,
        )
        self.btn_refresh_win.pack(side=tk.LEFT, padx=(0, 4), ipadx=6, ipady=2)

        self.btn_pick_fg = tk.Button(
            live_btn_row,
            text="🎯 Pick Foreground (3s)",
            bg="#2C2C2E",
            fg="#64D2FF",
            font=self.sub_font,
            relief=tk.FLAT,
            cursor="hand2",
            command=self.start_foreground_pick_countdown,
        )
        self.btn_pick_fg.pack(side=tk.LEFT, padx=4, ipadx=6, ipady=2)

        self.btn_live_toggle = tk.Button(
            live_btn_row,
            text="▶ Start Live Capture",
            bg="#0A84FF",
            fg="#FFFFFF",
            font=self.btn_font,
            relief=tk.FLAT,
            cursor="hand2",
            command=self.toggle_live_capture,
        )
        self.btn_live_toggle.pack(side=tk.RIGHT, expand=True, fill=tk.X, padx=(4, 0), ipady=2)

        scen_frame = tk.Frame(self.window, bg="#121212")
        scen_frame.pack(fill=tk.X, padx=14, pady=2)
        tk.Label(
            scen_frame,
            text="SELECT OFFLINE SCENARIO:",
            bg="#121212",
            fg="#8E8E93",
            font=self.btn_font,
        ).pack(anchor="w", pady=(0, 2))

        def _make_scenario_cmd(scen_idx: int) -> Callable[[], None]:
            return lambda: self._on_select_scenario(scen_idx)

        for idx, title in enumerate(DemoSandboxController.SCENARIO_TITLES):
            btn = tk.Button(
                scen_frame,
                text=f"  {title}",
                anchor="w",
                bg="#1C1C1E",
                fg="#F5F5F7",
                activebackground="#2C2C2E",
                activeforeground="#FFFFFF",
                font=self.sub_font,
                relief="flat",
                cursor="hand2",
                command=_make_scenario_cmd(idx),
            )
            btn.pack(fill=tk.X, pady=1, ipady=3)
            self._scenario_btns.append(btn)

        ctrl_frame = tk.Frame(self.window, bg="#121212")
        ctrl_frame.pack(fill=tk.X, padx=14, pady=5)

        self.btn_next = tk.Button(
            ctrl_frame,
            text="▶ Next Step",
            bg="#0A84FF",
            fg="#FFFFFF",
            activebackground="#0066CC",
            activeforeground="#FFFFFF",
            font=self.btn_font,
            relief=tk.FLAT,
            cursor="hand2",
            command=self._on_next_clicked,
        )
        self.btn_next.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 5), ipady=5)

        self.btn_auto = tk.Button(
            ctrl_frame,
            text="⚡ Auto-Play All",
            bg="#30D158",
            fg="#000000",
            activebackground="#28B14A",
            activeforeground="#000000",
            font=self.btn_font,
            relief=tk.FLAT,
            cursor="hand2",
            command=self.toggle_autoplay,
        )
        self.btn_auto.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=5, ipady=5)

        self.btn_reset = tk.Button(
            ctrl_frame,
            text="↺ Reset",
            bg="#3A3A3C",
            fg="#F5F5F7",
            activebackground="#48484A",
            activeforeground="#FFFFFF",
            font=self.btn_font,
            relief=tk.FLAT,
            cursor="hand2",
            command=self._on_reset_clicked,
        )
        self.btn_reset.pack(side=tk.LEFT, ipadx=14, padx=(5, 0), ipady=5)

        mode_bar = tk.Frame(self.window, bg="#121212")
        mode_bar.pack(fill=tk.X, padx=14, pady=(0, 5))
        tk.Label(
            mode_bar,
            text="MODE:",
            bg="#121212",
            fg="#8E8E93",
            font=self.sub_font,
        ).pack(side=tk.LEFT, padx=(0, 6))

        def _make_mode_cmd(mk: str) -> Callable[[], None]:
            return lambda: self.on_mode_requested(mk)

        for m_key, m_label, m_fg in (
            (OperatingMode.GREEN.value, "🟢 Green", "#34C759"),
            (OperatingMode.YELLOW.value, "🟡 Yellow", "#FFCC00"),
            (OperatingMode.RED.value, "🔴 Red (Virtual · 0 Clicks)", "#FF453A"),
        ):
            m_btn = tk.Button(
                mode_bar,
                text=m_label,
                bg="#1C1C1E",
                fg=m_fg,
                activebackground="#2C2C2E",
                activeforeground=m_fg,
                font=self.btn_font,
                relief=tk.FLAT,
                cursor="hand2",
                command=_make_mode_cmd(m_key),
            )
            m_btn.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2, ipady=3)
            self._mode_btns[m_key] = m_btn

        self.lbl_headline = tk.Label(
            self.window,
            text="",
            bg="#242426",
            fg="#FFD60A",
            font=self.btn_font,
            wraplength=535,
            justify="left",
            anchor="w",
            padx=10,
            pady=6,
        )
        self.lbl_headline.pack(fill=tk.X, padx=14, pady=(2, 4))

        log_box = tk.Frame(self.window, bg="#1C1C1E", highlightbackground="#3A3A3C", highlightthickness=1)
        log_box.pack(fill=tk.BOTH, expand=True, padx=14, pady=(0, 6))

        tk.Label(
            log_box,
            text="LIVE ENGINE TELEMETRY:",
            bg="#1C1C1E",
            fg="#8E8E93",
            font=self.btn_font,
        ).pack(anchor="w", padx=10, pady=(6, 2))

        self.lbl_telemetry = tk.Label(
            log_box,
            text="",
            bg="#1C1C1E",
            fg="#E5E5EA",
            font=self.mono_font,
            wraplength=530,
            justify="left",
            anchor="nw",
        )
        self.lbl_telemetry.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 6))

        # Restrained Pipeline Telemetry Strip
        telem_strip = tk.Frame(
            self.window, bg="#161618", highlightbackground="#2C2C2E", highlightthickness=1
        )
        telem_strip.pack(fill=tk.X, padx=14, pady=(0, 10))
        self.lbl_strip_top = tk.Label(
            telem_strip,
            text="Mode: GREEN | Frame: 0.0 ms | Vision: Built-in Offline Scenarios",
            bg="#161618",
            fg="#64D2FF",
            font=self.telem_font,
            anchor="w",
            justify="left",
        )
        self.lbl_strip_top.pack(fill=tk.X, padx=8, pady=(3, 1))
        self.lbl_strip_bot = tk.Label(
            telem_strip,
            text="Isolation: Deterministic Rule Plan != Advisory Text | Guardrails: Zero-Log | No Credentials | Virtual Input",
            bg="#161618",
            fg="#8E8E93",
            font=self.telem_font,
            anchor="w",
            justify="left",
        )
        self.lbl_strip_bot.pack(fill=tk.X, padx=8, pady=(0, 3))

    def _update_telemetry_strip(self, snapshot: PipelineTelemetrySnapshot) -> None:
        self._live_last_snapshot = snapshot
        if not self.winfo_exists():
            return
        turn_s = "My Turn" if snapshot.is_my_turn else "Waiting"
        self.lbl_strip_top.config(
            text=(
                f"Mode: {snapshot.mode.upper()} | Frame: {snapshot.frame_ms:.1f} ms | "
                f"Vision: {snapshot.vision_backend} | Turn: {turn_s}"
            )
        )
        self.lbl_strip_bot.config(
            text=(
                f"Isolation: {snapshot.decision_isolation} | "
                f"Guard: {snapshot.guardrails} (V:{snapshot.virtual_clicks} P:{snapshot.physical_clicks})"
            )
        )
        if self.ai_panel.winfo_exists():
            self.ai_panel.update_telemetry(snapshot)

    def refresh_window_list(self) -> None:
        """Populates desktop windows via `CaptureEngine.list_capturable_windows()`."""
        wins = CaptureEngine.list_capturable_windows()
        self._live_window_choices.clear()
        menu = self.win_menu["menu"]
        menu.delete(0, "end")

        if not wins:
            label = "(No external windows detected — open Chrome/YouTube)"
            self._selected_win_var.set(label)
            menu.add_command(label=label, command=lambda lbl=label: self._selected_win_var.set(lbl))
            return

        labels: list[str] = []
        for hwnd, title in wins:
            short_title = title if len(title) <= 46 else f"{title[:43]}..."
            label = f"{short_title} (#{hwnd})"
            self._live_window_choices[label] = (hwnd, title)
            labels.append(label)
            menu.add_command(label=label, command=lambda lbl=label: self._on_window_selected(lbl))

        if self._selected_win_var.get() not in self._live_window_choices:
            self._on_window_selected(labels[0])

    def _on_window_selected(self, label: str) -> None:
        self._selected_win_var.set(label)
        info = self._live_window_choices.get(label)
        if info is not None:
            self._bound_hwnd, self._bound_title = info
            if self._live_tactical_mgr is not None:
                self._live_tactical_mgr.set_bound_window_title(self._bound_title)

    def start_foreground_pick_countdown(self, remaining: int = 3) -> None:
        """Gives HR 3 seconds to focus the YouTube/browser window, then captures its HWND."""
        if not self.winfo_exists():
            return
        if self._pick_after_id is not None:
            try:
                self.root.after_cancel(self._pick_after_id)
            except Exception:
                pass
            self._pick_after_id = None

        if remaining > 0:
            self.btn_pick_fg.config(text=f"🎯 Focus Target ({remaining}s)...")
            self._pick_after_id = self.root.after(
                1000, lambda: self.start_foreground_pick_countdown(remaining - 1)
            )
            return

        self.btn_pick_fg.config(text="🎯 Pick Foreground (3s)")
        picked = CaptureEngine.get_foreground_capturable_window()
        self.refresh_window_list()
        if picked is not None:
            hwnd, title = picked
            short_t = title if len(title) <= 46 else f"{title[:43]}..."
            label = f"{short_t} (#{hwnd})"
            self._live_window_choices[label] = (hwnd, title)
            self._on_window_selected(label)
            self.lbl_headline.config(text=f"[Live Target Bound] {short_t} (hwnd={hwnd})")
            self.switch_source("live")
        else:
            self.lbl_headline.config(
                text="[Pick Foreground] Focus an external YouTube/video window during the 3s countdown."
            )

    def switch_source(self, source_key: str) -> None:
        """Switches between built-in offline scenarios and live YouTube/video window capture."""
        if source_key not in ("offline", "live"):
            return
        self._stop_autoplay()
        if source_key == "offline" and self._live_running:
            self.stop_live_capture()
        self.source_mode = source_key
        for k, b in self._source_btns.items():
            b.config(
                bg="#2C3E50" if k == source_key else "#1C1C1E",
                fg="#4CC2FF" if k == source_key else "#F5F5F7",
            )
        if source_key == "offline":
            self.ui_app.mode_change_callback = self.on_mode_requested
            self.apply_result(self.controller.select_scenario(self.controller.scenario_idx))
        else:
            self.refresh_window_list()
            self.lbl_headline.config(
                text="[Live Capture Ready] Select a Chrome/YouTube window & click 'Start Live Capture'."
            )
            self.lbl_telemetry.config(
                text=(
                    "• Select the browser window playing an Onmyoji PvP video (16:9).\n"
                    "• Click 'Start Live Capture', then switch Green / Yellow / Red (Virtual).\n"
                    "• Virtual Red Mode enforces 0 OS physical clicks while showing HUD & Action Logs."
                )
            )

    def toggle_live_capture(self) -> None:
        if self._live_running:
            self.stop_live_capture()
        else:
            self.start_live_capture()

    def _ensure_live_controllers(self) -> None:
        if self._live_tactical_mgr is not None and self._live_mode_ctrl is not None:
            return
        from onmyoji_helper.app.battle_coordinator import AITacticalManager
        from onmyoji_helper.app.mode_controller import ModeController

        def _on_telemetry(snap: PipelineTelemetrySnapshot) -> None:
            if self.winfo_exists():
                try:
                    def _push_live_telem(s: PipelineTelemetrySnapshot = snap) -> None:
                        if s.vision_backend == OCCLUDED_BROWSER_WARNING and self.winfo_exists():
                            self.lbl_headline.config(text=f"⚠️ {OCCLUDED_BROWSER_WARNING}")
                        self._update_telemetry_strip(s)

                    self.root.after(0, _push_live_telem)
                except Exception:
                    pass

        self._live_tactical_mgr = AITacticalManager(
            repository=self.repository,
            engine_factory=lambda: TacticalEngine(force_rule_only=True),
            sandbox_mode=True,
            telemetry_callback=_on_telemetry,
        )
        self._live_mode_ctrl = ModeController(self._live_tactical_mgr)
        self._live_mode_ctrl.set_ui_app(self.ui_app)

    def start_live_capture(self) -> None:
        """Attaches `DraftOcrScanner` + `AITacticalManager(sandbox_mode=True)` to the chosen window."""
        self.switch_source("live")
        info = self._live_window_choices.get(self._selected_win_var.get())
        if info is None:
            self.refresh_window_list()
            info = self._live_window_choices.get(self._selected_win_var.get())
        if info is None:
            self.lbl_headline.config(
                text="[Live Error] No capturable browser/video window found. Open YouTube first."
            )
            return

        hwnd, title = info
        self._bound_hwnd = hwnd
        self._bound_title = title
        self._ensure_live_controllers()
        self._live_tactical_mgr.set_bound_window_title(title)

        self._live_running = True
        self._live_stop_event.clear()
        self._live_mode = OperatingMode.GREEN.value
        self.ui_app.set_mode_ui(OperatingMode.GREEN.value)
        self.btn_live_toggle.config(text="⏹ Stop Live Capture", bg="#FF453A")
        for mk, mb in self._mode_btns.items():
            mb.config(bg="#2C3E50" if mk == OperatingMode.GREEN.value else "#1C1C1E")

        self.lbl_headline.config(text=f"[Live Green Mode] Capturing '{title[:44]}' (hwnd={hwnd})...")
        self._live_thread = threading.Thread(
            target=self._live_capture_worker,
            args=(hwnd, title),
            name="SandboxLiveCaptureWorker",
            daemon=True,
        )
        self._live_thread.start()

    def stop_live_capture(self) -> None:
        """Cleanly halts live window capture, HUD overlays, and tactical background loops."""
        self._live_running = False
        self._live_stop_event.set()
        if self._live_tactical_mgr is not None:
            try:
                self._live_tactical_mgr.close_ui_sync(unload_models=True)
            except Exception as exc:
                logger.debug(f"[DemoSandbox] Live tactical stop note: {exc}")
        if self._live_mode_ctrl is not None:
            self._live_mode_ctrl.clear_draft_data()
            self._live_mode_ctrl.current_mode = OperatingMode.GREEN.value
        if self._live_thread is not None and self._live_thread.is_alive():
            self._live_thread.join(timeout=1.5)
        self._live_thread = None
        if self.winfo_exists():
            self.btn_live_toggle.config(text="▶ Start Live Capture", bg="#0A84FF")
            for mk, mb in self._mode_btns.items():
                mb.config(bg="#2C3E50" if mk == OperatingMode.GREEN.value else "#1C1C1E")

    def _apply_live_mode(self, target_mode: str) -> None:
        if not self._live_running:
            self.start_live_capture()
            if not self._live_running:
                return

        self._ensure_live_controllers()
        self._live_mode = target_mode
        for mk, mb in self._mode_btns.items():
            mb.config(bg="#2C3E50" if mk == target_mode else "#1C1C1E")

        if target_mode == OperatingMode.GREEN.value:
            self._live_mode_ctrl.set_mode(OperatingMode.GREEN.value)
            self._ensure_ai_panel()
            self.lbl_headline.config(
                text=f"[Live Green Mode] Draft OCR only on '{self._bound_title[:42]}' (0 HUD, 0 clicks)"
            )
            return

        # Prevent dual AI Tactical panels when AITacticalManager takes over presentation
        if self.ai_panel.winfo_exists():
            self.ai_panel.destroy()

        if self._live_mode_ctrl.saved_draft_data is None:
            self._live_mode_ctrl.update_saved_draft(
                self.root,
                list(self.DEFAULT_LIVE_MY_DRAFT),
                list(self.DEFAULT_LIVE_OPP_DRAFT),
                self._bound_hwnd,
            )
            self.ui_app.update_info(
                "不相",
                list(self.DEFAULT_LIVE_OPP_DRAFT),
                list(self.DEFAULT_LIVE_MY_DRAFT),
                ["【武運亨通，旗開得勝】"],
                [],
                f"Live Sandbox · {self._bound_title[:24]}",
            )

        self._live_tactical_mgr.set_bound_window_title(self._bound_title)
        self._live_mode_ctrl.set_mode(target_mode)
        if target_mode == OperatingMode.YELLOW.value:
            self.lbl_headline.config(
                text=f"[Live Yellow Mode] Advisor only on '{self._bound_title[:38]}' (0 HUD, 0 clicks)"
            )
        else:
            self.lbl_headline.config(
                text=f"[Live Virtual Red] HUD + Click Reticle active on '{self._bound_title[:32]}' (0 OS clicks)"
            )

    def _live_capture_worker(self, hwnd: int, title: str) -> None:
        clicker = CaptureEngine()
        scanner = DraftOcrScanner(known_tokens=self.repository.known_ocr_tokens)
        fsm = DraftStateMachine()
        last_synced: tuple[tuple[str, ...], tuple[str, ...]] = ((), ())

        while self._live_running and not self._live_stop_event.is_set():
            if self._live_mode != OperatingMode.GREEN.value:
                self._live_stop_event.wait(0.5)
                continue

            t0 = time.perf_counter()
            frame = clicker.capture_frame(
                hwnd,
                need_gray=True,
                window_title=title,
                allow_dwm_fallback=True,
                allow_video_viewport_crop=True,
            )
            if frame is None:
                if getattr(clicker, "last_capture_occluded", False):
                    occ_snap = PipelineTelemetrySnapshot(
                        mode="green",
                        frame_ms=0.0,
                        vision_backend=OCCLUDED_BROWSER_WARNING,
                        target_window=title,
                        is_my_turn=False,
                        virtual_clicks=0,
                        physical_clicks=0,
                    )
                    if self.winfo_exists():
                        try:
                            def _push_occ(s: PipelineTelemetrySnapshot = occ_snap) -> None:
                                if self.winfo_exists():
                                    self.lbl_headline.config(text=f"⚠️ {OCCLUDED_BROWSER_WARNING}")
                                    self._update_telemetry_strip(s)
                                    if self.ai_panel.winfo_exists():
                                        self.ai_panel.update_advice(
                                            f"⚠️ {OCCLUDED_BROWSER_WARNING}"
                                        )

                            self.root.after(0, _push_occ)
                        except Exception:
                            pass
                self._live_stop_event.wait(0.6)
                continue

            selected_sys = self.ui_app.get_selected_system()
            sys_entry = self.compiled_dbs.get(selected_sys) or next(iter(self.compiled_dbs.values()))
            active_db = sys_entry["db"]
            my_ban = str(sys_entry["my_ban"])

            ocr_opp, ocr_my, _ = scanner.scan_draft_rois(
                screen_color=frame.bgr,
                screen_gray=frame.gray,
                is_active_state=fsm.is_active_phase,
                has_locked_opp_ban=(fsm.remembered_opp_ban is not None),
                in_battle_five_picks=fsm.has_triggered_five_picks,
                ally_picks_complete=(len(fsm.my_draft) >= 5),
            )
            snapshot, skip_ui = fsm.step(
                ocr_opp=ocr_opp,
                ocr_my=ocr_my,
                sorted_full_to_short=self.repository.sorted_full_to_short,
                my_ban=my_ban,
                is_combat_active=False,
                multi_char_shorts=self.repository.sorted_multi_shorts,
            )
            frame_ms = (time.perf_counter() - t0) * 1000.0

            vision_desc = "RapidOCR (CPU)" if scanner.is_ocr_available else "Weightless Geometric/CV"
            telem = PipelineTelemetrySnapshot(
                mode="green",
                frame_ms=float(frame_ms),
                vision_backend=vision_desc,
                target_window=title,
                is_my_turn=False,
                virtual_clicks=0,
                physical_clicks=0,
            )
            if self.winfo_exists():
                try:
                    def _push_telem(s: PipelineTelemetrySnapshot = telem) -> None:
                        self._update_telemetry_strip(s)

                    self.root.after(0, _push_telem)
                except Exception:
                    pass

            if not skip_ui and snapshot.opp_ban:
                recs, preds, mtype = get_recommendation(
                    db=active_db,
                    current_ban=f"Ban{snapshot.opp_ban}",
                    opp_draft=snapshot.opp_draft,
                    my_draft=snapshot.my_draft,
                    my_ban=my_ban,
                )

                def _make_draft_push(
                    ob: str | None,
                    od: list[str],
                    md: list[str],
                    r: list[str],
                    p: list[str],
                    mt: str,
                ) -> Callable[[], None]:
                    return lambda: self.ui_app.update_info(ob, od, md, r, p, mt)

                self.root.after(
                    0,
                    _make_draft_push(
                        snapshot.opp_ban,
                        list(snapshot.opp_draft),
                        list(snapshot.my_draft),
                        recs,
                        preds,
                        mtype,
                    ),
                )
                cur_sig = (tuple(snapshot.my_draft), tuple(snapshot.opp_draft))
                if (snapshot.just_completed_five_picks or len(snapshot.my_draft) == 5) and cur_sig != last_synced:
                    last_synced = cur_sig
                    self._live_tactical_mgr.capture_draft_templates(frame.bgr, snapshot.my_draft)
                    self._live_mode_ctrl.update_saved_draft(
                        self.root, list(snapshot.my_draft), list(snapshot.opp_draft), hwnd
                    )

            self._live_stop_event.wait(0.55)

    def apply_result(self, res: SandboxStepResult) -> None:
        """Pushes step output to `OnmyojiHelperUI`, `AITacticalUI`, and the telemetry inspector."""
        self._ensure_ai_panel()
        self.ui_app.set_mode_ui(res.mode)
        self.ui_app.update_info(
            res.opp_ban,
            res.opp_draft,
            res.my_draft,
            res.my_recs,
            res.opp_preds,
            res.status_text,
        )
        self.ai_panel.update_advice(res.tactical_advice)

        for idx, btn in enumerate(self._scenario_btns):
            is_active = idx == res.scenario_index
            btn.config(
                bg="#2C3E50" if is_active else "#1C1C1E",
                fg="#4CC2FF" if is_active else "#F5F5F7",
            )

        for m_key, m_btn in self._mode_btns.items():
            m_btn.config(bg="#2C3E50" if m_key == res.mode else "#1C1C1E")

        step_badge = f"[Step {res.step_index + 1}/{res.total_steps}] {res.headline}"
        self.lbl_headline.config(text=step_badge)
        self.lbl_telemetry.config(text="\n".join(f"• {line}" for line in res.telemetry_lines))

        snap = PipelineTelemetrySnapshot(
            mode=("virtual_red" if res.mode == OperatingMode.RED.value else res.mode),
            frame_ms=2.3,
            vision_backend="Built-in Offline Scenarios",
            is_my_turn=(res.scenario_index == 3),
            virtual_clicks=(1 if res.mode == OperatingMode.RED.value else 0),
            physical_clicks=0,
        )
        self._update_telemetry_strip(snap)

    def _on_select_scenario(self, idx: int) -> None:
        self._stop_autoplay()
        if self.source_mode == "live":
            self.switch_source("offline")
        self.apply_result(self.controller.select_scenario(idx))

    def _on_next_clicked(self) -> None:
        self._stop_autoplay()
        if self.source_mode == "live":
            self.switch_source("offline")
        self.step_once()

    def _on_reset_clicked(self) -> None:
        self._stop_autoplay()
        if self.source_mode == "live":
            if self._live_mode_ctrl is not None:
                self._live_mode_ctrl.clear_draft_data()
            self._apply_live_mode(OperatingMode.GREEN.value)
            return
        self.apply_result(self.controller.reset())

    def step_once(self) -> SandboxStepResult:
        res = self.controller.next_step()
        self.apply_result(res)
        return res

    def toggle_autoplay(self) -> None:
        if self.source_mode == "live":
            self.switch_source("offline")
        if self.auto_playing:
            self._stop_autoplay()
        else:
            self.auto_playing = True
            self.btn_auto.config(text="⏸ Pause Auto-Play", bg="#FF9F0A")
            self._autoplay_tick()

    def _stop_autoplay(self) -> None:
        self.auto_playing = False
        if self._after_id is not None:
            try:
                self.root.after_cancel(self._after_id)
            except Exception as exc:
                logger.debug(f"[DemoSandbox] Autoplay timer cancel skipped: {exc}")
            self._after_id = None
        if self.winfo_exists():
            self.btn_auto.config(text="⚡ Auto-Play All", bg="#30D158")

    def _autoplay_tick(self) -> None:
        if not self.auto_playing or not self.winfo_exists():
            return
        self.step_once()
        self._after_id = self.root.after(1350, self._autoplay_tick)

    def close(self) -> None:
        self._stop_autoplay()
        if self._pick_after_id is not None:
            try:
                self.root.after_cancel(self._pick_after_id)
            except Exception:
                pass
            self._pick_after_id = None
        self.stop_live_capture()
        if self.ai_panel.winfo_exists():
            self.ai_panel.destroy()
        if self.winfo_exists():
            self.window.destroy()
        if callable(self._on_close_callback):
            try:
                self._on_close_callback()
            except Exception as exc:
                logger.debug(f"[DemoSandbox] Close callback skipped: {exc}")
