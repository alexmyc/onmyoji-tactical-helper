"""End-to-End Combat Pipeline Integration Test.

Verifies the complete dataflow without hardware or display dependencies:
`Synthetic Frame -> StateParser + TurnDetector -> BattleContextBuilder -> TacticalEngine (Rule)
 -> BattlePresenter + CoordinateMapper (125% Mixed-DPI Physical Projection)`.
"""

from collections.abc import Callable
from typing import Any

import cv2
import numpy as np
import pytest

pytest.importorskip("win32gui")

import onmyoji_helper.vision.turn_detector as turn_mod  # noqa: E402
from onmyoji_helper.automation.battle_executor import AutoBattleExecutor  # noqa: E402
from onmyoji_helper.automation.coordinate_mapper import (  # noqa: E402
    CoordinateMapper,
    project_cropped_to_physical_client,
)
from onmyoji_helper.decision.battle_context import BattleContextBuilder  # noqa: E402
from onmyoji_helper.decision.llm_engine import TacticalEngine  # noqa: E402
from onmyoji_helper.domain.models import CropOffset, LLMAdviceResult  # noqa: E402
from onmyoji_helper.domain.public_demo_data import get_public_demo_bundle  # noqa: E402
from onmyoji_helper.domain.shikigami_repository import ShikigamiRepository  # noqa: E402
from onmyoji_helper.infra.capture_engine import crop_black_borders  # noqa: E402
from onmyoji_helper.ui.battle_presenter import BattlePresenter  # noqa: E402
from onmyoji_helper.vision.action_bar_detector import ActionBarDetector  # noqa: E402
from onmyoji_helper.vision.spatial_tracker import StateParser  # noqa: E402
from onmyoji_helper.vision.turn_detector import TurnDetector  # noqa: E402


class _StubRootWindow:
    """Deterministic synchronous Tk `.after(0, fn)` stub for headless CI execution."""

    def __init__(self) -> None:
        self.scheduled_callbacks: int = 0

    def after(self, _delay_ms: int, callback: Callable[..., Any], *args: Any) -> str:
        self.scheduled_callbacks += 1
        callback(*args)
        return f"after#{self.scheduled_callbacks}"


class _StubAdvicePanel:
    def __init__(self) -> None:
        self.last_text: str = ""

    def winfo_exists(self) -> bool:
        return True

    def update_advice(self, text: str) -> None:
        self.last_text = text


class _StubOverlayPanel:
    def __init__(self) -> None:
        self.synced_hwnd: int = 0
        self.target_calls: list[tuple[bool, str | None]] = []
        self.skills_called: bool = False

    def winfo_exists(self) -> bool:
        return True

    def sync_position(self, hwnd: int) -> None:
        self.synced_hwnd = hwnd

    def clear(self) -> None:
        pass

    def update_targets(
        self,
        status_dict: dict[str, dict[str, Any]],
        is_enemy: bool = False,
        img_w: float = 1.0,
        img_h: float = 1.0,
        target_slot: str | None = None,
        crop: CropOffset | None = None,
    ) -> None:
        assert len(status_dict) == 5
        self.target_calls.append((is_enemy, target_slot))

    def update_skills(
        self,
        detector: Any,
        is_my_turn: bool,
        skill_states: dict[str, bool],
        img_w: float = 1.0,
        img_h: float = 1.0,
        skill_mapping: dict[str, str | None] | None = None,
        crop: CropOffset | None = None,
    ) -> None:
        assert is_my_turn is True
        assert skill_states["s3"] is True
        self.skills_called = True


def _build_125dpi_logical_combat_frame(detector: TurnDetector, w: int = 1144, h: int = 648) -> np.ndarray:
    """Builds a logical 1144x648 frame (captured from a 1430x810 @ 125% DPI client window)."""
    frame = np.full((h, w, 3), (18, 20, 24), dtype=np.uint8)
    radius = 25
    slot_states = {"slot_1": True, "slot_2": False, "slot_3": True, "slot_4": True}
    for slot_key, lit in slot_states.items():
        rx1, ry1, rx2, ry2 = detector.PHYSICAL_SLOTS[slot_key]
        cx = int(round(w * (rx1 + rx2) * 0.5))
        cy = int(round(h * (ry1 + ry2) * 0.5))
        if lit:
            cv2.circle(frame, (cx, cy), radius - 1, (38, 178, 245), thickness=-1, lineType=cv2.LINE_AA)
            cv2.circle(frame, (cx, cy), radius, (235, 245, 255), thickness=2, lineType=cv2.LINE_AA)
        else:
            cv2.circle(frame, (cx, cy), radius - 1, (54, 54, 54), thickness=-1, lineType=cv2.LINE_AA)
            cv2.circle(frame, (cx, cy), radius, (158, 158, 158), thickness=2, lineType=cv2.LINE_AA)
    return frame


def test_end_to_end_synthetic_combat_pipeline(monkeypatch: pytest.MonkeyPatch) -> None:
    sim_clock = [500.0]
    monkeypatch.setattr(turn_mod.time, "time", lambda: sim_clock[0])

    _, dict_map, multi_shorts, tags_db = get_public_demo_bundle()
    repo = ShikigamiRepository(tags_db=tags_db, full_to_short_map=dict_map, multi_char_shorts=multi_shorts)

    turn_detector = TurnDetector()
    tracker = StateParser()
    ctx_builder = BattleContextBuilder(repo=repo)
    engine = TacticalEngine(force_rule_only=True)

    img_w, img_h = 1144, 648
    phys_w, phys_h = 1430, 810  # 125% DWM DPI physical client window
    crop = CropOffset(x0=0, y0=0, client_w=phys_w, client_h=phys_h)
    frame = _build_125dpi_logical_combat_frame(turn_detector, img_w, img_h)

    # 1. TurnDetector geometric & HSV pass (0.15s + 2-frame debounce)
    assert turn_detector.is_my_turn(frame, frame_seq=1) is False
    sim_clock[0] = 500.16
    is_my_turn = turn_detector.is_my_turn(frame, frame_seq=2)
    assert is_my_turn is True
    skill_mapping = turn_detector.get_skill_mapping(frame)
    skill_states = turn_detector.detect_available_skills(frame, frame_seq=2)
    assert skill_states == {"s1": True, "s2": False, "s3": True, "s4": True}

    # 2. SpatialTracker 5v5 slot assignment
    my_draft = ["葛", "帝", "骷", "閻", "連"]
    opp_draft = ["玲", "SP桃", "葛", "酒吞", "季"]
    yolo_boxes: list[dict[str, float | int]] = [
        {"cls": 0, "cx": img_w * r, "cy": img_h * 0.30} for r in (0.48, 0.57, 0.66, 0.75, 0.84)
    ] + [
        {"cls": 1, "cx": img_w * r, "cy": img_h * 0.62} for r in (0.130, 0.315, 0.495, 0.665, 0.835)
    ]
    my_status, opp_status = tracker.parse_frame(
        my_draft, opp_draft, yolo_boxes, screen_width=img_w, screen_height=img_h, now=500.45
    )

    # 3. BattleContextBuilder + Rule TacticalEngine decision
    payload = ctx_builder.build_payload(
        my_status=my_status,
        opp_status=opp_status,
        is_my_turn=is_my_turn,
        skill_states=skill_states,
        active_slot="Slot 4",
        active_shiki_name="閻",
    )
    assert payload["chosen_skill"] == "S3"
    assert payload["recommended_target_slot"] == "Slot 1"
    assert payload["recommended_target_name"] == "玲"
    assert payload["target_is_enemy"] is True

    decision = engine.get_tactical_advice(payload, mode="RULE")
    assert isinstance(decision, LLMAdviceResult)
    assert not hasattr(decision, "chosen_skill")
    assert not hasattr(decision, "target_slot")
    assert "閻" in decision.advice and "玲" in decision.advice

    # 4. BattlePresenter main-thread marshaling
    stub_root = _StubRootWindow()
    presenter = BattlePresenter()
    presenter.ai_ui = _StubAdvicePanel()  # type: ignore[assignment]
    presenter.overlay_ui = _StubOverlayPanel()  # type: ignore[assignment]

    presenter.schedule_overlay_frame(
        root_window=stub_root,  # type: ignore[arg-type]
        hwnd=99901,
        my_status=my_status,
        opp_status=opp_status,
        total_alive=10,
        img_w=img_w,
        img_h=img_h,
        is_my_turn=is_my_turn,
        target_slot=payload["recommended_target_slot"],
        target_is_enemy=payload["target_is_enemy"],
        turn_detector=turn_detector,
        skill_states=skill_states,
        skill_mapping=skill_mapping,
        crop=crop,
        is_cancelled_fn=lambda: False,
    )
    presenter.schedule_advice_text(
        root_window=stub_root,  # type: ignore[arg-type]
        text=decision.advice,
        is_cancelled_fn=lambda: False,
    )
    assert presenter.overlay_ui.synced_hwnd == 99901  # type: ignore[attr-defined]
    assert presenter.overlay_ui.skills_called is True  # type: ignore[attr-defined]
    assert presenter.overlay_ui.target_calls == [(False, None), (True, "Slot 1")]  # type: ignore[attr-defined]
    assert "閻" in presenter.ai_ui.last_text  # type: ignore[attr-defined]

    # 5. CoordinateMapper 125% DWM DPI physical projection
    target_img_x, target_img_y = opp_status["Slot 1"]["pos"]
    phys_x, phys_y = project_cropped_to_physical_client(
        target_img_x, target_img_y, img_w, img_h, phys_w, phys_h, crop=crop
    )
    assert abs(phys_x - target_img_x * 1.25) <= 1.0
    assert abs(phys_y - target_img_y * 1.25) <= 1.0

    origin_x, origin_y = 200, 120
    mapper = CoordinateMapper(
        custom_mapper=lambda _h, ix, iy, iw, ih: (
            origin_x + int(round(ix * (phys_w / iw))),
            origin_y + int(round(iy * (phys_h / ih))),
            (origin_x, origin_y, origin_x + phys_w, origin_y + phys_h),
        )
    )
    mapped = mapper.map_image_to_screen(99901, target_img_x, target_img_y, img_w, img_h, crop=crop)
    assert mapped is not None
    sx, sy, bounds = mapped
    assert bounds[0] <= sx <= bounds[2] and bounds[1] <= sy <= bounds[3]


def _paint_golden_avatar(canvas: np.ndarray, x: int, y: int, w: int, h: int, idx: int) -> None:
    tile = np.full((h, w, 3), 24 + idx * 14, dtype=np.uint8)
    if idx == 0:
        cv2.circle(tile, (w // 2, h // 2), min(w, h) // 3, (235, 85, 45), -1)
    elif idx == 1:
        cv2.rectangle(tile, (8, 8), (w - 8, h - 8), (45, 225, 105), 4)
        cv2.circle(tile, (w // 2, h // 2), min(w, h) // 5, (250, 250, 250), -1)
    elif idx == 2:
        pts = np.array([[w // 2, 6], [6, h - 6], [w - 6, h - 6]], dtype=np.int32)
        cv2.fillPoly(tile, [pts], (60, 125, 245))
    elif idx == 3:
        cv2.line(tile, (0, h // 2), (w, h // 2), (255, 220, 40), 6)
        cv2.line(tile, (w // 2, 0), (w // 2, h), (255, 60, 200), 6)
    else:
        for step in range(4, w, 10):
            cv2.line(tile, (step, 0), (step, h), (240, 240, 120), 3)
    canvas[y : y + h, x : x + w] = tile


def test_golden_16_by_9_synthetic_end_to_end_regression(monkeypatch: pytest.MonkeyPatch) -> None:
    """Privacy-free synthetic 16:9 (1280x720) golden E2E regression covering border crop,
    ActionBar portrait match, TurnDetector, StateParser occlusion, TargetSelector, Rule LLM,
    Skill-First AutoBattleExecutor dispatch, and 100%/125% physical DPI projection."""
    sim_clock = [800.0]
    monkeypatch.setattr(turn_mod.time, "time", lambda: sim_clock[0])

    _, dict_map, multi_shorts, tags_db = get_public_demo_bundle()
    repo = ShikigamiRepository(tags_db=tags_db, full_to_short_map=dict_map, multi_char_shorts=multi_shorts)
    td = TurnDetector()
    abd = ActionBarDetector()
    tracker = StateParser()
    builder = BattleContextBuilder(repo=repo)
    engine = TacticalEngine(force_rule_only=True)

    w, h = 1280, 720
    # Synthesize 16:9 draft reveal frame & combat frame (matching Slot 4 '閻' with lit golden S3!)
    draft_raw = np.full((h, w, 3), 24, dtype=np.uint8)
    box_w, box_h = int(w * abd.pw), int(h * abd.ph)
    y_top, gap = int(h * abd.py), int(w * abd.pgap)
    for i in range(5):
        _paint_golden_avatar(draft_raw, int(w * abd.px) + i * gap, y_top, box_w, box_h, i)

    combat_raw = np.full((h, w, 3), (18, 20, 24), dtype=np.uint8)
    _paint_golden_avatar(
        combat_raw, int(w * abd.rx), int(h * abd.ry), int(w * abd.rw), int(h * abd.rh), 1
    )
    for slot_k, lit in (("slot_1", True), ("slot_2", False), ("slot_3", True), ("slot_4", False)):
        rx1, ry1, rx2, ry2 = td.PHYSICAL_SLOTS[slot_k]
        cx = int(round(w * (rx1 + rx2) * 0.5))
        cy = int(round(h * (ry1 + ry2) * 0.5))
        if lit:
            cv2.circle(combat_raw, (cx, cy), 27, (38, 178, 245), -1, cv2.LINE_AA)
            cv2.circle(combat_raw, (cx, cy), 28, (235, 245, 255), 2, cv2.LINE_AA)
        else:
            cv2.circle(combat_raw, (cx, cy), 27, (54, 54, 54), -1, cv2.LINE_AA)
            cv2.circle(combat_raw, (cx, cy), 28, (158, 158, 158), 2, cv2.LINE_AA)

    gray_combat = cv2.cvtColor(combat_raw, cv2.COLOR_BGR2GRAY)
    cropped_combat, _, crop_meta = crop_black_borders(combat_raw, gray_combat, need_gray=False)
    assert cropped_combat.shape[:2] == (h, w)
    assert crop_meta == CropOffset(x0=0, y0=0, client_w=w, client_h=h)

    my_draft = ["葛", "帝", "骷", "閻", "連"]
    opp_draft = ["玲", "SP桃", "葛", "酒吞", "季"]
    assert abd.capture_prep_templates(draft_raw, our_picks=my_draft, lock_on_success=True) is True
    active_slot, active_shiki, act_score = abd.identify_active_turn(cropped_combat)
    assert active_slot == "Slot 4" and active_shiki == "閻" and act_score >= 0.70

    assert td.is_my_turn(cropped_combat, frame_seq=1) is False
    sim_clock[0] = 800.18
    assert td.is_my_turn(cropped_combat, frame_seq=2) is True
    skills = td.detect_available_skills(cropped_combat, frame_seq=2)
    assert skills == {"s1": True, "s2": False, "s3": True, "s4": False}
    mapping = td.get_skill_mapping(cropped_combat, frame_seq=2)
    live_slots = td.get_effective_physical_slots(w, h)
    monkeypatch.undo()

    full_boxes: list[dict[str, float | int]] = [
        {"cls": 0, "cx": w * r, "cy": h * 0.30} for r in (0.48, 0.57, 0.66, 0.75, 0.84)
    ] + [
        {"cls": 1, "cx": w * r, "cy": h * 0.62} for r in (0.130, 0.315, 0.495, 0.665, 0.835)
    ]
    tracker.parse_frame(my_draft, opp_draft, full_boxes, w, h, now=800.20)
    # Next frame occludes Enemy Slot 1 (0.75w) -> affine tracker retains Slot 1 coordinate within tolerance
    occl_boxes = [b for b in full_boxes if not (b["cls"] == 0 and abs(float(b["cx"]) - w * 0.75) < 5.0)]
    my_s, opp_s = tracker.parse_frame(my_draft, opp_draft, occl_boxes, w, h, now=800.40)
    assert opp_s["Slot 1"]["alive"] is True
    assert abs(opp_s["Slot 1"]["pos"][0] - int(w * 0.75)) <= 4

    payload = builder.build_payload(
        my_status=my_s,
        opp_status=opp_s,
        is_my_turn=True,
        skill_states=skills,
        active_slot=active_slot,
        active_shiki_name=active_shiki,
    )
    decision = engine.get_tactical_advice(payload, mode="RULE")
    assert isinstance(decision, LLMAdviceResult)
    assert not hasattr(decision, "chosen_skill")
    assert not hasattr(decision, "target_slot")

    clicks: list[tuple[str, int, int]] = []
    executor = AutoBattleExecutor(
        min_turn_cooldown=0.05,
        retry_cooldown_range=None,
        reaction_delay_range=(0.0, 0.0),
        inter_click_delay_range=(0.0, 0.0),
        target_jitter_px=0.0,
        skill_jitter_px=0.0,
        input_backend=lambda act, x, y: (clicks.append((act, x, y)) or True),
        foreground_checker=lambda _h: True,
        client_to_screen_fn=lambda _h, ix, iy, iw, ih: (ix, iy, (0, 0, iw, ih)),
        key_checker=lambda _vk: False,
        uipi_checker=lambda _h: False,
    )
    ok_exec, _ = executor.execute_turn_action(
        hwnd=777,
        img_w=w,
        img_h=h,
        active_shiki_name=active_shiki,
        chosen_skill=payload["chosen_skill"],
        scope=payload["skill_scope"],
        target_slot=payload["recommended_target_slot"],
        target_name=payload["recommended_target_name"],
        target_is_enemy=payload["target_is_enemy"],
        available_skills=skills,
        skill_mapping=mapping,
        physical_slots=live_slots,
        my_status=my_s,
        opp_status=opp_s,
        crop=crop_meta,
        skip_initial_reaction_sleep=True,
        skills_detail=payload.get("active_shikigami_skills"),
    )
    assert ok_exec is True and len(clicks) == 2
    s3_rx1, s3_ry1, s3_rx2, s3_ry2 = live_slots["slot_3"]
    assert clicks[0] == ("click", int(round(((s3_rx1 + s3_rx2) * 0.5) * w)), int(round(((s3_ry1 + s3_ry2) * 0.5) * h)))
    assert abs(clicks[1][1] - int(round(w * 0.75))) <= 4 and abs(clicks[1][2] - int(round(h * 0.30))) <= 4

    px_125, py_125 = project_cropped_to_physical_client(
        clicks[1][1], clicks[1][2], w, h, 1600, 900, crop=CropOffset(0, 0, 1600, 900)
    )
    assert abs(px_125 - clicks[1][1] * 1.25) <= 1.0 and abs(py_125 - clicks[1][2] * 1.25) <= 1.0
