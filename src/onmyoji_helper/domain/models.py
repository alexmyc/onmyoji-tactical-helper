"""Core domain models, enumerations, and value objects for Onmyoji Tactical Helper.

This module is strictly pure Python (zero Win32 or Tkinter dependencies), enabling
deterministic offline unit testing across vision, decision, and automation layers.
"""

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np

UNKNOWN_SHIKIGAMI: str = "未知"
ONMYOJI_SLOT: str = "Onmyoji"
DEFAULT_ONMYOJI_NAME: str = "陰陽師"


class OperatingMode(StrEnum):
    """Tri-state operational mode governing AI reasoning, HUD overlays, and auto-clicking."""

    GREEN = "green"    # Draft assistant only (0 VRAM)
    YELLOW = "yellow"  # Draft + Tactical AI advice panel only (No HUD overlay, no auto-click)
    RED = "red"        # Full Auto-Battle execution + HUD + AI advice + F12/ESC emergency brake


class AutoModeState(StrEnum):
    """Detected state of the bottom-left Manual/Auto combat toggle button."""

    MANUAL = "manual"
    AUTO = "auto"
    HIDDEN = "hidden"


@dataclass(frozen=True)
class AutoModeDetection:
    """Result of scanning the bottom-left Manual/Auto toggle and bottom-right Auto skill bar."""

    state: AutoModeState
    button_center_norm: tuple[float, float] | None = None
    button_center_px: tuple[int, int] | None = None
    has_auto_bar: bool = False
    confidence: float = 0.0


@dataclass(frozen=True)
class OnmyojiSpatialEstimate:
    """Estimated or directly detected center-back arena coordinates for both Onmyoji leaders."""

    ally_pos: tuple[int, int] | None = None
    opp_pos: tuple[int, int] | None = None
    ally_source: str = "none"
    opp_source: str = "none"


@dataclass(frozen=True)
class OnmyojiSkillProfile:
    """Skin-proof tactical profile derived from built-in skill badges above S1/S2/S3."""

    inferred_onmyoji: str = DEFAULT_ONMYOJI_NAME
    badges: dict[str, str] = field(default_factory=dict)
    suggested_skill: str = "S1"
    skill_details: dict[str, dict[str, object]] = field(default_factory=dict)


class DraftPhase(StrEnum):
    """Finite-state machine phases for the Ban/Pick drafting lifecycle."""

    SLEEP = "sleep"
    BAN_WAITING = "ban_waiting"
    ACTIVE_DRAFT = "active_draft"
    IN_BATTLE = "in_battle"


@dataclass(frozen=True)
class CropOffset:
    """Represents black-border crop offsets relative to the raw window client area.

    Attributes:
        x0: Left black-pillar crop offset in client pixels.
        y0: Top black-letterbox crop offset in client pixels.
        client_w: Full uncropped client width in physical pixels.
        client_h: Full uncropped client height in physical pixels.
    """

    x0: int = 0
    y0: int = 0
    client_w: int = 0
    client_h: int = 0


@dataclass
class CaptureFrame:
    """Container for a captured game window frame and its exact physical crop geometry."""

    bgr: np.ndarray
    gray: np.ndarray | None = None
    hwnd: int = 0
    window_title: str = ""
    crop: CropOffset = field(default_factory=CropOffset)
    occluded: bool = False

    @property
    def width(self) -> int:
        """Cropped frame width in pixels."""
        return int(self.bgr.shape[1]) if self.bgr is not None and self.bgr.ndim >= 2 else 0

    @property
    def height(self) -> int:
        """Cropped frame height in pixels."""
        return int(self.bgr.shape[0]) if self.bgr is not None and self.bgr.ndim >= 2 else 0


@dataclass
class DraftSnapshot:
    """Immutable-style snapshot of current Ban/Pick draft state emitted by DraftStateMachine."""

    phase: DraftPhase = DraftPhase.SLEEP
    opp_ban: str | None = None
    opp_draft: list[str] = field(default_factory=list)
    my_draft: list[str] = field(default_factory=list)
    just_completed_five_picks: bool = False
    should_reset_battle: bool = False
    status_hint: str = ""


@dataclass(frozen=True)
class TargetDecision:
    """Structured output produced by TargetSelector for a single battle frame."""

    target_slot: str | None
    target_name: str
    target_role: str
    chosen_skill: str
    scope: str
    target_is_enemy: bool


@dataclass(frozen=True)
class DeterministicActionPlan:
    """Deterministic skill and target resolution produced strictly by domain rules."""

    payload: dict[str, Any]
    skill_states: dict[str, bool]
    turn_key: tuple[bool, str | None]
    active_shiki: str
    chosen_skill: str
    skill_scope: str
    rec_slot: str | None
    rec_name: str
    target_is_enemy: bool


@dataclass(frozen=True)
class LLMAdviceResult:
    """Natural-language tactical commentary only; omits execution skill/target fields."""

    advice: str
    mode: str = ""
    is_fallback: bool = False


@dataclass(frozen=True)
class VirtualActionRecord:
    """Recorded Virtual Red Mode action preview emitted when physical input is blocked."""

    timestamp: float
    actor_name: str
    active_slot: str | None
    chosen_skill: str
    skill_scope: str
    target_slot: str | None
    target_name: str
    target_is_enemy: bool
    skill_img_pos: tuple[float, float]
    target_img_pos: tuple[float, float] | None
    rule_reason: str
    latency_ms: float
    physical_clicks: int = 0


@dataclass(frozen=True)
class PipelineTelemetrySnapshot:
    """Lightweight runtime engineering telemetry surfaced in the Evaluation Sandbox UI."""

    mode: str
    frame_ms: float
    vision_backend: str
    decision_isolation: str = "Deterministic Rule Plan != Advisory Text"
    guardrails: str = "Zero-Log | No Credentials | Virtual Input"
    target_window: str = ""
    is_my_turn: bool = False
    virtual_clicks: int = 0
    physical_clicks: int = 0


SlotStatusMap = dict[str, dict[str, object]]
SkillAvailabilityMap = dict[str, bool]
SkillSlotMapping = dict[str, str | None]
NormalizedRect = tuple[float, float, float, float]
