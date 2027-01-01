# Onmyoji Tactical Helper — Desktop Computer Vision & Decision-Support Tool

*A Windows desktop computer-vision and decision-support tool for turn-based PvP battles that tracks unit positions, reads draft picks, recommends tactical moves in real time, and, in local live builds, can optionally dispatch input actions. It never reads or modifies game memory—operating solely on screen pixels via local object detection, OCR, symbolic counter-pick trees, and optional local LLM commentary.*

[![CI](https://github.com/alexmyc/onmyoji-tactical-helper/actions/workflows/ci.yml/badge.svg)](https://github.com/alexmyc/onmyoji-tactical-helper/actions/workflows/ci.yml)
[![Release v2.2.0](https://img.shields.io/badge/Release-v2.2.0-2EA043?logo=github)](https://github.com/alexmyc/onmyoji-tactical-helper/releases/tag/v2.2.0)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)
[![YOLOv8n](https://img.shields.io/badge/Vision-YOLOv8n%20%2B%202D%20Affine-00B4D8)](docs/model_artifacts/)
[![Gemma-4 GGUF](https://img.shields.io/badge/Edge%20LLM-Gemma--4%20GGUF-FF6F00)](https://github.com/abetlen/llama-cpp-python)
[![RapidOCR](https://img.shields.io/badge/OCR-RapidOCR-2ECC71)](https://github.com/RapidAI/RapidOCR)
[![Tests & Coverage](https://img.shields.io/badge/Tests-133%20Passing%20(84.00%25%20Scoped%20Core%20Cov)-brightgreen)](pyproject.toml)
[![ISO Practices](https://img.shields.io/badge/Governance-Self--Mapped%20ISO%20Practices-0A66C2)](docs/ARCHITECTURE.md#8-engineering-standards-alignment--multi-tier-test-governance)

> **30-Second Interactive Browser Demo (For HR & Recruiters — No Install):** [**Launch Live Engineering Replay in Chrome →**](https://alexmyc.github.io/onmyoji-tactical-helper/) *(Recorded telemetry · Zero downloads · Zero OS input)*

---

## Overview

**Onmyoji Tactical Helper (`v2.2.0`)** is a **personal Windows desktop computer-vision and decision-support systems project** built to address real-time perceptual automation edge cases—combining `YOLOv8n` 2D-affine spatial tracking, non-destructive 6th-unit Onmyoji add-ons, CPU `RapidOCR`, symbolic XMind counter-pick trees, optional local quantized Gemma-4 LLM commentary, mixed-DPI Win32 compositing, and user-space input automation alongside a live client or recorded YouTube browser window, with zero external LLM API calls, `BELOW_NORMAL` background process priority, and strict dual-track isolation blocking all physical OS clicks in the public sandbox.

| Engineering Dimension | Implementation & Measured Baseline (Host- & Sample-Scoped) |
| :--- | :--- |
| **3-Tier, 7-Package Modular Architecture** | **7 packages organized across 3 dependency tiers (with composition-time lazy factory wiring in the evaluation sandbox UI)**—`domain/` & `infra/` guarded via AST tests against upward imports across `37` packaged modules (`45` Mypy-verified source files), `TacticalEngineProtocol` constructor DI, and `37/37` Cython `.pyd` Source Code Hardening binaries |
| **Deterministic Action Isolation vs. Advisory LLM** | Type-enforced isolation: `TargetSelector` + `ShikigamiRepository` exclusively populate `DeterministicActionPlan` (slots & skills), while optional local Gemma-4 emits commentary-only `LLMAdviceResult` (`chosen_skill` / `target_slot` structurally omitted) |
| **State-Gated Watchdogs & Cutscene Immunity** | `COMBAT_CONFIRM_FRAMES = 2` pre-battle confirmation lock prevents premature resets during Onmyoji selection; `AutoModeState.HIDDEN` freezes short wipe timers during transformations/cutscenes while preserving advice (`preserve_advice_on_empty`); Overlay followable-unit wipe resets in `2.0s` (visible controls), `<= 1.5s` via `detect_settlement_screen_banner()` (`>= 0.45` conf), or `4.8s` portrait-flicker-immune `HIDDEN` fallback; `10.0s` single-per-turn bypass cooldown (`0.85s` click debounce) |
| **Non-Blocking Entry & Double-Epoch Reclamation** | `ensure_battle_ready()` launches `LLMAsyncLoader` without stalling HUD/rule startup (`2.78 ms` readiness alongside a `1.5s` simulated GGUF load); `_lifecycle_epoch` double-checks before factory & mount cancel stale loads cleanly; post-join **`Llama.close()` + CUDA purge + Win32 working-set trim** reclaim **`2,746.7–2,747.5 MB`** private commit (`scripts/run_benchmarks.py`) and **`2,756.34 MB` RSS reclaimed (peak `2,895.36 MB`**, `+0.30 MB` drift across `9/9` stress unloads) |
| **1:1 Mixed-DPI & Negative-Origin Geometry** | Shared `GetClientRect + ClientToScreen` / `project_cropped_to_physical_client()` inverse projection across `100%–200%` DPI, `16:10` letterboxes, symmetric-only `crop_black_borders()`, negative secondary monitor origins (`x < 0`), `0 px²` `AITacticalUI` exterior docking, and `HWND_TOPMOST` `BattleOverlayUI` self-healing |
| **5v5 Vision + Weightless Sandbox & Bypass** | Custom `YOLOv8n` (**`99.5%` `mAP@50` on a 20-box validation split**, Epoch 98 checkpoint metric) + `StateParser` (`0.250 ms` synthetic P50 / `0.36 ms` recorded P50) + `onmyoji_spatial_addon.py` (`0.05 ms` recorded P50); weightless `detect_weightless_combat_boxes()` + Virtual Red Mode (`0` physical clicks) + `WindowFromPoint` browser occlusion guard in `eval-sandbox`; **`18/18`** clean recorded `AutoModeButtonDetector` frames + **`13/13`** Onmyoji matrix |
| **Zero-Log Isolation & Cross-Platform QA** | Frozen `.exe` enforces **Zero-Log by default**; packaged `.env` restricted to a 12-key allowlist (`PACKAGED_DOTENV_ALLOWED_KEYS`, zero credentials in `eval-sandbox`); **`133/133` passing tests** across `14` test modules (**`84.00%` scoped core coverage** across `4,574` statements, **`72.24%` unfiltered full-repository coverage across all `9,350` statements**; `133 passed / 84.06%` simulated `windows-latest` CI; `102 passed / 10 skipped` at `82.90%` in stub-free Headless Linux simulation; GUI, Win32, and LLM loaders omitted from the CI core gate per [pyproject.toml](pyproject.toml)) |

### 60-Second HR Live Evaluation Guide (YouTube Video / No Game Client Required)

Hiring managers and technical reviewers can evaluate the full pipeline on any public *Onmyoji* PvP video on YouTube without installing the game client, GPU weights, or credentials:

1. **Launch Portable Sandbox**: Download [**`OnmyojiHelper_EvalSandbox_Win64.zip`**](https://github.com/alexmyc/onmyoji-tactical-helper/releases/latest/download/OnmyojiHelper_EvalSandbox_Win64.zip) (`133.85 MB` / `140,348,064 bytes`, [SHA-256 checksum](https://github.com/alexmyc/onmyoji-tactical-helper/releases/latest/download/OnmyojiHelper_EvalSandbox_Win64.zip.sha256)), unzip, and double-click **`OnmyojiHelper.exe`** (`0` `.env`, `0` UAC prompt, `Zero-Log by default`, bundled CPU `RapidOCR` + `PIL.ImageGrab`). *(Because this binary is an unsigned open-source build without a commercial Authenticode certificate, Windows Defender SmartScreen may display an initial warning prompt on first launch—verify the `.sha256` checksum above first, then click **More info -> Run anyway**. Or run cross-platform from source via `pip install numpy opencv-python && python run_app.py --demo`.)*
2. **Choose Input Source**: Leave **Built-in Offline Scenarios** selected to step through Ban/Pick counter-chains and 5v5 turns with zero external windows, **or** open any 16:9 *Onmyoji* PvP YouTube video in Chrome/Edge, click **Live Window Capture (YouTube / Video)**, pick the browser window (or use **Pick Foreground (3s)**), and click **Start Live Capture** (`crop_video_viewport` trims browser headers, watch-page sidebars, and margins automatically while leaving fullscreen 1:1; if another window covers the browser during desktop fallback, capture pauses safely and reports `Target browser window occluded — bring YouTube window to front`).
3. **Test All Three Modes Safely (`0` Physical Clicks Guaranteed)**:
   - **Green Mode**: Runs live Ban/Pick CPU `RapidOCR` and XMind counter-pick recommendations (`0` HUD overlay, `0` clicks).
   - **Yellow Mode**: Engages weightless OpenCV geometric unit detection (`detect_weightless_combat_boxes`, no `best.pt` required) + turn/skill detection + `AITacticalUI` (`0` HUD overlay, `0` clicks).
   - **Virtual Red Mode**: Displays the click-through spatial HUD with cyan/red **Virtual Click Reticles** and skill-to-target vector (`SANDBOX DRY-RUN | VIRTUAL RED MODE | 0 PHYSICAL CLICKS`), logging every rule decision (`SANDBOX DRY-RUN: Physical Click Blocked`) while hard-blocking all OS `SendInput` mouse events (`physical_clicks == 0`).
4. **Inspect the Pipeline Telemetry Strip**: Live readout of active Mode, per-frame latency (`ms`), active Vision backend (`YOLOv8n` vs. `Weightless Geometric/CV` / `RapidOCR`), structural isolation (`Deterministic Rule Plan != Advisory Text`), and active guardrails (`Zero-Log | No Credentials | Virtual Input`).

---

## Interface & Overlay Screenshots

### 1. Yellow Mode — Distraction-Free AI Tactical Advisor Panel (0 HUD Overlay, 0 Clicks)
![Yellow Mode Passive Tactical Advisor Panel](docs/image/ai_tactical.png)
*Yellow Mode (`WS_EX_NOACTIVATE` floating AI panel ONLY — zero in-game HUD overlay and zero mouse/keyboard injection): bridges locked Ban/Pick draft context with real-time action-bar portrait matching and turn detection, guiding ally `[Slot 4]` (`SP Enma`) to cast `[S3]` single-target morph/silence onto priority enemy `[Slot 1]` (`Hatsune Miku`). Switching from Red to Yellow immediately tears down the HUD overlay while preserving this panel.*

### 2. Red Mode Spatial HUD Telemetry — 5v5 Unit Tracking & Skill Bar Geometry (`125% DWM DPI`)
![Live 5v5 Spatial Tracking and HUD Overlay](docs/image/main_demo.png)
*Red Mode full spatial HUD telemetry (`1920x1200 @ 125% DWM DPI`, enabled exclusively in Red Mode): click-through `WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE` rendering of custom `YOLOv8n` + 2D partial-affine tracking rings (cyan ally `[Slot 1..4]`, red enemy `[Slot 2..5]`, gold primary target crosshair), radial-bezel-verified `Skill Bar` button boxes (`S1..S4`), post-draft `MainWindow` (top-right), and floating `AI Tactical Advisor` (bottom-right).*

---

## Key Engineering Highlights (`v2.2.0`)

- **State-Gated Hysteresis Watchdogs, Cutscene Immunity & Fast Settlement (`app/battle_coordinator.py`, `vision/draft_ocr_scanner.py`, `decision/draft_fsm.py`, `app/bootstrap.py`)**
  - **Pre-Battle Confirmation Latch (`COMBAT_CONFIRM_FRAMES = 2`)**: Suppresses match-end termination until both opposing sides register and hold followable combat targets (`raw >= 1` and tracked alive `>= 1`) for 2 consecutive frames (or immediately on an active `is_my_turn` frame), preventing premature wipes during 0-target Onmyoji selection screens, paired with a `25.0s` post-5-pick `DraftFSM` preemption guard (`POST_FIVE_PICK_BAN_GUARD_SEC = 25.0`).
  - **Transformation & Cutscene Immunity (`AutoModeState.HIDDEN`)**: Freezes short `2.0s` visible-control wipe timers whenever bottom-left controls disappear (`HIDDEN`) or `is_my_turn == True`, retains existing tactical commentary across transient empty detections (`preserve_advice_on_empty`), vetoes combat OCR preemption whenever controls remain visible (`combat_control_visible`), requires high-confidence draft preemption tokens (`>= 0.72`) and top-strip marquee filtering, and suppresses single-box settlement portrait flickers unless `>= 2` followable units per side return simultaneously.
  - **Dual-Path Fast Match Settlement**: Treats zero followable Overlay units (`raw == 0` or `tracked_alive == 0` on one or both camps under visible `MANUAL`/`AUTO` controls) as a **`2.0s`** termination trigger; under `AutoModeState.HIDDEN`, `detect_settlement_screen_banner()` probes every `0.45s` (`>= 0.45` confidence) across bottom-strip unambiguous phrases and center result banners to terminate within **`<= 1.5s`**, backed by a **`4.8s`** anti-flicker `HIDDEN` timeout and `wait_for_match_end_or_timeout()` zero-lag UI wakeup.

- **Dual-Source YouTube HR Evaluation Sandbox, Occlusion Guard & Virtual Red Mode (`ui/demo_sandbox.py`, `automation/battle_executor.py`, `infra/capture_engine.py`, `vision/onmyoji_spatial_addon.py`)**
  - Strictly isolated to `eval-sandbox` (`sandbox_mode=True` / `sandbox_virtual_mode=True`, both defaulting to `False` on live builds): attaches to any desktop browser/video window (`CaptureEngine.list_capturable_windows`, 3-second foreground picker, DWM `PrintWindow` / `ImageGrab` fallback guarded by Win32 `WindowFromPoint` 5-point occlusion detection emitting `Target browser window occluded — bring YouTube window to front`, and `crop_video_viewport` handling Light-Mode, Theater-Mode, and Dark-Mode YouTube watch layouts cleanly).
  - Guarded optional platform imports (`except (ImportError, NotImplementedError, OSError)`) keep `pygetwindow` and `pywin32` clean on native Headless Linux without custom stubs (`102 passed / 10 skipped`, `82.90%` coverage).
  - When `best.pt` is absent in `eval-sandbox`, `AITacticalManager` falls back seamlessly to `detect_weightless_combat_boxes()` (OpenCV HP-bar + edge-saliency 5v5 anchor refinement) while bundled CPU-only `RapidOCR` runs live Ban/Pick & badge OCR (with graceful `ImportError` degradation on minimal installs).
  - **Virtual Red Mode (`0` OS Physical Clicks)**: `_humanized_click()` and `click_normalized_point()` hard-block `SendInput`; `BattleOverlayUI.draw_virtual_click_plan()` renders cyan/red virtual skill-and-target click reticles plus `SANDBOX DRY-RUN | VIRTUAL RED MODE | 0 PHYSICAL CLICKS`, `AITacticalUI` displays `[Virtual Execution Log]` with `SANDBOX DRY-RUN: Physical Click Blocked`, and the **Pipeline Telemetry Strip** tracks mode, frame latency, active vision backend, and guardrail status.

- **Non-Destructive 6th-Unit Spatial Add-On & Extended Cold-Start Alignment (`vision/onmyoji_spatial_addon.py`, `vision/spatial_tracker.py`)**
  - Preserves core 5-unit matching math (`O(5·K)` order-preserving DP, RANSAC 2D affine, EMA) inside `StateParser` while wrapping `parse_frame()` externally in `AITacticalManager`, adding only a bounded horizontal alignment fallback on cold-start partial frames (`2–4` detected units before 5-unit lock).
  - Runs a 3-stage geometric separator (`separate_backrow_onmyoji_boxes`) using center-column vertical stacking, chord residual curvature when front `Slot 2` is occluded, and locked `Slot 2` depth references to filter occasional back-row Onmyoji detections before `StateParser` processes the 5v5 slots (`0.05 ms` recorded P50, stripping `7` back-row detections in Match 1 of the recorded stream test while retaining `5/5` opponent tracking with grace bridging).
  - Records `ally_pos` and `opp_pos` directly from the tracked 5v5 U-arc coordinates (`estimate_onmyoji_positions`) so enemy back-row protagonists are kept out of targetable slots.

- **Appearance-Agnostic 6th-Unit Identification & Cached Skill-Badge OCR (`vision/action_bar_detector.py`, `vision/onmyoji_skill_badge.py`)**
  - Combines inner-circle (`0.72R`) + HSV histogram comparison with a 3-skill gate and 2-frame consecutive non-match streak to learn the active protagonist portrait dynamically (`ONMYOJI_SLOT`) without hard-coding cosmetic skins (note that unusually low-contrast portraits or visually similar avatars can still reduce match separation).
  - On the protagonist's first turn per match, performs a single horizontal-strip `RapidOCR` scan directly above `S1/S2/S3` to read native 2-character skill category badges (*Turn Boost, Shield, Defense, Mitigation, Push, Control, Buff, Protect, Revive, Heal, Debuff, Summon, Damage, Dispel*), mapping **Seimei, Kagura, Minamoto no Yorimitsu, Hiromasa, Yao Bikuni, and Fujiwara no Michinaga**—including custom `S2/S3` swaps—while enforcing camp-safe ally/enemy targeting and caching the profile for the match (`13/13` matrix cases, falling back to enemy `S1` when low-contrast badges are unreadable).

- **Red Mode `Manual -> Auto -> Manual` Stall Recovery, Oscillation Latch & Execution Guards (`vision/auto_mode_detector.py`, `automation/battle_executor.py`, `decision/llm_engine.py`)**
  - Reduces stalled Red Mode turns caused by transient camera or VFX hiccups: at `BYPASS_TRIGGER_ATTEMPTS = 3`, `AutoModeButtonDetector` inspects the bottom-left toggle region (`0.00..0.18W, 0.78..0.995H`) cross-checked against the bottom-right 6-portrait auto-skill bar (`0.50..0.995W, 0.925..0.998H`)—matching **`18/18`** clean offline recorded 1080p frames (`13` multi-theme samples at `106.94 ms` warm P50 + `5` 1080p60 frames at `52.1–54.9 ms` warm). When external UI/chat overlays obscure the bottom-left corner, the detector safely returns `HIDDEN` (`0` false `AUTO` triggers) rather than mis-clicking.
  - A non-blocking `IDLE -> TRIGGERING -> WAITING_ADVANCE -> RESTORING` state machine toggles built-in Auto (`0.85s–2.60s` dwell until action-bar portrait advance `< 0.72`, cutscene transition, or timeout), enforces single-per-turn latching (`MAX_BYPASS_PER_TURN = 1`, `BYPASS_POST_RESTORE_COOLDOWN_SEC = 10.0`, `BYPASS_CLICK_COOLDOWN_SEC = 0.85`) to prevent toggle oscillation, handles immediate `TRIGGERING -> HIDDEN` cutscene handoffs into `RESTORING`, retains a **`12.0s` `pending_auto_restore`** latch across prolonged `HIDDEN` animations (`MAX_CONSECUTIVE_BYPASSES = 2`), warns the user to restore manual control if interrupted by `F12` or mode switches, aborts single-target calls before clicking any skill icon when `target_mapped is None`, and separates LLM text (`LLMAdviceResult`) from click plans (`DeterministicActionPlan`).

- **Cold-Start Warmup, Strict Draft Interlocking & Non-Blocking Battle Entry (`app/bootstrap.py`, `app/battle_coordinator.py`, `infra/model_lifecycle.py`, `decision/draft_fsm.py`)**
  - Pre-warms `RapidOCR` during startup idle time (`861.79 ms` once on the test host), triggers concurrent `YOLOv8n` (`imgsz=640`) + asynchronous `Gemma-4` (`LLMAsyncLoader`) background warmup once Ban/Pick begins (`prewarm_if_armed` for both Yellow and Red while preserving zero eager GGUF load in the idle lobby), and decouples battle entry (`ensure_battle_ready`) so HUD/rule decisions appear without blocking on GGUF initialization (`2.78 ms` readiness alongside a `1.5s` simulated LLM load).
  - Enforces strict opponent-confirmed interlocking in `DraftStateMachine` (`len(my_draft) <= len(opp_draft)`) so ally Pick slots remain swappable during countdown until opponent confirmation, plus column-aware clipped-substring deduplication past `3.5s`, stutter Pick-3 catch-up across simultaneous right-to-left reveals, DBNet thresholds (`det_thresh=0.14`, `text_score=0.25`, `use_cls=False`) with 4-zone dark rescue, `25s` Post-5-Pick Extra-Ban scanning, and mirror-legal exclusion masks (`U_my = banned | my_picks`, `U_opp = banned | opp_picks`).

- **Zero-Overlap Multi-Monitor Docking, Mixed-DPI Projection & `S1` Stabilization (`ui/tactical_panel.py`, `ui/hud_overlay.py`, `infra/capture_engine.py`, `vision/turn_detector.py`)**
  - Uses `GetClientRect + ClientToScreen` and `project_cropped_to_physical_client()` across `100%–200%` DPI, secondary negative monitor coordinates (`x < 0`), `16:10` letterboxes, and symmetric-only `crop_black_borders()`, docking `AITacticalUI` strictly outside game client bounds (`intersection == 0 px²` verified across 16+ geometry scenarios and live Monitor 1/2 runs) and automatically hiding in Red Mode when borderless fullscreen leaves no safe exterior margin.
  - Re-applies `WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST` and Z-order (`is_window_above`) on `BattleOverlayUI` across foreground focus changes and `withdraw()/deiconify()` cycles, tightens Pathway-2 extrapolated `slot_1` closed-bezel verification (`hit >= 0.625, min_q >= 0.50, med_rad >= 62.0`) to suppress faint 3-skill background hallucinations, and applies a `±4px` position / `±3px` radius deadzone + EMA lock alongside off-turn skill-bar hiding.

- **Explicit Local LLM Memory Cleanup & Dual Packaging Profiles**
  - `ModelLifecycleManager` consumes `TacticalEngineProtocol` via constructor DI (`bootstrap.py` / `battle_coordinator.py`) with `llm_lock`-guarded state reads, double generation-epoch validation (`_lifecycle_epoch`) before `engine_factory()` and before mounting `tactical_engine` so `unload_all()` cancels in-flight async GGUF loads cleanly without blocking, exception-captured `engine.release()` logging (`last_release_error`), and post-join cleanup calling **`Llama.close()`**, double `gc.collect()`, `torch.cuda.empty_cache()` + `ipc_collect()`, and Win32 `SetProcessWorkingSetSize(-1, -1)`—freeing **`2,746.7–2,747.5 MB`** private commit in `scripts/run_benchmarks.py` (**`2,756.34 MB` RSS reclaimed (peak `2,895.36 MB`)**, **`+0.30 MB` drift across 9 unloads on the test host**).
  - Applies **BELOW_NORMAL** process priority, **Zero-Log by default** frozen runtime policy (`sys.frozen == True`, opt-in via `ONMYOJI_ENABLE_FILE_LOG=1`), `_overlay_generation`-isolated HUD callbacks, a **`50 ms` polling loop (`stop_event.wait(0.05)`)** for `F12`/`ESC` emergency stop (with OS-scheduled asynchronous `MainThread` HUD teardown), a 12-key `.env` packaging allowlist (`PACKAGED_DOTENV_ALLOWED_KEYS`) on `hardened-full`, and credential-free Cython 3.3 `.pyd` **Source Code Hardening** (`37/37` modules, not cryptographic encryption) with automatic `.sha256` verification on `eval-sandbox`.

---

## System Architecture

The codebase uses **7 packages organized across 3 dependency tiers (with composition-time lazy factory wiring in the evaluation sandbox UI)** (`app / ui` -> `decision / vision / automation` -> `domain / infra`), separating pure matching logic, symbolic counter-trees, finite-state machines, and spatial trackers from Win32 and Tkinter APIs for deterministic cross-platform testing.

```mermaid
flowchart TB
    subgraph Host["Windows 10/11 Host (Per-Monitor DPI v2 · BELOW_NORMAL Priority)"]
        Game["Target Application Window (DWM Surface + GA_ROOT Handle)"]
    end

    subgraph Infra["infra/ — OS, Capture, Dual-Track Sync & RAM/VRAM Lifecycle"]
        Env["EnvLoader\n(.env Private Track vs. Zero-Config Sandbox)"]
        Cap["CaptureEngine\n(GDI BitBlt + Dynamic Border Crop)"]
        Sync["SheetsSyncStore\n(Vectorized NumPy XOR Cache / Sandbox Fallback)"]
        Models["ModelLifecycleManager\n(Protocol DI · Epoch-Guarded YOLOv8n + Llama.close)"]
        Log["LoggerSetup\n(Zero-Log by Default / Opt-In & Dev Rotating Log)"]
        Win32["Win32Input · Win32Window · Win32Privilege"]
    end

    subgraph Vision["vision/ — Multimodal Perception + Non-Destructive Add-Ons"]
        OCR["DraftOcrScanner\n(4-Zone Dark Rescue + Warmup + Stutter Vote)"]
        Addon["OnmyojiSpatialAddon\n(Back-Row Strip + U-Arc Protagonist Est.)"]
        Tracker["StateParser\n(Untouched RANSAC 2D Affine + O(5*K) DP + EMA)"]
        TurnDet["TurnDetector & OnmyojiSkillBadgeDetector\n(CLAHE Hough + Radial Slot 1 + 2-Char Badge OCR)"]
        ActBar["ActionBarDetector & AutoModeButtonDetector\n(0.72R 6th-Unit Learning + Manual/Auto Toggle OCR)"]
    end

    subgraph Decision["decision/ & domain/ — Symbolic & Neural Reasoning"]
        Repo["ShikigamiRepository & DraftMatcher\n(Trad/Simp Canon · Edit-1 Rescue · LRU Cache)"]
        FSM["DraftStateMachine\n(Strict Ban Gate · Stutter Pick-3 Catch-Up · 1..5 Picks)"]
        Tree["XMind DraftEngine\n(Ordered Backbone + Viability Decay + Mirror Alert)"]
        Select["TargetSelector & BattleContextBuilder\n(Produces DeterministicActionPlan)"]
        LLM["TacticalEngine\n(Gemma-4 GPU / 0-VRAM Rule -> LLMAdviceResult Only)"]
    end

    subgraph AutoUI["automation/ & ui/ — Mode-Gated HUD & Anti-Stall Guardrails"]
        Mapper["CoordinateMapper\n(DWM DPI + Letterbox Physical Projection)"]
        Safety["SafetyGuard\n(50 ms F12/ESC Poll + Pending-Restore + 5-Retry Brake)"]
        Exec["AutoBattleExecutor\n(Pre-Click Target Guard + Skill-First Dispatch + Auto-Bypass)"]
        HUD["MainWindow · AITacticalUI (Yellow/Red) · BattleOverlayUI (_overlay_generation · Red Only)"]
    end

    Env --> Sync
    Game --> Cap
    Repo -.->|known_ocr_tokens| OCR
    Cap -->|Draft Frames| OCR --> FSM --> Tree --> HUD
    Sync --> Repo & Tree
    Cap -->|5v5 Combat Frames| Addon --> Tracker
    Cap -->|Combat / Turn / Toggle ROIs| TurnDet & ActBar
    Models --> Tracker & LLM
    Log -.-> Models
    Repo --> Select
    Tracker & TurnDet & ActBar --> Select
    Select --> LLM --> HUD
    Select --> Exec
    ActBar -.->|Stall Bypass State| Exec
    Mapper & Safety --> Exec --> Win32 --> Game
    Mapper --> HUD
```

> Detailed mathematical formulations, non-destructive add-on geometry invariants, 6th-unit ActionBar/Badge resolution, Red Mode anti-stall state transitions, DWM mixed-DPI projection, and epoch-guarded LLM lifecycle controls are documented in the [System Architecture Guide](docs/ARCHITECTURE.md).

---

## Archived `YOLOv8n` Training Artifacts & Benchmarks

### 1. Detection, Tracking & Perception Measurements (Sample-Scoped)
Ultralytics training configuration ([args.yaml](docs/model_artifacts/args.yaml)), per-epoch metrics ([results.csv](docs/model_artifacts/results.csv)), label distribution ([labels.jpg](docs/model_artifacts/labels.jpg)), PR/F1 curves ([BoxPR_curve.png](docs/model_artifacts/BoxPR_curve.png), [BoxF1_curve.png](docs/model_artifacts/BoxF1_curve.png)), and confusion matrices ([confusion_matrix.png](docs/model_artifacts/confusion_matrix.png), [confusion_matrix_normalized.png](docs/model_artifacts/confusion_matrix_normalized.png)) are archived in [`docs/model_artifacts/`](docs/model_artifacts/) (binary `.pt` weights and raw screenshots remain git-ignored).

- **Small-Dataset & Validation Split Disclosure**: Isometric 5v5 dataset comprising **16 training scenes (`121` annotated boxes: `62 enemy`, `59 ally`; `batch=4`, `imgsz=640`)** and a **20-box validation split (`10 enemy`, `10 ally`, also used to select `best.pt`)**. Transfer-trained from `yolov8n.pt` for `150 epochs` (`110.1s` on CUDA) with `randaugment`, `mosaic=1.0`, `erasing=0.4`, HSV jitter, scale/translation jitter, and horizontal flip. **Because the validation split contains only 20 boxes and doubled for checkpoint selection, `99.5% mAP@50` reflects small-set validation fit—not generalized accuracy across unseen cosmetic skins, resolutions, or heavy VFX**:
  - **Epoch 98 Validation Peak (`best.pt`)**: **`mAP@50`: `99.5%`** · **`Precision`: `89.0%`** · **`Recall`: `93.5%`** · **`mAP@50-95`: `60.1%`**
  - **Epoch 150 Final (`last.pt`)**: **`mAP@50`: `94.4%`** · **`Precision`: `95.9%`** · **`Recall`: `87.4%`** · **`mAP@50-95`: `52.2%`**

![YOLOv8n 150-Epoch Training and Validation Curves](docs/model_artifacts/results.png)

| Perception / Reasoning Module | Observed Metric (Sample-Scoped) | Scope & Design Qualification |
| :--- | :---: | :--- |
| **`YOLOv8n` 5v5 Unit Detector (`best.pt` / `last.pt`)** | **Ep.98 Val `mAP@50`: `99.5%` (`mAP@50-95`: `60.1%`)** · **Ep.150 `mAP@50`: `94.4%`** | Small 20-box validation split in [results.csv](docs/model_artifacts/results.csv); bounding-box variance under skins/VFX is smoothed downstream by velocity-adaptive EMA + RANSAC anchors |
| **5v5 Tracker + Spatial Add-On** | **`100.0%` opp `5/5`-or-grace retention** (`105` offline recorded frames) · `100%` synthetic | Preserved 5-unit `StateParser` core + cold-start alignment (`0.36 ms` recorded P50) + `onmyoji_spatial_addon.py` (`0.05 ms` recorded P50, `7` back-row strips in recorded Match 1) |
| **6th-Unit Onmyoji & Skill-Badge Resolver** | **`13/13` protagonist matrix (`S2/S3` swaps + `S1` fallback)** | Tested on synthetic matrix + recorded frames for Michinaga (`S3 -> Enemy Slot 2`), Kagura (`S3 -> Ally Slot 2`), and low-contrast Yorimitsu (`S1` fallback) |
| **`AutoModeButtonDetector` (Anti-Stall Gate)** | **`18/18` clean offline recorded 1080p frames** | `13/13` clean multi-theme frames (`106.94 ms` warm P50) + `5/5` 1080p60 Hiromasa frames (`52.1–54.9 ms` warm); bottom-left chat overlays safely yield `HIDDEN` (`0` false `AUTO`) |
| **Draft `RapidOCR` + Pick-3 Catch-Up** | **`warmup 861.79 ms` · `100%` `4.2s`-stutter Pick-3 recovery parity** | Traditional/Simplified canonicalization, single-char collision guard, `3.5s` prefix upgrade window, `25s` Extra-Ban tracking, pinned `rapidocr-onnxruntime==1.4.4` |

### 2. Reproducible Offline Microbenchmarks & Local LLM Memory Lifecycle (`scripts/run_benchmarks.py`)
Measured on Python `3.12.1` (`Windows 10 x64`, `AMD64 16 logical cores`) using a **warm-up pass followed by 5 independent runs per stage** (raw output in [docs/BENCHMARKS.json](docs/BENCHMARKS.json)):

| Pipeline Stage (`scripts/run_benchmarks.py`) | P50 (ms) | P95 (ms) | P99 (ms) | Mean (ms) | P99 Stdev (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`xmind_counter_tree_scoring`** (viability decay + mirror check) | **`0.061`** | **`0.064`** | **`0.068`** | `0.061` | `0.004` |
| **`shikigami_repo_lru_lookup`** (`@lru_cache` tag query) | **`< 0.001`** | **`< 0.001`** | **`< 0.001`** | `< 0.001` | `< 0.001` |
| **`noisy_2d_affine_spatial_tracker`** (RANSAC affine + `O(5·K)` DP + EMA) | **`0.250`** | **`0.269`** | **`0.283`** | `0.249` | `0.080` |
| **`mixed_dpi_coordinate_projection`** (`125% DPI` + `16:10` letterbox) | **`0.003`** | **`0.003`** | **`0.003`** | `0.003` | `< 0.001` |
| **`draft_roi_motion_diff_gate`** (`120x80` `INTER_AREA` Gaussian absdiff gate) | **`0.427`** | **`0.438`** | **`0.446`** | `0.428` | `0.094` |
| **`turn_detector_sobel_hsv_full_pass`** (`1280x720` Hough + radial bezel + HSV) | **`2.003`** | **`2.251`** | **`2.611`** | `2.038` | `0.697` |
| **`e2e_synthetic_frame_to_hud`** (`1280x720` Frame -> CV + Rule + HUD + `125%` DPI) | **`2.470`** | **`2.710`** | **`2.924`** | `2.468` | `0.953` |

- **Idle Diff-Gate Polling CPU (`idle_polling_cpu`)**: A batched `200`-poll loop normalized to a `1.2s` sleep-mode interval measured **`0.3906 ms/poll`** (`0.0326%` single-core CPU / **`0.0020%`** host-normalized across `16` logical cores). This isolates the image-diff gate only (excluding desktop `BitBlt` capture or Tkinter GUI redraws) and does not represent zero system load.

| Match Cycle (`gemma-4-E2B-it-Q4_K_M.gguf`, `2.89 GB`, Test Host) | Load (s) | Unload (s) | Loaded Private (MB) | Unloaded Private (MB) | Reclaimed Private (MB) | Loaded WS (MB) | Unloaded WS (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cycle 1** | `4.680` | `0.552` | `3,753.1` | `1,005.6` | **`2,747.5`** | `1,661.4` | **`2.1`** |
| **Cycle 2** | `2.094` | `0.551` | `3,755.4` | `1,008.7` | **`2,746.7`** | `1,584.0` | **`2.1`** |

*(Actual private-commit and working-set deltas depend on Windows memory management, CUDA driver behavior, and active VRAM/RAM pressure.)*

### 3. Hardware-Specific 9-Cycle Stress Sample on Recorded 1080p Streams (`docs/BENCHMARKS.json`)
Measured **offline on local 1080p recorded gameplay streams** (no copyrighted video files in Git) across **3 cycles × 3 consecutive matches (`9` lifecycles, `105` unique battle frame evaluations / `210` passes, `18` match-end checks, `39.85s` wall time)** running `YOLOv8n`, `Gemma-4` GPU inference, `onmyoji_spatial_addon`, `StateParser`, `TurnDetector`, `ActionBarDetector`, `AutoModeButtonDetector`, and `ModelLifecycleManager` on one test system (**`Windows 10`, `NVIDIA GeForce RTX 3080 Laptop GPU`, `16` logical CPU cores**). These figures characterize this specific host and recording sample rather than universal cross-hardware performance:

| Stress Sample Metric (Test Host & Recording Only) | Observed Measurement |
| :--- | :--- |
| **End-to-End Frame Latency (`total_frame_e2e`)** | **`13.13 ms` P50** · **`75.18 ms` P95** · **`85.97 ms` P99** (`YOLOv8n`: `10.57 ms` P50; `TurnDetector`: `1.72 ms` P50; `StateParser`: `0.36 ms` P50; `onmyoji_spatial_addon`: `0.05 ms` P50) |
| **Projected 4-FPS & Diff-Gate Polling CPU** | Active burst on sample: **`0.41% – 0.66%`** projected 4-FPS host CPU (`5.90% – 6.85%` burst all-core); isolated diff-gate normalized to `1.2s`: **`0.3906 ms/poll` (`0.0326%` single-core / `0.0020%` normalized)** |
| **9-Cycle RSS Memory & Drift** | Cycle 1 Peak RSS **`2,895.36 MB` -> `139.02 MB`** unloaded (**`2,756.34 MB`** reclaimed); all `9/9` unloads bounded in **`139.02 – 139.50 MB`** (**`+0.30 MB` drift** from Match 1 to Match 9) |
| **Epoch Concurrency Guard & Hygiene** | **`9/9`** stale `expected_epoch` unloads rejected; **`9/9`** live unloads completed with `yolo_model is None` and `tactical_engine is None` |

---

## Tri-State Operating Modes

Click the status indicator dot in the top-left corner of `MainWindow` to cycle modes cleanly without restarting background draft OCR:

- 🟢 **Green Mode (Draft Decision Support)** — Runs high-recall Ban/Pick OCR, XMind counter-pick recommendations, and opponent predictions with **0 MB GPU VRAM**, **0 MB LLM RAM**, **0 HUD overlay**, and **0 clicks**.
- 🟡 **Yellow Mode (Passive AI Tactical Advisor Only)** — Lazily loads `YOLOv8n` and Gemma-4 (or 0-VRAM rules) on 5-pick match entry, displaying live turn guidance inside `AITacticalUI` ONLY—with **zero in-game HUD overlay (`show_overlay = False`) and zero auto-clicks**, immediately tearing down any lingering HUD overlay under `_overlay_generation` fencing when downgraded from Red while keeping `AITacticalUI` open, preserving tactical guidance across transient transformation/cutscene frames, and settling cleanly via `detect_settlement_screen_banner()` or `4.8s` `HIDDEN` / `2.0s` visible-control wipe triggers.
- 🔴 **Red Mode (Auto-Battle + Spatial HUD Telemetry)** — Activates click-through 5v5/skill HUD compositing (`BattleOverlayUI`), enforces pre-click single-target resolution checks (`battle_executor.py`), foreground-verified skill-first 2-step UI dispatch (`[skill] -> 0.20–0.28s -> [target]`) with `1.0–1.5s` settle buffering, `1.2–1.8s` retries, automatic **`Manual -> Auto -> Manual` stall bypass** (`BYPASS_TRIGGER_ATTEMPTS = 3`, `MAX_BYPASS_PER_TURN = 1`, `BYPASS_POST_RESTORE_COOLDOWN_SEC = 10.0`, `MAX_CONSECUTIVE_BYPASSES = 2`, **`12.0s` `pending_auto_restore`** recovery across cutscenes + interrupt warning on emergency/mode stop), **`MAX_TURN_RETRIES = 5` circuit-breaker downgrade**, **`AutoModeState.HIDDEN` transformation immunity + `COMBAT_CONFIRM_FRAMES = 2` pre-battle guard**, and a **`50 ms` hotkey polling loop (`F12`/`ESC`)** triggering best-effort user-space input stop and asynchronous `MainThread` HUD teardown.

---

## Engineering Standards Alignment & Multi-Tier Test Governance

The controls and test tiers below are **self-mapped to ISO/IEC 25010, 27001, and 29119 concepts** as an internal engineering checklist (not formal compliance or third-party certification):

- **ISO/IEC 25010 (Software Product Quality Concepts)**:
  - *Functional Suitability*: **7 packages organized across 3 dependency tiers (with composition-time lazy factory wiring in the evaluation sandbox UI)** decoupling pure domain matchers, symbolic counter-trees, FSMs, and non-destructive spatial add-ons from Win32/Tkinter bindings, AST-verified `TacticalEngineProtocol` DI in `infra/model_lifecycle.py`, and structural `DeterministicActionPlan` vs. commentary-only `LLMAdviceResult` separation.
  - *Performance Efficiency & Resource Utilization*: **`2.470 ms` P50** synthetic E2E latency (`0.3906 ms/poll` isolated diff gate = `0.0326%` single-core / `0.0020%` normalized), non-blocking concurrent `ensure_battle_ready()` entry (`2.78 ms`), **`13.13 ms` P50** recorded GPU pipeline latency on RTX 3080 Laptop (`0.41%–0.66%` projected 4-FPS CPU), `BELOW_NORMAL_PRIORITY_CLASS`, `1–2` thread OpenMP/BLAS caps, zero-lag `wait_for_match_end_or_timeout()` wakeup, and **`2,746.7–2,747.5 MB` private commit / `2,756.34 MB` RSS reclaimed (peak `2,895.36 MB`**, `+0.30 MB` 9-cycle drift on test host) match-end memory reclamation.
  - *Reliability*: Strict opponent-confirmed draft interlocking, zero-overlap multi-monitor panel docking, `is_window_above` Z-order overlay self-healing, actionable `is_my_turn` baseline calibration with Turn-1 retention, closed-bezel `slot_1` verification + deadzone lock, `COMBAT_CONFIRM_FRAMES = 2` pre-battle lock, `AutoModeState.HIDDEN` transformation immunity + fast settlement banners (`<= 1.5s`) / `4.8s` anti-flicker timeout / `2.0s` Overlay wipe, `Manual -> Auto -> Manual` stall bypass with `10.0s` cooldown + single-per-turn latch + `TRIGGERING -> HIDDEN` transition + `12s` `pending_auto_restore` cap, single-target pre-click abort, epoch-guarded async LLM cancellation, `WindowFromPoint` browser occlusion detection, `MAX_TURN_RETRIES = 5` circuit breaker, `50 ms` polling `F12`/`ESC` emergency brake + async `MainThread` HUD teardown, and `S1` safe fallback.
  - *Maintainability & Portability*: `Ruff` + `Mypy` (`45` source files + `test_zero_regression_guards.py`, `0` errors), zero import-time side effects, `pytest.importorskip("win32gui")` + `(ImportError, NotImplementedError, OSError)` platform guards for stub-free non-Win32 test collection, pinned `rapidocr-onnxruntime==1.4.4`, and cross-platform `--demo` sandbox.
- **ISO/IEC 27001 & OWASP (Credential & Privilege Governance Practices)**: Documented in [SECURITY.md](SECURITY.md) — untracked `.env`, strict 12-key `.env` packaging allowlist (`PACKAGED_DOTENV_ALLOWED_KEYS`), credential-free public `eval-sandbox` archive with hard-blocked physical clicks in Virtual Red Mode (`sandbox_virtual_mode=True`) and SHA-256 verification artifact, **Zero-Log by default** frozen runtime (`ONMYOJI_ENABLE_FILE_LOG=1` opt-in), Cython **Source Code Hardening** (not cryptographic protection), conditional least-privilege Windows UAC, and `%APPDATA%` lightweight XOR cache obfuscation (not encryption).
- **ISO/IEC/IEEE 29119 (Multi-Tier Test Governance Practices)**: Documented in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#8-engineering-standards-alignment--multi-tier-test-governance) — **`133/133` automated tests across `14` test modules (`84.00%` scoped core coverage across `4,574` statements**, **`72.24%` (`6,754 / 9,350` statements) unfiltered full-repository coverage across all modules**; `ui/`, `app/`, Win32 wrappers, and `llm_engine.py` omitted from the CI core gate in [pyproject.toml](pyproject.toml)) covering domain logic, synthetic CV occlusion/shift regression, Onmyoji 6-protagonist + anti-stall bypass + `TRIGGERING -> HIDDEN` / `pending_auto_restore` / pre-click / LLM-boundary checks, live-geometry/Win32 Z-order/interlocking/non-blocking-entry regressions (`tests/test_live_bug_regressions.py`), HR Virtual Red Mode, weightless CV fallback, async LLM epoch race cancellation & browser occlusion guards (`tests/test_eval_sandbox_virtual_red.py`), 19 cross-platform state/geometry invariants (`tests/test_zero_regression_guards.py`), 10-match lifecycle leak regression, golden 16:9 E2E, Zero-Log by default checks, `.env` allowlist & `.sha256` sidecar checks, simulated `windows-latest` CI (`133 passed`, `84.06%`), and stub-free Headless Linux CI (`102 passed / 10 skipped`, `82.90%`).

---

## Technical Evaluation Quickstart & Build Guide

### 1. Option A (Portable Windows 64-bit Evaluation Sandbox — Live YouTube + Offline)
1. Download [**`OnmyojiHelper_EvalSandbox_Win64.zip`**](https://github.com/alexmyc/onmyoji-tactical-helper/releases/latest/download/OnmyojiHelper_EvalSandbox_Win64.zip) (`133.85 MB` / `140,348,064 bytes`, SHA-256: `bc7cb5687ccefadde336649c277af4bc8e9849c7f0185e0077f7cf6a3fc70d1a`, [`.sha256` file](https://github.com/alexmyc/onmyoji-tactical-helper/releases/latest/download/OnmyojiHelper_EvalSandbox_Win64.zip.sha256)) directly from [GitHub Releases (`v2.2.0`)](https://github.com/alexmyc/onmyoji-tactical-helper/releases/tag/v2.2.0).
2. Extract the archive and double-click **`OnmyojiHelper.exe`**. *(Note: As an unsigned open-source personal build without a commercial code-signing certificate, Windows Defender SmartScreen may show a "Windows protected your PC" warning on first run; verify the `.sha256` checksum above and click **More info -> Run anyway**.)*
3. Launches the **Main Draft & Mode Window**, **AI Tactical Advisor** (with **Pipeline Telemetry Strip**), and dual-source **Evaluation Sandbox** (`0` Python setup, `0` `.env`, Zero-Log by default, `0` UAC prompt, bundled CPU `RapidOCR` + `PIL.ImageGrab` + weightless CV fallback).

### 2. Option B (Cross-Platform Source Sandbox — Windows & Linux)
```bash
# Minimal cross-platform install for the offline interactive sandbox:
pip install numpy opencv-python

# Or install the full Windows CV + ONNX OCR runtime:
pip install -r requirements.txt

python run_app.py --demo
```

### 3. Run Full QA Gate (`133/133` Tests, Cross-Platform Collection, Mypy, Ruff & Benchmarks)
```powershell
pip install -r requirements-dev.txt
pytest -v --cov=onmyoji_helper --cov-report=term-missing --cov-fail-under=70
mypy src
mypy tests/test_zero_regression_guards.py
ruff check src tests scripts run_app.py build_release.py
python scripts/run_benchmarks.py
```
- Headless CI enforces `>= 70%` **scoped core coverage** across the decoupled core decision, vision, domain, automation, and sync-parser modules (`84.00%` native Windows / `84.06%` no-ML `windows-latest` CI simulation across `4,574` measured statements; `ui/`, `app/`, `infra/capture_engine.py`, `model_lifecycle.py`, `win32_*.py`, `auth_service.py`, `logger_setup.py`, `paths.py`, and `decision/llm_engine.py` are omitted in [pyproject.toml](pyproject.toml) because they require a desktop session, Win32 syscalls, or local GGUF GPU runtime). **When measured unfiltered across the entire repository without `omit`, total statement coverage is `72.24%` (`6,754 / 9,350` statements).** Win32-coupled tests guard native API imports with `sys.platform == "win32"` and `pytest.importorskip("win32gui")` while runtime modules catch `(ImportError, NotImplementedError, OSError)` so non-Windows test collection completes with `0` stubs and `0` errors (`102 passed / 10 skipped`, `82.90%` coverage in stub-free Headless Linux simulation).

### 4. Multi-Profile Standalone Packaging (`build_release.bat` / `build_release.py`)
`build_release.py` and `build_release.bat` provide a pure-ASCII, 4-profile standalone packager supporting **Cython 3.3 + MSVC** native `.pyd` **Source Code Hardening** (`37` layered package modules, deterring casual source inspection rather than providing cryptographic protection) alongside standard uncompiled Python freezing:

| Profile (`--profile`) | Output Artifact | Compilation, Logging & Privilege Policy | Bundled AI / Runtime Tier |
| :--- | :--- | :--- | :--- |
| **`hardened-full`** (`[1]`) | `dist/OnmyojiHelper_Hardened_Full/` | Cython `37/37` `.pyd` (Source Code Hardening) + 12-key allowlisted `.env` + **Zero-Log by default** (`WARNING` if `ONMYOJI_ENABLE_FILE_LOG=1`) + UAC Admin | `YOLOv8n` (`best.pt`) + `RapidOCR` + Bundled `data/models/*.gguf` (CUDA) |
| **`hardened-lite`** (`[2]`) | `dist/OnmyojiHelper_Hardened_Lite/` | Cython `37/37` `.pyd` (Source Code Hardening) + 12-key allowlisted `.env` + **Zero-Log by default** (`WARNING` if `ONMYOJI_ENABLE_FILE_LOG=1`) + UAC Admin | `YOLOv8n` (`best.pt`) + `RapidOCR` + `FORCE_LITE_ENGINE=1` (0-VRAM Rule Tier) |
| **`eval-sandbox`** (`[3]`) | `dist/OnmyojiHelper_Evaluation_Sandbox/` + **`OnmyojiHelper_EvalSandbox_Win64.zip`** (`133.85 MB`) + `.sha256` | Cython `37/37` `.pyd` (Source Code Hardening) + **Zero `.env`** (`.env.example` only) · **Zero-Log by default** · **No UAC** · `demo_default.flag` · `0` CUDA DLLs | Dual-Source Evaluation Sandbox (`pywin32` + OpenCV + CPU `RapidOCR` + `PIL.ImageGrab` + Weightless CV + Virtual Red Mode) |
| **`standard-full`** (`[4]`) | `dist/OnmyojiHelper_Standard_Full/` | Standard Python freeze (**No Cython Hardening**) + 12-key allowlisted `.env` + **Zero-Log by default** + UAC Admin | `YOLOv8n` (`best.pt`) + `RapidOCR` + Bundled `data/models/*.gguf` (if present) |

```powershell
pip install -r requirements.txt -r requirements-dev.txt
build_release.bat

# Non-interactive single-profile CLI invocations:
python build_release.py --profile hardened-full --workers 2
python build_release.py --profile eval-sandbox --workers 2
```
Every build passes automated post-build audits verifying clean root layout (`['OnmyojiHelper.exe', 'data']`), profile-matched PE UAC manifest, `37/37` compiled `.pyd` binaries (`0` `.py` source files on hardened builds — Source Code Hardening only, not cryptographic protection), bundled `pywin32` binary integrity, `.env` allowlist / zero-credential compliance, live **`OnmyojiHelper.exe --smoke-check`** (`exit code 0`), and **Zero-Log by default** compliance (`0` `.log` files unless `ONMYOJI_ENABLE_FILE_LOG=1`).

---

## Design Trade-offs & Known Limitations

- **Windows & Fixed-Aspect UI Coupling**: Live capture, `WS_EX_NOACTIVATE` overlays, mixed-DPI mapping, and input dispatch require Windows (`BitBlt`, DWM, `SendInput`). Vision ROIs assume canonical `16:9` / `16:10` layouts and unoccluded screen corners—for example, third-party overlays or livestream chat covering the bottom-left corner force `AutoModeButtonDetector` to return `HIDDEN` (avoiding false triggers while disabling automated bypass).
- **Small `YOLOv8n` Training Set (`16` Scenes / `20` Validation Boxes)**: `best.pt` (`99.5% mAP@50` on the `20`-box validation split) is trained on a compact personal dataset; novel ornate skins, extreme particle VFX, or knockouts exceeding the `3.5s` occlusion grace window can degrade tracking until formations settle.
- **Best-Effort User-Space Safety (Not Hard Real-Time)**: The `F12`/`ESC` monitor polls via `stop_event.wait(0.05)` (`50 ms` cadence) and schedules HUD destruction asynchronously on the Tkinter `MainThread`. Total stop latency is subject to Windows OS thread scheduling and message-queue responsiveness; similarly, automated stall bypass polls visual OCR states and relies on a bounded `12.0s` `pending_auto_restore` cap before delegating manual verification back to the user.
- **Host- and Driver-Dependent Memory Reclamation**: Reclaimed private commit (`~2.75 GB`) and working-set figures (`2.1 MB`) were measured on one `Windows 10` / `RTX 3080 Laptop GPU` host running `gemma-4-E2B-it-Q4_K_M.gguf` and vary across CUDA drivers, OS pagefile policies, and workloads.
- **Scoped Coverage vs. Full-System Testing**: Reported `84.00%` (`133/133`) coverage measures the core decoupled packages (`4,574` statements across `14` test modules) while omitting GUI, OS input/window, and GGUF loader modules ([pyproject.toml](pyproject.toml)); unfiltered full-repository statement coverage across all modules is **`72.24%` (`6,754 / 9,350` statements)**, and stub-free Headless Linux simulation achieves `102 passed / 10 skipped` (`82.90%` core coverage via `sys.platform` + `pytest.importorskip("win32gui")`).
- **Hardening & Obfuscation Are Not Cryptography**: Cython `.pyd` compilation (`Source Code Hardening`) and `%APPDATA%` NumPy XOR cache obfuscation deter casual plaintext inspection, but are not cryptographic defenses against determined reverse engineering.

---

## Repository Structure

```text
onmyoji-tactical-helper/
├── README.md                          # System overview, v2.2.0 60s HR YouTube evaluation guide & benchmarks
├── RELEASE_NOTES_v2.2.0.md            # Official v2.2.0 release notes, checksums & validation summary
├── SECURITY.md                        # ISO/IEC 27001 & OWASP credential isolation, Virtual Red & safety governance
├── .env.example                       # Optional private cloud sync & license config template
├── requirements.txt                   # Pure runtime dependencies
├── requirements-dev.txt               # QA, test coverage, typing & native packaging tools
├── pyproject.toml                     # PEP 621 metadata (v2.2.0) + Ruff, Mypy & Coverage config
├── docs/
│   ├── ARCHITECTURE.md                # Full technical architecture & mathematical specifications
│   ├── BENCHMARKS.json                # 5-run microbenchmarks, idle CPU, GGUF RAM telemetry & stress data
│   ├── model_artifacts/               # Verifiable YOLOv8n args.yaml, results.csv, PR/F1 & matrices
│   └── image/                         # Live 125% DPI Tactical Advisor & HUD screenshots
├── scripts/
│   └── run_benchmarks.py              # Reproducible micro + E2E latency & LLM memory harness
├── run_app.py                         # Pre-import DPI & conditional UAC bootstrapper
├── build_release.bat                  # Pure-ASCII interactive 4-profile release builder menu
├── build_release.py                   # Multi-profile Cython 3.3 .pyd Source Code Hardening & PyInstaller packager
├── src/
│   └── onmyoji_helper/                # 37 layered modules (45 Mypy-verified source files)
│       ├── domain/                    # Pure models, DraftMatcher, Public Sandbox & Repository
│       ├── decision/                  # DraftStateMachine, XMind DraftEngine, TargetSelector, LLM
│       ├── vision/                    # StateParser, OnmyojiSpatialAddon (+ weightless CV), TurnDetector, SkillBadge, ActionBar, AutoMode, OCR
│       ├── automation/                # CoordinateMapper, SafetyGuard & AutoBattleExecutor (+ Virtual Red isolation)
│       ├── infra/                     # EnvLoader, Win32 APIs, BitBlt/DWM/Viewport Crop, Zero-Log, XOR Sync & RAM/VRAM Guard
│       ├── ui/                        # MainWindow, AITacticalUI (+ Telemetry Strip), BattleOverlayUI, Presenter & Dual-Source Sandbox
│       └── app/                       # Runtime bootstrap, ModeController & BattleCoordinator
├── tests/                             # 14 test modules, 133 passing tests (84.00% scoped core coverage)
└── .github/workflows/ci.yml           # GitHub Actions CI (Ruff + Mypy + Pytest >=70% Core Coverage)
```

---

## Disclaimer

This repository is engineered and published as an independent personal systems-engineering project **for software engineering research, architecture demonstration, and educational purposes only**, exploring local multimodal inference, computer-vision tracking under occlusion, local LLM memory cleanup, mixed-DPI Win32 compositing, and human-in-the-loop desktop UI engineering. It never reads or modifies process memory, injects DLLs, or intercepts network packets—operating solely on screen pixels.

- **Terms of Service (ToS) Notice**: Automated clicking or simulated user input against live online game clients may violate the game publisher's Terms of Service (ToS) and result in account restrictions or bans. The physical input automation modules in this repository are strictly intended for controlled local research; the publicly distributed `eval-sandbox` release (`OnmyojiHelper_EvalSandbox_Win64.zip`) hard-blocks all OS physical clicks (`0 physical clicks`, Virtual Red Mode only). Users are solely responsible for complying with the terms of service of any third-party software.
- **Intellectual Property & Screenshot Notice**: All game screenshots under [`docs/image/`](docs/image/) are included solely for non-commercial technical demonstration (with third-party player identifiers blurred). All game artwork, characters, UI assets, and trademarks remain the sole property of **NetEase Games** and their respective rights holders; this repository is neither affiliated with nor endorsed by NetEase Games.

---

## License

Distributed under the [GNU Affero General Public License v3.0 or later (AGPL-3.0-or-later)](LICENSE), aligned with the project's dependency on `ultralytics` (AGPL-3.0).
