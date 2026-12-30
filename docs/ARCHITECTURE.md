# System Architecture Guide (`v2.2.0`)

This guide documents the **7 packages organized across 3 dependency tiers (with composition-time lazy factory wiring in the evaluation sandbox UI)**, dual-source YouTube live evaluation sandbox with Virtual Red Mode (`0` physical clicks), browser occlusion guard, and weightless OpenCV fallback, symbolic XMind counter-tree logic, archived `YOLOv8n` training & 2D-affine spatial tracker, non-destructive 6th-unit Onmyoji spatial add-on, appearance-agnostic 6th-unit action-bar & cached skill-badge OCR, state-gated cutscene immunity & dual-path fast settlement watchdogs, Red Mode `Manual -> Auto -> Manual` recovery state machine with single-per-turn oscillation latching, epoch-guarded async LLM cancellation, type-enforced LLM/execution separation, post-match RAM cleanup, mixed-DPI & negative-origin coordinate projection, multi-profile Source Code Hardening workflow, and known limitations of **Onmyoji Tactical Helper (`v2.2.0`)**.

---

## 1. Three-Tier, Seven-Package Modular Architecture

The codebase consists of **7 packages organized across 3 dependency tiers (with composition-time lazy factory wiring in the evaluation sandbox UI)** (`app / ui` -> `decision / vision / automation` -> `domain / infra`) spanning **37 packaged modules** (`45` Mypy-verified Python files). Core semantic matchers, symbolic decision trees, finite-state machines, spatial trackers, and add-on geometric filters remain decoupled from Win32 handles, GDI surfaces, and Tkinter widgets—enabling deterministic headless and cross-platform CI collection (`sys.platform` + `pytest.importorskip("win32gui")` guards with `0` collection errors when `win32gui` is unavailable).

```mermaid
flowchart LR
    App["app/\nbootstrap · mode_controller · battle_coordinator"]
    UI["ui/\nmain_window · tactical_panel · battle_presenter · hud_overlay (lazy) · demo_sandbox"]
    Dec["decision/\ndraft_fsm · draft_engine · target_selector · battle_context · llm_engine"]
    Vis["vision/\ndraft_ocr_scanner · onmyoji_spatial_addon · spatial_tracker · turn_detector · onmyoji_skill_badge · action_bar_detector · auto_mode_detector"]
    Auto["automation/\ncoordinate_mapper · safety_guard · battle_executor"]
    Dom["domain/\nmodels (DeterministicActionPlan, LLMAdviceResult) · draft_matcher · public_demo_data · shikigami_repository"]
    Inf["infra/\nenv_loader · logger_setup (Zero-Log by default) · win32_* · capture_engine · sheets_sync_store · model_lifecycle (Protocol DI)"]

    App --> UI & Dec & Vis & Auto & Dom & Inf
    UI --> Dec & Dom & Inf
    Dec --> Dom & Inf
    Vis --> Dom
    Auto --> Dom & Inf
```

### Key Architectural Invariants
1. **Zero Import-Time Side Effects & Cross-Platform Guards**: Process DPI awareness, OpenMP/BLAS thread-pool caps, runtime logging, and neural runtimes (`RapidOCR`, `YOLOv8n`, `Gemma-4`) never initialize at import time. `BattlePresenter` lazily imports `BattleOverlayUI` only when Red Mode creates an overlay, while `CaptureEngine`, `CoordinateMapper`, and `win32_window` catch `(ImportError, NotImplementedError, OSError)` cleanly around `pygetwindow` and `pywin32` so offline tools (`scripts/run_benchmarks.py`, `--demo`, and non-Win32 unit suites) collect and execute on native Headless Linux without custom stubs.
2. **Unidirectional Dependency Inversion for `ModelLifecycleManager` (`infra/model_lifecycle.py`, `infra/win32_privilege.py`)**:
   - `ModelLifecycleManager` defines a minimal `TacticalEngineProtocol` and receives `engine_factory` via constructor injection from `app/bootstrap.py` and `app/battle_coordinator.py`, eliminating any upward import into `decision/llm_engine.py`. Working-set trimming (`trim_process_memory()`) resides in `infra/win32_privilege.py` (re-exported by `decision/llm_engine.py` for caller compatibility).
   - `ensure_llm_loaded_async()` captures `expected_epoch = self._lifecycle_epoch` before spawning the background loader and validates epoch continuity twice—outside `llm_lock` before invoking `engine_factory()` and under `llm_lock` before mounting `self.tactical_engine`—so concurrent `unload_llm()` / `unload_all()` calls increment `_lifecycle_epoch` without deadlocking and release stale engines cleanly with logged `last_release_error` tracking.
   - Both `infra/` and `domain/` are guarded by an AST import-boundary test (`test_infra_and_domain_enforce_unidirectional_import_boundaries`) enforcing zero upward imports from `decision/`, `vision/`, `automation/`, `ui/`, or `app/`.
3. **Dual-Track Configuration Isolation (`infra/env_loader.py`)**:
   - **Private Cloud Track**: When an untracked `.env` file defines `ONMYOJI_SHEET_*` and `ONMYOJI_AUTH_CSV_URL`, `SheetsSyncStore` synchronizes external Google Sheets tables (`1,128` aliases, `251` unit combat profiles) into a local `%APPDATA%` cache lightly obfuscated via NumPy XOR (`np.bitwise_xor` — deters casual plaintext inspection, not cryptographic encryption), while `AuthService` validates hardware SHA-256 Machine IDs (`wmic csproduct get uuid` with `MachineGuid` fallback for Windows 11 24H2+).
   - **Public Sandbox Track**: When `.env` is absent (default after `git clone`) or `--demo` / `demo_default.flag` is active, the application skips UAC elevation and network sync, loading the self-contained bilingual dataset (`domain/public_demo_data.py`: `27` sample aliases, `13` unit combat profiles, `2` playbooks).
4. **Pure-Domain Semantic Matching & Bounded Tag Resolution (`domain/draft_matcher.py`, `domain/shikigami_repository.py`)**:
   - `ShikigamiDraftMatcher` canonicalizes Traditional/Simplified OCR variants via `multi_short_map` and dual-key `rarity_variant_lookup`, preventing Simplified variants from leaking into XMind lookups, FSM deduplication, or combat tag tables. Single-character short names are protected against false substring collisions via exact-match and rarity-prefix precedence (`SP`/`SSR`/`UR`), backed by bounded edit-distance-1 rescue.
   - `ShikigamiRepository` caches lookups in `@lru_cache(maxsize=512)` (`P50 < 0.001 ms`), injects `known_ocr_tokens` dynamically into `DraftOcrScanner`, and defaults unlisted/newly released units to `"suggested_skill": "S3"` so fallback resolution prefers active skills (`S3 -> S2 -> S4 -> S1`) over basic attacks.
5. **Zero-Log by Default Frozen Runtime Policy (`infra/logger_setup.py`)**:
   - `should_enable_file_logging()` disables disk `logs/` creation and `RotatingFileHandler` completely by default whenever `getattr(sys, "frozen", False)` is `True` (`logging.NullHandler` fallback when `sys.stdout is None`) — ensuring **Zero-Log by default** on frozen executables. Diagnostic disk logging requires explicit `ONMYOJI_ENABLE_FILE_LOG=1` opt-in (with hardened profiles pre-setting `ONMYOJI_LOG_LEVEL=WARNING`). Source runs write rotating logs to `logs/app_runtime.log` unless `ONMYOJI_DISABLE_FILE_LOG=1` is set.

---

## 2. Rule-Based, Dependency-Aware XMind Decision Tree (`decision/draft_engine.py`)

Competitive PvP drafting playbooks are modeled as a dependency-aware counter-pick tree partitioned by the opponent's Ban root:
- **Ally Lineup $M = (m_0, m_1, m_2, m_3, m_4)$**: modeled as a **strictly ordered 5-step counter-chain backbone**.
- **Opponent Lineup $O = \{o_1, \dots, o_5\}$**: modeled as an **order-invariant opening formation set**, eliminating permutation noise during early picks.

### 2.1 Per-Side Availability Masks (Mirror-Legal PvP Rules)
Let $b_{\text{opp}}$ and $b_{\text{my}}$ denote banned cards, and let $P_{\text{my}}, P_{\text{opp}}$ denote revealed picks. Because *Onmyoji* PvP permits mirror picks across opposing teams, candidate availability enforces decoupled per-side exclusion masks:

$$
U_{\text{my}} = \{b_{\text{opp}}, b_{\text{my}}\} \cup P_{\text{my}}, \qquad
U_{\text{opp}} = \{b_{\text{opp}}, b_{\text{my}}\} \cup P_{\text{opp}}
$$

### 2.2 Branch Weighting, Viability Decay & Quadratic Sharpening
Each branch $(M, O)$ evaluated at step $k = |P_{\text{my}}|$ combines ordered backbone prefix adherence, unordered opponent precision/recall, Ban-root affinity $\mu_{\text{ban}}$, and Ban-driven endgame viability decay $\gamma_{\text{viability}}$:

$$
W_{\text{branch}} = \left( S_{\text{backbone}}(M, P_{\text{my}}) + S_{\text{opp}}(O, P_{\text{opp}}) \right) \cdot \mu_{\text{ban}} \cdot \gamma_{\text{viability}}
$$

$$
\gamma_{\text{viability}} = (0.12)^{n_{\text{ban}}} \cdot \eta_{\text{next}} \cdot \eta_{\text{opp\_ban}}, \qquad
S(c) = \sum_{i \in \mathcal{T}_c} W_i \cdot \left(\frac{W_i}{W_{\max}}\right)^2
$$

Top-tier branches within $50\%$ of $W_{\max}$ are squared-normalized into ranked recommendations, while a parallel **Mirror / Copycat Detector** monitors $P_{\text{opp}} \cap \text{set}(M)$ to alert on mirror matchups cleanly.

---

## 3. Archived `YOLOv8n` Training Artifacts, Core 5v5 Tracker & Spatial Add-On (`vision/`)

### 3.1 `YOLOv8n` Training Evidence & Small-Validation-Set Disclosure
Training configurations and validation metrics are archived in [`docs/model_artifacts/`](model_artifacts/) ([args.yaml](model_artifacts/args.yaml), [results.csv](model_artifacts/results.csv), [labels.jpg](model_artifacts/labels.jpg), [BoxPR_curve.png](model_artifacts/BoxPR_curve.png), [BoxF1_curve.png](model_artifacts/BoxF1_curve.png)).
- **Dataset Split & Caveat**: **16 training 5v5 scenes (`121` annotated boxes: `62 enemy`, `59 ally`; `imgsz=640`, `batch=4`, `150 epochs`, `110.1s` CUDA)** and a **20-box validation split (`10 enemy`, `10 ally`, also used for checkpoint selection)**. Because this validation split is small and doubled for selecting `best.pt`, metrics below indicate fit on that checkpoint split rather than generalized real-world accuracy across unseen skins, UI themes, or VFX.
- **Epoch 98 Checkpoint (`best.pt`)**: `mAP@50 = 99.5%` · `Precision = 89.0%` · `Recall = 93.5%` · `mAP@50-95 = 60.1%`.
- **Epoch 150 Final (`last.pt`)**: `mAP@50 = 94.4%` · `Precision = 95.9%` · `Recall = 87.4%` · `mAP@50-95 = 52.2%`.

![YOLOv8n Validation Confusion Matrix](model_artifacts/confusion_matrix.png)

### 3.2 Core 5v5 Spatial Tracker (`vision/spatial_tracker.py`)
`StateParser` preserves its empirically calibrated 5-unit DP, RANSAC affine, and EMA tracking math (augmented with a bounded cold-start `2–4` box horizontal formation alignment fallback when no 5-unit baseline is locked yet):
- **Actionable Turn-UI Calibration**: `AITacticalManager` executes `StateParser.reset_baseline()` when `TurnDetector.is_my_turn == True` confirms opening pre-emptive animations have settled (using a `1.2s` / `2.8s` opponent-first/stealth provisional schedule followed by mandatory first-turn recalibration).
- **Symmetric Formation Refresh + Uniform DP + RANSAC 2D Affine**: Enforces symmetric gap-ratio coherence across enemy/ally formations, uniform per-slot DP skip penalties (`max(radius) + 1.0`), rigid pan pre-alignment for $< 5$ survivors, RANSAC `cv2.estimateAffinePartial2D`, velocity-adaptive EMA with `3.5s` ultimate-VFX occlusion bridging, Pass-2 revival re-acquisition, and partial-camp drift self-healing.

### 3.3 Non-Destructive 6th-Unit Onmyoji Spatial Add-On (`vision/onmyoji_spatial_addon.py`)
Because both teams' Onmyoji leaders stand **centered behind the front-row 5-shikigami U-arc** (enemy back-center upper; ally back-center lower), `onmyoji_spatial_addon.py` wraps `StateParser.parse_frame()` externally without altering any 5v5 core tracking logic:

```mermaid
flowchart LR
    YOLO["Raw YOLOv8n Boxes (cls 0/1)"] --> Strip["separate_backrow_onmyoji_boxes\n(3 Geometric Checks)"]
    Strip -->|Filtered 5v5 Boxes| Core["Untouched StateParser.parse_frame\n(5v5 Slots 1..5 Only)"]
    Strip -->|Optional Detected Back-Row Box| Est["estimate_onmyoji_positions"]
    Core -->|Tracked U-Arc Coords| Est --> Out["OnmyojiSpatialEstimate\n(ally_pos, opp_pos, source)"]
```

1. **Pre-Parse Back-Row Separator (`separate_backrow_onmyoji_boxes`)** applies 3 invariant geometric checks (leaving outer `Slot 4`/`Slot 5` untouched):
   - *Check 1 (Center-Column Vertical Stack)*: Pairs boxes within horizontal tolerance `_STACK_MAX_DX_RATIO = 0.065w` inside center band `[0.30w, 0.72w]` separated vertically by `_STACK_MIN_DY_RATIO >= 0.110h`, isolating the deeper back-row box (`smaller cy` for enemy, `larger cy` for ally).
   - *Check 2 (U-Arc Chord Residual)*: When front-center `Slot 2` is temporarily occluded, evaluates vertical residual relative to flanking neighbors `(left_m, right_m)` inside `[0.38w, 0.62w]`; opposite-curvature outliers exceeding `_CHORD_RESIDUAL_RATIO >= 0.072h` are stripped cleanly.
   - *Check 3 (`Slot 2` Depth Reference)*: After mid-match knockouts, compares lone center candidates against locked `Slot 2` `(cx, cy)` (`|dx| <= 0.075w`, vertical depth `> 0.100h` ally / `<-0.090h` enemy).
2. **Post-Parse U-Arc Coordinate Inference (`estimate_onmyoji_positions`)**: Records directly stripped back-row coordinates (`source="detected"`) or infers `(ally_pos, opp_pos)` geometrically from live tracked `Slot 1..5` U-arc centers (`source="inferred"`: horizontally `(Slot1 + Slot3) / 2`, vertically offset behind `Slot 2`), running at **`0.05 ms` P50** across 105 offline recorded PvP frames.

---

## 4. Appearance-Agnostic 6th-Unit Learning, Skill-Badge OCR & Pick-3 Recovery

### 4.1 6th-Unit Onmyoji Portrait Learning (`vision/action_bar_detector.py`)
When `TurnDetector.locked_skill_mode == 3` (excluding 4-skill units) and the top action-bar active crop (`110x110`) passes inner-circle (`0.72R`) + HSV contrast checks while failing to match any of the 5 locked ally shikigami templates across `ONMYOJI_CONFIRM_FRAMES = 2` consecutive frames (with inter-frame cosine/HSV similarity `>= 0.55`), `ActionBarDetector` dynamically locks `onmyoji_template` (`ONMYOJI_SLOT`) for the remainder of the match—avoiding hard-coded cosmetic skin templates (low-contrast or visually similar crops can still lower confidence separation). Below `CONF_THRESHOLD = 0.15`, `identify_active_turn()` returns `UNKNOWN_SHIKIGAMI`, and `[0.15, 0.32)` matches require distinct-runner-up margin separation (`LOW_CONF_MIN_MARGIN = 0.045`).

### 4.2 Cached Horizontal-Strip Skill-Badge OCR (`vision/onmyoji_skill_badge.py`)
On the first frame recognized as `ONMYOJI_SLOT` in a match:
1. Scans a single horizontal band anchored directly above `S1/S2/S3` circles (scaled `2.5x` for small-glyph CPU `RapidOCR` recall with `use_cls=False`), mapping detected 2-character native skill category tags to nearest slot centers:
   - *Turn Boost*, *Shield*, *Defense*, *Mitigation*, *Push*, *Control*, *Buff*, *Protect*, *Revive*, *Heal*, *Debuff*, *Summon*, *Damage*, *Dispel* (plus Simplified/glyph-typo canonicalization).
2. `build_onmyoji_skill_profile()` infers the active protagonist across all 6 leaders (**Kagura, Fujiwara no Michinaga, Seimei, Yao Bikuni, Hiromasa, Minamoto no Yorimitsu**), ranks skills via deterministic priority tuples `(rank, tie_pref)` so custom `S2 <-> S3` swaps resolve consistently, enforces camp safety in `TargetSelector` (`Ally Single` vs. `Ally AoE` vs. `Enemy Single` vs. `Enemy AoE`), stores `_cached_onmyoji_profile` in memory to skip repeat OCR on subsequent turns (`13/13` matrix cases passed), and falls back to `S1` enemy single-target if badges are unreadable.

### 4.3 Dual-Path Skill Bar, Cold-Start Warmup & Pick-3 Catch-Up
- **`TurnDetector` (`vision/turn_detector.py`)**: Full-bar `CLAHE` + `HoughCircles` + 16-pt Sobel ring confirmation paired with dual-path `slot_1` 32-pt radial-aligned Sobel + pitch-extrapolated closed-bezel verification (`_SLOT1_EXTRAP_RADIAL_HIT_MIN = 0.625`, `_SLOT1_EXTRAP_QUADRANT_MIN = 0.50`, `_SLOT1_EXTRAP_RADIAL_MED_MIN = 62.0`, suppressing washed-out 3-skill background hallucinations), `±4 px` position / `±3 px` radius deadzone + clamped EMA `slot_1` stabilization, live `16:10` geometry export (`get_effective_physical_slots()`), stable off-turn skill-mode memory, `0.15s` deactivation grace, and lit-gold-bezel monochrome rescue.
- **Draft OCR Warmup, Strict Interlocking & Pick-3 Catch-Up (`app/bootstrap.py`, `vision/draft_ocr_scanner.py`, `decision/draft_fsm.py`)**: Calls `draft_scanner.warmup()` asynchronously after startup (`861.79 ms` once) before matchmaking enters, triggers concurrent `YOLOv8n` (`imgsz=640`) + asynchronous `Gemma-4` (`LLMAsyncLoader`) background warmup once Ban/Pick starts (`prewarm_if_armed` for both Yellow and Red while keeping idle-lobby toggles at zero eager GGUF loading), enforces **strict opponent-confirmed interlocking (`len(my_draft) <= len(opp_draft)`)** so ally Pick cards can swap freely before enemy confirmation, prunes same-column clipped substrings beyond `3.5s`, dynamically extends the `3.0s` vote window on frame stalls, sorts simultaneous ally picks right-to-left (`Slot 1 -> Slot 5`), and supports `3.5s` in-place Ban upgrades plus `25s` Extra-Ban tracking.

---

## 5. Tri-State Modes, Mixed-DPI Projection, Watchdogs & LLM RAM Lifecycle

```mermaid
stateDiagram-v2
    [*] --> Green: Default Startup (0 HUD, 0 Clicks, 0 VRAM/RAM)
    Green --> Yellow: Click Dot (AI Text Panel Only; Load GPU on 5-Pick Lock)
    Yellow --> Red: Click Dot (Enable HUD Overlay + Auto-Click + Auto-Bypass + Kill-Switch)
    Red --> Yellow: F12 / ESC (50 ms Poll Stop), Max 5 Retries, or Bypass Restore Cap (Async MainThread HUD Teardown)
    Yellow --> Yellow: Match End (Banner <=1.5s / 2.0s Wipe / 4.8s HIDDEN -> Llama.close())
    Red --> Green: Click Dot (Stop Threads + Destroy All UI + Llama.close())
    Yellow --> Green: Close AI Panel or Cycle Dot (Destroy AI Panel + Llama.close())
```

### 5.1 Decoupled Mode Specifications
- **Green Mode**: Ban/Pick OCR + XMind counter-trees only (`0 MB` GPU/LLM, `0` HUD overlay, `0` clicks).
- **Yellow Mode**: **`show_overlay = False`** and **`auto_battle_enabled = False`** — displays zero-overlap `AITacticalUI` tactical guidance only (`AITacticalUI.dock_outside_game()` keeps `intersection == 0 px²` across monitor layouts via `compute_non_overlapping_panel_rect()`; `BattlePresenter.destroy_overlay()` bumps `_overlay_generation` and schedules asynchronous `MainThread` teardown of any active `BattleOverlayUI` on Red -> Yellow switches without closing `AITacticalUI`). Pre-warms models once Ban/Pick starts (`prewarm_if_armed`) and unblocks entry (`ensure_battle_ready`, `yolo_imgsz=640`, bounded `2–4` box cold-start alignment, and Turn-1 baseline retention) while loading Gemma-4 asynchronously (`LLMAsyncLoader`).
- **Red Mode**: Enables click-through `BattleOverlayUI` (with live `is_window_above` Z-order self-healing, `withdraw()/deiconify()` click-through/`HWND_TOPMOST` restoration, `x0 < 12, y0 < 12` DWM crop tolerance, and off-turn `update_skills` slot hiding) + zero-overlap `AITacticalUI` (automatically hidden on single-monitor borderless fullscreen if no exterior strip exists) + foreground-verified skill-first 2-step execution (single-target calls check mapped coordinates before clicking any skill button) with `1.0–1.5s` settle buffering, `mouse_takeover_px = 0.0`, and a **`50 ms` hotkey polling interval** (`RedModeKillSwitch` via `stop_event.wait(0.05)`).

### 5.2 State-Gated Cutscene Immunity, Fast Settlement & Red Mode Stall Bypass (`app/battle_coordinator.py`, `vision/auto_mode_detector.py`)
```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> TRIGGERING: Attempts == 3 (Click Bottom-Left Manual Toggle)
    IDLE --> RESTORING: Attempt == 2 & Game Already in Auto (or pending_auto_restore)
    TRIGGERING --> WAITING_ADVANCE: AutoModeDetector confirms AUTO or Auto-Bar
    WAITING_ADVANCE --> RESTORING: Dwell >= 0.85s AND (Avatar < 0.72 OR Cutscene HIDDEN OR Dwell >= 2.60s)
    RESTORING --> IDLE: Confirmed MANUAL (Reset Retries + Latch 10s Cooldown)
```
- **Pre-Battle Confirmation & Cutscene Immunity**: `_evaluate_yolo_match_end()` withholds match-end termination until `_combat_targets_confirmed == True` (`COMBAT_CONFIRM_FRAMES = 2` consecutive frames where both `raw >= 1` and tracked alive `>= 1` hold on both sides, or immediately on `is_my_turn == True` with both camps present), preventing premature clears during 0-target Onmyoji selection screens (`POST_FIVE_PICK_BAN_GUARD_SEC = 25.0` in `DraftStateMachine`). Once active combat is confirmed, `is_my_turn` or `AutoModeState.HIDDEN` (transformation/ultimate cutscenes) freezes short `2.0s` wipe timers, retains existing tactical commentary across transient empty detections (`preserve_advice_on_empty`), vetoes combat OCR preemption whenever bottom-left controls remain visible (`combat_control_visible`), requires high-confidence draft tokens (`>= 0.72`), and blocks single-box settlement portrait flickers from clearing `_hidden_zero_start_time` (`both_sides_multi_unit` requires `>= 2` followable units per side).
- **Dual-Path Fast Settlement & Zero-Lag Wakeup**: Under visible `MANUAL`/`AUTO` controls (`not is_my_turn`), zero followable Overlay units (`raw == 0` or `tracked_alive == 0` on one or both camps) trigger termination in **`2.0s`** (`MATCH_END_TOTAL_ZERO_SEC = MATCH_END_SINGLE_CAMP_WIPE_SEC = 2.0`). Under `AutoModeState.HIDDEN` with missing units, `_probe_fast_settlement_banner()` invokes `detect_settlement_screen_banner()` (`draft_ocr_scanner.py`) every `0.45s` (`min_confidence = 0.45`) across bottom prompts and upper/center result banners (`<= 1.5s` settle), backed by a **`4.8s`** anti-flicker `HIDDEN` timeout (`MATCH_END_HIDDEN_ZERO_SEC = 4.8`) and `wait_for_match_end_or_timeout()` waking `ocr_worker` in `bootstrap.py`.
- **Cross-Validated Dual-Region OCR**: `AutoModeButtonDetector` inspects the bottom-left toggle ROI (`0.00..0.18W, 0.78..0.995H`) across Traditional Chinese, Simplified Chinese, and English (`MANUAL` / `AUTO` / `HIDDEN`) and cross-validates the bottom-right 6-portrait auto-skill bar (`0.50..0.995W, 0.925..0.998H`) whenever not confirmed `MANUAL`—reducing unintended clicks during Auto mode (`18/18` observed across `13` multi-theme + `5` 1080p60 clean offline recorded frames; external overlays such as livestream chat over the bottom-left corner return `HIDDEN`, avoiding false `AUTO` states while skipping automated bypass).
- **Bounded Retries, Single-Per-Turn Latch & Recovery Guards**: Limited to `BYPASS_TRIGGER_ATTEMPTS = 3`, `MAX_BYPASS_PER_TURN = 1`, `MAX_CONSECUTIVE_BYPASSES = 2`, `BYPASS_CLICK_COOLDOWN_SEC = 0.85s` click debounce, `BYPASS_POST_RESTORE_COOLDOWN_SEC = 10.0s` oscillation guard, and `MAX_TURN_RETRIES = 5`. If the button transitions directly from `TRIGGERING -> HIDDEN` into an immediate skill cutscene or stays `HIDDEN` behind extended animations past `BYPASS_RESTORE_WAIT_MAX_SEC = 3.0s`, `_pending_auto_restore` transitions/retains `RESTORING` up to `BYPASS_PENDING_RESTORE_MAX_SEC = 12.0s` (clicking to restore if `AUTO` reappears, or downgrading on timeout with a user warning). Interrupting mid-bypass via `F12`/`ESC` or manual Yellow/Green mode switches emits an explicit notice advising manual toggle inspection.

### 5.3 Type-Enforced Target Authority & Post-Join LLM RAM Reclamation
1. **Type-Level Separation (`DeterministicActionPlan` vs. `LLMAdviceResult`)**: `AITacticalManager._sync_turn_and_resolve_action` resolves skill and target via `TargetSelector` + `ShikigamiRepository` into `DeterministicActionPlan`, while `TacticalEngine.get_tactical_advice()` returns `LLMAdviceResult(advice, mode, is_fallback)` (normalized by `ModelLifecycleManager.run_llm_advice` under `llm_lock`)—structurally omitting `chosen_skill`, `target_slot`, and `target_is_enemy` so LLM text output cannot alter click targets. `AutoBattleExecutor.execute_turn_action` aborts single-target casts before clicking any skill button if no valid target coordinates resolve.
2. **Post-Join `unload_epoch` Race Guard & `Llama.close()`**: In `close_ui_sync()`, `reset_for_next_match()`, and `reset_to_blank()`, `AITacticalManager` joins worker threads, locks detector resets under `yolo_lock`, and waits for async AI workers to exit *before* sampling `models.get_epoch()` and invoking `unload_all(expected_epoch)`. `TacticalEngine.release()` invokes `llm.close()`, double `gc.collect()`, `torch.cuda.empty_cache()` + `ipc_collect()`, and Win32 `SetProcessWorkingSetSize(-1, -1)`—reclaiming **`2,746.7–2,747.5 MB`** private commit in `scripts/run_benchmarks.py` and **`2,756.34 MB` RSS reclaimed (peak `2,895.36 MB`**, `+0.30 MB` drift across 9 unloads on the `Windows 10` / `RTX 3080 Laptop` test host using offline recorded PvP streams; actual savings vary with GPU driver and OS memory state).

### 5.4 Mixed-DPI Physical Coordinate Projection (`automation/coordinate_mapper.py`)
$$
X_{\text{client}} = (x_0 + x_{\text{img}}) \cdot \frac{W_{\text{phys}}}{W_{\text{img}} + 2x_0}, \qquad
Y_{\text{client}} = (y_0 + y_{\text{img}}) \cdot \frac{H_{\text{phys}}}{H_{\text{img}} + 2y_0}
$$

Shared identically by `BattleOverlayUI` and `AutoBattleExecutor`, clamped inside the intersection of `GetClientRect` and `GetAncestor(hwnd, GA_ROOT)` across positive and negative secondary monitor origins (`x < 0`). Symmetric-only `crop_black_borders()` preserves full frames when single-side dark VFX appear, and smoothstep `win32_input.perform_humanized_click` emits a `35–50 ms` `MOUSEEVENTF_MOVE` hover stabilization pulse before clicking so wrist micro-shakes do not drop inputs (`mouse_takeover_px = 0.0`).

---

## 6. Threading Model & Synchronization Hierarchy

| Thread Name | Cadence / Trigger | Synchronization Boundary & Responsibility |
| :--- | :--- | :--- |
| **`MainThread` (Tkinter)** | `50 ms` UI drain + `.after(0)` | Sole owner of Tkinter widgets (`BattlePresenter` uses `_session_epoch`, `_overlay_generation`, thread-safe `needs_windows()`, `destroy_overlay()`, and lazy `BattleOverlayUI` import); `64`-bit `WS_EX_NOACTIVATE` bindings. |
| **`ocr_worker`** | `0.5s / 0.7s / 1.2s / 4.5s` (`0.6s` pending) | Pauses cleanly during `DemoSandboxWindow`; runs startup idle warmup, `8x4` motion-diff gating, dark-rescued `RapidOCR`, zero-lag `wait_for_match_end_or_timeout()`, and `reset_for_next_match()` on settlement/lobby detection. |
| **`BattleCoordinatorLoop`** | `0.20s` (ally) / `0.35s` (enemy) | Acquires `yolo_lock` around `YOLOv8n`, `onmyoji_spatial_addon`, `StateParser`, and `ActionBarDetector`; steps `AutoModeButtonDetector`, `Manual->Auto->Manual` state machine, and settlement probes; triggers post-join `unload_all(expected_epoch)`. |
| **`AsyncGemmaWorker`** | Turn edge (`>= 3.0s` cooldown) | Acquires independent `llm_lock` for advisory `LLMAdviceResult` reasoning without blocking deterministic execution or `0.20s` HUD refresh. |
| **`RedModeKillSwitch`** | `50 ms` `stop_event.wait` | Generation-guarded (`_monitor_gen`) daemon polling `F12` / `ESC` hotkeys (`50 ms` cadence); disarms `auto_battle_enabled` in user space and schedules asynchronous `MainThread` HUD teardown. |

---

## 7. Multi-Profile Standalone Packaging (`build_release.py` & `build_release.bat`)

1. **Automated Module Discovery (`37` Layered Modules — Source Code Hardening)**: `build_release.py` discovers all non-`__init__.py` modules under `src/onmyoji_helper/`, compiling **37/37 native `.pyd` extensions** (`Cython 3.3 + MSVC`, `docstrings=False`, `binding=False`, `c_line_in_traceback=False`, `/O2 /DNDEBUG`) on hardened/sandbox profiles to deter casual source inspection (not cryptographic protection), or freezing standard bytecode without Cython hardening on `standard-full`.
2. **Dual Release Profiles Security Separation**:
   - `hardened-full`, `hardened-lite` (`FORCE_LITE_ENGINE=1`, excludes `llama_cpp`), and `standard-full`: pass local `.env` strictly through `rewrite_packaged_dotenv()` against the **12-key runtime allowlist** (`PACKAGED_DOTENV_ALLOWED_KEYS`), bundle `best.pt` (+ `.gguf` into `data/models/` on full builds), request `--uac-admin`, and enforce **Zero-Log by default** (`ONMYOJI_LOG_LEVEL=WARNING` if opt-in enabled via `ONMYOJI_ENABLE_FILE_LOG=1`).
   - `eval-sandbox` (`dist/OnmyojiHelper_EvalSandbox_Win64.zip`, `133.85 MB` / `140,348,064 bytes` + `.sha256` checksum): ships **37/37 `.pyd` modules** (Source Code Hardening), **zero `.env`** (`.env.example` only), standard user privileges (no UAC), `data/demo_default.flag` zero-arg startup, `PIL.ImageGrab` guarded by `CaptureEngine.is_client_region_occluded()` (`WindowFromPoint` 5-point occlusion detection emitting `Target browser window occluded — bring YouTube window to front`) + CPU-only `RapidOCR` (stripping `746.2 MB` of unused CUDA/cuBLAS/TensorRT DLLs), weightless geometric unit fallback (`detect_weightless_combat_boxes`), Light/Theater/Dark YouTube viewport cropping (`crop_video_viewport`), and **Virtual Red Mode (`sandbox_virtual_mode=True`)** blocking all OS `SendInput` calls while rendering HUD virtual click reticles and live pipeline telemetry (`show_telemetry_strip=True`). Live release builds preserve `sandbox_mode=False` and `sandbox_virtual_mode=False`.
3. **Post-Build Verification Gate**: Audits root layout (`['OnmyojiHelper.exe', 'data']`), PE UAC manifest, `37/37` `.pyd` binaries with zero `.py` source files, `pywin32` binary presence, `.env` allowlist / zero-credential compliance, live **`OnmyojiHelper.exe --smoke-check`** (`exit code 0`), **Zero-Log by default** compliance (`0` `logs/` or `*.log` writes), and automatic `write_sha256_sidecar()` checksum generation.

---

## 8. Engineering Standards Alignment & Multi-Tier Test Governance

The controls and test tiers below are **self-mapped to ISO/IEC 25010, 27001, and 29119 concepts** as an internal engineering checklist (not formal compliance or third-party certification).

### 8.1 `ISO/IEC 25010` & `ISO/IEC 27001` Concept Mapping

| Concept Area | Architectural Realization & Observed Control |
| :--- | :--- |
| **ISO/IEC 25010 — Functional Suitability** | 7 packages organized across 3 dependency tiers (with composition-time lazy factory wiring in the evaluation sandbox UI; `37` packaged modules) with AST-guarded `infra/` and `domain/` boundaries, `TacticalEngineProtocol` DI, type-enforced `DeterministicActionPlan` / `LLMAdviceResult` separation, and non-destructive spatial add-on around `StateParser`. |
| **ISO/IEC 25010 — Performance Efficiency** | `2.470 ms` synthetic E2E P50 (`scripts/run_benchmarks.py`), `13.13 ms` recorded-frame GPU E2E P50 (`0.05 ms` spatial add-on P50, `0.41%–0.66%` projected 4-FPS CPU across 105 offline recorded frames on RTX 3080 Laptop; `0.3906 ms/poll` isolated diff gate = `0.0326%` single-core), and `2,746.7–2,747.5 MB` private commit / `2,756.34 MB` RSS reclaimed (peak `2,895.36 MB`, `+0.30 MB` 9-cycle drift on test host). |
| **ISO/IEC 25010 — Reliability & Fault Tolerance** | Actionable `is_my_turn` calibration, symmetric drift self-healing, `COMBAT_CONFIRM_FRAMES = 2` pre-battle lock, `AutoModeState.HIDDEN` cutscene immunity & fast settlement (`<= 1.5s` banner / `4.8s` `HIDDEN` / `2.0s` Overlay wipe), `Manual -> Auto -> Manual` recovery (`10.0s` post-restore cooldown, `1/turn` latch, `TRIGGERING -> HIDDEN`, `12s` `pending_auto_restore`, and explicit interrupt warnings), epoch-guarded async LLM cancellation, `WindowFromPoint` browser occlusion detection, pre-click single-target validation, `_overlay_generation` stale-draw guard, `MAX_TURN_RETRIES = 5` circuit breaker, `50 ms` polling kill-switch + async HUD teardown, and 0-VRAM rule fallback. |
| **ISO/IEC 25010 — Maintainability & Portability** | `Ruff` + `Mypy` (`45` source files + `test_zero_regression_guards.py`, `0` errors), lazy `BattleOverlayUI` / `(ImportError, NotImplementedError, OSError)` platform guards for stub-free non-Win32 test collection, pinned `rapidocr-onnxruntime==1.4.4`, and cross-platform `--demo` sandbox. |
| **ISO/IEC 27001 & OWASP — Credential Isolation** | Untracked `.env`, 12-key `PACKAGED_DOTENV_ALLOWED_KEYS` filter, zero-credential `eval-sandbox` Dual Release Profile with `.sha256` verification artifact, Cython `.pyd` Source Code Hardening (not cryptography), frozen **Zero-Log by default** runtime policy (`ONMYOJI_ENABLE_FILE_LOG=1` opt-in), conditional UAC, and `%APPDATA%` lightweight XOR obfuscation (not encryption; see [SECURITY.md](../SECURITY.md)). |

### 8.2 Five-Tier Software Testing Strategy (Self-Mapped to `ISO/IEC/IEEE 29119` Concepts)

1. **Tier 1 — Deterministic Domain & Symbolic Unit Suite** (`test_draft_engine.py`, `test_draft_fsm.py`, `test_repository_and_action_bar.py`, `test_coordinate_mapper.py`, `test_target_and_executor.py`): Checks Traditional/Simplified canonicalization, mirror-legal XMind availability masks, viability decay, `125%` DWM DPI projection, skill-first dispatch, single-target pre-click abort when unmapped/dead, type-enforced `LLMAdviceResult` safety, and AST layer boundaries.
2. **Tier 2 — Noisy Synthetic CV Regression** (`test_spatial_tracker.py`, `test_vision_synthetic_regression.py`): Injects `±4 px` Gaussian jitter, mid-match KOs with camera pans, `3.0s` occlusion blackouts, flashbangs, busy `slot_1` backgrounds, `16:10` shifted 4-skill bars, and dark-frame OCR crops.
3. **Tier 3 — 6th-Unit Add-On, Yellow 0-HUD, Auto-Bypass & Lifecycle Integration** (`test_onmyoji_and_bypass.py`, `test_battle_lifecycle_and_red_loop.py`): Covers 3-check back-row Onmyoji stripping & U-arc coordinate inference, `0.72R` 6th-unit ActionBar learning, 2-char badge normalization across all 6 protagonists + swaps, Yellow 0-HUD `_overlay_generation` teardown, `AutoModeButtonDetector` (`Manual` EN/TC + 6-portrait auto-bar override), full `Manual -> Auto -> Manual` state machine + `pending_auto_restore` 12s timeout + `F12`/Yellow/Green manual-restore warnings + `MAX_CONSECUTIVE_BYPASSES = 2` cap, `llm_lock`-guarded `has_active_gpu_llm()`, epoch-guarded `Llama.close()`, and 10-match loop stability.
4. **Tier 4 — E2E Pipeline, Live-Bug Regressions, HR Virtual Red Isolation, Zero-Regression Guards, Zero-Log Policy, Cross-Platform & Offline Recorded Stress** (`test_e2e_pipeline.py`, `test_dual_track_and_demo.py`, `test_live_bug_regressions.py`, `test_eval_sandbox_virtual_red.py`, `test_zero_regression_guards.py`): Runs `1280x720` E2E + `16:9` golden regression + live-bug regression checks + Virtual Red / DWM / weightless-CV / telemetry-strip / async LLM cancellation / browser occlusion & Linux compatibility checks (`sandbox_virtual_mode=True` hard-blocking `SendInput` & `click_normalized_point`, Light/Theater/Dark browser viewport cropping, OCR `ImportError` degradation, and virtual HUD reticles) + 19 cross-platform boundary & state-watchdog guards (negative-origin multi-DPI math, cutscene immunity, fast settlement, portrait-flicker immunity, single-per-turn bypass cooldown, and cache retention) — **`133/133` passing tests across `14` test modules, `84.00%` scoped core coverage across `4,574` statements** (excluding `ui/`, `app/`, Win32 wrappers, and `llm_engine.py` per `pyproject.toml`), frozen Zero-Log by default checks, benchmark stress-preservation & batched idle-CPU tests, `.env` allowlist & `.sha256` sidecar checks, `--demo` / `--smoke-check` subprocesses (`stdout`+`stderr` `TclError` handling), and local offline recorded + real YouTube PvP stream runs ([BENCHMARKS.json](BENCHMARKS.json)).
5. **Tier 5 — Clean-Environment Headless CI Gate** (`.github/workflows/ci.yml`): Enforces `Ruff`, `Mypy`, and `Pytest >= 70%` scoped core coverage on GitHub Actions runners without `.env`, `best.pt`, `ultralytics`, `torch`, `rapidocr`, or `llama_cpp` (`133 passed / 84.06%` simulated `windows-latest` CI; `102 passed / 10 skipped` at `82.90%` in stub-free Headless Linux simulation).

---

## 9. Design Trade-offs & Known Limitations

- **Windows Desktop & Fixed-Aspect UI Dependency**: Window capture (`BitBlt`), DWM DPI coordinate mapping, `WS_EX_NOACTIVATE` overlays, and `SendInput` automation target Windows `10/11`. Perception ROIs are tuned for `16:9` and `16:10` game viewports with unobstructed corners; external overlays (such as livestream chat in the bottom-left corner) cause `AutoModeButtonDetector` to return `HIDDEN`, preventing false `AUTO` triggers while disabling automated toggle recovery.
- **Small `YOLOv8n` Training Set (`16` Scenes / `20` Validation Boxes)**: `best.pt` (`99.5% mAP@50` on the `20`-box checkpoint validation split) reflects a limited personal training corpus; unseen ornate skins, extreme particle VFX, or knockouts exceeding the `3.5s` grace window can still drop slot tracks.
- **User-Space Polling Safety (Not Hard Real-Time)**: The `F12`/`ESC` emergency stop polls on a **`50 ms` loop (`stop_event.wait(0.05)`)** and triggers asynchronous Tkinter `MainThread` HUD teardown; end-to-end stop latency depends on Windows thread scheduling and UI event queues. Likewise, `Manual -> Auto -> Manual` stall bypass depends on visual OCR state polling and enforces a bounded `12.0s` `pending_auto_restore` cap before delegating recovery back to the user.
- **Host- and Driver-Dependent Memory Reclamation**: Reclaimed private commit (`~2.75 GB`) and working-set reduction (`2.1 MB`) depend on Windows virtual-memory trimming, CUDA driver behavior, and active workloads on the tested `RTX 3080 Laptop` / `Windows 10` system.
- **Scoped Test Coverage vs. Full-App Coverage**: CI `84.00%` (`133/133` on Windows; `102 passed / 10 skipped` at `82.90%` in stub-free Headless Linux simulation) coverage measures the core `domain/`, `decision/`, `vision/`, `automation/`, and sync modules (`4,574` statements) while omitting GUI, OS capture/input, and GGUF loaders ([pyproject.toml](../pyproject.toml)); unfiltered full-repository coverage across all modules is **`72.24%` (`6,754 / 9,350` statements)**. Non-Win32 environments skip Win32-coupled tests cleanly via `sys.platform` and `pytest.importorskip("win32gui")` with zero custom stubs.
- **Source Code Hardening vs. Cryptography**: Cython `.pyd` binaries (`Source Code Hardening`) and `%APPDATA%` NumPy XOR cache obfuscation deter casual inspection, not determined reverse engineering.
