# System Architecture Guide

This guide documents the unidirectional 7-layer modular architecture, rule-based decision-tree formulations, verifiable `YOLOv8n` training & anti-drift spatial tracking pipeline, high-recall draft OCR & semantic matching, dual-path radial-bezel skill-bar geometry, deterministic local LLM memory reclamation, mixed-DPI coordinate projections, and multi-profile binary packaging workflow of **Onmyoji Tactical Helper**.

---

## 1. Unidirectional 7-Layer Modular Architecture

The codebase enforces a strict unidirectional dependency graph (`app / ui` $\to$ `decision / vision / automation` $\to$ `domain / infra`). Core semantic matchers, symbolic decision engines, finite-state machines, and spatial trackers remain decoupled from Win32 window handles, GDI surfaces, and Tkinter widgets—enabling deterministic, sub-second CI verification on headless runners.

```mermaid
flowchart LR
    App["app/\nbootstrap · mode_controller · battle_coordinator"]
    UI["ui/\nmain_window · tactical_panel · hud_overlay · demo_sandbox"]
    Dec["decision/\ndraft_fsm · draft_engine · target_selector · llm_engine"]
    Vis["vision/\nspatial_tracker · turn_detector · action_bar · draft_ocr_scanner"]
    Auto["automation/\ncoordinate_mapper · safety_guard · battle_executor"]
    Dom["domain/\nmodels · draft_matcher · public_demo_data · shikigami_repository"]
    Inf["infra/\nenv_loader · logger_setup · win32_* · capture_engine · sheets_sync_store · model_lifecycle (Protocol DI)"]

    App --> UI & Dec & Vis & Auto & Dom & Inf
    UI --> Dec & Dom & Inf
    Dec --> Dom & Inf
    Vis --> Dom
    Auto --> Dom & Inf
```

### Key Architectural Invariants
1. **Zero Import-Time Side Effects**: Process DPI awareness, OpenMP/BLAS thread-pool caps, runtime logging, and neural runtimes (`RapidOCR`, `YOLOv8n`, `Gemma-4`) are never initialized at module import time; all runtime wiring is deferred to `bootstrap.run_application()` or lazy per-engine initialization.
2. **Unidirectional Dependency Inversion for `ModelLifecycleManager` (`infra/model_lifecycle.py`, `infra/win32_privilege.py`)**:
   - `ModelLifecycleManager` defines a minimal `TacticalEngineProtocol` and receives `engine_factory` via constructor injection from `app/bootstrap.py` and `app/battle_coordinator.py`, eliminating any upward import into `decision/llm_engine.py`. Working-set trimming (`trim_process_memory()`) resides in `infra/win32_privilege.py` (re-exported by `decision/llm_engine.py` for caller compatibility).
   - Both `infra/` and `domain/` are enforced by an AST import-boundary test (`test_infra_and_domain_enforce_unidirectional_import_boundaries`) guaranteeing zero upward imports from `decision/`, `vision/`, `automation/`, `ui/`, or `app/`.
3. **Dual-Track Configuration Isolation (`infra/env_loader.py`)**:
   - **Private Cloud Track**: When an untracked `.env` file (`<project_root>/.env` or `<exe_dir>/data/.env`) defines `ONMYOJI_SHEET_*` and `ONMYOJI_AUTH_CSV_URL`, `SheetsSyncStore` synchronizes the full **1,128-entry alias dictionary and 251 shikigami combat tag profiles** from external Google Sheets into a local AppData cache obfuscated via vectorized NumPy XOR (`np.bitwise_xor`, ~50x faster than Python byte loops), while `AuthService` validates the hardware SHA-256 Machine ID (`wmic csproduct get uuid` with `Cryptography\MachineGuid` fallback for Windows 11 24H2+).
   - **Public Sandbox Track**: When `.env` is absent (default after `git clone`) or `--demo` is passed, the application skips UAC elevation and network sync, loading the self-contained sandbox dataset (`domain/public_demo_data.py`: **27 sample aliases, 13 unit combat profiles, and 2 playbooks**) into `ShikigamiRepository` and `DemoSandboxWindow`.
3. **Pure-Domain Semantic Matching & Bounded Tag Resolution (`domain/draft_matcher.py`, `domain/shikigami_repository.py`)**:
   - `ShikigamiDraftMatcher` canonicalizes Traditional/Simplified Chinese OCR input via `multi_short_map` and dual-key `rarity_variant_lookup` (`(prefix, orig_or_cleaned_base) -> canonical Traditional short`), preventing Simplified tokens (e.g., Simplified variants of `SP Enma` / `SP Momiji` / `SP Enmusubi` tokens) from leaking into XMind lookups, FSM deduplication, or combat tag tables. It guards single-character short names against false substring collisions via exact-match and rarity-prefix precedence (`SP`/`SSR`), and performs bounded edit-distance-1 rescue against OCR glyph confusion without leaking domain tables into `vision/`.
   - `ShikigamiRepository` wraps exact dictionary lookup, exact alias resolution, and length-descending root containment (`len >= 2`, overlap ratio $\ge 0.33$, excluding generic rarity prefixes) in `@lru_cache(maxsize=512)` (`P50 < 0.001 ms`), dynamically injecting `known_ocr_tokens` into `DraftOcrScanner`, and defaults unlisted/newly released units to `"suggested_skill": "S3"` so fallback resolution prefers active skills (`S3 -> S2 -> S4 -> S1`) over basic attacks.
4. **Frozen Zero-Log Runtime Policy (`infra/logger_setup.py`)**:
   - `should_enable_file_logging()` disables disk log directory creation (`logs/`) and `RotatingFileHandler` completely by default whenever `getattr(sys, "frozen", False)` is `True` (attaching `logging.NullHandler()` when `sys.stdout is None`). Operators can explicitly opt in to diagnostic disk logging via `ONMYOJI_ENABLE_FILE_LOG=1` (with hardened profiles pre-setting `ONMYOJI_LOG_LEVEL=WARNING` so opt-in logs remain minimal). Developer source runs retain rotating file logs under `logs/app_runtime.log` by default unless `ONMYOJI_DISABLE_FILE_LOG=1` is set.

---

## 2. Rule-Based, Dependency-Aware XMind Decision Tree (`decision/draft_engine.py`)

Competitive PvP drafting playbooks are structured as a rule-based, dependency-aware counter-pick tree partitioned by the opponent's Ban root:
- **Ally Lineup $M = (m_0, m_1, m_2, m_3, m_4)$** is modeled as a **strictly ordered 5-step counter-chain backbone**.
- **Opponent Lineup $O = \{o_1, \dots, o_5\}$** is modeled as an **order-invariant opening formation set**, eliminating combinatorial noise when opponents permute their first three picks.

### 2.1 Per-Side Availability Masks (Mirror-Legal PvP Rules)
Let $b_{\text{opp}}$ and $b_{\text{my}}$ denote banned cards, and let $P_{\text{my}}, P_{\text{opp}}$ denote revealed picks. Because *Onmyoji* PvP allows both sides to draft identical shikigami in mirror matchups (unlike MOBA exclusive picks), ally recommendations and opponent predictions enforce **strictly decoupled per-side exclusion masks**:

$$
U_{\text{my}} = \{b_{\text{opp}}, b_{\text{my}}\} \cup P_{\text{my}}, \qquad
U_{\text{opp}} = \{b_{\text{opp}}, b_{\text{my}}\} \cup P_{\text{opp}}
$$

Candidate $c$ for ally recommendation must satisfy $c \notin U_{\text{my}}$ (allowing mirror picks already chosen by the opponent), while candidate $c$ for opponent/mirror prediction must satisfy $c \notin U_{\text{opp}}$ (allowing mirror predictions already chosen by our team).

### 2.2 Branch Weighting & Ban-Driven Viability Decay
For any playbook branch $(M, O)$ evaluated at draft step $k = |P_{\text{my}}|$, its composite branch weight $W_{\text{branch}}$ combines ordered ally prefix adherence $S_{\text{backbone}}$, unordered opponent precision/recall $S_{\text{opp}}$, Ban-root affinity $\mu_{\text{ban}}$, and an endgame viability decay factor $\gamma_{\text{viability}}$:

$$
W_{\text{branch}} = \left( S_{\text{backbone}}(M, P_{\text{my}}) + S_{\text{opp}}(O, P_{\text{opp}}) \right) \cdot \mu_{\text{ban}} \cdot \gamma_{\text{viability}}
$$

Whenever unpicked core cards in $R_{\text{my}} = M \setminus P_{\text{my}}$ have been banned ($n_{\text{ban}}$), $\gamma_{\text{viability}}$ applies exponential decay so broken branches yield to intact pivot branches, while opponent picks of shared mirror cards incur zero penalty (`penalty_my_stolen_per_card = 1.0`, `pred_dead_taken_penalty = 1.0`):

$$
\gamma_{\text{viability}} = (0.12)^{n_{\text{ban}}} \cdot \eta_{\text{next}} \cdot \eta_{\text{opp\_ban}}
$$

where $\eta_{\text{next}} = 0.35$ if the immediate next slot $m_k \in U_{\text{my}}$ (else $1.0$), and $\eta_{\text{opp\_ban}} = 0.55$ if $O \cap \{b_{\text{opp}}, b_{\text{my}}\} \neq \emptyset$ (else $1.0$).

### 2.3 Top-Tier Quadratic Sharpening & Mirror Detection
Branches within $50\%$ of the dominant weight $W_{\max}$ are aggregated via quadratic sharpening:

$$
S(c) = \sum_{i \in \mathcal{T}_c} W_i \cdot \left(\frac{W_i}{W_{\max}}\right)^2
$$

Simultaneously, a parallel **Mirror / Copycat Detector** evaluates $P_{\text{opp}} \cap \text{set}(M)$ across recorded ally backbones (boosted by $+35.0$ per Turn-1/2 opener match). When mirror weight dominates or reaches $\ge 85\%$ of standard opponent-column weight with $\ge 2$ hits, the engine emits a Mirror-Match alert and predicts the opponent's remaining cards directly from our own $M$ chain.

---

## 3. Verifiable `YOLOv8n` Detector, Anti-Drift 2D Affine Tracking & Multimodal Perception (`vision/`)

### 3.1 `YOLOv8n` Dataset Split, Hyperparameters & Validation Evidence
All training records and evaluation curves are archived in [`docs/model_artifacts/`](model_artifacts/) ([args.yaml](model_artifacts/args.yaml), [results.csv](model_artifacts/results.csv), [labels.jpg](model_artifacts/labels.jpg), [BoxPR_curve.png](model_artifacts/BoxPR_curve.png), [BoxF1_curve.png](model_artifacts/BoxF1_curve.png)). Binary `.pt` weights and raw game frame datasets remain excluded from Git via `.gitignore`.

- **Dataset & Validation Split Disclosure**: Because *Onmyoji* 5v5 PvP takes place on a fixed-perspective isometric battle stage, transfer learning from `yolov8n.pt` (`5.9 MB`, `imgsz=640`, `batch=4`, `150 epochs`, `110.1s` CUDA wall time) was trained on **16 annotated 5v5 combat scenes (`121` unit bounding boxes: `62 enemy`, `59 ally`)** and evaluated on a **validation split (`20` unit bounding boxes: `10 enemy`, `10 ally`)**. Note that this validation split was also used to select the best checkpoint (`best.pt`), rather than serving as an independent held-out test set.
- **Augmentation Pipeline**: `auto_augment=randaugment`, `mosaic=1.0` (`close_mosaic=10`), `erasing=0.4`, HSV color perturbation (`hsv_h=0.015`, `hsv_s=0.70`, `hsv_v=0.40` for intense ultimate lighting), geometric translation/scaling (`translate=0.10`, `scale=0.20`), and horizontal flip (`fliplr=0.50`).
- **Peak vs. Final Checkpoint Metrics ([results.csv](model_artifacts/results.csv))**:
  - **Peak Checkpoint — Epoch 98 (`best.pt`)**: `mAP@50 = 99.5%` (`0.9950`) · `Precision = 89.0%` (`0.88982`) · `Recall = 93.5%` (`0.93525`) · `mAP@50-95 = 60.1%` (`0.60071`)
  - **Final Epoch — Epoch 150 (`last.pt`)**: `mAP@50 = 94.4%` (`0.9436`) · `Precision = 95.9%` (`0.95944`) · `Recall = 87.4%` (`0.87447`) · `mAP@50-95 = 52.2%` (`0.52177`)

![YOLOv8n Validation Confusion Matrix](model_artifacts/confusion_matrix.png)

### 3.2 Actionable Turn-UI Calibration, Anti-Drift RANSAC Affine + Exact DP Tracking & `3.5s` Occlusion Continuity
During match entry and 5v5 combat, VS transition banners, stationary camera pauses during opening pre-emptive animations, mid-match knockouts (`< 5` surviving units), `±4 px` bounding-box jitter, and multi-second ultimate blackouts challenge naive frame-by-frame trackers:

1. **Deterministic Actionable Turn-UI Baseline Calibration (`AITacticalManager`)**: Rather than relying on frame-velocity heuristics that can be fooled when opening pre-emptive skill cutscenes briefly pause on a tilted camera angle, `AITacticalManager` triggers clean `StateParser.reset_baseline()` initialization directly on **`TurnDetector.is_my_turn == True`** (when the bottom-right skill bar renders, guaranteeing opening cutscenes have finished and the camera sits in the canonical combat view). If the opponent acts first (`is_my_turn == False` past the `3.5s` opening buffer), `AITacticalManager` opens in `provisional` mode and executes a **mandatory `reset_baseline()` hard recalibration** on the very first `is_my_turn == True` frame.
2. **Symmetric 5-Unit Formation Validation, Uniform DP, Revival Rescue & Partial-Camp Drift Self-Healing (`StateParser` + `AITacticalManager`)**:
   - Both enemy and ally camps symmetrically validate and refresh 5-unit formation baselines with horizontal gap-ratio coherence (`gap >= 0.03w`, `max_gap / min_gap <= 3.5` normal or `<= 2.8` when a KO slot expired past `3.5s`, rejecting clustered summons paired with 4 survivors) and exclude confirmed-KO slots (`missing >= 3.5s`) during Pass 1 so dead slots cannot steal live detections.
   - Exact **`O(5·K)` order-preserving dynamic programming** uses a **uniform per-slot skip penalty** (`max(radius) + 1.0`) so wider outer-slot association radii (`0.115w`) cannot outbid closer center-slot matches (`0.075w`). Rigid camera-pan pre-alignment (`< 5` surviving units) precedes DP assignment, and an order-consistent Pass 2 (`min(slot_radius * 0.65, 0.065w)`) re-acquires genuinely revived or `> 3.5s`-occluded units on leftover detections without breaking left-to-right slot monotonicity.
   - On subsequent ally turns, both full-5 drift checks (`mean > 0.025w` or `peak > 0.045w`) and partial-camp residual/unmatched monitors (`_self_heal_partial_camp_drift`) reset only the drifted camp cleanly in-place without disturbing the healthy camp.
3. **Sanity-Bounded RANSAC 2D Partial Affine Solve**: Whenever at least 3 matched active (within-grace, non-defeated) correspondences are present on frame $t$, `cv2.estimateAffinePartial2D` (RANSAC, sanity-clamped scale & rotation bounds) solves the 4-DoF transformation matrix $\mathbf{H}_t \in \mathbb{R}^{2 \times 3}$, projecting occluded unit positions $\hat{p}_k^{(t)}$:

$$
\hat{p}_k^{(t)} = \mathbf{H}_t \begin{bmatrix} p_{k,x}^{(0)} \\ p_{k,y}^{(0)} \\ 1 \end{bmatrix}
$$

4. **Velocity-Adaptive EMA & `3.5s` Occlusion Continuity**: Both ally and enemy camps maintain velocity-adaptive exponential moving average positions (`smooth_pos_my`, `smooth_pos_opp`), suppressing static jitter (`> 35%` reduction) while tracking genuine camera pans responsively (`P50 = 0.242 ms`). Units temporarily hidden by ultimate VFX ($\Delta t < 3.5\text{ s}$) recover via $\hat{p}_k^{(t)} \to \text{EMA}_k \to p_k^{(0)}$, maintaining `100%` slot retention (`< 10 px` mean error under `±4 px` jitter + dropouts) before transitioning defeated units ($\Delta t \ge 3.5\text{ s}$) to `alive = False`.

### 3.3 Dual-Path Radial-Bezel Skill-Bar Verifier (`TurnDetector`), `ActionBarDetector` & High-Recall `RapidOCR` Pipeline
- **`TurnDetector` (`vision/turn_detector.py`)**:
  - **High-Recall Turn Confirmation & Clean Cross-Match Resets**: Applies `CLAHE` (`clipLimit=2.5`), `HoughCircles` across `SKILL_BAR_ROI` (resolution-adaptive `param2` scaled cleanly down to `34` on compact `roi_h < 110` windows), 16-point circumferential Sobel verification (`>= 7/16` samples with $\|\nabla I\| \ge 32.0$), and pairwise horizontal alignment (`r_diff <= 12%`, `y_diff <= 8%`, resilient even when 1 of 3 buttons is VFX-occluded). `reset_cache()` explicitly clears `is_turn_confirmed`, turn timers, lockout state, and `locked_skill_mode` across match transitions.
  - **Dual-Path Leftmost 4th-Skill (`slot_1`) Verification & Live `16:10` Sync**: Reuses horizontally aligned circles already found by full-bar `HoughCircles` (gated by 32-pt radial-aligned Sobel dot-product $|\nabla I \cdot \hat{n}| / \|\nabla I\| \ge 0.62$) and supplements them with a vectorized geometry-guided radial bezel probe extrapolated from the live `(row_cy, row_r, pitch_dx)` of the right-side buttons across `x: 0.62..0.80`—rescuing dim/low-contrast and `16:10` aspect-shifted 4th skills while rejecting bright textured backgrounds (`68/68` multi-resolution real-frame audit, `0` false positives). `get_effective_physical_slots()` exposes the live detected `slot_1` circle geometry so both `BattleOverlayUI` and `AutoBattleExecutor` align to actual `16:10`-shifted buttons.
  - **Dynamic `3 ↔ 4` Transitions, `0.15s` Grace Retention & Circular-Mask HSV**: Uses 2-frame anti-flicker voting (plus `invalidate_skill_mode()` clearing cached ROI diffs on back-to-back ally turn switches) and monitors both full-bar and left-quarter (`[:, :16]`) ROI diffs so `slot_1` transitions are never frozen by static caching. During `0.15s` `DEACTIVATION_GRACE` VFX flickers while `is_turn_confirmed` remains `True`, `detect_available_skills()` preserves `_last_confirmed_skill_states` rather than collapsing spuriously to basic attacks. Inside each button, circular-core HSV (`r <= 20` on `64×64`) preserves colored-skill thresholds while rescuing bright monochrome/ink active skills with lit outer golden bezels (`rim_v >= 120`, `rim_s >= 45`).
- **`ActionBarDetector` (`vision/action_bar_detector.py` & `AITacticalManager`)**:
  - Locks all 5 ally prep portraits (`len(cur_my_draft) == 5` guard) atomically under `yolo_lock` at 5-pick lockup, never recapturing mid-battle. Below `CONF_THRESHOLD = 0.15`, `identify_active_turn()` strictly returns `UNKNOWN_SHIKIGAMI` (never leaking top-scoring slot names); in the weak `[0.15, 0.32)` band, a Top1-vs-Top2 distinct-shikigami separation check (`LOW_CONF_MIN_MARGIN = 0.045`) rejects flat low-similarity 6th-unit Onmyoji protagonist turns without blocking genuine distinct matches or duplicate-shikigami lineups.
- **`DraftOcrScanner` & `DraftStateMachine` (`vision/draft_ocr_scanner.py`, `decision/draft_fsm.py`)**:
  - Uses high-recall DBNet + recognizer thresholds (`det_thresh=0.14`, `det_unclip_ratio=2.0`, `det_limit_side_len=1440`, `text_score=0.25`, non-spinning ORT sessions), unified full-width upper-board scanning (`x: 0.01..0.99`, zero ally blind zone), adaptive ROI height scaling (`400px` upscale / `1:1` native / `440px` `INTER_AREA` downscale), uniform 4-zone dark-frame rescue, semantic-anchor Ban-phase side splitting, world-chat summon marquee filtering (extending left-side top-marquee filtering into the post-5-pick window whenever `len(my_draft) < 5`), merged-first vertical box assembly, `8×4` local-grid motion-diff gating, widened combat settlement ROI (`x: 0.22..0.99`, capturing centered Victory/Defeat banners without horizontal bisection), `25s` Post-5-Pick Extra-Ban scanning, and dual sliding-window two-tier voting (`3.0s` draft window; `10.0s` settlement window bypassing static skip with `0.6s` rapid follow-up polling in `ocr_worker`).
  - `DraftStateMachine` delegates token resolution to `ShikigamiDraftMatcher`, sorts ally OCR detections right-to-left (`_sort_ally_ocr_right_to_left`, matching `Slot 1 -> Slot 5` pick order on multi-pick frames), prunes subsumed vertical Ban fragments, shields mid-draft Picks 1..4 from corner Ban-badge false resets whenever board picks remain visible, enforces empty-frame `IDLE_SLEEP_TIMEOUT` / `PARTIAL_DRAFT_TIMEOUT` transitions and Simplified lobby detection, synchronizes `consume_match_ended()` on 8s no-detection battle exit, and supports `3.5s` in-place Ban and Pick upgrades when an initial clipped or missing-rarity detection refines on subsequent frames.

---

## 4. Mixed-DPI Coordinate Projection, Deterministic LLM Lifecycle & Fail-Safe Guardrails

```mermaid
stateDiagram-v2
    [*] --> Green: Default Startup (0 MB VRAM / 0 MB LLM RAM)
    Green --> Yellow: Click Status Dot (Arm Mode; Load on 5-Pick Entry)
    Yellow --> Red: Click Status Dot (Arm SafetyGuard + Restore GA_ROOT Focus)
    Red --> Yellow: F12 / ESC (<50ms) Emergency Stop or 5-Retry Circuit Breaker (Keep HUD)
    Yellow --> Yellow: Match End (8s Settle / OCR Reset -> Llama.close() + Free RAM/VRAM)
    Red --> Green: Click Status Dot (Stop Threads + Llama.close() + Free RAM/VRAM)
    Yellow --> Green: Close Tactical Panel or Cycle Dot (Llama.close() + Free RAM/VRAM)
```

### 4.1 Deterministic Target Authority & Post-Join LLM Memory Reclamation (`decision/target_selector.py`, `decision/llm_engine.py`, `infra/model_lifecycle.py`)
1. **Strict Deterministic Target & Skill Authority**: Deterministic `TargetSelector` + `ShikigamiRepository` owns **100% exclusive authority** over `chosen_skill` and `target_slot` (filtering named alive units first, falling back cleanly to alive placeholder units rather than clicking dead `Slot 1`, and sorting fallbacks by lowest numeric combat priority). `BattleContextBuilder` separates camp-neutral `"recommended_target"` from `"enemy_target"` (never placing ally buff targets under `"enemy_target"`), and `TacticalEngine` operates strictly in advisory mode for concise Traditional Chinese UI commentary—never overriding `chosen_skill` or `target_slot` even from LLM JSON output.
2. **Lazy Match-Scoped Loading**: Application startup in Green Mode and pre-draft Yellow/Red standby keep local LLM RAM at `0 MB`; `YOLOv8n` and `Gemma-4 Q4_K_M GGUF` load lazily during the VS transition upon 5-pick lock.
3. **Explicit `Llama.close()` + OS Working-Set Trim**: `TacticalEngine.release()` explicitly invokes `llm.close()` (`self._stack.close()` fallback) to unmap GGUF memory-mapped pages and destroy C++ KV-cache/CUDA contexts immediately, followed by double `gc.collect()`, `torch.cuda.empty_cache()` + `ipc_collect()`, and Win32 `SetProcessWorkingSetSize(-1, -1)` (`infra/win32_privilege.py`)—reproducibly measured across a warm-up + multi-cycle benchmark via `python scripts/run_benchmarks.py` ([docs/BENCHMARKS.json](BENCHMARKS.json)), dropping private commit from `3,753.5 MB -> 1,007.2 MB` (`2,746.3 MB` reclaimed; working set `1,661.6 MB -> 2.2 MB`) in Cycle 1 and `3,755.5 MB -> 1,009.4 MB` (`2,746.1 MB` reclaimed; working set `1,583.6 MB -> 2.1 MB`) in Cycle 2 with zero cross-match memory creep (also verified across 10 consecutive load/infer/unload cycles in `test_ten_consecutive_match_cycles_model_load_infer_unload_zero_leak`).
4. **Post-Join `unload_epoch` Concurrency Safety**: `ModelLifecycleManager` maintains a monotonic `_lifecycle_epoch` bumped on every `ensure_loaded()`. In `AITacticalManager` (`close_ui_sync()`, `reset_for_next_match()`, and `reset_to_blank()`), `battle_thread.join()`, detector resets under `yolo_lock`, and `_wait_for_ai_reasoning_idle()` complete *before* sampling `models.get_epoch()` and invoking `unload_all(expected_epoch)` under `not self.is_active_session`—preventing concurrent startup `ensure_loaded()` epoch bumps from leaking `~2.7 GB` RAM/VRAM while still protecting newly started matches against stale cleanups.

### 4.2 Unified DWM DPI & Dark-Frame-Safe Letterbox Projection (`CoordinateMapper`, `CaptureEngine`)
On displays with Windows DWM scaling (e.g., `125%` or `150%`), GDI `BitBlt` against a non-DPI-aware application surface captures logical buffer dimensions $(W_{\text{cap}}, H_{\text{cap}})$ before `CaptureEngine.crop_black_borders()` strips genuine symmetric letterbox/pillarbox bars or uniform DWM margins $(x_0, y_0)$, whereas `GetClientRect` under our Per-Monitor DPI v2 process returns physical client pixels $(W_{\text{phys}}, H_{\text{phys}})$. Asymmetric dark-cutscene or bottom-dark ultimate frames that do not match symmetric letterbox/pillarbox or uniform DPI scaling geometry are kept uncropped so `CoordinateMapper` never infers spurious `1.2x+` DPI scale ratios.

Both `BattleOverlayUI` and `CoordinateMapper` invoke `project_cropped_to_physical_client`, computing exact DWM scale factors from the uncropped capture frame $W_{\text{cap}} = W_{\text{img}} + 2x_0$:

$$
X_{\text{client}} = (x_0 + x_{\text{img}}) \cdot \frac{W_{\text{phys}}}{W_{\text{img}} + 2x_0}, \qquad
Y_{\text{client}} = (y_0 + y_{\text{img}}) \cdot \frac{H_{\text{phys}}}{H_{\text{img}} + 2y_0}
$$

Screen coordinates are translated via `ClientToScreen` and clamped within the intersection of the client rect and `GetAncestor(hwnd, GA_ROOT)` root window bounds—preserving 1:1 alignment across `16:9`, `16:10` (`1920×1200`), and negative-coordinate multi-monitor setups.

### 4.3 Skill-First 2-Step Dispatch, Partial-Click Retry Accounting & `F12` / `ESC` Guardrails
- **Smooth Cursor Interpolation & Hover Re-Anchoring**: `win32_input.perform_humanized_click` interpolates cursor motion across `3–5` smoothstep slices (`SetCursorPos`), emits a zero-delta `MOUSEEVENTF_MOVE` hover stabilization pulse (`35–50 ms`), and re-anchors onto `(target_x, target_y)` prior to `SendInput` button dispatch so minor wrist micro-shakes never drop a click. Focus reclamation from helper UI windows is rate-limited (`3.0s` cooldown) and yields whenever the cursor rests over a helper window (while mode/combat startup uses explicit `force_reclaim_from_self=True`).
- **Skill-First 2-Step Dispatch & Passive-Aware Fallback (`S3 -> S2 -> S4 -> S1`)**: Single-target skills, enemy AoE, and ally AoE execute in **Skill-First -> Target-Second** order (**Step 1: Skill Button `S1..S4`** $\to$ **`0.20–0.28s` target-highlight pause** $\to$ **Step 2: Target Unit Coordinate**, synchronized with live `16:10`-adapted `slot_1` geometry). When `chosen_skill` is unavailable due to insufficient orbs or cooldown, `AutoBattleExecutor.resolve_effective_skill()` searches `S3 -> S2 -> S4 -> S1` while skipping passive skills tagged as passive or empty-scope in `skill_details`, realigns camp polarity on scope changes, and `_pick_alive_slot()` falls back by ascending threat priority (`priority_fn`). If Step 1 succeeds and Step 2 aborts non-emergently, `mark_action_executed()` still arms cooldown and increments `attempts_in_current_turn` so `MAX_TURN_RETRIES = 5` cannot be bypassed by click storms.
- **Post-Decision Settle Buffer, Unfinished-Turn Retries & Race-Free `< 50 ms` Hotkey Override**:
  1. **Post-Decision Settle Buffer (`1.0–1.5s`)**: Once `TurnDetector` (`0.15s` + 2-frame debounce) and deterministic `TargetSelector` lock `(skill, target)` immediately on turn entry, `AITacticalManager` keeps the HUD Overlay refreshing live for `1.0–1.5s` before dispatching the first click (while `AsyncGemmaWorker` streams commentary in parallel without blocking turn readiness).
  2. **Unfinished-Turn Retry Loop (`1.2–1.8s`) & 5-Retry Circuit Breaker (`MAX_TURN_RETRIES = 5`)**: Re-dispatches unfinished turns up to `5` consecutive retries (~`7–8s` window) before tripping the circuit breaker and auto-downgrading to passive Yellow Mode.
  3. **`50 ms` `F12` / `ESC` Emergency Override (`SafetyGuard`)**: `RedModeKillSwitch` uses mutex-synchronized `_monitor_gen` generation counters and `stop_event.wait(0.05)` so stop/restart calls within `50 ms` never orphan Red Mode without an active background hotkey thread.

---

## 5. Threading Model, Lock Hierarchy & Resource Symbiosis

| Thread Name | Cadence / Trigger | Synchronization Boundary & Responsibility |
| :--- | :--- | :--- |
| **`MainThread` (Tkinter)** | `50 ms` UI queue drain + `.after(0)` | Sole owner of Tkinter widgets and Canvas primitives (`BattlePresenter` uses `_session_epoch` guards, thread-safe `needs_windows()`, and `hide_overlay()`); floating panels apply 64-bit safe `WS_EX_NOACTIVATE` (`GetParent`/`IsIconic`/`AttachThreadInput` `argtypes`/`restype` configured); `BattleOverlayUI.sync_position()` withdraws cleanly when the game is minimized or covered by non-helper apps. |
| **`ocr_worker`** | `0.5s / 0.7s / 1.2s / 4.5s` (or `0.6s` on pending vote) | Pauses cleanly via `sandbox_active_event` when `DemoSandboxWindow` is active; resets `DraftStateMachine` via `consume_match_ended()` on 8s no-detection exit; runs GDI draft capture, unified upper-board `8×4` grid motion-diff gating, dark-rescued `RapidOCR`, and `reset_for_next_match()` on settlement/lobby detection. |
| **`BattleCoordinatorLoop`** | `0.20s` (ally) / `0.35s` (enemy) | Resets `session_start_time` post-`ensure_loaded()` so cold loads never consume opening fade/provisional delays; enforces Actionable Turn-UI Calibration, acquires `yolo_lock` around `YOLOv8n`, `ActionBarDetector`, and `StateParser`, guards shared slot dictionaries via `_state_lock (RLock)`, and invokes `reset_to_blank()` on 8s no-detection match end. |
| **`AsyncGemmaWorker`** | On turn edge (`>= 3.0s` cooldown) | Acquires independent `llm_lock` for advisory Gemma-4 GGUF reasoning without blocking deterministic execution readiness or `0.20s` HUD tracking. |
| **`RedModeKillSwitch`** | `50 ms` `stop_event.wait` + `GetAsyncKeyState` | Generation-guarded (`_monitor_gen`) daemon monitoring `F12` / `ESC` override hotkeys; increments `ModeController._transition_epoch` and atomically disarms `auto_battle_enabled`. |

---

## 6. Multi-Profile Standalone Packaging (`build_release.py` & `build_release.bat`)

1. **Selective Cython 3.3 Hardening vs. Standard Python Packaging**:
   - Discovers all **34 layered package modules** under `src/onmyoji_helper/`.
   - On hardened profiles (`hardened-full`, `hardened-lite`, `eval-sandbox`), compiles every module in an isolated child process (`--workers 1..2`) into native Windows `.pyd` C-extensions (`docstrings=False`, `binding=False`, `c_line_in_traceback=False`, `emit_code_comments=False`, MSVC `/O2 /DNDEBUG`, `/DEBUG:NONE`).
   - On `standard-full`, bypasses Cython compilation and stages standard Python sources directly into PyInstaller's PYZ archive for fast unencrypted standalone builds.
2. **Dual Release Profiles Security Isolation (`hardened-full` vs. `eval-sandbox`) & Four Standalone Profiles (`--profile`)**:
   - **Dual Release Profiles Security Separation**: Authorized private builds (`hardened-full`, `hardened-lite`, `standard-full`) pass local `.env` secrets strictly through `rewrite_packaged_dotenv()` against a 12-key runtime allowlist (`PACKAGED_DOTENV_ALLOWED_KEYS`), stripping unrelated local developer variables and comments before writing `data/.env`. In contrast, the public `eval-sandbox` build ships **zero credentials** (`.env.example` only), runs with standard user privileges (no UAC prompt), excludes heavy GPU/OCR packages, and boots straight into the Offline Evaluation Sandbox via `data/demo_default.flag`.
   - Explicitly declares `.pyd`-hidden Win32/HTTP/imaging dependencies (`win32gui`, `win32con`, `win32process`, `win32api`, `pywintypes`, `pywin32_system32/*.dll`, `pygetwindow`, `requests`, `urllib3`, `certifi`, `PIL`) across all four profiles, plus CV/ONNX/PyTorch runtimes on live profiles and `llama_cpp` on local-LLM profiles. All frozen builds default to zero disk log output unless `ONMYOJI_ENABLE_FILE_LOG=1` is explicitly enabled at runtime:
   - **`hardened-full`** (`[1]` -> `dist/OnmyojiHelper_Hardened_Full/`): 34 native `.pyd` modules + allowlisted `.env` (`ONMYOJI_LOG_LEVEL=WARNING` for opt-in debug logs) + `best.pt` + auto-discovered `.gguf` copied into `data/models/` with rewritten `LOCAL_LLM_MODEL_PATH` (`--uac-admin`).
   - **`hardened-lite`** (`[2]` -> `dist/OnmyojiHelper_Hardened_Lite/`): 34 native `.pyd` modules + allowlisted `.env` (`ONMYOJI_LOG_LEVEL=WARNING` for opt-in debug logs) + `best.pt`, excluding `llama_cpp` and injecting `FORCE_LITE_ENGINE=1` for zero-VRAM rule inference (`--uac-admin`).
   - **`eval-sandbox`** (`[3]` -> `dist/OnmyojiHelper_Evaluation_Sandbox/` + `OnmyojiHelper_Evaluation_Sandbox_Win64.zip`): 34 native `.pyd` modules, **zero `.env`** (`.env.example` only), standard user privileges (no UAC prompt), excludes heavy GPU/OCR packages, and writes `data/demo_default.flag` for zero-argument Offline Evaluation Sandbox startup.
   - **`standard-full`** (`[4]` -> `dist/OnmyojiHelper_Standard_Full/`): Unencrypted standard Python freeze (no Cython) + allowlisted `.env` + `best.pt` + local `.gguf` if present (`--uac-admin`).
3. **Automated Post-Build Security, Allowlist, Smoke & Zero-Log Audit Gate**: Verifies root directory cleanliness (`['OnmyojiHelper.exe', 'data']`), profile-matched PE UAC manifest, `34/34` `.pyd` coverage with **zero `.py` source files** on hardened builds, `win32gui*.pyd` and `pywintypes*.dll` runtime presence, strict `PACKAGED_DOTENV_ALLOWED_KEYS` compliance on authenticated profiles, **zero accidental `.env` bundling** on `eval-sandbox`, live `OnmyojiHelper.exe --smoke-check` (`exit code == 0`), and **zero `logs/` folder or `*.log` file creation** before `.zip` archive creation.

---

## 7. Engineering Standards Alignment & Multi-Tier Test Governance

The engineering controls and test tiers below are **mapped to ISO/IEC 25010, 27001, and 29119 practices** for internal quality and security governance (not a claim of formal external certification).

### 7.1 `ISO/IEC 25010` & `ISO/IEC 27001` Practice Mapping

| Practice Area | Architectural Realization & Verifiable Control |
| :--- | :--- |
| **ISO/IEC 25010 — Functional Suitability** | Unidirectional **7-layer dependency graph** decoupling `ShikigamiDraftMatcher`, symbolic XMind counter-trees, `DraftStateMachine`, and `TargetSelector` from Win32 GDI/SendInput and Tkinter bindings, plus AST-verified `TacticalEngineProtocol` DI decoupling `infra/model_lifecycle.py` from `decision/`. |
| **ISO/IEC 25010 — Performance & Resource Efficiency** | Sub-`3 ms` median deterministic frame-to-HUD pipeline (`P50 = 2.220 ms`, `P99 = 3.045 ms`, 5-run post-warmup median), `8×4` local-grid motion-diff OCR gating (`0.433%` single-core / `0.027%` host idle CPU at `1.2s` cadence), `BELOW_NORMAL_PRIORITY_CLASS`, `1–2` thread OpenMP/BLAS caps, and reproducible match-end `Llama.close()` RAM reclamation (`2,746.1–2,746.3 MB` freed per cycle). |
| **ISO/IEC 25010 — Reliability & Fault Tolerance** | Deterministic `is_my_turn` skill-bar baseline calibration, symmetric full/partial-camp drift self-healing, `< 50 ms` `F12`/`ESC` kill-switch, `MAX_TURN_RETRIES = 5` circuit breaker, `S1` orb-shortage fallback, and 0-VRAM rule-engine fallback. |
| **ISO/IEC 25010 — Maintainability & Portability** | `Ruff` + `Mypy` static verification across 42 source files, zero import-time side effects, `pytest.importorskip("win32gui")` cross-platform test guards, pinned `rapidocr-onnxruntime==1.4.4`, and cross-platform Windows/Linux `--demo` interactive sandbox. |
| **ISO/IEC 27001 & OWASP — Credential & Artifact Isolation** | Untracked `.env` boundary, strict 12-key `.env` packaging allowlist (`PACKAGED_DOTENV_ALLOWED_KEYS`), credential-free `eval-sandbox` Dual Release Profile separation, frozen zero-disk-log default policy (opt-in via `ONMYOJI_ENABLE_FILE_LOG=1`), conditional least-privilege UAC elevation, and `%LOCALAPPDATA%` XOR cache obfuscation (see [SECURITY.md](../SECURITY.md)). |

### 7.2 Five-Tier Software Testing Strategy (Mapped to `ISO/IEC/IEEE 29119` Practices)

1. **Tier 1 — Deterministic Domain & Symbolic Unit Suite** (`test_draft_engine.py`, `test_draft_fsm.py`, `test_repository_and_action_bar.py`, `test_coordinate_mapper.py`, `test_target_and_executor.py`): Verifies Trad/Simp canonicalization, single-char collision guards, edit-distance-1 rescue, `3.5s` clipped-prefix pick upgrades, XMind viability decay, mirror-match detection, `125%` DWM DPI projection, skill-first dispatch ordering, and AST unidirectional layer boundaries (`infra/` & `domain/`).
2. **Tier 2 — Noisy Synthetic Computer Vision Regression** (`test_spatial_tracker.py`, `test_vision_synthetic_regression.py`): Injects `±4 px` Gaussian bounding-box jitter, single-frame dropouts, mid-match KOs with camera panning, `3.0s` ultimate occlusion blackouts, full-screen flashbang washouts, colorful `slot_1` backgrounds, monochrome active skills, single-button turn occlusion, `16:10` aspect-shifted 4-skill bars, and dark-frame OCR crops with `3.0s` temporal voting.
3. **Tier 3 — Battle Lifecycle, Match-End RAM Release & Circuit-Breaker Integration** (`test_battle_lifecycle_and_red_loop.py`): Validates pre-draft window gating, immunity against tilted pre-emptive animation pauses until `is_my_turn == True`, enemy-first provisional tracking + mandatory first-turn recalibration, symmetric/partial-camp drift self-healing, `MAX_TURN_RETRIES = 5` auto-downgrade protection, epoch-guarded `Llama.close()` unloading across `reset_to_blank`, `reset_for_next_match`, and Yellow/Red-to-Green transitions, and 10-consecutive-match load/infer/unload zero-leak loops.
4. **Tier 4 — End-to-End Pipeline, Zero-Log Frozen Policy, Packaging & Cross-Platform `--demo` Smoke** (`test_e2e_pipeline.py`, `test_dual_track_and_demo.py`): Exercises the full `1280×720` synthetic frame-to-HUD pipeline and a synthetic `16:9` golden E2E regression (crop, portrait match, turn/skill detection, occlusion tracking, rule choice, skill-first executor, and `125%` DPI projection), verifies zero `logs/` creation under `sys.frozen == True` (and explicit `ONMYOJI_ENABLE_FILE_LOG=1` opt-in), enforces `PACKAGED_DOTENV_ALLOWED_KEYS` secret stripping and graceful benchmark skipping, validates all 4 release profile contracts (**`71` total automated tests, `82.1%` core coverage**; `48` cross-platform tests collected cleanly when `win32gui` is unavailable), and runs `run_app.py --smoke-check` and `run_app.py --demo` in simulated Linux / zero-Win32 / zero-GPU subprocesses.
5. **Tier 5 — Clean-Environment Headless CI Gate** (`.github/workflows/ci.yml`): Executes `Ruff`, `Mypy`, and `Pytest` (`>= 70%` core coverage gate) on clean GitHub Actions runners without `.env`, `best.pt`, `ultralytics`, `torch`, `rapidocr`, or `llama_cpp`.
