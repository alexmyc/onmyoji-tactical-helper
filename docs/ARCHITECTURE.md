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
    Inf["infra/\nenv_loader · logger_setup · win32_* · capture_engine · sheets_sync_store · model_lifecycle"]

    App --> UI & Dec & Vis & Auto & Dom & Inf
    UI --> Dec & Dom & Inf
    Dec --> Dom & Inf
    Vis --> Dom
    Auto --> Dom & Inf
```

### Key Architectural Invariants
1. **Zero Import-Time Side Effects**: Process DPI awareness, OpenMP/BLAS thread-pool caps, runtime logging, and neural runtimes (`RapidOCR`, `YOLOv8n`, `Gemma-4`) are never initialized at module import time; all runtime wiring is deferred to `bootstrap.run_application()` or lazy per-engine initialization.
2. **Dual-Track Configuration Isolation (`infra/env_loader.py`)**:
   - **Private Cloud Track**: When an untracked `.env` file (`<project_root>/.env` or `<exe_dir>/data/.env`) defines `ONMYOJI_SHEET_*` and `ONMYOJI_AUTH_CSV_URL`, `SheetsSyncStore` synchronizes the full **1,128-entry alias dictionary and 251 shikigami combat tag profiles** from external Google Sheets into a local AppData cache obfuscated via vectorized NumPy XOR (`np.bitwise_xor`, ~50x faster than Python byte loops), while `AuthService` validates the hardware SHA-256 Machine ID (`wmic csproduct get uuid` with `Cryptography\MachineGuid` fallback for Windows 11 24H2+).
   - **Public Sandbox Track**: When `.env` is absent (default after `git clone`) or `--demo` is passed, the application skips UAC elevation and network sync, loading the self-contained sandbox dataset (`domain/public_demo_data.py`: **27 sample aliases, 13 unit combat profiles, and 2 playbooks**) into `ShikigamiRepository` and `DemoSandboxWindow`.
3. **Pure-Domain Semantic Matching & Bounded Tag Resolution (`domain/draft_matcher.py`, `domain/shikigami_repository.py`)**:
   - `ShikigamiDraftMatcher` canonicalizes Traditional/Simplified Chinese variants, guards single-character short names against false substring collisions via exact-match and rarity-prefix precedence (`SP`/`SSR`), and performs bounded edit-distance-1 rescue against OCR glyph confusion without leaking domain tables into `vision/`.
   - `ShikigamiRepository` wraps exact dictionary lookup, exact alias resolution, and length-descending root containment (`len >= 2`, overlap ratio $\ge 0.33$, excluding generic rarity prefixes) in `@lru_cache(maxsize=512)` (`P50 < 0.001 ms`), dynamically injecting `known_ocr_tokens` into `DraftOcrScanner`.
4. **Frozen Zero-Log Runtime Policy (`infra/logger_setup.py`)**:
   - `should_enable_file_logging()` disables disk log directory creation (`logs/`) and `RotatingFileHandler` completely by default whenever `getattr(sys, "frozen", False)` is `True` (attaching `logging.NullHandler()` when `sys.stdout is None`). Operators can explicitly opt in to diagnostic disk logging via `ONMYOJI_ENABLE_FILE_LOG=1` (with hardened profiles pre-setting `ONMYOJI_LOG_LEVEL=WARNING` so opt-in logs remain minimal). Developer source runs retain rotating file logs under `logs/app_runtime.log` by default unless `ONMYOJI_DISABLE_FILE_LOG=1` is set.

---

## 2. Rule-Based, Dependency-Aware XMind Decision Tree (`decision/draft_engine.py`)

Competitive PvP drafting playbooks are structured as a rule-based, dependency-aware counter-pick tree partitioned by the opponent's Ban root:
- **Ally Lineup $M = (m_0, m_1, m_2, m_3, m_4)$** is modeled as a **strictly ordered 5-step counter-chain backbone**.
- **Opponent Lineup $O = \{o_1, \dots, o_5\}$** is modeled as an **order-invariant opening formation set**, eliminating combinatorial noise when opponents permute their first three picks.

### 2.1 Global Strict Availability Mask
Let $b_{\text{opp}}$ and $b_{\text{my}}$ denote banned cards, and let $P_{\text{my}}, P_{\text{opp}}$ denote revealed picks. Every candidate recommendation or prediction $c$ is filtered against the hard exclusion mask $U$:

$$
U = \{b_{\text{opp}}, b_{\text{my}}\} \cup P_{\text{my}} \cup P_{\text{opp}}, \qquad c \notin U
$$

### 2.2 Branch Weighting & Dead-Branch Viability Decay
For any playbook branch $(M, O)$ evaluated at draft step $k = |P_{\text{my}}|$, its composite branch weight $W_{\text{branch}}$ combines ordered ally prefix adherence $S_{\text{backbone}}$, unordered opponent precision/recall $S_{\text{opp}}$, Ban-root affinity $\mu_{\text{ban}}$, and an endgame viability decay factor $\gamma_{\text{viability}}$:

$$
W_{\text{branch}} = \left( S_{\text{backbone}}(M, P_{\text{my}}) + S_{\text{opp}}(O, P_{\text{opp}}) \right) \cdot \mu_{\text{ban}} \cdot \gamma_{\text{viability}}
$$

Whenever unpicked core cards in $R_{\text{my}} = M \setminus P_{\text{my}}$ have been banned ($n_{\text{ban}}$) or stolen by the opponent ($n_{\text{stolen}}$), $\gamma_{\text{viability}}$ applies exponential decay so broken branches yield to intact pivot branches:

$$
\gamma_{\text{viability}} = (0.12)^{n_{\text{ban}}} \cdot (0.18)^{n_{\text{stolen}}} \cdot \eta_{\text{next}} \cdot \eta_{\text{opp\_ban}}
$$

where $\eta_{\text{next}} = 0.35$ if the immediate next slot $m_k \in U$ (else $1.0$), and $\eta_{\text{opp\_ban}} = 0.55$ if $O \cap \{b_{\text{opp}}, b_{\text{my}}\} \neq \emptyset$ (else $1.0$).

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
2. **Symmetric 5-Unit Formation Validation, Dead-Slot Exclusion & Partial-Camp Drift Self-Healing (`StateParser` + `AITacticalManager`)**:
   - Both enemy and ally camps symmetrically validate and refresh 5-unit formation baselines (`gap >= 0.03w`, bounded vertical spread) and exclude confirmed-KO slots (`missing >= 3.5s`) from active matching so dead slots cannot steal live detections.
   - For partial frames (`< 5` surviving units), rigid camera-pan pre-alignment shifts alive slot priors before running exact **`O(5·K)` order-preserving dynamic programming** assignment—preventing slot-index swaps across surviving left/right units.
   - On subsequent ally turns, both full-5 drift checks (`mean > 0.025w` or `peak > 0.045w`) and partial-camp residual/unmatched monitors (`_self_heal_partial_camp_drift`) reset only the drifted camp cleanly in-place without disturbing the healthy camp.
3. **Sanity-Bounded RANSAC 2D Partial Affine Solve**: Whenever at least 3 matched correspondences are present on frame $t$, `cv2.estimateAffinePartial2D` (RANSAC, sanity-clamped scale & rotation bounds) solves the 4-DoF transformation matrix $\mathbf{H}_t \in \mathbb{R}^{2 \times 3}$, projecting occluded unit positions $\hat{p}_k^{(t)}$:

$$
\hat{p}_k^{(t)} = \mathbf{H}_t \begin{bmatrix} p_{k,x}^{(0)} \\ p_{k,y}^{(0)} \\ 1 \end{bmatrix}
$$

4. **Velocity-Adaptive EMA & `3.5s` Occlusion Continuity**: Both ally and enemy camps maintain velocity-adaptive exponential moving average positions (`smooth_pos_my`, `smooth_pos_opp`), suppressing static jitter (`> 35%` reduction) while tracking genuine camera pans responsively (`P50 = 0.253 ms`). Units temporarily hidden by ultimate VFX ($\Delta t < 3.5\text{ s}$) recover via $\hat{p}_k^{(t)} \to \text{EMA}_k \to p_k^{(0)}$, maintaining `100%` slot retention (`< 10 px` mean error under `±4 px` jitter + dropouts) before transitioning defeated units ($\Delta t \ge 3.5\text{ s}$) to `alive = False`.

### 3.3 Dual-Path Radial-Bezel Skill-Bar Verifier (`TurnDetector`) & High-Recall `RapidOCR` Pipeline
- **`TurnDetector` (`vision/turn_detector.py`)**:
  - **High-Recall Turn Confirmation**: Applies `CLAHE` (`clipLimit=2.5`), `HoughCircles` across `SKILL_BAR_ROI` (resolution-adaptive `param2` scaled cleanly down to `34` on compact `roi_h < 110` windows), 16-point circumferential Sobel verification (`>= 7/16` samples with $\|\nabla I\| \ge 32.0$), and pairwise horizontal alignment (`r_diff <= 12%`, `y_diff <= 8%`, resilient even when 1 of 3 buttons is VFX-occluded).
  - **Dual-Path Leftmost 4th-Skill (`slot_1`) Verification**: Reuses horizontally aligned circles already found by full-bar `HoughCircles` (gated by 32-pt radial-aligned Sobel dot-product $|\nabla I \cdot \hat{n}| / \|\nabla I\| \ge 0.62$) and supplements them with a vectorized geometry-guided radial bezel probe extrapolated from the live `(row_cy, row_r, pitch_dx)` of the right-side buttons across `x: 0.62..0.80`—rescuing dim/low-contrast and `16:10` aspect-shifted 4th skills while rejecting bright textured backgrounds (`68/68` multi-resolution real-frame audit, `0` false positives).
  - **Dynamic `3 ↔ 4` Transitions & Circular-Mask HSV**: Uses 2-frame anti-flicker voting (plus immediate `invalidate_skill_mode()` on back-to-back ally turn switches) so 4-skill units are never trapped in 3-skill mode. Evaluates skill availability inside an inscribed circular core mask (`r <= 20` on `64×64`), preserving proven colored-skill thresholds while rescuing bright monochrome/ink active skills whose outer golden bezel remains brightly lit (`rim_v >= 120`, `rim_s >= 45`).
- **`DraftOcrScanner` & `DraftStateMachine` (`vision/draft_ocr_scanner.py`, `decision/draft_fsm.py`)**:
  - Uses high-recall DBNet + recognizer thresholds (`det_thresh=0.14`, `det_unclip_ratio=2.0`, `det_limit_side_len=1440`, `text_score=0.25`, non-spinning ORT sessions), unified full-width upper-board scanning (`x: 0.01..0.99`, zero ally blind zone), adaptive ROI height scaling (`400px` upscale / `1:1` native / `440px` `INTER_AREA` downscale), uniform 4-zone dark-frame rescue, semantic-anchor Ban-phase side splitting, top world-chat marquee filtering, merged-first vertical box assembly, `8×4` local-grid motion-diff gating, `25s` Post-5-Pick Extra-Ban scanning, and a `3.0s` sliding-window two-tier vote (`>= 0.42` immediate; `0.28..0.42` verified across `2` scans with `len >= 3` edit-distance-1 calligraphy rescue).
  - `DraftStateMachine` delegates token resolution to `ShikigamiDraftMatcher`, prunes subsumed vertical Ban fragments, restricts Pick-phase Ban blocking to explicit multi-character Ban-phase phrases (never a bare single-character Ban-icon badge), and supports `3.5s` in-place Ban and Pick upgrades when an initial clipped or missing-rarity detection refines into its full canonical name on subsequent frames.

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

### 4.1 Deterministic Local GGUF LLM Memory Reclamation (`decision/llm_engine.py`, `infra/model_lifecycle.py`)
To prevent multi-gigabyte `llama-cpp-python` allocations from persisting between matches on consumer machines:
1. **Lazy Match-Scoped Loading**: Application startup in Green Mode and pre-draft Yellow/Red standby keep local LLM RAM at `0 MB`; `YOLOv8n` and `Gemma-4 Q4_K_M GGUF` load lazily during the VS transition upon 5-pick lock.
2. **Explicit `Llama.close()` + OS Working-Set Trim**: `TacticalEngine.release()` explicitly invokes `llm.close()` (`self._stack.close()` fallback) to unmap GGUF memory-mapped pages and destroy C++ KV-cache/CUDA contexts immediately, followed by double `gc.collect()`, `torch.cuda.empty_cache()` + `ipc_collect()`, and Win32 `SetProcessWorkingSetSize(-1, -1)`—reproducibly measured via `python scripts/run_benchmarks.py` ([docs/BENCHMARKS.json](BENCHMARKS.json)), dropping private commit from `3,752.9 MB -> 1,007.7 MB` (`2,745.2 MB` reclaimed; working set `1,661.2 MB -> 2.0 MB`) in Cycle 1 and `3,755.0 MB -> 1,007.1 MB` (`2,747.9 MB` reclaimed; working set `1,578.3 MB -> 2.0 MB`) in Cycle 2 with zero cross-match memory creep.
3. **Epoch-Guarded Concurrency Safety**: `ModelLifecycleManager` maintains a monotonic `_lifecycle_epoch` bumped on every `ensure_loaded()`. Match-end cleanup (`reset_to_blank`, `reset_for_next_match`, `close_ui_sync(unload_models=True)`, and `WM_DELETE_WINDOW`) waits for any in-flight `AsyncGemmaWorker` call and verifies `expected_epoch == _lifecycle_epoch` under `yolo_lock` + `llm_lock`, guaranteeing a stale cleanup can never tear down a newly started match's models.

### 4.2 Unified DWM DPI & Letterbox Physical Projection (`CoordinateMapper`)
On displays with Windows DWM scaling (e.g., `125%` or `150%`), GDI `BitBlt` against a non-DPI-aware application surface captures logical buffer dimensions $(W_{\text{cap}}, H_{\text{cap}})$ before `CaptureEngine` strips black letterbox bars $(x_0, y_0)$, whereas `GetClientRect` under our Per-Monitor DPI v2 process returns physical client pixels $(W_{\text{phys}}, H_{\text{phys}})$.

Both `BattleOverlayUI` and `CoordinateMapper` invoke `project_cropped_to_physical_client`, computing exact DWM scale factors from the uncropped capture frame $W_{\text{cap}} = W_{\text{img}} + 2x_0$:

$$
X_{\text{client}} = (x_0 + x_{\text{img}}) \cdot \frac{W_{\text{phys}}}{W_{\text{img}} + 2x_0}, \qquad
Y_{\text{client}} = (y_0 + y_{\text{img}}) \cdot \frac{H_{\text{phys}}}{H_{\text{img}} + 2y_0}
$$

Screen coordinates are translated via `ClientToScreen` and clamped within the intersection of the client rect and `GetAncestor(hwnd, GA_ROOT)` root window bounds—preserving 1:1 alignment across `16:9`, `16:10` (`1920×1200`), and negative-coordinate multi-monitor setups.

### 4.3 Skill-First 2-Step Dispatch, Retry Loop & `F12` / `ESC` Override Guardrails
- **Smooth Cursor Interpolation & Hover Re-Anchoring**: `win32_input.perform_humanized_click` interpolates cursor motion across `3–5` smoothstep slices (`SetCursorPos`), emits a zero-delta `MOUSEEVENTF_MOVE` hover stabilization pulse (`35–50 ms`), and re-anchors onto `(target_x, target_y)` prior to `SendInput` button dispatch so minor wrist micro-shakes never drop a click.
- **Skill-First 2-Step Dispatch & `S1` Fallback**: Single-target skills, enemy AoE, and ally AoE execute in **Skill-First → Target-Second** order (**Step 1: Skill Button `S1..S4`** $\to$ **`0.20–0.28s` target-highlight pause** $\to$ **Step 2: Target Unit Coordinate**). When `S2/S3/S4` are unavailable due to insufficient orbs or cooldown, `AutoBattleExecutor` falls back to `[S1]` on the highest-priority alive enemy unit.
- **Post-Decision Settle Buffer, Unfinished-Turn Retries & `< 50 ms` Hotkey Override**:
  1. **Post-Decision Settle Buffer (`1.0–1.5s`)**: Once `TurnDetector` (`0.15s` + 2-frame debounce) and the LLM/rule engine lock `(skill, target)`, `AITacticalManager` keeps the HUD Overlay refreshing live for `1.0–1.5s` before dispatching the first click.
  2. **Unfinished-Turn Retry Loop (`1.2–1.8s`) & 5-Retry Circuit Breaker (`MAX_TURN_RETRIES = 5`)**: Re-dispatches unfinished turns up to `5` consecutive retries (~`7–8s` window) before tripping the circuit breaker and auto-downgrading to passive Yellow Mode.
  3. **`50 ms` `F12` / `ESC` Emergency Override (`SafetyGuard`)**: `RedModeKillSwitch` polls `F12` and `ESC` via `GetAsyncKeyState` every `50 ms`, atomically halting input dispatch and downgrading to Yellow Mode without tearing down active tracking.

---

## 5. Threading Model, Lock Hierarchy & Resource Symbiosis

| Thread Name | Cadence / Trigger | Synchronization Boundary & Responsibility |
| :--- | :--- | :--- |
| **`MainThread` (Tkinter)** | `50 ms` UI queue drain + `.after(0)` | Sole owner of Tkinter widgets and Canvas primitives; floating panels apply 64-bit safe `WS_EX_NOACTIVATE` post-`deiconify()`; `WM_DELETE_WINDOW` releases models cleanly on exit. |
| **`ocr_worker`** | `0.5s / 0.7s / 1.2s / 4.5s` | Executes GDI draft capture, unified upper-board `8×4` grid motion-diff gating, dark-rescued `RapidOCR`, and `DraftStateMachine`; triggers `reset_for_next_match()` (releasing LLM RAM) on settlement/lobby detection. |
| **`BattleCoordinatorLoop`** | `0.20s` (ally) / `0.35s` (enemy) | Enforces Actionable Turn-UI Calibration, acquires `yolo_lock` for `YOLOv8n` + RANSAC/DP tracking, guards shared slot dictionaries via `_state_lock (RLock)`, and invokes `reset_to_blank()` (`8s` no-box match end) to release LLM/YOLO RAM. |
| **`AsyncGemmaWorker`** | On turn edge (`>= 3.0s` cooldown) | Acquires independent `llm_lock` for Gemma-4 GGUF completion so LLM prefill never blocks `0.20s` HUD tracking. |
| **`RedModeKillSwitch`** | `50 ms` `GetAsyncKeyState` poll | Monitors `F12` / `ESC` override hotkeys; increments `ModeController._transition_epoch` and atomically disarms `auto_battle_enabled`. |

---

## 6. Multi-Profile Standalone Packaging (`build_release.py` & `build_release.bat`)

1. **Selective Cython 3.3 Hardening vs. Standard Python Packaging**:
   - Discovers all **34 layered package modules** under `src/onmyoji_helper/`.
   - On hardened profiles (`hardened-full`, `hardened-lite`, `eval-sandbox`), compiles every module in an isolated child process (`--workers 1..2`) into native Windows `.pyd` C-extensions (`docstrings=False`, `binding=False`, `c_line_in_traceback=False`, `emit_code_comments=False`, MSVC `/O2 /DNDEBUG`, `/DEBUG:NONE`).
   - On `standard-full`, bypasses Cython compilation and stages standard Python sources directly into PyInstaller's PYZ archive for fast unencrypted standalone builds.
2. **Four Isolated Release Profiles (`--profile`), Strict `.env` Allowlist & Explicit Dependency Resolution**:
   - Explicitly declares `.pyd`-hidden Win32/HTTP/imaging dependencies (`win32gui`, `win32con`, `win32process`, `win32api`, `pywintypes`, `pywin32_system32/*.dll`, `pygetwindow`, `requests`, `urllib3`, `certifi`, `PIL`) across all four profiles, plus CV/ONNX/PyTorch runtimes on live profiles and `llama_cpp` on local-LLM profiles.
   - On authenticated profiles (`hardened-full`, `hardened-lite`, `standard-full`), `rewrite_packaged_dotenv()` filters `.env` strictly against an explicit 12-key runtime allowlist (`PACKAGED_DOTENV_ALLOWED_KEYS`), stripping unrelated local developer variables and comments before writing `data/.env`. All frozen builds default to zero disk log output unless `ONMYOJI_ENABLE_FILE_LOG=1` is explicitly enabled at runtime:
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
| **ISO/IEC 25010 — Functional Suitability** | Unidirectional **7-layer dependency graph** decoupling `ShikigamiDraftMatcher`, symbolic XMind counter-trees, `DraftStateMachine`, and `TargetSelector` from Win32 GDI/SendInput and Tkinter bindings. |
| **ISO/IEC 25010 — Performance & Resource Efficiency** | Sub-`3 ms` median deterministic frame-to-HUD pipeline (`P50 = 2.531 ms`), `8×4` local-grid motion-diff OCR gating, `BELOW_NORMAL_PRIORITY_CLASS`, `1–2` thread OpenMP/BLAS caps, and reproducible match-end `Llama.close()` RAM reclamation (`2,745–2,748 MB` freed per cycle). |
| **ISO/IEC 25010 — Reliability & Fault Tolerance** | Deterministic `is_my_turn` skill-bar baseline calibration, symmetric full/partial-camp drift self-healing, `< 50 ms` `F12`/`ESC` kill-switch, `MAX_TURN_RETRIES = 5` circuit breaker, `S1` orb-shortage fallback, and 0-VRAM rule-engine fallback. |
| **ISO/IEC 25010 — Maintainability & Portability** | `Ruff` + `Mypy` static verification across 42 source files, zero import-time side effects, and cross-platform Windows/Linux `--demo` interactive sandbox. |
| **ISO/IEC 27001 & OWASP — Credential & Artifact Isolation** | Untracked `.env` boundary, strict 12-key `.env` packaging allowlist (`PACKAGED_DOTENV_ALLOWED_KEYS`), credential-free `eval-sandbox` default packaging, frozen zero-disk-log default policy (opt-in via `ONMYOJI_ENABLE_FILE_LOG=1`), conditional least-privilege UAC elevation, and `%LOCALAPPDATA%` XOR cache obfuscation (see [SECURITY.md](../SECURITY.md)). |

### 7.2 Five-Tier Software Testing Strategy (Mapped to `ISO/IEC/IEEE 29119` Practices)

1. **Tier 1 — Deterministic Domain & Symbolic Unit Suite** (`test_draft_engine.py`, `test_draft_fsm.py`, `test_repository_and_action_bar.py`, `test_coordinate_mapper.py`, `test_target_and_executor.py`): Verifies Trad/Simp canonicalization, single-char collision guards, edit-distance-1 rescue, `3.5s` clipped-prefix pick upgrades, XMind viability decay, mirror-match detection, `125%` DWM DPI projection, and skill-first dispatch ordering.
2. **Tier 2 — Noisy Synthetic Computer Vision Regression** (`test_spatial_tracker.py`, `test_vision_synthetic_regression.py`): Injects `±4 px` Gaussian bounding-box jitter, single-frame dropouts, mid-match KOs with camera panning, `3.0s` ultimate occlusion blackouts, full-screen flashbang washouts, colorful `slot_1` backgrounds, monochrome active skills, single-button turn occlusion, `16:10` aspect-shifted 4-skill bars, and dark-frame OCR crops with `3.0s` temporal voting.
3. **Tier 3 — Battle Lifecycle, Match-End RAM Release & Circuit-Breaker Integration** (`test_battle_lifecycle_and_red_loop.py`): Validates pre-draft window gating, immunity against tilted pre-emptive animation pauses until `is_my_turn == True`, enemy-first provisional tracking + mandatory first-turn recalibration, symmetric/partial-camp drift self-healing, `MAX_TURN_RETRIES = 5` auto-downgrade protection, and epoch-guarded `Llama.close()` unloading across `reset_to_blank`, `reset_for_next_match`, and Yellow/Red-to-Green transitions.
4. **Tier 4 — End-to-End Pipeline, Zero-Log Frozen Policy, Packaging & Cross-Platform `--demo` Smoke** (`test_e2e_pipeline.py`, `test_dual_track_and_demo.py`): Exercises the full `1280×720` synthetic frame-to-HUD pipeline, verifies zero `logs/` creation under `sys.frozen == True` (and explicit `ONMYOJI_ENABLE_FILE_LOG=1` opt-in), enforces `PACKAGED_DOTENV_ALLOWED_KEYS` secret stripping and graceful benchmark skipping, validates all 4 release profile contracts (`54` total automated tests, `82.5%` core coverage), and runs `run_app.py --smoke-check` and `run_app.py --demo` in simulated Linux / zero-Win32 / zero-GPU subprocesses.
5. **Tier 5 — Clean-Environment Headless CI Gate** (`.github/workflows/ci.yml`): Executes `Ruff`, `Mypy`, and `Pytest` (`>= 70%` core coverage gate) on clean GitHub Actions runners without `.env`, `best.pt`, `ultralytics`, `torch`, `rapidocr`, or `llama_cpp`.
