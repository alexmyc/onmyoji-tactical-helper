# Onmyoji Tactical Helper — Real-Time Multimodal AI & Computer Vision Decision-Support System

*A production-hardened software engineering showcase combining custom `YOLOv8n` anti-drift 2D-affine spatial tracking, non-destructive 6th-unit Onmyoji add-ons, high-recall `RapidOCR`, symbolic XMind counter-pick trees, and local quantized Gemma-4 LLM reasoning with deterministic RAM reclamation inside a unidirectional 7-layer modular desktop architecture.*

[![CI](https://github.com/alexmyc/onmyoji-tactical-helper/actions/workflows/ci.yml/badge.svg)](https://github.com/alexmyc/onmyoji-tactical-helper/actions/workflows/ci.yml)
[![Release v2.0.1](https://img.shields.io/badge/Release-v2.0.1%20Production-2EA043?logo=github)](https://github.com/alexmyc/onmyoji-tactical-helper/releases/tag/v2.0.1)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![YOLOv8n](https://img.shields.io/badge/Vision-YOLOv8n%20%2B%202D%20Affine-00B4D8)](docs/model_artifacts/)
[![Gemma-4 GGUF](https://img.shields.io/badge/Edge%20LLM-Gemma--4%20GGUF-FF6F00)](https://github.com/abetlen/llama-cpp-python)
[![RapidOCR](https://img.shields.io/badge/OCR-RapidOCR-2ECC71)](https://github.com/RapidAI/RapidOCR)
[![Tests & Coverage](https://img.shields.io/badge/Tests-81%2F81%20Passing%20(82.6%25%20Core%20Cov)-brightgreen)](pyproject.toml)
[![ISO Practices](https://img.shields.io/badge/Practices-ISO%2FIEC%2025010%20%C2%B7%2027001%20%C2%B7%2029119-0A66C2)](docs/ARCHITECTURE.md#8-engineering-standards-alignment--multi-tier-test-governance)

---

## Overview

**Onmyoji Tactical Helper (`v2.0.1`)** is a **Real-Time Multimodal AI & Computer Vision Decision-Support System**. It solves an intricate desktop systems-engineering challenge: orchestrating **multimodal computer vision (`YOLOv8n` + `RapidOCR` + radial-bezel geometry), non-destructive back-row protagonist isolation, type-isolated symbolic + local quantized LLM reasoning, deterministic post-match RAM reclamation, mixed-DPI Win32 compositing, and closed-loop anti-stall automation** alongside a live 60 FPS tactical RPG (*Onmyoji*)—with **zero cloud LLM latency, zero foreground frame drops, and graceful zero-VRAM fallback**.

| Engineering Dimension | Production Implementation & Verifiable Metric |
| :--- | :--- |
| **Clean Architecture** | Unidirectional **7-layer modular Python 3.12 package** (`37` layered modules across `45` Mypy-verified source files, `TacticalEngineProtocol` DI decoupling `infra/` from `decision/`, strict `DeterministicActionPlan` / `LLMAdviceResult` boundary, `37/37` Cython `.pyd` Source Code Hardening binaries) |
| **5v5 Vision + Spatial Add-On** | Custom `YOLOv8n` (**`99.5%` peak `mAP@50`**) + unmodified core `StateParser` (`0.264 ms` synthetic P50 / `0.36 ms` real P50) wrapped by non-destructive `onmyoji_spatial_addon.py` (`0.05 ms` real P50) isolating back-row Onmyoji leaders |
| **Skin-Proof 6th-Unit & Anti-Stall** | `0.72R` inner-circle + HSV 6th-unit learning + cached 2-char skill-badge OCR (**`13/13`** 6-protagonist matrix); `AutoModeButtonDetector` (**`18/18 = 100.0%`** across offline gameplay recordings) powering `Manual -> Auto -> Manual` stall bypass + `12s` `pending_auto_restore` guard |
| **Real-World 9-Match Stress** | **`13.13 ms` real-frame E2E P50** (`0.41%–0.66%` projected 4-FPS host CPU, **`100.0%`** opp `5/5`-or-grace retention) across **9 consecutive offline gameplay PvP lifecycles (`105` unique battle frames, `39.85s`, `RTX 3080 Laptop GPU`)** |
| **Edge-LLM Memory Reclamation** | Deterministic **`Llama.close()` + CUDA purge + Win32 working-set trim**: **`2,747.1–2,747.8 MB`** private commit freed per cycle (`scripts/run_benchmarks.py`) and **`2,756.34 MB`** Peak RSS reclaimed with **`+0.30 MB` drift** across `9/9` unloads (`139.02–139.50 MB`) |
| **Verification & Governance** | **`81/81` passing tests** (**`82.6%` core coverage** across `4,184` statements), **`54/54` runnable non-Win32 tests passing (`56` collected, `0` errors)**, mapped to ISO/IEC 25010, 27001, and 29119 practices, Zero-Log by default frozen `.exe` audit |

> **10-Second Interactive Technical Evaluation — Zero-Install Windows Portable Sandbox (`v2.0.1`):**
> 1. **Windows 10/11 (Fastest — Zero Setup)**: Download [**`OnmyojiHelper_Evaluation_Sandbox_Win64.zip`**](https://github.com/alexmyc/onmyoji-tactical-helper/releases/latest/download/OnmyojiHelper_Evaluation_Sandbox_Win64.zip) from [GitHub Releases (`v2.0.1`)](https://github.com/alexmyc/onmyoji-tactical-helper/releases/tag/v2.0.1), unzip, and double-click **`OnmyojiHelper.exe`**—no Python, game client, GPU, `.env`, default disk logs (`Zero-Log by default`), or UAC elevation required.
> 2. **Cross-Platform Source Sandbox (Windows & Linux)**: Run `pip install numpy opencv-python && python run_app.py --demo`.
>
> Both options launch **three synchronized GUI windows** (*Offline Evaluation Sandbox*, *Live Draft & Mode View*, and *AI Tactical Advisor*) powered by the production engines and built-in bilingual dataset (`27` aliases, `13` unit profiles, `2` playbooks). Step through Ban/Pick counter-chains, dead-branch pivots, mirror-match alerts, or toggle **Green / Yellow / Red** modes directly to inspect live engine telemetry.

---

## Live In-Action Preview

### 1. Yellow Mode — Distraction-Free AI Tactical Advisor Panel (0 HUD Overlay, 0 Clicks)
![Yellow Mode Passive Tactical Advisor Panel](docs/image/ai_tactical.png)
*Yellow Mode (`WS_EX_NOACTIVATE` floating AI panel ONLY — zero in-game HUD overlay and zero mouse/keyboard injection): bridges locked Ban/Pick draft context with real-time action-bar portrait matching and turn detection, guiding ally `[Slot 4]` (`SP Enma`) to cast `[S3]` single-target morph/silence onto priority enemy `[Slot 1]` (`Hatsune Miku`). Switching from Red to Yellow immediately tears down the HUD overlay while preserving this panel.*

### 2. Red Mode Spatial HUD Telemetry — 5v5 Unit Tracking & Skill Bar Geometry (`125% DWM DPI`)
![Live 5v5 Spatial Tracking and HUD Overlay](docs/image/main_demo.png)
*Red Mode full spatial HUD telemetry (`1920x1200 @ 125% DWM DPI`, enabled exclusively in Red Mode): click-through `WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE` rendering of custom `YOLOv8n` + 2D partial-affine tracking rings (cyan ally `[Slot 1..4]`, red enemy `[Slot 2..5]`, gold primary target crosshair), radial-bezel-verified `Skill Bar` button boxes (`S1..S4`), post-draft `MainWindow` (top-right), and floating `AI Tactical Advisor` (bottom-right).*

---

## Key Engineering Highlights (`v2.0.1`)

- **Non-Destructive 6th-Unit Spatial Add-On (`vision/onmyoji_spatial_addon.py`)**
  - Strictly preserves the battle-tested `StateParser` (`spatial_tracker.py` remains untouched) while wrapping `parse_frame()` externally in `AITacticalManager`.
  - Executes a 3-stage geometric separator (`separate_backrow_onmyoji_boxes`) using center-column vertical stacking, chord residual curvature when front `Slot 2` is occluded, and locked `Slot 2` depth references to strip occasional back-row Onmyoji detections before `StateParser` sees them (`0.05 ms` real P50, stripping `7` back-row detections in Match 1 while preserving `100.0%` opponent `5/5`-or-grace retention).
  - Computes and records `ally_pos` and `opp_pos` directly from the tracked 5v5 U-arc coordinates (`estimate_onmyoji_positions`), preventing enemy back-row protagonists from ever entering targetable slots.

- **Skin-Proof 6th-Unit Onmyoji Identification & Cached Skill-Badge OCR (`vision/action_bar_detector.py`, `vision/onmyoji_skill_badge.py`)**
  - Combines inner-circle (`0.72R`) + HSV histogram verification with a 3-skill gate and 2-frame consecutive non-match streak to cache the protagonist portrait dynamically (`ONMYOJI_SLOT`) completely independent of cosmetic skins.
  - On the protagonist's first turn per match, performs a single horizontal-strip `RapidOCR` scan directly above `S1/S2/S3` to read native 2-character skill category badges (*Turn Boost, Shield, Defense, Mitigation, Push, Control, Buff, Protect, Revive, Heal, Debuff, Summon, Damage, Dispel*), automatically identifying **Seimei, Kagura, Minamoto no Yorimitsu, Hiromasa, Yao Bikuni, and Fujiwara no Michinaga**—including custom `S2/S3` swaps—while enforcing camp-safe ally/enemy targeting and caching the profile for the remainder of the match (`13/13` protagonist matrix, falling back safely to enemy `S1` when low-contrast badges cannot be read).

- **Red Mode `Manual -> Auto -> Manual` Anti-Stall Recovery & Deterministic Execution Guards (`vision/auto_mode_detector.py`, `automation/battle_executor.py`, `decision/llm_engine.py`)**
  - Eliminates brittle manual interventions when transient camera/VFX glitches stall a Red Mode turn: on `BYPASS_TRIGGER_ATTEMPTS = 3`, `AutoModeButtonDetector` inspects the aspect-tolerant bottom-left corner (`0.00..0.18W, 0.78..0.995H`) cross-validated by the bottom-right 6-portrait auto-skill bar (`0.50..0.995W, 0.925..0.998H`)—achieving **`18/18` (`100.0%`)** accuracy across 13 multi-theme frames (`106.94 ms` warm P50) plus 5 1080p60 PvP frames (`52.1–54.9 ms` warm).
  - Non-blocking `IDLE -> TRIGGERING -> WAITING_ADVANCE -> RESTORING` state machine toggles built-in Auto (`0.85s–2.60s` dwell until action-bar portrait advance `< 0.72`, cutscene transition, or timeout), handles prolonged `HIDDEN` transitions safely via a **`12.0s` `pending_auto_restore`** recovery window (`MAX_BYPASS_PER_TURN = 1`, `MAX_CONSECUTIVE_BYPASSES = 2`), emits explicit manual-restore warnings if interrupted by `F12` or mode changes, enforces single-target **`target_mapped is None` pre-click aborts** before pressing any skill button, and isolates advisory text (`LLMAdviceResult`) from deterministic execution plans (`DeterministicActionPlan`).

- **Cold-Start Idle Warmup, Pick-3 Stutter Catch-Up & High-Recall Draft OCR (`app/bootstrap.py`, `vision/draft_ocr_scanner.py`, `decision/draft_fsm.py`)**
  - Pre-warms `RapidOCR` during startup idle time (`861.79 ms` once) before matchmaking begins, dynamically expands temporal voting windows across post-stutter gaps (`4.2s` Pick-3 stutter verified at `100%` parity with sequential scans), and inserts newly surfaced simultaneous picks (`Slot 3 + Slot 4`) in canonical right-to-left spatial order (`Slot 1 -> Slot 5`).
  - Pairs tuned DBNet recall (`det_thresh=0.14`, `text_score=0.25`, `use_cls=False`) with uniform 4-zone dark rescue, Ban-badge Pick-phase immunity, `3.5s` in-place clipped-prefix Pick upgrades, `25s` Post-5-Pick Extra-Ban scanning, Trad/Simp canonicalization, and mirror-legal per-side exclusion masks (`U_my = banned | my_picks`, `U_opp = banned | opp_picks`) ahead of the **dependency-aware XMind Counter Engine**.

- **Deterministic Edge-LLM Memory Lifecycle & Dual Release Source Code Hardening**
  - `ModelLifecycleManager` consumes `TacticalEngineProtocol` via constructor DI (`bootstrap.py` / `battle_coordinator.py`) with `llm_lock`-guarded state reads and post-join monotonic `_lifecycle_epoch` verification, calling **`Llama.close()`**, double `gc.collect()`, `torch.cuda.empty_cache()` + `ipc_collect()`, and Win32 `SetProcessWorkingSetSize(-1, -1)` on every match settlement—reclaiming **`2,747.1–2,747.8 MB`** private commit (`2,756.34 MB` RSS in stress validation, **`+0.30 MB` drift across 9 consecutive match lifecycles**).
  - Enforces **BELOW_NORMAL** scheduling priority, **Zero-Log by default** frozen runtime policy (`sys.frozen == True`, opt-in debug logging via `ONMYOJI_ENABLE_FILE_LOG=1`), `_overlay_generation`-isolated HUD callbacks across rapid mode switches, mixed-DPI physical coordinate projection (`100%–200%`), **`< 50 ms` `F12`/`ESC` input-dispatch emergency stop** (plus async `MainThread` HUD teardown), strict 12-key `.env` packaging allowlist (`PACKAGED_DOTENV_ALLOWED_KEYS`) on `hardened-full`, and **zero-credential** Cython 3.3 `.pyd` Source Code Hardening (`37/37` modules, not cryptographic encryption) on `eval-sandbox`.

---

## System Architecture

The codebase enforces a unidirectional **7-layer modular architecture** (`app / ui` -> `decision / vision / automation` -> `domain / infra`), separating pure matching logic, symbolic counter-trees, finite-state machines, and spatial trackers from Win32 and Tkinter APIs for deterministic cross-platform testing.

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

## Verifiable `YOLOv8n` Training Artifacts & Empirical Benchmarks

### 1. Detection, Tracking & Perception Accuracy
Full Ultralytics training configuration ([args.yaml](docs/model_artifacts/args.yaml)), per-epoch metrics ([results.csv](docs/model_artifacts/results.csv)), label distribution ([labels.jpg](docs/model_artifacts/labels.jpg)), PR/F1 curves ([BoxPR_curve.png](docs/model_artifacts/BoxPR_curve.png), [BoxF1_curve.png](docs/model_artifacts/BoxF1_curve.png)), and confusion matrices ([confusion_matrix.png](docs/model_artifacts/confusion_matrix.png), [confusion_matrix_normalized.png](docs/model_artifacts/confusion_matrix_normalized.png)) are archived in [`docs/model_artifacts/`](docs/model_artifacts/) (binary `.pt` weights and raw screenshots remain git-ignored).

- **Dataset & Validation Split Disclosure**: Isometric 5v5 PvP dataset comprising **16 training scenes (`121` annotated boxes: `62 enemy`, `59 ally`; `batch=4`, `imgsz=640`)** and a **validation split (`20` boxes: `10 enemy`, `10 ally`, also used to select `best.pt`)**. Transfer-trained from `yolov8n.pt` for `150 epochs` (`110.1s` on CUDA) with `randaugment`, `mosaic=1.0` (`close_mosaic=10`), `erasing=0.4`, HSV perturbations, translation/scale jitter, and horizontal flip:
  - **Peak Checkpoint — Epoch 98 (`best.pt`)**: **`mAP@50`: `99.5%`** · **`Precision`: `89.0%`** · **`Recall`: `93.5%`** · **`mAP@50-95`: `60.1%`**
  - **Final Epoch — Epoch 150 (`last.pt`)**: **`mAP@50`: `94.4%`** · **`Precision`: `95.9%`** · **`Recall`: `87.4%`** · **`mAP@50-95`: `52.2%`**

![YOLOv8n 150-Epoch Training and Validation Curves](docs/model_artifacts/results.png)

| Perception / Reasoning Module | Verifiable Metric | Technical Design Note |
| :--- | :---: | :--- |
| **`YOLOv8n` 5v5 Unit Detector (`best.pt` / `last.pt`)** | **Peak Ep.98 `mAP@50`: `99.5%` (`mAP@50-95`: `60.1%`)** · **Final Ep.150 `mAP@50`: `94.4%`** | Validation split metrics in [results.csv](docs/model_artifacts/results.csv); tight-IoU variance from ornate skins/halos is smoothed downstream by velocity-adaptive EMA + RANSAC affine anchors |
| **Untouched 5v5 Tracker + Spatial Add-On** | **`100.0%` opp `5/5`-or-grace retention** (`105` offline recorded PvP frames) · `100%` synthetic retention | Unmodified `StateParser` (`0.36 ms` real P50) + non-destructive `onmyoji_spatial_addon.py` (`0.05 ms` real P50, `7` back-row Onmyoji strips in Match 1) |
| **6th-Unit Onmyoji & Skill-Badge Resolver** | **`13/13` 6-protagonist matrix (`S2/S3` swaps + S1 fallback)** | Real-frame verification on Fujiwara no Michinaga (`S3 -> Enemy Slot 2`), Kagura (`S3 -> Ally Slot 2`), and low-contrast Yorimitsu (`S1` enemy fallback) |
| **`AutoModeButtonDetector` (Anti-Stall Gate)** | **`18/18` (`100.0%`) across offline PvP recordings** | `13/13` multi-theme frames (`AUTO`/`MANUAL`/`HIDDEN` + 6-portrait auto bar, `106.94 ms` warm P50) + `5/5` 1080p60 Hiromasa frames (`52.1–54.9 ms` warm, `5/5` turn hits) |
| **High-Recall Draft `RapidOCR` + Pick-3 Catch-Up** | **`warmup 861.79 ms` · `100%` `4.2s`-stutter Pick-3 recovery parity** | Trad/Simp canonicalization, single-char collision guard, `3.5s` in-place clipped-prefix Pick upgrades, `25s` Extra-Ban tracking, pinned `rapidocr-onnxruntime==1.4.4` |

### 2. Reproducible Offline Microbenchmarks & Edge-LLM Memory Lifecycle (`scripts/run_benchmarks.py`)
Measured on Python `3.12.1` (`Windows x64`) using a **warm-up pass followed by 5 independent runs per stage** (raw output in [docs/BENCHMARKS.json](docs/BENCHMARKS.json)):

| Pipeline Stage (`scripts/run_benchmarks.py`) | P50 (ms) | P95 (ms) | P99 (ms) | Mean (ms) | P99 Stdev (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`xmind_counter_tree_scoring`** (viability decay + mirror check) | **`0.065`** | **`0.071`** | **`0.098`** | `0.066` | `0.023` |
| **`shikigami_repo_lru_lookup`** (`@lru_cache` tag query) | **`< 0.001`** | **`< 0.001`** | **`< 0.001`** | `< 0.001` | `< 0.001` |
| **`noisy_2d_affine_spatial_tracker`** (RANSAC affine + `O(5·K)` DP + EMA) | **`0.264`** | **`0.321`** | **`0.463`** | `0.269` | `0.103` |
| **`mixed_dpi_coordinate_projection`** (`125% DPI` + `16:10` letterbox) | **`0.003`** | **`0.003`** | **`0.004`** | `0.003` | `< 0.001` |
| **`draft_roi_motion_diff_gate`** (`120x80` `INTER_AREA` Gaussian absdiff gate) | **`0.465`** | **`0.488`** | **`0.584`** | `0.470` | `0.033` |
| **`turn_detector_sobel_hsv_full_pass`** (`1280x720` Hough + radial bezel + HSV) | **`1.994`** | **`2.227`** | **`3.460`** | `2.031` | `0.531` |
| **`e2e_synthetic_frame_to_hud`** (`1280x720` Frame -> CV + Rule + HUD + `125%` DPI) | **`2.401`** | **`2.855`** | **`3.031`** | `2.466` | `0.405` |

- **Idle Sleep-Mode Polling CPU (`idle_polling_cpu`)**: Batched `200`-poll measurement normalized to the `1.2s` cadence measured **`0.4688 ms/poll`** (`0.0391%` single-core CPU / **`0.0024%`** host-normalized CPU across `16` logical cores).

| Match Cycle (`gemma-4-E2B-it-Q4_K_M.gguf`, `2.89 GB`) | Load (s) | Unload (s) | Loaded Private (MB) | Unloaded Private (MB) | Reclaimed Private (MB) | Loaded WS (MB) | Unloaded WS (MB) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cycle 1** | `4.369` | `0.655` | `3,755.1` | `1,008.0` | **`2,747.1`** | `1,662.1` | **`2.1`** |
| **Cycle 2** | `2.487` | `0.602` | `3,757.1` | `1,009.3` | **`2,747.8`** | `1,583.6` | **`2.1`** |

### 3. Real-World 9-Cycle Multi-Match Gameplay Stress Validation (`docs/BENCHMARKS.json`)
Evaluated **offline on local 1080p recorded gameplay streams** (zero copyrighted media assets shipped in this repository) across **3 full cycles × 3 consecutive matches (`9` full match lifecycles, `105` unique battle frame evaluations / `210` passes, `18` match-end checks, `39.85s` wall time)** running live `YOLOv8n` (`best.pt`), `Gemma-4` GPU inference, `onmyoji_spatial_addon`, untouched `StateParser`, `TurnDetector`, `ActionBarDetector`, `AutoModeButtonDetector`, and epoch-guarded `ModelLifecycleManager` on an **NVIDIA GeForce RTX 3080 Laptop GPU** (`16` logical CPU cores):

| Real-World Stress Metric | Observed Measurement |
| :--- | :--- |
| **End-to-End Frame Latency (`total_frame_e2e`)** | **`13.13 ms` P50** · **`75.18 ms` P95** · **`85.97 ms` P99** (`YOLOv8n`: `10.57 ms` P50; `TurnDetector`: `1.72 ms` P50; `StateParser`: `0.36 ms` P50; `onmyoji_spatial_addon`: `0.05 ms` P50) |
| **Active 4-FPS & Idle Polling CPU** | Active burst: **`0.41% – 0.66%`** projected host-normalized 4-FPS CPU (`5.90% – 6.85%` burst all-core); idle `1.2s` cadence (`scripts/run_benchmarks.py`): **`0.4688 ms/poll` (`0.0391%` single-core / `0.0024%` normalized)** |
| **9-Cycle RSS Memory & Drift** | Cycle 1 Peak RSS **`2,895.36 MB` -> `139.02 MB`** unloaded (**`2,756.34 MB`** reclaimed); all `9/9` unloads bounded in **`139.02 – 139.50 MB`** (**`+0.30 MB` drift** from Match 1 to Match 9) |
| **Epoch Concurrency Guard & Hygiene** | **`9/9`** stale `expected_epoch` unloads rejected; **`9/9`** live unloads completed with `yolo_model is None` and `tactical_engine is None` |

---

## Tri-State Operating Modes

Click the status indicator dot in the top-left corner of `MainWindow` to cycle modes cleanly without restarting background draft OCR:

- 🟢 **Green Mode (Draft Decision Support)** — Runs high-recall Ban/Pick OCR, XMind counter-pick recommendations, and opponent predictions with **0 MB GPU VRAM**, **0 MB LLM RAM**, **0 HUD overlay**, and **0 clicks**.
- 🟡 **Yellow Mode (Passive AI Tactical Advisor Only)** — Lazily loads `YOLOv8n` and Gemma-4 (or 0-VRAM rules) on 5-pick match entry, displaying live turn guidance inside `AITacticalUI` ONLY—with **zero in-game HUD overlay (`show_overlay = False`) and zero auto-clicks**, immediately tearing down any lingering HUD overlay under `_overlay_generation` fencing when downgraded from Red while keeping `AITacticalUI` open and releasing LLM/YOLO memory cleanly on match settlement.
- 🔴 **Red Mode (Closed-Loop Auto-Battle + Full Spatial HUD Telemetry)** — Activates click-through 5v5/skill HUD compositing (`BattleOverlayUI`), enforces pre-click single-target resolution checks (`battle_executor.py`), foreground-verified skill-first 2-step UI dispatch (`[skill] -> 0.20–0.28s -> [target]`) with `1.0–1.5s` settle buffering, `1.2–1.8s` retries, automatic **`Manual -> Auto -> Manual` stall bypass** (`BYPASS_TRIGGER_ATTEMPTS = 3`, `MAX_BYPASS_PER_TURN = 1`, `MAX_CONSECUTIVE_BYPASSES = 2`, **`12.0s` `pending_auto_restore`** recovery across cutscenes + interrupt warning on emergency/mode stop), **`MAX_TURN_RETRIES = 5` circuit-breaker downgrade**, and **`< 50 ms` `F12`/`ESC` input-dispatch emergency stop** (plus async `MainThread` HUD teardown).

---

## Engineering Standards Alignment & Multi-Tier Test Governance

This repository's architecture, credential controls, and verification pipeline are **mapped to ISO/IEC 25010, 27001, and 29119 practices** (internal engineering governance, not formal third-party certification):

- **ISO/IEC 25010 (Software Product Quality Practices)**:
  - *Functional Suitability*: Unidirectional **7-layer dependency graph** decoupling pure domain matchers, symbolic counter-trees, FSMs, and non-destructive spatial add-ons from Win32/Tkinter bindings, AST-verified `TacticalEngineProtocol` DI in `infra/model_lifecycle.py`, and type-enforced `DeterministicActionPlan` vs. commentary-only `LLMAdviceResult` separation.
  - *Performance Efficiency & Resource Utilization*: **`2.401 ms` P50** synthetic E2E latency (`0.0391%` single-core / `0.0024%` normalized idle polling CPU), **`13.13 ms` P50** real GPU pipeline latency (`0.41%–0.66%` projected 4-FPS CPU), `BELOW_NORMAL_PRIORITY_CLASS`, `1–2` thread OpenMP/BLAS caps, and **`2,747.1–2,756.34 MB` RSS** (`+0.30 MB` 9-cycle drift) deterministic match-end reclamation.
  - *Reliability*: Actionable `is_my_turn` baseline calibration, symmetric full/partial-camp drift recovery, `Manual -> Auto -> Manual` stall bypass with `pending_auto_restore` (`12s` safety cap) and interrupt warnings, single-target pre-click abort, `MAX_TURN_RETRIES = 5` circuit breaker, `< 50 ms` `F12`/`ESC` input-dispatch emergency stop (paired with `_overlay_generation`-isolated async HUD teardown), and `S1` safe fallback.
  - *Maintainability & Portability*: `Ruff` + `Mypy` (`45` files, `0` errors), zero import-time side effects, `pytest.importorskip("win32gui")` + lazy UI guards (`54` passed, `6` skipped across `56` collected tests in simulated Linux environments), pinned `rapidocr-onnxruntime==1.4.4`, and cross-platform `--demo` sandbox.
- **ISO/IEC 27001 & OWASP (Credential & Privilege Governance Practices)**: Documented in [SECURITY.md](SECURITY.md) — untracked `.env`, strict 12-key `.env` packaging allowlist (`PACKAGED_DOTENV_ALLOWED_KEYS`), credential-free public `eval-sandbox` archive, **Zero-Log by default** frozen runtime (`ONMYOJI_ENABLE_FILE_LOG=1` opt-in), Cython **Source Code Hardening** (not cryptographic encryption), conditional least-privilege Windows UAC, and `%APPDATA%` vectorized XOR cache obfuscation.
- **ISO/IEC/IEEE 29119 (Multi-Tier Test Governance Practices)**: Documented in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#8-engineering-standards-alignment--multi-tier-test-governance) — `81/81` automated tests (`82.6%` core coverage across `4,184` statements) covering pure domain logic, synthetic CV occlusion/shift regression, Onmyoji 6-protagonist + anti-stall bypass + `pending_auto_restore`/pre-click/LLM-boundary checks, 10-match lifecycle leak regression, golden 16:9 E2E, Zero-Log by default verification, `.env` allowlist audits, cross-platform no-`win32gui` checks, and headless CI.

---

## Technical Evaluation Quickstart & Build Guide

### 1. Option A (Fastest — Zero-Install Windows 64-bit Portable Evaluation Sandbox)
1. Download [**`OnmyojiHelper_Evaluation_Sandbox_Win64.zip`**](https://github.com/alexmyc/onmyoji-tactical-helper/releases/latest/download/OnmyojiHelper_Evaluation_Sandbox_Win64.zip) directly from [GitHub Releases (`v2.0.1`)](https://github.com/alexmyc/onmyoji-tactical-helper/releases/tag/v2.0.1).
2. Extract the archive and double-click **`OnmyojiHelper.exe`**.
3. Automatically detects `data/demo_default.flag` and launches the **Main Draft & Mode Window**, **AI Tactical Advisor**, and **Offline Evaluation Sandbox** (`0` Python setup, `0` `.env`, Zero-Log by default, `0` UAC prompt).

### 2. Option B (Cross-Platform Source Sandbox — Windows & Linux)
```bash
# Minimal cross-platform install for the offline interactive sandbox:
pip install numpy opencv-python

# Or install the full Windows CV + ONNX OCR runtime:
pip install -r requirements.txt

python run_app.py --demo
```

### 3. Run Full QA Gate (`81/81` Tests, Cross-Platform Collection, Mypy, Ruff & Benchmarks)
```powershell
pip install -r requirements-dev.txt
pytest -v --cov=onmyoji_helper --cov-report=term-missing --cov-fail-under=70
mypy src
ruff check src tests scripts run_app.py build_release.py
python scripts/run_benchmarks.py
```
- Headless CI enforces `>= 70%` coverage across the decoupled core decision, vision, domain, automation, and sync-parser modules (`82.6%` across `4,184` core statements). When `pywin32` / `win32gui` is unavailable (e.g., Linux), `56` tests are collected with `0` collection errors (`4` Win32 modules skipped at collection time) and all `54` runnable platform-independent tests pass cleanly (`6` total Win32 skips via `pytest.importorskip("win32gui")`).

### 4. Multi-Profile Standalone Packaging (`build_release.bat` / `build_release.py`)
`build_release.py` and `build_release.bat` provide a pure-ASCII, 4-profile standalone packager supporting **Cython 3.3 + MSVC** native `.pyd` **Source Code Hardening** (`37` layered package modules, not cryptographic encryption) alongside standard uncompiled Python freezing:

| Profile (`--profile`) | Output Artifact | Compilation, Logging & Privilege Policy | Bundled AI / Runtime Tier |
| :--- | :--- | :--- | :--- |
| **`hardened-full`** (`[1]`) | `dist/OnmyojiHelper_Hardened_Full/` | Cython `37/37` `.pyd` (Source Code Hardening) + 12-key allowlisted `.env` + **Zero-Log by default** (`WARNING` if `ONMYOJI_ENABLE_FILE_LOG=1`) + UAC Admin | `YOLOv8n` (`best.pt`) + `RapidOCR` + Bundled `data/models/*.gguf` (CUDA) |
| **`hardened-lite`** (`[2]`) | `dist/OnmyojiHelper_Hardened_Lite/` | Cython `37/37` `.pyd` (Source Code Hardening) + 12-key allowlisted `.env` + **Zero-Log by default** (`WARNING` if `ONMYOJI_ENABLE_FILE_LOG=1`) + UAC Admin | `YOLOv8n` (`best.pt`) + `RapidOCR` + `FORCE_LITE_ENGINE=1` (0-VRAM Rule Tier) |
| **`eval-sandbox`** (`[3]`) | `dist/OnmyojiHelper_Evaluation_Sandbox/` + **`OnmyojiHelper_Evaluation_Sandbox_Win64.zip`** | Cython `37/37` `.pyd` (Source Code Hardening) + **Zero `.env`** (`.env.example` only) · **Zero-Log by default** · **No UAC** · `demo_default.flag` | Lightweight Offline Evaluation Sandbox (`pywin32` + OpenCV + Symbolic Engine) |
| **`standard-full`** (`[4]`) | `dist/OnmyojiHelper_Standard_Full/` | Standard Python freeze (**No Cython Hardening**) + 12-key allowlisted `.env` + **Zero-Log by default** + UAC Admin | `YOLOv8n` (`best.pt`) + `RapidOCR` + Bundled `data/models/*.gguf` (if present) |

```powershell
pip install -r requirements.txt -r requirements-dev.txt
build_release.bat

# Non-interactive single-profile CLI invocations:
python build_release.py --profile hardened-full --workers 2
python build_release.py --profile eval-sandbox --workers 2
```
Every build passes automated post-build audits verifying clean root layout (`['OnmyojiHelper.exe', 'data']`), profile-matched PE UAC manifest, `37/37` compiled `.pyd` binaries (`0` `.py` leaks on hardened builds — Source Code Hardening only, not cryptographic protection), bundled `pywin32` binary integrity, `.env` allowlist / zero-credential compliance, live **`OnmyojiHelper.exe --smoke-check`** (`exit code 0`), and **Zero-Log by default** compliance (`0` `.log` files unless `ONMYOJI_ENABLE_FILE_LOG=1`).

---

## Repository Structure

```text
onmyoji-tactical-helper/
├── README.md                          # System overview, v2.0.1 architecture, YOLOv8n curves & stress benchmarks
├── SECURITY.md                        # ISO/IEC 27001 & OWASP credential isolation & safety governance
├── .env.example                       # Optional private cloud sync & license config template
├── requirements.txt                   # Pure runtime dependencies
├── requirements-dev.txt               # QA, test coverage, typing & native packaging tools
├── pyproject.toml                     # PEP 621 metadata (v2.0.1) + Ruff, Mypy & Coverage config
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
│   └── onmyoji_helper/                # 37 layered modules (45 Mypy-verified files)
│       ├── domain/                    # Pure models, DraftMatcher, Public Sandbox & Repository
│       ├── decision/                  # DraftStateMachine, XMind DraftEngine, TargetSelector, LLM
│       ├── vision/                    # StateParser, OnmyojiSpatialAddon, TurnDetector, SkillBadge, ActionBar, AutoMode, OCR
│       ├── automation/                # CoordinateMapper, SafetyGuard & AutoBattleExecutor
│       ├── infra/                     # EnvLoader, Win32 APIs, BitBlt, Zero-Log, XOR Sync & RAM/VRAM Guard
│       ├── ui/                        # MainWindow, AITacticalUI, BattleOverlayUI (Red Only), Presenter & Sandbox
│       └── app/                       # Runtime bootstrap, ModeController & BattleCoordinator
├── tests/                             # 11 test modules, 81 passing tests (82.6% core coverage)
└── .github/workflows/ci.yml           # GitHub Actions CI (Ruff + Mypy + Pytest >=70% Core Coverage)
```

---

## Disclaimer

This repository is engineered and published strictly **for software engineering research, architecture demonstration, and educational purposes only**, exploring edge-AI multimodal inference, real-time computer vision tracking under occlusion, deterministic local LLM memory management, mixed-DPI Win32 compositing, and human-in-the-loop desktop UI engineering. It is an independent technical research prototype and is neither affiliated with nor endorsed by NetEase Games. Users are solely responsible for complying with the terms of service of any third-party software.

---

## License

Distributed under the [MIT License](LICENSE).
