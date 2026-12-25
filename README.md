# Onmyoji Tactical Helper — Real-Time Computer Vision & Edge-AI Desktop Architecture Showcase

*A software-engineering architecture research prototype combining custom `YOLOv8n` anti-drift 2D-affine spatial tracking, high-recall `RapidOCR`, rule-based dependency-aware XMind decision trees, and local quantized Gemma-4 LLM inference with deterministic RAM reclamation inside a unidirectional 7-layer modular desktop system.*

[![CI](https://github.com/alexmyc/onmyoji-tactical-helper/actions/workflows/ci.yml/badge.svg)](https://github.com/alexmyc/onmyoji-tactical-helper/actions/workflows/ci.yml)
[![Release v1.0.0](https://img.shields.io/badge/Release-v1.0.0%20Gold%20Master-2EA043?logo=github)](https://github.com/alexmyc/onmyoji-tactical-helper/releases/tag/v1.0.0)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![YOLOv8n](https://img.shields.io/badge/Vision-YOLOv8n%20%2B%202D%20Affine-00B4D8)](docs/model_artifacts/)
[![Gemma-4 GGUF](https://img.shields.io/badge/Edge%20LLM-Gemma--4%20GGUF-FF6F00)](https://github.com/abetlen/llama-cpp-python)
[![RapidOCR](https://img.shields.io/badge/OCR-RapidOCR%20DirectML-2ECC71)](https://github.com/RapidAI/RapidOCR)
[![Tests & Coverage](https://img.shields.io/badge/Tests-71%2F71%20Passing%20(82.1%25%20Core%20Cov)-brightgreen)](pyproject.toml)
[![ISO Practices](https://img.shields.io/badge/Practices-ISO%2FIEC%2025010%20%C2%B7%2027001%20%C2%B7%2029119-0A66C2)](docs/ARCHITECTURE.md#7-engineering-standards-alignment--multi-tier-test-governance)

---

## Overview

**Onmyoji Tactical Helper** is an independent **software engineering architecture research and real-time edge-AI portfolio showcase**. It tackles a demanding desktop systems-engineering problem: orchestrating **multimodal computer vision, hybrid symbolic + local quantized LLM reasoning, deterministic memory lifecycle management, and mixed-DPI transparent HUD compositing** alongside a live 60 FPS DirectX tactical RPG (*Onmyoji*) on consumer hardware—with **zero cloud API latency, zero foreground frame drops, automatic post-match RAM reclamation, and graceful zero-VRAM fallback** on integrated-graphics systems.

| Engineering Dimension | Production Implementation & Verifiable Metric |
| :--- | :--- |
| **Clean Architecture** | Unidirectional **7-layer modular Python 3.12 package** (`34` layered modules, `42` Mypy-verified files, `TacticalEngineProtocol` DI decoupling `infra/` from `decision/`, AST-guarded boundaries, optional Cython `3.3` `.pyd` native compilation) |
| **5v5 Vision & Tracking** | Custom `YOLOv8n` (**`99.5%` peak `mAP@50`**) + RANSAC 2D partial-affine + exact `O(5·K)` DP assignment + symmetric camp drift self-healing (`0.242 ms` P50) |
| **End-to-End Latency** | **`2.220 ms` P50** (`3.045 ms` P99 across 5 post-warmup runs) single-frame `1280×720` CV + Rule + HUD + `125%` DWM DPI pipeline |
| **Edge-LLM Memory Lifecycle** | Deterministic post-match **`Llama.close()` + CUDA purge + Win32 working-set trim** reclaiming **`2,746.1–2,746.3 MB`** private commit RAM across consecutive cycles (`scripts/run_benchmarks.py`) |
| **Verification & Governance** | **`71/71` offline unit, E2E, lifecycle & noisy synthetic CV tests** (**`82.1%` core coverage**, `win32gui` non-Windows guards, mapped to ISO/IEC 25010, 27001, and 29119 practices, zero-log frozen executable audit) |

> **10-Second Interactive Technical Evaluation — Zero-Install Windows Portable Sandbox (`v1.0.0`):**
> 1. **Windows 10/11 (Fastest — Zero Setup)**: Download [**`OnmyojiHelper_Evaluation_Sandbox_Win64.zip`**](https://github.com/alexmyc/onmyoji-tactical-helper/releases/latest/download/OnmyojiHelper_Evaluation_Sandbox_Win64.zip) from [GitHub Releases (`v1.0.0`)](https://github.com/alexmyc/onmyoji-tactical-helper/releases/tag/v1.0.0), unzip, and double-click **`OnmyojiHelper.exe`**—no Python, game client, GPU, `.env`, disk log output, or UAC elevation required.
> 2. **Cross-Platform Source Sandbox (Windows & Linux)**: Run `pip install numpy opencv-python && python run_app.py --demo`.
>
> Both options launch **three synchronized GUI windows** (*Offline Evaluation Sandbox*, *Live Draft & Mode View*, and *AI Tactical Advisor*) powered by the real production engines and built-in bilingual dataset (`27` aliases, `13` unit profiles, `2` playbooks). Step through Ban/Pick counter-chains, dead-branch pivots, mirror-match alerts, or toggle **Green / Yellow / Red** modes directly to inspect live engine telemetry.

---

## Live In-Action Preview

### 1. Yellow Mode (Primary Showcase) — Non-Intrusive Tactical Advisor & Turn-Specific Guidance
![Yellow Mode Passive Tactical Advisor Panel](docs/image/ai_tactical.png)
*Yellow Mode (`WS_EX_NOACTIVATE` floating HUD, zero mouse/keyboard intervention): bridges locked Ban/Pick draft context with real-time action-bar portrait matching and turn detection, guiding ally `[Slot 4]` (`SP Enma`) to cast `[S3]` single-target morph/silence onto priority enemy `[Slot 1]` (`Hatsune Miku`).*

### 2. Full Spatial HUD Telemetry — 5v5 Unit Tracking & Skill Bar Geometry (`125% DWM DPI`)
![Live 5v5 Spatial Tracking and HUD Overlay](docs/image/main_demo.png)
*Live 5v5 PvP spatial tracking on a `1920×1200 @ 125% DWM DPI` display: custom `YOLOv8n` + 2D partial-affine tracking locks ally slots (`[Slot 1..4]` cyan rings), enemy slots (`[Slot 2..5]` red rings), and the primary target crosshair (`Priority Target Lock`), paired with radial-bezel-verified `Skill Bar` button states (`S1..S4`), post-draft `MainWindow` (top-right), and floating `AI Tactical Advisor` (bottom-right).*

---

## Key Engineering Highlights

- **High-Recall Draft OCR & Pure-Domain Semantic Matching**
  - **Unified Upper-Board Dark-Zone Rescue & High-Recall `RapidOCR`** (`vision/draft_ocr_scanner.py`): Configures `RapidOCR` with tuned DBNet recall (`det_thresh=0.14`, `det_unclip_ratio=2.0`, `det_limit_side_len=1440`, `text_score=0.25`, `use_cls=False`, non-spinning ORT sessions), adaptive ROI scaling (`400px` `INTER_LINEAR` upscale on `< 380px`, `1:1` native pixels at `720p–833p`, `440px` `INTER_AREA` downscale on `1080p+`), uniform 4-zone dark-frame enhancement across the full upper board (`x: 0.01..0.99`, eliminating any ally-column blind zone), semantic-anchor Ban-phase side splitting (enemy-ban vs. ally-ban UI cues), top world-chat marquee filtering, merged-first vertical multi-box name assembly, `8×4` local-grid motion-diff gating, and a `3.0s` sliding-window two-tier confidence vote (`>= 0.42` immediate; `0.28..0.42` verified across `2` scans with `len >= 3` edit-distance-1 calligraphy rescue).
  - **Pure-Domain Matcher & In-Place Ban/Pick Upgrades** (`domain/draft_matcher.py`, `decision/draft_fsm.py`): Normalizes Traditional/Simplified variants, prevents single-character substring collisions via exact-match and rarity-prefix precedence (`SP`/`SSR`), prunes subsumed vertical Ban fragments, avoids single-character Ban-badge blocking during Pick phase, applies bounded edit-distance-1 OCR rescue, and upgrades clipped or missing-rarity Bans/Picks in-place within a `3.5s` settle window ahead of the **dependency-aware XMind Counter Engine**.

- **Anti-Drift 5v5 Spatial Tracking & Geometry-Guided 3/4-Skill Detection**
  - **Turn-UI Calibration & Symmetric Drift Self-Healing** (`vision/spatial_tracker.py`, `app/battle_coordinator.py`): Prevents opening cutscene and pre-emptive realm camera skew via **Actionable Skill-Bar Turn-UI Calibration** (`is_my_turn == True` triggers clean `StateParser.reset_baseline()`, with an enemy-first `3.5s` provisional mode forcing mandatory recalibration on our first turn). Fuses custom `YOLOv8n` detection with symmetric 5-unit formation refresh for both enemy and ally camps, dead-slot exclusion, rigid camera-pan pre-alignment for `< 5` surviving units, sanity-bounded RANSAC `cv2.estimateAffinePartial2D`, exact `O(5·K)` order-preserving DP assignment, velocity-adaptive EMA (`3.5s` ultimate-VFX occlusion bridge), and automatic partial-camp drift self-recovery.
  - **High-Recall Turn & Dual-Path 4th-Skill Geometry** (`vision/turn_detector.py`): Preserves full-bar CLAHE + `HoughCircles` + 16-pt Sobel ring turn confirmation (with compact-window resolution-adaptive `param2` and single-button occlusion resilience), while resolving 3- vs. 4-skill layouts via dual-path `slot_1` verification: (1) direct reuse of horizontally aligned full-bar circles checked against 32-pt radial-aligned Sobel gradients, and (2) vectorized right-anchored pitch-extrapolated radial bezel probing (handling dim icons and `16:10` aspect-shifted bars), paired with 2-frame dynamic `3 ↔ 4` mode switching and circular-mask HSV + lit-gold-bezel monochrome active-skill rescue.

- **Deterministic Edge-LLM Memory Lifecycle & OS-Level Symbiosis**
  - **Match-End GGUF RAM & VRAM Reclamation** (`decision/llm_engine.py`, `infra/model_lifecycle.py`, `infra/win32_privilege.py`): Profiles CUDA VRAM and host RAM at runtime to run **Gemma-4 (`Q4_K_M` GGUF)** on NVIDIA GPUs or fall back transparently to zero-VRAM symbolic rules. `ModelLifecycleManager` avoids any upward `infra -> decision` import by consuming `TacticalEngineProtocol` via an injected `engine_factory` wired in `app/bootstrap.py` and `app/battle_coordinator.py`, while delegating `trim_process_memory()` to `infra/win32_privilege.py`. On every match-end path (natural `8s` battle settlement, OCR victory/defeat/lobby reset, manual reset, Green Mode return, or shutdown), it enforces a monotonic `_lifecycle_epoch` race guard and executes explicit **`Llama.close()` (`_stack.close()`)**, double `gc.collect()`, `torch.cuda.empty_cache()` + `ipc_collect()`, and Win32 `SetProcessWorkingSetSize(-1, -1)`—reclaiming **`2,746.1–2,746.3 MB`** of private commit RAM (`2.1–2.2 MB` post-unload working set) across consecutive reload cycles while reloading cleanly on the next 5-pick match entry.
  - **Low-Overhead Host Scheduling & Frozen Zero-Log Policy** (`infra/logger_setup.py`): Drops process scheduling priority to `BELOW_NORMAL_PRIORITY_CLASS`, caps OpenMP/MKL/OpenBLAS/OpenCV/PyTorch threads (`1–2`), cleans up GDI handles deterministically in `finally` blocks, and disables disk log creation completely by default on all frozen `.exe` builds (`sys.frozen == True`, `NullHandler` fallback, zero `logs/` folder or `*.log` writes). Operators can optionally opt in to disk debugging via `ONMYOJI_ENABLE_FILE_LOG=1` (with hardened profiles pre-scoping opt-in verbosity to `ONMYOJI_LOG_LEVEL=WARNING`), while source runs write rotating logs to `logs/app_runtime.log` unless `ONMYOJI_DISABLE_FILE_LOG=1` is set.

- **Mixed-DPI Coordinate Projection & Human-in-the-Loop Override Controls**
  - Shares a unified physical coordinate projection (`project_cropped_to_physical_client`) across the click-through HUD (`WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE`) and UI dispatch layer—maintaining 1:1 alignment across `100% / 125% / 150% / 200%` DWM DPI scaling, `16:10` letterboxes, and negative-coordinate multi-monitor desktops.
  - Implements deterministic safety guardrails: smoothstep cursor interpolation with hover stabilization (`35–50 ms` `MOUSEEVENTF_MOVE` pulse + pre-click re-anchoring), skill-first 2-step dispatch (`[skill] -> 0.20–0.28s -> [target]`) with `1.0–1.5s` settle buffering, `1.2–1.8s` unfinished-turn retry loop capped by a **`MAX_TURN_RETRIES = 5` circuit breaker**, automatic `S1` fallback on orb shortage, UIPI privilege inspection, and **`< 50 ms` `F12` / `ESC` emergency downgrade** to passive Yellow Mode.

- **Dual-Track Data Isolation & Four Standalone Packaging Profiles**
  - **Public Sandbox vs. Optional Private Cloud Sync**: Default zero-config startup (or `--demo`) bundles **27 bilingual sample aliases, 13 shikigami profiles, and 2 playbooks** (`public_demo_data.py`); configuring an untracked local `.env` syncs external Google Sheets tables (`1,128` aliases, `251` unit profiles) with vectorized NumPy XOR local caching.
  - **Dual Release Profiles Security Isolation & Strict `.env` Allowlist** (`build_release.py` & `build_release.bat`): Pure-ASCII builder separating private authorized builds (`hardened-full`, `hardened-lite`, `standard-full`) from public evaluation binaries (`eval-sandbox`). Authenticated builds filter local `.env` entries strictly through a **12-key runtime allowlist** (`PACKAGED_DOTENV_ALLOWED_KEYS`), stripping unrelated local developer variables and comments prior to bundling alongside `best.pt` and optional `.gguf` weights, whereas **`eval-sandbox` ships zero credentials** (`.env.example` only, no UAC, `demo_default.flag`) and compiles all `34` layered modules via **Cython 3.3 + MSVC** into native `.pyd` binaries—verified by automated root-cleanliness, `pywin32` binary, allowlist/credential-isolation, live **`OnmyojiHelper.exe --smoke-check`**, and **zero-log** audits.

---

## System Architecture

The codebase enforces a unidirectional **7-layer modular architecture** (`app / ui` -> `decision / vision / automation` -> `domain / infra`), decoupling pure matching logic, symbolic decision trees, finite-state machines, and spatial trackers from Win32 and Tkinter APIs for deterministic headless testing.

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
        Log["LoggerSetup\n(Frozen .exe Zero-Log Policy / Dev Rotating Log)"]
        Win32["Win32Input · Win32Window · Win32Privilege"]
    end

    subgraph Vision["vision/ — Multimodal Perception"]
        OCR["DraftOcrScanner\n(4-Zone Dark Rescue + 8x4 Grid Diff + 3s Vote)"]
        Tracker["StateParser\n(RANSAC 2D Partial Affine + O(5*K) DP + EMA)"]
        TurnDet["TurnDetector\n(CLAHE Hough + Pitch-Extrapolated 32-pt Radial Slot 1)"]
        ActBar["ActionBarDetector\n(Contrast-Gated Avatar Matching)"]
    end

    subgraph Decision["decision/ & domain/ — Symbolic & Neural Reasoning"]
        Repo["ShikigamiRepository & DraftMatcher\n(Trad/Simp Canon · Edit-1 Rescue · LRU Cache)"]
        FSM["DraftStateMachine\n(Strict Ban Gate · 3.5s Prefix Upgrade · 1..5 Picks)"]
        Tree["XMind DraftEngine\n(Ordered Backbone + Viability Decay + Mirror Alert)"]
        Select["TargetSelector & BattleContextBuilder"]
        LLM["TacticalEngine\n(Gemma-4 GPU + Llama.close() / 0-VRAM Rule Tier)"]
    end

    subgraph AutoUI["automation/ & ui/ — Non-Intrusive HUD & Override Guardrails"]
        Mapper["CoordinateMapper\n(DWM DPI + Letterbox Physical Projection)"]
        Safety["SafetyGuard\n(50 ms F12/ESC Poll + 5-Retry Circuit Breaker)"]
        Exec["AutoBattleExecutor\n(Skill-First Dispatch + S1 Fallback)"]
        HUD["OnmyojiHelperUI · AITacticalUI · BattleOverlayUI · DemoSandbox"]
    end

    Env --> Sync
    Game --> Cap
    Repo -.->|known_ocr_tokens| OCR
    Cap -->|Draft Frames| OCR --> FSM --> Tree --> HUD
    Sync --> Repo & Tree
    Cap -->|5v5 Combat Frames| Tracker & TurnDet & ActBar
    Models --> Tracker & LLM
    Log -.-> Models
    Repo --> Select
    Tracker & TurnDet & ActBar --> Select
    Select --> LLM --> HUD
    Select --> Exec
    Mapper & Safety --> Exec --> Win32 --> Game
    Mapper --> HUD
```

> Detailed mathematical formulations (XMind dead-branch viability decay, quadratic branch sharpening, RANSAC 2D partial-affine + exact `O(5·K)` DP tracking, dual-path radial bezel verification, DWM mixed-DPI projection, and epoch-guarded LLM release) are documented in the [System Architecture Guide](docs/ARCHITECTURE.md).

---

## Verifiable `YOLOv8n` Training Artifacts & Performance Benchmarks

### 1. Detection, Tracking & Recognition Metrics
Full Ultralytics training configuration ([args.yaml](docs/model_artifacts/args.yaml)), per-epoch logs ([results.csv](docs/model_artifacts/results.csv)), label distribution ([labels.jpg](docs/model_artifacts/labels.jpg)), PR/F1 curves ([BoxPR_curve.png](docs/model_artifacts/BoxPR_curve.png), [BoxF1_curve.png](docs/model_artifacts/BoxF1_curve.png)), and confusion matrices ([confusion_matrix.png](docs/model_artifacts/confusion_matrix.png), [confusion_matrix_normalized.png](docs/model_artifacts/confusion_matrix_normalized.png)) are archived in [`docs/model_artifacts/`](docs/model_artifacts/) (binary `.pt` weights and raw screenshot datasets remain git-ignored).

- **Dataset & Validation Split Disclosure**: Compact isometric 5v5 PvP dataset comprising **16 training scenes (`121` annotated unit boxes: `62 enemy`, `59 ally`; `batch=4`, `imgsz=640`)** and a **validation split (`20` unit boxes: `10 enemy`, `10 ally`, which was also used to select the peak checkpoint rather than a separate held-out test set)**. Transfer-trained from `yolov8n.pt` for `150 epochs` (`110.1s` on CUDA) with `randaugment`, `mosaic=1.0` (`close_mosaic=10`), `erasing=0.4`, `hsv_h=0.015, hsv_s=0.70, hsv_v=0.40`, `translate=0.10, scale=0.20, fliplr=0.50`:
  - **Peak Checkpoint — Epoch 98 (`best.pt`)**: **`mAP@50`: `99.5%`** · **`Precision`: `89.0%`** · **`Recall`: `93.5%`** · **`mAP@50-95`: `60.1%`**
  - **Final Epoch — Epoch 150 (`last.pt`)**: **`mAP@50`: `94.4%`** · **`Precision`: `95.9%`** · **`Recall`: `87.4%`** · **`mAP@50-95`: `52.2%`**

![YOLOv8n 150-Epoch Training and Validation Curves](docs/model_artifacts/results.png)

| Perception / Reasoning Module | Verifiable Metric | Technical Design Note |
| :--- | :---: | :--- |
| **`YOLOv8n` 5v5 Unit Detector (`best.pt` / `last.pt`)** | **Peak Ep.98 `mAP@50`: `99.5%` (`mAP@50-95`: `60.1%`)** · **Final Ep.150 `mAP@50`: `94.4%` (`mAP@50-95`: `52.2%`)** | Validation split metrics in [results.csv](docs/model_artifacts/results.csv); tight-IoU variance from ornate skins/halos is smoothed downstream by velocity-adaptive EMA + RANSAC affine anchors |
| **Anti-Drift 2D Affine + DP Tracker (`StateParser`)** | **`100%` slot retention** (`< 10 px` mean error under `±4 px` jitter + dropouts + KOs) | Symmetric enemy/ally baseline refresh + exact `O(5·K)` DP assignment + rigid pre-alignment + partial-camp drift self-healing (`tests/test_spatial_tracker.py`, `tests/test_vision_synthetic_regression.py`) |
| **Turn & Dual-Path 3/4-Skill Verifier (`TurnDetector`)** | **68/68 (`100%`) multi-res real-frame audit (`0` FPs)** | Restored full-bar CLAHE Hough + 16-pt Sobel ring + pitch-extrapolated 32-pt radial bezel `slot_1` probe + dynamic `3 ↔ 4` switching + lit-gold-bezel monochrome rescue |
| **High-Recall Draft `RapidOCR` + `DraftMatcher`** | **`det_thresh=0.14` · 4-zone dark rescue · `3.0s` vote** | Trad/Simp canonicalization, single-char collision guard, edit-distance-1 rescue, `3.5s` in-place clipped-prefix pick upgrades, `25s` Post-5-Pick Extra-Ban tracking, and pinned `rapidocr-onnxruntime==1.4.4` stability |
| **Local Gemma-4 GGUF RAM Lifecycle (`ModelLifecycleManager`)** | **`2,746.1–2,746.3 MB` private RAM reclaimed per cycle** (`3,755.5 MB -> 1,007.2–1,009.4 MB`; `2.1–2.2 MB` WS) | Reproducible 2-cycle measurement in [scripts/run_benchmarks.py](scripts/run_benchmarks.py) & [docs/BENCHMARKS.json](docs/BENCHMARKS.json) with `gemma-4-E2B-it-Q4_K_M.gguf` (`2.89 GB`), Protocol DI, `Llama.close()`, double GC, CUDA cache purge, and Win32 working-set trim |

### 2. Reproducible Offline Microbenchmarks & Edge-LLM Memory Lifecycle (`P50 / P95 / P99`)
Measured on Python `3.12.1` (`Windows x64`) using a **warm-up pass followed by 5 independent runs per stage** (reporting medians and `P99` stdev) via [scripts/run_benchmarks.py](scripts/run_benchmarks.py) — reproduce locally anytime with `python scripts/run_benchmarks.py` (or `python scripts/run_benchmarks.py --skip-llm-memory` on CPU-only/CI hosts; raw output in [docs/BENCHMARKS.json](docs/BENCHMARKS.json)):

| Pipeline Stage (`scripts/run_benchmarks.py`) | P50 (ms) | P95 (ms) | P99 (ms) | Mean (ms) | P99 Stdev (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`xmind_counter_tree_scoring`** (viability decay + mirror check) | **`0.058`** | **`0.060`** | **`0.063`** | `0.058` | `0.015` |
| **`shikigami_repo_lru_lookup`** (`@lru_cache` tag query) | **`< 0.001`** | **`< 0.001`** | **`< 0.001`** | `< 0.001` | `< 0.001` |
| **`noisy_2d_affine_spatial_tracker`** (RANSAC affine + `O(5·K)` DP + EMA) | **`0.242`** | **`0.266`** | **`0.349`** | `0.244` | `0.074` |
| **`mixed_dpi_coordinate_projection`** (`125% DPI` + `16:10` letterbox) | **`0.003`** | **`0.003`** | **`0.003`** | `0.003` | `< 0.001` |
| **`draft_roi_motion_diff_gate`** (`120×80` `INTER_AREA` Gaussian absdiff gate) | **`0.423`** | **`0.431`** | **`0.454`** | `0.424` | `0.014` |
| **`turn_detector_sobel_hsv_full_pass`** (`1280×720` Hough + radial bezel + HSV) | **`1.786`** | **`1.970`** | **`2.397`** | `1.821` | `0.254` |
| **`e2e_synthetic_frame_to_hud`** (`1280×720` Frame -> CV + Rule + HUD + `125%` DPI) | **`2.220`** | **`2.602`** | **`3.045`** | `2.271` | `0.107` |

#### Reproducible Local GGUF Load / Unload Memory Reclamation (`gemma-4-E2B-it-Q4_K_M.gguf`, `2.89 GB`)
Executed by the same `python scripts/run_benchmarks.py` harness (gracefully skipped when no local `.gguf` file or CUDA runtime is present):

| Match Cycle | Load (s) | Unload (s) | Loaded Private (MB) | Unloaded Private (MB) | Reclaimed Private (MB) | Loaded Working Set (MB) | Unloaded Working Set (MB) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cycle 1** | `4.623` | `0.559` | `3,753.5` | `1,007.2` | **`2,746.3`** | `1,661.6` | **`2.2`** |
| **Cycle 2** | `2.459` | `0.554` | `3,755.5` | `1,009.4` | **`2,746.1`** | `1,583.6` | **`2.1`** |

*Measured sleep-mode polling overhead (`1.2s` static motion-diff gate, `16` logical cores): **`0.433%` single-core / `0.027%` host-normalized CPU** (adaptive runtime OCR cadence: `0.5s` Ban wait / `0.7s` active draft / `1.2s` sleep / `4.5s` in-battle; [docs/BENCHMARKS.json](docs/BENCHMARKS.json)). Live hardware reference (`RTX 3080` Laptop GPU, `1920×1200 @ 125% DPI`): GDI `BitBlt` + border crop `~1.8 ms`, `YOLOv8n` forward pass `~8 ms` (CUDA `640px`) / `~28 ms` (CPU `480px`), `SafetyGuard` hotkey poll `50 ms`.*

---

## Tri-State Operating Modes

Click the status indicator dot in the top-left corner of the main window to cycle modes:

- 🟢 **Green Mode (Draft Decision Support)** — Runs high-recall Ban/Pick OCR, XMind counter recommendations, and opponent predictions with **0 MB GPU VRAM** and **0 MB LLM RAM** footprint.
- 🟡 **Yellow Mode (Passive Visual HUD + Tactical Advisor — Primary Showcase)** — Lazily loads `YOLOv8n` and Gemma-4 (or 0-VRAM rules) on 5v5 battle entry, rendering click-through (`WS_EX_TRANSPARENT | WS_EX_NOACTIVATE`) target lock rings, skill availability boxes, and live tactical advice with **zero input injection**, and releases local LLM/YOLO memory automatically upon match settlement.
- 🔴 **Red Mode (Closed-Loop UI Automation Research)** — Studies closed-loop coordinate projection and skill-first 2-step UI dispatch (`[skill button] -> 0.20–0.28s -> [target unit]`) with `1.0–1.5s` camera-settle buffering, `1.2–1.8s` unfinished-turn retries (`MAX_TURN_RETRIES = 5` circuit-breaker downgrade), and `S1` orb-shortage fallback. Pressing **`F12`** or **`ESC`** yields control back to passive Yellow Mode in `< 50 ms`.

---

## Engineering Standards & Quality Assurance

This repository's design, credential boundaries, and automated verification pipeline are **mapped to ISO/IEC 25010, 27001, and 29119 practices** (internal engineering governance, not formal third-party certification):

- **ISO/IEC 25010 (Software Product Quality Practices)**:
  - *Functional Suitability*: Strict unidirectional **7-layer dependency graph** decoupling pure domain matchers, symbolic counter-trees, and finite-state machines from Win32 GDI/SendInput and Tkinter GUI layers, plus `TacticalEngineProtocol` DI in `infra/model_lifecycle.py` verified by AST boundary tests.
  - *Performance Efficiency & Resource Utilization*: Deterministic sub-`3 ms` median E2E perception-to-HUD latency (`P50 = 2.220 ms`, `P99 = 3.045 ms`), `8×4` grid motion-diff OCR gating (`0.433%` single-core / `0.027%` host idle CPU at `1.2s` cadence), `BELOW_NORMAL_PRIORITY_CLASS`, `1–2` thread OpenMP/BLAS caps, and reproducible match-end GGUF RAM/VRAM reclamation (`2,746.1–2,746.3 MB` private commit freed).
  - *Reliability*: Actionable `is_my_turn` skill-bar baseline calibration, symmetric camp drift self-healing, `< 50 ms` `F12`/`ESC` emergency brake, `MAX_TURN_RETRIES = 5` circuit breaker, `S1` orb-shortage downgrade, zero-VRAM rule fallback, and 10-consecutive-match lifecycle stability verification.
  - *Maintainability & Portability*: `Ruff` + `Mypy` static verification across all **42 source files**, zero import-time side effects, `pytest.importorskip("win32gui")` cross-platform collection guards, pinned `rapidocr-onnxruntime==1.4.4` stability, and cross-platform Windows/Linux `--demo` interactive sandbox.
- **ISO/IEC 27001 & OWASP (Credential & Privilege Governance Practices)**: Documented in [SECURITY.md](SECURITY.md) — enforces untracked `.env` secret isolation, a strict 12-key `.env` packaging allowlist (`PACKAGED_DOTENV_ALLOWED_KEYS`), credential-free default `.exe` packaging (`eval-sandbox`), zero-disk-log frozen executable runtime defaults (with optional `ONMYOJI_ENABLE_FILE_LOG=1` opt-in), conditional least-privilege Windows UAC elevation, and `%LOCALAPPDATA%` vectorized XOR cache obfuscation.
- **ISO/IEC/IEEE 29119 (Multi-Tier Test Governance Practices)**: Documented in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#7-engineering-standards-alignment--multi-tier-test-governance) — spans deterministic domain/symbolic unit tests, noisy synthetic CV regression (`±4 px` jitter, KOs, `3.0s` occlusion, flashbangs, busy `slot_1` backgrounds, `16:10` shifted 4-skill bars), match-end LLM release + epoch-guard integration, frozen zero-log verification, `.env` allowlist & benchmark skip tests, cross-platform `--demo` GUI smoke tests, and headless CI gates.

---

## Technical Evaluation Quickstart & Build Guide

### 1. Option A (Fastest — Zero-Install Windows 64-bit Portable Evaluation Sandbox)
Designed for engineering reviewers and technical evaluators on Windows 10/11 who want instant interactive inspection with **zero Python setup, zero game client, zero model weights, zero `.env`, zero disk log output, and zero UAC prompt**:
1. Download [**`OnmyojiHelper_Evaluation_Sandbox_Win64.zip`**](https://github.com/alexmyc/onmyoji-tactical-helper/releases/latest/download/OnmyojiHelper_Evaluation_Sandbox_Win64.zip) directly from [GitHub Releases (`v1.0.0`)](https://github.com/alexmyc/onmyoji-tactical-helper/releases/tag/v1.0.0).
2. Extract the archive and double-click **`OnmyojiHelper.exe`**.
3. The executable detects `data/demo_default.flag` and immediately opens the **Main Draft & Mode Window**, **AI Tactical Advisor**, and **Offline Evaluation Sandbox** side-by-side (`Offline Demo` dataset: `27` bilingual aliases, `13` combat profiles, `2` playbooks). Step through all 4 PvP scenarios, switch playbooks, or click **Green / Yellow / Red** modes on either window to inspect real-time engine decisions.

### 2. Option B (Cross-Platform Source Sandbox — Windows & Linux)
Run directly from source on Windows or Linux with no game window, GPU, external weights, or `.env`:
```bash
# Minimal cross-platform install for the offline interactive sandbox:
pip install numpy opencv-python

# Or install the full Windows CV + ONNX OCR runtime:
pip install -r requirements.txt

python run_app.py --demo
```

### 3. Run QA Gate (`71/71` Tests, Coverage Transparency, Mypy, Ruff & Benchmarks)
Install QA/development tools from `requirements-dev.txt` and run all **71** offline tests (on non-Windows hosts lacking `pywin32`, `pytest.importorskip("win32gui")` gracefully skips the 4 Win32 test modules so cross-platform collection succeeds cleanly with **48** collected tests):
```powershell
pip install -r requirements-dev.txt
pytest -v --cov=onmyoji_helper --cov-report=term-missing --cov-fail-under=70
mypy src
ruff check src tests scripts run_app.py build_release.py
python scripts/run_benchmarks.py
```
- **Coverage Scope Transparency**: Headless CI enforces **`>= 70%`** coverage across the decoupled core decision, vision, domain, automation, and sync-parser layers (currently **`82.1%`** across `3,443` statements). Full-repository line coverage—when counting interactive Tkinter GUI windows, Win32 GDI/SendInput syscalls, and CUDA/GGUF model loaders—stands at **`67.0%`** (`6,466` statements).

### 4. Live HUD Execution & Optional Private Cloud Sync (`.env`)
- **Public Sandbox Mode (Default)**: Launching `python run_app.py` without `.env` loads the built-in sample dataset (`public_demo_data.py`: `27` aliases, `13` tags, `2` playbooks).
- **Private Cloud Mode**: Copy `.env.example` to `.env` (git-ignored) and configure your Google Sheets IDs (`1,128` aliases / `251` unit tags) and license CSV URL. Launching `python run_app.py` requests Windows UAC elevation (for inspecting elevated DirectX windows under Windows UIPI) and syncs your live tables.

### 5. Multi-Profile Standalone Packaging (`build_release.bat` / `build_release.py`)
`build_release.py` and `build_release.bat` provide a pure-ASCII, 4-profile standalone packager supporting **Cython 3.3 + MSVC** native `.pyd` compilation (`34` layered package modules) alongside a standard unencrypted Python freeze:

| Profile (`--profile`) | Output Artifact | Compilation, Logging & Privilege Policy | Bundled AI / Runtime Tier |
| :--- | :--- | :--- | :--- |
| **`hardened-full`** (`[1]`) | `dist/OnmyojiHelper_Hardened_Full/` | Cython `.pyd` + Allowlisted `.env` + Zero disk log by default (`WARNING` if opt-in) + UAC Admin | `YOLOv8n` (`best.pt`) + `RapidOCR` + Bundled `data/models/*.gguf` (CUDA) |
| **`hardened-lite`** (`[2]`) | `dist/OnmyojiHelper_Hardened_Lite/` | Cython `.pyd` + Allowlisted `.env` + Zero disk log by default (`WARNING` if opt-in) + UAC Admin | `YOLOv8n` (`best.pt`) + `RapidOCR` + `FORCE_LITE_ENGINE=1` (0-VRAM Rule Tier) |
| **`eval-sandbox`** (`[3]`) | `dist/OnmyojiHelper_Evaluation_Sandbox/` + **`OnmyojiHelper_Evaluation_Sandbox_Win64.zip`** | Cython `.pyd` + **Zero `.env`** (`.env.example` only) · Zero disk log · **No UAC** · `demo_default.flag` | Lightweight Offline Evaluation Sandbox (`pywin32` + OpenCV + Symbolic Engine) |
| **`standard-full`** (`[4]`) | `dist/OnmyojiHelper_Standard_Full/` | Standard Python freeze (**no Cython**) + Allowlisted `.env` + Zero disk log by default + UAC Admin | `YOLOv8n` (`best.pt`) + `RapidOCR` + Bundled `data/models/*.gguf` (if present) |

```powershell
pip install -r requirements.txt -r requirements-dev.txt

# Interactive 4-profile pure-ASCII builder menu:
build_release.bat

# Or build a specific profile non-interactively:
python build_release.py --profile hardened-full --workers 2
python build_release.py --profile hardened-lite --workers 2
python build_release.py --profile eval-sandbox --workers 2
python build_release.py --profile standard-full
```
Every build executes an automated post-build audit verifying clean root layout (`['OnmyojiHelper.exe', 'data']`), profile-matched PE UAC manifest, `34/34` compiled `.pyd` binaries with **zero `.py` source residue** on hardened profiles, bundled `win32gui*.pyd` / `pywintypes*.dll` integrity, strict `.env` allowlist compliance (`PACKAGED_DOTENV_ALLOWED_KEYS`) on authenticated builds, zero `.env` bundling on `eval-sandbox`, a live **`OnmyojiHelper.exe --smoke-check`** zero-crash startup check, and **zero `logs/` folder or `*.log` file creation** prior to `.zip` generation.

---

## Repository Structure

```text
onmyoji-tactical-helper/
├── README.md                          # System overview, live previews, YOLOv8n curves & benchmarks
├── SECURITY.md                        # ISO/IEC 27001 & OWASP credential isolation & disclosure policy
├── .env.example                       # Optional private cloud sync & license config template
├── requirements.txt                   # Pure runtime dependencies
├── requirements-dev.txt               # QA, test coverage, typing & native packaging tools
├── pyproject.toml                     # PEP 621 metadata (v1.0.0) + Ruff, Mypy & Coverage config
├── docs/
│   ├── ARCHITECTURE.md                # System Architecture Guide (math models, CV, LLM lifecycle)
│   ├── BENCHMARKS.json                # Reproducible latency & local GGUF memory reclamation metrics
│   ├── model_artifacts/               # Verifiable YOLOv8n args.yaml, results.csv, PR/F1 & matrices
│   └── image/                         # Live 125% DPI Yellow & Red Mode HUD screenshots
├── scripts/
│   └── run_benchmarks.py              # Reproducible micro + E2E latency & LLM memory harness
├── run_app.py                         # Pre-import DPI & conditional UAC bootstrapper
├── build_release.bat                  # Pure-ASCII interactive 4-profile release builder menu
├── build_release.py                   # Multi-profile Cython 3.3 .pyd & PyInstaller packager
├── src/
│   └── onmyoji_helper/
│       ├── domain/                    # Pure models, DraftMatcher, Public Sandbox & Repository
│       ├── decision/                  # DraftStateMachine, XMind DraftEngine, TargetSelector, LLM
│       ├── vision/                    # StateParser (RANSAC+DP), TurnDetector, ActionBar, OCR
│       ├── automation/                # CoordinateMapper, SafetyGuard & AutoBattleExecutor
│       ├── infra/                     # EnvLoader, Win32 APIs, BitBlt, Zero-Log, XOR Sync & RAM/VRAM Guard
│       ├── ui/                        # MainWindow, AITacticalUI, BattleOverlayUI & DemoSandbox
│       └── app/                       # Runtime bootstrap, ModeController & BattleCoordinator
├── tests/                             # Offline unit, golden E2E, lifecycle & noisy synthetic CV suite (71 tests)
└── .github/workflows/ci.yml           # GitHub Actions CI (Ruff + Mypy + Pytest >=70% Core Coverage)
```

---

## Disclaimer

This repository is engineered and published strictly **for software engineering research, architecture demonstration, and educational purposes only**, focusing on edge-AI multimodal inference, real-time computer vision tracking under visual occlusion, deterministic local LLM memory management, mixed-DPI Win32 window compositing, and human-in-the-loop desktop UI engineering. It is an independent technical research prototype and is neither affiliated with nor endorsed by NetEase Games. Users are solely responsible for complying with the terms of service of any third-party software when experimenting with desktop automation capabilities.

---

## License

Distributed under the [MIT License](LICENSE).
