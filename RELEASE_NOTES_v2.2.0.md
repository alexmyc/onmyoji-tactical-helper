# Release Notes — `v2.2.0` (Final Official Release)

**Onmyoji Tactical Helper (`v2.2.0`)** consolidates 7 packages organized across 3 dependency tiers (with composition-time lazy factory wiring in the evaluation sandbox UI), deterministic action-plan isolation, state-gated cutscene & transformation watchdogs, dual-path fast match settlement, epoch-guarded local Gemma-4 memory lifecycle reclamation, 1:1 mixed-DPI/negative-origin coordinate projection, and a zero-install HR Interactive Browser Showcase into a single verified release.

---

## Key Architectural & Reliability Highlights

- **3-Tier, 7-Package Modular Architecture (`37` Packaged Modules / `45` Source Files)**
  - Implements **7 packages organized across 3 dependency tiers (with composition-time lazy factory wiring in the evaluation sandbox UI)** (`app / ui -> decision / vision / automation -> domain / infra`), verified via AST boundary tests on `infra/` and `domain/` (`test_infra_and_domain_enforce_unidirectional_import_boundaries`), `TacticalEngineProtocol` constructor dependency injection in `ModelLifecycleManager`, and Cython 3.3 `.pyd` Source Code Hardening (`37/37` binaries).
- **Deterministic Action Isolation vs. Advisory LLM Commentary**
  - Structurally isolates actionable click plans (`DeterministicActionPlan` built solely by `TargetSelector` + `ShikigamiRepository`) from optional local Gemma-4 GGUF output (`LLMAdviceResult`), ensuring advisory LLM strings never override `chosen_skill` or `target_slot`. Single-target actions also verify valid mapped coordinates prior to clicking any skill slot.
- **State-Gated Watchdogs, Cutscene Immunity & Fast Match Settlement**
  - **`COMBAT_CONFIRM_FRAMES = 2` Pre-Battle Confirmation Lock**: Prevents premature match-end resets during 0-target Onmyoji selection screens before both opposing sides establish followable targets, paired with `DraftStateMachine`'s `25.0s` post-5-pick preemption guard (`POST_FIVE_PICK_BAN_GUARD_SEC = 25.0`).
  - **Transformation & Cutscene Immunity (`AutoModeState.HIDDEN`)**: Freezes short `2.0s` visible-control wipe timers whenever bottom-left battle controls disappear (`HIDDEN`) or `is_my_turn == True`, retains existing tactical commentary across transient empty detections (`preserve_advice_on_empty`), vetoes combat OCR preemption while controls are visible (`combat_control_visible`), requires high-confidence draft tokens (`>= 0.72`) plus top-strip marquee filtering, and prevents single-box portrait flickers from clearing the `HIDDEN` timer unless `>= 2` followable units per side return together.
  - **Fast Settlement Termination**: Settles within **`2.0s`** when visible `MANUAL`/`AUTO` controls are present and Overlay tracking reports zero followable units on either or both sides; probes `detect_settlement_screen_banner()` every `0.45s` (`>= 0.45` confidence) under `HIDDEN` missing-unit frames for **`<= 1.5s`** termination, backed by a **`4.8s`** anti-flicker `HIDDEN` timeout and zero-lag `wait_for_match_end_or_timeout()` UI wakeup.
- **Single-Per-Turn Bypass Recovery & Oscillation Latch**
  - `AutoModeButtonDetector` cross-checks bottom-left `MANUAL`/`AUTO`/`HIDDEN` text against the bottom-right 6-portrait auto-skill bar (`18/18` on clean offline recorded 1080p frames). The Red Mode `Manual -> Auto -> Manual` recovery state machine enforces `MAX_BYPASS_PER_TURN = 1`, `BYPASS_POST_RESTORE_COOLDOWN_SEC = 10.0`, `BYPASS_CLICK_COOLDOWN_SEC = 0.85`, `MAX_CONSECUTIVE_BYPASSES = 2`, `TRIGGERING -> HIDDEN` cutscene handoff, `12.0s` `pending_auto_restore` tracking, interrupt warnings on `F12` or mode downgrades, and `MAX_TURN_RETRIES = 5` circuit-breaking.
- **Non-Blocking Entry & Double-Epoch GPU/RAM Reclamation**
  - `ensure_battle_ready()` decouples HUD startup (`2.78 ms` readiness alongside a `1.5s` simulated GGUF load) from background `LLMAsyncLoader` initialization, while `ModelLifecycleManager` double-checks `_lifecycle_epoch` before engine construction and mounting, freeing **`2,746.7–2,747.5 MB`** private commit (`scripts/run_benchmarks.py`) via post-join `Llama.close()`, CUDA cache purge, and Win32 working-set trimming (**`2,756.34 MB` RSS reclaimed (peak `2,895.36 MB`)**, `+0.30 MB` drift across 9/9 stress unloads on the test host).
- **1:1 Mixed-DPI, Negative-Origin Multi-Monitor Geometry & Security Isolation**
  - Shared `GetClientRect + ClientToScreen` / `project_cropped_to_physical_client()` mapping handles `100%–200%` DPI scaling, negative secondary monitor coordinates (`x < 0`), `16:10` letterboxes, symmetric-only `crop_black_borders()`, `0 px²` exterior `AITacticalUI` docking, and `HWND_TOPMOST` `BattleOverlayUI` Z-order recovery. Frozen binaries enforce **Zero-Log by default**, packaged `.env` files filter strictly against a 12-key allowlist, and the `--demo` source sandbox guards desktop fallback capture with Win32 `WindowFromPoint` occlusion checks and hard-blocks physical `SendInput` clicks in Virtual Red Mode (`0` physical clicks).

---

## Interactive Browser Showcase (`v2.2.0` — No Download Required)

Hiring managers and non-technical reviewers can evaluate the full workflow directly in Chrome, Edge, or mobile browsers with zero installation, zero downloads, and zero OS input:

- **Launch Live HR Showcase (GitHub Pages):** [**`https://alexmyc.github.io/onmyoji-tactical-helper/`**](https://alexmyc.github.io/onmyoji-tactical-helper/) *(or open `docs/index.html` offline)*
- **Includes:** Stage 1 (`Read & Adapt` Draft/OCR auto-pivot), Stage 2 (`Think & Advise` with `Try an Unsafe AI Suggestion` Rule Engine firewall demo), Stage 3 (`Preview Safe Action` pixel-aligned SVG tracking + two-step virtual execution + cutscene obstruction guard), and an optional 45-second Guided Tour.
- *(For developers testing locally from source: `pip install numpy opencv-python && python run_app.py --demo`.)*

---

## Verification & Benchmark Summary (`v2.2.0`)

| Check / Benchmark (`v2.2.0`) | Measured Result | Scope / Qualification |
| :--- | :---: | :--- |
| **Static Lint (`ruff`) & Type Checks (`mypy`)** | **`0` errors** (`45` source files + guard tests) | `ruff check src tests scripts run_app.py build_release.py`, `mypy src`, `mypy tests/test_zero_regression_guards.py` |
| **Windows Automated Suite (`pytest --cov`)** | **`133/133` passed (`84.00%` core cov / `72.24%` full-repo)** | `14` test modules, `4,574` scoped statements (`9,350` total unfiltered; `ui/`, `app/`, Win32 & GGUF loaders omitted per [pyproject.toml](pyproject.toml)) |
| **No-ML CI & Stub-Free Linux Simulations** | **`133 passed (84.06%)` / `102 passed, 10 skipped (82.90%)`** | Clean headless Linux collection via `pytest.importorskip("win32gui")` + `(ImportError, NotImplementedError, OSError)` guards |
| **Synthetic Frame-to-HUD E2E (`1280x720`, 5-run)** | **`2.470 ms` P50 · `2.924 ms` P99** | Host-scoped `scripts/run_benchmarks.py` (`Windows 10 x64`, `16` logical cores); idle diff-gate `0.3906 ms/poll` (`0.0020%` normalized) |
| **GGUF Load / Unload RAM Reclamation (`2.89 GB`)** | **`2,747.5 MB` / `2,746.7 MB` reclaimed** | `Llama.close()` + CUDA purge + Win32 trim (`2.1 MB` unloaded WS); actual deltas depend on OS memory manager & GPU driver |
| **9-Cycle Recorded 1080p Stress (`RTX 3080 Laptop`)** | **`13.13 ms` E2E P50 · `100.0%` 5/5-or-grace** | Host- & recording-scoped offline stress sample (`105` unique frames, `+0.30 MB` RSS drift across `9/9` unloads) |

---

## Known Limitations

- Windows `10/11` is required for live capture (`BitBlt`/`DWM`), `WS_EX_NOACTIVATE` HUD compositing, and user-space `SendInput` automation; perception ROIs target `16:9` / `16:10` layouts without corner occlusion.
- Bundled `YOLOv8n` weights (`99.5% mAP@50` on a 20-box checkpoint validation split across 16 training scenes in [docs/model_artifacts/](docs/model_artifacts/)) represent a compact personal dataset rather than universal generalization across unseen skins or heavy VFX.
- Emergency hotkey monitoring polls at `50 ms` intervals in user space rather than hard real-time kernel hooks; Cython `.pyd` compilation (`Source Code Hardening`) and NumPy XOR cache obfuscation deter casual inspection rather than determined reverse engineering.
- **License & Responsible Use**: Distributed under [GNU AGPL-3.0-or-later](LICENSE) in alignment with `ultralytics` (`AGPL-3.0`). Automated clicking against live online game clients may violate publisher Terms of Service (ToS); both the interactive browser showcase and `--demo` source sandbox hard-block all OS physical clicks (`0 physical clicks`). Game screenshots in [`docs/image/`](docs/image/) are for non-commercial technical demonstration only; all game assets and trademarks belong to **NetEase Games** and their respective rights holders.
