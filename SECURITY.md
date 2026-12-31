# Security Policy & Credential Isolation Governance

This document outlines the credential-isolation controls, **Zero-Log by default** runtime behavior, process-privilege boundaries, and vulnerability-reporting process for **Onmyoji Tactical Helper** (an independent personal desktop systems project), self-mapped to **ISO/IEC 25010, 27001, and 29119** concepts alongside **OWASP Desktop Application Security** practices (internal engineering checklist, not external certification).

---

## 1. Supported Versions

| Release Track | Version | Security & Dependency Updates |
| :--- | :---: | :--- |
| **Current Release** | `v2.2.x` | Active (`main` branch & `v2.2.0` official release) |
| **Prior Releases** | `< 2.2.0` | Superseded and archived off the active release track |

---

## 2. Dual-Track Credential, Log & Data Isolation (Self-Mapped to `ISO/IEC 27001` Practices)

To support offline technical evaluation without bundling private data sources, endpoint URLs, or local diagnostic logs, the repository separates source control, runtime initialization, and binary distribution across two tracks:

1. **Zero Tracked Secrets or Model Binaries in Source Control**:
   - Local `.env` files, neural model weight binaries (`*.pt`, `*.gguf`), runtime logs (`logs/`), and build artifacts (`dist/`, `build/`, `*.zip`) are excluded via `.gitignore`.
   - Only the sanitized configuration template ([.env.example](.env.example)), containing empty keys, is tracked in Git.
2. **Credential-Free Default Packaging, Virtual Input Isolation & Strict `.env` Allowlist (`build_release.py`)**:
   - Running `python build_release.py` (default mode or `--profile eval-sandbox`) bundles `.env.example` only, applies Cython `.pyd` **Source Code Hardening** (deterring casual source inspection, not cryptographic protection), writes `data/demo_default.flag`, omits UAC elevation, strips unused CUDA/cuBLAS DLLs (`746.2 MB`), publishes a matching `.sha256` verification file (`OnmyojiHelper_EvalSandbox_Win64.zip.sha256`), and **does not** copy any local `.env` into `dist/OnmyojiHelper_Evaluation_Sandbox/data/` or `OnmyojiHelper_EvalSandbox_Win64.zip`.
   - **Virtual Red Mode Input Hard-Block (`sandbox_virtual_mode=True`) & Occlusion Guard**: Inside `eval-sandbox` live window capture (`DemoSandboxWindow`), `AutoBattleExecutor._humanized_click()` and `click_normalized_point()` hard-block all Win32 `SendInput` events (`physical_clicks == 0`)—drawing HUD virtual click reticles and `[Virtual Execution Log]` entries (`SANDBOX DRY-RUN: Physical Click Blocked`) instead, while `CaptureEngine.is_client_region_occluded()` checks `WindowFromPoint` before falling back to `PIL.ImageGrab` (`Target browser window occluded — bring YouTube window to front`). Live builds remain strictly separated (`sandbox_mode=False`, `sandbox_virtual_mode=False`).
   - Private configuration is bundled **only** when the operator explicitly selects a local private profile (`--profile hardened-full | hardened-lite | standard-full`), and `rewrite_packaged_dotenv()` filters entries strictly against a 12-key runtime allowlist (`PACKAGED_DOTENV_ALLOWED_KEYS`), stripping unrelated local developer variables and comments before writing `data/.env`. Post-build checks verify root layout cleanliness, `.env` allowlist / zero-credential compliance, `37/37` native `.pyd` binaries with `0` `.py` source files on hardened builds, `OnmyojiHelper.exe --smoke-check` execution, and **Zero-Log by default** behavior.
3. **Zero-Log by Default Runtime Policy (`infra/logger_setup.py`)**:
   - Packaged frozen `.exe` builds (`getattr(sys, "frozen", False) == True`) use a **Zero-Log by default** policy—disabling rotating disk file logging (`logging.NullHandler` fallback when `sys.stdout is None`) so `logs/` directories and `*.log` files are not created during normal runs or evaluation.
   - Operators can opt in to diagnostic disk logging explicitly via `ONMYOJI_ENABLE_FILE_LOG=1` (hardened profiles additionally set `ONMYOJI_LOG_LEVEL=WARNING` in their allowlisted `data/.env`). Source runs write rotating logs to `logs/app_runtime.log` unless `ONMYOJI_DISABLE_FILE_LOG=1` is set.
   - Step 6 of `build_release.py` checks that zero `logs/` folders or `*.log` files are created during `OnmyojiHelper.exe --smoke-check`.
4. **Public Sandbox Fallback (`--demo` & Zero-Config Startup)**:
   - When `.env` is absent or `--demo` is supplied, `EnvLoader`, `AuthService`, and `SheetsSyncStore` skip external network calls and Windows UAC elevation prompts, running offline against the built-in sample dataset (`src/onmyoji_helper/domain/public_demo_data.py`).
5. **Local Cache Obfuscation (Non-Cryptographic)**:
   - When Private Cloud Sync is configured via an untracked `.env`, synced tables are stored under `%APPDATA%` using lightweight NumPy XOR obfuscation (`np.bitwise_xor`) to deter casual plaintext inspection rather than plain text files; this is **not** cryptographic encryption.

---

## 3. Process Privilege & Human-in-the-Loop Safety Controls

1. **Conditional Principle of Least Privilege (Windows UAC / UIPI)**:
   - Offline evaluation (`python run_app.py --demo` and `OnmyojiHelper_Evaluation_Sandbox`), Public Sandbox startups (without `.env`), and test suites (`pytest`) run as **standard unprivileged user processes**.
   - Windows Administrator elevation (`ShellExecuteW("runas")` / `requireAdministrator` manifest) is requested **only** in live Windows private-track sessions where Windows User Interface Privilege Isolation (UIPI) blocks `BitBlt` or `SendInput` access to an elevated client.
2. **Yellow Mode Zero-HUD / Zero-Input Behavior & Overlay Window Flags**:
   - **Yellow Mode** executes with **`0` input injection and `0` in-game HUD overlay** (`show_overlay = False`), displaying only the floating tactical text advisor (`AITacticalUI`, configured with `WS_EX_NOACTIVATE` to avoid taking foreground focus). Switching from Red to Yellow bumps `_overlay_generation` and schedules asynchronous `MainThread` teardown of any active HUD overlay window while keeping tactical text open.
   - **Red Mode** HUD overlays (`BattleOverlayUI`) apply `WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE` for click-through compositing without activating the overlay window.
3. **Best-Effort Fail-Safes, Stall Recovery & Type-Level Circuit Breakers (Red Mode)**:
   - **User-Space Hotkey Polling Stop (`50 ms` Interval) & Async HUD Teardown**: A generation-guarded daemon thread (`RedModeKillSwitch`) polls `F12` and `ESC` on a `50 ms` cadence (`stop_event.wait(0.05)`), halts pending cursor interpolation and `SendInput` dispatch when triggered, and schedules asynchronous `MainThread` HUD teardown to downgrade back to Yellow Mode. Total stop latency depends on Windows OS thread scheduling and Tkinter message queues rather than a hard real-time boundary.
   - **Bounded Stall Recovery, Oscillation Latch & Circuit Breaker (`MAX_TURN_RETRIES = 5`)**: Single-target execution aborts before clicking any skill button if no valid target coordinates resolve. At attempt `3`, Red Mode attempts a bounded `Manual -> Auto -> Manual` bypass (`MAX_BYPASS_PER_TURN = 1`, `BYPASS_POST_RESTORE_COOLDOWN_SEC = 10.0`, `MAX_CONSECUTIVE_BYPASSES = 2`), handles `TRIGGERING -> HIDDEN` cutscene transitions cleanly into `RESTORING`, tracks `_pending_auto_restore` up to `12.0s` across cutscene `HIDDEN` intervals, warns explicitly if user interruption may have left the client toggle in Auto, gates termination watchdogs behind `COMBAT_CONFIRM_FRAMES = 2` and visible-control veto rules, and downgrades to Yellow Mode if retries exceed `5`.
   - **Epoch-Guarded Async LLM Lifecycle**: `ensure_llm_loaded_async()` validates monotonic `_lifecycle_epoch` both before engine construction and under `llm_lock` before mounting so concurrent `unload_llm()` / `unload_all()` calls release stale instances without blocking or leaking.
   - **Type-Enforced Execution Isolation**: `TacticalEngine` emits `LLMAdviceResult` (commentary text only) separately from `DeterministicActionPlan`, structurally preventing neural output from changing skill or target slots.
   - **Foreground Ownership Verification**: Input dispatch checks that the target `GA_ROOT` window owns foreground focus before clicking, pausing if the user switches (`Alt+Tab`) to another application.

---

## 4. Responsible Use, Terms of Service & Intellectual Property

This project is published **for software engineering research, technical architecture review, and educational purposes** (studying local multimodal inference, 2D-affine occlusion tracking, local LLM memory cleanup, and mixed-DPI Win32 window compositing). It does not read or modify process memory, inject DLLs, intercept network packets, or bypass access controls; perception operates strictly on OS desktop frame buffers.

- **Game Terms of Service (ToS) Disclosure**: Using automated clicking or simulated input against live online game clients may violate the game publisher's Terms of Service (ToS) and lead to account warnings, suspensions, or permanent bans. The physical input automation modules in this repository are strictly intended for controlled local research and engineering study. The publicly distributed evaluation sandbox (`OnmyojiHelper_EvalSandbox_Win64.zip`) enforces `sandbox_virtual_mode=True`, hard-blocking all OS physical clicks (`0 physical clicks`, Virtual Red Mode only). Users bear sole responsibility for complying with the terms of service of any third-party software.
- **Screenshots & Third-Party Intellectual Property**: Game screenshots in [`docs/image/`](docs/image/) are provided exclusively for non-commercial technical demonstration (with third-party player identifiers blurred). All game artwork, characters, UI assets, and trademarks remain the exclusive property of **NetEase Games** and their respective rights holders; this project is neither affiliated with nor endorsed by NetEase Games.

---

## 5. Reporting a Vulnerability

If you discover a security issue (such as credential leakage in packaging scripts, unsafe file handling, or privilege-boundary defects):

1. **Do not open a public GitHub Issue** containing exploit details or sensitive paths.
2. Report the finding privately via **GitHub Private Vulnerability Reporting** on the [repository Security tab](https://github.com/alexmyc/onmyoji-tactical-helper/security) with reproduction steps and affected commit/tag (`v2.2.0`).
3. Maintainers aim to acknowledge reports within **72 hours** and publish a verified patch + regression test on `main`.
