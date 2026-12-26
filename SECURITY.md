# Security Policy & Credential Isolation Governance

This document defines the security architecture, credential-isolation controls, runtime zero-log guarantees, privilege boundaries, and vulnerability-reporting guidelines for **Onmyoji Tactical Helper**, mapped to **ISO/IEC 25010, 27001, and 29119** practices alongside **OWASP Desktop Application Security** guidance (internal engineering governance, not external certification).

---

## 1. Supported Versions

| Release Track | Version | Security & Dependency Updates |
| :--- | :---: | :--- |
| **Current Production Showcase** | `v2.0.x` | Active (`main` branch & `v2.0.1` tag) |
| **Previous Gold Master** | `v1.0.x` | Archived snapshot (`v1.0.0` tag) |
| **Legacy Monolithic Pre-1.0** | `< 1.0.0` | Unsupported (superseded by the 7-layer modular architecture) |

---

## 2. Dual-Track Credential, Log & Data Isolation (Mapped to `ISO/IEC 27001` A.8.11 / A.8.12 Practices)

To enable frictionless technical evaluation without risking accidental exposure of private data sources, endpoint URLs, or local diagnostic artifacts, the system enforces strict **Dual-Track Isolation** across source control, runtime initialization, and binary distribution:

1. **Zero Tracked Secrets or Model Binaries in Source Control**:
   - Local `.env` files, neural model weight binaries (`*.pt`, `*.gguf`), runtime logs (`logs/`), and build artifacts (`dist/`, `build/`, `*.zip`) are strictly excluded via `.gitignore`.
   - Only the sanitized configuration template ([.env.example](.env.example)), containing empty keys, is tracked in Git.
2. **Credential-Free Default Packaging & Strict `.env` Allowlist (`build_release.py`)**:
   - Running `python build_release.py` (default non-interactive mode or `--profile eval-sandbox`) bundles `.env.example` only, applies Cython `.pyd` **Source Code Hardening**, writes `data/demo_default.flag`, omits UAC elevation, and **never** copies a local `.env` into `dist/OnmyojiHelper_Evaluation_Sandbox/data/` or `OnmyojiHelper_Evaluation_Sandbox_Win64.zip`.
   - Private cloud configuration is included **only** when the operator explicitly selects an authenticated local profile (`--profile hardened-full | hardened-lite | standard-full`), and `rewrite_packaged_dotenv()` filters entries strictly against an explicit 12-key runtime allowlist (`PACKAGED_DOTENV_ALLOWED_KEYS`), stripping all unrelated local developer environment variables and comments before writing `data/.env`. An automated post-build audit enforces root layout cleanliness, `.env` allowlist and credential-policy compliance, `37/37` native `.pyd` binaries with `0` `.py` source files on hardened builds, live `OnmyojiHelper.exe --smoke-check` execution, and **Zero-Log by default** compliance.
3. **Zero-Log by Default Runtime Policy (`infra/logger_setup.py`)**:
   - Packaged frozen `.exe` builds (`getattr(sys, "frozen", False) == True`) enforce **Zero-Log by default**—disabling rotating disk file logging (`logging.NullHandler` fallback when `sys.stdout is None`) so zero `logs/` directories or `*.log` files are written during evaluation or normal execution.
   - Operators may optionally opt in to diagnostic disk logging by setting `ONMYOJI_ENABLE_FILE_LOG=1` (hardened profiles additionally set `ONMYOJI_LOG_LEVEL=WARNING` in their allowlisted `data/.env` so opt-in logs stay minimal). Source runs write rotating logs to `logs/app_runtime.log` by default unless `ONMYOJI_DISABLE_FILE_LOG=1` is set.
   - Step 6 of `build_release.py` automatically asserts zero `logs/` or `*.log` artifacts remain after running `OnmyojiHelper.exe --smoke-check`.
4. **Public Sandbox Fallback (`--demo` & Zero-Config Startup)**:
   - When `.env` is absent or `--demo` is supplied, `EnvLoader`, `AuthService`, and `SheetsSyncStore` bypass all external network requests and Windows UAC elevation prompts, operating 100% offline against the built-in sample dataset (`src/onmyoji_helper/domain/public_demo_data.py`).
5. **Local Cache Obfuscation**:
   - When Private Cloud Sync is explicitly configured via an untracked `.env`, synchronized playbook tables are stored under `%LOCALAPPDATA%` using vectorized NumPy XOR obfuscation rather than plaintext temp files in the repository workspace.

---

## 3. Process Privilege & Human-in-the-Loop Safety Controls

1. **Conditional Principle of Least Privilege (Windows UAC / UIPI)**:
   - Offline evaluation (`python run_app.py --demo` and `OnmyojiHelper_Evaluation_Sandbox`), Public Sandbox startups (without `.env`), and automated test suites (`pytest`) run as **standard unprivileged user processes** across Windows and Linux.
   - Windows Administrator elevation (`ShellExecuteW("runas")` / `requireAdministrator` manifest) is requested **exclusively** in live Windows private-track sessions where Windows User Interface Privilege Isolation (UIPI) otherwise blocks `BitBlt` or `SendInput` inspection of an elevated DirectX client.
2. **Yellow Mode Zero-HUD / Zero-Input Guarantee & Non-Intrusive Window Compositing**:
   - **Yellow Mode** runs strictly with **`0` input injection and `0` in-game HUD overlay** (`show_overlay = False`), displaying only the non-activating (`WS_EX_NOACTIVATE`) floating tactical text advisor (`AITacticalUI`). Transitioning from Red to Yellow bumps `_overlay_generation` and schedules asynchronous `MainThread` teardown of any active HUD overlay window while preserving tactical advice.
   - **Red Mode** HUD overlays (`BattleOverlayUI`) apply `WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE`, preserving mouse pass-through and zero foreground focus theft.
3. **Deterministic Fail-Safe, Stall Recovery & Type-Level Circuit Breakers (Red Mode Research)**:
   - **Hardware-Level Input-Dispatch Stop (`< 50 ms`) & Async HUD Teardown**: A dedicated mutex generation-guarded daemon thread (`RedModeKillSwitch`) polls `F12` and `ESC` every `50 ms`, immediately halting any pending cursor interpolation and `SendInput` dispatch while scheduling asynchronous `MainThread` HUD overlay teardown and downgrading to passive Yellow Mode.
   - **Bounded Stall Recovery, Pre-Click Validation & Circuit Breaker (`MAX_TURN_RETRIES = 5`)**: Single-target execution aborts prior to clicking any skill button if no valid target coordinates resolve. At attempt `3`, Red Mode executes a bounded single-attempt `Manual -> Auto -> Manual` bypass (`MAX_BYPASS_PER_TURN = 1`, `MAX_CONSECUTIVE_BYPASSES = 2`), tracks `_pending_auto_restore` up to `12.0s` across cutscene `HIDDEN` intervals, warns explicitly if user interruption leaves the client toggle in Auto, and downgrades to Yellow Mode if retries exceed `5`.
   - **Type-Enforced Execution Isolation**: `TacticalEngine` emits `LLMAdviceResult` (commentary text only) separately from `DeterministicActionPlan`, guaranteeing neural output cannot alter skill or target slots.
   - **Foreground Ownership Verification**: Input dispatch executes only when the target `GA_ROOT` window owns foreground focus, pausing automatically whenever the user switches (`Alt+Tab`) to another application.

---

## 4. Responsible Use & Scope Boundary

This project is engineered and published **strictly for software engineering research, technical architecture review, and educational purposes** (exploring real-time edge-AI inference, 2D affine occlusion tracking, deterministic local LLM memory management, and mixed-DPI Win32 window compositing). It does not read or modify process memory, inject DLLs, intercept network packets, or bypass anti-cheat/access controls; all perception operates purely on standard OS desktop frame buffers. Users are solely responsible for adhering to the terms of service of any third-party software.

---

## 5. Reporting a Vulnerability

If you discover a security issue (such as credential leakage in packaging scripts, unsafe file handling, or privilege-boundary defects):

1. **Do not open a public GitHub Issue** containing exploit details or sensitive paths.
2. Report the finding privately via **GitHub Private Vulnerability Reporting** on the [repository Security tab](https://github.com/alexmyc/onmyoji-tactical-helper/security) with reproduction steps and affected commit/tag (`v2.0.1`).
3. Maintainers aim to acknowledge reports within **72 hours** and publish a verified patch + regression test on `main`.
