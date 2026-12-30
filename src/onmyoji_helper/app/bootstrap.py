"""Application Bootstrapper & Draft Worker Orchestrator for Onmyoji Tactical Helper.

Executes zero-side-effect dependency wiring at runtime:
1. Configures OpenMP/OpenCV thread pools, Per-Monitor DPI awareness, UAC elevation, and
   `BELOW_NORMAL` scheduling priority.
2. Runs hardware license verification and single-pass encrypted Google Sheets cache sync.
3. Compiles XMind playbooks and launches the `DraftOcrScanner` + `DraftStateMachine` worker
   alongside the Tkinter `OnmyojiHelperUI` event loop.
"""

import argparse
import os
import queue
import sys
import threading
import time
import tkinter as tk
from tkinter import messagebox
from typing import TYPE_CHECKING, Any

import cv2

from onmyoji_helper.app.mode_controller import ModeController
from onmyoji_helper.decision.draft_engine import build_database, get_recommendation
from onmyoji_helper.decision.draft_fsm import DraftStateMachine, has_combat_reset_candidate
from onmyoji_helper.domain.models import AutoModeState, DraftPhase
from onmyoji_helper.domain.shikigami_repository import ShikigamiRepository
from onmyoji_helper.infra.auth_service import check_activation
from onmyoji_helper.infra.env_loader import load_dotenv_if_present
from onmyoji_helper.infra.logger_setup import setup_runtime_logger
from onmyoji_helper.infra.paths import has_demo_default_flag
from onmyoji_helper.infra.sheets_sync_store import (
    has_cloud_sheets_configured,
    load_all_cached_bundle,
)
from onmyoji_helper.infra.win32_privilege import (
    configure_cpu_thread_env,
    enable_per_monitor_dpi_awareness,
    ensure_admin_privileges,
    set_below_normal_process_priority,
)
from onmyoji_helper.ui.demo_sandbox import DemoSandboxWindow
from onmyoji_helper.ui.main_window import OnmyojiHelperUI
from onmyoji_helper.vision.auto_mode_detector import AutoModeButtonDetector
from onmyoji_helper.vision.draft_ocr_scanner import DraftOcrScanner

if TYPE_CHECKING:
    from onmyoji_helper.app.battle_coordinator import AITacticalManager

INTERVAL_SLEEP_MODE: float = 1.2
INTERVAL_BAN_WAIT: float = 0.5
INTERVAL_ACTIVE_MODE: float = 0.7
INTERVAL_IN_BATTLE_MODE: float = 2.0


def _evaluate_combat_reset_veto(
    fsm: DraftStateMachine,
    tactical_mgr: Any,
    combat_ctrl_detector: AutoModeButtonDetector,
    frame_bgr: Any,
    ocr_opp: list[Any],
    ocr_my: list[Any],
) -> tuple[bool, bool]:
    """Returns `(is_combat_active, combat_control_visible)` with zero-cost fast paths."""
    is_combat_active = bool(
        tactical_mgr.is_active_session and tactical_mgr.battle_has_started
    )
    if not (
        is_combat_active
        and fsm.has_triggered_five_picks
        and has_combat_reset_candidate(ocr_opp, ocr_my)
    ):
        return is_combat_active, False
    ctrl_det = combat_ctrl_detector.detect(frame_bgr, check_auto_bar=True)
    combat_control_visible = bool(
        ctrl_det.state in (AutoModeState.MANUAL, AutoModeState.AUTO)
        or ctrl_det.has_auto_bar
    )
    return is_combat_active, combat_control_visible


def _process_ui_queue(
    root_window: tk.Tk,
    ui_app: OnmyojiHelperUI,
    ui_queue: "queue.Queue[tuple[str | None, list[str], list[str], list[str], list[str], str]]",
) -> None:
    """Drains pending draft UI updates on the Tkinter main thread every 50ms."""
    while not ui_queue.empty():
        try:
            data = ui_queue.get_nowait()
            ui_app.update_info(*data)
        except queue.Empty:
            break
    root_window.after(50, _process_ui_queue, root_window, ui_app, ui_queue)


def _draft_ocr_worker(
    ui_app: OnmyojiHelperUI,
    compiled_dbs: dict[str, dict[str, Any]],
    repository: ShikigamiRepository,
    mode_controller: ModeController,
    tactical_mgr: "AITacticalManager",
    ui_queue: "queue.Queue[tuple[str | None, list[str], list[str], list[str], list[str], str]]",
    logger: Any,
    sandbox_active_event: threading.Event | None = None,
) -> None:
    """Background worker orchestrating GDI capture, `DraftOcrScanner`, and `DraftStateMachine`."""
    from onmyoji_helper.infra.capture_engine import CaptureEngine

    clicker = CaptureEngine()
    scanner = DraftOcrScanner(known_tokens=repository.known_ocr_tokens)
    combat_ctrl_detector = AutoModeButtonDetector(
        ocr_fn=lambda img: scanner._ensure_ocr_engine()(img)
    )
    fsm = DraftStateMachine()

    def push_ui(
        opp_ban: str | None,
        opp_draft: list[str],
        my_draft: list[str],
        recs: list[str],
        preds: list[str],
        status: str,
    ) -> None:
        ui_queue.put((opp_ban, opp_draft, my_draft, recs, preds, status))

    push_ui(None, [], [], [], [], "正在尋找陰陽師視窗...")
    logger.info("🚀 RapidOCR 背景掃描執行緒已啟動...")

    if sandbox_active_event is None or not sandbox_active_event.is_set():
        push_ui(None, [], [], [], [], "正在預熱 OCR 視覺引擎...")
        t_warm_0 = time.perf_counter()
        try:
            warm_ok = scanner.warmup()
            warm_sec = time.perf_counter() - t_warm_0
            if warm_ok:
                logger.info(f"⚡ [OCR Warmup] RapidOCR/ONNX 閒置預熱完成 ({warm_sec:.2f}s)，首場不卡頓。")
        except Exception as warm_err:
            logger.debug(f"[OCR Warmup] 背景預熱略過: {warm_err}")
        push_ui(None, [], [], [], [], "正在尋找陰陽師視窗...")

    last_window_wh: tuple[int, int] = (0, 0)
    last_synced_draft: tuple[tuple[str, ...], tuple[str, ...]] = ((), ())
    logged_capture_fail = False
    logged_black_frame = False
    logged_first_ocr = False

    while True:
        if sandbox_active_event is not None and sandbox_active_event.is_set():
            time.sleep(0.4)
            continue

        if tactical_mgr.consume_match_ended():
            fsm.reset(DraftPhase.SLEEP)
            scanner.reset_motion_cache()
            last_synced_draft = ((), ())
            push_ui(None, [], [], [], [], "對局已結束，等待下一場開局...")

        ui_system_choice = ui_app.get_selected_system()
        current_system = compiled_dbs.get(ui_system_choice)
        if not current_system:
            time.sleep(1.0)
            continue

        active_db = current_system["db"]
        my_ban = str(current_system["my_ban"])

        if ui_app.check_and_clear_reset():
            fsm.reset(DraftPhase.SLEEP)
            scanner.reset_motion_cache()
            mode_controller.clear_draft_data()
            tactical_mgr.reset_for_next_match()
            last_synced_draft = ((), ())
            push_ui(None, [], [], [], [], f"已重置，當前數據：{ui_system_choice}")

        poll_interval = fsm.get_recommended_poll_interval(
            sleep_sec=INTERVAL_SLEEP_MODE,
            ban_wait_sec=INTERVAL_BAN_WAIT,
            active_sec=INTERVAL_ACTIVE_MODE,
            in_battle_sec=INTERVAL_IN_BATTLE_MODE,
        )

        try:
            windows = clicker.find_windows()
            if not windows:
                push_ui(fsm.remembered_opp_ban, [], [], [], [], "找不到遊戲視窗，請開啟陰陽師...")
                time.sleep(2.0)
                continue

            hwnd = int(windows[0]._hWnd)
            frame = clicker.capture_frame(hwnd, need_gray=True, window_title=windows[0].title)
            if frame is None:
                if not logged_capture_fail:
                    logged_capture_fail = True
                    titles = [w.title for w in windows]
                    logger.warning(f"⚠️ 截圖回傳為空 (hwnd={hwnd}, 偵測視窗={titles})，等待視窗就緒...")
                time.sleep(0.5)
                continue

            logged_capture_fail = False
            w, h = frame.width, frame.height

            if frame.gray is not None and not frame.gray.any():
                if not logged_black_frame:
                    logged_black_frame = True
                    logger.warning(
                        f"⚠️ 截取到的畫面為全黑 (hwnd={hwnd}, 尺寸={w}x{h})，"
                        "請確認遊戲視窗未被最小化、非獨佔全螢幕，且助手權限與遊戲一致。"
                    )
            else:
                logged_black_frame = False

            if (w, h) != last_window_wh:
                logger.info(f"🎮 已鎖定遊戲視窗並截圖成功: '{windows[0].title}' (hwnd={hwnd}, 尺寸={w}x{h})")
                last_window_wh = (w, h)

            ocr_opp, ocr_my, _ = scanner.scan_draft_rois(
                screen_color=frame.bgr,
                screen_gray=frame.gray,
                is_active_state=fsm.is_active_phase,
                has_locked_opp_ban=(fsm.remembered_opp_ban is not None),
                in_battle_five_picks=fsm.has_triggered_five_picks,
                ally_picks_complete=(len(fsm.my_draft) >= 5),
            )

            if ocr_opp and not logged_first_ocr:
                first_txt = "".join(str(r[1]) for r in ocr_opp).strip()
                if first_txt:
                    logged_first_ocr = True
                    logger.info(f"👁️ 首次 OCR 讀取成功 (尺寸={w}x{h}): '{first_txt[:40]}'")

            is_combat_active, combat_control_visible = _evaluate_combat_reset_veto(
                fsm=fsm,
                tactical_mgr=tactical_mgr,
                combat_ctrl_detector=combat_ctrl_detector,
                frame_bgr=frame.bgr,
                ocr_opp=ocr_opp,
                ocr_my=ocr_my,
            )

            snapshot, skip_ui_refresh = fsm.step(
                ocr_opp=ocr_opp,
                ocr_my=ocr_my,
                sorted_full_to_short=repository.sorted_full_to_short,
                my_ban=my_ban,
                is_combat_active=is_combat_active,
                multi_char_shorts=repository.sorted_multi_shorts,
                combat_control_visible=combat_control_visible,
            )

            if snapshot.should_reset_battle:
                scanner.reset_motion_cache()
                mode_controller.clear_draft_data()
                tactical_mgr.reset_for_next_match()
                last_synced_draft = ((), ())

            if fsm.is_active_phase or snapshot.opp_ban:
                tactical_mgr.prewarm_if_armed()

            if skip_ui_refresh:
                time.sleep(poll_interval)
                continue

            cur_draft_sig = (tuple(snapshot.my_draft), tuple(snapshot.opp_draft))
            if snapshot.just_completed_five_picks:
                # Wait ~0.45s for the 5th pick's flip animation to settle on the draft screen,
                # then lock all 5 ally portrait templates (`ActionBarDetector`) regardless of mode!
                time.sleep(0.45)
                fresh_cap = clicker.capture_frame(hwnd, need_gray=False, window_title=windows[0].title)
                draft_bgr = fresh_cap.bgr if fresh_cap is not None else frame.bgr
                tactical_mgr.capture_draft_templates(draft_bgr, snapshot.my_draft)
                mode_controller.save_and_handle_five_picks(
                    ui_app.root,
                    snapshot.my_draft,
                    snapshot.opp_draft,
                    draft_bgr,
                    hwnd,
                )
                last_synced_draft = cur_draft_sig
            elif fsm.has_triggered_five_picks and cur_draft_sig != last_synced_draft:
                # Sync late-flipping ally 5th pick (and lock portraits if still on draft screen)
                if (
                    len(snapshot.my_draft) == 5
                    and not tactical_mgr.action_bar_detector.has_locked_templates
                    and not tactical_mgr.battle_has_started
                ):
                    tactical_mgr.capture_draft_templates(frame.bgr, snapshot.my_draft)
                mode_controller.update_saved_draft(
                    ui_app.root,
                    snapshot.my_draft,
                    snapshot.opp_draft,
                    hwnd,
                )
                tactical_mgr.update_live_draft(snapshot.my_draft, snapshot.opp_draft)
                last_synced_draft = cur_draft_sig

            if snapshot.opp_ban:
                my_recs, opp_preds, match_type = get_recommendation(
                    db=active_db,
                    current_ban=f"Ban{snapshot.opp_ban}",
                    opp_draft=snapshot.opp_draft,
                    my_draft=snapshot.my_draft,
                    my_ban=my_ban,
                )
                banned_tokens = {tok.strip() for tok in snapshot.opp_ban.split("+") if tok.strip()} | {my_ban}
                my_recs = [c for c in my_recs if c not in banned_tokens]
                opp_preds = [c for c in opp_preds if c not in banned_tokens]
                push_ui(
                    snapshot.opp_ban,
                    snapshot.opp_draft,
                    snapshot.my_draft,
                    my_recs,
                    opp_preds,
                    match_type,
                )
            elif fsm.in_ban_waiting:
                my_recs, opp_preds, match_type = get_recommendation(
                    db=active_db,
                    current_ban="",
                    opp_draft=[],
                    my_draft=[],
                    my_ban=my_ban,
                )
                push_ui(
                    "禁選中",
                    [],
                    [],
                    my_recs,
                    opp_preds,
                    f"已進入禁選階段，等待對手鎖定 Ban 位 ({match_type})",
                )
            else:
                push_ui(None, [], [], [], [], "等待對手 Ban 位資訊...")

        except Exception as loop_err:
            logger.warning(f"⚠️ [OCR Worker] 迴圈迭代發生異常 (已自動保護恢復): {loop_err}", exc_info=True)

        next_sleep = fsm.get_recommended_poll_interval(
            sleep_sec=INTERVAL_SLEEP_MODE,
            ban_wait_sec=INTERVAL_BAN_WAIT,
            active_sec=INTERVAL_ACTIVE_MODE,
            in_battle_sec=INTERVAL_IN_BATTLE_MODE,
        )
        if scanner.has_pending_verifications:
            next_sleep = min(next_sleep, 0.6)
        tactical_mgr.wait_for_match_end_or_timeout(next_sleep)


def _parse_cli_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parses runtime CLI flags (`--demo`, `--smoke-check`, `--smoke-exit-ms`)."""
    parser = argparse.ArgumentParser(
        prog="run_app.py",
        description="Onmyoji Tactical Helper — Real-Time Multimodal Edge-AI Assistant",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Launch the offline interactive match sandbox (no game window, GPU, or .env needed).",
    )
    parser.add_argument(
        "--smoke-check",
        action="store_true",
        help="Verify compiled modules, initialize the primary GUI window, and exit 0 after 300ms.",
    )
    parser.add_argument(
        "--smoke-exit-ms",
        type=int,
        default=int(os.environ.get("ONMYOJI_DEMO_SMOKE_MS", "0") or "0"),
        help=argparse.SUPPRESS,
    )
    args, _ = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    return args


def _verify_smoke_check_imports(demo_mode: bool) -> None:
    """Eagerly imports core & platform modules during `--smoke-check` so missing `.pyd` deps fail fast."""
    import onmyoji_helper.app.battle_coordinator  # noqa: F401
    import onmyoji_helper.automation.battle_executor  # noqa: F401
    import onmyoji_helper.decision.llm_engine  # noqa: F401
    import onmyoji_helper.domain.draft_matcher  # noqa: F401
    import onmyoji_helper.infra.auth_service  # noqa: F401
    import onmyoji_helper.infra.capture_engine  # noqa: F401
    import onmyoji_helper.infra.sheets_sync_store  # noqa: F401
    import onmyoji_helper.infra.win32_privilege  # noqa: F401
    import onmyoji_helper.infra.win32_window as win_mod
    import onmyoji_helper.ui.demo_sandbox  # noqa: F401
    import onmyoji_helper.ui.hud_overlay  # noqa: F401
    import onmyoji_helper.ui.main_window  # noqa: F401
    import onmyoji_helper.ui.tactical_panel  # noqa: F401
    import onmyoji_helper.vision.action_bar_detector  # noqa: F401
    import onmyoji_helper.vision.auto_mode_detector  # noqa: F401
    import onmyoji_helper.vision.draft_ocr_scanner  # noqa: F401
    import onmyoji_helper.vision.onmyoji_skill_badge  # noqa: F401
    import onmyoji_helper.vision.onmyoji_spatial_addon  # noqa: F401
    import onmyoji_helper.vision.spatial_tracker  # noqa: F401
    import onmyoji_helper.vision.turn_detector  # noqa: F401

    if sys.platform == "win32" and getattr(sys, "frozen", False):
        if win_mod.win32gui is None:
            raise ImportError("Frozen Windows executable is missing 'win32gui' in bundled runtime!")
        if demo_mode:
            from PIL import ImageGrab  # noqa: F401
            from rapidocr_onnxruntime import RapidOCR  # noqa: F401


def run_application(argv: list[str] | None = None) -> None:
    """Primary application entrypoint called by `run_app.py`."""
    for _stream in (sys.stdout, sys.stderr):
        if _stream is not None and hasattr(_stream, "reconfigure"):
            try:
                _stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass

    args = _parse_cli_args(argv)
    smoke_check = bool(args.smoke_check)
    demo_mode = bool(args.demo) or has_demo_default_flag()

    configure_cpu_thread_env()
    enable_per_monitor_dpi_awareness()
    if not demo_mode and not smoke_check:
        load_dotenv_if_present()

    has_private_cloud = (not demo_mode) and (not smoke_check) and has_cloud_sheets_configured()
    is_public_sandbox = demo_mode or smoke_check or (not has_private_cloud)

    if not is_public_sandbox:
        ensure_admin_privileges()

    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)

    logger = setup_runtime_logger(install_hooks=(not smoke_check))
    set_below_normal_process_priority()
    if smoke_check:
        _verify_smoke_check_imports(demo_mode=demo_mode)
    else:
        check_activation(demo_mode=demo_mode)

    if not demo_mode and not smoke_check and not has_private_cloud:
        print(
            "[Public Sandbox Mode] No private .env detected - loaded built-in sample playbooks.\n"
            "  -> Tip: Run 'python run_app.py --demo' or click '[Offline Demo]' "
            "in the window to simulate live Ban/Pick & 5v5 combat!"
        )

    try:
        systems, full_to_short_map, multi_char_shorts, tags_db = load_all_cached_bundle(
            demo_mode=(demo_mode or smoke_check)
        )
        logger.info(
            f"✅ 資料庫啟動載入完成 (體系: {len(systems)} 套, 字典: {len(full_to_short_map)} 條, "
            f"多字縮寫: {len(multi_char_shorts)} 個, 標籤: {len(tags_db)} 隻)"
        )
    except Exception as exc:
        logger.critical(f"❌ Failed to load database: {exc}", exc_info=True)
        try:
            err_root = tk.Tk()
            err_root.withdraw()
            messagebox.showerror("資料庫載入失敗", f"無法連線至雲端資料庫且本機尚無快取，請檢查網路連線。\n({exc})")
            err_root.destroy()
        except Exception as ui_err:
            logger.debug(f"[Bootstrap] Error dialog fallback skipped: {ui_err}")
        sys.exit(1)

    repository = ShikigamiRepository(
        tags_db=tags_db,
        full_to_short_map=full_to_short_map,
        multi_char_shorts=multi_char_shorts,
    )

    compiled_dbs: dict[str, dict[str, Any]] = {
        sys_name: {
            "my_ban": sys_info["my_ban"],
            "db": build_database(sys_info["raw_data"], repository.sorted_multi_shorts),
        }
        for sys_name, sys_info in systems.items()
    }

    root = tk.Tk()
    sandbox_holder: list[DemoSandboxWindow] = []
    sandbox_active_event = threading.Event()
    ui_queue_holder: list[
        queue.Queue[tuple[str | None, list[str], list[str], list[str], list[str], str]]
    ] = []

    def open_or_focus_sandbox() -> None:
        if sandbox_holder and sandbox_holder[0].winfo_exists():
            sandbox_holder[0].window.lift()
            return
        sandbox_active_event.set()
        if ui_queue_holder:
            q_ref = ui_queue_holder[0]
            while not q_ref.empty():
                try:
                    q_ref.get_nowait()
                except queue.Empty:
                    break
        win = DemoSandboxWindow(
            root=root,
            ui_app=app,
            compiled_dbs=compiled_dbs,
            repository=repository,
            demo_mode=demo_mode,
            on_close_callback=sandbox_active_event.clear,
        )
        sandbox_holder.clear()
        sandbox_holder.append(win)

    if demo_mode or smoke_check:
        app = OnmyojiHelperUI(
            root,
            list(systems.keys()),
            mode_change_callback=None,
            sandbox_callback=open_or_focus_sandbox,
        )
        if demo_mode:
            logger.info("🧪 [Demo Mode] Interactive Match Sandbox launched (--demo).")
            open_or_focus_sandbox()
        if smoke_check:
            logger.info("[Smoke Check] All modules & MainWindow initialized; exiting cleanly in 300ms.")
            root.after(300, root.destroy)
        elif args.smoke_exit_ms > 0:
            sb = sandbox_holder[0]
            root.after(150, lambda: sb.apply_result(sb.controller.select_scenario(1)))
            root.after(300, lambda: sb.apply_result(sb.controller.select_scenario(2)))
            root.after(450, lambda: sb.on_mode_requested("yellow"))
            root.after(600, lambda: sb.on_mode_requested("red"))
            root.after(args.smoke_exit_ms, root.destroy)
        root.mainloop()
        return

    from onmyoji_helper.app.battle_coordinator import AITacticalManager
    from onmyoji_helper.decision.llm_engine import TacticalEngine

    tactical_mgr = AITacticalManager(repository=repository, engine_factory=TacticalEngine)
    mode_controller = ModeController(tactical_mgr)
    ui_queue: queue.Queue[tuple[str | None, list[str], list[str], list[str], list[str], str]] = (
        queue.Queue()
    )
    ui_queue_holder.append(ui_queue)

    app = OnmyojiHelperUI(
        root,
        list(systems.keys()),
        mode_change_callback=mode_controller.set_mode,
        sandbox_callback=(open_or_focus_sandbox if is_public_sandbox else None),
    )
    mode_controller.set_ui_app(app)

    if is_public_sandbox:
        app.lbl_status.config(text="Offline Demo Ready — Click [Offline Demo]")

    def _on_main_window_close() -> None:
        try:
            tactical_mgr.close_ui_sync(unload_models=True)
        except Exception as exc:
            logger.debug(f"[Bootstrap] Shutdown cleanup note: {exc}")
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", _on_main_window_close)
    root.after(200, _process_ui_queue, root, app, ui_queue)

    worker_thread = threading.Thread(
        target=_draft_ocr_worker,
        args=(
            app,
            compiled_dbs,
            repository,
            mode_controller,
            tactical_mgr,
            ui_queue,
            logger,
            sandbox_active_event,
        ),
        name="ocr_worker",
        daemon=True,
    )
    worker_thread.start()

    root.mainloop()
