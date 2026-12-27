"""Reproducible Offline Latency & Edge-LLM Memory Benchmark Suite.

Measures P50 / P95 / P99 / Mean execution latency (in milliseconds) across individual
decision/vision/DPI stages as well as the full single-frame end-to-end pipeline
(`1280x720 Synthetic Frame -> TurnDetector + SpatialTracker -> BattleContextBuilder
 -> TacticalEngine -> BattlePresenter -> 125% DPI CoordinateMapper`), plus an optional
multi-cycle local GGUF LLM load/unload RAM reclamation measurement (gracefully skipped
when no local `.gguf` model or CUDA runtime is present). Writes structured JSON output
to `docs/BENCHMARKS.json`.

Usage:
    python scripts/run_benchmarks.py
    python scripts/run_benchmarks.py --skip-llm-memory
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import importlib.util
import json
import math
import os
import platform
import random
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import onmyoji_helper  # noqa: E402
from onmyoji_helper.automation.coordinate_mapper import (  # noqa: E402
    CoordinateMapper,
    project_cropped_to_physical_client,
)
from onmyoji_helper.decision.battle_context import BattleContextBuilder  # noqa: E402
from onmyoji_helper.decision.draft_engine import build_database, get_recommendation  # noqa: E402
from onmyoji_helper.decision.llm_engine import (  # noqa: E402
    TacticalEngine,
    evaluate_hardware_tier,
    is_force_lite_engine,
    resolve_configured_gguf_path,
    trim_process_memory,
)
from onmyoji_helper.domain.models import CropOffset  # noqa: E402
from onmyoji_helper.domain.public_demo_data import get_public_demo_bundle  # noqa: E402
from onmyoji_helper.domain.shikigami_repository import ShikigamiRepository  # noqa: E402
from onmyoji_helper.infra.model_lifecycle import ModelLifecycleManager  # noqa: E402
from onmyoji_helper.ui.battle_presenter import BattlePresenter  # noqa: E402
from onmyoji_helper.vision.draft_ocr_scanner import get_downsampled_blur  # noqa: E402
from onmyoji_helper.vision.spatial_tracker import StateParser  # noqa: E402
from onmyoji_helper.vision.turn_detector import TurnDetector  # noqa: E402


class _BenchStubRoot:
    def after(self, _ms: int, fn: Callable[..., Any], *args: Any) -> str:
        fn(*args)
        return "ok"


class _BenchStubAdviceUI:
    def winfo_exists(self) -> bool:
        return True

    def update_advice(self, _text: str) -> None:
        return None


class _BenchStubOverlayUI:
    def winfo_exists(self) -> bool:
        return True

    def sync_position(self, _hwnd: int) -> None:
        return None

    def clear(self) -> None:
        return None

    def update_targets(self, *args: Any, **kwargs: Any) -> None:
        return None

    def update_skills(self, *args: Any, **kwargs: Any) -> None:
        return None


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * q
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return sorted_vals[lo]
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _measure(
    fn: Callable[[], Any],
    iterations: int = 1000,
    warmup: int = 80,
    runs: int = 5,
) -> dict[str, float | int]:
    """Executes warmup followed by `runs` independent batches, reporting median P50/P95/P99/Mean & P99 stdev."""
    for _ in range(warmup):
        fn()

    p50_runs: list[float] = []
    p95_runs: list[float] = []
    p99_runs: list[float] = []
    mean_runs: list[float] = []

    for _ in range(max(1, runs)):
        samples_ms: list[float] = []
        for _ in range(iterations):
            t0 = time.perf_counter_ns()
            fn()
            elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
            samples_ms.append(elapsed_ms)
        samples_ms.sort()
        p50_runs.append(_percentile(samples_ms, 0.50))
        p95_runs.append(_percentile(samples_ms, 0.95))
        p99_runs.append(_percentile(samples_ms, 0.99))
        mean_runs.append(statistics.fmean(samples_ms))

    p99_stdev = statistics.stdev(p99_runs) if len(p99_runs) >= 2 else 0.0
    return {
        "iterations": iterations,
        "runs": max(1, runs),
        "p50_ms": round(statistics.median(p50_runs), 4),
        "p95_ms": round(statistics.median(p95_runs), 4),
        "p99_ms": round(statistics.median(p99_runs), 4),
        "mean_ms": round(statistics.median(mean_runs), 4),
        "p99_stdev_ms": round(p99_stdev, 4),
    }


def _benchmark_idle_polling_cpu(
    poll_interval_sec: float = 1.2,
    batch_polls: int = 200,
) -> dict[str, float | int]:
    """Measures CPU overhead of the static sleep-mode motion-diff gate using a batched window.

    Executing `batch_polls` consecutive diff checks ensures accumulated CPU compute exceeds
    Windows' ~15.6 ms thread-time clock tick resolution before normalizing to `poll_interval_sec`.
    """
    roi = np.random.default_rng(7).integers(0, 255, size=(345, 700), dtype=np.uint8)
    prev_blur = get_downsampled_blur(roi)
    assert prev_blur is not None
    # Warm up CPU frequency/caches outside measurement
    for _ in range(10):
        curr = get_downsampled_blur(roi)
        if curr is not None:
            _ = cv2.mean(cv2.absdiff(curr, prev_blur))[0]

    polls = max(20, int(batch_polls))
    cpu_ns_0 = time.process_time_ns()
    wall_ns_0 = time.perf_counter_ns()
    for _ in range(polls):
        curr = get_downsampled_blur(roi)
        assert curr is not None
        _ = cv2.mean(cv2.absdiff(curr, prev_blur))[0]
    wall_ns = max(1, time.perf_counter_ns() - wall_ns_0)
    cpu_ns = max(0, time.process_time_ns() - cpu_ns_0)
    effective_ns = cpu_ns if cpu_ns > 0 else wall_ns

    per_poll_cpu_ms = (effective_ns / float(polls)) / 1_000_000.0
    single_core_pct = (per_poll_cpu_ms / (max(0.05, poll_interval_sec) * 1000.0)) * 100.0
    cpu_cores = max(1, os.cpu_count() or 1)
    host_pct = single_core_pct / float(cpu_cores)
    return {
        "poll_interval_sec": round(poll_interval_sec, 2),
        "polls_executed": polls,
        "per_poll_cpu_ms": round(per_poll_cpu_ms, 4),
        "wall_seconds": round(wall_ns / 1_000_000_000.0, 4),
        "cpu_cores": cpu_cores,
        "process_cpu_pct_single_core": round(single_core_pct, 4),
        "host_cpu_pct_normalized": round(host_pct, 4),
    }


def _build_synthetic_turn_frame(detector: TurnDetector, w: int = 1280, h: int = 720) -> np.ndarray:
    frame = np.full((h, w, 3), (18, 20, 24), dtype=np.uint8)
    for slot_key, lit in (("slot_1", True), ("slot_2", False), ("slot_3", True), ("slot_4", True)):
        rx1, ry1, rx2, ry2 = detector.PHYSICAL_SLOTS[slot_key]
        cx = int(round(w * (rx1 + rx2) * 0.5))
        cy = int(round(h * (ry1 + ry2) * 0.5))
        if lit:
            cv2.circle(frame, (cx, cy), 27, (38, 178, 245), thickness=-1, lineType=cv2.LINE_AA)
            cv2.circle(frame, (cx, cy), 28, (235, 245, 255), thickness=2, lineType=cv2.LINE_AA)
        else:
            cv2.circle(frame, (cx, cy), 27, (54, 54, 54), thickness=-1, lineType=cv2.LINE_AA)
            cv2.circle(frame, (cx, cy), 28, (158, 158, 158), thickness=2, lineType=cv2.LINE_AA)
    return frame


def _measure_win32_process_memory_mb() -> tuple[float, float]:
    """Returns `(working_set_mb, private_commit_mb)` via 64-bit safe Win32 `psapi`."""
    if sys.platform != "win32":
        return 0.0, 0.0

    class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
            ("PrivateUsage", ctypes.c_size_t),
        ]

    counters = PROCESS_MEMORY_COUNTERS_EX()
    counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS_EX)

    kernel32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    psapi.GetProcessMemoryInfo.restype = ctypes.c_int

    handle = kernel32.GetCurrentProcess()
    if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
        return 0.0, 0.0

    mib = 1024.0 * 1024.0
    return round(counters.WorkingSetSize / mib, 1), round(counters.PrivateUsage / mib, 1)


def _benchmark_llm_memory_lifecycle(cycles: int = 2, skip: bool = False) -> dict[str, Any]:
    """Measures multi-cycle local GGUF load and deterministic `unload_llm()` RAM reclamation.

    Gracefully returns `{"status": "skipped", "reason": ...}` when no local `.gguf` file,
    CUDA hardware tier, Win32 memory API, or `llama_cpp` package is available.
    """
    if skip:
        return {"status": "skipped", "reason": "skipped via --skip-llm-memory"}
    if sys.platform != "win32":
        return {"status": "skipped", "reason": "Win32 psapi memory counters require Windows"}
    if is_force_lite_engine():
        return {"status": "skipped", "reason": "FORCE_LITE_ENGINE or FORCE_RULE_MODE is enabled"}

    model_path = resolve_configured_gguf_path("gemma-4-E2B-it-Q4_K_M.gguf")
    if not model_path or not os.path.isfile(model_path):
        return {"status": "skipped", "reason": "no local .gguf model file present"}

    _, allow_llm, _ = evaluate_hardware_tier()
    if not allow_llm:
        return {"status": "skipped", "reason": "CUDA hardware tier unavailable for local GGUF LLM"}
    if importlib.util.find_spec("llama_cpp") is None:
        return {"status": "skipped", "reason": "llama_cpp package is not installed"}

    gc.collect()
    trim_process_memory()
    baseline_ws_mb, baseline_priv_mb = _measure_win32_process_memory_mb()

    cycle_records: list[dict[str, float | int]] = []
    for cycle_idx in range(1, max(1, cycles) + 1):
        mgr = ModelLifecycleManager()
        t0 = time.perf_counter()
        engine = TacticalEngine(
            model_filename=os.path.basename(model_path),
            model_dir=os.path.dirname(model_path),
        )
        load_seconds = round(time.perf_counter() - t0, 3)
        mgr.tactical_engine = engine
        if engine.llm is None:
            mgr.unload_llm()
            return {"status": "skipped", "reason": "TacticalEngine initialized in rule-only fallback mode"}

        loaded_ws_mb, loaded_priv_mb = _measure_win32_process_memory_mb()
        t1 = time.perf_counter()
        mgr.unload_llm()
        unload_seconds = round(time.perf_counter() - t1, 3)
        del engine
        unloaded_ws_mb, unloaded_priv_mb = _measure_win32_process_memory_mb()

        cycle_records.append(
            {
                "cycle": cycle_idx,
                "load_seconds": load_seconds,
                "unload_seconds": unload_seconds,
                "loaded_working_set_mb": loaded_ws_mb,
                "unloaded_working_set_mb": unloaded_ws_mb,
                "reclaimed_working_set_mb": round(loaded_ws_mb - unloaded_ws_mb, 1),
                "loaded_private_commit_mb": loaded_priv_mb,
                "unloaded_private_commit_mb": unloaded_priv_mb,
                "reclaimed_private_commit_mb": round(loaded_priv_mb - unloaded_priv_mb, 1),
            }
        )

    return {
        "status": "measured",
        "model_file": os.path.basename(model_path),
        "model_size_gb": round(os.path.getsize(model_path) / (1024.0 ** 3), 2),
        "baseline_working_set_mb": baseline_ws_mb,
        "baseline_private_commit_mb": baseline_priv_mb,
        "cycles": cycle_records,
    }


def _load_preserved_stress_validation(out_path: Path) -> Any:
    """Reads any existing `real_youtube_stress_validation` section so re-runs do not clobber it."""
    if not out_path.is_file():
        return None
    try:
        existing_data = json.loads(out_path.read_text(encoding="utf-8"))
        if isinstance(existing_data, dict):
            return existing_data.get("real_youtube_stress_validation")
    except Exception:
        return None
    return None


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run reproducible offline latency and optional local GGUF memory benchmarks."
    )
    parser.add_argument(
        "--skip-llm-memory",
        action="store_true",
        help="Skip the optional local GGUF LLM load/unload RAM reclamation measurement.",
    )
    parser.add_argument(
        "--llm-cycles",
        type=int,
        default=2,
        help="Number of consecutive load/unload match cycles for the LLM memory benchmark (default: 2).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)

    systems, dict_map, multi_shorts, tags_db = get_public_demo_bundle()
    repo = ShikigamiRepository(tags_db=tags_db, full_to_short_map=dict_map, multi_char_shorts=multi_shorts)
    first_sys = next(iter(systems.values()))
    db = build_database(first_sys["raw_data"], repo.sorted_multi_shorts)

    # 1. XMind Counter-Tree + Viability Decay + Mirror Detection
    def bench_xmind() -> None:
        get_recommendation(
            db=db,
            current_ban="Ban封",
            opp_draft=["葛", "神", "石"],
            my_draft=["離", "百羽"],
            my_ban="禪",
        )

    # 2. ShikigamiRepository LRU Tag Lookup
    shiki_keys = ["閻", "玲", "神荒", "追月", "SP06", "葛", "帝", "連"]
    idx_counter = [0]

    def bench_repo_lookup() -> None:
        k = shiki_keys[idx_counter[0] & 7]
        idx_counter[0] += 1
        repo.get_tag_info(k)

    # 3. Noisy 2D Partial Affine + EMA Occlusion Spatial Tracker
    rng = random.Random(2026)
    parser = StateParser()
    w, h = 1144, 640
    my_draft = ["葛", "帝", "骷", "閻", "連"]
    opp_draft = ["玲", "SP桃", "葛", "酒吞", "季"]
    init_boxes: list[dict[str, float | int]] = [
        {"cls": 0, "cx": w * r, "cy": h * 0.30} for r in (0.48, 0.57, 0.66, 0.75, 0.84)
    ] + [
        {"cls": 1, "cx": w * r, "cy": h * 0.62} for r in (0.130, 0.315, 0.495, 0.665, 0.835)
    ]
    parser.parse_frame(my_draft, opp_draft, init_boxes, w, h, now=10.0)
    step_clock = [10.25]

    def bench_noisy_affine_tracker() -> None:
        step_clock[0] += 0.25
        occlude = (int(step_clock[0] * 4) % 8) != 0
        boxes: list[dict[str, float | int]] = []
        for idx, r in enumerate((0.48, 0.57, 0.66, 0.75, 0.84)):
            if occlude and idx == 3:
                continue
            boxes.append(
                {
                    "cls": 0,
                    "cx": w * r + 12.0 + max(-4.0, min(4.0, rng.gauss(0.0, 2.0))),
                    "cy": h * 0.30 - 6.0 + max(-4.0, min(4.0, rng.gauss(0.0, 2.0))),
                }
            )
        for r in (0.130, 0.315, 0.495, 0.665, 0.835):
            boxes.append(
                {
                    "cls": 1,
                    "cx": w * r + max(-4.0, min(4.0, rng.gauss(0.0, 2.0))),
                    "cy": h * 0.62 + max(-4.0, min(4.0, rng.gauss(0.0, 2.0))),
                }
            )
        parser.parse_frame(my_draft, opp_draft, boxes, w, h, now=step_clock[0])

    # 4. Mixed-DPI (125%) + Letterbox Physical Coordinate Projection & Jitter Clamp
    crop = CropOffset(x0=0, y0=72, client_w=1920, client_h=1200)
    bounds = (0, 0, 1920, 1200)

    def bench_dpi_projection() -> None:
        px, py = project_cropped_to_physical_client(858.0, 192.0, 1536.0, 864.0, 1920.0, 1200.0, crop=crop)
        CoordinateMapper.apply_gaussian_jitter(int(px), int(py), 6.0, bounds)

    # 5. Draft ROI 120x80 Gaussian Motion-Diff Gate
    roi_a = np.random.default_rng(7).integers(0, 255, size=(345, 700), dtype=np.uint8)
    blur_prev = get_downsampled_blur(roi_a)
    assert blur_prev is not None

    def bench_motion_diff_gate() -> None:
        curr = get_downsampled_blur(roi_a)
        assert curr is not None
        _ = cv2.mean(cv2.absdiff(curr, blur_prev))[0]

    # 6. Full TurnDetector Geometric Pass (CLAHE + HoughCircles + 16-pt Sobel Ring + 4-slot HSV)
    detector = TurnDetector()
    turn_frame = _build_synthetic_turn_frame(detector, 1280, 720)
    detector.is_turn_confirmed = True

    def bench_turn_detector_full() -> None:
        detector.reset_cache()
        detector.is_turn_confirmed = True
        detector.locked_skill_mode = None
        detector.detect_available_skills(turn_frame, frame_seq=1)

    # 7. End-to-End Single-Frame Pipeline (1280x720 Frame -> TurnDetector + SpatialTracker
    #    -> BattleContextBuilder -> TacticalEngine -> BattlePresenter -> 125% DPI CoordinateMapper)
    e2e_detector = TurnDetector()
    e2e_tracker = StateParser()
    e2e_ctx = BattleContextBuilder(repo=repo)
    e2e_engine = TacticalEngine(force_rule_only=True)
    e2e_presenter = BattlePresenter()
    e2e_presenter.ai_ui = _BenchStubAdviceUI()  # type: ignore[assignment]
    e2e_presenter.overlay_ui = _BenchStubOverlayUI()  # type: ignore[assignment]
    e2e_root = _BenchStubRoot()
    e2e_crop = CropOffset(x0=0, y0=0, client_w=1600, client_h=900)  # 125% DPI physical client for 1280x720
    e2e_mapper = CoordinateMapper(
        custom_mapper=lambda _h, ix, iy, iw, ih: (
            100 + int(round(ix * (1600.0 / iw))),
            80 + int(round(iy * (900.0 / ih))),
            (100, 80, 1700, 980),
        )
    )
    e2e_boxes_base: list[dict[str, float | int]] = [
        {"cls": 0, "cx": 1280 * r, "cy": 720 * 0.30} for r in (0.48, 0.57, 0.66, 0.75, 0.84)
    ] + [
        {"cls": 1, "cx": 1280 * r, "cy": 720 * 0.62} for r in (0.130, 0.315, 0.495, 0.665, 0.835)
    ]
    e2e_tracker.parse_frame(my_draft, opp_draft, e2e_boxes_base, 1280, 720, now=100.0)
    e2e_clock = [100.25]

    def bench_e2e_frame_to_hud() -> None:
        e2e_clock[0] += 0.25
        e2e_detector.reset_cache()
        e2e_detector.is_turn_confirmed = True
        e2e_detector.locked_skill_mode = None
        skills = e2e_detector.detect_available_skills(turn_frame, frame_seq=1)
        mapping = e2e_detector.get_skill_mapping(turn_frame)

        my_s, opp_s = e2e_tracker.parse_frame(
            my_draft, opp_draft, e2e_boxes_base, 1280, 720, now=e2e_clock[0]
        )
        payload = e2e_ctx.build_payload(
            my_status=my_s,
            opp_status=opp_s,
            is_my_turn=True,
            skill_states=skills,
            active_slot="Slot 4",
            active_shiki_name="閻",
        )
        decision = e2e_engine.get_tactical_advice(payload, mode="RULE")
        e2e_presenter.schedule_overlay_frame(
            root_window=e2e_root,  # type: ignore[arg-type]
            hwnd=1001,
            my_status=my_s,
            opp_status=opp_s,
            total_alive=10,
            img_w=1280,
            img_h=720,
            is_my_turn=True,
            target_slot=payload["recommended_target_slot"],
            target_is_enemy=payload["target_is_enemy"],
            turn_detector=e2e_detector,
            skill_states=skills,
            skill_mapping=mapping,
            crop=e2e_crop,
            is_cancelled_fn=lambda: False,
        )
        e2e_presenter.schedule_advice_text(e2e_root, decision.advice, lambda: False)  # type: ignore[arg-type]
        tx, ty = opp_s["Slot 1"]["pos"]
        e2e_mapper.map_image_to_screen(1001, tx, ty, 1280, 720, crop=e2e_crop)

    llm_memory_lifecycle = _benchmark_llm_memory_lifecycle(
        cycles=args.llm_cycles,
        skip=args.skip_llm_memory,
    )
    idle_polling_cpu = _benchmark_idle_polling_cpu(poll_interval_sec=1.2, batch_polls=200)

    out_path = PROJECT_ROOT / "docs" / "BENCHMARKS.json"
    preserved_stress = _load_preserved_stress_validation(out_path)

    results: dict[str, Any] = {
        "metadata": {
            "version": onmyoji_helper.__version__,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "opencv_version": cv2.__version__,
            "numpy_version": np.__version__,
            "methodology": "warmup + median across 5 independent runs per stage",
            "command": "python scripts/run_benchmarks.py",
            "scope_note": (
                "Host- and sample-scoped measurements on Windows 10 x64 (16 logical cores). "
                "idle_polling_cpu isolates the 120x80 image-diff gate normalized to 1.2s cadence "
                "(excluding BitBlt capture and Tkinter redraws). LLM private-commit deltas depend "
                "on Windows memory manager and CUDA driver state."
            ),
        },
        "benchmarks": {
            "xmind_counter_tree_scoring": _measure(bench_xmind, iterations=1000, warmup=80, runs=5),
            "shikigami_repo_lru_lookup": _measure(bench_repo_lookup, iterations=2000, warmup=100, runs=5),
            "noisy_2d_affine_spatial_tracker": _measure(
                bench_noisy_affine_tracker, iterations=500, warmup=80, runs=5
            ),
            "mixed_dpi_coordinate_projection": _measure(bench_dpi_projection, iterations=2000, warmup=100, runs=5),
            "draft_roi_motion_diff_gate": _measure(bench_motion_diff_gate, iterations=1000, warmup=80, runs=5),
            "turn_detector_sobel_hsv_full_pass": _measure(
                bench_turn_detector_full, iterations=150, warmup=40, runs=5
            ),
            "e2e_synthetic_frame_to_hud": _measure(bench_e2e_frame_to_hud, iterations=150, warmup=40, runs=5),
        },
        "idle_polling_cpu": idle_polling_cpu,
        "llm_memory_lifecycle": llm_memory_lifecycle,
    }
    if preserved_stress is not None:
        results["real_youtube_stress_validation"] = preserved_stress

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print(f"Saved benchmark results to {out_path}\n")
    print("| Stage | P50 (ms) | P95 (ms) | P99 (ms) | Mean (ms) | P99 Stdev (ms) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for name, m in results["benchmarks"].items():
        print(
            f"| `{name}` | `{m['p50_ms']:.3f}` | `{m['p95_ms']:.3f}` | "
            f"`{m['p99_ms']:.3f}` | `{m['mean_ms']:.3f}` | `{m['p99_stdev_ms']:.3f}` |"
        )
    print(
        f"\nIdle Sleep-Mode Polling CPU ({idle_polling_cpu['poll_interval_sec']}s cadence): "
        f"{idle_polling_cpu['process_cpu_pct_single_core']:.3f}% single-core / "
        f"{idle_polling_cpu['host_cpu_pct_normalized']:.4f}% normalized host "
        f"({idle_polling_cpu['cpu_cores']} logical cores)"
    )

    print("\nLLM Memory Lifecycle:")
    if llm_memory_lifecycle.get("status") == "measured":
        print(
            f"- Model: `{llm_memory_lifecycle['model_file']}` "
            f"({llm_memory_lifecycle['model_size_gb']:.2f} GB)"
        )
        print(
            "| Cycle | Load (s) | Unload (s) | Loaded Private (MB) | Unloaded Private (MB) "
            "| Reclaimed Private (MB) | Loaded WS (MB) | Unloaded WS (MB) |"
        )
        print("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for rec in llm_memory_lifecycle["cycles"]:
            print(
                f"| `{rec['cycle']}` | `{rec['load_seconds']:.3f}` | `{rec['unload_seconds']:.3f}` "
                f"| `{rec['loaded_private_commit_mb']:.1f}` | `{rec['unloaded_private_commit_mb']:.1f}` "
                f"| `{rec['reclaimed_private_commit_mb']:.1f}` | `{rec['loaded_working_set_mb']:.1f}` "
                f"| `{rec['unloaded_working_set_mb']:.1f}` |"
            )
    else:
        print(f"- Status: skipped ({llm_memory_lifecycle.get('reason', 'unavailable')})")


if __name__ == "__main__":
    main()
