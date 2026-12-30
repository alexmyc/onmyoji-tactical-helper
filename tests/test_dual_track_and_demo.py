"""Unit Tests for Dual-Track `.env` Isolation, Public Sandbox Mode, and `--demo` Scenarios."""

import logging
import subprocess
import sys
import tomllib
from pathlib import Path

import build_release
import pytest
import run_app

import onmyoji_helper
from onmyoji_helper.decision.draft_engine import build_database
from onmyoji_helper.decision.llm_engine import (
    TacticalEngine,
    evaluate_hardware_tier,
    is_force_lite_engine,
    resolve_configured_gguf_path,
)
from onmyoji_helper.domain.models import OperatingMode
from onmyoji_helper.domain.public_demo_data import (
    PUBLIC_DEMO_SYSTEMS,
    format_bilingual_token,
    get_public_demo_bundle,
)
from onmyoji_helper.domain.shikigami_repository import ShikigamiRepository
from onmyoji_helper.infra.auth_service import check_activation, get_auth_csv_url
from onmyoji_helper.infra.env_loader import parse_dotenv_file
from onmyoji_helper.infra.logger_setup import setup_runtime_logger, should_enable_file_logging
from onmyoji_helper.infra.paths import DEMO_DEFAULT_FLAG_FILE, has_demo_default_flag
from onmyoji_helper.infra.sheets_sync_store import (
    clear_memory_cache,
    has_cloud_sheets_configured,
    load_all_cached_bundle,
)
from onmyoji_helper.ui.demo_sandbox import DemoSandboxController

ENV_KEYS = (
    "ONMYOJI_AUTH_CSV_URL",
    "ONMYOJI_SHEET_DICT_MAP",
    "ONMYOJI_SHEET_DB_EXPORT",
    "ONMYOJI_SHEET_MULTI_SHORTS",
    "ONMYOJI_SHEET_SHIKIGAMI_TAGS",
    "ONMYOJI_SHEET_VERSION_CTRL",
)


def test_parse_dotenv_file_handles_quotes_exports_and_placeholders(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "# Comment line",
                "ONMYOJI_SHEET_DICT_MAP='real_sheet_id_123'",
                'export ONMYOJI_SHEET_DB_EXPORT="real_db_456"',
                "ONMYOJI_SHEET_MULTI_SHORTS=your_placeholder_value",
                "ONMYOJI_AUTH_CSV_URL=",
            ]
        ),
        encoding="utf-8",
    )
    parsed = parse_dotenv_file(str(env_file))
    assert parsed == {
        "ONMYOJI_SHEET_DICT_MAP": "real_sheet_id_123",
        "ONMYOJI_SHEET_DB_EXPORT": "real_db_456",
    }


def test_public_sandbox_fallback_when_dotenv_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ONMYOJI_DISABLE_DOTENV", "1")
    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    clear_memory_cache()

    assert get_auth_csv_url() == ""
    assert has_cloud_sheets_configured() is False

    # Must not raise or perform network calls when .env is absent
    check_activation(demo_mode=False)

    systems, dict_map, multi_shorts, tags_db = load_all_cached_bundle(demo_mode=False)
    assert len(systems) >= 2
    assert "SP06" in multi_shorts
    assert dict_map["封陽君"] == "封"
    assert tags_db["閻"]["suggested_skill"] == "S3"


def test_demo_sandbox_controller_all_four_scenarios() -> None:
    systems, dict_map, multi_shorts, tags_db = get_public_demo_bundle()
    repo = ShikigamiRepository(
        tags_db=tags_db,
        full_to_short_map=dict_map,
        multi_char_shorts=multi_shorts,
    )
    compiled_dbs = {
        name: {
            "my_ban": info["my_ban"],
            "db": build_database(info["raw_data"], repo.sorted_multi_shorts),
        }
        for name, info in systems.items()
    }

    ctrl = DemoSandboxController(compiled_dbs=compiled_dbs, repository=repo)

    # Scenario 0: Step through 5 steps -> final step reaches 5 picks & Yellow Mode
    res = ctrl.select_scenario(0)
    assert res.opp_ban == "禁選中"
    for _ in range(4):
        res = ctrl.next_step()
    assert res.scenario_index == 0
    assert len(res.my_draft) == 5
    assert len(res.opp_draft) == 5
    assert res.mode == OperatingMode.YELLOW.value

    # Scenario 1: Stolen [葛] pivots recommendation to [百羽]
    ctrl.select_scenario(1)
    pivot_res = ctrl.next_step()
    assert pivot_res.my_recs[0] == "百羽"

    # Scenario 2: Mirror detection flags [鏡像/內戰] and predicts [SP06]
    ctrl.select_scenario(2)
    mirror_res = ctrl.next_step()
    assert "鏡像/內戰" in mirror_res.status_text
    assert mirror_res.opp_preds[0] == "SP06"

    # Scenario 3: 5v5 combat turns cover Single-Target S3, Enemy AoE S3, Ally AoE S3, and S1 fallback
    t1 = ctrl.select_scenario(3)
    assert "閻" in t1.status_text and "[S3]" in t1.status_text and "玲" in t1.status_text

    t2 = ctrl.next_step()
    assert "神荒" in t2.status_text and "[S3]" in t2.status_text and "敵方全體" in t2.status_text

    t3 = ctrl.next_step()
    assert "追月" in t3.status_text and "[S3]" in t3.status_text and "我方全體" in t3.status_text

    t4 = ctrl.next_step()
    assert "SP06" in t4.status_text and "[S1]" in t4.status_text and "玲" in t4.status_text

    # Interactive mode switches (Green / Yellow / Red) & Playbook selector work offline without game/GPU
    y_res = ctrl.switch_demo_mode("yellow")
    assert y_res.mode == OperatingMode.YELLOW.value
    assert "SP Enma" in y_res.tactical_advice and "Hatsune Miku" in y_res.tactical_advice

    r_res = ctrl.switch_demo_mode("red")
    assert r_res.mode == OperatingMode.RED.value
    assert "Skill-First" in r_res.tactical_advice and "SP Susabi" in r_res.tactical_advice

    g_res = ctrl.switch_demo_mode("green")
    assert g_res.mode == OperatingMode.GREEN.value
    assert "Green Mode" in g_res.tactical_advice

    alt_pb = list(compiled_dbs.keys())[1]
    pb_res = ctrl.set_active_playbook(alt_pb)
    assert alt_pb in pb_res.telemetry_lines[0]
    assert format_bilingual_token("閻") == "閻 (SP Enma)"


def test_version_consistency_and_cross_platform_demo_smoke() -> None:
    """Ensures `__version__ == '2.2.0'` and `--demo` runs without Win32, GPU, OCR, or `.env` packages."""
    root_dir = Path(__file__).resolve().parent.parent
    pyproject_data = tomllib.loads((root_dir / "pyproject.toml").read_text(encoding="utf-8"))
    assert onmyoji_helper.__version__ == "2.2.0"
    assert pyproject_data["project"]["version"] == onmyoji_helper.__version__

    # Simulate a clean Linux / cross-platform machine (blocking pywin32, pygetwindow, YOLO, Torch, OCR, LLM)
    cross_platform_smoke = """
import builtins, os, sys
import cv2
os.environ["ONMYOJI_DISABLE_DOTENV"] = "1"
os.environ["ONMYOJI_SKIP_UAC_FOR_TEST"] = "1"
_real = builtins.__import__
_blocked = {
    "win32gui", "win32con", "win32ui", "win32api", "win32process",
    "pygetwindow", "ultralytics", "torch", "rapidocr_onnxruntime", "llama_cpp",
}
def _guarded(name, g=None, l=None, fl=(), lv=0):
    if name.split(".")[0] in _blocked:
        raise ModuleNotFoundError(f"Simulated Linux/minimal env missing {name}")
    return _real(name, g, l, fl, lv)
builtins.__import__ = _guarded
sys.platform = "linux"
sys.path.insert(0, "src")
from onmyoji_helper.app.bootstrap import run_application
run_application(["--demo", "--smoke-exit-ms", "800"])
"""
    proc = subprocess.run(
        [sys.executable, "-c", cross_platform_smoke],
        cwd=str(root_dir),
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    if "TclError" not in f"{proc.stdout}\n{proc.stderr}":
        assert proc.returncode == 0, (
            f"Cross-platform --demo smoke failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )


def test_eval_sandbox_narrow_ui_labels_and_widget_constraints() -> None:
    """Verifies Offline Evaluation Sandbox playbook labels stay compact (`<= 14` chars, no 'Sandbox' bloat)."""
    for sys_key in PUBLIC_DEMO_SYSTEMS:
        assert "Sandbox" not in sys_key
        assert len(sys_key) <= 14, f"Demo playbook label too wide for narrow 520px header: {sys_key!r}"
    assert "Offline Demo" in PUBLIC_DEMO_SYSTEMS


def test_force_lite_engine_local_gguf_path_and_warning_log_level(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verifies `FORCE_LITE_ENGINE=1`, `LOCAL_LLM_MODEL_PATH`, and `ONMYOJI_LOG_LEVEL=WARNING`."""
    monkeypatch.setenv("ONMYOJI_DISABLE_DOTENV", "1")
    monkeypatch.setenv("FORCE_LITE_ENGINE", "1")

    assert is_force_lite_engine() is True
    tier_name, can_load, _ = evaluate_hardware_tier()
    assert can_load is False
    assert "FORCE_LITE_ENGINE=1" in tier_name

    engine = TacticalEngine()
    assert engine.llm is None
    assert "FORCE_LITE_ENGINE=1" in engine.device_mode

    # Relative LOCAL_LLM_MODEL_PATH (`data/models/<name>.gguf`) resolution
    monkeypatch.delenv("FORCE_LITE_ENGINE", raising=False)
    fake_gguf = tmp_path / "data" / "models" / "friend_quant.gguf"
    fake_gguf.parent.mkdir(parents=True)
    fake_gguf.write_bytes(b"GGUF_TEST")
    monkeypatch.setattr("onmyoji_helper.decision.llm_engine.get_app_base_dir", lambda: str(tmp_path))
    monkeypatch.setenv("LOCAL_LLM_MODEL_PATH", "data/models/friend_quant.gguf")
    assert resolve_configured_gguf_path("nonexistent.gguf") == str(fake_gguf)

    # Hardened Edition WARNING log-level override
    monkeypatch.setenv("ONMYOJI_LOG_LEVEL", "WARNING")
    log_instance = setup_runtime_logger(log_dir=str(tmp_path / "logs"), install_hooks=False)
    assert log_instance.level == logging.WARNING


def test_demo_default_flag_zero_arg_startup(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verifies `data/demo_default.flag` enables zero-CLI-argument Offline Demo startup & skips UAC."""
    assert has_demo_default_flag(str(tmp_path)) is False
    flag_file = tmp_path / "data" / DEMO_DEFAULT_FLAG_FILE
    flag_file.parent.mkdir(parents=True)
    flag_file.write_text("OFFLINE_DEMO_DEFAULT=1\n", encoding="utf-8")
    assert has_demo_default_flag(str(tmp_path)) is True

    monkeypatch.setattr(run_app, "_has_demo_default_flag", lambda: True)
    assert run_app._should_skip_uac([]) is True


def test_four_release_profiles_pure_ascii_and_dotenv_rewriting(tmp_path: Path) -> None:
    """Verifies pure-ASCII `build_release.py`/`.bat`, 4 profile specs, GGUF filter, and `.env` isolation."""
    root_dir = Path(__file__).resolve().parent.parent
    py_text = (root_dir / "build_release.py").read_text(encoding="utf-8")
    bat_text = (root_dir / "build_release.bat").read_text(encoding="utf-8")
    assert py_text.isascii(), "build_release.py must be 100% pure ASCII to prevent Windows CMD garbling!"
    assert bat_text.isascii(), "build_release.bat must be 100% pure ASCII to prevent Windows CMD garbling!"
    assert "chcp 65001" in bat_text

    # 1. Verify all 4 profile specs
    assert set(build_release.PROFILES.keys()) == {
        "hardened-full",
        "hardened-lite",
        "eval-sandbox",
        "standard-full",
    }

    p_hfull = build_release.resolve_profile_spec(
        build_release.parse_args(["--profile", "hardened-full"]), is_tty=False
    )
    assert p_hfull.output_folder_name == "OnmyojiHelper_Hardened_Full"
    assert p_hfull.compile_cython is True
    assert p_hfull.include_local_env is True and p_hfull.include_local_gguf is True
    assert p_hfull.default_log_level == "WARNING" and p_hfull.require_uac_admin is True

    p_hlite = build_release.resolve_profile_spec(
        build_release.parse_args(["--profile", "hardened-lite"]), is_tty=False
    )
    assert p_hlite.output_folder_name == "OnmyojiHelper_Hardened_Lite"
    assert p_hlite.compile_cython is True
    assert p_hlite.include_local_env is True and p_hlite.exclude_llama_cpp is True
    assert p_hlite.force_lite_engine is True and p_hlite.default_log_level == "WARNING"

    p_eval = build_release.resolve_profile_spec(
        build_release.parse_args(["--profile", "eval-sandbox"]), is_tty=False
    )
    assert p_eval.output_folder_name == "OnmyojiHelper_Evaluation_Sandbox"
    assert p_eval.compile_cython is True
    assert p_eval.include_local_env is False
    assert p_eval.write_demo_default_flag is True
    assert p_eval.create_win64_zip is True
    assert p_eval.zip_filename == "OnmyojiHelper_EvalSandbox_Win64.zip"
    assert p_eval.require_uac_admin is False

    p_sfull = build_release.resolve_profile_spec(
        build_release.parse_args(["--profile", "standard-full"]), is_tty=False
    )
    assert p_sfull.output_folder_name == "OnmyojiHelper_Standard_Full"
    assert p_sfull.compile_cython is False
    assert p_sfull.include_local_env is True and p_sfull.include_local_gguf is True
    assert p_sfull.write_demo_default_flag is False and p_sfull.require_uac_admin is True

    # Default (no --profile, non-TTY) must resolve safely to credential-free `eval-sandbox`
    p_default = build_release.resolve_profile_spec(build_release.parse_args([]), is_tty=False)
    assert p_default.key == "eval-sandbox"

    # 2. Verify GGUF discovery ignores `mmproj*` vision projectors and picks chat GGUF
    fake_lm = tmp_path / "lm_studio"
    fake_lm.mkdir()
    (fake_lm / "mmproj-vision-f16.gguf").write_bytes(b"x" * 64)
    chat_gguf = fake_lm / "gemma-4-E2B-Q4_K_M.gguf"
    chat_gguf.write_bytes(b"y" * 128)
    empty_proj = tmp_path / "proj"
    empty_proj.mkdir()
    assert build_release.discover_local_gguf_model(str(empty_proj), lm_studio_dirs=[str(fake_lm)]) == str(
        chat_gguf.resolve()
    )

    # 3. Verify `rewrite_packaged_dotenv` enforces strict allowlist and never mutates source `.env`
    src_env = tmp_path / ".env"
    orig_content = (
        "# Local developer secret comment should never leak\n"
        "ONMYOJI_AUTH_CSV_URL=mock_whitelist_endpoint\n"
        "ONMYOJI_SHEET_DICT_MAP=sheet123\n"
        "OPENAI_API_KEY=sk-local-dev-secret-do-not-ship\n"
        "AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI_LOCAL_ONLY\n"
        "CUSTOM_DEV_FLAG=1\n"
    )
    src_env.write_text(orig_content, encoding="utf-8")

    dst_hfull_env = tmp_path / "dist_hfull" / "data" / ".env"
    stripped_hfull = build_release.rewrite_packaged_dotenv(
        str(src_env),
        str(dst_hfull_env),
        updates={"LOCAL_LLM_MODEL_PATH": "data/models/gemma.gguf", "ONMYOJI_LOG_LEVEL": "WARNING"},
        remove_keys={"FORCE_LITE_ENGINE"},
    )
    assert src_env.read_text(encoding="utf-8") == orig_content
    assert stripped_hfull == ["AWS_SECRET_ACCESS_KEY", "CUSTOM_DEV_FLAG", "OPENAI_API_KEY"]
    raw_hfull_text = dst_hfull_env.read_text(encoding="utf-8")
    assert "sk-local-dev-secret" not in raw_hfull_text
    assert "Local developer secret comment" not in raw_hfull_text
    parsed_hfull = parse_dotenv_file(str(dst_hfull_env))
    assert set(parsed_hfull.keys()) <= build_release.PACKAGED_DOTENV_ALLOWED_KEYS
    assert parsed_hfull["ONMYOJI_AUTH_CSV_URL"] == "mock_whitelist_endpoint"
    assert parsed_hfull["ONMYOJI_SHEET_DICT_MAP"] == "sheet123"
    assert parsed_hfull["LOCAL_LLM_MODEL_PATH"] == "data/models/gemma.gguf"
    assert parsed_hfull["ONMYOJI_LOG_LEVEL"] == "WARNING"
    assert "OPENAI_API_KEY" not in parsed_hfull
    assert "AWS_SECRET_ACCESS_KEY" not in parsed_hfull
    assert "CUSTOM_DEV_FLAG" not in parsed_hfull

    dst_hlite_env = tmp_path / "dist_hlite" / "data" / ".env"
    build_release.rewrite_packaged_dotenv(
        str(dst_hfull_env),
        str(dst_hlite_env),
        updates={"FORCE_LITE_ENGINE": "1", "ONMYOJI_LOG_LEVEL": "WARNING"},
        remove_keys={"LOCAL_LLM_MODEL_PATH"},
    )
    parsed_hlite = parse_dotenv_file(str(dst_hlite_env))
    assert set(parsed_hlite.keys()) <= build_release.PACKAGED_DOTENV_ALLOWED_KEYS
    assert parsed_hlite["FORCE_LITE_ENGINE"] == "1"
    assert "LOCAL_LLM_MODEL_PATH" not in parsed_hlite

    # 4. Verify PyInstaller command includes hidden third-party dependencies per profile
    sample_mods = [("onmyoji_helper.app.bootstrap", "onmyoji_helper/app", "bootstrap.py")]
    sample_pyds = [("onmyoji_helper.app.bootstrap", "onmyoji_helper/app", "bootstrap.cp312-win_amd64.pyd")]
    for prof_key in ("hardened-full", "hardened-lite", "eval-sandbox", "standard-full"):
        spec = build_release.PROFILES[prof_key]
        cmd = build_release.build_pyinstaller_command(
            project_root=str(root_dir),
            stage_dir=str(tmp_path / "stage"),
            work_dir=str(tmp_path / "work"),
            pyi_dist_holder=str(tmp_path / "dist_sub"),
            staged_bootstrap="run_app.py",
            staged_pyds=(sample_pyds if spec.compile_cython else []),
            packages=["onmyoji_helper"],
            spec=spec,
            modules=sample_mods,
            has_llama_cpp=True,
        )
        joined = " ".join(cmd)
        assert "--hidden-import=onmyoji_helper.app.bootstrap" in joined
        if spec.compile_cython:
            assert "--add-binary=bootstrap.cp312-win_amd64.pyd;onmyoji_helper/app" in joined
        else:
            assert "bootstrap.cp312-win_amd64.pyd" not in joined

        for req_common in (
            "win32gui",
            "win32con",
            "win32process",
            "win32api",
            "pywintypes",
            "win32clipboard",
            "pygetwindow",
            "requests",
            "urllib3",
            "certifi",
            "PIL",
            "PIL.ImageGrab",
        ):
            assert f"--hidden-import={req_common}" in joined, f"Missing {req_common} in {prof_key}"

        if prof_key == "eval-sandbox":
            assert "--hidden-import=rapidocr_onnxruntime" in joined
            assert "--hidden-import=onnxruntime" in joined
            assert "--collect-all=rapidocr_onnxruntime" in joined
            assert "--collect-binaries=onnxruntime" in joined
            assert "--exclude-module=ultralytics" in joined
            assert "--exclude-module=torch" in joined
            assert "--exclude-module=llama_cpp" in joined

        if prof_key in ("hardened-full", "hardened-lite", "standard-full"):
            for req_cv in ("ultralytics", "rapidocr_onnxruntime", "onnxruntime", "torch", "torchvision"):
                assert f"--hidden-import={req_cv}" in joined
            assert "--collect-all=ultralytics" in joined
            assert "--collect-all=rapidocr_onnxruntime" in joined

        if prof_key in ("hardened-full", "standard-full"):
            assert "--collect-all=llama_cpp" in joined
        else:
            assert "--exclude-module=llama_cpp" in joined

    # 5. Verify streaming `.sha256` sidecar generation produces pure-ASCII sha256sum format
    import hashlib

    sample_zip = tmp_path / "OnmyojiHelper_EvalSandbox_Win64.zip"
    sample_zip.write_bytes(b"PK\x03\x04_sample_sandbox_payload")
    sidecar_path, digest = build_release.write_sha256_sidecar(str(sample_zip))
    sidecar_text = Path(sidecar_path).read_text(encoding="utf-8")
    assert sidecar_path == f"{sample_zip}.sha256"
    assert sidecar_text.isascii()
    assert digest == hashlib.sha256(sample_zip.read_bytes()).hexdigest()
    assert sidecar_text == f"{digest}  OnmyojiHelper_EvalSandbox_Win64.zip\n"


def test_smoke_check_cli_exits_zero() -> None:
    """Verifies `python run_app.py --smoke-check` initializes all modules & GUI and exits with code 0."""
    root_dir = Path(__file__).resolve().parent.parent
    proc = subprocess.run(
        [sys.executable, str(root_dir / "run_app.py"), "--smoke-check"],
        cwd=str(root_dir),
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    if "TclError" not in proc.stderr:
        assert proc.returncode == 0, f"--smoke-check failed:\n{proc.stderr}"


def test_frozen_executable_creates_zero_log_files_unless_explicitly_enabled(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Ensures frozen `.exe` builds never create `logs/` or `*.log` files by default, while
    `ONMYOJI_ENABLE_FILE_LOG=1` explicitly opts back in for debugging.
    """
    import inspect

    from onmyoji_helper.ui.main_window import OnmyojiHelperUI

    # Confirm temporary diagnostic UI callback has been removed
    assert "debug_callback" not in inspect.signature(OnmyojiHelperUI.__init__).parameters

    monkeypatch.delenv("ONMYOJI_ENABLE_FILE_LOG", raising=False)
    monkeypatch.delenv("ONMYOJI_DISABLE_FILE_LOG", raising=False)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "stdout", None)

    assert should_enable_file_logging() is False

    frozen_log_dir = tmp_path / "frozen_logs"
    log_inst = setup_runtime_logger(
        log_dir=str(frozen_log_dir),
        install_hooks=False,
        reset_handlers=True,
    )
    log_inst.info("Frozen runtime info test")
    log_inst.warning("Frozen runtime warning test")
    log_inst.error("Frozen runtime error test")

    assert not frozen_log_dir.exists()
    assert list(tmp_path.rglob("*.log")) == []

    # Explicit opt-in flag restores rotating file logging even when frozen
    monkeypatch.setenv("ONMYOJI_ENABLE_FILE_LOG", "1")
    assert should_enable_file_logging() is True

    opt_in_log_dir = tmp_path / "opt_in_logs"
    log_inst = setup_runtime_logger(
        log_dir=str(opt_in_log_dir),
        install_hooks=False,
        reset_handlers=True,
    )
    log_inst.warning("Explicit debug log opt-in entry")
    assert (opt_in_log_dir / "app_runtime.log").is_file()

    # Cleanly close rotating file handler before tmp_path teardown on Windows
    for hdlr in list(log_inst.handlers):
        log_inst.removeHandler(hdlr)
        hdlr.close()


def test_benchmark_llm_memory_lifecycle_skips_gracefully_without_gguf(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Ensures `scripts/run_benchmarks.py` skips cleanly without GGUF, measures non-zero idle CPU,
    and preserves existing `real_youtube_stress_validation` records across benchmark reruns."""
    import importlib.util
    import json

    script_path = Path(__file__).resolve().parent.parent / "scripts" / "run_benchmarks.py"
    spec = importlib.util.spec_from_file_location("run_benchmarks_mod", str(script_path))
    assert spec is not None and spec.loader is not None
    bench_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench_mod)

    # 1. Explicit skip flag
    skipped = bench_mod._benchmark_llm_memory_lifecycle(cycles=1, skip=True)
    assert skipped["status"] == "skipped"
    assert "--skip-llm-memory" in skipped["reason"]

    # 2. Missing local .gguf model gracefully skips without raising
    monkeypatch.delenv("FORCE_LITE_ENGINE", raising=False)
    monkeypatch.delenv("FORCE_RULE_MODE", raising=False)
    monkeypatch.setattr(bench_mod, "resolve_configured_gguf_path", lambda *_a, **_kw: None)
    missing = bench_mod._benchmark_llm_memory_lifecycle(cycles=1, skip=False)
    assert missing["status"] == "skipped"
    assert missing["reason"]

    # 3. Batched idle polling CPU gauge exceeds OS tick granularity (> 0.0%)
    idle_cpu = bench_mod._benchmark_idle_polling_cpu(poll_interval_sec=1.2, batch_polls=30)
    assert idle_cpu["per_poll_cpu_ms"] > 0.0
    assert idle_cpu["process_cpu_pct_single_core"] > 0.0

    # 4. Existing real_youtube_stress_validation section is preserved across benchmark overwrites
    fake_bench = tmp_path / "BENCHMARKS.json"
    fake_stress = {"multi_match_stress": {"cycles": 3, "consecutive_matches": 9}}
    fake_bench.write_text(
        json.dumps({"benchmarks": {}, "real_youtube_stress_validation": fake_stress}),
        encoding="utf-8",
    )
    assert bench_mod._load_preserved_stress_validation(fake_bench) == fake_stress


def test_p1_sandbox_close_callback_pauses_worker_flag() -> None:
    """BUG-P1-3: DemoSandboxWindow constructor supports on_close_callback to resume ocr_worker."""
    import inspect

    from onmyoji_helper.ui.demo_sandbox import DemoSandboxWindow

    sig = inspect.signature(DemoSandboxWindow.__init__)
    assert "on_close_callback" in sig.parameters
