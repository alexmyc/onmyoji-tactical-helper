"""Runtime Logging and Crash Diagnostic Module for Onmyoji Tactical Helper.

Configures optional rotating file logging and global unhandled exception hooks for both
the main process and background worker threads without import-time side effects.

Packaged frozen `.exe` builds (`sys.frozen == True`) disable file logging completely by
default so no `logs/` directory or `.log` files are ever created on end-user machines
unless explicitly opted in via `ONMYOJI_ENABLE_FILE_LOG=1`.
"""

import logging
import os
import sys
import threading
from logging.handlers import RotatingFileHandler
from typing import Any

from onmyoji_helper.infra.paths import get_app_base_dir

LOGGER_NAME: str = "OnmyojiHelper"
_TRUTHY_FLAGS: frozenset[str] = frozenset({"1", "true", "yes", "on"})


def should_enable_file_logging(enable_file_logging: bool | None = None) -> bool:
    """Determines whether rotating disk log files should be created for this process.

    Precedence:
    1. Explicit `enable_file_logging` argument (`True` or `False`).
    2. `ONMYOJI_ENABLE_FILE_LOG` truthy env flag -> enables file logging (explicit debug opt-in).
    3. `ONMYOJI_DISABLE_FILE_LOG` truthy env flag -> disables file logging.
    4. Frozen `.exe` runtime (`getattr(sys, "frozen", False) == True`) -> disables file logging.
    5. Standard source/developer execution -> enables file logging.
    """
    if enable_file_logging is not None:
        return bool(enable_file_logging)

    if os.environ.get("ONMYOJI_ENABLE_FILE_LOG", "").strip().lower() in _TRUTHY_FLAGS:
        return True
    if os.environ.get("ONMYOJI_DISABLE_FILE_LOG", "").strip().lower() in _TRUTHY_FLAGS:
        return False
    if getattr(sys, "frozen", False):
        return False
    return True


def setup_runtime_logger(
    log_dir: str = "logs",
    log_filename: str = "app_runtime.log",
    max_bytes: int = 5 * 1024 * 1024,
    backup_count: int = 3,
    log_level: int = logging.INFO,
    install_hooks: bool = True,
    enable_file_logging: bool | None = None,
    reset_handlers: bool = False,
) -> logging.Logger:
    """Initializes the application logger and optionally installs global exception hooks.

    Args:
        log_dir: Relative or absolute directory where log files are stored (when file logging is active).
        log_filename: Name of the rotating log file.
        max_bytes: Maximum size of a single log file before rotation.
        backup_count: Number of rotated backup files to retain.
        log_level: Logging severity threshold.
        install_hooks: Whether to attach `sys.excepthook` and `threading.excepthook`
            (keep False during unit tests so pytest manages exception capture).
        enable_file_logging: Optional explicit override for disk file logging. Defaults to `False`
            for frozen `.exe` builds and `True` for source runs unless overridden by env flags.
        reset_handlers: If True, closes and clears existing handlers before reconfiguring.

    Returns:
        Configured application logger instance.
    """
    env_level_name = os.environ.get("ONMYOJI_LOG_LEVEL", "").strip().upper()
    if env_level_name == "WARN":
        env_level_name = "WARNING"
    if env_level_name in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
        log_level = int(getattr(logging, env_level_name))

    use_file_logging = should_enable_file_logging(enable_file_logging)

    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(log_level)

    if reset_handlers and logger.handlers:
        for hdlr in list(logger.handlers):
            logger.removeHandler(hdlr)
            try:
                hdlr.close()
            except Exception:
                pass

    if not logger.handlers:
        formatter = logging.Formatter(
            fmt="[%(asctime)s] [%(levelname)s] [%(threadName)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        if use_file_logging:
            resolved_dir = (
                log_dir if os.path.isabs(log_dir) else os.path.join(get_app_base_dir(), log_dir)
            )
            os.makedirs(resolved_dir, exist_ok=True)
            log_path = os.path.join(resolved_dir, log_filename)

            try:
                file_handler = RotatingFileHandler(
                    log_path,
                    maxBytes=max_bytes,
                    backupCount=backup_count,
                    encoding="utf-8",
                )
                file_handler.setFormatter(formatter)
                file_handler.setLevel(log_level)
                logger.addHandler(file_handler)
            except Exception as exc:
                if sys.stdout is not None:
                    print(f"⚠️ Failed to create rotating file handler: {exc}")

        if sys.stdout is not None:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setFormatter(formatter)
            console_handler.setLevel(log_level)
            logger.addHandler(console_handler)

        if not logger.handlers:
            logger.addHandler(logging.NullHandler())
    else:
        for hdlr in logger.handlers:
            hdlr.setLevel(log_level)

    if install_hooks:
        def _global_excepthook(exc_type: Any, exc_value: Any, exc_traceback: Any) -> None:
            if issubclass(exc_type, KeyboardInterrupt):
                sys.__excepthook__(exc_type, exc_value, exc_traceback)
                return
            logger.critical(
                "💥 [FATAL CRASH] Uncaught exception in main process:",
                exc_info=(exc_type, exc_value, exc_traceback),
            )

        sys.excepthook = _global_excepthook

        if hasattr(threading, "excepthook"):
            def _thread_excepthook(args: Any) -> None:
                if issubclass(args.exc_type, KeyboardInterrupt):
                    return
                thread_name = args.thread.name if args.thread else "UnknownThread"
                logger.critical(
                    f"💥 [THREAD CRASH] Uncaught exception in thread [{thread_name}]:",
                    exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
                )

            threading.excepthook = _thread_excepthook

    return logger
