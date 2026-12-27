"""Thread-Safe AI Model Lifecycle & CUDA/RAM Memory Manager for Onmyoji Tactical Helper.

Isolates YOLOv8 and Gemma-4 GGUF initialization, thread-pool capping, `torch.no_grad()`
inference, epoch-guarded unload safety, and deterministic RAM/VRAM reclamation
(`Llama.close()` + `gc.collect()` + `torch.cuda.empty_cache()` + Windows working-set trim).
"""

import gc
import logging
import os
import threading
from collections.abc import Callable
from typing import Any, Protocol

import numpy as np

from onmyoji_helper.domain.models import LLMAdviceResult
from onmyoji_helper.infra.paths import resolve_asset_path
from onmyoji_helper.infra.win32_privilege import trim_process_memory

logger = logging.getLogger("OnmyojiHelper")


class TacticalEngineProtocol(Protocol):
    """Minimal engine interface decoupled from concrete `decision.llm_engine` implementations."""

    llm: Any

    def get_tactical_advice(
        self, payload: dict[str, Any], mode: str = "LLM"
    ) -> LLMAdviceResult | dict[str, Any]: ...

    def release(self) -> None: ...


class ModelLifecycleManager:
    """Manages lazy loading, thread-safe inference, and deterministic RAM/VRAM cleanup."""

    def __init__(
        self,
        yolo_filename: str = "best.pt",
        engine_factory: Callable[[], TacticalEngineProtocol] | None = None,
    ) -> None:
        """Initializes model holders, independent YOLO / LLM locks, and epoch guard."""
        self.yolo_filename: str = yolo_filename
        self._engine_factory: Callable[[], TacticalEngineProtocol] | None = engine_factory
        self.yolo_model: Any = None
        self.tactical_engine: TacticalEngineProtocol | None = None
        self.yolo_imgsz: int = 640

        self.yolo_lock: threading.Lock = threading.Lock()
        self.llm_lock: threading.Lock = threading.Lock()
        self._state_lock: threading.Lock = threading.Lock()
        self._warmup_started: bool = False
        self._llm_loading: bool = False
        self._llm_loading_epoch: int | None = None
        self._lifecycle_epoch: int = 0
        self.last_release_error: str | None = None

    def get_epoch(self) -> int:
        """Returns the current monotonic model-lifecycle generation counter."""
        with self._state_lock:
            return self._lifecycle_epoch

    def has_active_gpu_llm(self) -> bool:
        """Returns True if local Gemma-4 GGUF is loaded and active."""
        with self.llm_lock:
            engine = self.tactical_engine
            return bool(engine is not None and engine.llm is not None)

    def warmup_in_background(self) -> None:
        """Asynchronously pre-loads YOLOv8 (with 1x dummy 640px kernel warmup) and Gemma-4 in parallel."""
        with self._state_lock:
            if self._warmup_started:
                return
            self._warmup_started = True
            if self.yolo_model is None and self.tactical_engine is None and not self._llm_loading:
                self._lifecycle_epoch += 1
            warmup_epoch = self._lifecycle_epoch

        self.ensure_llm_loaded_async()

        def _warmup_worker() -> None:
            try:
                if self.get_epoch() != warmup_epoch:
                    return
                ok = self.ensure_yolo_loaded(_bump_epoch=False)
                if ok:
                    dummy = np.zeros((64, 64, 3), dtype=np.uint8)
                    self.predict_yolo(dummy)
                    logger.info("⚡ [ModelLifecycle] 背景預熱完成 (YOLOv8 已就緒，Gemma-4 並行載入中)。")
                else:
                    with self._state_lock:
                        if self._lifecycle_epoch == warmup_epoch:
                            self._warmup_started = False
            except Exception as exc:
                with self._state_lock:
                    if self._lifecycle_epoch == warmup_epoch:
                        self._warmup_started = False
                logger.debug(f"[ModelLifecycle] Background warmup skipped: {exc}")

        threading.Thread(
            target=_warmup_worker,
            name="ModelWarmupWorker",
            daemon=True,
        ).start()

    def ensure_yolo_loaded(
        self,
        should_abort_fn: Any | None = None,
        _bump_epoch: bool = True,
    ) -> bool:
        """Loads YOLOv8 (`imgsz=640`) under `yolo_lock` without waiting on slow GGUF LLM init."""
        if callable(should_abort_fn) and should_abort_fn():
            return False

        with self._state_lock:
            if (
                _bump_epoch
                and self.yolo_model is None
                and self.tactical_engine is None
                and not self._llm_loading
            ):
                self._lifecycle_epoch += 1

        with self.yolo_lock:
            if callable(should_abort_fn) and should_abort_fn():
                return False
            if self.yolo_model is None:
                model_path = resolve_asset_path(self.yolo_filename)
                if not os.path.isfile(model_path):
                    logger.error(f"❌ [ModelLifecycle] 找不到 YOLO 模型檔案: {model_path}")
                    return False
                try:
                    import torch

                    torch.set_num_threads(min(2, os.cpu_count() or 2))
                except Exception:
                    pass
                # Always keep imgsz=640 (480 degrades small unit detections even on CPU)
                self.yolo_imgsz = 640
                from ultralytics import YOLO

                loaded_yolo = YOLO(model_path)
                if callable(should_abort_fn) and should_abort_fn():
                    try:
                        if hasattr(loaded_yolo, "model"):
                            del loaded_yolo.model
                        del loaded_yolo
                    except Exception:
                        pass
                    self.purge_cuda_cache()
                    return False
                self.yolo_model = loaded_yolo
        return True

    def _safe_release_engine(self, engine: TacticalEngineProtocol) -> None:
        """Releases a TacticalEngine instance and captures any cleanup exception cleanly."""
        try:
            engine.release()
        except Exception as exc:
            with self._state_lock:
                self.last_release_error = str(exc)
            logger.warning(f"⚠️ [ModelLifecycle] TacticalEngine release failed: {exc}")

    def ensure_llm_loaded_async(self, should_abort_fn: Any | None = None) -> None:
        """Loads local Gemma-4 GGUF on a deduplicated background daemon thread without blocking YOLO/HUD."""
        if self._engine_factory is None:
            return
        if callable(should_abort_fn) and should_abort_fn():
            return
        with self._state_lock:
            if self.tactical_engine is not None or (
                self._llm_loading and self._llm_loading_epoch == self._lifecycle_epoch
            ):
                return
            expected_epoch = self._lifecycle_epoch
            factory = self._engine_factory
            self._llm_loading = True
            self._llm_loading_epoch = expected_epoch

        def _load_llm_worker() -> None:
            loaded_engine: TacticalEngineProtocol | None = None
            discard_engine: TacticalEngineProtocol | None = None
            try:
                # Check 1: verify lifecycle generation & abort signal BEFORE calling expensive factory().
                with self._state_lock:
                    if self._lifecycle_epoch != expected_epoch:
                        return
                if callable(should_abort_fn) and should_abort_fn():
                    return

                loaded_engine = factory()

                # Check 2: verify lifecycle generation & abort signal BEFORE mounting self.tactical_engine.
                with self.llm_lock:
                    with self._state_lock:
                        epoch_stale = self._lifecycle_epoch != expected_epoch
                    aborted = callable(should_abort_fn) and bool(should_abort_fn())
                    if epoch_stale or aborted or self.tactical_engine is not None:
                        discard_engine = loaded_engine
                        loaded_engine = None
                    else:
                        self.tactical_engine = loaded_engine
                        loaded_engine = None
            except Exception as exc:
                logger.debug(f"[ModelLifecycle] Async LLM load note: {exc}")
            finally:
                with self._state_lock:
                    if self._llm_loading_epoch == expected_epoch:
                        self._llm_loading = False
                        self._llm_loading_epoch = None
                if discard_engine is not None:
                    self._safe_release_engine(discard_engine)
                    del discard_engine
                    self.purge_cuda_cache()
                    trim_process_memory()
                elif loaded_engine is not None:
                    self._safe_release_engine(loaded_engine)
                    del loaded_engine

        threading.Thread(
            target=_load_llm_worker,
            name="LLMAsyncLoader",
            daemon=True,
        ).start()

    def ensure_battle_ready(self, should_abort_fn: Any | None = None) -> bool:
        """Readies YOLO immediately and kicks off non-blocking async GGUF load for instant battle entry."""
        if "ensure_loaded" in self.__dict__:
            return bool(self.ensure_loaded(should_abort_fn=should_abort_fn))
        ok = self.ensure_yolo_loaded(should_abort_fn=should_abort_fn)
        if not ok:
            return False
        self.ensure_llm_loaded_async(should_abort_fn=should_abort_fn)
        return True

    def ensure_loaded(self, should_abort_fn: Any | None = None) -> bool:
        """Lazily initializes YOLOv8 and TacticalEngine synchronously unless aborted."""
        if not self.ensure_yolo_loaded(should_abort_fn=should_abort_fn):
            return False

        with self.llm_lock:
            if self.tactical_engine is None and self._engine_factory is not None:
                if callable(should_abort_fn) and should_abort_fn():
                    return False
                loaded_engine = self._engine_factory()
                if callable(should_abort_fn) and should_abort_fn():
                    try:
                        loaded_engine.release()
                    except Exception:
                        pass
                    self.purge_cuda_cache()
                    return False
                self.tactical_engine = loaded_engine

        return True

    def predict_yolo(self, screen_color: np.ndarray) -> Any | None:
        """Runs YOLOv8 unit detection under `torch.no_grad()` and `yolo_lock`."""
        with self.yolo_lock:
            if self.yolo_model is None:
                return None
            try:
                import torch

                with torch.no_grad():
                    return self.yolo_model.predict(
                        screen_color,
                        imgsz=self.yolo_imgsz,
                        conf=0.30,
                        iou=0.45,
                        verbose=False,
                    )
            except Exception:
                return self.yolo_model.predict(
                    screen_color,
                    imgsz=self.yolo_imgsz,
                    conf=0.30,
                    iou=0.45,
                    verbose=False,
                )

    def run_llm_advice(self, payload: dict[str, Any]) -> LLMAdviceResult | None:
        """Runs tactical reasoning under `llm_lock` and returns advice-only text/mode."""
        with self.llm_lock:
            if self.tactical_engine is None:
                return None
            raw = self.tactical_engine.get_tactical_advice(payload, mode="LLM")
        if isinstance(raw, LLMAdviceResult):
            return raw
        return LLMAdviceResult(
            advice=str(raw.get("advice", "")),
            mode=str(raw.get("mode", "")),
            is_fallback=bool(raw.get("is_fallback", False)),
        )

    @staticmethod
    def purge_cuda_cache() -> None:
        """Flushes unused PyTorch CUDA caching allocator blocks back to the OS driver."""
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except Exception as exc:
            logger.debug(f"[ModelLifecycle] CUDA cache purge skipped: {exc}")
        gc.collect()

    def unload_llm(self, expected_epoch: int | None = None) -> bool:
        """Releases the local GGUF LLM engine (`Llama.close()`) and reclaims RAM/VRAM.

        Args:
            expected_epoch: Optional generation guard; if a newer match already incremented
                `_lifecycle_epoch`, unloading is safely aborted to avoid tearing down active models.

        Returns:
            True if a loaded `TacticalEngine` was released, False otherwise.
        """
        with self.llm_lock:
            with self._state_lock:
                if expected_epoch is not None and self._lifecycle_epoch != expected_epoch:
                    return False
                self._lifecycle_epoch += 1
                self._warmup_started = False
                self._llm_loading = False
                self._llm_loading_epoch = None
                self.last_release_error = None

            engine = self.tactical_engine
            self.tactical_engine = None
            if engine is None:
                return False

            self._safe_release_engine(engine)
            del engine

            self.purge_cuda_cache()
            gc.collect()
            trim_process_memory()
            logger.info("🧹 [ModelLifecycle] 已徹底釋放本地 LLM 記憶體與顯存資源。")
            return True

    def unload_all(self, expected_epoch: int | None = None) -> bool:
        """Releases both local Gemma-4 GGUF LLM and YOLOv8 models and reclaims RAM/VRAM.

        Args:
            expected_epoch: Optional generation guard; if a newer match already started loading,
                unloading is safely skipped.

        Returns:
            True if at least one loaded model was released, False otherwise.
        """
        with self.yolo_lock, self.llm_lock:
            with self._state_lock:
                if expected_epoch is not None and self._lifecycle_epoch != expected_epoch:
                    return False
                self._lifecycle_epoch += 1
                self._warmup_started = False
                self._llm_loading = False
                self._llm_loading_epoch = None
                self.last_release_error = None

            released_any = False

            engine = self.tactical_engine
            self.tactical_engine = None
            if engine is not None:
                released_any = True
                self._safe_release_engine(engine)
                del engine

            yolo = self.yolo_model
            self.yolo_model = None
            if yolo is not None:
                released_any = True
                try:
                    if hasattr(yolo, "model"):
                        del yolo.model
                    del yolo
                except Exception as exc:
                    logger.debug(f"[ModelLifecycle] YOLO unload note: {exc}")

            if released_any:
                self.purge_cuda_cache()
                gc.collect()
                trim_process_memory()
                logger.info("🧹 [ModelLifecycle] 對局結束，已徹底釋放本地 LLM 與 YOLO 記憶體／顯存資源。")
            return released_any
