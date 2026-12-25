"""Local Gemma-4 GGUF & Zero-VRAM Rule Tactical Engine for Onmyoji Tactical Helper.

Automatically profiles host VRAM and system RAM to choose between GPU-accelerated local
Gemma-4 inference (`llama-cpp-python`) and zero-latency deterministic rule advice.
"""

import ctypes
import gc
import json
import logging
import os
import sys
from typing import Any

from onmyoji_helper.infra.env_loader import get_clean_env
from onmyoji_helper.infra.paths import get_app_base_dir, resolve_asset_path

logger = logging.getLogger("OnmyojiHelper")

VALID_SLOTS = frozenset({"Slot 1", "Slot 2", "Slot 3", "Slot 4", "Slot 5"})
VALID_SKILLS = frozenset({"S1", "S2", "S3", "S4"})
_TRUTHY_FLAGS = frozenset({"1", "true", "yes", "on"})


def trim_process_memory() -> None:
    """Hints the Windows memory manager to trim released working-set pages back to the OS."""
    if sys.platform != "win32":
        return
    try:
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        handle = kernel32.GetCurrentProcess()
        kernel32.SetProcessWorkingSetSize.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
        ]
        kernel32.SetProcessWorkingSetSize.restype = ctypes.c_int
        kernel32.SetProcessWorkingSetSize(handle, ctypes.c_size_t(-1), ctypes.c_size_t(-1))
    except Exception as exc:
        logger.debug(f"[TacticalEngine] Process working set trim skipped: {exc}")


def is_force_lite_engine() -> bool:
    """Returns True when `FORCE_LITE_ENGINE=1` or `FORCE_RULE_MODE=1` disables local LLM & CUDA probes."""
    lite_val = (os.getenv("FORCE_LITE_ENGINE") or get_clean_env("FORCE_LITE_ENGINE")).strip().lower()
    rule_val = (os.getenv("FORCE_RULE_MODE") or get_clean_env("FORCE_RULE_MODE")).strip().lower()
    return lite_val in _TRUTHY_FLAGS or rule_val in _TRUTHY_FLAGS


def resolve_configured_gguf_path(default_filename: str, extra_dir: str = "") -> str | None:
    """Resolves `LOCAL_LLM_MODEL_PATH` (relative to app base or absolute) or standard GGUF filenames."""
    configured = (os.getenv("LOCAL_LLM_MODEL_PATH") or get_clean_env("LOCAL_LLM_MODEL_PATH")).strip()
    base_dir = get_app_base_dir()
    candidates: list[str] = []

    if configured:
        norm_cfg = configured.replace("/", os.sep).replace("\\", os.sep)
        if os.path.isabs(norm_cfg):
            candidates.append(norm_cfg)
        else:
            candidates.append(os.path.join(base_dir, norm_cfg))
            candidates.append(resolve_asset_path(norm_cfg, extra_dir=extra_dir))
            candidates.append(
                resolve_asset_path(
                    os.path.basename(norm_cfg),
                    extra_dir=os.path.join(base_dir, "data", "models"),
                )
            )

    models_sub_dir = os.path.join(base_dir, "data", "models")
    candidates.append(resolve_asset_path(default_filename, extra_dir=extra_dir or models_sub_dir))
    candidates.append(resolve_asset_path("mini_llm.gguf", extra_dir=extra_dir or models_sub_dir))

    if os.path.isdir(models_sub_dir):
        for fname in sorted(os.listdir(models_sub_dir)):
            if fname.lower().endswith(".gguf"):
                candidates.append(os.path.join(models_sub_dir, fname))

    for cand in candidates:
        if cand and os.path.isfile(cand):
            return cand
    return None


def evaluate_hardware_tier() -> tuple[str, bool, str]:
    """Evaluates host RAM and NVIDIA CUDA VRAM to select GPU LLM vs. 0-VRAM Rule tier."""
    if is_force_lite_engine():
        return "輕量規則模式 (FORCE_LITE_ENGINE=1)", False, "已啟用 FORCE_LITE_ENGINE=1，跳過 LLM 與 CUDA 偵測"

    total_ram_gb = 8.0
    try:
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            total_ram_gb = stat.ullTotalPhys / (1024 ** 3)
    except Exception as exc:
        logger.debug(f"[TacticalEngine] Host RAM probe fallback: {exc}")

    has_cuda = False
    vram_gb = 0.0
    gpu_name = "None"
    try:
        import torch

        if torch.cuda.is_available():
            has_cuda = True
            props = torch.cuda.get_device_properties(0)
            vram_gb = props.total_memory / (1024 ** 3)
            gpu_name = torch.cuda.get_device_name(0)
    except Exception as exc:
        logger.debug(f"[TacticalEngine] CUDA probe skipped: {exc}")

    if not has_cuda:
        return "輕量規則模式", False, "未偵測到獨立 NVIDIA GPU (內顯環境，自動優化防止遊戲卡頓)"
    if vram_gb < 3.8:
        return "輕量規則模式", False, f"獨立顯卡 ({gpu_name}) 顯存僅 {vram_gb:.1f}GB (< 4GB)，避免顯存溢出"
    if total_ram_gb < 7.5:
        return "輕量規則模式", False, f"系統主記憶體僅 {total_ram_gb:.1f}GB (< 8GB)，優先保障遊戲運行記憶體"

    return "GPU 加速模式", True, f"顯卡: {gpu_name} ({vram_gb:.1f}GB VRAM), 主記憶體: {total_ram_gb:.1f}GB"


class TacticalEngine:
    """Tactical inference engine powered by local Gemma-4 GGUF or zero-VRAM rule fallback."""

    def __init__(
        self,
        model_filename: str = "gemma-4-E2B-it-Q4_K_M.gguf",
        model_dir: str = "",
        force_rule_only: bool = False,
    ) -> None:
        """Initializes hardware tier evaluation and loads GGUF weights if present."""
        self.model_filename: str = model_filename
        self.model_dir: str = model_dir
        self.force_rule_only: bool = force_rule_only
        self.llm: Any = None
        self.device_mode: str = "CPU"
        self._init_llm()

    def _init_llm(self) -> None:
        if self.force_rule_only or is_force_lite_engine():
            self.llm = None
            self.device_mode = (
                "輕量規則模式 (Sandbox Instant)"
                if self.force_rule_only
                else "輕量規則模式 (FORCE_LITE_ENGINE=1)"
            )
            return
        _, can_load_llm, reason = evaluate_hardware_tier()
        if not can_load_llm:
            self.llm = None
            self.device_mode = "輕量規則模式 (0顯存/0延遲)"
            logger.info(f"⚡ [Hardware Tier] 已啟動【輕量規則模式】：{reason}。以 0 顯存與零延遲提供精確戰術指示。")
            return

        model_path = resolve_configured_gguf_path(self.model_filename, extra_dir=self.model_dir)

        if not model_path:
            self.llm = None
            self.device_mode = "輕量規則模式 (無權重備援)"
            logger.info(
                f"⚠️ [LLM Diagnosis] 未找到大模型權重檔 '{self.model_filename}'，無縫切換為智慧規則備援模式。"
            )
            return

        try:
            from llama_cpp import Llama

            self.llm = Llama(
                model_path=model_path,
                n_gpu_layers=99,
                n_ctx=2048,
                n_threads=4,
                verbose=False,
            )
            self.device_mode = "GPU 加速模式"
            logger.info(f"🎉 [LLM Diagnosis] 成功加載 Gemma 4 ({self.device_mode})！硬體配置: {reason}")
        except Exception as exc:
            logger.warning(f"⚠️ [LLM Diagnosis] GPU 模型加載異常 ({exc})，安全切換為輕量規則模式。")
            self.llm = None
            self.device_mode = "輕量規則模式 (GPU失敗備援)"

    def release(self) -> None:
        """Explicitly closes the underlying llama.cpp runtime and reclaims RAM/VRAM."""
        llm_ref = self.llm
        self.llm = None
        if llm_ref is not None:
            try:
                close_fn = getattr(llm_ref, "close", None)
                if callable(close_fn):
                    close_fn()
                else:
                    stack = getattr(llm_ref, "_stack", None)
                    stack_close = getattr(stack, "close", None) if stack is not None else None
                    if callable(stack_close):
                        stack_close()
            except Exception as exc:
                logger.debug(f"[TacticalEngine] LLM close cleanup note: {exc}")
            try:
                del llm_ref
            except Exception as exc:
                logger.debug(f"[TacticalEngine] LLM reference delete note: {exc}")
            gc.collect()
            gc.collect()
            trim_process_memory()

    def get_tactical_advice(self, payload: dict[str, Any], mode: str = "LLM") -> dict[str, Any]:
        """Generates concise tactical advice via Gemma-4 chat completion or deterministic rules."""
        target_slot = payload.get("recommended_target_slot")
        target_name = str(payload.get("recommended_target_name", "敵方單位"))
        target_tag = str(payload.get("recommended_target_tag", "單位"))
        default_skill = str(payload.get("chosen_skill", "S1")).upper()

        if self.llm is None or mode != "LLM":
            return self._rule_based_advice(payload, target_slot, target_name, target_tag)

        try:
            avail_map = payload.get("available_skills") or {}
            shiki_skills = payload.get("active_shikigami_skills") or {}
            rec_target = payload.get("recommended_target") or payload.get("enemy_target") or {}

            # Structured context; skill & target are pre-locked by deterministic TargetSelector
            compact_payload = {
                "is_my_turn": payload.get("is_my_turn"),
                "active_shikigami_slot": payload.get("active_shikigami_slot"),
                "active_shikigami_name": payload.get("active_shikigami_name"),
                "active_shikigami_operation": payload.get("active_shikigami_operation"),
                "active_shikigami_skills": shiki_skills,
                "chosen_skill": default_skill,
                "skill_scope": payload.get("skill_scope"),
                "target_is_enemy": payload.get("target_is_enemy", True),
                "available_skills": avail_map,
                "my_player_team": payload.get("my_player_team"),
                "recommended_target": rec_target,
                "opp_alive_units": payload.get("opp_alive_units"),
            }

            system_instruction = (
                "你是《陰陽師》頂級戰術指揮官。規則引擎已經確定最佳施放技能 (chosen_skill) "
                "與推薦目標 (recommended_target)，你絕對不可更改技能或目標，只需專注撰寫精練的繁體中文戰術思路。\n\n"
                "【最高原則】：\n"
                "1. 必須嚴格貼合當前行動式神的【連招建議】(active_shikigami_operation) 與【已鎖定技能/目標】。\n"
                "2. 術語白名單：僅限使用 [S1普攻]、[S2技能]、[S3大招]、[S4技能]。絕對禁止出現「奧義」、「必殺技」！\n"
                "3. 我方回合 (is_my_turn == True)：結構為：[當前行動者/技能] + [目標位置與名字] + [精練對策/連招說明]。控制在 35 字以內。\n"
                "4. 敵方回合 (is_my_turn == False)：簡述敵方核心威脅與應對策略。\n\n"
                "【輸出 JSON 格式】：\n"
                "{\n"
                '  "advice": "戰術理由與操作說明 (35字以內)"\n'
                "}"
            )

            messages = [
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": json.dumps(compact_payload, ensure_ascii=False)},
            ]

            response = self.llm.create_chat_completion(
                messages=messages,
                max_tokens=256,
                temperature=0.1,
            )
            raw_text = response["choices"][0]["message"]["content"].strip()

            clean_advice = ""
            start_idx = raw_text.find("{")
            end_idx = raw_text.rfind("}") + 1
            if start_idx != -1 and end_idx > start_idx:
                res_json = json.loads(raw_text[start_idx:end_idx])
                clean_advice = str(res_json.get("advice", "")).strip()

            junk_keywords = (
                "50字內",
                "核心對策",
                "精練核心",
                "請輸出",
                "格式如下",
                "戰術對策：",
                "戰術提示 (35字以內)",
                "戰術理由與操作說明",
                "奧義",
                "必殺技",
                "指揮「",
            )
            is_broken_json = (
                clean_advice.startswith("{")
                or "target" in clean_advice
                or "advice" in clean_advice
            )
            if not clean_advice or is_broken_json or any(kw in clean_advice for kw in junk_keywords):
                clean_advice = self._build_dynamic_fallback(payload, target_name, target_tag)

            return {
                "mode": f"Gemma-4 ({self.device_mode})",
                "chosen_skill": default_skill,
                "target_slot": target_slot,
                "target_name": target_name,
                "target_tag": target_tag,
                "advice": clean_advice,
            }
        except Exception as exc:
            logger.debug(f"⚠️ [LLM Engine] 推論異常，自動切換規則備援: {exc}")
            return self._rule_based_advice(payload, target_slot, target_name, target_tag)

    @staticmethod
    def _build_dynamic_fallback(payload: dict[str, Any], target_name: str, target_tag: str) -> str:
        fallback_msg = str(payload.get("fallback_advice", ""))
        if fallback_msg:
            return fallback_msg

        is_my_turn = bool(payload.get("is_my_turn", False))
        active_slot = payload.get("active_shikigami_slot")
        active_unit_name = payload.get("active_shikigami_name", "")
        skills = payload.get("available_skills", {})
        vote_order = payload.get("recommended_skill_order", ["s3", "s2", "s1"])
        rec_target = payload.get("recommended_target") or payload.get("enemy_target") or {}
        threat = rec_target.get("threat", "")
        weakness = rec_target.get("weakness", "")

        if is_my_turn:
            chosen_skill = next((s for s in vote_order if skills.get(s, False)), None)
            if not chosen_skill:
                chosen_skill = next((s for s in ("s3", "s2", "s1", "s4") if skills.get(s, False)), "s1")
            name_map = {"s1": "S1 普攻", "s2": "S2 技能", "s3": "S3 大招", "s4": "S4 技能"}
            skill_text = name_map.get(chosen_skill, "S1 普攻")

            action_tip = "集中火力壓制，保持陣型優勢"
            if "控制" in target_tag:
                action_tip = "優先硬控封印，防止打亂節奏"
            elif "輸出" in target_tag:
                action_tip = "集中火力秒殺，剪除敵方主力"
            elif "拉條" in target_tag or "供火" in target_tag:
                action_tip = "壓制推條，斷絕鬼火與行動條"

            turn_prefix = (
                f"我方 [{active_slot}] {active_unit_name} 回合！"
                if active_slot and active_unit_name
                else "我方回合！"
            )
            return f"{turn_prefix}建議點擊 [{skill_text}] 打擊 [{target_name}]，{action_tip}。"

        if threat and weakness:
            return f"【敵方回合】留意 [{target_name}] 威脅：{threat}；弱點：{weakness}。"
        if threat:
            return f"【敵方回合】留意 [{target_name}] 核心機制：{threat}。"
        return f"【敵方回合】等待行動，預計優先壓制 [{target_name}]（{target_tag}）。"

    def _rule_based_advice(
        self,
        payload: dict[str, Any],
        target_slot: str | None,
        target_name: str,
        target_tag: str,
    ) -> dict[str, Any]:
        return {
            "mode": self.device_mode,
            "chosen_skill": str(payload.get("chosen_skill", "S1")).upper(),
            "target_slot": target_slot,
            "target_name": target_name,
            "target_tag": target_tag,
            "advice": self._build_dynamic_fallback(payload, target_name, target_tag),
        }
