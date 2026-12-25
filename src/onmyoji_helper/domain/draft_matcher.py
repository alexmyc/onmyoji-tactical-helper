"""Precision Shikigami Draft OCR Matcher for Onmyoji Tactical Helper.

Provides anti-collision matching strategies for live *Onmyoji* desktop draft frames while
adding safe 1-character OCR glyph-confusion rescue for long stylized calligraphy names:
1. Punctuation/whitespace stripping (`_CLEAN_RE`) + CJK variant normalization (`鳯` -> `鳳`).
2. UI noise exact rejection (`UI_NOISE_EXACT`) & Ban-banner boilerplate stripping.
3. Exact full-name -> exact multi-char short -> strict standalone single-char guard
   (single-character dictionary keys NEVER match as arbitrary substrings of longer words!).
4. Rarity-prefix resolution (`UR` / `SP` / `SSR` / `SR` / `R`) + length-descending
   multi-character (`len >= 2`) substring matching.
5. Safe bounded edit-distance-1 fuzzy rescue for `len >= 3` full names ONLY when the
   best match maps to a unique canonical shikigami without rarity-prefix conflict.
"""

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

RARITY_PREFIXES: tuple[str, ...] = ("UR", "SP", "SSR", "SR", "R")

_CLEAN_RE: re.Pattern[str] = re.compile(
    r"[\s·•・\-—_|:：,，.。!！?？()（）\[\]【】<>《》'\"`~～/\\]+"
)
_EDGE_DIGITS_RE: re.Pattern[str] = re.compile(r"^\d+|\d+$")

# Canonical Traditional/variant -> Simplified mapping covering the full Onmyoji shikigami
# & Ban/Pick UI charset so mixed Trad/Simp RapidOCR output (e.g. '間魔', '禪心云外鏡', '百羽鳯凰火')
# matches dictionary keys deterministically while preserving original canonical short_name outputs.
_TRAD_TO_SIMP_PAIRS: str = (
    "萬万兩两樂乐書书雲云亞亚傘伞來来內内鳳凤鳯凤劍剑剝剥華华賣卖發发髮发葉叶啟启"
    "嚐尝圖图塗涂墮堕壽寿夢梦婦妇姫姬尋寻將将師师彌弥彥彦悅悦願愿護护數数無无時时"
    "暉晖殺杀櫃柜樹树樓楼櫻樱殮殓氣气瀧泷燈灯靈灵煉炼煙烟燼烬獨独獄狱獵猎貓猫獲获"
    "瑤瑶盜盗禰祢禍祸禪禅籠笼紅红紙纸紡纺緊紧細细結结絡络綠绿綿绵緋绯緣缘縛缚繪绘"
    "羅罗蒼苍藥药螢萤蝕蚀蠱蛊蟬蝉蠍蝎蟲虫見见覺觉讀读輝辉連连遙遥釀酿釋释鈴铃銀银"
    "銘铭鏡镜鐮镰鐵铁長长門门間间閣阁閻阎闊阔陽阳陸陆韌韧須须風风飯饭飴饴餓饿饌馔"
    "驍骁髏髅魚鱼鯉鲤鯨鲸鱷鳄鳥鸟鴆鸩鴉鸦黃黄龍龙鹿鹿髙高雙双對对選选敵敌勝胜敗败"
    "戰战準准備备陰阴術术鬥斗計计禦御預预設设動动鎖锁膚肤賽赛觀观績绩確确認认開开"
    "繼继續续換换陣阵復复額额請请階阶醬酱運运"
)
_CJK_GLYPH_TRANSLATION: dict[int, str] = str.maketrans(
    {_TRAD_TO_SIMP_PAIRS[i]: _TRAD_TO_SIMP_PAIRS[i + 1] for i in range(0, len(_TRAD_TO_SIMP_PAIRS), 2)}
)

UI_NOISE_EXACT: frozenset[str] = frozenset(
    {
        "陰陽師",
        "阴阳师",
        "陰陽術",
        "阴阳术",
        "匹配",
        "段位",
        "準備",
        "准备",
        "勝利",
        "胜利",
        "失敗",
        "失败",
        "配對中",
        "配对中",
        "配對成功",
        "配对成功",
        "匹配成功",
        "禁",
        "禁選",
        "禁选",
        "禁用",
        "加禁",
        "禁選式神",
        "禁选式神",
        "已禁選",
        "已禁选",
        "最近禁選",
        "最近禁选",
        "禁用式神",
        "雙方禁選",
        "双方禁选",
        "敵方禁選",
        "敌方禁选",
        "對手禁選",
        "对手禁选",
        "對方禁選",
        "对方禁选",
        "我方禁選",
        "我方禁选",
        "請禁選",
        "请禁选",
        "禁選階段",
        "禁选阶段",
        "對方禁選中",
        "对方禁选中",
        "對方加禁",
        "对方加禁",
        "全部",
        "收藏",
        "常用",
        "選人",
        "选人",
        "更換",
        "更换",
        "替換",
        "替换",
        "鬥技",
        "斗技",
        "倒計時",
        "倒计时",
        "回合",
        "技能",
        "御魂",
        "禦魂",
        "預設",
        "预设",
        "自動",
        "自动",
        "鎖定",
        "锁定",
        "皮膚",
        "皮肤",
        "覺醒",
        "觉醒",
        "賽季",
        "赛季",
        "聊天",
        "觀戰",
        "观战",
        "戰績",
        "战绩",
        "結算",
        "结算",
        "對戰",
        "对战",
        "雙方",
        "双方",
        "我方",
        "敵方",
        "敌方",
        "對方",
        "对方",
        "對手",
        "对手",
        "已選",
        "已选",
        "確認",
        "确认",
        "取消",
        "返回",
        "開始",
        "开始",
        "繼續",
        "继续",
        "切換",
        "切换",
        "陣容",
        "阵容",
        "式神",
        "翻牌",
        "名士",
        "大名士",
        "自動修復",
        "Ban",
        "BAN",
        "ban",
    }
)

BAN_UI_STRIP_PHRASES: tuple[str, ...] = (
    "對方禁選中",
    "对方禁选中",
    "敵方禁選中",
    "敌方禁选中",
    "對方禁中",
    "对方禁中",
    "敵方禁中",
    "敌方禁中",
    "最近禁選",
    "最近禁选",
    "禁選式神",
    "禁选式神",
    "禁用式神",
    "雙方禁選",
    "双方禁选",
    "敵方禁選",
    "敌方禁选",
    "對手禁選",
    "对手禁选",
    "對方禁選",
    "对方禁选",
    "我方禁選",
    "我方禁选",
    "禁選階段",
    "禁选阶段",
    "請禁選",
    "请禁选",
    "對方加禁",
    "对方加禁",
    "額外禁選",
    "额外禁选",
    "額外禁",
    "额外禁",
    "已禁選",
    "已禁选",
    "敵方禁",
    "敌方禁",
    "對方禁",
    "对方禁",
    "我方禁",
    "禁選",
    "禁选",
    "禁用",
    "加禁",
    "已禁",
    "被禁",
)


@dataclass(frozen=True)
class DraftMatchHit:
    """Structured result emitted by `ShikigamiDraftMatcher` for an OCR text span."""

    short_name: str
    matched_key: str
    match_stage: str
    raw_text: str


def clean_ocr_text(text: str) -> str:
    """Normalizes CJK glyph variants and strips whitespace & punctuation from OCR text."""
    if not text:
        return ""
    norm = str(text).strip().translate(_CJK_GLYPH_TRANSLATION)
    return _CLEAN_RE.sub("", norm)


_BAN_UI_STRIP_NORM: tuple[str, ...] = tuple(
    sorted({clean_ocr_text(p) for p in BAN_UI_STRIP_PHRASES if p}, key=len, reverse=True)
)


def strip_ban_ui_phrases(text: str) -> str:
    """Strips Ban-phase UI boilerplate & countdown digits around a shikigami name."""
    cleaned = clean_ocr_text(text)
    if not cleaned:
        return ""
    for phrase in _BAN_UI_STRIP_NORM:
        if phrase in cleaned:
            cleaned = cleaned.replace(phrase, "")
    return _EDGE_DIGITS_RE.sub("", cleaned)


def levenshtein_within_one(a: str, b: str) -> bool:
    """Fast O(N) exact check returning True iff Levenshtein edit distance(a, b) == 1."""
    la, lb = len(a), len(b)
    if abs(la - lb) > 1 or a == b:
        return False
    if la == lb:
        diffs = 0
        for ca, cb in zip(a, b, strict=True):
            if ca != cb:
                diffs += 1
                if diffs > 1:
                    return False
        return diffs == 1

    shorter, longer = (a, b) if la < lb else (b, a)
    i = j = 0
    skipped = False
    while i < len(shorter) and j < len(longer):
        if shorter[i] == longer[j]:
            i += 1
            j += 1
        elif not skipped:
            skipped = True
            j += 1
        else:
            return False
    return True


_levenshtein_within_one = levenshtein_within_one


def _extract_rarity_tag(text: str) -> str:
    upper = text.upper()
    for p in ("UR", "SP"):
        if upper.startswith(p) and len(text) > len(p):
            return p
    return ""


class ShikigamiDraftMatcher:
    """Collision-safe multi-stage matcher for Onmyoji Ban/Pick OCR tokens."""

    def __init__(
        self,
        sorted_full_to_short: Sequence[tuple[str, str]],
        multi_char_shorts: Iterable[str] = (),
    ) -> None:
        self.full_to_short: dict[str, str] = {}
        self.valid_shorts: set[str] = set()
        self.single_char_exact_map: dict[str, str] = {}
        self.multi_short_map: dict[str, str] = {}
        self.multi_short_set: set[str] = set()
        self.multi_char_keys_desc: list[tuple[str, str]] = []
        self.rarity_variant_lookup: dict[tuple[str, str], str] = {}
        self._fuzzy_candidates_by_len: dict[int, list[tuple[str, str, str]]] = {}

        for raw_k, raw_v in sorted_full_to_short:
            ck = clean_ocr_text(raw_k)
            cv = str(raw_v).strip().lstrip("'")
            if not ck or not cv:
                continue
            self.full_to_short[ck] = cv
            self.valid_shorts.add(cv)
            if len(ck) == 1:
                self.single_char_exact_map[ck] = cv

        # Populate normalized -> canonical Traditional short mapping (valid_shorts first)
        for sv in self.valid_shorts:
            if len(sv) >= 2:
                csv = clean_ocr_text(sv).lstrip("'")
                if len(csv) >= 2:
                    self.multi_short_map.setdefault(csv, sv)
        for ms in multi_char_shorts:
            raw_ms = str(ms).strip().lstrip("'")
            cms = clean_ocr_text(raw_ms).lstrip("'")
            if len(cms) >= 2:
                self.multi_short_map.setdefault(cms, raw_ms)
        self.multi_short_set = set(self.multi_short_map.keys())

        combined: dict[str, str] = dict(self.multi_short_map)
        for ck, cv in self.full_to_short.items():
            if len(ck) >= 2:
                combined[ck] = cv

        self.multi_char_keys_desc = sorted(
            combined.items(),
            key=lambda kv: (len(kv[0]), kv[0] in self.full_to_short),
            reverse=True,
        )

        for sv in self.valid_shorts:
            for prefix in RARITY_PREFIXES:
                if sv.startswith(prefix) and len(sv) > len(prefix):
                    base_sv = sv[len(prefix) :]
                    self.rarity_variant_lookup[(prefix, base_sv)] = sv
                    clean_base = clean_ocr_text(base_sv)
                    if clean_base:
                        self.rarity_variant_lookup[(prefix, clean_base)] = sv

        for ck, cv in self.full_to_short.items():
            if len(ck) >= 3:
                self._fuzzy_candidates_by_len.setdefault(len(ck), []).append(
                    (ck, cv, _extract_rarity_tag(ck))
                )

        # Re-normalize UI_NOISE_EXACT through the same canonicalizer so Trad/Simp UI noise never leaks
        self._ui_noise_norm: frozenset[str] = frozenset(clean_ocr_text(w) for w in UI_NOISE_EXACT if w)
        self._ban_strip_norm: tuple[str, ...] = tuple(
            sorted({clean_ocr_text(p) for p in BAN_UI_STRIP_PHRASES if p}, key=len, reverse=True)
        )

    @staticmethod
    def is_same_rarity_variant(a: str, b: str) -> bool:
        """Returns True if `a` and `b` are rarity-prefix variants of the same short name."""
        if not a or not b or a == b:
            return False
        return any(a == f"{p}{b}" or b == f"{p}{a}" for p in RARITY_PREFIXES)

    def _match_clean_candidate(self, cleaned: str, raw_text: str) -> DraftMatchHit | None:
        if not cleaned or cleaned in self._ui_noise_norm:
            return None

        # 1. Exact full-name dictionary hit (supports exact single-char shikigami like '季', '荒')
        if cleaned in self.full_to_short:
            sv = self.full_to_short[cleaned]
            stage = "exact_single" if len(cleaned) == 1 else "exact_full"
            return DraftMatchHit(sv, cleaned, stage, raw_text)

        # 2. Exact multi-char canonical short hit (always returns Traditional short_name)
        if cleaned in self.multi_short_map:
            return DraftMatchHit(
                self.multi_short_map[cleaned], cleaned, "exact_multi_short", raw_text
            )

        # 3. Single-character OCR token guard: NEVER fall through to substring or fuzzy matching
        if len(cleaned) == 1:
            if cleaned in self.single_char_exact_map:
                return DraftMatchHit(self.single_char_exact_map[cleaned], cleaned, "exact_single", raw_text)
            return None

        # 4. Explicit rarity-prefixed full name (e.g. 'SP閻魔' -> 'SP閻', 'UR妖刀姬' -> 'UR刀')
        upper = cleaned.upper()
        for prefix in RARITY_PREFIXES:
            if upper.startswith(prefix) and len(cleaned) > len(prefix):
                body = cleaned[len(prefix) :]
                if body in self.full_to_short:
                    base_short = self.full_to_short[body]
                    upgraded = self.rarity_variant_lookup.get((prefix, base_short), base_short)
                    return DraftMatchHit(upgraded, cleaned, "rarity_full", raw_text)

        # 5. Length-descending substring match strictly restricted to `len(key) >= 2`
        for key, short_val in self.multi_char_keys_desc:
            if key in cleaned:
                for prefix in ("UR", "SP"):
                    if upper.startswith(prefix) and not short_val.startswith(prefix):
                        short_val = self.rarity_variant_lookup.get((prefix, short_val), short_val)
                        break
                return DraftMatchHit(short_val, key, "desc_substr", raw_text)

        # 6. Bounded edit-distance-1 fuzzy rescue for stylized >= 3-char names (unique winner only!)
        cand_len = len(cleaned)
        if 3 <= cand_len <= 8:
            cand_rarity = _extract_rarity_tag(cleaned)
            target_lens = (cand_len,) if cand_len == 3 else (cand_len, cand_len - 1, cand_len + 1)
            matched_shorts: dict[str, str] = {}
            for tlen in target_lens:
                for key, short_val, key_rarity in self._fuzzy_candidates_by_len.get(tlen, ()):
                    if key_rarity != cand_rarity:
                        continue
                    if _levenshtein_within_one(cleaned, key):
                        matched_shorts.setdefault(short_val, key)
            if len(matched_shorts) == 1:
                only_short, only_key = next(iter(matched_shorts.items()))
                return DraftMatchHit(only_short, only_key, "fuzzy_1char", raw_text)

        return None

    def match_text(self, raw_text: str, strip_ban_ui: bool = True) -> DraftMatchHit | None:
        """Matches a single OCR text span into a `DraftMatchHit` or `None`."""
        cleaned_raw = clean_ocr_text(raw_text)
        if not cleaned_raw or cleaned_raw in self._ui_noise_norm:
            return None

        if strip_ban_ui:
            stripped = strip_ban_ui_phrases(raw_text)
            if stripped and stripped != cleaned_raw:
                hit = self._match_clean_candidate(stripped, raw_text)
                if hit is not None:
                    return hit

        hit = self._match_clean_candidate(cleaned_raw, raw_text)
        if hit is not None:
            return hit

        digit_trimmed = _EDGE_DIGITS_RE.sub("", cleaned_raw)
        if digit_trimmed and digit_trimmed != cleaned_raw:
            return self._match_clean_candidate(digit_trimmed, raw_text)
        return None
