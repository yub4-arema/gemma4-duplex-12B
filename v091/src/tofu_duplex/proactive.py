"""Silence-triggered continuation and initiative decisions for the duplex server."""

from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata
from typing import Sequence

from tofu_duplex.protocol import ACT_IDLE, HistoryTurn

CONTINUATION_SYSTEM = "あなたは音声対話のターン管理判定器です。直前のAI発話が「話し途中で切られた・前置きや説明の途中で止まっており、続けて話すのが自然」なら YES、「内容が一区切りついて完結しており、このまま黙って相手を待つべき」なら NO の1語だけを出力してください。"
INITIATIVE_SYSTEM = "あなたは音声対話のターン管理判定器です。直前の会話のあと数秒の沈黙が流れました。「相手が困っていたり、AIからの問いかけや話題提示に続く沈黙で、AIから軽く声をかけたりヒントを出すのが自然」なら YES、「相手が思い出そうとしている・自分で考え込んでいる・対話の外の作業や計算・確認に集中している・一区切りついて黙って待つべき」なら NO の1語だけを出力してください。"
CONTINUATION_GEN_INSTRUCTION = "[システム指示] 直前のあなたの発話が途中で止まったあと、相手は静かに続きを待っています。重複や要約を避け、中断した説明の続きを自然な話し言葉で1〜2文だけ簡潔に続けてください。"
INITIATIVE_GEN_INSTRUCTION = "[システム指示] 直前の会話のあと数秒の沈黙があります。直前の問いや未解決の話題を具体的に拾い、相手が答えやすい短い一言か軽いヒントを1文だけ自然な話し言葉で述べてください。汎用的な呼びかけや同じ質問の言い換え、会話にない新事実の創作は避けてください。"
BACKCHANNEL_INLINE_HINT = (
    "\n[相槌指示: 相手はまだ話の途中です。会話の主導権を取らず、聞きながら思わず漏れる"
    "1秒以内のごく短い理解相槌（体言止め・感嘆・言いさしで1〜2語だけ。例:「〇〇すごい」「うわ大変」「〇〇かぁ」「えっ、〇〇」「なるほど〜」等）"
    "を1つだけ出してください。具体的な言葉は必ず直前の相手の音声から聞き取った内容だけを使い、"
    "「〜ですね」「〜ます」「お話を聞かせてください」などの丁寧な完全文・感想文・質問・アドバイスは禁止です。]"
)

_BACKCHANNEL_AVATAR_TAG_RE = re.compile(r"\[(?:motion|expr):[^\]\r\n]*\]|\[skip\]")
_BACKCHANNEL_EDGE_CHARS = " \t\r\n「」『』\"'（）()"
_BACKCHANNEL_EDGE_PUNCTUATION = "、,，…・~〜:：;；.．"
_BACKCHANNEL_SENTENCE_TERMINATORS = "。！？!?"
_BACKCHANNEL_QUESTION_ENDINGS = ("でしょうか", "かな", "かしら", "ですかね", "ますか")
_BACKCHANNEL_INTERROGATIVE_RE = re.compile(
    r"(?:何|なに|なん|どう|どこ|いつ|誰|だれ|なぜ|どうして|どれ|いくつ|いくら|それだけ)(?:です|なんです)?か$"
)
_BACKCHANNEL_LEADING_FILLERS = ("なるほど", "うんうん", "ええっ", "ええ", "わあ", "へえ", "ああ", "おお", "うん")


def build_backchannel_inline_hint(recent_phrases: Sequence[str] = ()) -> str:
    """Build the inline generation hint, adding the latest few phrases to avoid when known."""
    recent = [phrase.strip() for phrase in recent_phrases if phrase and phrase.strip()]
    if not recent:
        return BACKCHANNEL_INLINE_HINT
    phrases = "、".join(f"「{phrase}」" for phrase in recent[-3:])
    return f"{BACKCHANNEL_INLINE_HINT} 直前に使った{phrases}と同じ表現は避けてください。"


def _normalize_backchannel_text(text: str) -> str:
    return "".join(
        ch for ch in text if ch not in "ー〜~" and not ch.isspace() and not unicodedata.category(ch).startswith("P")
    )


def _backchannel_nucleus(text: str) -> str:
    norm = _normalize_backchannel_text(text)
    changed = True
    while changed and norm:
        changed = False
        for filler in _BACKCHANNEL_LEADING_FILLERS:
            if norm.startswith(filler) and len(norm) > len(filler) + 1:
                norm = norm[len(filler) :]
                changed = True
                break
    return norm


def _strip_backchannel_edges(text: str) -> str:
    suffix = ""
    while text and text[-1] in _BACKCHANNEL_SENTENCE_TERMINATORS:
        suffix = text[-1] + suffix
        text = text[:-1]
    while True:
        before = text
        text = text.strip(_BACKCHANNEL_EDGE_CHARS)
        text = text.strip(_BACKCHANNEL_EDGE_PUNCTUATION)
        text = text.strip(_BACKCHANNEL_EDGE_CHARS)
        text = text.lstrip(_BACKCHANNEL_SENTENCE_TERMINATORS)
        if text == before:
            break
    if not text:
        return ""
    return text + suffix


def clean_backchannel_phrase(
    raw: str,
    *,
    min_chars: int = 1,
    max_chars: int | None = None,
    recent_phrases: Sequence[str] = (),
) -> str:
    """Reduce sampled text to one safe spoken backchannel phrase, or reject it as empty."""
    if not raw:
        return ""
    lines = raw.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    text = ""
    for line in lines:
        stripped = line.strip()
        if stripped:
            text = stripped
            break
    if not text:
        return ""
    text = _BACKCHANNEL_AVATAR_TAG_RE.sub("", text)
    text = _strip_backchannel_edges(text)

    term_positions = [text.find(ch) for ch in _BACKCHANNEL_SENTENCE_TERMINATORS]
    term_positions = [pos for pos in term_positions if pos >= 0]
    if term_positions:
        first = min(term_positions)
        if first < len(text) - 1:
            text = text[: first + 1].strip()

    body = text.rstrip(_BACKCHANNEL_SENTENCE_TERMINATORS + "ー〜~")
    if (
        not text
        or len(body) < min_chars
        or text.startswith("[")
        or "?" in text
        or "？" in text
        or body.endswith(_BACKCHANNEL_QUESTION_ENDINGS)
        or bool(_BACKCHANNEL_INTERROGATIVE_RE.search(body))
        or "相槌指示" in text
        or "システム指示" in text
        or (max_chars is not None and len(text) > max_chars)
    ):
        return ""
    normalized = _normalize_backchannel_text(text)
    nucleus = _backchannel_nucleus(text)
    for phrase in recent_phrases:
        if normalized == _normalize_backchannel_text(phrase):
            return ""
        if nucleus and nucleus == _backchannel_nucleus(phrase):
            return ""
    return text


@dataclass
class ProactiveConfig:
    continuation_enabled: bool = True
    continuation_silence_ticks: int = 10
    continuation_threshold: float = 0.05
    initiative_enabled: bool = True
    initiative_silence_ticks: int = 29
    initiative_threshold: float = 0.05
    initiative_cooldown_ticks: int = 125
    max_history_turns: int = 3
    max_consecutive_initiatives: int = 0


def format_dialogue_turns(turns: Sequence[HistoryTurn]) -> str:
    lines: list[str] = []
    for turn in turns:
        if turn.user_text:
            lines.append(f"ユーザー: {turn.user_text}")
        if turn.ai_text:
            lines.append(f"AI: {turn.ai_text}")
    return "\n".join(lines)


def build_continuation_judge_prompt(turns: Sequence[HistoryTurn]) -> str | None:
    if not turns or not turns[-1].ai_text:
        return None
    hist = format_dialogue_turns(turns)
    return (
        f"【直前の会話】\n{hist}\n\n"
        "AIの発話直後に短い沈黙があります。AIは続きを話し直すべきですか？\n"
        "YES または NO の1語だけで答えてください。"
    )


def build_initiative_judge_prompt(turns: Sequence[HistoryTurn]) -> str | None:
    hist = format_dialogue_turns(turns)
    if not hist:
        return None
    return (
        f"【直前の会話】\n{hist}\n（直後に数秒の沈黙）\n\n"
        "この沈黙でAIから自発的に声をかけるべきですか？それとも相手を邪魔せず黙って待つべきですか？\n"
        "声をかけるべきなら YES、黙って待つべきなら NO の1語だけで答えてください。"
    )


class ProactiveController:
    def __init__(self, cfg: ProactiveConfig | None = None) -> None:
        self.cfg = cfg or ProactiveConfig()
        self.continuation_pending = False
        self.initiative_pending = False
        self.silent_ticks = 0
        self.initiative_cooldown = 0
        self.consecutive_initiatives = 0

    def reset(self) -> None:
        self.continuation_pending = False
        self.initiative_pending = False
        self.silent_ticks = 0
        self.initiative_cooldown = 0
        self.consecutive_initiatives = 0

    def on_reply_started(self, proactive_kind: str | None = None) -> None:
        self.silent_ticks = 0
        self.continuation_pending = False
        self.initiative_pending = False
        if proactive_kind != "initiative":
            self.consecutive_initiatives = 0

    def on_playback_stopped(self, *, triggered_by_yield: bool, interrupted: bool, has_history: bool) -> None:
        self.silent_ticks = 0
        if triggered_by_yield or interrupted:
            self.continuation_pending = bool(has_history)
            self.initiative_pending = False
        else:
            self.continuation_pending = False
            self.initiative_pending = bool(has_history)

    def on_proactive_fired(self, kind: str) -> None:
        self.silent_ticks = 0
        self.continuation_pending = False
        self.initiative_pending = False
        if kind == "initiative":
            self.consecutive_initiatives += 1
            self.initiative_cooldown = max(0, int(self.cfg.initiative_cooldown_ticks))

    def observe_tick(self, *, playing: bool, decision: int, speech_seen: bool, has_history: bool) -> str | None:
        if speech_seen:
            self.consecutive_initiatives = 0
        if self.initiative_cooldown > 0:
            self.initiative_cooldown -= 1
        if playing or speech_seen or decision != ACT_IDLE or not has_history:
            self.silent_ticks = 0
            if speech_seen:
                self.continuation_pending = False
                self.initiative_pending = False
            return None
        self.silent_ticks += 1
        if (
            self.cfg.continuation_enabled
            and self.continuation_pending
            and self.silent_ticks >= max(1, int(self.cfg.continuation_silence_ticks))
        ):
            self.continuation_pending = False
            return "continuation"
        initiative_limit_reached = (
            self.cfg.max_consecutive_initiatives > 0
            and self.consecutive_initiatives >= self.cfg.max_consecutive_initiatives
        )
        if (
            self.cfg.initiative_enabled
            and self.initiative_pending
            and self.initiative_cooldown == 0
            and not initiative_limit_reached
            and self.silent_ticks >= max(1, int(self.cfg.initiative_silence_ticks))
        ):
            self.initiative_pending = False
            return "initiative"
        return None
