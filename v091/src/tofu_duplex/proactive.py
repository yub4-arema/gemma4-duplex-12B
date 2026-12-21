"""Silence-triggered continuation and initiative decisions for the duplex server."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from tofu_duplex.protocol import ACT_IDLE, HistoryTurn

CONTINUATION_SYSTEM = "あなたは音声対話のターン管理判定器です。直前のAI発話が「話し途中で切られた・前置きや説明の途中で止まっており、続けて話すのが自然」なら YES、「内容が一区切りついて完結しており、このまま黙って相手を待つべき」なら NO の1語だけを出力してください。"
INITIATIVE_SYSTEM = "あなたは音声対話のターン管理判定器です。直前の会話のあと数秒の沈黙が流れました。「相手が困っていたり、AIからの問いかけや話題提示に続く沈黙で、AIから軽く声をかけたりヒントを出すのが自然」なら YES、「相手が自分で考え込んでいる・作業や計算に集中している・一区切りついて黙って待つべき」なら NO の1語だけを出力してください。"
CONTINUATION_GEN_INSTRUCTION = "[システム指示] 直前のあなたの発話が途中で止まったあと、相手は静かに続きを待っています。直前の言葉の続きを、重複せず自然な話し言葉で簡潔に続けてください。"
INITIATIVE_GEN_INSTRUCTION = "[システム指示] 直前の会話のあと数秒の沈黙が流れました。相手の負担にならないよう、自然な話し言葉で短く一言だけ声をかけるかヒントを出してください。"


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

    def reset(self) -> None:
        self.continuation_pending = False
        self.initiative_pending = False
        self.silent_ticks = 0
        self.initiative_cooldown = 0

    def on_reply_started(self) -> None:
        self.silent_ticks = 0
        self.continuation_pending = False
        self.initiative_pending = False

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
            self.initiative_cooldown = max(0, int(self.cfg.initiative_cooldown_ticks))

    def observe_tick(self, *, playing: bool, decision: int, speech_seen: bool, has_history: bool) -> str | None:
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
        if (
            self.cfg.initiative_enabled
            and self.initiative_pending
            and self.initiative_cooldown == 0
            and self.silent_ticks >= max(1, int(self.cfg.initiative_silence_ticks))
        ):
            self.initiative_pending = False
            return "initiative"
        return None
