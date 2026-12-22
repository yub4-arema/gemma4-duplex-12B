"""Rolling background text-summary memory for long multi-turn duplex conversations.

Why this exists: keeping more than 3 raw-audio turns in KV causes reply-copying loops, while
dropping older turns completely erases early topics. This module compresses evicted turns
(their Qwen3-ASR user text + clean AI text) into a concise bullet-point memory injected into the
system prompt during idle silence, with zero latency added to the reply critical path.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Sequence

MEMORY_SUMMARY_MAX_LINES = 4
MEMORY_SUMMARY_MAX_CHARS = 220

MEMORY_SUMMARY_SYSTEM = (
    "あなたは会話の記憶係です。これまでの会話メモと新しく古くなったやり取りを統合し、"
    f"重要な話題・相手の状況・好み・約束だけを短い日本語の箇条書き（最大{MEMORY_SUMMARY_MAX_LINES}行、"
    f"合計{MEMORY_SUMMARY_MAX_CHARS}文字以内）に更新してください。"
    "誰が実際に発話したかだけを根拠にし、各行に主語（ご学友／トウフ）を必ず明記してください。"
    "トウフが相手の話を受け止めたり復唱したりしただけの内容は、トウフの記憶にせずご学友側の事実として扱ってください。"
    "挨拶・相槌・言い淀み・前置き・解説は書かず、箇条書き本体のみ出力してください。"
)

_MEMORY_HEADER = (
    "[これまでの会話メモ（直近より前の話題。いま聞こえる相手の声への返事を最優先し、必要なときだけ自然に参照する）]"
)

_FENCE_RE = re.compile(r"```[a-zA-Z0-9_-]*\s*|\s*```")
_LEADING_CHATTER_RE = re.compile(
    r"^(?:(?:更新後|統合後|新しい)?(?:の)?(?:会話)?メモ|要約)\s*[:：]\s*",
    re.MULTILINE,
)
_SUBJECT_BULLET_RE = re.compile(r"^-\s*(?:ご学友|トウフ)(?:は|が|の|[:：])")
# Shortest subject-bearing bullet head ("- ご学友は" / "- トウフは" / "- ご学友:" ...).
_MIN_SUBJECT_BULLET_CHARS = 6


@dataclass
class EvictedTurn:
    """One past turn evicted from the raw-audio window, queued for background summarization."""

    turn_id: int | None
    user_text: str
    ai_text: str


def build_memory_update_prompt(current_summary: str, turns: Sequence[EvictedTurn]) -> str:
    """Build the compact user prompt that merges `current_summary` with newly evicted turns."""
    lines: list[str] = []
    cur = current_summary.strip()
    if cur:
        lines.append("【これまでの会話メモ】")
        lines.append(cur)
        lines.append("")
    user_lines = [(t.user_text or "").strip() for t in turns]
    ai_lines = [(t.ai_text or "").strip() for t in turns]
    lines.append("【ご学友が実際に発話した内容】")
    for u in user_lines:
        if u:
            lines.append(f"ご学友: {u}")
    lines.append("")
    lines.append("【トウフが実際に発話した内容】")
    for a in ai_lines:
        if a:
            lines.append(f"トウフ: {a}")
    lines.append("")
    lines.append("ご学友の記憶はご学友の発話だけを、トウフの記憶はトウフ自身の状況・好み・約束だけを根拠にしてください。")
    lines.append(
        f"上記を統合した最新の会話メモ（最大{MEMORY_SUMMARY_MAX_LINES}行の短い箇条書き・"
        f"{MEMORY_SUMMARY_MAX_CHARS}文字以内）だけを書いてください。"
    )
    return "\n".join(lines)


@dataclass
class MemoryCleanResult:
    """Outcome of `clean_memory_summary_detailed`: the safe summary plus hygiene counters."""

    summary: str
    dropped_no_subject_count: int
    kept_line_count: int
    truncated: bool


def _fit_lines_to_char_cap(lines: list[str], max_chars: int) -> tuple[list[str], bool]:
    """Keep whole leading lines within `max_chars`; shorten a lone overlong first line.

    Why whole lines: a mid-bullet cut leaves a dangling "- ご学…" fragment that reads as a
    broken memory entry, so overflow drops trailing bullets instead of splitting one.
    """
    kept: list[str] = []
    used = 0
    for line in lines:
        add = len(line) + (1 if kept else 0)
        if used + add > max_chars:
            break
        kept.append(line)
        used += add
    if kept or not lines:
        return kept, len(kept) < len(lines)
    first = lines[0]
    budget = max_chars - 1  # room for the ellipsis
    if budget < _MIN_SUBJECT_BULLET_CHARS:
        return [], True
    cut = first[:budget].rstrip("、, \n")
    if not _SUBJECT_BULLET_RE.match(cut):
        return [], True
    return [cut + "…"], True


def clean_memory_summary_detailed(raw: str, max_chars: int = MEMORY_SUMMARY_MAX_CHARS) -> MemoryCleanResult:
    """Sanitize generated memory summary text, reporting drops and truncation.

    Subjectless bullets are discarded, never repaired: inventing a subject would fabricate
    who said what, which is exactly what the summary exists to prevent.
    """
    text = _FENCE_RE.sub("", raw or "").strip()
    text = _LEADING_CHATTER_RE.sub("", text).strip()
    if not text:
        return MemoryCleanResult(summary="", dropped_no_subject_count=0, kept_line_count=0, truncated=False)
    kept: list[str] = []
    dropped_no_subject = 0
    line_cap_overflow = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if not line.startswith(("-", "・", "•", "*")):
            line = f"- {line}"
        elif line[0] in ("・", "•", "*"):
            line = f"- {line[1:].strip()}"
        if not _SUBJECT_BULLET_RE.match(line):
            dropped_no_subject += 1
            continue
        if len(kept) >= MEMORY_SUMMARY_MAX_LINES:
            line_cap_overflow = True
            continue
        kept.append(line)
    fitted, char_truncated = _fit_lines_to_char_cap(kept, max_chars)
    return MemoryCleanResult(
        summary="\n".join(fitted),
        dropped_no_subject_count=dropped_no_subject,
        kept_line_count=len(fitted),
        truncated=line_cap_overflow or char_truncated,
    )


def clean_memory_summary(raw: str, max_chars: int = MEMORY_SUMMARY_MAX_CHARS) -> str:
    """Sanitize generated memory summary text to a compact, safe bullet list."""
    return clean_memory_summary_detailed(raw, max_chars=max_chars).summary


def compose_system_with_memory(base_system: str, memory_summary: str) -> str:
    """Attach `memory_summary` to `base_system` when non-empty; return `base_system` unchanged when empty."""
    mem = (memory_summary or "").strip()
    if not mem:
        return base_system
    base = (base_system or "").rstrip()
    if not base:
        return f"{_MEMORY_HEADER}\n{mem}\n"
    return f"{base}\n\n{_MEMORY_HEADER}\n{mem}\n"
