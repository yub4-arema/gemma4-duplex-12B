"""Avatar motion tags and Irodori-TTS v5 voice tags, aligned with Tofu's live server."""

from __future__ import annotations

import re
from typing import Sequence

DEFAULT_MOTIONS: tuple[tuple[str, str], ...] = (
    ("angry", "下から睨むように怒る。"),
    ("funny", "ニコニコ笑顔で大笑いする"),
    ("nod", "真剣に頷く"),
    ("perform", "笑顔で全身を揺らす。色んな角度を向いて可愛く揺れる"),
    ("qestion", "首を傾げて正面を見る"),
    ("show", "顔をいろんな方向に向け、姿を披露する。"),
    ("smile", "信頼の眼差しとともに笑顔で見る。"),
    ("stay_boring", "ちょっと飽きたように待機する"),
    ("suprised", "驚きながら黒目を小さくし、首を傾げる"),
    ("think", "首を傾げて斜め上を見る"),
)

MOTION_ALIASES: dict[str, str] = {
    "surprised": "suprised",
    "question": "qestion",
}

MOTION_STYLES: dict[str, str] = {
    "funny": "楽しそうに少し笑いながら話す",
    "perform": "明るく弾むように楽しそうに話す",
    "suprised": "驚いて少し高めの声で勢いよく話す",
    "surprised": "驚いて少し高めの声で勢いよく話す",
    "angry": "少し拗ねてぷんぷんしながら話す",
    "stay_boring": "少し脱力してため息まじりに話す",
    "think": "考え込みながら少しゆっくり話す",
    "show": "少し得意げに可愛く話す",
    "smile": "親しみやすく明るい声で話す",
    "qestion": "不思議そうに語尾を少し上げて尋ねる",
    "question": "不思議そうに語尾を少し上げて尋ねる",
    "nod": "納得して落ち着いたトーンで話す",
}

SCOPED_VOICE_TAGS: tuple[str, ...] = (
    "soft",
    "whisper",
    "slow",
    "fast",
    "forceful",
    "emphasis",
    "stress",
)

# Aligns with `Tofu/apps/aituber/characters/readings.json` (longer keys first).
DEFAULT_READINGS: tuple[tuple[str, str], ...] = (
    ("トウフ", "当譜"),
    ("とうふ", "当譜"),
    ("調咲", "しらさき"),
)

_KNOWN_MOTIONS: frozenset[str] = frozenset(name for name, _ in DEFAULT_MOTIONS)
_AVATAR_TAG_RE = re.compile(
    r"(?:\[|\(|（|［)\s*(?:(motion|expr)\s*:\s*([^\]\)）］\r\n]+)|(skip))\s*(?:\]|\)|）|］)",
    re.IGNORECASE,
)
_SCOPED_TAG_PATTERN = "|".join(SCOPED_VOICE_TAGS)
# Matches valid `[...]` voice tags, `<scoped>` tags, AND non-scoped ASCII `<quick gasp>` tags that
# Gemma 4 sometimes emits with angle brackets instead of square brackets.
_ANGLE_NONSCOPED_RE = re.compile(
    rf"<(?!/|(?:{_SCOPED_TAG_PATTERN})>)([A-Za-z][A-Za-z0-9 ,_-]{{1,60}})>"
)
_VOICE_TAG_RE = re.compile(
    rf"(\[(?!(?:motion|expr)\s*:|skip\s*\])[\x20-\x5A\x5C\x5E-\x7E]{{1,80}}\]|</?(?:{_SCOPED_TAG_PATTERN})>|<(?!/|(?:{_SCOPED_TAG_PATTERN})>)[A-Za-z][A-Za-z0-9 ,_-]{{1,60}}>)"
)
_SCOPED_TAG_RE = re.compile(rf"<(/?)({_SCOPED_TAG_PATTERN})>")
_MID_ELLIPSIS_RE = re.compile(r"([^\W_])([、。！？!?]?)[…‥]+(?=[^\W_])", re.UNICODE)
_LAUGH_RE = re.compile(r"(?:ふふっ|えへへ|あはは|うふふ)")
_SIGH_RE = re.compile(r"^(?:はぁ|はあ|ふぅ|ふう)[、。…!！?？\s]")
_PANIC_RE = re.compile(r"(?:やばい|待ってください|待って|どうしよう|無理)")
_EMOJI_RE = re.compile(
    "["
    "\U0001F1E6-\U0001F1FF"
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\u200D\uFE0F\u20E3"
    "]+",
    re.UNICODE,
)


def resolve_motion_name(raw: str, allowed: frozenset[str] = _KNOWN_MOTIONS) -> str | None:
    """Resolve a motion tag name (including known typo aliases) to a valid model motion."""
    name = raw.strip().lower()
    if not name:
        return None
    if name in allowed:
        return name
    alias = MOTION_ALIASES.get(name)
    return alias if alias and alias in allowed else None


def extract_avatar_tags(text: str, allowed: frozenset[str] = _KNOWN_MOTIONS) -> tuple[str, list[str]]:
    """Strip `[motion:*]`, `[expr:*]`, and `[skip]` tags, returning `(clean_text, motions)`."""
    motions: list[str] = []

    def _replace(match: re.Match[str]) -> str:
        kind = (match.group(1) or "").lower()
        value = match.group(2) or ""
        if kind == "motion":
            resolved = resolve_motion_name(value, allowed=allowed)
            if resolved:
                motions.append(resolved)
        return ""

    cleaned = _AVATAR_TAG_RE.sub(_replace, text)
    return cleaned, motions


def strip_voice_tags(text: str) -> str:
    """Remove Irodori-TTS v5 voice tags (`[...]`, `<slow>…</slow>`) for subtitles."""
    return re.sub(r"[ \t]{2,}", " ", _VOICE_TAG_RE.sub("", text)).strip()


def strip_all_tags(text: str) -> str:
    """Remove both avatar tags and voice tags for clean subtitle/caption text."""
    no_avatar, _ = extract_avatar_tags(text)
    return strip_voice_tags(no_avatar)


class ScopeCarrier:
    """Carry open `<slow>…</slow>` scoped voice tags across per-sentence TTS splits."""

    def __init__(self) -> None:
        self._open: list[str] = []

    def reset(self) -> None:
        self._open.clear()

    def carry(self, text: str) -> str:
        start = "".join(f"<{name}>" for name in self._open)

        def _handle(match: re.Match[str]) -> str:
            close = bool(match.group(1))
            name = match.group(2)
            if not close:
                self._open.append(name)
                return match.group(0)
            for idx in range(len(self._open) - 1, -1, -1):
                if self._open[idx] == name:
                    inner = "".join(f"</{n}>" for n in reversed(self._open[idx + 1 :]))
                    del self._open[idx:]
                    return inner + match.group(0)
            return ""

        body = _SCOPED_TAG_RE.sub(_handle, text)
        end = "".join(f"</{name}>" for name in reversed(self._open))
        return start + body + end


def resolve_speech_instructions(
    text: str,
    motions: Sequence[str] = (),
    explicit: str | None = None,
) -> str | None:
    """Map explicit instructions, the last motion tag, or text cues to an Irodori style caption."""
    if explicit is not None and explicit.strip():
        return explicit.strip()
    for motion in reversed(motions):
        resolved = resolve_motion_name(motion) or motion.strip().lower()
        style = MOTION_STYLES.get(resolved)
        if style:
            return style
    plain = strip_voice_tags(text)
    if _LAUGH_RE.search(plain):
        return "楽しそうに少し笑いながら話す"
    if _SIGH_RE.search(plain):
        return "軽くため息をつきながら話す"
    if _PANIC_RE.search(plain):
        return "少し慌てて焦りながら話す"
    return None


def prepare_speech(
    text: str,
    *,
    motions: Sequence[str] = (),
    instructions: str | None = None,
    keep_voice_tags: bool = True,
    apply_readings: bool = True,
    readings: Sequence[tuple[str, str]] = DEFAULT_READINGS,
) -> tuple[str, str | None]:
    """Prepare one clause for Irodori-TTS v5 synthesis: `(spoken_text, instructions)`."""
    no_avatar, extracted_motions = extract_avatar_tags(text)
    # Normalize mistyped angle-bracket sound/style tags (e.g. `<quick gasp>`, `<soft breathy chuckle>`)
    # into Irodori-TTS v5's expected `[...]` syntax so TTS doesn't read them as garbled syllables.
    if keep_voice_tags:
        no_avatar = _ANGLE_NONSCOPED_RE.sub(r"[\1]", no_avatar)
    all_motions = [*motions, *extracted_motions]
    base = no_avatar if keep_voice_tags else strip_voice_tags(no_avatar)

    parts = _VOICE_TAG_RE.split(base)
    rebuilt: list[str] = []
    for idx, part in enumerate(parts):
        if idx % 2 == 1:
            rebuilt.append(part)
            continue
        seg = _EMOJI_RE.sub("", part)
        if apply_readings:
            for word, reading in readings:
                seg = seg.replace(word, reading)
        rebuilt.append(seg)
    speech = re.sub(r"\s+", " ", "".join(rebuilt)).strip()

    if keep_voice_tags and speech:
        speech = _MID_ELLIPSIS_RE.sub(
            lambda m: f"{m.group(1)}{m.group(2) or '、'}[pause]",
            speech,
            count=1,
        )

    plain = strip_voice_tags(speech)
    if not any(ch.isalnum() for ch in plain):
        return "", None

    resolved_instructions = resolve_speech_instructions(
        plain,
        motions=all_motions,
        explicit=instructions,
    )
    return speech, resolved_instructions


def motion_tag_instructions(motions: Sequence[tuple[str, str]] = DEFAULT_MOTIONS) -> str:
    """Prompt instructions for `[motion:*]` tags matching Tofu's live app."""
    if not motions:
        return ""
    items = " ".join(f"[motion:{name}]（{desc}）" for name, desc in motions)
    return (
        f"動作タグ: {items}\n"
        "返事は必ず最初の 1 文字目から日本語の話し言葉で始め、冒頭に [motion:*] を置かないでください。"
        "動作タグは声のタグと合わせて 0〜1 個まで、必要なときだけ 1 文目の終わりか 2 文目以降の感情が動く箇所に自然に置いてください。"
    )


def voice_tag_instructions() -> str:
    """Prompt instructions for Irodori-TTS v5 voice tags matching Tofu's live app."""
    return "\n".join(
        [
            "声のタグ: 話し方を変えたいときだけ文中に短く書きます（読み上げられず字幕にも出ません）。必ず角括弧 [...] を使い、音・話し方を <...> で書かないでください。",
            "返事は必ず最初の 1 文字目から日本語の話し言葉で始め、冒頭に [cheerful] や [soft breathy chuckle] などの声のタグを置かないでください。",
            "- 話し方 [英語の短い語]: 必要なときだけ 1 文目の終わりか 2 文目以降に 1 語だけ置きます。例: [cheerful] [calm] [playful] [flustered]",
            "- 音 [英語の短い説明]: 効かせたい場面にだけ単体で使います。例: [pause] [soft breathy chuckle] [quick gasp]",
            "- 範囲 <名前>…</名前>: <slow> <fast> <soft> <whisper> <emphasis> <forceful> のみ。開いたら必ず閉じます。",
            "声のタグと動作タグは合わせて 0〜1 個までにし、1 文目の終わりか 2 文目以降にだけ置いてください。普段の短い返事はタグなしで十分です。",
        ]
    )
